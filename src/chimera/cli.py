import argparse
import importlib
import json
import re
import sys
from typing import Callable, Dict, List, Optional

import time
import torch
from safetensors import safe_open

from .core import (
    AdaptiveDecision,
    KeyRule,
    MergeConfig,
    adaptive_select_for_key,
    apply_lora_to_base,
    build_merge_report,
    check_adapter,
    compute_auto_strengths,
    conflict_diagnostics,
    convert_state_dict,
    estimate_density,
    extract_block_name,
    extract_lora_from_models,
    inspect_adapter,
    merge_loras_generic,
    merge_loras_lora,
    merge_search,
    parse_dtype,
    parse_regex_list,
    parse_replace_list,
    parse_weights,
    parse_weights_list,
    preset_transform,
    rank_sweep,
    sample_conflict_ratio,
)
from .io import load_state_dict_with_metadata, merge_metadata, save_state_dict


def merge_config_from_args(args: argparse.Namespace, inputs: List[str]) -> MergeConfig:
    config_data = {}
    if getattr(args, "config", None):
        with open(args.config, "r", encoding="utf-8") as handle:
            config_data = json.load(handle)
    method = getattr(args, "method", None) or config_data.get("method", "linear")
    base_weights = parse_weights_list(config_data.get("weights"), len(inputs))
    if getattr(args, "weights", None):
        base_weights = parse_weights(args.weights, len(inputs))
    normalize = bool(config_data.get("normalize", False)) or getattr(
        args, "normalize", False
    )
    density_raw = config_data.get("density", getattr(args, "density", "0.2"))
    if str(density_raw).lower() == "auto":
        density = -1.0
    else:
        density = float(density_raw)
    majority_sign_method = str(
        config_data.get(
            "majority_sign_method", getattr(args, "majority_sign_method", "total")
        )
    )
    seed = int(config_data.get("seed", getattr(args, "seed", 42)))
    lambda_ = float(config_data.get("lambda", getattr(args, "lambda_", 1.0)))
    t = float(config_data.get("t", getattr(args, "t", 0.5)))
    epsilon = float(config_data.get("epsilon", getattr(args, "epsilon", 0.5)))
    include = list(config_data.get("include", []))
    exclude = list(config_data.get("exclude", []))
    include += parse_regex_list(getattr(args, "include", None))
    exclude += parse_regex_list(getattr(args, "exclude", None))
    union = bool(config_data.get("union", False)) or getattr(args, "union", False)
    dtype = parse_dtype(config_data.get("dtype"))
    if getattr(args, "dtype", None):
        dtype = parse_dtype(args.dtype)
    output_dtype = parse_dtype(config_data.get("output_dtype"))
    if getattr(args, "output_dtype", None):
        output_dtype = parse_dtype(args.output_dtype)
    rules: List[KeyRule] = []
    for item in config_data.get("per_key_rules", []):
        pattern = str(item["pattern"])
        weights = item.get("weights")
        normalize_override = item.get("normalize")
        rules.append(
            KeyRule(
                pattern=pattern,
                weights=(
                    None
                    if weights is None
                    else parse_weights_list(weights, len(inputs))
                ),
                normalize=(
                    None if normalize_override is None else bool(normalize_override)
                ),
                method=item.get("method"),
                density=item.get("density"),
                majority_sign_method=item.get("majority_sign_method"),
                svd_rank=item.get("svd_rank"),
                t=item.get("t"),
                epsilon=item.get("epsilon"),
                lambda_=item.get("lambda"),
            )
        )
    for item in config_data.get("per_key_weights", []):
        pattern = str(item["pattern"])
        weights = item.get("weights")
        normalize_override = item.get("normalize")
        rules.append(
            KeyRule(
                pattern=pattern,
                weights=(
                    None
                    if weights is None
                    else parse_weights_list(weights, len(inputs))
                ),
                normalize=(
                    None if normalize_override is None else bool(normalize_override)
                ),
            )
        )
    svd_rank = config_data.get("svd_rank", getattr(args, "svd_rank", None))
    if svd_rank is not None:
        svd_rank = int(svd_rank)
    auto_strength = bool(config_data.get("auto_strength", False)) or getattr(
        args, "auto_strength", False
    )
    report = bool(config_data.get("report", False)) or getattr(
        args, "report", False
    )
    return MergeConfig(
        method=str(method),
        weights=base_weights,
        normalize=normalize,
        density=density,
        majority_sign_method=majority_sign_method,
        seed=seed,
        lambda_=lambda_,
        t=t,
        epsilon=epsilon,
        include=include,
        exclude=exclude,
        union=union,
        dtype=dtype,
        output_dtype=output_dtype,
        per_key_rules=rules,
        svd_rank=svd_rank,
        auto_strength=auto_strength,
        report=report,
    )


def parse_rank_list(text: str) -> List[int]:
    values = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            values.extend(list(range(int(start), int(end) + 1)))
        else:
            values.append(int(item))
    return values


def load_scorer(path: str) -> Callable[[List[float], Dict[str, object]], float]:
    if ":" not in path:
        raise ValueError("scorer must be module:function")
    module_name, func_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    func = getattr(module, func_name, None)
    if not callable(func):
        raise ValueError("scorer function not found")
    return func


def default_scorer(weights: List[float], diagnostics: Dict[str, object]) -> float:
    if not weights:
        return 0.0
    mean = sum(weights) / len(weights)
    spread = max(weights) - min(weights)
    return float(mean - spread * 0.25)


def parse_float_list(text: str) -> List[float]:
    values = []
    for part in text.split(","):
        item = part.strip()
        if item:
            values.append(float(item))
    return values


def lora_key_parts(key: str) -> Optional[tuple[str, str]]:
    suffixes = [
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        ("lora_A.weight", "A"),
        ("lora_B.weight", "B"),
        (".lora_a", "A"),
        (".lora_b", "B"),
        ("lora_a", "A"),
        ("lora_b", "B"),
    ]
    for suffix, kind in suffixes:
        if key.endswith(suffix):
            base = key[: -len(suffix)].rstrip(".")
            return base, kind
    return None


def inspect_safetensors(
    path: str,
    top_n: int,
    include: Optional[List[str]],
    exclude: Optional[List[str]],
    fast: bool,
    timeout_s: Optional[float],
) -> Dict[str, object]:
    start = time.time()
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        keys_filtered = keys
        if include:
            keys_filtered = [
                k for k in keys_filtered if any(re.search(p, k) for p in include)
            ]
        if exclude:
            keys_filtered = [
                k for k in keys_filtered if not any(re.search(p, k) for p in exclude)
            ]
        key_count = len(keys_filtered)
        key_set = set(keys)
        bases_map: Dict[str, Dict[str, str]] = {}
        for key in keys:
            parts = lora_key_parts(key)
            if parts is None:
                continue
            base, kind = parts
            entry = bases_map.setdefault(base, {})
            entry[kind] = key
        bases = sorted(bases_map.keys())
        if include:
            bases = [b for b in bases if any(re.search(p, b) for p in include)]
        if exclude:
            bases = [b for b in bases if not any(re.search(p, b) for p in exclude)]
        modules = []
        norms = []
        for base in bases:
            if timeout_s is not None and (time.time() - start) > timeout_s:
                break
            entry = bases_map.get(base, {})
            if "A" not in entry or "B" not in entry:
                continue
            a = handle.get_tensor(entry["A"])
            b = handle.get_tensor(entry["B"])
            rank = a.shape[0] if a.ndim == 2 else None
            dtype = str(a.dtype)
            alpha_present = any(
                candidate in key_set
                for candidate in [
                    f"{base}.alpha",
                    f"{base}.lora_alpha",
                    f"{base}alpha",
                    f"{base}lora_alpha",
                ]
            )
            sparsity = None
            if not fast and a.numel() > 0 and b.numel() > 0:
                zeros = (a == 0).sum().item() + (b == 0).sum().item()
                sparsity = zeros / float(a.numel() + b.numel())
                delta = b @ a
                norm = torch.linalg.vector_norm(delta).item()
                norms.append((base, norm))
            modules.append(
                {
                    "module": base,
                    "rank": rank,
                    "dtype": dtype,
                    "alpha_present": alpha_present,
                    "sparsity": sparsity,
                }
            )
        norms.sort(key=lambda item: item[1], reverse=True)
        return {
            "key_count": key_count,
            "lora_module_count": len(modules),
            "modules": modules,
            "top_norm_layers": [
                {"module": name, "norm": value} for name, value in norms[:top_n]
            ],
            "timed_out": (timeout_s is not None and (time.time() - start) > timeout_s),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chimera")
    subparsers = parser.add_subparsers(dest="command", required=True)
    merge_parser = subparsers.add_parser("merge")
    merge_parser.add_argument("inputs", nargs="+")
    merge_parser.add_argument("--output", required=True)
    merge_parser.add_argument("--config")
    merge_parser.add_argument(
        "--method",
        default=None,
        choices=[
            "linear",
            "task_arithmetic",
            "ties",
            "dare_linear",
            "dare_ties",
            "della_linear",
            "della",
            "slerp",
            "nuslerp",
            "multislerp",
            "cat",
            "svd",
            "ties_svd",
            "dare_linear_svd",
            "dare_ties_svd",
            "magnitude_prune",
            "magnitude_prune_svd",
            "adaptive",
        ],
    )
    merge_parser.add_argument("--weights")
    merge_parser.add_argument("--normalize", action="store_true")
    merge_parser.add_argument("--density", default="0.2")
    merge_parser.add_argument(
        "--majority-sign-method", default="total", choices=["total", "frequency"]
    )
    merge_parser.add_argument("--seed", type=int, default=42)
    merge_parser.add_argument("--lambda", dest="lambda_", type=float, default=1.0)
    merge_parser.add_argument("--t", type=float, default=0.5)
    merge_parser.add_argument("--epsilon", type=float, default=0.5)
    merge_parser.add_argument("--include")
    merge_parser.add_argument("--exclude")
    merge_parser.add_argument("--union", action="store_true")
    merge_parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    merge_parser.add_argument(
        "--output-dtype", choices=["float16", "bfloat16", "float32"]
    )
    merge_parser.add_argument("--svd-rank", type=int)
    merge_parser.add_argument("--list-keys", action="store_true")
    merge_parser.add_argument("--auto-strength", action="store_true")
    merge_parser.add_argument("--report", action="store_true")
    apply_parser = subparsers.add_parser("apply")
    apply_parser.add_argument("inputs", nargs="+")
    apply_parser.add_argument("--base", required=True)
    apply_parser.add_argument("--output", required=True)
    apply_parser.add_argument("--weights")
    apply_parser.add_argument("--normalize", action="store_true")
    apply_parser.add_argument(
        "--method",
        default=None,
        choices=[
            "linear",
            "task_arithmetic",
            "ties",
            "dare_linear",
            "dare_ties",
            "della_linear",
            "della",
            "slerp",
            "nuslerp",
            "multislerp",
            "cat",
            "svd",
            "ties_svd",
            "dare_linear_svd",
            "dare_ties_svd",
            "magnitude_prune",
            "magnitude_prune_svd",
            "adaptive",
        ],
    )
    apply_parser.add_argument("--density", default="0.2")
    apply_parser.add_argument(
        "--majority-sign-method", default="total", choices=["total", "frequency"]
    )
    apply_parser.add_argument("--seed", type=int, default=42)
    apply_parser.add_argument("--lambda", dest="lambda_", type=float, default=1.0)
    apply_parser.add_argument("--t", type=float, default=0.5)
    apply_parser.add_argument("--epsilon", type=float, default=0.5)
    apply_parser.add_argument("--include")
    apply_parser.add_argument("--exclude")
    apply_parser.add_argument("--union", action="store_true")
    apply_parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    apply_parser.add_argument(
        "--output-dtype", choices=["float16", "bfloat16", "float32"]
    )
    apply_parser.add_argument("--base-replace", action="append")
    apply_parser.add_argument("--add-prefix", default="")
    apply_parser.add_argument("--strip-prefix", default="")
    apply_parser.add_argument("--scale", type=float, default=1.0)
    apply_parser.add_argument("--auto-strength", action="store_true")
    apply_parser.add_argument("--report", action="store_true")
    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument("--base", required=True)
    extract_parser.add_argument("--tuned", required=True)
    extract_parser.add_argument("--output", required=True)
    extract_parser.add_argument("--svd-rank", type=int)
    extract_parser.add_argument("--include")
    extract_parser.add_argument("--exclude")
    extract_parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    extract_parser.add_argument(
        "--output-dtype", choices=["float16", "bfloat16", "float32"]
    )
    extract_parser.add_argument("--prefix", default="")
    convert_parser = subparsers.add_parser("convert")
    convert_parser.add_argument("--input", required=True)
    convert_parser.add_argument("--output", required=True)
    convert_parser.add_argument("--add-prefix", default="")
    convert_parser.add_argument("--strip-prefix", default="")
    convert_parser.add_argument("--replace", action="append")
    convert_parser.add_argument("--transpose", default="")
    convert_parser.add_argument("--rename-lora", action="store_true")
    convert_parser.add_argument("--preset", choices=["peft", "kohya", "diffusers"])
    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--input", required=True)
    inspect_parser.add_argument("--top-n", type=int, default=5)
    inspect_parser.add_argument("--include")
    inspect_parser.add_argument("--exclude")
    inspect_parser.add_argument("--format", choices=["json", "text"], default="json")
    inspect_parser.add_argument("--fast", action="store_true")
    inspect_parser.add_argument("--timeout", type=float, default=30.0)
    check_parser = subparsers.add_parser("check")
    check_parser.add_argument("inputs", nargs="+")
    rank_parser = subparsers.add_parser("rank-sweep")
    rank_parser.add_argument("--input", required=True)
    rank_parser.add_argument("--ranks", required=True)
    rank_parser.add_argument("--include")
    rank_parser.add_argument("--exclude")
    rank_parser.add_argument("--format", choices=["json", "text"], default="json")
    conflict_parser = subparsers.add_parser("conflicts")
    conflict_parser.add_argument("inputs", nargs="+")
    conflict_parser.add_argument("--include")
    conflict_parser.add_argument("--exclude")
    conflict_parser.add_argument("--format", choices=["json", "text"], default="json")
    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("inputs", nargs="+")
    search_parser.add_argument("--grid", default="")
    search_parser.add_argument("--samples", type=int, default=0)
    search_parser.add_argument("--seed", type=int, default=42)
    search_parser.add_argument("--scorer", default="chimera.cli:default_scorer")
    search_parser.add_argument("--output-config")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "merge":
        loaded = [load_state_dict_with_metadata(p) for p in args.inputs]
        adapters = [item[0] for item in loaded]
        metas = tuple(item[1] for item in loaded)
        config = merge_config_from_args(args, args.inputs)
        lora_only_methods = {
            "cat",
            "svd",
            "ties_svd",
            "dare_linear_svd",
            "dare_ties_svd",
            "magnitude_prune",
            "magnitude_prune_svd",
        }
        if config.method in lora_only_methods:
            merged = merge_loras_lora(adapters, config, args.list_keys)
        else:
            merged = merge_loras_generic(adapters, config, args.list_keys)
        if not args.list_keys:
            metadata = merge_metadata(metas)
            metadata["chimera.method"] = config.method
            save_state_dict(args.output, merged, metadata=metadata)
        return 0
    if args.command == "apply":
        loaded = [load_state_dict_with_metadata(p) for p in args.inputs]
        adapters = [item[0] for item in loaded]
        base, base_meta = load_state_dict_with_metadata(args.base)
        config = merge_config_from_args(args, args.inputs)
        base_replace = parse_replace_list(args.base_replace)
        output = apply_lora_to_base(
            base,
            adapters,
            config,
            base_replace,
            args.add_prefix,
            args.strip_prefix,
            args.scale,
        )
        metadata = dict(base_meta)
        metadata["chimera.method"] = config.method
        save_state_dict(args.output, output, metadata=metadata)
        return 0
    if args.command == "extract":
        base, base_meta = load_state_dict_with_metadata(args.base)
        tuned, tuned_meta = load_state_dict_with_metadata(args.tuned)
        config = merge_config_from_args(args, [args.base, args.tuned])
        output = extract_lora_from_models(base, tuned, config, args.prefix)
        metadata = merge_metadata((base_meta, tuned_meta))
        metadata["chimera.method"] = "extract"
        save_state_dict(args.output, output, metadata=metadata)
        return 0
    if args.command == "convert":
        state, meta = load_state_dict_with_metadata(args.input)
        add_prefix = args.add_prefix
        strip_prefix = args.strip_prefix
        replace = parse_replace_list(args.replace)
        transpose_patterns = parse_regex_list(args.transpose)
        if args.preset:
            (
                preset_add,
                preset_strip,
                preset_replace,
                preset_transpose,
                preset_rename,
            ) = preset_transform(args.preset)
            add_prefix = f"{preset_add}{add_prefix}"
            strip_prefix = strip_prefix or preset_strip
            replace = preset_replace + replace
            transpose_patterns = preset_transpose + transpose_patterns
            if preset_rename:
                args.rename_lora = True
        output = convert_state_dict(
            state,
            add_prefix,
            strip_prefix,
            replace,
            transpose_patterns,
            args.rename_lora,
        )
        meta["chimera.convert"] = args.preset or "custom"
        save_state_dict(args.output, output, metadata=meta)
        return 0
    if args.command == "inspect":
        include = parse_regex_list(args.include)
        exclude = parse_regex_list(args.exclude)
        if args.input.endswith(".safetensors"):
            report = inspect_safetensors(
                args.input,
                args.top_n,
                include,
                exclude,
                args.fast,
                None if args.timeout == 0 else args.timeout,
            )
        else:
            state, _ = load_state_dict_with_metadata(args.input)
            report = inspect_adapter(state, args.top_n, include, exclude)
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(json.dumps(report, indent=2))
        return 0
    if args.command == "check":
        loaded = [load_state_dict_with_metadata(p) for p in args.inputs]
        states = [item[0] for item in loaded]
        ok, errors, warnings = check_adapter(states)
        if warnings:
            print(json.dumps({"warnings": warnings}, indent=2))
        if not ok:
            print(json.dumps({"errors": errors}, indent=2))
            return 1
        return 0
    if args.command == "rank-sweep":
        state, _ = load_state_dict_with_metadata(args.input)
        ranks = parse_rank_list(args.ranks)
        report = rank_sweep(
            state,
            ranks,
            parse_regex_list(args.include),
            parse_regex_list(args.exclude),
        )
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(json.dumps(report, indent=2))
        return 0
    if args.command == "conflicts":
        loaded = [load_state_dict_with_metadata(p) for p in args.inputs]
        states = [item[0] for item in loaded]
        report = conflict_diagnostics(
            states,
            parse_regex_list(args.include),
            parse_regex_list(args.exclude),
        )
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(json.dumps(report, indent=2))
        return 0
    if args.command == "search":
        loaded = [load_state_dict_with_metadata(p) for p in args.inputs]
        states = [item[0] for item in loaded]
        grid = parse_float_list(args.grid)
        scorer = load_scorer(args.scorer)
        report = merge_search(states, grid, args.samples, args.seed, scorer)
        if args.output_config and report["best_weights"] is not None:
            config_out = {
                "method": "linear",
                "weights": report["best_weights"],
            }
            with open(args.output_config, "w", encoding="utf-8") as handle:
                json.dump(config_out, handle, indent=2)
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
