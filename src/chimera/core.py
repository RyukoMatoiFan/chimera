import math
import re
import sys
import time
import warnings
from itertools import product

from .io import open_state
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch


@dataclass
class KeyRule:
    pattern: str
    weights: Optional[List[float]]
    normalize: Optional[bool]
    method: Optional[str] = None
    density: Optional[float] = None
    majority_sign_method: Optional[str] = None
    svd_rank: Optional[int] = None
    t: Optional[float] = None
    epsilon: Optional[float] = None
    lambda_: Optional[float] = None


@dataclass
class MergeConfig:
    method: str
    weights: List[float]
    normalize: bool
    density: float
    majority_sign_method: str
    seed: int
    lambda_: float
    t: float
    epsilon: float
    include: List[str]
    exclude: List[str]
    union: bool
    dtype: torch.dtype
    output_dtype: torch.dtype
    per_key_rules: List[KeyRule]
    svd_rank: Optional[int]
    auto_strength: bool = False
    report: bool = False
    space: str = "auto"


def parse_weights(text: str, count: int) -> List[float]:
    if text is None:
        return [1.0] * count
    parts = [p.strip() for p in text.split(",") if p.strip()]
    values = [float(p) for p in parts]
    if len(values) != count:
        raise ValueError("weights count must match number of inputs")
    return values


def parse_weights_list(values: Optional[Sequence[float]], count: int) -> List[float]:
    if values is None:
        return [1.0] * count
    if len(values) != count:
        raise ValueError("weights count must match number of inputs")
    return [float(v) for v in values]


def parse_regex_list(text: Optional[str]) -> List[str]:
    if not text:
        return []
    parts = [p.strip() for p in text.split(",") if p.strip()]
    for p in parts:
        re.compile(p)
    return parts


def parse_replace_list(values: Optional[Sequence[str]]) -> List[Tuple[str, str]]:
    if not values:
        return []
    pairs = []
    for value in values:
        if "=" not in value:
            raise ValueError("replace entries must be pattern=replacement")
        pattern, repl = value.split("=", 1)
        re.compile(pattern)
        pairs.append((pattern, repl))
    return pairs


DTYPES = ("float16", "bfloat16", "float32", "float8_e4m3fn", "float8_e5m2")


def parse_dtype(name: Optional[str]) -> torch.dtype:
    key = (name or "float32").lower()
    if key not in DTYPES or not hasattr(torch, key):
        raise ValueError(f"unsupported dtype: {key}")
    return getattr(torch, key)


def normalize_weights(weights: List[float], normalize: bool) -> List[float]:
    if not normalize:
        return weights
    total = sum(weights)
    if total == 0:
        return weights
    return [w / total for w in weights]


def linear_merge(
    tensors: List[torch.Tensor], weights: List[float], normalize: bool
) -> torch.Tensor:
    ws = normalize_weights(weights, normalize)
    out = torch.zeros_like(tensors[0])
    for t, w in zip(tensors, ws):
        out = out + t * w
    return out


def task_arithmetic_merge(
    tensors: List[torch.Tensor], weights: List[float], normalize: bool, lambda_: float
) -> torch.Tensor:
    merged = linear_merge(tensors, weights, normalize)
    return merged * lambda_


def trim_topk(tensor: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0:
        return tensor
    flat = tensor.flatten()
    k = max(1, int(flat.numel() * density))
    if k >= flat.numel():
        return tensor
    values = flat.abs()
    threshold = torch.topk(values, k, largest=True, sorted=False).values.min()
    mask = values >= threshold
    return (flat * mask).reshape(tensor.shape)


def sign_consensus(
    tensors: List[torch.Tensor], majority_sign_method: str
) -> torch.Tensor:
    stacked = torch.stack([t.sign() for t in tensors], dim=0)
    if majority_sign_method == "frequency":
        votes = stacked.sum(dim=0)
    else:
        mags = torch.stack([t.abs() for t in tensors], dim=0)
        votes = (stacked * mags).sum(dim=0)
    return votes.sign()


def ties_merge(
    tensors: List[torch.Tensor],
    weights: List[float],
    normalize: bool,
    density: float,
    majority_sign_method: str,
    lambda_: float = 1.0,
) -> torch.Tensor:
    ws = normalize_weights(weights, normalize)
    weighted = [t * w for t, w in zip(tensors, ws)]
    trimmed = [trim_topk(t, density) for t in weighted]
    consensus = sign_consensus(trimmed, majority_sign_method)
    stacked = torch.stack(trimmed, dim=0)
    sign_mask = (stacked.sign() == consensus).to(stacked.dtype)
    masked = stacked * sign_mask
    denom = sign_mask.sum(dim=0)
    denom = torch.where(denom == 0, torch.ones_like(denom), denom)
    return lambda_ * masked.sum(dim=0) / denom


def dare_prune(
    tensor: torch.Tensor, density: float, generator: torch.Generator
) -> torch.Tensor:
    if density >= 1.0:
        return tensor
    if density <= 0:
        return torch.zeros_like(tensor)
    mask = torch.rand(tensor.shape, generator=generator, device=generator.device).to(tensor.device) < density
    scaled = torch.where(mask, tensor / density, torch.zeros_like(tensor))
    return scaled


def dare_linear_merge(
    tensors: List[torch.Tensor],
    weights: List[float],
    normalize: bool,
    density: float,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=tensors[0].device).manual_seed(seed)
    pruned = [dare_prune(t, density, gen) for t in tensors]
    return linear_merge(pruned, weights, normalize)


def dare_ties_merge(
    tensors: List[torch.Tensor],
    weights: List[float],
    normalize: bool,
    density: float,
    majority_sign_method: str,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=tensors[0].device).manual_seed(seed)
    pruned = [dare_prune(t, density, gen) for t in tensors]
    return ties_merge(
        pruned,
        weights,
        normalize,
        density=1.0,
        majority_sign_method=majority_sign_method,
    )


def magprune(
    tensor: torch.Tensor,
    density: float,
    epsilon: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if density >= 1.0:
        return tensor
    mag = tensor.abs()
    if mag.max() == 0:
        return torch.zeros_like(tensor)
    scaled = mag.pow(epsilon)
    mean = scaled.mean()
    if mean == 0:
        return torch.zeros_like(tensor)
    p_keep = (scaled / mean) * density
    p_keep = torch.clamp(p_keep, 0.0, 1.0)
    keep = torch.rand(tensor.shape, generator=generator, device=generator.device).to(tensor.device) < p_keep
    safe = torch.where(p_keep == 0, torch.ones_like(p_keep), p_keep)
    return torch.where(keep, tensor / safe, torch.zeros_like(tensor))


def della_linear_merge(
    tensors: List[torch.Tensor],
    weights: List[float],
    normalize: bool,
    density: float,
    epsilon: float,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=tensors[0].device).manual_seed(seed)
    pruned = [magprune(t, density, epsilon, gen) for t in tensors]
    return linear_merge(pruned, weights, normalize)


def della_ties_merge(
    tensors: List[torch.Tensor],
    weights: List[float],
    normalize: bool,
    density: float,
    majority_sign_method: str,
    epsilon: float,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=tensors[0].device).manual_seed(seed)
    pruned = [magprune(t, density, epsilon, gen) for t in tensors]
    return ties_merge(
        pruned,
        weights,
        normalize,
        density=1.0,
        majority_sign_method=majority_sign_method,
    )


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    a, b = a.float(), b.float()
    na, nb = a.norm(), b.norm()
    if na == 0 or nb == 0:
        return (1 - t) * a + t * b
    dot = ((a / na) * (b / nb)).sum().clamp(-1, 1)
    if dot.abs() >= 1 - 1e-6:
        return (1 - t) * a + t * b
    omega = torch.acos(dot)
    so = torch.sin(omega)
    out = (torch.sin((1.0 - t) * omega) / so) * a + (torch.sin(t * omega) / so) * b
    return out


def nuslerp_merge(tensors: List[torch.Tensor], weights: List[float]) -> torch.Tensor:
    if len(tensors) != 2:
        raise ValueError("nuslerp requires exactly 2 inputs")
    w1, w2 = weights
    total = w1 + w2
    if total == 0:
        t = 0.5
    else:
        t = w2 / total
    return slerp(tensors[0], tensors[1], t)


def multislerp_merge(
    tensors: List[torch.Tensor], weights: List[float], normalize: bool
) -> torch.Tensor:
    ws = normalize_weights(weights, normalize)
    flats = [t.float().reshape(-1) for t in tensors]
    norms = [f.norm() + 1e-8 for f in flats]
    unit = [f / n for f, n in zip(flats, norms)]
    mean = sum(u * w for u, w in zip(unit, ws))
    mean_norm = mean.norm() + 1e-8
    mean_unit = mean / mean_norm
    scale = sum(n * w for n, w in zip(norms, ws))
    merged = mean_unit * scale
    return merged.reshape(tensors[0].shape)


def sample_conflict_ratio(
    a: torch.Tensor, b: torch.Tensor, max_samples: int = 100_000, seed: int = 42
) -> float:
    a_flat = a.flatten()
    b_flat = b.flatten()
    n = a_flat.numel()
    if n == 0:
        return 0.0
    if n > max_samples:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randint(0, n, (max_samples,), generator=gen)
        a_flat = a_flat[idx]
        b_flat = b_flat[idx]
    overlap = (a_flat != 0) & (b_flat != 0)
    overlap_count = overlap.sum().item()
    if overlap_count == 0:
        return 0.0
    sign_mismatch = ((a_flat.sign() != b_flat.sign()) & overlap).sum().item()
    return sign_mismatch / overlap_count


def estimate_density(
    tensors: List[torch.Tensor],
    max_samples_per_tensor: int = 1000,
    seed: int = 42,
) -> float:
    samples = []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for t in tensors:
        flat = t.float().flatten().abs()
        n = flat.numel()
        if n == 0:
            continue
        if n > max_samples_per_tensor:
            idx = torch.randint(0, n, (max_samples_per_tensor,), generator=gen)
            flat = flat[idx]
        samples.append(flat)
    if not samples:
        return 0.5
    all_samples = torch.cat(samples)
    max_val = all_samples.max().item()
    if max_val == 0:
        return 0.5
    noise_floor = max_val * 0.1
    density = (all_samples > noise_floor).float().mean().item()
    return max(0.1, min(0.9, density))


def compute_auto_strengths(
    adapters: List[Dict[str, torch.Tensor]],
    weights: List[float],
    keys: List[str],
    dtype: torch.dtype,
) -> Tuple[List[float], str]:
    selected = set(keys)
    raw_l2 = []
    for adapter in adapters:
        mapping = collect_lora_bases(adapter)
        norms = []
        if mapping:
            for base, entry in mapping.items():
                if base in selected or selected.intersection(entry.values()):
                    delta = lora_delta(*_pair(adapter, entry))
                    norms.append(delta.norm().item())
        else:
            norms = [adapter[k].float().norm().item() for k in keys if k in adapter]
        raw_l2.append(sum(norms) / max(1, len(norms)))
    effective = [abs(w) * n for w, n in zip(weights, raw_l2)]
    current_energy = math.sqrt(sum(e * e for e in effective))
    reference_energy = max(effective) if effective else 0.0
    if current_energy == 0:
        return list(weights), "no scaling needed (zero energy)"
    scale = reference_energy / current_energy
    new_weights = [w * scale for w in weights]
    reasoning = (
        f"auto-strength: raw_l2={[round(n, 4) for n in raw_l2]}, "
        f"effective={[round(e, 4) for e in effective]}, "
        f"scale={scale:.4f}, "
        f"weights {[round(w, 4) for w in weights]} -> {[round(w, 4) for w in new_weights]}"
    )
    return new_weights, reasoning


def extract_block_name(key: str) -> str:
    cleaned = key
    for prefix in ("lora_unet_", "lora_te_", "transformer.", "text_encoder."):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    match = re.search(r"([a-zA-Z_]+)\.(\d+)", cleaned)
    if match:
        return f"{match.group(1)}.{match.group(2)}"
    parts = re.split(r"[._]", cleaned)
    noise_words = {"weight", "lora", "A", "B", "alpha", "down", "up"}
    filtered = [p for p in parts if p and p not in noise_words]
    return ".".join(filtered[:3]) if filtered else key


@dataclass
class AdaptiveDecision:
    key: str
    method: str
    density: float
    majority_sign_method: str
    conflict_ratio: float
    magnitude_ratio: float
    n_contributing: int
    reasoning: str


def adaptive_select_for_key(
    tensors: List[torch.Tensor],
    weights: List[float],
    key: str,
    seed: int = 42,
) -> AdaptiveDecision:
    contributing = [
        t.float() * w for t, w in zip(tensors, weights) if w and t.float().any()
    ]
    n = len(contributing)
    if n <= 1:
        return AdaptiveDecision(
            key=key,
            method="linear",
            density=1.0,
            majority_sign_method="total",
            conflict_ratio=0.0,
            magnitude_ratio=0.0,
            n_contributing=n,
            reasoning=f"{n} contributor(s) -> linear",
        )
    conflicts = []
    for i in range(len(contributing)):
        for j in range(i + 1, len(contributing)):
            conflicts.append(
                sample_conflict_ratio(contributing[i], contributing[j], seed=seed)
            )
    avg_conflict = sum(conflicts) / max(1, len(conflicts))
    norms = [torch.linalg.vector_norm(t).item() for t in contributing]
    max_norm = max(norms) if norms else 0.0
    min_norm = min(norms) if norms else 0.0
    mag_ratio = max_norm / min_norm if min_norm > 0 else 0.0

    if avg_conflict <= 0.25:
        return AdaptiveDecision(
            key=key,
            method="linear",
            density=1.0,
            majority_sign_method="total",
            conflict_ratio=avg_conflict,
            magnitude_ratio=mag_ratio,
            n_contributing=n,
            reasoning=f"conflict={avg_conflict:.3f}<=0.25 -> linear",
        )
    sign_method = "total" if mag_ratio > 2.0 else "frequency"
    density = estimate_density(contributing, seed=seed)
    return AdaptiveDecision(
        key=key,
        method="ties",
        density=density,
        majority_sign_method=sign_method,
        conflict_ratio=avg_conflict,
        magnitude_ratio=mag_ratio,
        n_contributing=n,
        reasoning=f"conflict={avg_conflict:.3f}>0.25 -> ties(sign={sign_method}, density={density:.2f})",
    )


def build_merge_report(
    decisions: List[AdaptiveDecision],
    adapter_stats: Optional[List[Dict[str, object]]] = None,
    auto_strength_info: Optional[str] = None,
) -> str:
    lines = ["=" * 60, "CHIMERA MERGE REPORT", "=" * 60, ""]

    if adapter_stats:
        lines.append("--- Adapter Stats ---")
        for i, stats in enumerate(adapter_stats):
            lines.append(
                f"  Adapter {i}: L2={stats.get('mean_l2', 0):.4f}, keys={stats.get('key_count', 0)}"
            )
        lines.append("")

    if auto_strength_info:
        lines.append("--- Auto-Strength ---")
        lines.append(f"  {auto_strength_info}")
        lines.append("")

    if decisions:
        block_map: Dict[str, List[AdaptiveDecision]] = {}
        for d in decisions:
            block = extract_block_name(d.key)
            block_map.setdefault(block, []).append(d)

        lines.append("--- Block Strategy Map ---")
        symbols = {"linear": "====", "ties": "####"}
        for block in sorted(block_map.keys()):
            methods_in_block = set(d.method for d in block_map[block])
            sym_parts = [symbols.get(m, "????") for m in sorted(methods_in_block)]
            lines.append(f"  {block:40s} {' '.join(sym_parts)} ({len(block_map[block])} keys)")
        lines.append("")

        method_counts: Dict[str, int] = {}
        for d in decisions:
            method_counts[d.method] = method_counts.get(d.method, 0) + 1
        lines.append("--- Strategy Counts ---")
        for method, count in sorted(method_counts.items()):
            lines.append(f"  {method}: {count}")
        lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)


def merge_tensor(
    tensors: List[torch.Tensor],
    config: MergeConfig,
    key="", decisions=None,
) -> torch.Tensor:
    if any(t.dtype != torch.float32 for t in tensors):
        tensors = [t.float() for t in tensors]
    method = config.method.removesuffix("_svd")
    if method == "adaptive":
        decision = adaptive_select_for_key(tensors, config.weights, key, config.seed)
        if decisions is not None:
            decisions.append(decision)
        method = decision.method
        config = replace(config, density=decision.density,
                         majority_sign_method=decision.majority_sign_method)
    if config.density == -1:
        config = replace(config, density=estimate_density(tensors, seed=config.seed))
    if method == "magnitude_prune":
        tensors = [trim_topk(t, config.density) for t in tensors]
        method = "linear"
    if method in {"svd", "cat"}:
        method = "linear"
    if method == "linear":
        return linear_merge(tensors, config.weights, config.normalize)
    if method == "task_arithmetic":
        return task_arithmetic_merge(
            tensors, config.weights, config.normalize, config.lambda_
        )
    if method == "ties":
        return ties_merge(
            tensors,
            config.weights,
            config.normalize,
            config.density,
            config.majority_sign_method,
            config.lambda_,
        )
    if method == "dare_linear":
        return dare_linear_merge(
            tensors, config.weights, config.normalize, config.density, config.seed
        )
    if method == "dare_ties":
        return config.lambda_ * dare_ties_merge(
            tensors,
            config.weights,
            config.normalize,
            config.density,
            config.majority_sign_method,
            config.seed,
        )
    if method == "della_linear":
        return della_linear_merge(
            tensors,
            config.weights,
            config.normalize,
            config.density,
            config.epsilon,
            config.seed,
        )
    if method == "della":
        return config.lambda_ * della_ties_merge(
            tensors,
            config.weights,
            config.normalize,
            config.density,
            config.majority_sign_method,
            config.epsilon,
            config.seed,
        )
    if method == "slerp":
        if len(tensors) != 2:
            raise ValueError("slerp requires exactly 2 inputs")
        return slerp(tensors[0], tensors[1], config.t)
    if method == "nuslerp":
        return nuslerp_merge(tensors, config.weights)
    if method == "multislerp":
        return multislerp_merge(tensors, config.weights, config.normalize)
    raise ValueError(f"unknown merge method: {method}")


def select_config_for_key(key: str, config: MergeConfig) -> MergeConfig:
    for rule in config.per_key_rules:
        if re.search(rule.pattern, key):
            overrides = {k: v for k, v in vars(rule).items()
                         if k != "pattern" and v is not None}
            return replace(config, **overrides)
    return config


def filter_keys(keys: List[str], include: List[str], exclude: List[str]) -> List[str]:
    if include:
        keys = [k for k in keys if any(re.search(p, k) for p in include)]
    if exclude:
        keys = [k for k in keys if not any(re.search(p, k) for p in exclude)]
    return keys


def resolve_keys(adapters: List[Dict[str, torch.Tensor]], union: bool) -> List[str]:
    if union:
        keys = set()
        for a in adapters:
            keys = keys.union(set(a.keys()))
        return sorted(keys)
    keys = set(adapters[0].keys())
    for a in adapters[1:]:
        keys = keys.intersection(set(a.keys()))
    return sorted(keys)


_FACTOR = re.compile(r"(?:^|\.)(?:lora_([aAbB])(?:\.([^.]+)\.weight|\.weight)?|lora_(down|up)(?:\.weight)?)$")
_ALPHA = re.compile(r"(?:^|\.)(?:lora_)?alpha$")
_AUX = re.compile(
    r"(?:^|\.)(?:dora_scale|lora_magnitude_vector|diff_b|diff|modules_to_save|"
    r"lora_[Bb](?:\.[^.]+)?\.bias|hada_[^.]*|lokr_[^.]*)(?:\.|$)"
)


def lora_key_parts(key: str) -> Optional[Tuple[str, str]]:
    match = _FACTOR.search(key)
    if match:
        kind, _, direction = match.groups()
        return key[:match.start()], kind.upper() if kind else {"down": "A", "up": "B"}[direction]
    match = _ALPHA.search(key)
    if match:
        return key[:match.start()], "alpha"
    return None


def collect_lora_bases(adapter):
    bases = {}
    for key in adapter.keys():
        if _AUX.search(key):
            continue
        parts = lora_key_parts(key)
        if parts:
            base, kind = parts
            entry = bases.setdefault(base, {})
            if kind in entry:
                raise ValueError(f"ambiguous {kind} keys for {base}: {entry[kind]}, {key}")
            entry[kind] = key
    return {base: entry for base, entry in bases.items() if "A" in entry or "B" in entry}


def resolve_lora_bases(adapters, union):
    return resolve_keys([collect_lora_bases(a) for a in adapters], union)


def _delta_shape(a, b):
    if a.ndim not in (2, 4) or b.ndim != a.ndim or not a.numel() or not b.numel():
        raise ValueError("expected nonempty 2D or Conv2d factors")
    if a.shape[0] != b.shape[1]:
        raise ValueError("rank mismatch")
    kernel = a.shape[2:]
    if a.ndim == 4 and b.shape[2:] != (1, 1):
        if kernel not in ((1, 1), b.shape[2:]):
            raise ValueError("kernel mismatch")
        kernel = b.shape[2:]
    return (b.shape[0], a.shape[1], *kernel)


def _pair(state, entry, dtype=None):
    if "A" not in entry or "B" not in entry:
        raise ValueError(f"missing pair for {next(iter(entry.values()))}")
    a, b = state[entry["A"]], state[entry["B"]]
    _delta_shape(a, b)
    if _FACTOR.search(entry["A"])[2] != _FACTOR.search(entry["B"])[2]:
        raise ValueError("mismatched adapter names")
    if dtype is not None:
        a, b = a.to(dtype), b.to(dtype)
    if "alpha" in entry:
        alpha = state[entry["alpha"]]
        if alpha.numel() != 1 or not math.isfinite(alpha.item()):
            raise ValueError(f"invalid alpha: {entry['alpha']}")
        b = b.float() * (alpha.item() / a.shape[0])
    return a, b


def _group(adapters, maps, base, dtype=None):
    pairs = [_pair(state, m[base], dtype) if base in m else (torch.empty(0), torch.empty(0))
             for state, m in zip(adapters, maps)]
    if len({_delta_shape(a, b) for a, b in pairs if a.numel()}) > 1:
        raise ValueError(f"shape mismatch for base {base}")
    return pairs


def build_lora_pairs(adapters, bases, dtype):
    maps = [collect_lora_bases(a) for a in adapters]
    return {base: _group(adapters, maps, base, dtype) for base in bases}


def lora_delta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    shape = _delta_shape(a, b)
    a, b = a.float(), b.float()
    if b.ndim == 4 and b.shape[2:] != (1, 1):
        return torch.einsum("orhw,rihw->oihw", b, a)
    return (b.flatten(1) @ a.flatten(1)).reshape(shape)


def svd_factor(delta: torch.Tensor, rank: Optional[int]):
    if delta.ndim not in (2, 4):
        raise ValueError("expected a matrix or Conv2d kernel")
    u, s, vh = torch.linalg.svd(delta.float().flatten(1), full_matrices=False)
    r = s.numel() if rank is None else min(rank, s.numel())
    if r <= 0:
        raise ValueError("svd_rank must be >= 1")
    root = s[:r].sqrt()
    a = (root[:, None] * vh[:r]).reshape(r, *delta.shape[1:])
    b = u[:, :r] * root
    b = b.contiguous()
    return a.contiguous(), b[:, :, None, None] if delta.ndim == 4 else b


def lora_output_keys(base: str) -> Tuple[str, str]:
    clean = base.rstrip(".")
    return f"{clean}.lora_A.weight", f"{clean}.lora_B.weight"


def lora_deltas_from_pairs(pairs):
    deltas = [lora_delta(a, b) if a.numel() else None for a, b in pairs]
    ref = next((d for d in deltas if d is not None), None)
    if ref is None or any(d is not None and d.shape != ref.shape for d in deltas):
        raise ValueError("missing or incompatible LoRA deltas")
    return [torch.zeros_like(ref) if d is None else d for d in deltas]


def lora_cat_merge(pairs, weights, normalize):
    downs, ups = [], []
    for (a, b), w in zip(pairs, normalize_weights(weights, normalize)):
        if not a.numel():
            continue
        if b.ndim == 4 and b.shape[2:] != (1, 1):
            a, b = svd_factor(lora_delta(a, b), None)
        downs.append(a.float() * w)
        ups.append(b.float())
    return torch.cat(downs), torch.cat(ups, dim=1)


def lora_delta_merge(pairs, config, method, key="", decisions=None):
    if method == "cat":
        return lora_cat_merge(pairs, config.weights, config.normalize)
    delta = merge_tensor(lora_deltas_from_pairs(pairs), replace(config, method=method),
                     key, decisions if decisions is not None else [])
    rank = config.svd_rank
    if rank is None:
        rank = max(a.shape[0] for a, _ in pairs)
    return svd_factor(delta, rank)


def _requires_delta(method):
    return method in {"svd", "cat"} or method.endswith("_svd")


def _prepare(adapters, config, allow_generic=False):
    maps = [collect_lora_bases(a) for a in adapters]
    for adapter in adapters:
        for key in adapter:
            if _AUX.search(key):
                warnings.warn(f"Skipping unsupported auxiliary tensor {key}", stacklevel=2)
    bases = filter_keys(resolve_keys(maps, config.union), config.include, config.exclude)
    extras = []
    if allow_generic:
        extras = [k for k in filter_keys(resolve_keys(adapters, config.union),
                                         config.include, config.exclude)
                  if not lora_key_parts(k) and not _AUX.search(k)]
    if not bases and not extras:
        if not any(maps) and any(_AUX.search(k) for state in adapters for k in state):
            return maps, [], [], config, None
        raise ValueError("no shared supported tensors across inputs")
    info = None
    if config.auto_strength:
        weights, info = compute_auto_strengths(adapters, config.weights, bases or extras, config.dtype)
        config = replace(config, weights=weights)
    return maps, bases, extras, config, info


def _report(config, decisions, info):
    if config.report:
        print(build_merge_report(decisions, auto_strength_info=info), file=sys.stderr)


def _merge(adapters, config, list_keys, *, delta_only):
    if config.space not in {"auto", "delta", "factor"}:
        raise ValueError("unknown merge space")
    maps, bases, extras, config, info = _prepare(
        adapters, config, not delta_only and not _requires_delta(config.method)
        and config.space != "delta"
    )
    output, decisions = {}, []
    for base in bases:
        entries = [m[base] for m in maps if base in m]
        if any("A" not in e or "B" not in e for e in entries):
            raise ValueError(f"missing pair for {base}")
        ak, bk = entries[0]["A"], entries[0]["B"]
        alpha = next((e["alpha"] for e in entries if "alpha" in e), None)
        if list_keys:
            print(ak, bk, sep="\n")
            if alpha:
                print(alpha)
            continue
        pairs = _group(adapters, maps, base, config.dtype)
        cfg = select_config_for_key(base, config)
        factor_configs = [select_config_for_key(k, config) for k in (ak, bk)]
        if cfg is config:
            cfg = next((rule for rule in factor_configs if _requires_delta(rule.method)
                        and rule is not config), config)
        shapes = {(a.shape, b.shape) for a, b in pairs if a.numel()}
        conventions = {(e["A"], e["B"]) for e in entries}
        incompatible = len(shapes) > 1 or len(conventions) > 1
        if cfg.space == "factor" and len(shapes) > 1:
            raise ValueError(f"factor space requires matching ranks and shapes for {base}")
        if (delta_only or _requires_delta(cfg.method) or cfg.space == "delta"
                or (cfg.space == "auto" and incompatible)):
            a, b = lora_delta_merge(pairs, cfg, cfg.method, base, decisions)
        else:
            factors = []
            for key, column, factor_cfg in zip((ak, bk), zip(*pairs), factor_configs):
                ref = next(t for t in column if t.numel())
                tensors = [t if t.numel() else torch.zeros_like(ref) for t in column]
                factors.append(merge_tensor(tensors, cfg if factor_cfg is config else factor_cfg, key, decisions))
            a, b = factors
        output[ak], output[bk] = a.to(cfg.output_dtype), b.to(cfg.output_dtype)
        if alpha:
            output[alpha] = a.new_tensor(float(a.shape[0]), dtype=torch.float32)
    for key in extras:
        if list_keys:
            print(key)
            continue
        cfg = select_config_for_key(key, config)
        ref = next(a[key] for a in adapters if key in a)
        tensors = [a[key].to(cfg.dtype).float() if key in a else torch.zeros_like(ref, dtype=torch.float32)
                   for a in adapters]
        if any(t.shape != ref.shape for t in tensors):
            raise ValueError(f"shape mismatch for {key}")
        output[key] = merge_tensor(tensors, cfg, key, decisions).to(cfg.output_dtype)
    _report(config, decisions, info)
    return output


def merge_loras_generic(adapters, config, list_keys=False):
    return _merge(adapters, config, list_keys, delta_only=False)


def merge_loras_lora(adapters, config, list_keys=False):
    return _merge(adapters, config, list_keys, delta_only=True)


def apply_lora_to_base(base, adapters, config, base_replace, add_prefix, strip_prefix, scale):
    maps, bases, _, config, info = _prepare(adapters, config)
    decisions, targets, output = [], {}, {}
    for name in bases:
        mapped = name.removeprefix(strip_prefix)
        for pattern, repl in base_replace:
            mapped = re.sub(pattern, repl, mapped)
        mapped = add_prefix + mapped
        if not mapped.endswith(".weight"):
            mapped += ".weight"
        targets.setdefault(mapped, []).append(name)
    with open_state(base) as (state, _):
        keys = state.keys()
        missing = targets.keys() - set(keys)
        if missing:
            raise ValueError(f"base weight not found for {sorted(missing)[0]}")
        for key in keys:
            value = state[key]
            if key not in targets:
                output[key] = value
                continue
            value = value.float()
            for name in targets[key]:
                cfg = select_config_for_key(name, config)
                pairs = _group(adapters, maps, name, cfg.dtype)
                delta = merge_tensor(lora_deltas_from_pairs(pairs), cfg, name, decisions)
                if cfg.method != "cat" and cfg.svd_rank is not None:
                    delta = lora_delta(*svd_factor(delta, cfg.svd_rank))
                if value.shape != delta.shape:
                    raise ValueError(f"base shape mismatch for {key}")
                value = value + delta * scale
            output[key] = value.to(config.output_dtype)
    _report(config, decisions, info)
    return output


def extract_lora_from_models(base, tuned, config, prefix):
    output = {}
    with open_state(base) as (original, _), open_state(tuned) as (trained, _):
        keys = sorted(set(original.keys()).intersection(trained.keys()))
        for key in filter_keys(keys, config.include, config.exclude):
            value = original[key]
            if value.ndim not in (2, 4):
                continue
            other = trained[key]
            if other.shape != value.shape:
                raise ValueError(f"shape mismatch for {key}")
            a, b = svd_factor(other.to(config.dtype).float() - value.to(config.dtype).float(), config.svd_rank)
            ak, bk = lora_output_keys(prefix + key.removesuffix(".weight"))
            output[ak], output[bk] = a.to(config.output_dtype), b.to(config.output_dtype)
    if not output:
        raise ValueError("no shared matrix or Conv2d weights")
    return output


def convert_state_dict(
    state: Dict[str, torch.Tensor],
    add_prefix: str,
    strip_prefix: str,
    replace: List[Tuple[str, str]],
    transpose_patterns: List[str],
    rename_lora: bool,
) -> Dict[str, torch.Tensor]:
    output: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        new_key = key
        if strip_prefix and new_key.startswith(strip_prefix):
            new_key = new_key[len(strip_prefix) :]
        for pattern, repl in replace:
            new_key = re.sub(pattern, repl, new_key)
        if rename_lora:
            new_key = re.sub(
                r"(^|\.)lora_([ab])(?:\.weight)?$",
                lambda m: f"{m[1]}lora_{m[2].upper()}.weight", new_key,
            )
        new_key = f"{add_prefix}{new_key}"
        if new_key in output:
            raise ValueError(f"duplicate converted key: {new_key}")
        if any(re.search(p, new_key) for p in transpose_patterns):
            output[new_key] = value.transpose(0, 1).contiguous()
        else:
            output[new_key] = value
    return output


def preset_transform(
    preset: str,
) -> Tuple[str, str, List[Tuple[str, str]], List[str], bool]:
    if preset not in {"peft", "kohya", "diffusers"}:
        raise ValueError("unknown preset")
    replacements = []
    if preset == "diffusers":
        replacements.append((r"^base_model\.model\.", ""))
    if preset == "kohya":
        replacements.append((r"(^|\.)lora_alpha$", r"\1alpha"))
    for letter, direction in (("A", "down"), ("B", "up")):
        target = direction if preset == "kohya" else letter
        pattern = rf"(^|\.)lora_(?:[{letter}{letter.lower()}](?:\.[^.]+\.weight|\.weight)?|{direction}(?:\.weight)?)$"
        replacements.append((pattern, rf"\1lora_{target}.weight"))
    return "", "", replacements, [], False


def inspect_adapter(state, top_n, include, exclude, fast=False, timeout_s=None):
    start = time.monotonic()
    mapping = collect_lora_bases(state)
    selected = set(filter_keys(sorted(mapping), include or [], exclude or []))
    keys = []
    for key in state.keys():
        parts = lora_key_parts(key)
        if parts and parts[0] in mapping:
            if parts[0] in selected:
                keys.append(key)
        elif filter_keys([key], include or [], exclude or []):
            keys.append(key)
    modules, norms = [], []
    timed_out = False
    for base in sorted(selected):
        if timeout_s is not None and time.monotonic() - start > timeout_s:
            timed_out = True
            break
        entry = mapping[base]
        module = dict(module=base, rank=None, dtype=None,
                      alpha_present="alpha" in entry, sparsity=None)
        modules.append(module)
        try:
            a, b = _pair(state, entry)
        except ValueError as exc:
            module["error"] = str(exc)
            continue
        module.update(rank=a.shape[0], dtype=str(a.dtype))
        if not fast:
            zeros = (a.float() == 0).sum().item() + (b.float() == 0).sum().item()
            module["sparsity"] = zeros / (a.numel() + b.numel())
            norms.append((base, lora_delta(a, b).norm().item()))
    norms.sort(key=lambda item: item[1], reverse=True)
    return {
        "key_count": len(keys),
        "lora_module_count": len(modules),
        "modules": modules,
        "top_norm_layers": [{"module": name, "norm": value} for name, value in norms[:top_n]],
        "timed_out": timed_out,
    }


def check_adapter(states):
    errors, notices, shapes = [], [], {}
    shared = None
    for index, state in enumerate(states):
        notices.extend(f"file[{index}] unsupported auxiliary tensor {key}"
                       for key in state if _AUX.search(key))
        try:
            mapping = collect_lora_bases(state)
        except ValueError as exc:
            errors.append(f"file[{index}] {exc}")
            continue
        if not mapping:
            notices.append(f"file[{index}] no lora keys detected")
        shared = set(mapping) if shared is None else shared.intersection(mapping)
        for base, entry in mapping.items():
            try:
                shape = _delta_shape(*_pair(state, entry))
                if shapes.setdefault(base, shape) != shape:
                    errors.append(f"shape mismatch across inputs for {base}")
            except ValueError as exc:
                errors.append(f"file[{index}] {base}: {exc}")
    if len(states) > 1 and not shared:
        errors.append("no shared lora modules across inputs")
    return not errors, errors, notices


def rank_sweep(state, ranks, include, exclude):
    mapping = collect_lora_bases(state)
    results = {str(r): {"per_module": {}} for r in ranks}
    for base in filter_keys(sorted(mapping), include or [], exclude or []):
        delta = lora_delta(*_pair(state, mapping[base]))
        singular = torch.linalg.svdvals(delta.flatten(1))
        total = singular.norm().item()
        for rank in ranks:
            error = singular[rank:].norm().item() / total if total else 0.0
            results[str(rank)]["per_module"][base] = error
    for result in results.values():
        values = result["per_module"].values()
        result["mean_error"] = sum(values) / max(1, len(values))
    return results


def conflict_diagnostics(
    states: List[Dict[str, torch.Tensor]],
    include: Optional[List[str]],
    exclude: Optional[List[str]],
) -> Dict[str, object]:
    maps = [collect_lora_bases(state) for state in states]
    bases = filter_keys(resolve_keys(maps, False), include or [], exclude or [])
    report = {}
    for base in bases:
        deltas = lora_deltas_from_pairs(_group(states, maps, base))
        pairwise = []
        for i in range(len(deltas)):
            for j in range(i + 1, len(deltas)):
                a = deltas[i].flatten()
                b = deltas[j].flatten()
                denom = (a.norm() * b.norm()).item()
                cosine = 0.0 if denom == 0 else float((a @ b).item() / denom)
                sign_conflict = float(((a.sign() * b.sign()) < 0).float().mean().item())
                pairwise.append(
                    {"i": i, "j": j, "cosine": cosine, "sign_conflict": sign_conflict}
                )
        report[base] = pairwise
    return report


def generate_weight_sets(
    count: int,
    grid: List[float],
    samples: int,
    seed: int,
) -> List[List[float]]:
    if grid:
        if count == 1:
            return [[1.0]]
        weights = []
        if count == 2:
            for w in grid:
                weights.append([w, 1.0 - w])
        else:
            seen = set()
            for point in product(grid, repeat=count):
                total = sum(point)
                if total:
                    normalized = tuple(w / total for w in point)
                    if normalized not in seen:
                        seen.add(normalized)
                        weights.append(list(normalized))
        return weights
    if samples <= 0:
        samples = 10
    gen = torch.Generator().manual_seed(seed)
    weights = []
    for _ in range(samples):
        raw = torch.rand(count, generator=gen)
        weights.append((raw / raw.sum()).tolist())
    return weights


def merge_search(
    states: List[Dict[str, torch.Tensor]],
    grid: List[float],
    samples: int,
    seed: int,
    scorer,
) -> Dict[str, object]:
    report = {"best_score": None, "best_weights": None, "trials": []}
    diagnostics = conflict_diagnostics(states, None, None)
    for weights in generate_weight_sets(len(states), grid, samples, seed):
        score = scorer(weights, diagnostics)
        report["trials"].append({"weights": weights, "score": score})
        if report["best_score"] is None or score > report["best_score"]:
            report["best_score"] = score
            report["best_weights"] = weights
    return report
