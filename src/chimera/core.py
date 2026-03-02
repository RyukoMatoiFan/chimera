import math
import re
import sys
from dataclasses import dataclass, field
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


def parse_dtype(name: Optional[str]) -> torch.dtype:
    if not name:
        return torch.float32
    key = name.lower()
    if key == "float16":
        return torch.float16
    if key == "bfloat16":
        return torch.bfloat16
    if key == "float32":
        return torch.float32
    raise ValueError("unsupported dtype")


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
    return masked.sum(dim=0) / denom


def dare_prune(
    tensor: torch.Tensor, density: float, generator: torch.Generator
) -> torch.Tensor:
    if density >= 1.0:
        return tensor
    mask = torch.rand(tensor.shape, generator=generator, device=tensor.device) < density
    scaled = torch.where(mask, tensor / density, torch.zeros_like(tensor))
    return scaled


def dare_linear_merge(
    tensors: List[torch.Tensor],
    weights: List[float],
    normalize: bool,
    density: float,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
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
    gen = torch.Generator(device="cpu").manual_seed(seed)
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
    keep = torch.rand(tensor.shape, generator=generator, device=tensor.device) < p_keep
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
    gen = torch.Generator(device="cpu").manual_seed(seed)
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
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pruned = [magprune(t, density, epsilon, gen) for t in tensors]
    return ties_merge(
        pruned,
        weights,
        normalize,
        density=1.0,
        majority_sign_method=majority_sign_method,
    )


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    a_norm = a_flat / (a_flat.norm() + 1e-8)
    b_norm = b_flat / (b_flat.norm() + 1e-8)
    dot = torch.clamp((a_norm * b_norm).sum(), -1.0, 1.0)
    omega = torch.acos(dot)
    if omega == 0:
        return a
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
    flats = [t.reshape(-1) for t in tensors]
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
        flat = t.flatten().abs()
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
    raw_l2 = []
    for adapter in adapters:
        norms = []
        for key in keys:
            if key in adapter:
                norms.append(
                    torch.linalg.vector_norm(adapter[key].to(dtype=dtype)).item()
                )
        mean_norm = sum(norms) / max(1, len(norms))
        raw_l2.append(mean_norm)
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
        (t, w) for t, w in zip(tensors, weights) if t.abs().sum().item() > 0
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
                sample_conflict_ratio(contributing[i][0], contributing[j][0], seed=seed)
            )
    avg_conflict = sum(conflicts) / max(1, len(conflicts))
    norms = [torch.linalg.vector_norm(t).item() for t, _ in contributing]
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
    density = estimate_density([t for t, _ in contributing], seed=seed)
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
) -> torch.Tensor:
    method = config.method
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
        )
    if method == "dare_linear":
        return dare_linear_merge(
            tensors, config.weights, config.normalize, config.density, config.seed
        )
    if method == "dare_ties":
        return dare_ties_merge(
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
        return della_ties_merge(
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
            return MergeConfig(
                method=rule.method or config.method,
                weights=config.weights if rule.weights is None else rule.weights,
                normalize=(
                    config.normalize if rule.normalize is None else rule.normalize
                ),
                density=config.density if rule.density is None else rule.density,
                majority_sign_method=(
                    config.majority_sign_method
                    if rule.majority_sign_method is None
                    else rule.majority_sign_method
                ),
                seed=config.seed,
                lambda_=config.lambda_ if rule.lambda_ is None else rule.lambda_,
                t=config.t if rule.t is None else rule.t,
                epsilon=config.epsilon if rule.epsilon is None else rule.epsilon,
                include=config.include,
                exclude=config.exclude,
                union=config.union,
                dtype=config.dtype,
                output_dtype=config.output_dtype,
                per_key_rules=config.per_key_rules,
                svd_rank=config.svd_rank if rule.svd_rank is None else rule.svd_rank,
                auto_strength=config.auto_strength,
                report=config.report,
            )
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


def lora_key_parts(key: str) -> Optional[Tuple[str, str]]:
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


def collect_lora_bases(adapter: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, str]]:
    bases: Dict[str, Dict[str, str]] = {}
    for key in adapter.keys():
        parts = lora_key_parts(key)
        if parts is None:
            continue
        base, kind = parts
        entry = bases.setdefault(base, {})
        entry[kind] = key
    return bases


def resolve_lora_bases(
    adapters: List[Dict[str, torch.Tensor]], union: bool
) -> List[str]:
    base_sets = []
    for adapter in adapters:
        bases = collect_lora_bases(adapter)
        base_sets.append(set(bases.keys()))
    if not base_sets:
        return []
    if union:
        merged = set()
        for s in base_sets:
            merged.update(s)
        return sorted(merged)
    merged = base_sets[0]
    for s in base_sets[1:]:
        merged = merged.intersection(s)
    return sorted(merged)


def svd_factor(
    delta: torch.Tensor, rank: Optional[int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    r = s.numel() if rank is None else min(rank, s.numel())
    if r <= 0:
        raise ValueError("svd_rank must be >= 1")
    s_root = s[:r].sqrt()
    b = u[:, :r] * s_root
    a = s_root[:, None] * vh[:r, :]
    return a, b


def build_lora_pairs(
    adapters: List[Dict[str, torch.Tensor]],
    bases: List[str],
    dtype: torch.dtype,
) -> Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]]:
    pairs: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for base in bases:
        group: List[Tuple[torch.Tensor, torch.Tensor]] = []
        ref_shape: Optional[Tuple[torch.Size, torch.Size]] = None
        for adapter in adapters:
            mapping = collect_lora_bases(adapter).get(base)
            if mapping is None or "A" not in mapping or "B" not in mapping:
                group.append((torch.empty(0), torch.empty(0)))
                continue
            a = adapter[mapping["A"]].to(dtype=dtype)
            b = adapter[mapping["B"]].to(dtype=dtype)
            if ref_shape is None:
                ref_shape = (a.shape, b.shape)
            if ref_shape != (a.shape, b.shape):
                raise ValueError(f"shape mismatch for base {base}")
            group.append((a, b))
        pairs[base] = group
    return pairs


def lora_delta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return b @ a


def lora_output_keys(base: str) -> Tuple[str, str]:
    clean = base.rstrip(".")
    return f"{clean}.lora_A.weight", f"{clean}.lora_B.weight"


def lora_deltas_from_pairs(
    pairs: List[Tuple[torch.Tensor, torch.Tensor]],
) -> List[torch.Tensor]:
    deltas_raw: List[Optional[torch.Tensor]] = []
    ref_delta: Optional[torch.Tensor] = None
    for a, b in pairs:
        if a.numel() == 0 or b.numel() == 0:
            deltas_raw.append(None)
            continue
        delta = lora_delta(a, b)
        if ref_delta is None:
            ref_delta = delta
        elif delta.shape != ref_delta.shape:
            raise ValueError("shape mismatch for lora deltas")
        deltas_raw.append(delta)
    if ref_delta is None:
        raise ValueError("no lora pairs available for merge")
    return [torch.zeros_like(ref_delta) if d is None else d for d in deltas_raw]


def lora_cat_merge(
    pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    weights: List[float],
    normalize: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ws = normalize_weights(weights, normalize)
    a_list = []
    b_list = []
    for (a, b), w in zip(pairs, ws):
        if a.numel() == 0 or b.numel() == 0:
            raise ValueError("cat merge requires all adapters to have A and B")
        a_list.append(a * w)
        b_list.append(b)
    a_cat = torch.cat(a_list, dim=0)
    b_cat = torch.cat(b_list, dim=1)
    return a_cat, b_cat


def lora_delta_merge(
    pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    config: MergeConfig,
    method: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    deltas = lora_deltas_from_pairs(pairs)
    if method == "svd":
        merged = linear_merge(deltas, config.weights, config.normalize)
        return svd_factor(merged, config.svd_rank)
    if method == "ties_svd":
        merged = ties_merge(
            deltas,
            config.weights,
            config.normalize,
            config.density,
            config.majority_sign_method,
        )
        return svd_factor(merged, config.svd_rank)
    if method == "dare_linear_svd":
        merged = dare_linear_merge(
            deltas,
            config.weights,
            config.normalize,
            config.density,
            config.seed,
        )
        return svd_factor(merged, config.svd_rank)
    if method == "dare_ties_svd":
        merged = dare_ties_merge(
            deltas,
            config.weights,
            config.normalize,
            config.density,
            config.majority_sign_method,
            config.seed,
        )
        return svd_factor(merged, config.svd_rank)
    if method in {"magnitude_prune", "magnitude_prune_svd"}:
        pruned = [trim_topk(d, config.density) for d in deltas]
        merged = linear_merge(pruned, config.weights, config.normalize)
        return svd_factor(merged, config.svd_rank)
    raise ValueError(f"unknown lora delta method: {method}")


def merge_loras_generic(
    adapters: List[Dict[str, torch.Tensor]],
    config: MergeConfig,
    list_keys: bool,
) -> Dict[str, torch.Tensor]:
    keys = resolve_keys(adapters, config.union)
    keys = filter_keys(keys, config.include, config.exclude)
    if not keys:
        raise ValueError("no shared tensors across inputs")
    merged: Dict[str, torch.Tensor] = {}
    if list_keys:
        for key in keys:
            print(key)
        return merged

    weights = list(config.weights)
    auto_strength_info: Optional[str] = None
    if config.auto_strength:
        weights, auto_strength_info = compute_auto_strengths(
            adapters, config.weights, keys, config.dtype
        )

    decisions: List[AdaptiveDecision] = []
    for key in keys:
        per_config = select_config_for_key(key, config)
        if config.auto_strength:
            per_config = MergeConfig(
                method=per_config.method,
                weights=weights,
                normalize=per_config.normalize,
                density=per_config.density,
                majority_sign_method=per_config.majority_sign_method,
                seed=per_config.seed,
                lambda_=per_config.lambda_,
                t=per_config.t,
                epsilon=per_config.epsilon,
                include=per_config.include,
                exclude=per_config.exclude,
                union=per_config.union,
                dtype=per_config.dtype,
                output_dtype=per_config.output_dtype,
                per_key_rules=per_config.per_key_rules,
                svd_rank=per_config.svd_rank,
                auto_strength=per_config.auto_strength,
                report=per_config.report,
            )
        tensors: List[torch.Tensor] = []
        shapes: List[torch.Size] = []
        for a in adapters:
            if key in a:
                tensor = a[key].to(dtype=per_config.dtype)
                tensors.append(tensor)
                shapes.append(tensor.shape)
            else:
                shapes.append(torch.Size())
        shape_set = {s for s in shapes if len(s) > 0}
        if len(shape_set) == 0:
            continue
        if len(shape_set) > 1:
            raise ValueError(f"shape mismatch for key {key}")
        shape = next(iter(shape_set))
        filled: List[torch.Tensor] = []
        for a in adapters:
            if key in a:
                filled.append(a[key].to(dtype=per_config.dtype))
            else:
                filled.append(torch.zeros(shape, dtype=per_config.dtype))

        if per_config.method == "adaptive":
            decision = adaptive_select_for_key(
                filled, per_config.weights, key, seed=per_config.seed
            )
            decisions.append(decision)
            per_config = MergeConfig(
                method=decision.method,
                weights=per_config.weights,
                normalize=per_config.normalize if decision.method != "linear" else True,
                density=decision.density,
                majority_sign_method=decision.majority_sign_method,
                seed=per_config.seed,
                lambda_=per_config.lambda_,
                t=per_config.t,
                epsilon=per_config.epsilon,
                include=per_config.include,
                exclude=per_config.exclude,
                union=per_config.union,
                dtype=per_config.dtype,
                output_dtype=per_config.output_dtype,
                per_key_rules=per_config.per_key_rules,
                svd_rank=per_config.svd_rank,
                auto_strength=per_config.auto_strength,
                report=per_config.report,
            )

        needs_density = per_config.method in {
            "ties", "dare_linear", "dare_ties", "della_linear", "della",
        }
        if per_config.density == -1.0 and needs_density:
            per_config = MergeConfig(
                method=per_config.method,
                weights=per_config.weights,
                normalize=per_config.normalize,
                density=estimate_density(filled, seed=per_config.seed),
                majority_sign_method=per_config.majority_sign_method,
                seed=per_config.seed,
                lambda_=per_config.lambda_,
                t=per_config.t,
                epsilon=per_config.epsilon,
                include=per_config.include,
                exclude=per_config.exclude,
                union=per_config.union,
                dtype=per_config.dtype,
                output_dtype=per_config.output_dtype,
                per_key_rules=per_config.per_key_rules,
                svd_rank=per_config.svd_rank,
                auto_strength=per_config.auto_strength,
                report=per_config.report,
            )

        merged_tensor = merge_tensor(
            filled,
            per_config,
        )
        merged[key] = merged_tensor.to(dtype=per_config.output_dtype)

    if config.report and (decisions or auto_strength_info):
        adapter_stats = []
        for i, adapter in enumerate(adapters):
            norms = []
            for key in keys:
                if key in adapter:
                    norms.append(
                        torch.linalg.vector_norm(
                            adapter[key].to(dtype=config.dtype)
                        ).item()
                    )
            adapter_stats.append({
                "mean_l2": sum(norms) / max(1, len(norms)),
                "key_count": len([k for k in keys if k in adapter]),
            })
        report_text = build_merge_report(decisions, adapter_stats, auto_strength_info)
        print(report_text, file=sys.stderr)

    return merged


def merge_loras_lora(
    adapters: List[Dict[str, torch.Tensor]],
    config: MergeConfig,
    list_keys: bool,
) -> Dict[str, torch.Tensor]:
    bases = resolve_lora_bases(adapters, config.union)
    bases = filter_keys(bases, config.include, config.exclude)
    if not bases:
        raise ValueError("no shared lora tensors across inputs")
    merged: Dict[str, torch.Tensor] = {}
    if list_keys:
        for base in bases:
            a_key, b_key = lora_output_keys(base)
            print(a_key)
            print(b_key)
        return merged
    pairs = build_lora_pairs(adapters, bases, config.dtype)
    for base in bases:
        per_config = select_config_for_key(base, config)
        group = pairs[base]
        if per_config.method == "cat":
            a, b = lora_cat_merge(group, per_config.weights, per_config.normalize)
        else:
            a, b = lora_delta_merge(group, per_config, per_config.method)
        a_key, b_key = lora_output_keys(base)
        merged[a_key] = a.to(dtype=per_config.output_dtype)
        merged[b_key] = b.to(dtype=per_config.output_dtype)
    return merged


def apply_lora_to_base(
    base: Dict[str, torch.Tensor],
    adapters: List[Dict[str, torch.Tensor]],
    config: MergeConfig,
    base_replace: List[Tuple[str, str]],
    add_prefix: str,
    strip_prefix: str,
    scale: float,
) -> Dict[str, torch.Tensor]:
    bases_list = resolve_lora_bases(adapters, config.union)
    bases_list = filter_keys(bases_list, config.include, config.exclude)
    if not bases_list:
        raise ValueError("no shared lora tensors across inputs")
    pairs = build_lora_pairs(adapters, bases_list, config.dtype)

    weights = list(config.weights)
    auto_strength_info: Optional[str] = None
    if config.auto_strength:
        all_keys: List[str] = []
        for adapter in adapters:
            all_keys.extend(adapter.keys())
        unique_keys = sorted(set(all_keys))
        weights, auto_strength_info = compute_auto_strengths(
            adapters, config.weights, unique_keys, config.dtype
        )

    decisions: List[AdaptiveDecision] = []
    output = {k: v.clone().to(dtype=config.output_dtype) for k, v in base.items()}
    for base_key in bases_list:
        group = pairs[base_key]
        per_config = select_config_for_key(base_key, config)
        if config.auto_strength:
            per_config = MergeConfig(
                method=per_config.method,
                weights=weights,
                normalize=per_config.normalize,
                density=per_config.density,
                majority_sign_method=per_config.majority_sign_method,
                seed=per_config.seed,
                lambda_=per_config.lambda_,
                t=per_config.t,
                epsilon=per_config.epsilon,
                include=per_config.include,
                exclude=per_config.exclude,
                union=per_config.union,
                dtype=per_config.dtype,
                output_dtype=per_config.output_dtype,
                per_key_rules=per_config.per_key_rules,
                svd_rank=per_config.svd_rank,
                auto_strength=per_config.auto_strength,
                report=per_config.report,
            )
        deltas = lora_deltas_from_pairs(group)
        if not deltas:
            continue

        if per_config.method == "adaptive":
            decision = adaptive_select_for_key(
                deltas, per_config.weights, base_key, seed=per_config.seed
            )
            decisions.append(decision)
            per_config = MergeConfig(
                method=decision.method,
                weights=per_config.weights,
                normalize=per_config.normalize if decision.method != "linear" else True,
                density=decision.density,
                majority_sign_method=decision.majority_sign_method,
                seed=per_config.seed,
                lambda_=per_config.lambda_,
                t=per_config.t,
                epsilon=per_config.epsilon,
                include=per_config.include,
                exclude=per_config.exclude,
                union=per_config.union,
                dtype=per_config.dtype,
                output_dtype=per_config.output_dtype,
                per_key_rules=per_config.per_key_rules,
                svd_rank=per_config.svd_rank,
                auto_strength=per_config.auto_strength,
                report=per_config.report,
            )

        needs_density = per_config.method in {
            "ties", "dare_linear", "dare_ties", "della_linear", "della",
        }
        if per_config.density == -1.0 and needs_density:
            per_config = MergeConfig(
                method=per_config.method,
                weights=per_config.weights,
                normalize=per_config.normalize,
                density=estimate_density(deltas, seed=per_config.seed),
                majority_sign_method=per_config.majority_sign_method,
                seed=per_config.seed,
                lambda_=per_config.lambda_,
                t=per_config.t,
                epsilon=per_config.epsilon,
                include=per_config.include,
                exclude=per_config.exclude,
                union=per_config.union,
                dtype=per_config.dtype,
                output_dtype=per_config.output_dtype,
                per_key_rules=per_config.per_key_rules,
                svd_rank=per_config.svd_rank,
                auto_strength=per_config.auto_strength,
                report=per_config.report,
            )

        if per_config.method in {
            "cat",
            "svd",
            "ties_svd",
            "dare_linear_svd",
            "dare_ties_svd",
            "magnitude_prune",
            "magnitude_prune_svd",
        }:
            a, b = lora_delta_merge(group, per_config, per_config.method)
            delta = lora_delta(a, b)
        else:
            delta = merge_tensor(deltas, per_config)
        mapped = base_key.rstrip(".")
        if strip_prefix and mapped.startswith(strip_prefix):
            mapped = mapped[len(strip_prefix) :]
        for pattern, repl in base_replace:
            mapped = re.sub(pattern, repl, mapped)
        mapped = f"{add_prefix}{mapped}"
        if not mapped.endswith(".weight"):
            mapped = f"{mapped}.weight"
        if mapped not in output:
            raise ValueError(f"base weight not found for {mapped}")
        output[mapped] = (
            output[mapped] + delta.to(dtype=per_config.output_dtype) * scale
        )

    if config.report and (decisions or auto_strength_info):
        report_text = build_merge_report(decisions, None, auto_strength_info)
        print(report_text, file=sys.stderr)

    return output


def extract_lora_from_models(
    base: Dict[str, torch.Tensor],
    tuned: Dict[str, torch.Tensor],
    config: MergeConfig,
    prefix: str,
) -> Dict[str, torch.Tensor]:
    keys = sorted(set(base.keys()).intersection(set(tuned.keys())))
    keys = filter_keys(keys, config.include, config.exclude)
    if not keys:
        raise ValueError("no shared tensors across inputs")
    output: Dict[str, torch.Tensor] = {}
    for key in keys:
        if base[key].ndim != 2:
            continue
        delta = tuned[key].to(dtype=config.dtype) - base[key].to(dtype=config.dtype)
        a, b = svd_factor(delta, config.svd_rank)
        base_name = key[:-7] if key.endswith(".weight") else key
        output[f"{prefix}{base_name}.lora_A.weight"] = a.to(dtype=config.output_dtype)
        output[f"{prefix}{base_name}.lora_B.weight"] = b.to(dtype=config.output_dtype)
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
            new_key = new_key.replace("lora_a", "lora_A.weight")
            new_key = new_key.replace("lora_b", "lora_B.weight")
        new_key = f"{add_prefix}{new_key}"
        if any(re.search(p, new_key) for p in transpose_patterns):
            output[new_key] = value.transpose(0, 1).contiguous()
        else:
            output[new_key] = value
    return output


def preset_transform(
    preset: str,
) -> Tuple[str, str, List[Tuple[str, str]], List[str], bool]:
    if preset == "peft":
        return "", "", [], [], False
    if preset == "kohya":
        return (
            "",
            "",
            [
                (r"\.lora_down\.weight$", ".lora_A.weight"),
                (r"\.lora_up\.weight$", ".lora_B.weight"),
                (r"\.lora_down$", ".lora_A.weight"),
                (r"\.lora_up$", ".lora_B.weight"),
            ],
            [],
            False,
        )
    if preset == "diffusers":
        return (
            "",
            "",
            [
                (r"\.lora_down\.weight$", ".lora_A.weight"),
                (r"\.lora_up\.weight$", ".lora_B.weight"),
            ],
            [],
            False,
        )
    raise ValueError("unknown preset")


def inspect_adapter(
    state: Dict[str, torch.Tensor],
    top_n: int,
    include: Optional[List[str]],
    exclude: Optional[List[str]],
) -> Dict[str, object]:
    keys = sorted(state.keys())
    if include:
        keys = [k for k in keys if any(re.search(p, k) for p in include)]
    if exclude:
        keys = [k for k in keys if not any(re.search(p, k) for p in exclude)]
    bases = resolve_lora_bases([state], union=True)
    bases = filter_keys(bases, include or [], exclude or [])
    modules = []
    norms = []
    for base in bases:
        mapping = collect_lora_bases(state).get(base, {})
        a_key = mapping.get("A")
        b_key = mapping.get("B")
        if not a_key or not b_key:
            continue
        a = state[a_key]
        b = state[b_key]
        rank = a.shape[0] if a.ndim == 2 else None
        dtype = str(a.dtype)
        alpha_present = False
        for candidate in [
            f"{base}.alpha",
            f"{base}.lora_alpha",
            f"{base}alpha",
            f"{base}lora_alpha",
        ]:
            if candidate in state:
                alpha_present = True
                break
        sparsity = None
        if a.numel() > 0 and b.numel() > 0:
            zeros = (a == 0).sum().item() + (b == 0).sum().item()
            sparsity = zeros / float(a.numel() + b.numel())
            delta = lora_delta(a, b)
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
        "key_count": len(keys),
        "lora_module_count": len(modules),
        "modules": modules,
        "top_norm_layers": [
            {"module": name, "norm": value} for name, value in norms[:top_n]
        ],
    }


def check_adapter(
    states: List[Dict[str, torch.Tensor]],
) -> Tuple[bool, List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []
    for index, state in enumerate(states):
        bases = resolve_lora_bases([state], union=True)
        mapping = collect_lora_bases(state)
        for base in bases:
            entry = mapping.get(base, {})
            if "A" not in entry or "B" not in entry:
                errors.append(f"file[{index}] missing pair for {base}")
                continue
            a = state[entry["A"]]
            b = state[entry["B"]]
            if a.ndim != 2 or b.ndim != 2:
                errors.append(f"file[{index}] non-2d tensor for {base}")
            if a.shape[0] != b.shape[1]:
                errors.append(f"file[{index}] rank mismatch for {base}")
        if not bases:
            warnings.append(f"file[{index}] no lora keys detected")
    if len(states) > 1:
        shared = resolve_lora_bases(states, union=False)
        if not shared:
            errors.append("no shared lora modules across inputs")
        for base in shared:
            shapes = []
            for state in states:
                mapping = collect_lora_bases(state).get(base, {})
                if "A" not in mapping or "B" not in mapping:
                    errors.append(f"missing pair across inputs for {base}")
                    shapes = []
                    break
                a = state[mapping["A"]]
                b = state[mapping["B"]]
                shapes.append((a.shape, b.shape))
            if shapes and len(set(shapes)) > 1:
                errors.append(f"shape mismatch across inputs for {base}")
    return len(errors) == 0, errors, warnings


def rank_sweep(
    state: Dict[str, torch.Tensor],
    ranks: List[int],
    include: Optional[List[str]],
    exclude: Optional[List[str]],
) -> Dict[str, object]:
    bases = resolve_lora_bases([state], union=True)
    bases = filter_keys(bases, include or [], exclude or [])
    results = {}
    for rank in ranks:
        per_module = {}
        errors = []
        for base in bases:
            mapping = collect_lora_bases(state).get(base, {})
            if "A" not in mapping or "B" not in mapping:
                continue
            a = state[mapping["A"]]
            b = state[mapping["B"]]
            delta = lora_delta(a, b)
            u, s, vh = torch.linalg.svd(delta, full_matrices=False)
            r = min(rank, s.numel())
            s_root = s[:r].sqrt()
            b_hat = u[:, :r] * s_root
            a_hat = s_root[:, None] * vh[:r, :]
            recon = b_hat @ a_hat
            denom = torch.linalg.vector_norm(delta).item()
            err = torch.linalg.vector_norm(delta - recon).item()
            rel = 0.0 if denom == 0 else err / denom
            per_module[base] = rel
            errors.append(rel)
        results[str(rank)] = {
            "mean_error": float(sum(errors) / max(1, len(errors))),
            "per_module": per_module,
        }
    return results


def conflict_diagnostics(
    states: List[Dict[str, torch.Tensor]],
    include: Optional[List[str]],
    exclude: Optional[List[str]],
) -> Dict[str, object]:
    bases = resolve_lora_bases(states, union=False)
    bases = filter_keys(bases, include or [], exclude or [])
    report = {}
    for base in bases:
        deltas = []
        for state in states:
            mapping = collect_lora_bases(state).get(base, {})
            if "A" not in mapping or "B" not in mapping:
                deltas = []
                break
            delta = lora_delta(state[mapping["A"]], state[mapping["B"]])
            deltas.append(delta)
        if not deltas:
            continue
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
