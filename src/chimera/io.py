from typing import Dict, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors


def load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    state, _ = load_state_dict_with_metadata(path)
    return state


def load_state_dict_with_metadata(
    path: str,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    if path.endswith(".safetensors"):
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            state = {key: handle.get_tensor(key) for key in handle.keys()}
        return state, metadata
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        return obj, {}
    raise ValueError("unsupported checkpoint format")


def save_state_dict(
    path: str, tensors: Dict[str, torch.Tensor], metadata: Optional[Dict[str, str]] = None
) -> None:
    if path.endswith(".safetensors"):
        save_safetensors(tensors, path, metadata=metadata)
        return
    torch.save(tensors, path)


def merge_metadata(metas: Tuple[Dict[str, str], ...]) -> Dict[str, str]:
    if not metas:
        return {}
    shared = dict(metas[0])
    for meta in metas[1:]:
        shared = {k: v for k, v in shared.items() if meta.get(k) == v}
    return shared
