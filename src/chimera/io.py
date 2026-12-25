from contextlib import contextmanager
from os import PathLike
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
    if str(path).endswith(".safetensors"):
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            state = {key: handle.get_tensor(key) for key in handle.keys()}
        return state, metadata
    obj = torch.load(path, map_location="cpu", weights_only=True)
    while isinstance(obj, dict):
        nested = next((obj[k] for k in ("state_dict", "model")
                       if isinstance(obj.get(k), dict)), None)
        if nested is None:
            break
        obj = nested
    if isinstance(obj, dict) and all(isinstance(t, torch.Tensor) for t in obj.values()):
        return obj, {}
    raise ValueError("unsupported checkpoint format")


def save_state_dict(
    path: str, tensors: Dict[str, torch.Tensor], metadata: Optional[Dict[str, str]] = None
) -> None:
    if str(path).endswith(".safetensors"):
        save_safetensors(tensors, path, metadata=metadata)
        return
    torch.save(tensors, path)


def merge_metadata(metas: Tuple[Dict[str, str], ...]) -> Dict[str, str]:
    if not metas:
        return {}
    shared = dict(metas[0])
    for meta in metas[1:]:
        shared = {k: v for k, v in shared.items() if meta.get(k) == v}
    for key in ("ss_network_dim", "ss_network_alpha"):
        shared.pop(key, None)
    return shared


class TensorView:
    def __init__(self, handle):
        self.handle = handle

    def keys(self):
        return self.handle.keys()

    def __getitem__(self, key):
        return self.handle.get_tensor(key)


@contextmanager
def open_state(source):
    if not isinstance(source, (str, PathLike)):
        yield source, {}
    elif str(source).endswith(".safetensors"):
        with safe_open(source, framework="pt", device="cpu") as handle:
            yield TensorView(handle), handle.metadata() or {}
    else:
        yield load_state_dict_with_metadata(source)
