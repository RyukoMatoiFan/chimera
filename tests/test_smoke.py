import tempfile
import unittest
from pathlib import Path

import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chimera.cli import default_scorer, inspect_safetensors
from chimera.core import apply_lora_to_base, MergeConfig


def make_config(**overrides) -> MergeConfig:
    values = dict(
        method="linear",
        weights=[1.0],
        normalize=False,
        density=0.2,
        majority_sign_method="total",
        seed=42,
        lambda_=1.0,
        t=0.5,
        epsilon=0.5,
        include=[],
        exclude=[],
        union=False,
        dtype=torch.float32,
        output_dtype=torch.float32,
        per_key_rules=[],
        svd_rank=None,
    )
    values.update(overrides)
    return MergeConfig(**values)


class SmokeTests(unittest.TestCase):
    def test_default_scorer_prefers_balanced_weights(self) -> None:
        balanced = default_scorer([0.5, 0.5], {})
        skewed = default_scorer([0.9, 0.1], {})
        self.assertGreater(balanced, skewed)

    def test_apply_strip_prefix_maps_base_weight(self) -> None:
        base = {"layer.weight": torch.ones(4, 3)}
        adapter = {
            "model.layer.lora_A.weight": torch.ones(2, 3),
            "model.layer.lora_B.weight": torch.ones(4, 2),
        }
        cfg = make_config(weights=[1.0])
        output = apply_lora_to_base(
            base,
            [adapter],
            cfg,
            [],
            "",
            "model.",
            1.0,
        )
        expected = base["layer.weight"] + torch.ones(4, 3) * 2.0
        self.assertTrue(torch.allclose(output["layer.weight"], expected))

    def test_inspect_safetensors_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "adapter.safetensors"
            save_file(
                {
                    "block.lora_A.weight": torch.ones(2, 3),
                    "block.lora_B.weight": torch.ones(4, 2),
                },
                str(path),
            )
            report = inspect_safetensors(
                str(path), top_n=1, include=None, exclude=None, fast=True, timeout_s=1.0
            )
        self.assertEqual(report["lora_module_count"], 1)


if __name__ == "__main__":
    unittest.main()
