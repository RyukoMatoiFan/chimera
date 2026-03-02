import tempfile
import unittest
from pathlib import Path

import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chimera.cli import default_scorer, inspect_safetensors
from chimera.core import (
    AdaptiveDecision,
    KeyRule,
    MergeConfig,
    adaptive_select_for_key,
    apply_lora_to_base,
    compute_auto_strengths,
    estimate_density,
    extract_block_name,
    merge_loras_generic,
    sample_conflict_ratio,
)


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
        auto_strength=False,
        report=False,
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

    def test_adaptive_single_adapter_uses_linear(self) -> None:
        t1 = torch.randn(4, 4)
        decision = adaptive_select_for_key([t1], [1.0], "test.key")
        self.assertEqual(decision.method, "linear")
        self.assertEqual(decision.n_contributing, 1)

    def test_adaptive_low_conflict_uses_linear(self) -> None:
        t1 = torch.ones(4, 4) * 2.0
        t2 = torch.ones(4, 4) * 3.0
        decision = adaptive_select_for_key([t1, t2], [1.0, 1.0], "test.key")
        self.assertEqual(decision.method, "linear")
        self.assertLessEqual(decision.conflict_ratio, 0.25)

    def test_adaptive_high_conflict_uses_ties(self) -> None:
        t1 = torch.ones(100, 100)
        t2 = -torch.ones(100, 100)
        decision = adaptive_select_for_key([t1, t2], [1.0, 1.0], "test.key")
        self.assertEqual(decision.method, "ties")
        self.assertGreater(decision.conflict_ratio, 0.25)

    def test_auto_strength_scales_weights(self) -> None:
        adapter_a = {"key1": torch.ones(4, 4) * 10.0}
        adapter_b = {"key1": torch.ones(4, 4) * 1.0}
        new_weights, reasoning = compute_auto_strengths(
            [adapter_a, adapter_b], [1.0, 1.0], ["key1"], torch.float32
        )
        combined_energy = sum(w * w for w in new_weights)
        original_energy = sum(w * w for w in [1.0, 1.0])
        self.assertLess(combined_energy, original_energy)

    def test_auto_density_estimation(self) -> None:
        t1 = torch.randn(100, 100)
        t2 = torch.randn(100, 100)
        density = estimate_density([t1, t2])
        self.assertGreaterEqual(density, 0.1)
        self.assertLessEqual(density, 0.9)

    def test_density_auto_sentinel_in_ties(self) -> None:
        t1 = torch.randn(8, 8)
        t2 = torch.randn(8, 8)
        cfg = make_config(
            method="ties",
            weights=[1.0, 1.0],
            density=-1.0,
        )
        merged = merge_loras_generic(
            [{"k": t1}, {"k": t2}], cfg, list_keys=False
        )
        self.assertIn("k", merged)
        self.assertEqual(merged["k"].shape, t1.shape)

    def test_extract_block_name(self) -> None:
        self.assertEqual(
            extract_block_name("lora_unet_input_blocks.4.something"),
            "input_blocks.4",
        )
        self.assertEqual(
            extract_block_name("transformer.encoder.12.attn"),
            "encoder.12",
        )

    def test_adaptive_per_key_rule_overrides(self) -> None:
        t1 = torch.ones(100, 100)
        t2 = -torch.ones(100, 100)
        rule = KeyRule(
            pattern="override_key",
            weights=None,
            normalize=None,
            method="linear",
        )
        cfg = make_config(
            method="adaptive",
            weights=[1.0, 1.0],
            per_key_rules=[rule],
        )
        merged = merge_loras_generic(
            [{"override_key": t1}, {"override_key": t2}], cfg, list_keys=False
        )
        self.assertIn("override_key", merged)

    def test_make_config_new_fields_defaults(self) -> None:
        cfg = make_config()
        self.assertFalse(cfg.auto_strength)
        self.assertFalse(cfg.report)


if __name__ == "__main__":
    unittest.main()
