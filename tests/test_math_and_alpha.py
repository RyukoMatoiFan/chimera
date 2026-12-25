import pytest
import torch

from chimera import core as c
from tests.test_smoke import make_config


def adapter(r=4, alpha=2, dtype=torch.float32):
    return {"x.lora_A.weight": torch.eye(r, 18).to(dtype),
            "x.lora_B.weight": torch.eye(18, r).to(dtype),
            "x.alpha": torch.tensor(float(alpha))}


def apply(states, cfg):
    return c.apply_lora_to_base({"x.weight": torch.zeros(18, 18)}, states, cfg,
                                [], "", "", 1)["x.weight"]


def test_alpha_apply():
    torch.testing.assert_close(apply([adapter()], make_config()), torch.eye(18, 4) @ torch.eye(4, 18) / 2)


@pytest.mark.parametrize("method,space", [("linear", "auto"), ("linear", "delta"),
                                         ("svd", "auto"), ("ties_svd", "auto"), ("cat", "auto")])
def test_mixed_rank(method, space):
    states = [adapter(), adapter(16, 4)]
    cfg = make_config(method=method, weights=[2, 1], density=1, space=space)
    out = c.merge_loras_generic(states, cfg)
    rank = 20 if method == "cat" else 16
    assert out["x.alpha"].item() == out["x.lora_A.weight"].shape[0] == rank
    expected = torch.diag(torch.tensor([0.625 if method == "ties_svd" else 1.25] * 4
                                       + [0.25] * 12 + [0.] * 2))
    torch.testing.assert_close(apply([out], make_config()), expected)
    torch.testing.assert_close(apply(states, cfg), expected)


def test_factor_rank_error():
    with pytest.raises(ValueError, match="rank"):
        c.merge_loras_generic([adapter(), adapter(16)], make_config(space="factor", weights=[1, 1]))


@pytest.mark.parametrize("method", ["dare_linear", "ties", "della"])
def test_alpha_is_not_pruned(method):
    cfg = make_config(method=method, space="factor", density=0.01, weights=[1, 1])
    out = c.merge_loras_generic([adapter(), adapter(alpha=7)], cfg)
    assert out["x.alpha"].item() == 4


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2])
def test_low_precision(dtype):
    state = adapter(dtype=dtype)
    assert c.parse_dtype(str(dtype).split(".")[1]) == dtype
    a, b = c.svd_factor(torch.eye(4).to(dtype), 4)
    torch.testing.assert_close(b @ a, torch.eye(4))
    assert c.rank_sweep(state, [4], None, None)["4"]["mean_error"] == 0
    assert c.inspect_adapter(state, 1, None, None)["top_norm_layers"][0]["norm"] == 1
    assert c.conflict_diagnostics([state, state], None, None)["x"][0]["cosine"] == 1
    cfg = make_config(dtype=dtype, output_dtype=dtype, space="delta")
    out = c.merge_loras_generic([state], cfg)
    assert out["x.lora_A.weight"].dtype == dtype
    assert torch.isfinite(apply([out], make_config())).all()


@pytest.mark.parametrize("multiplier", [1., -1., 3., 0.])
@pytest.mark.parametrize("method", ["slerp", "nuslerp", "multislerp"])
def test_interpolation(method, multiplier):
    a = torch.tensor([1., 2.])
    b = a * multiplier
    cfg = make_config(method=method, t=1, weights=[0, 1])
    torch.testing.assert_close(c.merge_tensor([a, b], cfg), b)
    cfg.t, cfg.weights = 0.5, [0.5, 0.5]
    torch.testing.assert_close(c.merge_tensor([a, b], cfg), (a + b) / 2)


def test_adaptive_weights_and_lambda():
    t = torch.ones(3, 3)
    d = c.adaptive_select_for_key([t, t, t], [1, -3, 0], "k")
    assert (d.n_contributing, d.conflict_ratio, d.magnitude_ratio) == (2, 1, 3)
    for method, expected in [("adaptive", 3), ("ties", 6)]:
        cfg = make_config(weights=[1, 2], method=method, density=1, lambda_=4)
        torch.testing.assert_close(c.merge_loras_generic([{"k": t}] * 2, cfg)["k"], t * expected)
    for density in [0, -1]:
        assert not c.dare_prune(t, density, torch.Generator()).any()


def test_strength_gauge_filters_and_report(capsys):
    a, b = adapter(), adapter(alpha=4)
    b["x.lora_A.weight"] *= 100
    b["x.lora_B.weight"] /= 100
    a.update({k.replace("x.", "y."): v for k, v in adapter(alpha=500).items()})
    b.update({k.replace("x.", "y."): v for k, v in adapter().items()})
    weights, _ = c.compute_auto_strengths([a, b], [1, 1], ["x"], torch.float16)
    assert weights == pytest.approx([2 / 5**0.5] * 2)
    cfg = make_config(weights=[1, 1], method="adaptive", auto_strength=True,
                      report=True, exclude=["y"], space="delta")
    expected = apply([adapter()], make_config()) * (3 * weights[0])
    torch.testing.assert_close(apply([a, b], cfg), expected)
    out = c.merge_loras_generic([a, b], cfg)
    torch.testing.assert_close(apply([out], make_config()), expected)
    assert capsys.readouterr().err.count("Auto-Strength") == 2


def test_auto_density_preserves_multiple_entries():
    state = adapter()
    state["x.lora_B.weight"] = torch.arange(72.).reshape(18, 4)
    cfg = make_config(method="ties_svd", density=-1)
    merged = c.merge_loras_lora([state], cfg)
    assert (apply([merged], make_config()).abs() > 0.01).sum() > 10


@pytest.mark.parametrize("method", ["task_arithmetic", "dare_ties_svd", "dare_linear_svd",
                                    "magnitude_prune", "magnitude_prune_svd", "della_linear",
                                    "della", "slerp", "nuslerp", "multislerp", "adaptive"])
def test_delta_methods(method):
    cfg = make_config(method=method, space="delta", density=1, weights=[1, 1], normalize=True)
    state = adapter()
    out = c.merge_loras_generic([state, state], cfg)
    torch.testing.assert_close(apply([out], make_config()), apply([state, state], cfg))


def test_factor_specific_rule():
    rule = c.KeyRule("lora_A", [2], None)
    cfg = make_config(space="factor", per_key_rules=[rule])
    out = c.merge_loras_generic([adapter()], cfg)
    torch.testing.assert_close(out["x.lora_A.weight"], torch.eye(4, 18) * 2)
    torch.testing.assert_close(out["x.lora_B.weight"], torch.eye(18, 4) * 0.5)
