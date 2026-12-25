import pytest
import torch

from chimera import core as c
from tests.test_smoke import make_config


@pytest.mark.parametrize("down,up", [
    ("lora_down", "lora_up"), ("lora_down.weight", "lora_up.weight"),
    ("lora_a", "lora_b"), ("lora_a.weight", "lora_b.weight"),
    ("lora_A.default.weight", "lora_B.default.weight"),
])
def test_mixed_formats(down, up):
    a = {"layer." + down: torch.eye(2), "layer." + up: torch.eye(2),
         "layer.lora_alpha": torch.tensor(1.)}
    b = {"layer.lora_A.weight": -torch.eye(2), "layer.lora_B.weight": -torch.eye(2)}
    merged = c.merge_loras_generic([a, b], make_config(weights=[1, 1]))
    assert set(merged) == set(a)
    out = c.apply_lora_to_base({"layer.weight": torch.zeros(2, 2)}, [merged],
                               make_config(), [], "", "", 1)
    torch.testing.assert_close(out["layer.weight"], torch.eye(2) * 1.5)


@pytest.mark.parametrize("size", [1, 3])
def test_conv(size):
    a = torch.arange(36.).reshape(2, 2, 3, 3)
    b = torch.arange(6. * size**2).reshape(3, 2, size, size)
    expected = (a[None] * b[:, :, None]).sum(1)
    torch.testing.assert_close(c.lora_delta(a, b), expected)
    state = {"x.lora_down.weight": a, "x.lora_up.weight": b}
    assert c.check_adapter([state])[0]
    assert c.inspect_adapter(state, 1, None, None)["modules"][0]["rank"] == 2
    assert c.rank_sweep(state, [3], None, None)["3"]["mean_error"] == 0
    assert c.conflict_diagnostics([state] * 2, None, None)["x"][0]["cosine"] == pytest.approx(1)
    merged = c.merge_loras_lora([state], make_config(method="svd", svd_rank=3))
    assert merged["x.lora_down.weight"].shape == (3, 2, 3, 3)
    assert merged["x.lora_up.weight"].shape == (3, 3, 1, 1)
    result = c.apply_lora_to_base({"x.weight": torch.zeros_like(expected)}, [merged],
                                  make_config(), [], "", "", 1)
    torch.testing.assert_close(result["x.weight"], expected, atol=0.001, rtol=1e-5)


@pytest.mark.parametrize("suffix", ["dora_scale", "lora_magnitude_vector.default.weight",
                                    "diff_b", "diff", "lora_B.bias", "modules_to_save.a.weight",
                                    "hada_w1_a", "lokr_w1"])
def test_auxiliary(suffix):
    state = {"x.lora_A.weight": torch.eye(2), "x.lora_B.weight": torch.eye(2),
             "x." + suffix: torch.ones(2)}
    assert c.check_adapter([state])[2]
    with pytest.warns(UserWarning, match="unsupported"):
        out = c.merge_loras_generic([state], make_config())
    assert "x." + suffix not in out


def test_rename():
    state = {key: torch.ones(1) for key in ["x.lora_alpha", "lora_attn.lora_a.weight", "x.lora_b"]}
    out = c.convert_state_dict(state, "", "", [], [], True)
    assert set(out) == {"x.lora_alpha", "lora_attn.lora_A.weight", "x.lora_B.weight"}


@pytest.mark.parametrize("preset", ["kohya", "peft", "diffusers"])
def test_presets(preset):
    if preset == "kohya":
        keys = ["x.lora_A.default.weight", "x.lora_B.default.weight", "x.lora_alpha"]
        expected = ["x.lora_down.weight", "x.lora_up.weight", "x.alpha"]
    else:
        prefix = "base_model.model." if preset == "diffusers" else ""
        keys = [prefix + "x.lora_down", prefix + "x.lora_up.weight"]
        expected = ["x.lora_A.weight", "x.lora_B.weight"]
    out = c.convert_state_dict(dict.fromkeys(keys, torch.eye(2)), *c.preset_transform(preset))
    assert list(out) == expected
