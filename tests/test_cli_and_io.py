import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from chimera import core, io
from chimera.cli import inspect_safetensors, main
from tests.test_math_and_alpha import adapter
from tests.test_smoke import make_config


@pytest.fixture
def files(tmp_path):
    a, b, base, out = [str(tmp_path / (name + ".safetensors")) for name in ("a", "b", "base", "out")]
    meta = {"ss_network_dim": "4", "ss_network_alpha": "2", "id": "test"}
    save_file(adapter(), a, metadata=meta)
    save_file(adapter(16, 8), b, metadata=meta)
    save_file({"x.weight": torch.eye(18), "z": torch.ones(3)}, base)
    return a, b, base, out


@pytest.mark.parametrize("space", ["auto", "delta"])
def test_merge_apply(files, space):
    a, b, base, out = files
    assert main(["merge", a, b, "--space", space, "--output", out]) == 0
    state, meta = io.load_state_dict_with_metadata(out)
    assert state["x.lora_A.weight"].shape == (16, 18)
    assert "ss_network_dim" not in meta and "ss_network_alpha" not in meta and meta["id"] == "test"
    del state
    assert main(["apply", a, b, "--method", "cat", "--base", base, "--output", out]) == 0
    torch.testing.assert_close(io.load_state_dict(out)["x.weight"].diag(),
                               torch.tensor([2.] * 4 + [1.5] * 12 + [1.] * 2))


def test_apply_config_and_rules(files, tmp_path):
    a, _, base, out = files
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"method": "linear", "weights": [2], "per_key_rules": [
        {"pattern": "^x$", "method": "ties_svd", "density": "auto", "lambda": 3}]}))
    assert main(["apply", a, "--config", str(cfg), "--base", base, "--output", out]) == 0
    assert io.load_state_dict(out)["x.weight"][0, 0].item() == pytest.approx(4)
    assert main(["merge", a, "--config", str(cfg), "--output", out]) == 0
    assert io.load_state_dict(out)["x.alpha"].item() == 4


@pytest.mark.parametrize("command", ["inspect", "rank-sweep", "conflicts"])
def test_formats(command, files, capsys):
    a, b, *_ = files
    args = [a, b] if command == "conflicts" else ["--input", a]
    if command == "rank-sweep":
        args += ["--ranks", "2,4"]
    for fmt in ["json", "text"]:
        assert main([command, *args, "--format", fmt]) == 0
        output = capsys.readouterr().out
        if fmt == "json":
            assert json.loads(output)
        else:
            assert "x" in output and "{" not in output


def test_bad_pair_filtered(files):
    a, *_ = files
    state = adapter()
    state["x.lora_B.weight"] = torch.eye(3)
    state["other.lora_A.weight"] = torch.eye(2)
    save_file(state, a)
    report = inspect_safetensors(a, 2, ["x|other"], ["other"], False, None)
    assert report["key_count"] == 3 and report["lora_module_count"] == 1
    assert "rank mismatch" in report["modules"][0]["error"]


def test_grid(files, capsys):
    a, b, *_ = files
    assert main(["search", a, b, a, "--grid", "0,0.5,1"]) == 0
    trials = json.loads(capsys.readouterr().out)["trials"]
    assert len(trials) > 3
    assert all(sum(t["weights"]) == pytest.approx(1) for t in trials)


def test_weights_only(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"model": {"state_dict": adapter()}}, path)
    with patch.object(torch, "load", wraps=torch.load) as load:
        assert set(io.load_state_dict(path)) == set(adapter())
        load.assert_called_once_with(path, map_location="cpu", weights_only=True)


def test_lazy_base_and_extract(files):
    _, _, base, out = files
    cfg = make_config()
    state = {"x.weight": torch.eye(18), "z": torch.ones(3, dtype=torch.float16)}
    result = core.apply_lora_to_base(state, [adapter()], cfg, [], "", "", 1)
    assert result["z"] is state["z"]
    torch.testing.assert_close(state["x.weight"], torch.eye(18))
    with patch.object(io, "load_state_dict_with_metadata", side_effect=AssertionError):
        result = core.apply_lora_to_base(Path(base), [adapter()], cfg, [], "", "", 1)
        save_file(result, out)
        cfg.include = ["x"]
        extracted = core.extract_lora_from_models(base, out, cfg, "")
        restored = core.apply_lora_to_base(base, [extracted], cfg, [], "", "", 1)
    torch.testing.assert_close(result["x.weight"], restored["x.weight"])


def test_launcher(tmp_path):
    script = Path(__file__).resolve().parents[1] / "chimera_cli.py"
    result = subprocess.run([sys.executable, "-E", str(script), "--help"], cwd=tmp_path,
                            check=True, capture_output=True, text=True)
    assert "rank-sweep" in result.stdout


def test_convert_cli(files):
    a, _, _, out = files
    assert main(["convert", "--input", a, "--output", out, "--preset", "kohya"]) == 0
    assert set(io.load_state_dict(out)) == {"x.lora_down.weight", "x.lora_up.weight", "x.alpha"}
    state = {"lora_attn.lora_a.weight": torch.eye(2), "lora_attn.lora_alpha": torch.tensor(2.)}
    save_file(state, a)
    assert main(["convert", "--input", a, "--output", out, "--rename-lora"]) == 0
    assert set(io.load_state_dict(out)) == {"lora_attn.lora_A.weight", "lora_attn.lora_alpha"}


def test_extract_cli(files):
    a, _, base, out = files
    assert main(["apply", a, "--base", base, "--output", out]) == 0
    assert main(["extract", "--base", base, "--tuned", out, "--svd-rank", "4", "--output", a]) == 0
    result = io.load_state_dict(a)
    delta = result["x.lora_B.weight"] @ result["x.lora_A.weight"]
    torch.testing.assert_close(delta, torch.eye(18, 4) @ torch.eye(4, 18) / 2)
