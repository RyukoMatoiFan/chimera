# Chimera

Merge, apply, extract, convert and inspect LoRA adapters with PyTorch and safetensors.

## Install

Use Python 3.9 or newer with a compatible PyTorch build. From the repository root on Windows run

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e .
```

On Linux and macOS activate the environment with `source .venv/bin/activate`.
The installed commands are `chimera` and `chimera-gui`. With dependencies already installed,
run `python chimera_cli.py` or `python chimera_gui.py` directly. On Windows,
`run_gui.bat` sets up a local environment on first use.

## Examples

```bash
chimera check a.safetensors b.safetensors
chimera inspect --input a.safetensors --format text --fast
chimera merge a.safetensors b.safetensors --weights 0.6,0.4 --space delta --svd-rank 16 --output merged.safetensors
chimera merge a.safetensors b.safetensors --method adaptive --auto-strength --report --output adaptive.safetensors
chimera apply a.safetensors b.safetensors --method cat --base model.safetensors --output tuned.safetensors
chimera extract --base model.safetensors --tuned tuned.safetensors --svd-rank 16 --output extracted.safetensors
chimera convert --input a.safetensors --preset kohya --output converted.safetensors
chimera rank-sweep --input a.safetensors --ranks 4,8,16 --format text
chimera conflicts a.safetensors b.safetensors --format text
chimera search a.safetensors b.safetensors c.safetensors --grid 0,0.5,1
```

## Choosing a merge

- `--space auto` uses factor arithmetic for compatible pairs and switches each module to delta arithmetic when ranks or key conventions differ. Factor arithmetic merges A and B independently and can introduce cross terms. Forced factor mode requires matching shapes.
- `--space delta` merges scaled updates before SVD. The default rank is the largest input rank for that module, capped at the matrix dimensions. Smaller ranks can discard information. Explicit `svd` and `*_svd` methods operate on deltas. `cat` preserves the weighted sum without rank truncation.
- Apply combines deltas directly. Use a separate output path. Apply and extract read safetensors weights on demand. Apply retains the output mapping through serialization and shares untouched tensors with their original dtype.
- Input factors can use PEFT A/B (including a named adapter), lowercase a/b, or Kohya down/up suffixes. Use one pair per module per file. The first contributing pair sets the output names. A scalar `.alpha` or `.lora_alpha` scales the update by alpha divided by rank. Missing alpha implies unit scale. Merged factors absorb this scale and any emitted alpha equals the output rank.
- Conv2d updates use a flattened down kernel and pointwise up projection. For two spatial factors, matching kernel positions are contracted over rank. This convention preserves kernel size and differs from sequential spatial convolutions.
- DoRA, bias and direct differences, modules_to_save, LoHa and LoKr tensors are unsupported. Check reports them and merge/apply warn and skip them. Check the warnings before using a partial adapter.
- Conversion changes key conventions. Kohya writes down/up and alpha. PEFT and Diffusers write A/B, and Diffusers removes a leading `base_model.model.`. Use prefix and regex options for model-specific module names.
- Use `--dtype` for input casting. Math uses float32. Use `--output-dtype` for float16, bfloat16, float32, float8_e4m3fn or float8_e5m2. FP8 requires support in the installed PyTorch and file format.

## Configuration and diagnostics

Merge and apply accept a JSON file via `--config`. Rules match module names with regular expressions.

```json
{
  "method": "linear",
  "weights": [0.6, 0.4],
  "per_key_rules": [
    {"pattern": "attn", "method": "ties_svd", "density": "auto", "lambda": 0.8}
  ]
}
```

Use `--fast` to skip inspection norms and sparsity. Inspection checks its timeout between modules.
Diagnostics default to JSON. Search uses normalized grid combinations for three or more inputs,
so trial counts grow exponentially. Use `--samples` for a bounded random search.

In the GUI, Run streams command output to the log. Cancel stops the subprocess and may leave an incomplete output file.

## Development

With pytest installed, run `python -m pytest -q`. Tests use synthetic tensors and require no network or display.
See [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md).

## License

MIT
