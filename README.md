# Chimera

Toolkit for merging, inspecting, converting, and applying LoRA adapters.

## Install

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## CLI

```bash
python chimera_cli.py --help
python chimera_cli.py inspect --input path/to/adapter.safetensors --top-n 5 --fast --timeout 30
python chimera_cli.py merge a.safetensors b.safetensors --output merged.safetensors --method ties
python chimera_cli.py apply adapter.safetensors --base model.safetensors --output merged.safetensors
python chimera_cli.py convert --input adapter.safetensors --output adapter_out.safetensors --preset kohya
python chimera_cli.py check adapter.safetensors
python chimera_cli.py search a.safetensors b.safetensors --samples 10 --seed 42
```

## GUI

```bash
python chimera_gui.py
```

## Notes

- Use `--fast` for large LoRA inspection. Set `--timeout` to cap runtime.
- `chimera_cli.py` and `chimera_gui.py` run from source without needing pip install.

## Contributing

See CONTRIBUTING.md.

## Security

See SECURITY.md.

## License

MIT
