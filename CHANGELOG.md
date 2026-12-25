# Changelog

## Unreleased

- Support named PEFT adapters, Kohya keys, Conv2d factors and FP8 storage.
- Apply alpha scaling consistently and merge mixed ranks in delta space.
- Handle degenerate interpolation, automatic density, weighted adaptive selection and per-module overrides.
- Load tensor-only checkpoints, read base safetensors lazily and clear stale rank metadata.
- Add directional conversion presets, text diagnostics and grid search for multiple adapters.
- Stream GUI jobs with cancellation and expose merge controls and diagnostics.
- Run offline numerical, file, CLI and headless GUI tests with pytest.

## 0.1.0

- Initial release.
