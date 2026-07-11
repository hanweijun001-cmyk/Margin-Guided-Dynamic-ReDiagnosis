# Models

Baseline models use a unified interface:

```python
prediction = model(x)
```

where `x` is shaped `[batch, channels, length]`.

Implemented baselines:

- `cnn.py`: lightweight 1D CNN.
- `resnet1d.py`: ResNet1D with residual blocks.
- `transformer1d.py`: Transformer encoder for 1D windows.

Difficulty-aware components:

- `difficulty/`: signal entropy, spectral entropy, prediction uncertainty, combined score `D` in `[0, 1]`.
- `router/`: YAML-configured router mapping low/medium/high difficulty to CNN/ResNet1D/Transformer.
