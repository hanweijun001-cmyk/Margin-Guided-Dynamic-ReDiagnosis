# Evaluate

This directory contains evaluation helpers and phase-1 smoke tests.

Metrics supported:

- Accuracy
- Precision
- Recall
- F1
- Parameter count
- FLOPs when `torch` and `thop` are installed
- Inference latency when `torch` is installed

Expected experiment artifacts under `results/`:

- `config.yaml`
- training log
- checkpoint
- `metrics.json`
- CSV results
- PNG plots

Phase 1 does not run training.
