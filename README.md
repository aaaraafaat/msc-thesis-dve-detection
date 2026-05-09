# msc-thesis-dve-detection

**Severity-Aware Adaptive Inference for Object Detection in Degraded Visual Environments**

A physics-guided routing framework for fog and rain in autonomous driving.
A lightweight per-image severity estimator (dark-channel transmission for fog,
streak-density for rain) routes inputs to one of three detector configurations
(YOLOv8-S, RT-DETR-R18, YOLO-nano) selected for that severity regime. All
routing happens at inference time — no novel architecture is trained.

MSc thesis, State University of Bangladesh, 2026.

## Repository structure

- `src/severity/` — severity estimators (dark-channel prior for fog; FFT streak-density for rain)
- `src/augmentation/` — synthetic fog/rain augmentation pipelines
- `src/training/` — detector training scripts
- `src/evaluation/` — evaluation and routing-policy code
- `notebooks/` — exploratory notebooks per phase
- `data/` — dataset YAMLs and pointers (large data not committed)
- `results/tables/` — CSV results
- `results/figures/` — generated figures

## Status

Phase 2 (severity estimator + detector pool training) — in progress.
See the project tracker for week-by-week progress.

## License

MIT
