# msc-thesis-dve-detection

**Severity-Aware Adaptive Inference for Object Detection in Degraded Visual Environments**

A physics-guided routing framework for fog and rain in autonomous driving.
A lightweight per-image severity estimator (dark-channel transmission for fog;
FFT streak-density for rain) scores how badly each image is degraded, sorts it
into one of four ordinal severity bins, and routes it to one of three detectors
(YOLO-nano, YOLOv8-S, RT-DETR-L) — exactly one detector runs per image. All
routing happens at inference time: no image enhancement, no restoration, no
novel architecture trained. Route, don't enhance.

MSc thesis, State University of Bangladesh, 2026.

## Research questions

- **RQ1 — Can degradation be measured?** Does a physics-based severity score predict how hard detection becomes? *(Validated — see status.)*
- **RQ2 — Does routing by severity help?** Does severity-routed inference beat any single fixed detector on the accuracy/latency trade-off?
- **RQ3 — Does it generalise?** Does a framework tuned on synthetic fog transfer to real fog (RTTS) and to rain (BDD100K)?

## Method in one line

`severity(image) -> bin (clear/light/moderate/heavy) -> detector -> detections`

Severity is computed at full native resolution; bin boundaries (0.25 / 0.34 / 0.43)
are physically anchored and fixed across datasets so bin meaning is stable.

## Repository structure

- `src/severity/` — severity estimators (dark-channel prior for fog; FFT streak-density for rain)
- `src/augmentation/` — synthetic fog/rain augmentation pipelines
- `src/training/` — detector training scripts
- `src/evaluation/` — evaluation and routing-policy code
- `notebooks/` — exploratory and analysis notebooks, one per phase
- `data/` — dataset YAMLs and pointers (raw/processed data not committed)
- `results/tables/` — CSV results
- `results/figures/` — generated figures
- `results/baselines.md` — detector-pool baselines and per-bin fog evaluation

## Status

**Phase 3 complete — RQ1 validated.**

- Detector pool trained on clear Cityscapes (YOLO-nano, YOLOv8-S, RT-DETR-L), monotonic mAP spread.
- Fog evaluation pool binned by the calibrated severity estimator (clear val + Foggy Cityscapes val ×3 β).
- Per-bin mAP50-95 falls monotonically with severity for all three detectors.
- Image-level Spearman ρ (per-image severity vs per-image recall) is significantly negative for every detector (ρ = −0.43 / −0.47 / −0.58, p ≪ 0.001, n = 1968) — the inferential RQ1 result.
- Detector latency measured (batch=1, T4): nano 7.0 ms, YOLOv8-S 10.5 ms, RT-DETR-L 135 ms.

**Next:** Phase 4 — build and evaluate the severity-routing policy (RQ2), accuracy/latency Pareto.

See the project tracker for week-by-week progress.

## License

MIT
