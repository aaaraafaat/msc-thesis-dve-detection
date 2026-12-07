# Severity-Aware Inference and the Limits of Physics-Based Perception-Difficulty Estimation in Degraded Visual Environments

MSc thesis · Data Science & Machine Learning · State University of Bangladesh
Author: Abu Jehad Arafat ([@aaaraafaat](https://github.com/aaaraafaat)) · Supervisor: Prof. Pintu Chandra Shil

---

## TL;DR — the finding

A lightweight, training-free physics-based score (the **dark channel prior**, DCP) can estimate how badly fog will degrade object detection — **but only within a regime that cannot be defined from the image's appearance.** This work characterizes *where* and *why* it fails on real fog.

On real fog (RTTS), the failures of the low-severity regime split into **two structurally different kinds**:

- **Kind 1 — flaggable** (n = 71): darkness, coloured dust, bright uniform haze. Distinctive appearance; excludable by scene filters.
- **Kind 2 — photometrically invisible** (n ≈ 178, **~3× larger**): ordinary grey daylight fog, **statistically indistinguishable from genuinely clear scenes on every measured property** (brightness, saturation, contrast, colour), yet detection recall collapses to ~0.11.

The dominant failure (Kind 2) is caused by a known but under-studied term in the dark channel's own physics — a **scene-content transmission offset** that is *per-scene*, which the method's single *global* correction constant cannot recover. Dark content seen through fog (dark clothing, vehicles, shadows) satisfies the dark channel, so the score reads the scene as clear.

Two **pre-registered experiments** establish the limit:
- **Envelope test:** an a-priori appearance filter does **not** recover the severity→difficulty relationship — **55% of the invisible failures fall inside the "good-looking" band.**
- **Remedy test:** training-free normalization fixes the flaggable modes but **cannot** improve the dominant one — it is neither an illumination nor a colour problem.

**The limit:** the dominant failure's signature is not in the image's appearance at all — it is in the fog × scene-content interaction, observable only through the downstream task. No appearance-based method (filtering *or* normalization) can reach it.

### Headline numbers

| Result | Value |
|---|---|
| True low-severity failure rate (recall-verified) | **47.5%** (vs 12.4% from appearance alone) |
| Invisible-fog recall (vs clear ~0.88) | **0.11** |
| Invisible-fog brightness (vs clear 116) | 117 — indistinguishable |
| Invisible failures inside the a-priori envelope | **55.4%** |
| Within-fog correlation recovery inside envelope (strongest detector) | **−0.187 → −0.078** (worse, not better) |
| Normalization effect on overall correlation | −0.157 → −0.125 / −0.164 (no improvement) |

> **Scope.** This is a *characterization*, not a working system. The invisible-fog scenes are **moderate, content-entangled fog whose detection impact is disproportionate to their mild appearance** — not dense whiteouts. The severity→difficulty relationship is confirmed on RTTS, partially replicated on ACDC-fog, and saturation-limited on other datasets; it is not claimed to generalise broadly. Routing detectors by severity yields no accuracy crossover (cost-only). Rain is an open problem.

---

## Key figures

| Figure | What it shows |
|---|---|
| `results/figures/failure_mode_taxonomy.png` | **Centerpiece** — the two kinds of failure, one panel per mode |
| `results/figures/envelope_test.png` | The correlation does not recover inside the a-priori appearance envelope |
| `results/figures/normalization_preview.png` | Normalization fixes flaggable modes, not the dominant one |
| `results/figures/rq1_per_bin_map_curves.png` | Detection accuracy falls monotonically with measured severity |

---

## The mechanism, briefly

Writing the per-patch transmission honestly (Lee et al. 2016, Eq. 16; Yang et al. 2021):

```
t(x) = 1 − min(I/A) + t(x)·min(J/A)
                       └── dropped by DCP, assuming (J/A)^dark ≈ 0 ──┘
```

When a foggy scene retains genuinely dark content, `(J/A)^dark` is **not** zero, the dropped positive term over-estimates transmission, and severity **under-reads** the fog.

The precise claim (not "DCP under-estimates transmission" — the attenuation constant ω already partially compensates): the offset is **scene-content-dependent (per-image)** while ω is **global (one constant)**. A global constant cannot correct a per-scene offset, so clear scenes and foggy-but-dark-content scenes collapse to the same severity — and become photometrically indistinguishable. This is the **dark-content mirror** of the documented bright/near-airlight DCP failure; it is invisible precisely because under-reading leaves no artifact.

---

## Reproducing the results

### Environment

```bash
# Python 3.10
conda create -n thesis python=3.10
conda activate thesis
pip install -r requirements.txt          # ultralytics 8.4.x, opencv, numpy, pandas, scipy, matplotlib
```

- Severity scoring, analysis, and figures run on CPU.
- Detector evaluation (per-image recall) uses a GPU.

### Data

| Dataset | Role | Source |
|---|---|---|
| Cityscapes (clear) | clear-weather training/validation | cityscapes-dataset.com |
| Foggy Cityscapes (beta = 0.005/0.01/0.02) | synthetic fog, controlled density | Sakaridis et al. 2018 |
| **RTTS** | **real fog — primary (failure characterization)** | RESIDE benchmark (Li et al. 2019) |
| ACDC-fog, DAWN-fog, Foggy Driving | real-fog generalisation suite | respective releases |
| BDD100K (rain subset) | rain (negative result) | bdd-data.berkeley.edu |

Place raw images under `data/raw/<dataset>/` and YOLO-format labels under `data/processed/`. The 8-class scheme (`0 person, 1 rider, 2 car, 3 truck, 4 bus, 5 train, 6 motorcycle, 7 bicycle`) is defined in `src/severity/dve_utils.py`. Map dataset labels by class **name**, not positional index, and verify visually after conversion.

### Pipeline

```bash
# 1. Score DCP severity (omega=0.95, full native resolution, no resize) and bin it
#    -> results/tables/phase3_severity_bins_rtts.csv
python -m src.severity.score_dataset --dataset rtts

# 2. Per-image recall across the detector pool (GPU)
#    -> results/tables/per_image_recall_rtts.csv
python -m src.eval.per_image_recall --dataset rtts

# 3. Failure-mode characterization, taxonomy, and the two reachability experiments
#    (discovery -> taxonomy -> envelope test -> remedy test)
jupyter notebook notebooks/11_illumination_2factor.ipynb
```

The severity bin boundaries are **0.25 / 0.34 / 0.43**, calibrated once against the clear-Cityscapes distribution and the synthetic-density means, and held fixed throughout (verifiable in `results/tables/phase3_severity_bins_rtts.csv`).

---

## Repository structure

```
.
├── src/
│   ├── severity/
│   │   ├── dve_utils.py         # DCP severity, 8-class scheme, label maps
│   │   └── score_dataset.py     # severity scoring + binning
│   └── eval/
│       └── per_image_recall.py  # per-image recall across the detector pool
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 11_illumination_2factor.ipynb   # discovery -> taxonomy -> envelope -> remedy
├── results/
│   ├── tables/                  # result CSVs (see below)
│   └── figures/                 # paper-ready figures
└── README.md
```

### Result tables (`results/tables/`)

| File | Contents |
|---|---|
| `phase3_severity_bins_rtts.csv` | per-image severity + bin |
| `per_image_recall_rtts.csv` | per-image recall per detector |
| `rtts_failure_mode_classification.csv` | per-image failure-mode label + scene properties |
| `failure_mode_taxonomy_summary.csv` | the taxonomy table (mode, n, recall, properties, mechanism) |
| `envelope_test_spearman.csv` | envelope test: within-fog correlation inside/outside the band |
| `normalization_remedy.csv` | remedy test: severity per mode, original vs normalized |

---

## Research questions and findings

| RQ | Question | Finding |
|---|---|---|
| **RQ1** | Can a physics-based score measure fog degradation and predict detection difficulty? | **Validated** (synthetic strong; real fog significant) — and **characterized where it fails**, the core contribution |
| **RQ2** | Does routing by severity improve the accuracy/speed trade-off? | **No accuracy crossover** — value is cost (accuracy-per-ms) only |
| **RQ3** | Does it generalise — to real fog, and to rain? | Fog: confirmed on RTTS, partial on ACDC, saturation-limited elsewhere. **Rain: open problem** |

---

## Method summary

- **Severity estimator:** dark channel prior — per-pixel RGB minimum, 15x15 minimum filter, atmospheric light from the brightest dark-channel pixels, transmission `t = 1 - omega*dark(I/A)` with omega = 0.95, severity = mean(1 - t), computed at full native resolution.
- **Detector pool:** YOLO-nano and YOLOv8-S at input 640, RT-DETR-L at 1280, all trained identically on clear Cityscapes from COCO-pretrained weights.
- **Difficulty signal:** per-image recall at IoU 0.5 against ground truth, not detector confidence (confidence is blind to the false negatives fog produces).
- **Validation:** image-level Spearman correlation between severity and per-image recall, per detector.

---

## Citation

```bibtex
@mastersthesis{arafat2026_dcp_fog,
  author = {Abu Jehad Arafat},
  title  = {Severity-Aware Inference and the Limits of Physics-Based
            Perception-Difficulty Estimation in Degraded Visual Environments},
  school = {State University of Bangladesh},
  year   = {2026}
}
```

## Key references

He et al. (CVPR 2009) — dark channel prior · Lee et al. (EURASIP 2016) — DCP review, the transmission offset · Yang et al. (IET 2021) — amended dark channel · Bronte et al. (ITSC 2009) and Radescu & Gellert (2023) — vision-based fog assessment · Sakaridis et al. (IJCV 2018) — Foggy Cityscapes · Li et al. (TIP 2019) — RESIDE / RTTS.

## Contact

[@aaaraafaat](https://github.com/aaaraafaat) · issues and questions welcome via the repository issue tracker.
