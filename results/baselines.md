# Detector Pool — Baselines, Per-Bin Fog Evaluation & Latency

All detectors trained on clear Cityscapes (2,975 train images, 8-class scheme),
from COCO-pretrained weights. Evaluated on Cityscapes val (500 images, 10,168 instances).

| Detector   | Role          | imgsz | mAP50  | mAP50-95 | Epochs              | Status |
|------------|---------------|-------|--------|----------|---------------------|--------|
| YOLO-nano  | light / fast  | 640   | 0.4700 | 0.2760   | 50                  | done   |
| YOLOv8-S   | balanced      | 640   | 0.5410 | 0.3290   | 50                  | done   |
| RT-DETR-L  | high-accuracy | 1280  | 0.5863 | 0.3323   | segmented (see note) | done   |

## Per-class mAP50

| Class      | YOLO-nano | YOLOv8-S | RT-DETR-L |
|------------|-----------|----------|-----------|
| person     | 0.489     | 0.549    | 0.570     |
| rider      | 0.509     | 0.581    | 0.617     |
| car        | 0.695     | 0.742    | 0.781     |
| truck      | 0.385     | 0.406    | 0.472     |
| bus        | 0.538     | 0.636    | 0.732     |
| train      | 0.448     | 0.540    | 0.547     |
| motorcycle | 0.288     | 0.406    | 0.465     |
| bicycle    | 0.405     | 0.465    | 0.506     |

## Inference latency (MEASURED — batch=1, Tesla T4)

| Detector  | imgsz | inference (ms) | median | IQR           | total (ms) |
|-----------|-------|----------------|--------|---------------|------------|
| YOLO-nano | 640   | 6.97           | 6.15   | 5.99–7.43     | 10.67      |
| YOLOv8-S  | 640   | 10.49          | 10.44  | 10.41–10.47   | 13.90      |
| RT-DETR-L | 1280  | 134.73         | 130.56 | 127.77–143.35 | 144.81     |

Protocol: 1000-image sample, 50 warmup iters, each detector at its training resolution,
conf=0.25, Ultralytics `predict` per image. Source: `results/tables/detector_latency_t4.csv`.

**Correction on a superseded figure.** An earlier informal note gave RT-DETR-L as
~35.7 ms. That was a **batched-validation throughput** reading (the per-image slice of a
batched `model.val()` run), not deployment latency. Per-frame routing processes one image
at a time, so the deployment-relevant number is **batch=1 = 135 ms at 1280**. A diagnostic
at imgsz 640 gives RT-DETR-L ≈ 76 ms — still ~7× YOLOv8-S — so downscaling the heavy
detector is not a cheap way to make it affordable (and would cost accuracy, since it is
trained/evaluated at 1280). The batch=1 numbers above are the citable ones.

## Checkpoints
- `checkpoints/yolo_nano_clear.pt`
- `checkpoints/yolov8s_clear.pt`
- `checkpoints/rtdetr_l_clear.pt`

---

## Per-Bin Fog Evaluation (Phase 3 · Task 2)

Definitive RQ1 evidence: each clear-trained detector evaluated per fog-severity bin,
using true mAP (counts false negatives — the failure mode confidence cannot see).

**Eval pool.** 2,000 images binned by the locked DCP estimator (boundaries
0.25 / 0.34 / 0.43, full native resolution, no resize): clear Cityscapes val (500) +
Foggy Cityscapes val at β = 0.005 / 0.01 / 0.02 (1,500). Same 500 underlying scenes
across clear and the three fog densities — content held constant, only fog varies. Each
detector at its training resolution. Source: `results/tables/per_bin_map.csv`.

**Bin populations** (unbalanced by design — fixed physical thresholds, not quantiles):
clear 500 · light 501 · moderate 523 · heavy 476. All exceed the ~100–150 low-confidence
threshold, so no per-bin mAP carries a wide-uncertainty flag.

**Per-bin mAP50-95** (RQ1 criterion metric; mAP50 also in the CSV):

| Detector  | clear  | light  | moderate | heavy  |
|-----------|--------|--------|----------|--------|
| YOLO-nano | 0.2806 | 0.2704 | 0.2083   | 0.1563 |
| YOLOv8-S  | 0.3323 | 0.3104 | 0.2459   | 0.1861 |
| RT-DETR-L | 0.4146 | 0.4010 | 0.3329   | 0.2523 |

### Findings
- **Monotonic drop, every detector, every step** — no reversals. Measured severity
  predicts detection difficulty (descriptive RQ1).
- **Image-level inferential test.** Spearman ρ (per-image severity vs per-image
  recall@IoU0.5, conf=0.25, n=1968): nano −0.434 (p=2e-91), YOLOv8-S −0.474 (p=9e-111),
  RT-DETR-L −0.585 (p=6e-181). All p ≪ 0.001 — the significance a 4-bin correlation
  (n=4) cannot reach. ρ strengthens with detector capacity.
- **RT-DETR-L gap over YOLOv8-S — both readings (corrected).** Absolute mAP50-95 gap by
  bin: 0.082 / 0.091 / 0.087 / 0.066 — largest in the **mid-range**, and it **narrows in
  heavy fog**. Relative gap: 24.8 / 29.2 / 35.4 / 35.6 % — rises through heavy because
  YOLOv8-S's denominator collapses. So RT-DETR-L's advantage is *proportionally* largest
  in heavy fog but *absolutely* largest in light/moderate; heavy fog floors all detectors
  toward a common low. (An earlier "advantage widens with severity" phrasing held only on
  the relative reading — both stated here.)

### Notes / flags
- **Clear-bin mAP ≠ full clear-val baseline.** The clear *bin* is a severity-filtered
  subset (lowest-severity images) plus 65 light-fog images, not the full 500. nano
  (0.281 vs 0.276) and YOLOv8-S (0.332 vs 0.329) track closely; RT-DETR-L's clear-bin
  mAP50-95 (0.415 vs 0.332 baseline) is higher — a **strict-IoU subset effect**, not a
  find-rate anomaly: per-image recall shows RT-DETR-L's clear-bin recall in line with its
  light bin, so it localizes the easiest subset more tightly, lifting the strict mAP
  average. Resolved (was flagged for Task 3/4).
- **Label prerequisites fixed before eval.** Foggy labels were stem-mismatched (image
  stem vs scene-id) → built `labels_matched/`; removed a §5.2 label-doubling remnant
  (11 scenes × 3 β; de-duplicated at load, so mAP unchanged).

---

## Routing implication (Phase 3 · Task 4)

- **RT-DETR-L wins every bin on accuracy** → **no accuracy crossover** between detectors;
  the router cannot choose on accuracy alone. Routing is a **value (accuracy-per-latency)
  decision** — the Pareto question for Phase 4.
- **Step-up efficiency (Δ mAP50-95 per ms):** nano→YOLOv8-S costs +3.5 ms and returns
  8–15 milli-mAP/ms; YOLOv8-S→RT-DETR-L costs +124 ms and returns 0.5–0.7 milli-mAP/ms —
  the balanced step is **11–22× more cost-effective** than the heavy step.
- **Efficiency falls as fog worsens** for every step: the heavy detector is *least*
  cost-effective in heavy fog, because heavy fog degrades all detectors toward a floor.
  A naive "escalate to the heaviest detector in heavy fog" policy is therefore the worst
  value escalation — a non-obvious result for the Phase 4 routing design.
- Headline figure: `results/figures/task4_pareto_accuracy_latency.png` (mAP50-95 vs
  latency, log-x, per bin).

---

## Notes (pool composition)
- Pool spread is monotonic on clear val (0.470 < 0.541 < 0.586) — three distinct
  speed/accuracy operating points, the premise of severity routing.
- RT-DETR-L trained across checkpointed segments due to Colab session limits; stopped at
  validation-mAP convergence (~0.586 plateau from ~epoch 15). Convergence, not a fixed
  epoch count, is the reported criterion.
- RT-DETR-L uses imgsz 1280 (architecture default); YOLO-nano and YOLOv8-S use 640 — a
  deliberate, deployment-relevant choice (each at its native resolution), documented as
  such, not a resolution-controlled comparison.
- Rare classes (truck, motorcycle, train) underperform on all three detectors due to low
  instance counts in Cityscapes (93, 149, 23) — a data limitation, consistent across
  detectors, so it does not bias routing.
