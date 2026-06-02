# Detector Pool — Baselines & Per-Bin Fog Evaluation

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

## Inference speed (INFORMAL — not yet rigorously profiled)
- YOLO-nano: ~1.6 ms/image
- RT-DETR-L: ~35.7 ms/image
- YOLOv8-S: not recorded

These figures were observed incidentally during training/validation, **not** under a
controlled protocol. They are placeholders, not citable numbers. Rigorous latency
profiling — all detectors on identical Colab Pro T4 hardware, identical input pipeline,
fixed warmup, ≥1000 images, mean + IQR — is a Phase 4 deliverable. Each detector will be
profiled at its own training resolution (see resolution note below).

## Checkpoints
- `checkpoints/yolo_nano_clear.pt`
- `checkpoints/yolov8s_clear.pt`
- `checkpoints/rtdetr_l_clear.pt`

---

## Per-Bin Fog Evaluation (Phase 3 · Task 2)

The definitive RQ1 evidence: each clear-trained detector evaluated per fog-severity bin.
Replaces the Week-4 confidence proxy with true mAP, which counts false negatives (missed
objects) — the failure mode confidence cannot see.

**Evaluation pool.** 2,000 images binned by the locked DCP severity estimator
(boundaries 0.25 / 0.34 / 0.43, computed at full native resolution, no resize):
clear Cityscapes val (500) + Foggy Cityscapes val at β = 0.005 / 0.01 / 0.02 (1,500).
Same 500 underlying scenes across clear and the three fog densities, so content is held
constant and only fog varies. Each detector run at its training resolution (nano / S at
640, RT-DETR-L at 1280). Source: `results/tables/per_bin_map.csv`; eval in notebook 07.

**Bin populations** (unbalanced by design — fixed physical thresholds, not quantiles):

| Bin      | Images | Composition                                   |
|----------|--------|-----------------------------------------------|
| clear    | 500    | 435 clear-source + 65 light-fog (β=0.005 <0.25) |
| light    | 501    | mostly β=0.005, some clear-tail and β=0.01    |
| moderate | 523    | mostly β=0.01                                 |
| heavy    | 476    | mostly β=0.02                                 |

All bins exceed the ~100–150 low-confidence threshold, so no per-bin mAP carries a
wide-uncertainty flag.

**Per-bin mAP50-95** (the RQ1 criterion metric; mAP50 also in the CSV):

| Detector  | clear  | light  | moderate | heavy  |
|-----------|--------|--------|----------|--------|
| YOLO-nano | 0.2806 | 0.2704 | 0.2083   | 0.1563 |
| YOLOv8-S  | 0.3323 | 0.3104 | 0.2459   | 0.1861 |
| RT-DETR-L | 0.4146 | 0.4010 | 0.3329   | 0.2523 |

### Findings
- **Monotonic drop, every detector, every step** — no reversals. mAP50-95 falls as
  measured severity rises, demonstrating (descriptively) that the severity score predicts
  detection difficulty. This is the metric that counts false negatives, which the Week-4
  confidence proxy could not.
- **Drop steepens at moderate→heavy** — the routing-critical boundary. Clear→light is
  shallow (RT-DETR-L loses ~0.014), consistent with clear and light routing to the same
  fast detector; moderate→heavy is steep (RT-DETR-L loses ~0.081). Damage concentrates
  exactly where routing escalates to the heavy detector.
- **RT-DETR-L earns its pool slot on the criterion metric, under fog.** On clear val its
  mAP50-95 edge over YOLOv8-S is within noise (0.332 vs 0.329); under degradation it
  separates and the gap widens with severity (heavy: 0.252 vs 0.186, ~35% relatively
  higher). Ordering holds in every bin (RT-DETR-L > YOLOv8-S > nano throughout).
- **Caveat — no accuracy crossover here.** RT-DETR-L wins every bin on accuracy alone, so
  this table does not by itself justify routing; the routing payoff is an
  accuracy-vs-latency (Pareto) question, decided in Phase 4 with rigorous latency numbers,
  not from accuracy alone.

### Notes / flags
- **Clear-bin mAP ≠ full clear-val baseline.** The clear *bin* is a severity-filtered
  subset (the lowest-severity images) plus 65 light-fog images — not the full 500-image
  clear val. So bin-0 numbers should track, but not equal, the clear baselines above.
  nano (0.281 vs 0.276) and YOLOv8-S (0.332 vs 0.329) track closely; **RT-DETR-L's
  clear-bin mAP50-95 (0.415) sits notably above its clear-val baseline (0.332)** — larger
  than the subset effect alone obviously explains. Flagged to reconcile during Task 3 /
  crossover analysis (candidate causes: the bin excludes the harder bright-sky clear
  images RT-DETR-L localizes worst; RT-DETR's known mAP50-vs-mAP50-95 sensitivity).
- **Label prerequisites fixed before eval.** Processed foggy labels were stem-mismatched
  (image stem `..._leftImg8bit_foggy_beta_X` vs label scene-id `frankfurt_..._052120`),
  which would make Ultralytics find zero labels and report false mAP≈0; resolved by
  building `labels_matched/` copies named to the image stem. Also removed a §5.2
  label-doubling remnant (11 scenes × 3 β; Ultralytics had already de-duplicated at load,
  so mAP is unchanged — the fix only cleans source data and logs).

---

## Notes (pool composition)
- Pool spread is monotonic on clear val: YOLO-nano (0.470) < YOLOv8-S (0.541) <
  RT-DETR-L (0.586), confirming three distinct speed/accuracy operating points — the
  premise of severity-based routing.
- RT-DETR-L trained across multiple checkpointed segments due to Colab session limits;
  stopped at validation-mAP convergence (~0.586 plateau from ~epoch 15). Convergence, not
  a fixed epoch count, is the reported criterion.
- RT-DETR-L uses imgsz 1280 (architecture default); YOLO-nano and YOLOv8-S use 640.
  This is a deliberate, deployment-relevant choice (each detector at its native
  resolution), documented as such — not a resolution-controlled comparison. The same
  convention is used in the per-bin evaluation and will be used in Phase 4 latency
  profiling.
- Rare classes (truck, motorcycle, train) underperform on all three detectors due to low
  instance counts in Cityscapes (93, 149, 23 instances respectively) — a data limitation,
  not a model fault. The per-class pattern is consistent across detectors, so it does not
  bias routing decisions.