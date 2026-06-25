# Methodology Addendum — Phase 3 Onward

**Severity-Aware Adaptive Inference for Object Detection in Degraded Visual Environments**
Abu Jehad Arafat · MSc Data Science & Machine Learning · State University of Bangladesh

> **Relationship to the Methodology Journal.** The `Methodology_Journal.docx` is a snapshot taken at the *end of Phase 2* — environment, unified 8-class scheme, dataset pipeline rebuild, fog severity estimator (synthetic validation), bin calibration, and the trained three-detector pool. This addendum continues from there and records the design decisions, results, and reasoning for **Phase 3 onward**: the definitive RQ1 closure, the move to real fog, the low-light confound, the routing analysis, the enhance-then-detect baseline, the rain negative, and the multi-dataset generalisation suite. Where the journal and this addendum disagree on status, **this addendum is current.**

---

## 0. What changed since the journal (orientation)

The journal ends optimistic about a routing framework. Phase 3+ produced a more honest, and ultimately stronger, position:

- RQ1 (severity predicts detection difficulty) is **validated** — definitively on synthetic, modestly but significantly on real fog, and partially across additional real datasets.
- RQ2 (routing helps) turned out to be **preliminary and cost-only** — there is no accuracy crossover, so routing cannot win on accuracy. This reframed the whole contribution to **measurement-first**.
- A genuine **low-light confound** was discovered and characterized — a reportable finding, not a defect.
- The **enhance-then-detect** paradigm was tested as a baseline and found to help **conditionally** — shifting the thesis from "don't enhance" to "don't enhance *uniformly*."
- **Rain** measurement failed and is scoped as an open problem.

The throughline: **prose follows evidence.** Every claim below is downgraded or reframed to exactly what the data supports.

---

## 1. RQ1 closure — the inferential statistic (correction to the journal)

The journal frames RQ1 closure around per-bin mAP. That remains the **descriptive** figure, but it is **not** the inferential test, and this is a deliberate correction.

**The problem with a 4-bin correlation.** Correlating mAP against four severity bins gives n = 4 — which cannot reach statistical significance regardless of effect size. An examiner would (rightly) reject a significance claim built on four points.

**The fix: image-level Spearman ρ.** The inferential RQ1 test is the rank correlation between **per-image severity** and **per-image recall@IoU 0.5**, computed **per detector** over thousands of images. This gives genuine statistical power and is the number the thesis defends.

**Why recall, not confidence or per-image mAP.** Fog's dominant failure mode is the **missed object** (false negative). A missed object produces *no detection at all*, so detection **confidence cannot observe it** — confidence can even appear stable as objects vanish. Per-image mAP is unstable on images with few objects. **Recall** (fraction of ground-truth objects found, class-matched, IoU ≥ 0.5) directly measures the failure mode and is stable per image. This aligns with the "annotation-completeness bias" point (CADENet, 2026), reached independently here.

**Synthetic result (definitive).** Per-bin mAP50-95 falls monotonically with severity for every detector, no reversals (nano .281/.270/.208/.156; yolov8s .332/.310/.246/.186; rtdetr .415/.401/.333/.252 across clear/light/moderate/heavy). Image-level ρ (n ≈ 1968): nano −0.434, yolov8s −0.474, rtdetr −0.585, all p ≪ 0.001. ρ **strengthens with detector capacity** — a recurring signature.

---

## 2. RQ1 on real fog (RTTS) — significant but modest, and why

Synthetic validation alone is unconvincing to reviewers, so RQ1 was tested on **RTTS** (4,322 real haze photographs).

**Result.** The relationship holds and is highly significant, but **weaker** than synthetic: overall image-level ρ ≈ −0.126 / −0.152 / −0.128 (nano/yolov8s/rtdetr), all p ≪ 0.001 (n = 4322). Honest framing: a *small* correlation made reliable by large n.

**The within-fog reframe (the honest headline).** The overall ρ is **diluted** by a confound (Section 3). Restricting to genuine fog (excluding the contaminated "clear" bin) strengthens it: ρ ≈ −0.153 / −0.171 / −0.165 for the fog-only slice, and on RT-DETR-L it strengthens monotonically toward dense fog (−0.165 → −0.187 → −0.202). The paper leads with the **within-fog** number alongside the overall, with the confound as the explanation for the gap. All slices are reported (not just the strongest) to avoid cherry-picking.

---

## 3. The low-light confound (a characterized failure mode)

**Discovery.** On RTTS, the lowest-severity ("clear") bin is populated not by clear daytime images but by **dark night scenes**. The dark channel prior measures darkness; it **cannot distinguish "no fog" from "no light."** A pitch-black night image has dark pixels, so it scores *low* severity — as if clear — despite being genuinely hard to detect in. Synthetic Foggy Cityscapes never exhibited this (every synthetic image was a bright daytime scene with fog painted on); real data contains night, so the confound is real-data-specific.

**Diagnosis and bounding (turning a problem into a finding).**
1. Mean image brightness **rises monotonically** with severity bin (92 → 111 → 124 → 150) — proof the "clear" bin is the dark-image bin.
2. Removing dark images changes ρ by only ≈ 0.02 — darkness is a real but **minor** contributor.
3. The relationship **holds within genuine fog** (ρ −0.145 / −0.160 / −0.202) and still strengthens with detector capacity — the same pattern as synthetic.

**Was illumination an independent predictor? (tested, negative.)** A two-factor analysis (per-image partial/multiple Spearman of severity + brightness vs recall) showed brightness adds **< 1% explained variance** beyond severity (ΔR² = 0.004 / 0.006 / 0.009). Severity and brightness are **entangled** (ρ = 0.66), so there is no independent illumination axis to exploit. **Conclusion:** illumination is a *confound to gate at deployment*, **not** a useful second factor. Do not revisit. (A brightness-gate sweep also plateaus at ρ ≈ −0.17 and does not approach synthetic strength — gating cannot "rescue" the correlation, and selecting on it would be improper anyway.)

**Status:** reported as a **finding** — a concrete, characterized limitation of physics-based haze scoring on real data, with a one-line deployment implication (normalise/gate for illumination).

---

## 4. The detector pool — corrected latency

The journal lists RT-DETR-L inference at ~35.7 ms. **This is superseded.** That figure was a *batched-validation throughput* reading (per-image slice of a batched `model.val()` run), not deployment latency. Per-frame routing processes one image at a time, so the deployment-relevant number is **batch=1**:

| Detector | imgsz | batch=1 latency (Tesla T4) |
|----------|-------|----------------------------|
| YOLO-nano | 640 | 6.97 ms |
| YOLOv8-S | 640 | 10.49 ms |
| RT-DETR-L | 1280 | 134.73 ms |

A ~19× spread, not ~22×. RT-DETR-L at imgsz 640 is ≈ 76 ms — still ~7× YOLOv8-S — so downscaling the heavy detector is not a cheap fix (and would cost accuracy). These batch=1 numbers are the citable ones.

---

## 5. RQ2 — routing is cost-aware, not an accuracy win (the reframe)

**The finding that reshaped the thesis: no accuracy crossover.** Per-bin evaluation shows **RT-DETR-L wins on accuracy in every severity bin** — there is no severity at which a cheaper detector is more accurate. Consequence: a routing policy optimizing accuracy degenerates to "always run the heaviest detector," which is not routing. **Routing's only possible value is efficiency** — accuracy per millisecond — the Pareto question.

**Routing v1 (accuracy-floor policy, ε-sweep).** The routed system traces the **same Pareto frontier** as the fixed detectors; it provides tunable intermediate operating points but **does not lift the ceiling** above a single detector. No free lunch.

**The non-obvious, genuine result.** Heavy fog floors *all* detectors toward a common low, so RT-DETR-L's accuracy *edge* is **smallest in heavy fog**. Therefore the value-optimal routing sheds the expensive detector *first* in heavy fog — the **opposite** of the intuitive "escalate to the best model when conditions are worst." That naive escalation is the **worst** value policy. This is a reportable cost-structure insight.

**Status:** PRELIMINARY. The routing numbers are a **weighted approximation**; a pooled-prediction mAP is still required before any routing claim is final, and a domain-adaptation baseline would further harden it. RQ1 carries the contribution; routing is reported honestly as cost-aware.

---

## 6. Enhance-then-detect baseline — conditional, not uniform (thesis reframe)

The thesis originally argued "route, don't enhance." To test the competing paradigm fairly, an **enhance-then-detect** baseline was built as a **controlled** comparison: dehaze the images, run the *same* three detectors with the *same* recall/IoU protocol — enhancement is the only variable changed.

**Dehazer choice (and why it's defensible).** DCP-based dehazing (He et al.) — the canonical, training-free dehazing method, and physically consistent with the severity score (same dark-channel optics), isolating *route-vs-restore* under identical assumptions. Parameters ω = 0.85, t₀ = 0.32, with **guided-filter transmission refinement** (the textbook step that removes blockiness/halos; omitting it would make the baseline a strawman). Parameters were chosen via a visual sweep on dense-fog images; the dehazing-sensitivity figure is itself paper-worthy (restoration is fragile on real fog).

**Result (nuanced — this is the key part).** On RTTS, dehazing **helps detection overall**: mean recall +0.032 / +0.039 / +0.030 (nano/yolov8s/rtdetr), Wilcoxon p ≪ 0.001, ≈ 26 % of images improved vs ≈ 10 % worsened. **But the benefit is severity-dependent:**

| bin | Δrecall nano | yolov8s | rtdetr |
|-----|------|------|------|
| clear | −0.020 | −0.009 | +0.013 |
| light | −0.007 | +0.010 | +0.020 |
| moderate | +0.020 | +0.027 | +0.020 |
| heavy | +0.043 | +0.048 | +0.034 |

Dehazing *removes haze that isn't there* on clear images (mild harm) and pays off most in heavy fog. It also **flattens the severity→recall correlation** (ρ −0.13→−0.05, −0.15→−0.10, −0.13→−0.10) — mechanistically consistent, since enhancement partially undoes the degradation the score measures.

**Thesis reframe (important).** Enhancement *does* help, so pure anti-enhancement is wrong. The defensible position is **"route/process by severity — don't enhance *uniformly*."** Degradation magnitude should govern *whether and how much* to enhance. This is a *stronger* thesis than the original, and the data forced it. (Next step: implement and measure **severity-gated enhancement** to turn this finding into a demonstrated method.)

---

## 7. Rain — negative result, scoped as open problem

The same idea was attempted for rain: a frequency-domain (FFT) measure of vertical streak energy.

**Result.** On 120 rainy + 120 clear BDD100K images, **rainy scored *lower* than clear** (Mann-Whitney p ≈ 1.0) — the opposite of the hypothesis. The score tracks high-frequency scene **sharpness**, not rain; clear scenes are simply sharper, and rain softens the image. BDD's "rainy" label also conflates streaks with wet-road/spray/gloom (no coherent streak signature), and **rain has no single physical intensity parameter** to calibrate against (unlike fog's β).

**Decision.** Restrict the validated framework to **fog**; report rain as an **identified open problem / limitation**. A scoped honest limitation beats a forced weak result. (Revisit only with a different signal, e.g. gradient-orientation, if a supervisor wants rain as a validated axis.)

---

## 8. Generalisation suite — partial confirmation across 4 real-fog datasets

To move RQ1 from "shown on RTTS" toward "generalises," the within-fog severity→difficulty test was replicated on **three additional real-fog datasets**: ACDC-fog, DAWN-fog, Foggy Driving. Total real-fog corpus: **5,223 images**.

**Label-conversion discipline (a hard-won lesson).** Each dataset has its own class scheme. Mapping was done **by class name, verified against each dataset's README**, never by positional index — after a bug where Foggy Driving's class order (0 = car, not 0 = person) was wrongly assumed to match the project scheme, producing *plausible but wrong* numbers that only a visual check caught. Maps used:
- **ACDC-fog** (500: 400 train + 100 val, COCO JSON): categories are exactly the project's 8 classes in order → name-mapped (the name-map made this robust regardless of COCO's 1-based IDs).
- **Foggy Driving** (101, absolute-pixel `bboxGt`, Cityscapes classes): `{0 car, 1 person, 2 bicycle, 3 bus, 4 truck, 5 train, 6 motorcycle, 7 rider}` → project scheme.
- **DAWN-fog** (300, foggy/haze/mist prefixes only): used the **YAML-backed export** (names `['car','person','motorcycle','bus','truck','bicycle','train']`) → name-mapped. The earlier non-YAML DAWN download had a *different* class order (id 3 = car) — a trap; it was discarded.

Every conversion is followed by a **visual class-check** (boxes + class names drawn on samples) before the labels are trusted.

**Results (within-fog Spearman ρ, severity vs per-image recall):**

| Dataset | n (within-fog) | nano | yolov8s | rtdetr | reading |
|---------|----------------|------|---------|--------|---------|
| RTTS | 4121 | −0.153*** | −0.171*** | −0.165*** | strong, all detectors |
| ACDC-fog | 489 | −0.224*** | −0.190*** | −0.030 ns | partial (2 of 3) |
| DAWN-fog | 283 | −0.057 ns | −0.049 ns | −0.135* | weak |
| Foggy Driving | 94 | +0.019 ns | +0.006 ns | −0.138 ns | underpowered |

**Why the weak cases are saturation, not absence (verified — not a bug).** A diagnostic on recall spread, plus **visual inspection of the saturating images with ground-truth boxes**, confirmed:
- **ACDC RT-DETR-L = recall *ceiling*.** Mean recall 0.847, **45 % of images at 1.0**, 0.6 % at 0. RT-DETR finds almost everything regardless of severity → no recall variance to correlate. The recall=1.0 images are genuinely easy low-severity fog with correctly-placed labels. The other two detectors (which have recall headroom) *do* show the relationship.
- **DAWN = recall *floor*.** ~57 % of images at recall 0.0 — clear-trained detectors collapse on DAWN's dense fog (median severity 0.60). The recall=0.0 images are genuinely dense fog where objects are barely visible, labels correct. Floored recall → little gradient.
- **Foggy Driving = underpowered** (n = 94), healthy spreads, simply too small for significance.

Crucially, labels were **visually verified correct** in all saturating cases (`results/figures/saturation_check_*.png`) — the weak ρ is recall saturation / sample size, **not** a label or index error.

**Honest verdict.** The severity→difficulty relationship is **confirmed on RTTS, partially replicated on ACDC-fog (detectors with recall headroom), and weakened — but not contradicted — elsewhere by recall saturation and small samples.** The paper claims exactly this, not "generalises across four datasets." The datasets span different cameras, countries, label provenance, and fog distributions, so partial-but-consistent replication with a mechanistic explanation for the weak cases is a defensible generalisation result.

> **Note on a tempting-but-improper analysis.** Thresholding on recall (dropping saturated images) to recover a stronger ρ was considered and **rejected** — it conditions on the dependent variable, which is circular. The visual saturation figures establish the mechanism more convincingly and cannot be accused of circularity.

---

## 9. Publication position (current)

**Measurement-first**, because routing did not win. The paper leads with: (C1) a validated training-free fog-severity measure that predicts per-image detection difficulty on **real** data (RTTS strong, ACDC partial); (C2) the **low-light confound** as a characterized failure mode; (C3) the **recall-not-confidence** evaluation protocol; (C4) the **cost-structure** insight (no crossover; escalate-in-heavy-fog is the worst policy); (C5) the **conditional-enhancement** finding; and the **rain** negative as a scoped limitation. Route: workshop/conference first, then journal. Insurance principle: RQ1-on-real-fog publishes standalone regardless of routing. Non-negotiables: strong baselines (enhance-then-detect done), real-data credibility, compute argument vs CADENet, public repo + weights at submission.

---

## 10. Process standards adopted mid-project (for reproducibility and review)

- **Verify against saved sources, not memory.** The locked bin boundaries (0.25 / 0.34 / 0.43) were re-confirmed by reading them out of the already-binned RTTS CSV before reusing them on new datasets.
- **Map labels by class name, verified against each dataset's documentation**, never by positional index.
- **Visual verification by default** for every image-touching step (conversion, transformation, evaluation) — this is computer-vision research, and numbers alone hide label bugs (the Foggy Driving case).
- **Idempotent converters** (wipe + rebuild) so re-running is always a clean rebuild.
- **Shared code defined once** (`src/severity/dve_utils.py`); **one notebook per experiment**; **final figures in `results/figures/`, diagnostics in `scratch/`**.
- **Readable code** (descriptive names, docstrings) — the repo is a defense and publication artifact, not scratch.

*End of addendum. This document and the original Methodology Journal together form the complete methodological record; the journal covers Phases 0–2, this addendum covers Phase 3 onward, and where they differ on status this addendum is current.*