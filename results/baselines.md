# Detector Pool — Clear-Weather Baselines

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

## Inference speed
- YOLO-nano: 1.6 ms/image
- RT-DETR-L: 35.7 ms/image
- (YOLOv8-S: not recorded — can be measured if needed for routing analysis)

## Checkpoints
- `checkpoints/yolo_nano_clear.pt`
- `checkpoints/yolov8s_clear.pt`
- `checkpoints/rtdetr_l_clear.pt`

## Notes
- Pool spread is monotonic: YOLO-nano (0.470) < YOLOv8-S (0.541) < RT-DETR-L (0.586),
  confirming three distinct speed/accuracy operating points — the premise of
  severity-based routing.
- RT-DETR-L trained across multiple checkpointed segments due to Colab session
  limits; stopped at validation-mAP convergence (~0.586 plateau from ~epoch 15).
- RT-DETR-L uses imgsz 1280 (architecture default); YOLO-nano and YOLOv8-S use 640.
  Resolution difference to be noted when comparing detectors in the routing analysis.
- Rare classes (truck, motorcycle, train) underperform on all three detectors due
  to low instance counts in Cityscapes (93, 149, 23 instances respectively) —
  a data limitation, not a model fault.