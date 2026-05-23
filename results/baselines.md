# Detector Baselines — clear Cityscapes val (500 images, 8-class)

| Detector     | mAP50 | mAP50-95 | Epochs | Notes                    |
|--------------|-------|----------|--------|--------------------------|
| YOLOv8-S     | 0.541 | 0.329    | 50     | imgsz 640, batch 16      |
| RT-DETR-R18  | —     | —        | —      | pending                  |
| YOLO-nano    | —     | —        | —      | pending                  |

Per-class mAP50 (YOLOv8-S): car .742, bus .636, rider .581, person .549,
train .540, bicycle .465, truck .406, motorcycle .406