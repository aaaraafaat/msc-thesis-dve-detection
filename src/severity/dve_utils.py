# ============================================================
# dve_utils.py — shared helpers for the whole project (define ONCE, import everywhere)
# Import in any notebook:  from src.severity.dve_utils import *
# ============================================================
import cv2, numpy as np, pandas as pd, shutil
from pathlib import Path
from collections import Counter

ROOT = Path(r"D:\msc-thesis-dve-detection")
OUR_CLASSES = ["person","rider","car","truck","bus","train","motorcycle","bicycle"]
NAME2OUR = {n: i for i, n in enumerate(OUR_CLASSES)}
SEV_BOUNDS = (0.25, 0.34, 0.43)   # LOCKED

def severity_score(img_bgr, patch=15, omega=0.95):
    """DCP fog severity at NATIVE resolution (locked: no resize). omega=0.95 for SCORING."""
    I = img_bgr.astype(np.float64) / 255.0
    mn = np.min(I, axis=2)
    dark = cv2.erode(mn, cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))
    n = max(int(0.001 * dark.size), 1)
    A = I.reshape(-1, 3)[np.argsort(dark.ravel())[-n:]].mean(0)
    mn2 = np.min(I / np.maximum(A, 1e-6), axis=2)
    t = 1.0 - omega * cv2.erode(mn2, cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))
    return float((1.0 - t).mean())

def bin_of(s):
    b0, b1, b2 = SEV_BOUNDS
    return (0,"clear") if s<b0 else (1,"light") if s<b1 else (2,"moderate") if s<b2 else (3,"heavy")

def fresh_dir(name):
    """Wipe + recreate data/processed/<name>/{images,labels} so re-runs are clean (idempotent)."""
    out = ROOT/"data/processed"/name
    if out.exists(): shutil.rmtree(out)
    (out/"images").mkdir(parents=True); (out/"labels").mkdir(parents=True)
    return out

def write_sample(out, stem, ext, src, yolo_lines, severity):
    (out/"labels"/f"{stem}.txt").write_text("\n".join(yolo_lines))
    shutil.copy(src, out/"images"/f"{stem}{ext}")
    b, bn = bin_of(severity)
    return {"stem":stem, "filename":f"{stem}{ext}", "severity":round(severity,4),
            "bin":b, "bin_name":bn, "n_obj":len(yolo_lines)}

def audit(name, df):
    out = ROOT/"data/processed"/name
    ni = len(list((out/"images").glob("*"))); nl = len(list((out/"labels").glob("*.txt")))
    ok = ni == nl == len(df)
    print(f"[{name}] converted:{len(df)} images:{ni} labels:{nl} | stem match: {ok}")
    print("  bins:", df.bin_name.value_counts().reindex(['clear','light','moderate','heavy']).to_dict())
    return ok