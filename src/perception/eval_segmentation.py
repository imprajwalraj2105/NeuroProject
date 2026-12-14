"""Re-score saved lesion predictions against ground truth (no GPU needed).

    python -m src.perception.eval_segmentation --run unet_r34 --split test

Uses the probability maps in outputs/predictions/<run>/, so it is quick to re-run
after fixing ground truth or changing the metric. Scored at the same working
width as training (default 1440 px).
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src import config as C
from src.common.imageio import fov_mask
from src.perception.seg_data import load_scaled
from src.perception.seg_metrics import lesion_metrics


def main(a):
    man = pd.read_csv(C.MANIFEST)
    rows = man[(man.subset == "segmentation") & (man.split == a.split)]
    probs, gts, fovs = [], [], []
    for r in rows.itertuples():
        img, m = load_scaled(r, a.width)
        h, w = img.shape[:2]
        p = np.stack([cv2.resize(np.array(Image.open(C.PRED_DIR / a.run / f"{r.image_id}_{les}.png")),
                                 (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                      for les in C.LESIONS])
        probs.append(p); gts.append(m.transpose(2, 0, 1)); fovs.append(fov_mask(img))
        print(r.image_id)
    met = lesion_metrics(probs, gts, fovs)
    out = C.METRICS_DIR / f"segmentation_{a.run}_all_{a.split}.json"
    out.write_text(json.dumps(met, indent=1))
    print(json.dumps(met, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    ap.add_argument("--split", default="test")
    ap.add_argument("--width", type=int, default=1440)
    main(ap.parse_args())
