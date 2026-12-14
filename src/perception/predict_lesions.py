"""M1 - Run the trained segmenter and save lesion probability maps.

Output: outputs/predictions/<run>/<image_id>_<MA|HE|EX|SE>.png
(uint8, probability x 255, at the image's ORIGINAL resolution)

    # IDRiD segmentation test set (27 images) + metrics
    python -m src.perception.predict_lesions --split test --eval

    # any other images, e.g. 50 APTOS validation images
    python -m src.perception.predict_lesions --source APTOS --subset grading --split val --limit 50
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src import config as C
from src.common.imageio import fov_mask, load_rgb
from src.perception.seg_data import load_scaled, sliding_predict
from src.perception.seg_metrics import lesion_metrics
from src.perception.train_segmenter import build_model


def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(C.CKPT_DIR / a.run / "best.pt", map_location=device, weights_only=False)
    model = build_model(ck["encoder"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    width, patch = ck["width"], ck["patch"]
    print(f"loaded {a.run} (epoch {ck['epoch']}, val mean AUPR {ck['val']['mean_aupr']})")

    man = pd.read_csv(C.MANIFEST)
    rows = man[man.subset == a.subset]
    if a.source:
        rows = rows[rows.source == a.source]
    if a.split:
        rows = rows[rows.split == a.split]
    if a.limit:
        rows = rows.head(a.limit)
    out_dir = C.PRED_DIR / a.run
    out_dir.mkdir(parents=True, exist_ok=True)

    probs, gts, fovs = [], [], []
    for i, r in enumerate(rows.itertuples(), 1):
        rgb = load_rgb(r.image_path)
        H, W = rgb.shape[:2]
        img = cv2.resize(rgb, (width, round(H * width / W)), interpolation=cv2.INTER_AREA)
        prob = sliding_predict(model, img, device, patch, tta=not a.no_tta)
        for k, les in enumerate(C.LESIONS):
            full = cv2.resize(prob[k], (W, H), interpolation=cv2.INTER_LINEAR)
            Image.fromarray((np.clip(full, 0, 1) * 255).astype(np.uint8)).save(out_dir / f"{r.image_id}_{les}.png")
        if a.eval and r.subset == "segmentation":
            _, m = load_scaled(r, width)
            probs.append(prob); gts.append(m.transpose(2, 0, 1)); fovs.append(fov_mask(img))
        print(f"[{i}/{len(rows)}] {r.image_id}")

    if a.eval and probs:
        met = lesion_metrics(probs, gts, fovs)
        tag = f"{a.run}_{a.source or 'all'}_{a.split or 'all'}"
        (C.METRICS_DIR / f"segmentation_{tag}.json").write_text(json.dumps(met, indent=1))
        print(json.dumps(met, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    ap.add_argument("--subset", default="segmentation")
    ap.add_argument("--source", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval", action="store_true", help="compute AUPR / Dice against ground truth")
    ap.add_argument("--no_tta", action="store_true")
    main(ap.parse_args())
