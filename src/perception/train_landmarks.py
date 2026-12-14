"""M2 - Optic disc + fovea locator (ResNet34 regressor) trained on IDRiD Part C.

    python -m src.perception.train_landmarks                      # train (~10 min on RTX 3050)
    python -m src.perception.train_landmarks --predict --subset segmentation
    python -m src.perception.train_landmarks --predict --source APTOS --subset grading --split val

Training uses IDRiD grading 'train' (413 images with OD + fovea points); the 103
'test' images give the error in disc diameters (DD). --predict writes
outputs/landmarks/landmarks_pred.csv, which the scene-graph builder picks up.
Compare its error with the heuristic baseline in outputs/metrics/.
"""
import argparse
import json
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset

from src import config as C
from src.common.imageio import load_rgb
from src.perception.landmarks import OD_DIAM_FOV, fov_width
from src.perception.seg_data import MEAN, STD

SIZE = 512


def prep(rgb):
    x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


class LMData(Dataset):
    def __init__(self, rows, augment):
        self.items = []
        for r in rows.itertuples():
            rgb = load_rgb(r.image_path)
            H, W = rgb.shape[:2]
            y = np.array([r.od_x / W, r.od_y / H, r.fovea_x / W, r.fovea_y / H], np.float32)
            self.items.append((prep(rgb), y))
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = self.items[i]
        x, y = x.copy(), y.copy()
        if self.augment:
            if random.random() < 0.5:                 # mirror = left/right eye swap
                x = x[:, :, ::-1].copy()
                y[[0, 2]] = 1 - y[[0, 2]]
            x = x * random.uniform(0.85, 1.15) + random.uniform(-0.15, 0.15)
        return torch.from_numpy(x), torch.from_numpy(y)


def build(pretrained=True):
    try:
        w = torchvision.models.ResNet34_Weights.DEFAULT if pretrained else None
        m = torchvision.models.resnet34(weights=w)
    except Exception as e:  # no internet -> random init (much worse; fix the connection)
        print("WARNING: could not download ImageNet weights:", e)
        m = torchvision.models.resnet34(weights=None)
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, 4), nn.Sigmoid())
    return m


def errors_dd(pred, rows):
    """Euclidean error in disc diameters, per landmark."""
    out = {"od": [], "fovea": []}
    for p, r in zip(pred, rows.itertuples()):
        rgb = load_rgb(r.image_path)
        H, W = rgb.shape[:2]
        dd = fov_width(rgb) * OD_DIAM_FOV
        out["od"].append(np.hypot(p[0] * W - r.od_x, p[1] * H - r.od_y) / dd)
        out["fovea"].append(np.hypot(p[2] * W - r.fovea_x, p[3] * H - r.fovea_y) / dd)
    return {k: {"median_dd": round(float(np.median(v)), 3), "mean_dd": round(float(np.mean(v)), 3),
                "within_0.5dd": round(float(np.mean(np.array(v) < 0.5)), 3)} for k, v in out.items()}


@torch.no_grad()
def predict_arrays(model, rgbs, device):
    model.eval()
    out = []
    for rgb in rgbs:
        x = torch.from_numpy(prep(rgb))[None].to(device)
        p = model(x)[0].cpu().numpy()
        pf = model(x.flip(-1))[0].cpu().numpy()          # flip TTA
        pf[[0, 2]] = 1 - pf[[0, 2]]
        out.append((p + pf) / 2)
    return out


def train(a, device):
    man = pd.read_csv(C.MANIFEST)
    g = man[(man.source == "IDRiD") & (man.subset == "grading") & man.od_x.notna() & man.fovea_x.notna()]
    tr, te = g[g.split == "train"], g[g.split == "test"]
    if a.limit:
        tr, te = tr.head(a.limit), te.head(max(2, a.limit // 4))
    print(f"train {len(tr)} | test {len(te)}  (loading images...)")
    dl = DataLoader(LMData(tr, True), batch_size=a.batch, shuffle=True, num_workers=0)
    model = build().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = nn.functional.smooth_l1_loss(model(x), y, beta=0.01)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        print(f"epoch {ep:3d} loss {tot / len(dl):.5f}")
    torch.save(model.state_dict(), C.CKPT_DIR / "landmarks_r34.pt")
    pred = predict_arrays(model, [load_rgb(r.image_path) for r in te.itertuples()], device)
    met = errors_dd(pred, te)
    (C.METRICS_DIR / "landmarks_model_idrid_test.json").write_text(json.dumps(met, indent=1))
    print("IDRiD test error:", json.dumps(met))


def predict(a, device):
    model = build(pretrained=False).to(device)
    model.load_state_dict(torch.load(C.CKPT_DIR / "landmarks_r34.pt", map_location=device))
    man = pd.read_csv(C.MANIFEST)
    rows = man[man.subset == a.subset]
    if a.source:
        rows = rows[rows.source == a.source]
    if a.split:
        rows = rows[rows.split == a.split]
    if a.limit:
        rows = rows.head(a.limit)
    recs = []
    for r in rows.itertuples():
        rgb = load_rgb(r.image_path)
        H, W = rgb.shape[:2]
        p = predict_arrays(model, [rgb], device)[0]
        recs.append({"image_id": r.image_id, "od_x": p[0] * W, "od_y": p[1] * H,
                     "fovea_x": p[2] * W, "fovea_y": p[3] * H})
        print(r.image_id)
    path = C.LANDMARK_DIR / "landmarks_pred.csv"
    new = pd.DataFrame(recs)
    if path.exists():                                   # merge with earlier predictions
        old = pd.read_csv(path)
        new = pd.concat([old[~old.image_id.isin(new.image_id)], new])
    new.to_csv(path, index=False)
    print(f"{len(recs)} predictions -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--subset", default="segmentation")
    ap.add_argument("--source", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predict(a, dev) if a.predict else train(a, dev)
