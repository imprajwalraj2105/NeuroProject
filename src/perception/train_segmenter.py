"""M1 - Train the lesion segmenter (U-Net, ResNet34 encoder) on IDRiD.

    python -m src.perception.train_segmenter                 # defaults: ~20-30 min on an RTX 3050
    python -m src.perception.train_segmenter --epochs 60 --batch 4

Uses IDRiD segmentation 'train' (54 images): 48 to train, 6 held out to pick the
best checkpoint. The 27 'test' images are never touched here -> use
src.perception.eval_segmentation for the final numbers.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src import config as C
from src.common.imageio import fov_mask
from src.perception.seg_data import PatchDataset, load_scaled, sliding_predict
from src.perception.seg_metrics import lesion_metrics


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_model(encoder="resnet34", pretrained=True):
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=len(C.LESIONS))


def loss_fn(logits, target):
    """BCE + soft Dice per lesion channel (Dice copes with the tiny positive class)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1)
    return bce + dice.mean()


def main(a):
    seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    man = pd.read_csv(C.MANIFEST)
    seg = man[(man.subset == "segmentation") & (man.split == "train")].sort_values("image_id")
    if a.limit:
        seg = seg.head(a.limit)
    val_rows = seg.iloc[::9]                       # every 9th image -> 6 validation images
    tr_rows = seg.drop(val_rows.index)
    print(f"train {len(tr_rows)} | val {len(val_rows)} images")

    ds = PatchDataset(tr_rows, a.width, a.patch, a.batch * a.steps)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    val = [load_scaled(r, a.width) for r in val_rows.itertuples()]

    model = build_model(a.encoder, not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_dir = C.CKPT_DIR / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        rec = {"epoch": ep, "loss": round(tot / len(dl), 4), "sec": round(time.time() - t0, 1)}

        if ep % a.val_every == 0 or ep == a.epochs:
            model.eval()
            probs = [sliding_predict(model, img, device, a.patch, tta=False) for img, _ in val]
            gts = [m.transpose(2, 0, 1) for _, m in val]
            fovs = [fov_mask(img) for img, _ in val]
            met = lesion_metrics(probs, gts, fovs)
            rec.update({"val_mean_aupr": met["mean_aupr"],
                        **{f"aupr_{k}": met[k]["aupr"] for k in C.LESIONS},
                        **{f"dice_{k}": met[k]["dice"] for k in C.LESIONS}})
            if met["mean_aupr"] > best:
                best = met["mean_aupr"]
                torch.save({"model": model.state_dict(), "encoder": a.encoder, "width": a.width,
                            "patch": a.patch, "epoch": ep, "val": met}, run_dir / "best.pt")
                rec["saved"] = True
        history.append(rec)
        print(json.dumps(rec))
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    print(f"\nbest val mean AUPR {best:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=200, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=1440, help="working image width")
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N images")
    ap.add_argument("--no_pretrained", action="store_true")
    main(ap.parse_args())
