"""Data loading for the lesion segmenter (M1).

Images are resized to a working width (default 1440 px, ~3x smaller than IDRiD's
4288) so microaneurysms stay a few pixels wide, then random 512x512 patches are
sampled, biased towards lesion pixels.
"""
import random

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src import config as C
from src.common.imageio import fov_mask, load_mask, load_rgb

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_scaled(row, width):
    """Image + 4 lesion masks at the working width. Masks use area-resampling
    then '> 0' so a lesion never disappears when downscaled."""
    rgb = load_rgb(row.image_path)
    H, W = rgb.shape[:2]
    h = round(H * width / W)
    img = cv2.resize(rgb, (width, h), interpolation=cv2.INTER_AREA)
    masks = np.zeros((h, width, len(C.LESIONS)), np.uint8)
    for k, les in enumerate(C.LESIONS):
        m = load_mask(getattr(row, f"mask_{les}"), (H, W)).astype(np.float32)
        masks[..., k] = cv2.resize(m, (width, h), interpolation=cv2.INTER_AREA) > 0
    return img, masks


def normalize(img):
    return ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


class PatchDataset(Dataset):
    def __init__(self, rows, width=1440, patch=512, samples_per_epoch=800, lesion_bias=0.7, augment=True):
        self.items = []
        for r in rows.itertuples():
            img, m = load_scaled(r, width)
            fg = np.argwhere(m.any(-1))
            self.items.append((img, m, fg))
            print(f"  cached {r.image_id} {img.shape[1]}x{img.shape[0]} lesion px={len(fg)}")
        self.patch, self.n, self.bias = patch, samples_per_epoch, lesion_bias
        self.aug = A.Compose([
            A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90(),
            A.RandomBrightnessContrast(0.15, 0.15, p=0.6),
            A.HueSaturationValue(5, 10, 5, p=0.3),
        ]) if augment else None

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        img, m, fg = random.choice(self.items)
        H, W = img.shape[:2]
        p = self.patch
        if len(fg) and random.random() < self.bias:
            cy, cx = fg[random.randrange(len(fg))]
            y0 = int(np.clip(cy - random.randint(p // 8, 7 * p // 8), 0, H - p))
            x0 = int(np.clip(cx - random.randint(p // 8, 7 * p // 8), 0, W - p))
        else:
            y0, x0 = random.randint(0, H - p), random.randint(0, W - p)
        im, mk = img[y0:y0 + p, x0:x0 + p], m[y0:y0 + p, x0:x0 + p]
        if self.aug:
            o = self.aug(image=im, mask=mk)
            im, mk = o["image"], o["mask"]
        return torch.from_numpy(normalize(im)), torch.from_numpy(mk.transpose(2, 0, 1).astype(np.float32))


@torch.no_grad()
def sliding_predict(model, img, device, patch=512, overlap=128, tta=True, amp=True):
    """Full-image probabilities (C, H, W) by overlapping tiles + flip TTA."""
    H, W = img.shape[:2]
    ph, pw = max(0, patch - H), max(0, patch - W)
    x = np.pad(normalize(img), ((0, 0), (0, ph), (0, pw)), mode="reflect")
    Hp, Wp = x.shape[1:]
    out = np.zeros((len(C.LESIONS), Hp, Wp), np.float32)
    cnt = np.zeros((Hp, Wp), np.float32)
    step = patch - overlap
    ys = list(range(0, Hp - patch + 1, step)) + [Hp - patch]
    xs = list(range(0, Wp - patch + 1, step)) + [Wp - patch]
    for y in sorted(set(ys)):
        for x0 in sorted(set(xs)):
            t = torch.from_numpy(x[:, y:y + patch, x0:x0 + patch][None]).to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                p = torch.sigmoid(model(t)).float()
                if tta:
                    p = p + torch.sigmoid(model(t.flip(-1))).float().flip(-1)
                    p = p + torch.sigmoid(model(t.flip(-2))).float().flip(-2)
                    p = p / 3
            out[:, y:y + patch, x0:x0 + patch] += p[0].cpu().numpy()
            cnt[y:y + patch, x0:x0 + patch] += 1
    out = out / cnt
    out = out[:, :H, :W]
    out[:, ~fov_mask(img)] = 0
    return out
