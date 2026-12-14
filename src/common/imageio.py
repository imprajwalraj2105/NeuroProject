"""Small image helpers shared by perception, scene-graph and visualizer code."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src import config as C

Image.MAX_IMAGE_PIXELS = None


def data_path(rel_path: str) -> Path:
    return C.DATA / rel_path


def load_rgb(rel_path: str) -> np.ndarray:
    return np.array(Image.open(data_path(rel_path)).convert("RGB"))


def load_mask(rel_path, shape=None) -> np.ndarray:
    """Binary mask (bool). 'NONE' / empty means the lesion is absent."""
    if rel_path is None or (isinstance(rel_path, float) and np.isnan(rel_path)) or rel_path in ("", "NONE"):
        if shape is None:
            raise ValueError("shape needed for an absent mask")
        return np.zeros(shape[:2], bool)
    m = np.array(Image.open(data_path(rel_path)))
    if m.ndim == 3:
        # some masks are saved as RGB/RGBA (e.g. IDRiD_81_EX): ignore the alpha
        # channel, which is fully opaque and would mark the whole image as lesion
        m = m[..., :3].max(-1)
    return m > 0


def fov_mask(rgb: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Field-of-view mask: the round retina, excluding the black border."""
    red = rgb[..., 0]
    m = (red > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == biggest).astype(np.uint8)
    return m.astype(bool)


def resize_keep(img: np.ndarray, width: int, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (width, round(h * width / w)), interpolation=interp)
