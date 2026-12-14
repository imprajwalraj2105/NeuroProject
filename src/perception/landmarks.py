"""M2 - Anatomical landmarks: optic disc (OD) and fovea, plus the quadrant frame.

Three sources, best first:
  1. ground truth   (IDRiD OD masks / IDRiD Part C points)
  2. trained model   (src.perception.train_landmarks -> outputs/landmarks/*.csv)
  3. heuristic       (brightest blob = OD, fovea placed by anatomy statistics)

Heuristic constants were measured on IDRiD Part C (413 training images), in units
of the field-of-view (FOV) width:
  fovea - OD horizontal distance  = 0.377 FOV   (sd 0.024)
  fovea - OD vertical offset      = +0.042 FOV  (fovea slightly below the OD)
  OD diameter                     = 0.151 FOV   (from IDRiD OD masks)
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np

from src.common.imageio import fov_mask

FOVEA_DX_FOV = 0.377
FOVEA_DY_FOV = 0.042
OD_DIAM_FOV = 0.151


@dataclass
class Landmarks:
    od_x: float
    od_y: float
    od_diameter: float
    fovea_x: float
    fovea_y: float
    od_source: str
    fovea_source: str

    def to_dict(self):
        return asdict(self)


def fov_width(rgb: np.ndarray) -> float:
    m = fov_mask(rgb[::4, ::4])
    xs = np.nonzero(m.any(0))[0]
    return float((xs.max() - xs.min()) * 4) if len(xs) else float(rgb.shape[1])


def od_from_mask(mask: np.ndarray):
    """Centre and diameter of a ground-truth optic disc mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    diam = float(((xs.max() - xs.min()) + (ys.max() - ys.min())) / 2)
    return float(xs.mean()), float(ys.mean()), diam


def od_heuristic(rgb: np.ndarray):
    """Brightest large blob inside the FOV is almost always the optic disc."""
    s = 4
    small = rgb[::s, ::s].astype(np.float32)
    lum = 0.5 * small[..., 0] + 0.5 * small[..., 1]
    fov = fov_mask(rgb[::s, ::s])
    fw = fov_width(rgb) / s
    k = int(fw * OD_DIAM_FOV) | 1
    blur = cv2.GaussianBlur(lum, (k, k), 0)
    blur[~cv2.erode(fov.astype(np.uint8), np.ones((k // 2 + 1,) * 2, np.uint8)).astype(bool)] = 0
    y, x = np.unravel_index(int(np.argmax(blur)), blur.shape)
    return float(x * s), float(y * s), fov_width(rgb) * OD_DIAM_FOV


def fovea_heuristic(rgb: np.ndarray, od_x: float, od_y: float):
    """Place the fovea at the population-average offset from the OD, on the side
    of the image centre (the OD is nasal, the fovea temporal)."""
    fw = fov_width(rgb)
    fov = fov_mask(rgb[::4, ::4])
    xs = np.nonzero(fov.any(0))[0]
    cx = (xs.min() + xs.max()) * 2 if len(xs) else rgb.shape[1] / 2
    direction = 1.0 if od_x < cx else -1.0
    return od_x + direction * FOVEA_DX_FOV * fw, od_y + FOVEA_DY_FOV * fw


def resolve(rgb, od_mask=None, gt_od=None, gt_fovea=None, model_row=None) -> Landmarks:
    """Pick the best available source for each landmark."""
    fw = None
    if od_mask is not None and od_mask.any():
        od_x, od_y, d = od_from_mask(od_mask)
        od_src = "ground_truth_mask"
    elif gt_od is not None:
        fw = fw or fov_width(rgb)
        od_x, od_y, d = gt_od[0], gt_od[1], fw * OD_DIAM_FOV
        od_src = "ground_truth_point"
    elif model_row is not None:
        fw = fw or fov_width(rgb)
        od_x, od_y, d = model_row["od_x"], model_row["od_y"], fw * OD_DIAM_FOV
        od_src = "model"
    else:
        od_x, od_y, d = od_heuristic(rgb)
        od_src = "heuristic"

    if gt_fovea is not None:
        fx, fy, f_src = gt_fovea[0], gt_fovea[1], "ground_truth_point"
    elif model_row is not None:
        fx, fy, f_src = model_row["fovea_x"], model_row["fovea_y"], "model"
    else:
        fx, fy = fovea_heuristic(rgb, od_x, od_y)
        f_src = "heuristic"
    return Landmarks(od_x, od_y, d, fx, fy, od_src, f_src)


# ---------------------------------------------------------------- quadrant frame
QUADRANTS = ["superotemporal", "superonasal", "inferonasal", "inferotemporal"]
QUADRANT_SHORT = {"superotemporal": "ST", "superonasal": "SN", "inferonasal": "IN", "inferotemporal": "IT"}


def quadrant_of(x, y, lm: Landmarks) -> str:
    """Quadrants are centred on the fovea. The horizontal axis is the fovea-OD
    line; 'nasal' is the OD side, 'superior' is up in the image."""
    ax = np.array([lm.od_x - lm.fovea_x, lm.od_y - lm.fovea_y], float)
    ax /= np.linalg.norm(ax) + 1e-9
    v = np.array([x - lm.fovea_x, y - lm.fovea_y], float)
    along = v @ ax                        # > 0 : towards the OD (nasal)
    perp = v @ np.array([ax[1], -ax[0]])  # sign chosen below so that up = superior
    up = np.array([0.0, -1.0]) @ np.array([ax[1], -ax[0]])
    superior = (perp * np.sign(up if up != 0 else 1)) > 0
    nasal = along > 0
    if superior:
        return "superonasal" if nasal else "superotemporal"
    return "inferonasal" if nasal else "inferotemporal"
