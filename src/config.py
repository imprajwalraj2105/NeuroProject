"""Central paths and constants. Every script imports from here, so moving the
project only means editing ROOT (or setting the NEURODR_ROOT env variable)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("NEURODR_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
OUT = ROOT / "outputs"

MANIFEST = OUT / "manifest.csv"
PRED_DIR = OUT / "predictions"          # predicted lesion probability maps
LANDMARK_DIR = OUT / "landmarks"        # predicted optic disc / fovea csvs
SCENE_DIR = OUT / "scene_graphs"        # one JSON per image, per variant (gt / pred)
CKPT_DIR = OUT / "checkpoints"
METRICS_DIR = OUT / "metrics"

# ---- raw dataset locations (as downloaded) ----
IDRID = DATA / "IDRiD"
IDRID_SEG = IDRID / "A. Segmentation" / "A. Segmentation"
IDRID_GRADE = IDRID / "B. Disease Grading" / "B. Disease Grading"
IDRID_LOC = IDRID / "C. Localization" / "C. Localization"
APTOS = DATA / "APTOS"
DDR = DATA / "DDR"

# ---- concept vocabulary (the DR plug-in) ----
LESIONS = ["MA", "HE", "EX", "SE"]
LESION_NAMES = {
    "MA": "Microaneurysm",
    "HE": "Haemorrhage",
    "EX": "Hard exudate",
    "SE": "Soft exudate",
}
IDRID_MASK_FOLDERS = {
    "MA": "1. Microaneurysms",
    "HE": "2. Haemorrhages",
    "EX": "3. Hard Exudates",
    "SE": "4. Soft Exudates",
    "OD": "5. Optic Disc",
}
LESION_COLORS = {  # RGB, used by the visualizer
    "MA": (255, 59, 48),
    "HE": (175, 82, 222),
    "EX": (255, 204, 0),
    "SE": (52, 199, 89),
}

# ---- scene-graph parameters (documented, tunable) ----
MIN_COMPONENT_PX = {"MA": 3, "HE": 10, "EX": 10, "SE": 30}  # at original resolution
MACULA_RADIUS_DD = 1.0        # macular zone = within 1 disc diameter of the fovea
PROB_THRESHOLD = 0.5          # predicted probability -> binary mask

for d in (OUT, PRED_DIR, LANDMARK_DIR, SCENE_DIR, CKPT_DIR, METRICS_DIR):
    d.mkdir(parents=True, exist_ok=True)
