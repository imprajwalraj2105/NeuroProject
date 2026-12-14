"""M3 - Turn lesion masks + landmarks into a structured scene graph.

The schema is domain-agnostic (entities / attributes / relations); only the
vocabulary (MA, HE, EX, SE, quadrants, macula) is DR-specific.

    # from ground-truth IDRiD masks (works right now, no training needed)
    python -m src.scene.build_scene_graph --variant gt

    # from the segmenter's predictions (after src.perception.predict_lesions)
    python -m src.scene.build_scene_graph --variant pred --run unet_r34
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src import config as C
from src.common.imageio import load_mask, load_rgb
from src.perception import landmarks as L

SCHEMA_VERSION = "1.0"


# ----------------------------------------------------------------- components
def components(mask: np.ndarray, min_px: int, prob: np.ndarray = None):
    """Connected lesion blobs with geometry (and mean confidence for predictions)."""
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        x, y, w, h = (int(v) for v in stats[i, :4])
        conf = 1.0
        if prob is not None:
            conf = float(prob[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].mean())
        out.append({"centroid": [float(cents[i][0]), float(cents[i][1])], "area_px": area,
                    "bbox": [x, y, w, h], "conf": round(conf, 4)})
    return out


# ----------------------------------------------------------------- the graph
def build(image_id, source, split, image_path, size, lesion_blobs, lm: L.Landmarks, perception, grade=None):
    W, H = size
    dd = lm.od_diameter
    ents, rels, facts = [], [], []

    ents.append({"id": "retina", "type": "image", "attrs": {"width": W, "height": H}})
    ents.append({"id": "optic_disc", "type": "landmark",
                 "attrs": {"center": [round(lm.od_x, 1), round(lm.od_y, 1)], "diameter_px": round(dd, 1),
                           "source": lm.od_source}})
    ents.append({"id": "fovea", "type": "landmark",
                 "attrs": {"center": [round(lm.fovea_x, 1), round(lm.fovea_y, 1)], "source": lm.fovea_source}})
    for q in L.QUADRANTS:
        qid = f"q_{L.QUADRANT_SHORT[q]}"
        ents.append({"id": qid, "type": "region", "attrs": {"name": q}})
        rels.append([qid, "part_of", "retina"])
    ents.append({"id": "macula", "type": "region",
                 "attrs": {"name": "macula", "radius_dd": C.MACULA_RADIUS_DD,
                           "radius_px": round(C.MACULA_RADIUS_DD * dd, 1)}})
    rels += [["macula", "centred_on", "fovea"], ["macula", "part_of", "retina"],
             ["optic_disc", "part_of", "retina"], ["fovea", "part_of", "retina"]]

    counts = defaultdict(Counter)
    in_macula = Counter()
    for les in C.LESIONS:
        for k, b in enumerate(sorted(lesion_blobs.get(les, []), key=lambda b: -b["area_px"]), 1):
            lid = f"{les}_{k}"
            cx, cy = b["centroid"]
            q = L.quadrant_of(cx, cy, lm)
            dist_dd = float(np.hypot(cx - lm.fovea_x, cy - lm.fovea_y) / dd)
            ents.append({"id": lid, "type": "lesion",
                         "attrs": {"class": les, "centroid": [round(cx, 1), round(cy, 1)],
                                   "bbox": b["bbox"], "area_px": b["area_px"],
                                   "area_dd2": round(b["area_px"] / dd ** 2, 5),
                                   "dist_fovea_dd": round(dist_dd, 3), "conf": b["conf"]}})
            qid = f"q_{L.QUADRANT_SHORT[q]}"
            rels.append([lid, "located_in", qid])
            counts[les][L.QUADRANT_SHORT[q]] += 1
            if dist_dd <= C.MACULA_RADIUS_DD:
                rels.append([lid, "within", "macula"])
                in_macula[les] += 1

    summary = {"lesion_counts": {}, "quadrants_with": {}, "macula_counts": dict(in_macula),
               "total_area_dd2": {}}
    for les in C.LESIONS:
        per_q = {L.QUADRANT_SHORT[q]: counts[les][L.QUADRANT_SHORT[q]] for q in L.QUADRANTS}
        summary["lesion_counts"][les] = {"total": sum(per_q.values()), **per_q}
        summary["quadrants_with"][les] = sum(v > 0 for v in per_q.values())
        summary["total_area_dd2"][les] = round(sum(e["attrs"]["area_dd2"] for e in ents
                                                   if e["type"] == "lesion" and e["attrs"]["class"] == les), 4)

    # ---- symbolic facts (what Phase 2's rule engine will read) ----
    for e in ents:
        if e["type"] == "lesion":
            a = e["attrs"]
            facts.append(f"lesion({e['id'].lower()}, {a['class'].lower()}).")
            facts.append(f"conf({e['id'].lower()}, {a['conf']}).")
    for s, p, o in rels:
        if p == "located_in":
            facts.append(f"located_in({s.lower()}, {o[2:].lower()}).")
        elif p == "within":
            facts.append(f"within({s.lower()}, macula).")
    for les in C.LESIONS:
        for q, n in summary["lesion_counts"][les].items():
            if q != "total":
                facts.append(f"count({les.lower()}, {q.lower()}, {n}).")
        facts.append(f"count({les.lower()}, all, {summary['lesion_counts'][les]['total']}).")
        facts.append(f"quadrants_with({les.lower()}, {summary['quadrants_with'][les]}).")
        facts.append(f"macula_count({les.lower()}, {in_macula[les]}).")

    return {
        "schema_version": SCHEMA_VERSION,
        "image_id": image_id, "source": source, "split": split, "image_path": image_path,
        "ground_truth": {"dr_grade": grade},
        "perception": perception,
        "parameters": {"min_component_px": C.MIN_COMPONENT_PX, "macula_radius_dd": C.MACULA_RADIUS_DD,
                       "prob_threshold": C.PROB_THRESHOLD},
        "entities": ents, "relations": rels, "summary": summary, "facts": facts,
    }


# ----------------------------------------------------------------- drivers
def load_landmark_model_csv():
    p = C.LANDMARK_DIR / "landmarks_pred.csv"
    return pd.read_csv(p).set_index("image_id") if p.exists() else None


def run(variant, run_name=None, subset="segmentation", source=None, split=None, landmarks="auto", limit=None):
    man = pd.read_csv(C.MANIFEST)
    if variant == "gt":
        rows = man[man.mask_MA.notna()]
    else:
        rows = man[man.subset == subset] if subset else man
    if source:
        rows = rows[rows.source == source]
    if split:
        rows = rows[rows.split == split]
    if limit:
        rows = rows.head(limit)
    lm_model = load_landmark_model_csv()
    out_dir = C.SCENE_DIR / (variant if variant == "gt" else f"pred_{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    for r in rows.itertuples():
        rgb = load_rgb(r.image_path)
        H, W = rgb.shape[:2]
        blobs = {}
        if variant == "gt":
            for les in C.LESIONS:
                blobs[les] = components(load_mask(getattr(r, f"mask_{les}"), (H, W)), C.MIN_COMPONENT_PX[les])
            mask_src = "ground_truth"
        else:
            pdir = C.PRED_DIR / run_name
            missing = False
            for les in C.LESIONS:
                f = pdir / f"{r.image_id}_{les}.png"
                if not f.exists():
                    missing = True
                    break
                prob = np.array(Image.open(f)).astype(np.float32) / 255.0
                blobs[les] = components(prob >= C.PROB_THRESHOLD, C.MIN_COMPONENT_PX[les], prob)
            if missing:
                continue
            mask_src = f"model:{run_name}"

        od_mask = None
        if landmarks in ("auto", "gt") and variant == "gt" and isinstance(r.mask_OD, str) and r.mask_OD != "NONE":
            od_mask = load_mask(r.mask_OD, (H, W))
        gt_od = (r.od_x, r.od_y) if landmarks in ("auto", "gt") and pd.notna(r.od_x) else None
        gt_fv = (r.fovea_x, r.fovea_y) if landmarks in ("auto", "gt") and pd.notna(r.fovea_x) else None
        model_row = None
        if landmarks in ("auto", "model") and lm_model is not None and r.image_id in lm_model.index:
            model_row = lm_model.loc[r.image_id]
            if landmarks == "model" or od_mask is None:
                od_mask = None
        lm = L.resolve(rgb, od_mask=od_mask, gt_od=gt_od, gt_fovea=gt_fv, model_row=model_row)

        perception = {"masks": mask_src, "optic_disc": lm.od_source, "fovea": lm.fovea_source}
        grade = None if pd.isna(r.dr_grade) else int(r.dr_grade)
        g = build(r.image_id, r.source, r.split, r.image_path, (W, H), blobs, lm, perception, grade)
        (out_dir / f"{r.image_id}.json").write_text(json.dumps(g, indent=1))
        done += 1
        s = g["summary"]["lesion_counts"]
        print(f"{r.image_id:28s} " + "  ".join(f"{k}={s[k]['total']:4d}" for k in C.LESIONS)
              + f"  OD:{lm.od_source[:5]} fovea:{lm.fovea_source[:5]}")
    print(f"\n{done} scene graphs -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["gt", "pred"], default="gt")
    ap.add_argument("--run", default="unet_r34", help="prediction run name (variant=pred)")
    ap.add_argument("--subset", default="segmentation")
    ap.add_argument("--source", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--landmarks", choices=["auto", "gt", "model", "heuristic"], default="auto")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.variant, a.run, a.subset, a.source, a.split, a.landmarks, a.limit)
