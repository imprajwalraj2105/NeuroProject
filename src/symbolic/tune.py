"""Tune the rulebook's numeric thresholds on the TRAINING split only.

    python -m src.symbolic.tune --variant pred_unet_r34

Grid-searches the parameters marked "tune" in the rulebook, maximising QWK
(5-class) on the train split, and writes outputs/metrics/rulebook_tuned_params.json.
run_engine picks that file up automatically. Never tune on the test split.
"""
import argparse
import itertools
import json

import numpy as np

from src import config as C
from src.symbolic.engine import Engine
from src.symbolic.evaluate import qwk
from src.symbolic.run_engine import RULEBOOK


def main(a):
    base = Engine.load(RULEBOOK)
    man = __import__("pandas").read_csv(C.MANIFEST).set_index("image_id")
    graphs = []
    for f in sorted((C.SCENE_DIR / a.variant).glob("*.json")):
        g = json.loads(f.read_text())
        if g["split"] == "train" and g["image_id"] in man.index and not np.isnan(man.loc[g["image_id"], "dr_grade"]):
            graphs.append((g, int(man.loc[g["image_id"], "dr_grade"])))
    if not graphs:
        raise SystemExit("no graded training scene graphs found for this variant")
    names = [k for k, v in base.rb["params"].items() if "tune" in v]
    grid = [base.rb["params"][k]["tune"] for k in names]
    y = np.array([t for _, t in graphs])
    best = (-2, None)
    for combo in itertools.product(*grid):
        eng = base.with_params(**dict(zip(names, combo)))
        p = np.array([eng.run(g)["outputs"]["grade"]["value"] for g, _ in graphs])
        s = qwk(y, p, 5)
        if s > best[0]:
            best = (s, dict(zip(names, combo)))
    res = {"params": best[1], "train_qwk": round(best[0], 4), "n_train": len(graphs), "variant": a.variant,
           "grid": dict(zip(names, grid))}
    (C.METRICS_DIR / "rulebook_tuned_params.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pred_unet_r34")
    main(ap.parse_args())
