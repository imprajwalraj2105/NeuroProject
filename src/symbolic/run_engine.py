"""Run the rule engine over a folder of scene graphs.

    python -m src.symbolic.run_engine --variant gt
    python -m src.symbolic.run_engine --variant pred_unet_r34
    python -m src.symbolic.run_engine --variant pred_unet_r34 --params he_per_quadrant=6 min_ma=2

Writes outputs/decisions/<variant>/<image_id>.json (decision + full trace)
and outputs/decisions/<variant>/summary.csv (one row per image).
"""
import argparse
import json

import pandas as pd

from src import config as C
from src.symbolic.engine import Engine

RULEBOOK = C.ROOT / "rules" / "dr_icdr_v1.json"
DECISION_DIR = C.OUT / "decisions"


def load_engine(params=None, rulebook=RULEBOOK):
    eng = Engine.load(rulebook)
    tuned = C.METRICS_DIR / "rulebook_tuned_params.json"
    if params is None and tuned.exists():                      # use tuned thresholds when available
        eng = eng.with_params(**json.loads(tuned.read_text())["params"])
    elif params:
        eng = eng.with_params(**params)
    return eng


def main(a):
    params = {k: int(v) if v.isdigit() else float(v) for k, v in (p.split("=") for p in a.params)} if a.params else None
    eng = load_engine(params)
    src = C.SCENE_DIR / a.variant
    out = DECISION_DIR / a.variant
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(src.glob("*.json")):
        g = json.loads(f.read_text())
        d = eng.run(g)
        (out / f.name).write_text(json.dumps(d, indent=1))
        o = d["outputs"]
        rows.append({"image_id": g["image_id"], "source": g["source"], "split": g["split"],
                     "true_grade": g.get("ground_truth", {}).get("dr_grade"),
                     "pred_grade": o["grade"]["value"], "grade_rule": o["grade"]["rule"],
                     "pred_dme": o["dme"]["value"], "referable": o["referable"]["value"]})
        if a.verbose:
            print(f"\n== {g['image_id']}\n{d['explanation']}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    print(f"{len(df)} decisions -> {out}   params: {eng.params}")
    print("predicted grade counts:", df.pred_grade.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pred_unet_r34", help="folder under outputs/scene_graphs")
    ap.add_argument("--params", nargs="*", help="override rulebook parameters, e.g. he_per_quadrant=6")
    ap.add_argument("--verbose", action="store_true", help="print every explanation")
    main(ap.parse_args())
