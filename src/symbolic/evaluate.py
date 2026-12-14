"""Evaluate rule-engine decisions against ground-truth grades.

    python -m src.symbolic.evaluate --variant pred_unet_r34 --split test

Reports, with bootstrap 95% confidence intervals:
  DR grade   quadratic weighted kappa (QWK), accuracy, macro-F1, confusion matrix
             (5-class, and 4-class with grades 3+4 merged because the rulebook
              cannot perceive the signs that separate them)
  Referable  sensitivity / specificity (grade >= 2 or DME 2)
  DME        accuracy and QWK (IDRiD labels)
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import config as C

DECISION_DIR = C.OUT / "decisions"


def qwk(y, p, k):
    y, p = np.asarray(y, int), np.asarray(p, int)
    O = np.zeros((k, k))
    for a, b in zip(y, p):
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den else 0.0


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0


def boot(fn, y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = [fn(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def grade_block(y, p, k):
    return {"n": int(len(y)),
            "qwk": round(qwk(y, p, k), 3), "qwk_ci95": boot(lambda a, b: qwk(a, b, k), y, p),
            "accuracy": round(float(np.mean(y == p)), 3), "accuracy_ci95": boot(lambda a, b: float(np.mean(a == b)), y, p),
            "macro_f1": round(macro_f1(y, p, k), 3),
            "confusion": pd.crosstab(pd.Series(y, name="true"), pd.Series(p, name="pred"))
                           .reindex(index=range(k), columns=range(k), fill_value=0).values.tolist()}


def evaluate(df):
    """df needs true_grade, pred_grade, pred_dme (and optionally true_dme)."""
    d = df.dropna(subset=["true_grade"])
    y, p = d.true_grade.astype(int).values, d.pred_grade.astype(int).values
    res = {"grade_5class": grade_block(y, p, 5),
           "grade_4class_merged34": grade_block(np.minimum(y, 3), np.minimum(p, 3), 4)}
    ry, rp = (y >= 2), (d.referable.astype(int).values == 1)
    if "true_dme" in d and d.true_dme.notna().any():
        dm = d.dropna(subset=["true_dme"])
        dy, dp = dm.true_dme.astype(int).values, dm.pred_dme.astype(int).values
        res["dme"] = {"n": int(len(dy)), "accuracy": round(float(np.mean(dy == dp)), 3),
                      "qwk": round(qwk(dy, dp, 3), 3),
                      "confusion": pd.crosstab(pd.Series(dy), pd.Series(dp)).reindex(index=range(3), columns=range(3),
                                                                                     fill_value=0).values.tolist()}
        ry = ry | (d.true_dme.fillna(0).astype(int).values >= 2)
    res["referable"] = {"n": int(len(ry)),
                        "sensitivity": round(float(np.mean(rp[ry])), 3) if ry.any() else None,
                        "specificity": round(float(np.mean(~rp[~ry])), 3) if (~ry).any() else None,
                        "accuracy": round(float(np.mean(ry == rp)), 3)}
    return res


def attach_truth(df):
    man = pd.read_csv(C.MANIFEST)[["image_id", "dr_grade", "dme_grade"]]
    df = df.drop(columns=["true_grade"], errors="ignore").merge(man, on="image_id", how="left")
    return df.rename(columns={"dr_grade": "true_grade", "dme_grade": "true_dme"})


def main(a):
    df = attach_truth(pd.read_csv(DECISION_DIR / a.variant / "summary.csv"))
    if a.split:
        df = df[df.split == a.split]
    res = evaluate(df)
    tag = f"{a.variant}_{a.split or 'all'}"
    (C.METRICS_DIR / f"reasoning_{tag}.json").write_text(json.dumps(res, indent=1))
    g5, g4 = res["grade_5class"], res["grade_4class_merged34"]
    print(f"DR grade 5-class  n={g5['n']}  QWK {g5['qwk']} {g5['qwk_ci95']}  acc {g5['accuracy']}  macro-F1 {g5['macro_f1']}")
    print(f"DR grade 4-class  QWK {g4['qwk']}  acc {g4['accuracy']}   (grades 3+4 merged)")
    print("confusion (rows = true 0-4, cols = predicted 0-4):")
    for row in g5["confusion"]:
        print("   ", row)
    if "dme" in res:
        print(f"DME  acc {res['dme']['accuracy']}  QWK {res['dme']['qwk']}")
    r = res["referable"]
    print(f"Referable  sens {r['sensitivity']}  spec {r['specificity']}  acc {r['accuracy']}")
    print(f"-> {C.METRICS_DIR / f'reasoning_{tag}.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="pred_unet_r34")
    ap.add_argument("--split", default="test")
    main(ap.parse_args())
