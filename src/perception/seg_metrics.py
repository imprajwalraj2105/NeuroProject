"""Segmentation metrics. AUPR is the IDRiD challenge's main lesion metric;
Dice@0.5 is easier to read."""
import numpy as np
from sklearn.metrics import average_precision_score

from src import config as C


def lesion_metrics(probs, gts, fovs, max_px=2_000_000, seed=0):
    """probs/gts: lists of (C,H,W) arrays; fovs: list of (H,W) bool.
    Pixels outside the retina are ignored."""
    rng = np.random.default_rng(seed)
    res = {}
    for k, les in enumerate(C.LESIONS):
        p = np.concatenate([pr[k][f] for pr, f in zip(probs, fovs)])
        g = np.concatenate([gt[k][f] for gt, f in zip(gts, fovs)]).astype(bool)
        inter = np.logical_and(p >= 0.5, g).sum()
        dice = 2 * inter / ((p >= 0.5).sum() + g.sum() + 1e-9)
        if g.sum() == 0:
            res[les] = {"aupr": None, "dice": None, "pos_px": 0}
            continue
        # keep every positive pixel, subsample negatives for speed
        pos, neg = np.nonzero(g)[0], np.nonzero(~g)[0]
        if len(pos) + len(neg) > max_px:
            neg = rng.choice(neg, max(1, max_px - len(pos)), replace=False)
            w_neg = (~g).sum() / len(neg)
        else:
            w_neg = 1.0
        idx = np.concatenate([pos, neg])
        w = np.concatenate([np.ones(len(pos)), np.full(len(neg), w_neg)])
        aupr = average_precision_score(g[idx], p[idx], sample_weight=w)
        res[les] = {"aupr": round(float(aupr), 4), "dice": round(float(dice), 4), "pos_px": int(g.sum())}
    vals = [v["aupr"] for v in res.values() if v["aupr"] is not None]
    res["mean_aupr"] = round(float(np.mean(vals)), 4) if vals else 0.0
    return res
