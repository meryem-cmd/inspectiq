import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, precision_score, recall_score

def aupro(masks, maps, max_fpr=0.3):
    """Exact area under the per-region-overlap curve up to `max_fpr`, normalised to [0,1]."""
    weight, neg, n_comp = [], [], 0
    for m in masks:
        comp, n = label(m, structure=np.ones((3, 3)))
        sizes = np.bincount(comp.ravel())
        w = np.zeros(m.shape)
        w[comp > 0] = 1.0 / sizes[comp[comp > 0]]
        weight.append(w.ravel()); neg.append(~m.ravel().astype(bool)); n_comp += n
    weight, neg, scores = np.concatenate(weight), np.concatenate(neg), np.asarray(maps).ravel()
    if n_comp == 0 or not neg.any():
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    ends = np.r_[np.where(np.diff(s))[0], len(s) - 1]          # tie-safe operating points
    fpr = np.r_[0, np.cumsum(neg[order])[ends] / neg.sum()]
    pro = np.r_[0, np.cumsum(weight[order])[ends] / n_comp]
    keep = fpr <= max_fpr
    x, y = np.r_[fpr[keep], max_fpr], np.r_[pro[keep], np.interp(max_fpr, fpr, pro)]
    return float(np.trapezoid(y, x) / max_fpr)

def bootstrap_ci(y, s, n=1000, seed=0, groups=None):
    """95% CI of AUROC, resampling source images (tiles of one board are correlated)."""
    rng = np.random.default_rng(seed)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    out = []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], s[i]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]

def evaluate(labels, scores, masks, maps, threshold, groups=None):
    y, s, masks = np.asarray(labels), np.asarray(scores), np.asarray(masks, dtype=bool)
    pred = s > threshold
    fpr, tpr, _ = roc_curve(y, s)
    return {
        "image_auroc": float(roc_auc_score(y, s)), "image_auroc_ci95": bootstrap_ci(y, s, groups=groups),
        "pixel_auroc": float(roc_auc_score(masks.ravel(), np.asarray(maps).ravel())),
        "aupro": aupro(masks, maps),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "false_positive_rate": float(pred[y == 0].mean()),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "n_normal": int((y == 0).sum()), "n_defect": int((y == 1).sum()),
    }
