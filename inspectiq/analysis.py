"""Failure analysis from stored predictions: recall by defect size / visibility, false-alarm rate by pattern density."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from .data import _deeppcb_tiles

def failure_analysis(run_dir, data_root, tile=160):
    rows = list(csv.DictReader(open(Path(run_dir) / "predictions.csv")))
    thr = float(__import__("json").loads((Path(run_dir) / "metrics.json").read_text())["threshold"])
    samples = {(s.path, s.box): s for s in _deeppcb_tiles(Path(data_root), "test.txt", tile)}
    d_rows, n_rows = [], []
    for r in rows:
        s = samples[(r["path"], tuple(map(int, r["box"].split())))]
        pred, score = float(r["score"]) > thr, float(r["score"])
        x0, y0, x1, y1 = s.box
        if s.label:
            best = (0.0, 0)                       # most visible defect: (visible fraction, full area)
            for a, b, c, e in s.defects:
                w, h = min(c, x1) - max(a, x0), min(e, y1) - max(b, y0)
                if w > 0 and h > 0:
                    best = max(best, (w * h / ((c - a) * (e - b)), (c - a) * (e - b)))
            d_rows.append((best[0], best[1], pred))
        else:
            crop = np.array(s.image().convert("L")) > 127
            n_rows.append((float(np.mean(np.abs(np.diff(crop.astype(int), axis=1)))), pred))   # edge density
    d = np.array(d_rows, float); n = np.array(n_rows, float)
    out = {"threshold": thr, "recall_by_visibility": [], "recall_by_area": [], "fpr_by_edge_density": []}
    for lo, hi in [(0.5, 0.99), (0.99, 1.01)]:
        k = (d[:, 0] >= lo) & (d[:, 0] < hi)
        out["recall_by_visibility"].append({"bin": f"{'partly visible (50-99%)' if lo < 0.9 else 'fully inside tile'}", "n": int(k.sum()), "recall": float(d[k, 2].mean())})
    qs = np.quantile(d[:, 1], [1 / 3, 2 / 3])
    for name, k in [("small", d[:, 1] <= qs[0]), ("medium", (d[:, 1] > qs[0]) & (d[:, 1] <= qs[1])), ("large", d[:, 1] > qs[1])]:
        out["recall_by_area"].append({"bin": f"{name} (box area <= {int(qs[0])} px)" if name == "small" else name, "n": int(k.sum()), "recall": float(d[k, 2].mean())})
    out["area_terciles_px"] = [float(q) for q in qs]
    med = np.median(n[:, 0])
    for name, k in [("sparse layouts", n[:, 0] <= med), ("dense layouts", n[:, 0] > med)]:
        out["fpr_by_edge_density"].append({"bin": name, "n": int(k.sum()), "false_alarm_rate": float(n[k, 1].mean())})
    return out
