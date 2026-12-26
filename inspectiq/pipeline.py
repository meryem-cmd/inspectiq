"""Fit, calibrate, evaluate, checkpoint and track one experiment."""
import json, logging, platform, random, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from .config import Config, _apply
from .data import load_splits, to_tensor
from .metrics import evaluate
from .models import REGISTRY
from .viz import overlay

log = logging.getLogger("inspectiq")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def resolve_device(name):
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name

def score(model, samples):
    scores, maps = [], []
    for b in model._batches(samples):
        s, m = model.predict(b)
        scores.extend(s); maps.extend(m)
    return np.array(scores), np.stack(maps)

def finalize(model, cfg, splits, run_dir, extra=None):
    """Calibrate on held-out normals, evaluate on test, persist everything."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cal_scores, cal_maps = score(model, splits["calib"])
    threshold = float(np.quantile(cal_scores, cfg.threshold_quantile))
    test = splits["test"]
    t = time.time()
    scores, maps = score(model, test)
    ms = 1000 * (time.time() - t) / len(test)
    masks = [s.mask(cfg.data.image_size) for s in test]
    res = evaluate([s.label for s in test], scores, masks, maps, threshold, groups=[s.path for s in test])
    vmin, vmax = float(np.median(cal_maps)), float(np.quantile(maps, 0.999))
    res.update(model=cfg.model.name, dataset=cfg.data.name, category=cfg.data.category, threshold=threshold,
               ms_per_image_eval=ms, n_train=len(splits["train"]), n_calib=len(splits["calib"]), **(extra or {}))
    torch.save({"config": cfg.to_dict(), "state": model.state(), "threshold": threshold,
                "vmin": vmin, "vmax": vmax}, run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    with open(run_dir / "predictions.csv", "w") as f:
        f.write("path,box,label,score,predicted\n")
        for s, v in zip(test, scores):
            f.write(f"{s.path},{' '.join(map(str, s.box or []))},{s.label},{v:.6f},{int(v > threshold)}\n")
    _gallery(run_dir / "gallery.png", test, scores, maps, threshold, vmin, vmax)
    meta = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
            "device": model.device, "threads": torch.get_num_threads(), "seed": cfg.seed, "config": cfg.to_dict(),
            "data_fingerprint": hashlib.sha256("".join(f"{s.path}{s.box}" for v in splits.values() for s in v)
                                               .encode()).hexdigest()[:16]}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    with open(Path(cfg.output) / "experiments.jsonl", "a") as f:
        f.write(json.dumps({"run": str(run_dir), "time": time.strftime("%F %T"),
                            **{k: v for k, v in res.items() if k != "roc"}}) + "\n")
    log.info("%s image AUROC %.3f pixel AUROC %.3f PRO %.3f F1 %.3f", run_dir.name,
             res["image_auroc"], res["pixel_auroc"], res["aupro"], res["f1"])
    return res

def _gallery(path, test, scores, maps, thr, vmin, vmax, n=4, size=224):
    """Rows: true detections, correct passes, false alarms, misses. Green boxes = ground truth."""
    y = np.array([s.label for s in test]); pred = scores > thr
    groups = [("Detected defects", (y == 1) & pred, -1), ("Correctly passed", (y == 0) & ~pred, 1),
              ("False alarms", (y == 0) & pred, -1), ("Missed defects", (y == 1) & ~pred, 1)]
    sheet = Image.new("RGB", (n * 2 * size, len(groups) * (size + 24)), "white")
    d = ImageDraw.Draw(sheet)
    for r, (title, keep, sign) in enumerate(groups):
        top = r * (size + 24)
        idx = np.where(keep)[0]
        idx = idx[np.argsort(sign * scores[idx])][:n]
        d.text((6, top + 6), f"{title} ({int(keep.sum())})  [input | heatmap]", fill="black")
        for c, i in enumerate(idx):
            im = test[i].image().resize((size, size))
            boxed = im.copy()
            x0, y0, x1, y1 = test[i].box or (0, 0, *Image.open(test[i].path).size)
            sx, sy = size / (x1 - x0), size / (y1 - y0)
            for a, b, c2, e in test[i].defects:
                if c2 > x0 and a < x1 and e > y0 and b < y1:
                    ImageDraw.Draw(boxed).rectangle([(a - x0) * sx, (b - y0) * sy, (c2 - x0) * sx, (e - y0) * sy],
                                                    outline=(0, 200, 90), width=2)
            sheet.paste(boxed, (c * 2 * size, top + 24))
            sheet.paste(overlay(im, maps[i], vmin, vmax), (c * 2 * size + size, top + 24))
    sheet.save(path)

def run(cfg: Config, tag=None):
    seed_all(cfg.seed)
    splits = load_splits(cfg.data, cfg.seed)
    log.info("splits: %s", {k: len(v) for k, v in splits.items()})
    model = REGISTRY[cfg.model.name](cfg, resolve_device(cfg.device))
    run_dir = Path(cfg.output) / (tag or f"{cfg.data.name}-{cfg.model.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if cfg.model.name == "autoencoder":
        model.fit(splits["train"], checkpoint=run_dir / "best_weights.pt")
        (run_dir / "history.json").write_text(json.dumps(model.history))
    else:
        model.fit(splits["train"])
    return finalize(model, cfg, splits, run_dir, {"fit_seconds": time.time() - t})

class Inspector:
    """Inference wrapper around a saved run, used by the CLI and the demo app."""
    def __init__(self, checkpoint, device="auto", backbone=None, weights=None):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = Config()
        _apply(cfg, ck["config"])
        if weights:
            cfg.model.weights = weights
        self.cfg, self.threshold, self.vmin, self.vmax = cfg, ck["threshold"], ck["vmin"], ck["vmax"]
        self.model = REGISTRY[cfg.model.name](cfg, resolve_device(device), backbone)
        self.model.load_state(ck["state"])

    def __call__(self, image):
        x = to_tensor(image, self.cfg.data.image_size, self.model.normalize)[None].to(self.model.device)
        t = time.perf_counter()
        s, m = self.model.predict(x)
        return {"score": float(s[0]), "map": m[0], "defective": bool(s[0] > self.threshold),
                "ms": 1000 * (time.perf_counter() - t)}
