"""Dataset adapters. Every adapter returns {'train','calib','test'}; train and calib hold normals only."""
from dataclasses import dataclass
from pathlib import Path
import csv, random
import numpy as np
import torch
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

@dataclass
class Sample:
    path: str
    label: int = 0
    box: tuple | None = None        # crop (x0,y0,x1,y1)
    mask_path: str | None = None
    defects: tuple = ()             # ground-truth boxes in source coordinates

    def image(self):
        im = Image.open(self.path).convert("RGB")
        return im.crop(self.box) if self.box else im

    def mask(self, size):
        if self.mask_path:
            m = Image.open(self.mask_path).convert("L").point(lambda v: 255 if v > 0 else 0)
        else:
            with Image.open(self.path) as im:
                full = np.zeros((im.height, im.width), np.uint8)
            for x0, y0, x1, y1 in self.defects:
                full[y0:y1, x0:x1] = 255
            m = Image.fromarray(full)
        if self.box:
            m = m.crop(self.box)
        return np.array(m.resize((size, size), Image.NEAREST)) > 0

def to_tensor(im, size, normalize=True):
    x = torch.from_numpy(np.array(im.convert("RGB").resize((size, size), Image.BICUBIC))).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD if normalize else x

def batches(samples, size, batch_size, normalize=True):
    for i in range(0, len(samples), batch_size):
        yield torch.stack([to_tensor(s.image(), size, normalize) for s in samples[i:i + batch_size]])

def _pick(items, n, rng):
    items = list(items)
    rng.shuffle(items)
    return items[:n] if n else items

def _deeppcb_tiles(root, split_file, tile):
    base = root / "PCBData"
    out = []
    for line in (base / split_file).read_text().split("\n"):
        if not line.strip():
            continue
        img_rel, ann_rel = line.split()
        path = base / img_rel.replace(".jpg", "_test.jpg")
        boxes = [tuple(map(int, r.split()[:4])) for r in (base / ann_rel).read_text().split("\n") if r.strip()]
        for y in range(0, 640 - tile + 1, tile):
            for x in range(0, 640 - tile + 1, tile):
                overlap = 0.0               # largest visible fraction of any defect box
                for x0, y0, x1, y1 in boxes:
                    w, h = min(x1, x + tile) - max(x0, x), min(y1, y + tile) - max(y0, y)
                    if w > 0 and h > 0:
                        overlap = max(overlap, w * h / max(1, (x1 - x0) * (y1 - y0)))
                if 0 < overlap < 0.5:       # ambiguous sliver: neither clearly normal nor defective
                    continue
                out.append(Sample(str(path), int(overlap >= 0.5), (x, y, x + tile, y + tile), None, tuple(boxes)))
    return out

def _deeppcb(cfg, rng):
    root = Path(cfg.root)
    pool = _deeppcb_tiles(root, "trainval.txt", cfg.tile)
    images = sorted({s.path for s in pool})
    rng.shuffle(images)
    train_images = set(images[: int(len(images) * 0.8)])   # split by source image: no tile leakage
    train = [s for s in pool if s.label == 0 and s.path in train_images]
    calib = [s for s in pool if s.label == 0 and s.path not in train_images]
    test = _deeppcb_tiles(root, "test.txt", cfg.tile)
    return train, calib, test

def _visa(cfg, rng):
    root = Path(cfg.root)
    rows = [r for r in csv.DictReader(open(root / "split_csv" / "1cls.csv")) if r["object"] == cfg.category]
    make = lambda r: Sample(str(root / r["image"]), int(r["label"] != "normal"),
                            mask_path=str(root / r["mask"]) if r["mask"] else None)
    train = _pick([make(r) for r in rows if r["split"] == "train"], 0, rng)
    cut = max(1, int(len(train) * 0.1))
    return train[cut:], train[:cut], [make(r) for r in rows if r["split"] == "test"]

def _mvtec(cfg, rng):
    root = Path(cfg.root) / cfg.category
    train = _pick([Sample(str(p)) for p in sorted((root / "train" / "good").glob("*.png"))], 0, rng)
    test = []
    for p in sorted((root / "test").glob("*/*.png")):
        bad = p.parent.name != "good"
        mask = root / "ground_truth" / p.parent.name / f"{p.stem}_mask.png"
        test.append(Sample(str(p), int(bad), mask_path=str(mask) if bad else None))
    cut = max(1, int(len(train) * 0.1))
    return train[cut:], train[:cut], test

def load_splits(cfg, seed=42):
    loaders = {"deeppcb": _deeppcb, "visa": _visa, "mvtec": _mvtec}
    if cfg.name not in loaders:
        raise ValueError(f"Unknown dataset '{cfg.name}'; choose from {sorted(loaders)}")
    if not Path(cfg.root).exists():
        raise FileNotFoundError(f"Dataset root '{cfg.root}' not found. See README, section 'Data'.")
    rng = random.Random(seed)
    train, calib, test = loaders[cfg.name](cfg, rng)
    test = sum((_pick([s for s in test if s.label == c], cfg.n_test_per_class, rng) for c in (0, 1)), [])
    splits = {"train": _pick(train, cfg.n_train, rng), "calib": _pick(calib, cfg.n_calib, rng), "test": test}
    empty = [k for k, v in splits.items() if not v]
    if empty:
        raise ValueError(f"Empty split(s) {empty} for dataset '{cfg.name}'")
    return splits
