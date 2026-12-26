"""Synthetic PCB-like images and dataset trees for SOFTWARE TESTING ONLY.

Nothing generated here may be reported as experimental data.
"""
from pathlib import Path
import numpy as np
from PIL import Image

def board(rng, size=96, defect=False):
    img = np.full((size, size, 3), (20, 90, 50), np.uint8)
    for y in range(8, size, 16):
        img[y:y + 3, 4:size - 4] = (200, 160, 60)          # copper traces
    for x in range(8, size, 24):
        img[4:size - 4, x:x + 3] = (200, 160, 60)
    img = np.clip(img + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    mask = np.zeros((size, size), np.uint8)
    if defect:
        cy, cx = rng.integers(14, size - 14, 2)
        img[cy - 5:cy + 5, cx - 5:cx + 5] = (230, 230, 230)
        mask[cy - 5:cy + 5, cx - 5:cx + 5] = 255
    return Image.fromarray(img), Image.fromarray(mask)

def make_visa(root, n_train=14, n_test=6, category="pcb1", seed=0):
    """Create a tree with VisA's split_csv/1cls.csv layout."""
    rng, root = np.random.default_rng(seed), Path(root)
    rows = ["object,split,label,image,mask"]
    def add(split, i, bad):
        im, m = board(rng, defect=bad)
        rel = f"{category}/Data/Images/{'Anomaly' if bad else 'Normal'}/{split}{i:03d}.JPG"
        (root / rel).parent.mkdir(parents=True, exist_ok=True); im.save(root / rel)
        mrel = ""
        if bad:
            mrel = f"{category}/Data/Masks/Anomaly/{split}{i:03d}.png"
            (root / mrel).parent.mkdir(parents=True, exist_ok=True); m.save(root / mrel)
        rows.append(f"{category},{split},{'anomaly' if bad else 'normal'},{rel},{mrel}")
    for i in range(n_train): add("train", i, False)
    for i in range(n_test): add("test", i, False); add("test", i + 100, True)
    (root / "split_csv").mkdir(parents=True, exist_ok=True)
    (root / "split_csv" / "1cls.csv").write_text("\n".join(rows) + "\n")
    return root
