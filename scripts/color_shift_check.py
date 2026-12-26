"""Perturbation test: how does the DeepPCB-trained PatchCore react to a colour change?

Takes 40 REAL normal test tiles, keeps their layouts, and only changes the colours. It also scans one real board at
native and 2x pixel density. This is a sensitivity check, NOT an evaluation on photographs.
Run from the repo root after `inspectiq fetch --deeppcb`:  python scripts/color_shift_check.py
"""
import csv, random
import numpy as np
from PIL import Image
from inspectiq.pipeline import Inspector

insp = Inspector("runs/patchcore/model.pt", "cpu")
rows = [r for r in csv.DictReader(open("runs/patchcore/predictions.csv")) if r["label"] == "0"]
random.Random(1).shuffle(rows)
tiles = [Image.open(r["path"]).convert("RGB").crop(tuple(map(int, r["box"].split()))) for r in rows[:40]]

def recolor(im, hi, lo):
    g = np.array(im.convert("L"), float)[..., None] / 255
    return Image.fromarray((g * np.array(hi) + (1 - g) * np.array(lo)).astype(np.uint8))

green, copper = (28, 105, 62), (196, 150, 72)
conditions = {"original tiles": lambda t: t,
              "recoloured: bright->green, dark->copper": lambda t: recolor(t, green, copper),
              "recoloured: bright->copper, dark->green": lambda t: recolor(t, copper, green)}
print(f"threshold {insp.threshold:.1f}; 40 real normal test tiles, only colours changed")
for name, f in conditions.items():
    s = np.array([insp(f(t))["score"] for t in tiles])
    print(f"{name:42s} median score {np.median(s):6.1f}   flagged defective: {(s > insp.threshold).mean():.0%}")

board = Image.open("app/samples/deeppcb_full_board.png").convert("RGB")
def scan(img, tile=160):
    w, h = img.size
    return np.array([insp(img.crop((x, y, x + tile, y + tile)))["score"]
                     for y in range(0, h - tile + 1, tile) for x in range(0, w - tile + 1, tile)])
for label, img in [("native 640 px", board), ("upscaled 1280 px", board.resize((1280, 1280), Image.BICUBIC))]:
    s = scan(img)
    print(f"same board, {label:16s}: {len(s)} tiles, board score {s.max():.1f}, tiles flagged {(s > insp.threshold).mean():.0%}")
