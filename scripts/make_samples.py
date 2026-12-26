"""Export seeded-random REAL DeepPCB test tiles (6 normal, 6 defective) for the demo. No cherry-picking."""
import csv, json, random
from pathlib import Path
from PIL import Image
rows = list(csv.DictReader(open("runs/patchcore/predictions.csv")))
rng = random.Random(0)
out = Path("app/samples"); out.mkdir(parents=True, exist_ok=True)
manifest = []
for label in (0, 1):
    for i, r in enumerate(rng.sample([r for r in rows if int(r["label"]) == label], 6)):
        box = tuple(map(int, r["box"].split()))
        name = f"deeppcb_{'defect' if label else 'normal'}_{i + 1}.png"
        Image.open(r["path"]).convert("RGB").crop(box).save(out / name)
        manifest.append({"file": name, "label": label, "source": r["path"].split("PCBData/")[-1], "box": box})
board = rng.choice(sorted({r["path"] for r in rows}))        # one full 640x640 test board for tile-scan mode
Image.open(board).convert("RGB").save(out / "deeppcb_full_board.png")
manifest.append({"file": "deeppcb_full_board.png", "label": 1, "source": board.split("PCBData/")[-1], "box": None})
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(len(manifest), "samples")
