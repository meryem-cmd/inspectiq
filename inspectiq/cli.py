"""inspectiq command line: fetch | train | predict | export | benchmark | runs | report."""
import argparse, hashlib, json, logging, sys, urllib.request, tarfile
from pathlib import Path

WEIGHTS_URL = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/wide_resnet50_racm-8234f177.pth"
DEEPPCB_URL = "https://codeload.github.com/tangsanli5201/DeepPCB/tar.gz/refs/heads/master"

WEIGHTS_SHA256 = "8234f177589d8239cc335ec7f23d69c8c7a323f9a0ba0f9df830ccb66a6f83fa"

def _download(url, dest):
    """Download to a .part file and rename only when complete, so an interrupted run never leaves a partial file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(dest)

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def cmd_fetch(a):
    w = Path("weights/wide_resnet50.pth")
    if w.exists() and _sha256(w) != WEIGHTS_SHA256:
        print("existing weights are corrupt or incomplete; re-downloading")
        w.unlink()
    if not w.exists():
        _download(WEIGHTS_URL, w)
        if _sha256(w) != WEIGHTS_SHA256:
            w.unlink()
            raise ValueError("downloaded weights failed the checksum; check your connection and retry")
    if a.deeppcb and not Path("data/DeepPCB/PCBData").exists():
        tgz = Path("data/deeppcb.tgz"); _download(DEEPPCB_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall("data")
        Path("data/DeepPCB-master").rename("data/DeepPCB"); tgz.unlink()
    print("ready: weights" + (", DeepPCB" if a.deeppcb else ""))

def cmd_train(a):
    from .config import load_config
    from .pipeline import run
    cfg = load_config(a.config, a.overrides)
    if a.model:
        cfg.model.name = a.model
    print(json.dumps({k: v for k, v in run(cfg, a.tag).items() if k != "roc"}, indent=2))

def cmd_predict(a):
    from PIL import Image
    from .pipeline import Inspector
    from .viz import overlay
    insp = Inspector(a.checkpoint, a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for p in a.images:
        r = insp(Image.open(p).convert("RGB"))
        img = Image.open(p).convert("RGB").resize(r["map"].shape[::-1])
        overlay(img, r["map"], insp.vmin, insp.vmax).save(out / f"{Path(p).stem}_heatmap.png")
        print(json.dumps({"image": p, "score": round(r["score"], 4), "threshold": round(insp.threshold, 4),
                          "verdict": "DEFECTIVE" if r["defective"] else "NORMAL", "ms": round(r["ms"], 1)}))

def cmd_export(a):
    from .export import export_onnx
    print(json.dumps(export_onnx(a.weights, a.out, a.size), indent=2))

def cmd_benchmark(a):
    from .export import benchmark, save
    res = benchmark(a.checkpoint, a.onnx, a.runs)
    save(res, a.out); print(json.dumps(res, indent=2))

def cmd_runs(a):
    f = Path(a.output) / "experiments.jsonl"
    rows = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
    for r in rows:
        print(f"{Path(r['run']).name:20s} imgAUROC {r['image_auroc']:.3f}  pixAUROC {r['pixel_auroc']:.3f}  PRO {r['aupro']:.3f}  F1 {r['f1']:.3f}")

def cmd_report(a):
    from .report import build
    print(build(a.output, a.out, a.team))

def main(argv=None):
    p = argparse.ArgumentParser(prog="inspectiq", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch", help="download pretrained weights (and DeepPCB)"); s.add_argument("--deeppcb", action="store_true"); s.set_defaults(f=cmd_fetch)
    s = sub.add_parser("train", help="fit + calibrate + evaluate one model")
    s.add_argument("--config", default="configs/deeppcb.yaml"); s.add_argument("--model", choices=["patchcore", "padim", "autoencoder"])
    s.add_argument("--tag"); s.add_argument("overrides", nargs="*", help="dotted overrides, e.g. model.coreset_ratio=0.05"); s.set_defaults(f=cmd_train)
    s = sub.add_parser("predict", help="score images with a saved model"); s.add_argument("checkpoint"); s.add_argument("images", nargs="+")
    s.add_argument("--out", default="predictions"); s.add_argument("--device", default="auto"); s.set_defaults(f=cmd_predict)
    s = sub.add_parser("export", help="export the feature extractor to ONNX"); s.add_argument("--weights", default="weights/wide_resnet50.pth")
    s.add_argument("--out", default="runs/backbone.onnx"); s.add_argument("--size", type=int, default=224); s.set_defaults(f=cmd_export)
    s = sub.add_parser("benchmark", help="CPU latency: PyTorch vs ONNX Runtime"); s.add_argument("--checkpoint", default="runs/patchcore/model.pt")
    s.add_argument("--onnx", default="runs/backbone.onnx"); s.add_argument("--runs", type=int, default=20); s.add_argument("--out", default="runs/benchmark.json"); s.set_defaults(f=cmd_benchmark)
    s = sub.add_parser("runs", help="list tracked experiments"); s.add_argument("--output", default="runs"); s.set_defaults(f=cmd_runs)
    s = sub.add_parser("report", help="build the PDF report from runs/"); s.add_argument("--output", default="runs"); s.add_argument("--out", default="docs/InspectIQ_Report.pdf")
    s.add_argument("--team", default=""); s.set_defaults(f=cmd_report)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        a.f(a)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr); return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
