"""InspectIQ dashboard: upload a PCB image, pick a trained model, inspect the anomaly map."""
import io, json, os, sys, time
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from inspectiq.pipeline import Inspector            # noqa: E402
from inspectiq.viz import overlay                   # noqa: E402
from inspectiq.cli import WEIGHTS_SHA256, WEIGHTS_URL, _download, _sha256   # noqa: E402

RUNS = Path(os.environ.get("INSPECTIQ_RUNS", ROOT / "runs"))
WEIGHTS = os.environ.get("INSPECTIQ_WEIGHTS", str(ROOT / "weights/wide_resnet50.pth"))
LABELS = {"patchcore": "PatchCore · WideResNet-50, 10% coreset", "padim": "PaDiM · per-position Gaussians",
          "autoencoder": "Convolutional autoencoder · baseline"}

st.set_page_config(page_title="InspectIQ", page_icon="🟩", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@75..100,500..800&family=Source+Sans+3:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Source Sans 3', system-ui, sans-serif; }
h1, h2, h3 { font-family: 'Archivo', 'Arial Narrow', sans-serif; font-stretch: 80%; letter-spacing: -0.01em; }
.block-container { padding-top: 4rem; max-width: 1280px; }
.masthead { display:flex; align-items:baseline; gap:1rem; border-bottom:3px solid #14231C; padding-bottom:.4rem; margin-bottom:1rem; }
div.masthead .title { font-family:'Archivo','Arial Narrow',sans-serif; font-stretch:80%; font-size:3rem; font-weight:800; line-height:1; letter-spacing:-0.02em; }
.masthead span { color:#3d5247; font-size:1.05rem; }
.verdict { border-radius:3px; padding:1rem 1.2rem; border-left:10px solid; }
.verdict.ok { background:#DCEBDD; border-color:#1F6B3A; }
.verdict.bad { background:#F6DDD0; border-color:#B23A12; }
.verdict b { font-family:'Archivo',sans-serif; font-size:2rem; font-weight:800; display:block; line-height:1.1; }
.gauge { position:relative; height:14px; background:linear-gradient(90deg,#DCEBDD 0%,#E9E2C9 50%,#F0C9B4 100%); border:1px solid #14231C; margin:.9rem 0 .3rem; }
.gauge i { position:absolute; top:-6px; width:3px; height:24px; background:#14231C; }
.gauge u { position:absolute; top:-6px; width:3px; height:24px; background:#B4691F; text-decoration:none; }
.note { font-size:.88rem; color:#3d5247; }
.caveat { background:#E9E2C9; border-left:6px solid #B4691F; padding:.6rem .9rem; font-size:.92rem; }
</style>""", unsafe_allow_html=True)

st.markdown('<div class="masthead"><div class="title">InspectIQ</div><span>Unsupervised PCB defect detection and localisation</span></div>', unsafe_allow_html=True)

@st.cache_resource(show_spinner="First start: downloading the pretrained WideResNet-50 weights (275 MB)…")
def ensure_weights(path: str):
    """Fetch and verify the backbone weights once per server process (a fresh cloud container has none)."""
    w = Path(path)
    if w.exists() and _sha256(w) == WEIGHTS_SHA256:
        return True
    w.unlink(missing_ok=True)
    _download(WEIGHTS_URL, w)
    if _sha256(w) != WEIGHTS_SHA256:
        w.unlink(missing_ok=True)
        raise RuntimeError("Downloaded weights failed the checksum")
    return True

def available_runs(include_ablations):
    found = {}
    for p in sorted(RUNS.glob("*/model.pt")):
        if p.parent.name.startswith("abl-") and not include_ablations:
            continue
        found[p.parent.name] = p
    return found

@st.cache_resource(show_spinner="Loading model…")
def load_model(path: str):
    return Inspector(path, device="cpu", weights=WEIGHTS)

def run_metrics(name):
    f = RUNS / name / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else None

with st.sidebar:
    st.header("Inspection settings")
    has_abl = any(p.parent.name.startswith("abl-") for p in RUNS.glob("*/model.pt"))
    runs = available_runs(st.toggle("Include ablation runs", False) if has_abl else False)
    if not runs:
        st.error("No trained models found in `runs/`. Train one with `inspectiq train`, see README.")
        st.stop()
    names = list(runs)
    default = names.index("patchcore") if "patchcore" in names else 0
    run_name = st.selectbox("Model", names, index=default, format_func=lambda n: LABELS.get(n, n))
    if run_name != "autoencoder":
        try:
            ensure_weights(WEIGHTS)
        except Exception as e:
            st.error(f"Could not obtain the pretrained weights ({e}). Check the connection, or run `inspectiq fetch`.")
            st.stop()
    insp = load_model(str(runs[run_name]))
    scale = st.slider("Decision threshold (× calibrated)", 0.5, 2.0, 1.0, 0.05,
                      help="1.0 is the 95th percentile of held-out normal scores. Raise it to cut false alarms; lower it to catch more.")
    opacity = st.slider("Heatmap opacity", 0.2, 1.0, 0.75, 0.05)
    view = st.radio("View", ["Overlay", "Side by side", "Anomaly map", "Regions above threshold"])
    st.divider()
    m = run_metrics(run_name)
    if m:
        st.markdown(f"**Measured on {m['dataset']} test tiles** ({m['n_normal']} normal, {m['n_defect']} defective)")
        st.metric("Image AUROC", f"{m['image_auroc']:.3f}", help=f"95% bootstrap CI {m['image_auroc_ci95'][0]:.3f} to {m['image_auroc_ci95'][1]:.3f}")
        c1, c2 = st.columns(2)
        c1.metric("Pixel AUROC*", f"{m['pixel_auroc']:.3f}"); c2.metric("PRO*", f"{m['aupro']:.3f}")
        st.caption("*Scored against defect bounding boxes, not pixel masks.")

st.markdown('<div class="caveat"><b>Scope.</b> These models were trained on DeepPCB tiles (160 px, near two-level grayscale scanner images). '
            'Photographs of other boards or imaging conditions are out of distribution; treat their results as unvalidated.</div>', unsafe_allow_html=True)
st.write("")

samples_dir = ROOT / "app/samples"
manifest = json.loads((samples_dir / "manifest.json").read_text()) if (samples_dir / "manifest.json").exists() else []
left, right = st.columns([1, 1.25], gap="large")
image, truth, label = None, None, None
with left:
    st.subheader("Input")
    up = st.file_uploader("Upload a PCB image", type=["png", "jpg", "jpeg", "bmp"])
    if manifest:
        pick = st.selectbox("…or use a real DeepPCB test tile", ["—"] + [e["file"] for e in manifest])
    if up is not None:
        try:
            image, label = Image.open(up).convert("RGB"), up.name
        except Exception as e:
            st.error(f"Could not read this file as an image ({e}). Use PNG, JPEG or BMP.")
    elif manifest and pick != "—":
        entry = next(e for e in manifest if e["file"] == pick)
        image, label, truth = Image.open(samples_dir / pick).convert("RGB"), pick, entry["label"]
    if image is None:
        st.info("Upload an image or choose a sample tile to run an inspection.")

def inspect(img):
    """Score one image. Large boards are scanned tile by tile and stitched."""
    tile = insp.cfg.data.tile
    if min(img.size) < 1.5 * tile:
        r = insp(img)
        return r["score"], np.array(Image.fromarray((r["map"]).astype(np.float32)).resize(img.size, Image.BILINEAR)), r["ms"], 1
    w, h = img.size
    amap, best, t0, n = np.zeros((h, w), np.float32), -np.inf, time.perf_counter(), 0
    xs = list(range(0, w - tile + 1, tile)); ys = list(range(0, h - tile + 1, tile))
    bar = st.progress(0.0, text="Scanning board tiles…")
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            r = insp(img.crop((x, y, x + tile, y + tile)))
            amap[y:y + tile, x:x + tile] = np.array(Image.fromarray(r["map"].astype(np.float32)).resize((tile, tile)))
            best, n = max(best, r["score"]), n + 1
            bar.progress(n / (len(xs) * len(ys)), text=f"Scanning board tiles… {n}/{len(xs) * len(ys)}")
    bar.empty()
    return best, amap, 1000 * (time.perf_counter() - t0), n

with right:
    st.subheader("Result")
    if image is not None:
        score, amap, ms, ntiles = inspect(image)
        thr = insp.threshold * scale
        bad = score > thr
        cls, word = ("bad", "Defect suspected") if bad else ("ok", "No defect found")
        st.markdown(f'<div class="verdict {cls}"><b>{word}</b>anomaly score {score:.2f} against threshold {thr:.2f}</div>', unsafe_allow_html=True)
        hi = max(insp.vmax, score * 1.05, thr * 1.2)
        pos = lambda v: f"{min(100, max(0, 100 * v / hi)):.1f}%"
        st.markdown(f'<div class="gauge"><i style="left:{pos(score)}"></i><u style="left:{pos(thr)}"></u></div>'
                    f'<div class="note">Black marker: this image. Copper marker: decision threshold.</div>', unsafe_allow_html=True)
        if truth is not None:
            ok = (truth == 1) == bad
            st.markdown(f"Ground truth for this sample: **{'defective' if truth else 'normal'}**, so the model is **{'correct' if ok else 'wrong'}** here.")
        st.caption(f"{ms:.0f} ms on CPU for {ntiles} tile{'s' if ntiles > 1 else ''}. Image {image.width}×{image.height}.")
        if ntiles > 1:
            st.caption("Board verdict = highest tile score. The 95th-percentile threshold was calibrated per tile, so false alarms compound over many tiles; raise the threshold slider for whole boards.")
        vis = overlay(image, amap, insp.vmin, hi, opacity)
        plain = amap if amap.max() == amap.min() else (amap - amap.min()) / (amap.max() - amap.min())
        if view == "Overlay":
            st.image(vis, width="stretch")
        elif view == "Side by side":
            a, b = st.columns(2); a.image(image, caption="Input", width="stretch"); b.image(vis, caption="Overlay", width="stretch")
        elif view == "Anomaly map":
            from matplotlib import colormaps
            st.image((colormaps["inferno"](plain)[..., :3] * 255).astype(np.uint8), caption="Normalised anomaly map", width="stretch")
        else:
            region = amap > thr
            tint = np.array(image.convert("RGB"), float)
            tint[region] = 0.35 * tint[region] + 0.65 * np.array([178, 58, 18])
            st.image(tint.astype(np.uint8), caption=f"{100 * region.mean():.2f}% of pixels exceed the threshold", width="stretch")
        buf = io.BytesIO(); vis.save(buf, "PNG")
        d1, d2 = st.columns(2)
        d1.download_button("Download overlay (PNG)", buf.getvalue(), f"{Path(label).stem}_inspectiq.png", "image/png")
        d2.download_button("Download report (JSON)", json.dumps({"image": label, "model": run_name, "score": score, "threshold": thr,
                           "verdict": "defect_suspected" if bad else "no_defect_found", "latency_ms": ms}, indent=1),
                           f"{Path(label).stem}_inspectiq.json", "application/json")
    else:
        st.write("Results appear here: a verdict, the score against the calibrated threshold, and a heatmap of where the model sees something unusual.")
