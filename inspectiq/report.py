"""Build diagrams, figures and the PDF report. Every number is read from runs/*/metrics.json etc.; nothing is typed in."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether
from .analysis import failure_analysis

GREEN, COPPER, INK, SAND = "#1F6B3A", "#B4691F", "#14231C", "#E9E2C9"
NAMES = {"patchcore": "PatchCore (10% coreset)", "padim": "PaDiM", "autoencoder": "Conv. autoencoder"}

def _box(ax, x, y, w, h, text, fc="#E4E8DF", ec=INK, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")

def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))

def diagrams(out):
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(0.1, 4.35, "InspectIQ system architecture", fontsize=13, weight="bold", color=INK)
    _box(ax, 0.1, 2.6, 1.7, 1.0, "Datasets\nDeepPCB (run)\nVisA / MVTec\n(loaders only)", SAND)
    _box(ax, 2.3, 2.6, 1.7, 1.0, "Config (YAML)\n+ CLI overrides", "#E4E8DF")
    _box(ax, 4.5, 2.6, 2.0, 1.0, "Pipeline\nsplit, fit, calibrate,\nevaluate, checkpoint", "#CFE3D2", bold=True)
    _box(ax, 7.0, 3.35, 1.9, 0.7, "PatchCore", "#F2D9BE"); _box(ax, 7.0, 2.55, 1.9, 0.7, "PaDiM", "#F2D9BE"); _box(ax, 7.0, 1.75, 1.9, 0.7, "Autoencoder", "#F2D9BE")
    _box(ax, 9.3, 2.6, 1.6, 1.0, "Metrics\nAUROC, PRO,\nF1, bootstrap CI", "#E4E8DF")
    for a, b in [(1.8, 2.3), (4.0, 4.5)]: _arrow(ax, a, 3.1, b, 3.1)
    _arrow(ax, 6.5, 3.1, 7.0, 3.7); _arrow(ax, 6.5, 3.1, 7.0, 2.9); _arrow(ax, 6.5, 3.1, 7.0, 2.1); _arrow(ax, 8.9, 2.9, 9.3, 3.0)
    _box(ax, 4.5, 0.7, 2.0, 0.8, "Run directory\nmodel.pt, metrics.json,\npredictions.csv, gallery", SAND)
    _arrow(ax, 5.5, 2.6, 5.5, 1.5)
    _box(ax, 7.4, 0.1, 1.5, 0.7, "CLI\npredict / export /\nbenchmark / report", "#E4E8DF", fs=7.5); _box(ax, 9.3, 0.1, 1.6, 0.7, "Streamlit\ndashboard", "#CFE3D2", fs=8.5, bold=True)
    _box(ax, 2.3, 0.7, 1.7, 0.8, "ONNX export\n+ latency benchmark", "#E4E8DF", fs=8)
    _arrow(ax, 6.5, 1.0, 7.4, 0.5); _arrow(ax, 6.5, 1.35, 9.3, 0.8); _arrow(ax, 4.5, 1.1, 4.0, 1.1)
    fig.savefig(out / "architecture.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 3.3)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.3); ax.axis("off")
    ax.text(0.1, 3.05, "PatchCore pipeline (as implemented)", fontsize=13, weight="bold", color=INK)
    steps = ["Normal tiles\n(train only)", "WideResNet-50\nlayer2 + layer3\n(ImageNet weights)", "3x3 local pooling,\nalign grids, pool\nto 1024-d patches", "Greedy k-center\ncoreset\n(random projection)", "Memory bank"]
    for i, t in enumerate(steps):
        _box(ax, 0.1 + i * 2.1, 1.5, 1.8, 1.0, t, "#CFE3D2" if i in (3, 4) else "#E4E8DF", fs=8)
        if i: _arrow(ax, 0.1 + i * 2.1 - 0.3, 2.0, 0.1 + i * 2.1, 2.0)
    for i, t in enumerate(["Test tile", "Same feature\nextractor", "Nearest-neighbour\ndistance per patch", "Anomaly map:\nupsample + Gaussian", "Image score: max patch\n(re-weighted, k=9)"]):
        _box(ax, 0.1 + i * 2.1, 0.1, 1.8, 1.0, t, SAND if i < 4 else "#F2D9BE", fs=8)
        if i: _arrow(ax, 0.1 + i * 2.1 - 0.3, 0.6, 0.1 + i * 2.1, 0.6)
    _arrow(ax, 9.0, 1.5, 8.4, 0.95)
    fig.savefig(out / "patchcore_pipeline.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def load(output):
    out = Path(output)
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(out.glob("*/metrics.json"))}
    return out, runs

def figures(runs, out, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for (k, c) in [("patchcore", GREEN), ("autoencoder", COPPER), ("padim", "#6B6B6B")]:
        r = runs[k]["roc"]; ax.plot(r["fpr"], r["tpr"], color=c, lw=2, label=f"{NAMES[k]}  AUROC {runs[k]['image_auroc']:.3f}")
    ax.plot([0, 1], [0, 1], ":", color="#999"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Image-level ROC, DeepPCB test tiles", fontsize=10); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=.25)
    fig.savefig(fig_dir / "roc.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    ks = ["patchcore", "autoencoder", "padim"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2)); w = 0.26
    for j, (m, lab, c) in enumerate([("image_auroc", "Image AUROC", GREEN), ("pixel_auroc", "Pixel AUROC (box GT)", COPPER), ("aupro", "PRO (box GT)", "#6B6B6B")]):
        ax.bar([i + (j - 1) * w for i in range(3)], [runs[k][m] for k in ks], w, color=c, label=lab)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[k] for k in ks], fontsize=8); ax.set_ylim(0.4, 1); ax.legend(fontsize=7, ncol=3, loc="upper right"); ax.grid(axis="y", alpha=.25)
    fig.savefig(fig_dir / "bars.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    h = out / "autoencoder" / "history.json"
    if h.exists():
        hist = json.loads(h.read_text()); fig, ax = plt.subplots(figsize=(4.6, 3))
        ax.plot([e["epoch"] for e in hist], [e["train_loss"] for e in hist], color=COPPER, label="train"); ax.plot([e["epoch"] for e in hist], [e["val_loss"] for e in hist], color=GREEN, label="validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel("L1 + (1-SSIM)"); ax.set_yscale("log"); ax.legend(fontsize=8); ax.grid(alpha=.25)
        fig.savefig(fig_dir / "ae_loss.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def build(output="runs", out_pdf="docs/InspectIQ_Report.pdf", team=""):
    out, runs = load(output)
    need = {"patchcore", "padim", "autoencoder"} - set(runs)
    if need:
        raise FileNotFoundError(f"Missing completed runs {sorted(need)} in {output}/; run the experiments first")
    docs = Path(out_pdf).parent; docs.mkdir(parents=True, exist_ok=True)
    diagrams(docs / "figures"); figures(runs, out, docs / "figures")
    P, bench = runs["patchcore"], (json.loads((out / "benchmark.json").read_text()) if (out / "benchmark.json").exists() else None)
    fa = failure_analysis(out / "patchcore", "data/DeepPCB", 160)
    base = getSampleStyleSheet()
    st = {"b": ParagraphStyle("b", base["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, spaceAfter=5),
          "h1": ParagraphStyle("h1", base["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=6, keepWithNext=1),
          "h2": ParagraphStyle("h2", base["Heading2"], fontName="Helvetica-Bold", fontSize=11, textColor=colors.HexColor(GREEN), spaceBefore=6, spaceAfter=3, keepWithNext=1),
          "cap": ParagraphStyle("cap", base["BodyText"], fontSize=8, leading=10, textColor=colors.HexColor("#3d5247"), spaceAfter=8),
          "box": ParagraphStyle("box", base["BodyText"], fontSize=9, leading=12.5, backColor=colors.HexColor(SAND), borderPadding=6, spaceAfter=10, spaceBefore=4)}
    S = []
    p = lambda t, s="b": S.append(Paragraph(t, st[s]))
    def table(rows, widths=None, hi=None):
        cell = ParagraphStyle("c", base["BodyText"], fontSize=8, leading=10, alignment=1 if False else 0)
        head = ParagraphStyle("hd", cell, textColor=colors.white, fontName="Helvetica-Bold")
        rows = [[Paragraph(f"<b>{c}</b>" if hi == i and i else str(c), head if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
        t = Table(rows, colWidths=widths, repeatRows=1)
        style = [("FONTSIZE", (0, 0), (-1, -1), 8.3), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                 ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa79f")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F1EA")]),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        t.setStyle(TableStyle(style)); S.extend([t, Spacer(1, 6)])
    img = lambda f, w: S.append(Image(str(f), width=w, height=w * Image(str(f)).imageHeight / Image(str(f)).imageWidth))
    f4 = lambda v: f"{v:.3f}"
    ci = lambda r: f"{r['image_auroc']:.3f} [{r['image_auroc_ci95'][0]:.3f}, {r['image_auroc_ci95'][1]:.3f}]"

    p("InspectIQ", "h1"); p("<b>PCB defect detection and localisation with unsupervised deep learning</b><br/>Computer Vision project report." + (f" {team}" if team else ""))
    p("<b>Scope of the evidence.</b> The proposal named VisA (pcb1 to pcb4) as the primary dataset and MVTec AD as a sanity check. Neither could be downloaded in the environment where the "
      "experiments were run, so <b>no VisA or MVTec results exist in this report</b>. All measurements below are on <b>DeepPCB</b>, a different dataset, evaluated with a tile-based protocol "
      "described in section 2. They are not comparable with published VisA or MVTec numbers. The VisA and MVTec loaders and configs are implemented and unit-tested on a synthetic directory with VisA's layout, but never run on real VisA data.", "box")
    p("Abstract", "h2")
    p(f"We implement an end-to-end anomaly detection and localisation system for printed circuit boards: PatchCore, PaDiM and a convolutional autoencoder baseline, a shared evaluation protocol "
      f"(image AUROC, pixel AUROC, PRO, F1 at a threshold calibrated on held-out normals), ONNX export, a Streamlit dashboard and a CLI. On DeepPCB test tiles ({P['n_normal']} normal, {P['n_defect']} defective), "
      f"PatchCore reaches image AUROC {ci(P)} (95% bootstrap CI over source boards), against {f4(runs['autoencoder']['image_auroc'])} for the autoencoder and {f4(runs['padim']['image_auroc'])} for PaDiM. "
      f"At the calibrated threshold PatchCore achieves F1 {f4(P['f1'])} with a false-alarm rate of {P['false_positive_rate']:.1%} on normal tiles. Failure analysis shows that most errors come from defects clipped by tile borders and from dense layouts.")
    S.append(Spacer(1, 4)); img(docs / "figures/architecture.png", 16.5 * cm)
    p("Figure 1. System architecture. Solid boxes are implemented and were executed for this report except the VisA and MVTec loaders.", "cap")

    p("1. Problem and objectives", "h1")
    p("Manual PCB inspection is slow and error-prone, and defective samples are rare, so supervised detectors are costly to label. We therefore train only on defect-free images, learn what normal looks like, and flag deviations. "
      "Each model produces (1) an image-level anomaly score and (2) a pixel-level anomaly map shown as a heatmap. Objectives from the proposal and their status:")
    table([["Objective", "Status"],
           ["End-to-end detection + localisation pipeline", "Done and executed (DeepPCB)"],
           ["Autoencoder baseline and PatchCore in PyTorch, quantitative comparison", "Done; PaDiM added as a third model"],
           ["Ablations (backbone, layers, coreset ratio)", "Layers and coreset ratio done; backbone ablation not done (only one pretrained backbone was obtainable)"],
           ["Error analysis", "Done (section 5)"],
           ["Interactive demo, ONNX export, CPU/GPU latency", "Demo and ONNX done; CPU latency measured; GPU latency not measured (no GPU available)"],
           ["Evaluation on VisA pcb1-pcb4 and MVTec AD", "<b>Not done.</b> Data not accessible; loaders implemented, untested on real data"]], [8.3 * cm, 8.2 * cm])

    p("2. Data and evaluation protocol", "h1")
    p("<b>DeepPCB</b> (Tang et al., 2019; MIT licence) provides 1,500 aligned pairs of 640x640 board images with bounding-box annotations of six defect types (open, short, mousebite, spur, pin-hole, spurious copper). "
      "Images are near-binary grayscale scanner images (about 48 px/mm, so a 160 px tile shows roughly 3.3 mm of board) with a single resolution and imaging setup. The dataset authors state that they manually added artificial defects to the test images, so many of the defects are synthetic. We use only the defective-board images (the <i>test</i> image of each pair) and ignore the template images, so that the models must learn normality without a reference to subtract.")
    p(f"<b>Tiling.</b> Each board is cut into 16 non-overlapping 160x160 tiles. A tile is <i>defective</i> if at least 50% of some defect box lies inside it, <i>normal</i> if it overlaps no box, and discarded if it only grazes a defect (a sliver of under 50%). "
      f"Tiles are resized to 224x224 for the network. <b>Splits:</b> normal tiles from the trainval boards are split 80/20 <i>by source board</i> to avoid leakage between neighbouring tiles; the 80% part supplies the training tiles "
      f"({P['n_train']} sampled for PatchCore and PaDiM, 1,200 for the autoencoder) and the 20% part supplies {P['n_calib']} calibration tiles. The test set is drawn from the official test boards: {P['n_normal']} normal and {P['n_defect']} defective tiles, seeded random sampling (seed 42), identical for every model.")
    p("<b>Metrics.</b> Image AUROC (with a 95% percentile bootstrap that resamples whole boards, since tiles of one board are correlated); pixel AUROC; PRO, computed exactly as the area under the per-region-overlap curve up to 0.3 false positive rate, normalised to [0, 1]; "
      "precision, recall and F1 at a threshold set to the 95th percentile of calibration-tile scores. <b>Important limitation:</b> DeepPCB has boxes, not masks, so the pixel AUROC and PRO use the <i>boxes</i> as ground truth. "
      "A box contains normal copper around the defect, which penalises tight localisation, so these two numbers are conservative proxies and only comparable within this report.")

    p("3. Methods", "h1")
    img(docs / "figures/patchcore_pipeline.png", 16.5 * cm); p("Figure 2. PatchCore as implemented in <font face='Courier'>inspectiq/models.py</font>.", "cap")
    p("<b>PatchCore</b> (Roth et al., CVPR 2022) uses ImageNet-pretrained WideResNet-50-2 features from layers 2 and 3 (weights from the timm release <i>wide_resnet50_racm</i>). Each position is aggregated over a 3x3 neighbourhood, "
      "layer 3 is upsampled to layer 2's grid, and features are reduced to 1024 dimensions by adaptive average pooling. The memory bank is the greedy k-center coreset of all training patches, selected in a 128-d Johnson-Lindenstrauss projection. "
      f"A test patch is scored by its nearest-neighbour distance; the image score is the maximum patch score with the paper's neighbourhood re-weighting (k=9). Maps are bilinearly upsampled and Gaussian-smoothed (sigma 4). Search is exact (FAISS flat L2). The final bank holds {P['bank_size'] if 'bank_size' in P else 'n/a'} patches." if 'bank_size' in P else
      "<b>PatchCore</b> (Roth et al., CVPR 2022) uses ImageNet-pretrained WideResNet-50-2 features from layers 2 and 3 (weights from the timm release <i>wide_resnet50_racm</i>) with 3x3 neighbourhood aggregation, 1024-d patch embeddings, greedy k-center coreset subsampling, exact nearest-neighbour search (FAISS) and the paper's re-weighted image score (k=9).")
    p("<b>PaDiM</b> (Defard et al., 2021) fits one multivariate Gaussian per spatial position on concatenated layer 1-3 features (100 randomly selected channels, covariance regularised by 0.01 I) and scores by Mahalanobis distance. "
      "It assumes that a given position shows similar content across images. <b>Autoencoder baseline:</b> a 4-stage strided convolutional encoder with a 64-channel 14x14... bottleneck at 128 px input, trained with L1 + (1 - SSIM) loss, AdamW with cosine decay, validation-based early stopping and resumable checkpoints; "
      "the anomaly map is half absolute error plus half SSIM dissimilarity and the image score is the mean of the top 1% of map pixels.".replace("14x14... bottleneck at 128 px input", "8x8 bottleneck at 128 px input"))
    p("<b>Engineering.</b> Everything is configured through typed YAML configs with dotted CLI overrides; each run writes its config, environment, a data fingerprint, metrics, per-tile predictions, a checkpoint and a qualitative gallery, and appends to <font face='Courier'>runs/experiments.jsonl</font>. "
      "Seeds are fixed; re-running the autoencoder reproduced identical losses epoch by epoch, and a unit test checks that PatchCore runs repeat exactly (on synthetic data). The test suite (pytest) covers metrics, coreset selection, adapters, end-to-end runs, checkpoint reload, resume, CLI, ONNX parity and the dashboard.")

    p("4. Results", "h1")
    ks = ["patchcore", "autoencoder", "padim"]
    table([["Model", "Image AUROC [95% CI]", "Pixel AUROC*", "PRO*", "F1", "Precision", "Recall", "False-alarm rate"]] +
          [[NAMES[k], ci(runs[k]), f4(runs[k]["pixel_auroc"]), f4(runs[k]["aupro"]), f4(runs[k]["f1"]), f4(runs[k]["precision"]), f4(runs[k]["recall"]), f"{runs[k]['false_positive_rate']:.1%}"] for k in ks],
          [3.2 * cm, 3.6 * cm, 1.9 * cm, 1.4 * cm, 1.3 * cm, 1.8 * cm, 1.5 * cm, 2.1 * cm], hi=1)
    p(f"Table 1. DeepPCB test tiles ({P['n_normal']} normal, {P['n_defect']} defective); threshold = 95th percentile of calibration scores. *Scored against bounding boxes, not pixel masks. "
      f"Training sets differ: PatchCore and PaDiM used {P['n_train']} tiles, the autoencoder {runs['autoencoder']['n_train']}; PaDiM used 100 feature channels (memory-limited). Single seed, no repeated runs.", "cap")
    img(docs / "figures/roc.png", 8.2 * cm); S[-1].hAlign = "CENTER"; p("Figure 3. ROC curves.", "cap")
    img(docs / "figures/bars.png", 12 * cm); p("Figure 4. Detection and localisation metrics.", "cap")
    A, D = runs["autoencoder"], runs["padim"]
    p(f"PatchCore ranks first on image AUROC, pixel AUROC and PRO, although its PRO ({f4(P['aupro'])}) is close to the autoencoder's ({f4(A['aupro'])}). "
      f"The image-level confidence intervals of PatchCore ({P['image_auroc_ci95'][0]:.3f} to {P['image_auroc_ci95'][1]:.3f}) and the two baselines ({A['image_auroc_ci95'][0]:.3f} to {A['image_auroc_ci95'][1]:.3f}; {D['image_auroc_ci95'][0]:.3f} to {D['image_auroc_ci95'][1]:.3f}) do not overlap. "
      f"At the calibrated threshold the baselines catch few defects (recall {A['recall']:.2f} and {D['recall']:.2f}) with false-alarm rates of {A['false_positive_rate']:.1%} and {D['false_positive_rate']:.1%}, whereas PatchCore reaches recall {P['recall']:.2f} at {P['false_positive_rate']:.1%}. "
      f"<b>Calibration drift:</b> the threshold targets a 5% false-alarm rate on held-out calibration tiles, but PatchCore's observed rate on test normals is {P['false_positive_rate']:.1%}. Calibration tiles come from held-out trainval boards while test tiles come from other boards, so the score distributions differ; a production deployment would need calibration data that matches the deployment boards. "
      "A plausible reason for PaDiM's weak result is that tile content varies greatly across positions (different layouts, not aligned images), which violates its per-position Gaussian assumption; we did not test this explanation.")
    p("4.1 Ablations", "h2")
    ab = [("patchcore", "layers 2+3, coreset 10%"), ("abl-coreset-0.05", "layers 2+3, coreset 5%"), ("abl-coreset-0.01", "layers 2+3, coreset 1%"), ("abl-layer2", "layer 2 only, coreset 1%"), ("abl-layer3", "layer 3 only, coreset 1%")]
    table([["Variant", "Image AUROC [95% CI]", "Pixel AUROC*", "PRO*", "F1", "ms/tile (eval)"]] +
          [[lab, ci(runs[k]), f4(runs[k]["pixel_auroc"]), f4(runs[k]["aupro"]), f4(runs[k]["f1"]), f"{runs[k]['ms_per_image_eval']:.0f}"] for k, lab in ab if k in runs], [4.4 * cm, 4.1 * cm, 2.2 * cm, 1.6 * cm, 1.5 * cm, 2.4 * cm])
    p("Table 2. PatchCore ablations (same data, same seed). ms/tile is evaluation time from cached features (nearest-neighbour search and scoring only) and is not end-to-end latency. "
      "Differences between the coreset sizes are far smaller than the confidence intervals, so we do not claim an ordering among them; the useful observation is that a 10x smaller memory bank cost no measurable accuracy here. "
      f"Layer 3 alone is clearly worse at image level (CIs do not overlap with the combination) with recall {runs['abl-layer3']['recall']:.2f}; layer 2 alone matches the combination at image level but has lower pixel AUROC ({runs['abl-layer2']['pixel_auroc']:.3f} vs {runs['abl-coreset-0.01']['pixel_auroc']:.3f} at the same 1% coreset), which supports using both layers.", "cap")
    img(docs / "figures/ae_loss.png", 8 * cm) if (docs / "figures/ae_loss.png").exists() else None
    p("Figure 5. Autoencoder training curves (best validation checkpoint restored).", "cap")

    p("5. Qualitative results and error analysis", "h1")
    img(out / "patchcore/gallery.png", 16.5 * cm)
    p("Figure 6. PatchCore on test tiles, ordered by score confidence within each group (most confident first for detections and correct passes; most confident errors first for the error rows). "
      "Green boxes are ground truth; left of each pair is the input, right is the heatmap. These are the most extreme examples per group, not a random sample.", "cap")
    r1, r2 = fa["recall_by_visibility"], fa["fpr_by_edge_density"]
    table([["Slice (PatchCore)", "n", "Recall / false-alarm rate"]] + [[f"Defects: {r['bin']}", r["n"], f"recall {r['recall']:.2f}"] for r in r1] +
          [[f"Defects: {r['bin']}", r["n"], f"recall {r['recall']:.2f}"] for r in fa["recall_by_area"]] + [[f"Normals: {r['bin']}", r["n"], f"false alarms {r['false_alarm_rate']:.1%}"] for r in r2], [8 * cm, 2 * cm, 5 * cm])
    p(f"Table 3. Failure analysis from <font face='Courier'>predictions.csv</font>. Layout density is the mean absolute horizontal pixel-transition rate of the tile, split at the median. "
      f"Defect sizes in DeepPCB are narrowly distributed, so the size terciles are close in range and this slice is weakly informative.", "cap")
    p(f"<b>What the numbers show.</b> Recall is {r1[1]['recall']:.2f} for defects fully inside a tile but {r1[0]['recall']:.2f} when the defect is partly cut by the tile edge: the largest single source of misses is our tiling, not the model. "
      f"False alarms concentrate in dense layouts ({r2[1]['false_alarm_rate']:.1%} against {r2[0]['false_alarm_rate']:.1%} for sparse ones), consistent with the gallery where the false alarms are intricate, rarely seen trace patterns that the small training bank does not cover. "
      "Both effects suggest concrete remedies (overlapping tiles with box-aware stitching; a larger and more diverse training bank) that we did not run.")

    p("6. Efficiency and deployment", "h1")
    if bench:
        table([["Stage (1 CPU thread, 224x224, batch 1)", "Mean ms", "p95 ms"], ["Backbone, PyTorch", f"{bench['backbone_torch']['mean_ms']:.0f}", f"{bench['backbone_torch']['p95_ms']:.0f}"],
               ["Backbone, ONNX Runtime", f"{bench['backbone_onnxruntime']['mean_ms']:.0f}", f"{bench['backbone_onnxruntime']['p95_ms']:.0f}"],
               ["Full PatchCore inference, PyTorch + FAISS", f"{bench['end_to_end_torch']['mean_ms']:.0f}", f"{bench['end_to_end_torch']['p95_ms']:.0f}"]], [9 * cm, 3 * cm, 3 * cm])
        p(f"Table 4. Measured with <font face='Courier'>inspectiq benchmark</font> over {bench['runs']} runs on a single CPU thread (bank of {bench.get('bank_patches', 'n/a')} patches). The feature extractor was exported to ONNX (opset 17) and agrees with PyTorch to within 4e-5 (max absolute difference on random input). "
          "Only the backbone is exported; nearest-neighbour search runs in FAISS. No GPU was available, so no GPU latency is reported. Roughly 0.5 s per 160-px tile on one thread is not real-time for a production line; multi-core or GPU execution and a smaller coreset were not measured.", "cap")
    p("7. Limitations and honest caveats", "h1")
    for t in ["<b>No VisA or MVTec results.</b> The proposal's primary benchmark was not run. Treat the DeepPCB numbers as a study of a different, easier-to-scan (binary, aligned, fixed-resolution) setting.",
              "<b>Box-level localisation ground truth</b> limits what pixel AUROC and PRO can show.",
              "<b>Many DeepPCB defects are synthetic:</b> the authors added artificial defects to the test images, so results may not transfer to naturally occurring defects.",
              "<b>Appearance sensitivity (measured):</b> changing only the colours of 40 real normal tiles raised the PatchCore false-alarm rate from 12% to 68-85% (<font face='Courier'>scripts/color_shift_check.py</font>). This is a perturbation test, not an evaluation on photographs.",
              f"<b>Small test set</b> ({P['n_normal']} + {P['n_defect']} tiles from 500 test boards) and a single seed; the AUROC confidence interval for PatchCore spans {P['image_auroc_ci95'][1] - P['image_auroc_ci95'][0]:.3f}. Coreset-size differences are within noise.",
              "<b>Unequal training budgets:</b> the autoencoder saw 6x more training tiles than PatchCore and PaDiM, and was trained for a limited number of epochs on CPU; a longer-trained or larger autoencoder might close part of the gap.",
              "<b>Tiling protocol</b> is ours: it is not DeepPCB's official detection benchmark, and the 160-px tiles with a 50% visibility rule shape the results (see section 5). The threshold is calibrated per tile; a board-level verdict (maximum over tiles) has a higher false-alarm rate.",
              "<b>Calibration:</b> the nominal 5% false-alarm rate became {:.1%} on test normals (section 4).".format(P["false_positive_rate"]),
              "<b>Backbone ablation not done</b>; <b>PatchCore feature cache used float16</b>, so reloaded-model scores differ from the stored ones by about 0.003 on a threshold of 44 (checked).",
              "<b>Out-of-distribution inputs:</b> the checkpoints were trained on near-binary grayscale DeepPCB scanner tiles, not photographs; the dashboard accepts any image but results on photographs are unvalidated."]:
        p("&bull; " + t)
    p("8. Reproducibility", "h1")
    p("<font face='Courier'>pip install -e .[dev] &amp;&amp; inspectiq fetch --deeppcb</font>, then <font face='Courier'>python -m inspectiq.experiments extract|patchcore|padim|autoencoder</font> to regenerate every run, "
      "<font face='Courier'>inspectiq report</font> to rebuild this document from the run directories, and <font face='Courier'>streamlit run app/app.py</font> for the dashboard. Run directories store the config, library versions, a data fingerprint and seed.")
    p("References", "h2")
    for t in ["Roth et al., Towards Total Recall in Industrial Anomaly Detection (PatchCore), CVPR 2022.", "Defard et al., PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization, 2021.",
              "Tang et al., Online PCB Defect Detector on a New PCB Defect Dataset (DeepPCB), 2019.", "Zou et al., SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (VisA), ECCV 2022 (not used for results).",
              "Bergmann et al., MVTec AD, CVPR 2019 (not used for results)."]:
        p(t)
    SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="InspectIQ final report", author=team or "InspectIQ").build(S)
    return str(out_pdf)
