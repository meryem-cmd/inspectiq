# InspectIQ

Unsupervised PCB defect detection and localisation: **PatchCore**, **PaDiM** and a **convolutional autoencoder** baseline in PyTorch, with a shared evaluation protocol, experiment tracking, ONNX export, a CLI and a Streamlit dashboard.

![dashboard](docs/dashboard.png)

> **Read this first: what was and was not evaluated.**
> The project proposal named **VisA (pcb1–pcb4)** and MVTec AD. They could not be downloaded where the experiments were run, so **there are no VisA or MVTec results here**. All numbers below are on **DeepPCB** (a different dataset) with a tile-based protocol described in [docs/TECHNICAL.md](docs/TECHNICAL.md). They are not comparable with published VisA/MVTec figures. The VisA and MVTec loaders and configs exist (`configs/visa_pcb*.yaml`, `configs/mvtec.yaml`) and are unit-tested against a *synthetic* directory with VisA's layout, but have **never been run on real VisA data**.

## Quick start

```bash
pip install -e ".[dev]"        # Python >= 3.10; CPU PyTorch is enough
inspectiq fetch --deeppcb       # ImageNet WideResNet-50 weights (timm release) + DeepPCB, ~365 MB
python -m pytest -q             # 17 tests (16 if the weights are not fetched yet)
streamlit run app/app.py        # dashboard on http://localhost:8501
```

Trained checkpoints for PatchCore and the autoencoder are in `runs/`, so the dashboard works right after `inspectiq fetch` without retraining. The PaDiM checkpoint (121 MB) is not in git; its metrics are. Recreate it with `python -m inspectiq.experiments padim` (about 3 minutes on a CPU). The checkpoints store the learned state only; the backbone is loaded from `weights/wide_resnet50.pth`.

```bash
inspectiq predict runs/patchcore/model.pt app/samples/deeppcb_defect_1.png --out predictions
inspectiq train --model patchcore model.coreset_ratio=0.05 --tag my-run      # dotted config overrides
inspectiq runs                                                              # table of tracked experiments
inspectiq export && inspectiq benchmark                                     # ONNX + CPU latency
inspectiq report                                                            # rebuild docs/InspectIQ_Report.pdf from runs/
```

Reproduce every run: `make experiments` (stages are resumable; about 25 CPU-minutes on one core, 3 GB RAM). For VisA, download it from the VisA authors, place it at `data/VisA` (with `split_csv/1cls.csv`), and run `inspectiq train --config configs/visa_pcb1.yaml`.

## Results (DeepPCB test tiles, 150 normal + 150 defective, single seed)

| Model | Image AUROC (95% CI) | Pixel AUROC* | PRO* | F1 | Recall | False-alarm rate |
|---|---|---|---|---|---|---|
| PatchCore, 10% coreset | 0.914 (0.883–0.946) | 0.910 | 0.688 | 0.844 | 0.83 | 13.3% |
| Conv. autoencoder (baseline) | 0.771 (0.714–0.827) | 0.886 | 0.677 | 0.278 | 0.18 | 11.3% |
| PaDiM | 0.744 (0.685–0.800) | 0.855 | 0.565 | 0.259 | 0.16 | 7.3% |

\*Pixel AUROC and PRO are scored against defect **bounding boxes** (DeepPCB has no pixel masks), so they are conservative proxies, comparable only within this table. Threshold = 95th percentile of calibration-tile scores; PatchCore's observed false-alarm rate on test (13.3%) is above that 5% target because calibration and test tiles come from different boards. The autoencoder trained on 1,200 tiles, the others on 200. PaDiM used 100 channels (memory limit).

Ablations (same data and seed):

| Model | Image AUROC (95% CI) | Pixel AUROC* | PRO* | F1 | Recall | False-alarm rate |
|---|---|---|---|---|---|---|
| PatchCore layers 2+3, 10% | 0.914 (0.883–0.946) | 0.910 | 0.688 | 0.844 | 0.83 | 13.3% |
| layers 2+3, 5% | 0.912 (0.881–0.944) | 0.910 | 0.696 | 0.836 | 0.81 | 13.3% |
| layers 2+3, 1% | 0.910 (0.877–0.943) | 0.908 | 0.697 | 0.849 | 0.86 | 16.7% |
| layer 2 only, 1% | 0.913 (0.881–0.944) | 0.876 | 0.679 | 0.838 | 0.83 | 14.7% |
| layer 3 only, 1% | 0.816 (0.769–0.862) | 0.891 | 0.643 | 0.565 | 0.43 | 10.0% |

Coreset differences are within the confidence intervals; a 10× smaller memory bank cost no measurable accuracy here. Layer 3 alone is clearly worse.

Failure analysis of PatchCore (`inspectiq/analysis.py`): recall is 0.91 for defects fully inside a tile but 0.62 for defects cut by the tile border; the false-alarm rate is 4.0% on sparse layouts and 22.7% on dense ones.

CPU latency (1 thread, 224×224, batch 1, measured by `inspectiq benchmark`; no GPU was available, so no GPU numbers):

| Stage | Mean |
|---|---|
| Backbone, PyTorch | 265 ms |
| Backbone, ONNX Runtime | 219 ms |
| Full PatchCore inference (PyTorch + FAISS) | 679 ms |

The ONNX feature extractor matches PyTorch to 3.4e-5 (max abs difference).

## Repository layout

```
inspectiq/           config.py  data.py  backbone.py  models.py  metrics.py  pipeline.py
                     experiments.py  analysis.py  export.py  report.py  viz.py  cli.py  synthetic.py
app/app.py           Streamlit dashboard (+ app/samples: 12 real test tiles and 1 full board)
configs/             deeppcb.yaml (executed)  visa_pcb1-4.yaml, mvtec.yaml (not executed)
tests/               17 tests: metrics, coreset, adapters, end-to-end per model, reload, resume, CLI, ONNX, dashboard
runs/                results of the executed experiments (metrics, predictions, galleries, checkpoints)
docs/                InspectIQ_Report.pdf  TECHNICAL.md  figures/  dashboard.png
```

## Dataset caveats

* DeepPCB images are near two-level grayscale scanner images at about 48 px/mm; a 160 px tile covers roughly 3.3 mm of board, which is why tiles look like abstract shapes.
* The dataset authors state that they added artificial defects to the test images by hand, so many defects here are synthetic.
* Sensitivity check on real tiles (`scripts/color_shift_check.py`): changing only the colours of 40 normal tiles raised PatchCore's false-alarm rate from 12% to 68–85%. This is a perturbation test, not an evaluation on photographs. A 2× pixel-density change did not change the flagged fraction on one board (12% vs 11%).
* Unsupervised methods learn one board design in one imaging setup. To inspect a different board you fit a new model on normal images of that board.

## Known limitations

* No VisA/MVTec evaluation (see top). No backbone ablation; no GPU latency; single seed; small test set.
* The DeepPCB tile protocol is ours, not the dataset's official benchmark.
* Checkpoints reference the pretrained-weights file instead of embedding it.
* Models were trained on DeepPCB tiles (near two-level grayscale scanner images, not photographs); the dashboard will score any image but results on photographs are unvalidated.
* PatchCore evaluation used float16-cached features; reloading the checkpoint changes scores by about 0.003 (threshold is 44).
* Ablation runs keep metrics and galleries but not checkpoints (the 5% and 1% banks are prefixes of the 10% bank's greedy order and can be regenerated with `python -m inspectiq.experiments patchcore`).

* The `Dockerfile` and the GitHub Actions workflow are provided but have not been run.
* Next step: evaluate on VisA pcb1–pcb4 (real RGB photographs) and add a photo mode with fit-on-your-own-board.
