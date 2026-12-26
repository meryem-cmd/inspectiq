# InspectIQ technical notes

## 1. Data and protocol (what was actually run)

**DeepPCB** (MIT): 1,500 aligned template/test pairs, 640×640, bounding boxes for six defect types. The images are single-channel scanner output with near two-level pixel values (measured: about 80 distinct grey levels, every pixel within 30 of black or white); the dataset README does not describe a binarisation step. At 48 px/mm, a 160 px tile covers about 3.3 mm of board. The dataset authors state that they added artificial defects to the test images by hand, because real boards had few defects, so many defects in this benchmark are synthetic. We use only the `*_test.jpg` image of each pair and never the template, so models must learn normality without a reference to subtract.

* Each board is cut into 16 non-overlapping 160×160 tiles (resized to 224×224 for the network).
* Tile is **defective** if ≥ 50% of some defect box lies inside; **normal** if it touches no box; tiles that only graze a box (< 50%) are discarded.
* Normal tiles of the official *trainval* boards are split 80/20 **by source board** (no neighbouring-tile leakage): 80% → training pool, 20% → calibration pool. Test tiles come from the official *test* boards. Seeded random subsampling (seed 42): 200 train (1,200 for the autoencoder), 100 calibration, 150 + 150 test, identical for every model.
* Threshold: the 95th percentile of calibration-tile scores.

Localisation ground truth is the defect **box** rasterised to a mask. Pixel AUROC and PRO therefore under-reward tight maps; use them for relative comparison only.

## 2. Algorithms

**PatchCore** (`models.py: patch_embed, greedy_coreset, PatchCore`)
1. WideResNet-50-2 (own implementation in `backbone.py`, strict-loaded from the timm `wide_resnet50_racm` checkpoint), layers 2 and 3.
2. Per layer: 3×3 average pooling (local neighbourhood), layer 3 bilinearly resized to layer 2's grid, channel dimension reduced with adaptive average pooling to 1024 per layer then to 1024 overall.
3. Greedy k-center coreset in a 128-d Gaussian random projection. The greedy order is *nested*, so a smaller coreset is a prefix of a larger one; the experiment runner exploits this for the coreset ablation.
4. Scoring: exact nearest-neighbour distance (FAISS `IndexFlatL2`, torch fallback). Image score = max patch distance multiplied by the paper's re-weighting `1 - softmax(d(m_test, m*_neighbours))[m*]` with 9 neighbours. Map = bilinear upsampling + Gaussian σ=4.

**PaDiM**: per-position mean and covariance over concatenated layer 1–3 features (100 random channels, +0.01·I regularisation), streaming accumulation in float64, Mahalanobis distance; image score = max of the map.

**Autoencoder**: 4 strided conv blocks to a 64×8×8 bottleneck at 128 px, symmetric transposed-conv decoder, loss `L1 + (1 − SSIM)`, AdamW + cosine schedule, validation early stopping, `last.pt` for exact resume, `best_weights.pt` for the best epoch. Score map = 0.5·|error| + 0.5·(1 − SSIM); image score = mean of the top 1% pixels.

## 3. Metrics (`metrics.py`)

* Image AUROC with a 95% percentile bootstrap that resamples **source boards** (tiles of one board are correlated).
* Pixel AUROC over all pixels.
* **PRO**: exact area under the per-region overlap vs. false-positive-rate curve to FPR 0.3, normalised to [0, 1], computed with tie-safe operating points. Unit tests check that a perfect map gives 1, chance gives ≈ 0.15 (= max_fpr/2), and that small regions are weighted equally to large ones.
* Precision / recall / F1 / false-alarm rate at the calibrated threshold.

## 4. Experiment tracking and reproducibility

Each run directory holds `metrics.json`, `run.json` (config, seed, Python/torch versions, platform, thread count, **data fingerprint**), `predictions.csv` (every test tile), `gallery.png`, `model.pt` (config + state + threshold + heat-map range), and appends a line to `runs/experiments.jsonl`. Seeds are fixed; the autoencoder reproduced identical per-epoch losses on a re-run.

`experiments.py` runs in stages (`extract → patchcore → padim → autoencoder`) because the study was executed on 1 CPU core / 3 GB RAM with a 5-minute limit per command. Backbone features for the three layer sets are cached once as float16 memmaps (`runs/cache`, regenerable; not shipped).

## 5. Verification performed during development

* 17 pytest tests, including end-to-end runs of all three models on synthetic VisA-layout data (**software testing only; synthetic data is never used for reported results**), checkpoint reload equivalence, autoencoder resume, CLI error codes, ONNX parity and a dashboard smoke test on the real checkpoints.
* Reloading each real checkpoint reproduces its stored scores (PaDiM 7e-6, autoencoder 4e-7, PatchCore 3e-3 due to the float16 feature cache).
* Bugs found and fixed while building: PaDiM out-of-memory on a 3,136-position grid (now in-place accumulation, 100 channels); an ONNX parity check that wrongly reported error 47 because `torch.onnx.export` left the wrapper in train mode (the exported graph itself was correct); a wrong chance-level assumption in a PRO unit test (the metric was right).

## 6. Extending

* **New dataset**: add `_name(cfg, rng)` in `data.py` returning `(train_normals, calib_normals, test)` lists of `Sample` and register it in `load_splits`.
* **New model**: subclass `Detector` (`fit`, `predict`, `state`, `load_state`) and add it to `REGISTRY`; the pipeline, metrics, tracking, CLI and dashboard then work unchanged.
* **Config**: every field in `config.py` is overridable as `section.field=value`.

## 7. Appearance-sensitivity check (measured, `scripts/color_shift_check.py`)

Threshold 44.0, 40 real normal test tiles with identical layouts: original colours median score 35.4 and 12% flagged defective; bright→green / dark→copper 46.3 and 68%; bright→copper / dark→green 45.4 and 85%. Same real board at 640 px and at 1280 px: 12% vs 11% of tiles flagged. This shows that the model treats unfamiliar appearance as anomalous; it is not an evaluation on real photographs, which would need VisA or the user's own board images.

## 8. Not done (honest list)

VisA / MVTec runs; backbone ablation; GPU latency; multiple seeds; PatchCore on overlapping tiles with box-aware stitching (the failure analysis suggests this would help); a larger or longer-trained autoencoder.
