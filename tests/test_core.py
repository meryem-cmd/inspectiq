import json
import numpy as np, pytest, torch
from PIL import Image
from inspectiq.config import load_config
from inspectiq.metrics import aupro, evaluate, bootstrap_ci
from inspectiq.models import greedy_coreset, patch_embed, ssim_map
from inspectiq.data import load_splits, to_tensor
from inspectiq.pipeline import run, Inspector
from inspectiq.backbone import Backbone

def test_config_overrides_and_errors():
    c = load_config(None, ["model.coreset_ratio=0.05", "model.layers=[2]", "seed=7"])
    assert c.model.coreset_ratio == 0.05 and c.model.layers == (2,) and c.seed == 7
    with pytest.raises(ValueError): load_config(None, ["model.nope=1"])
    with pytest.raises(ValueError): load_config(None, ["badoverride"])

def test_aupro_perfect_and_random():
    m = np.zeros((4, 32, 32), bool); m[:, 8:16, 8:16] = True
    perfect = m.astype(float)
    assert aupro(m, perfect) == pytest.approx(1.0, abs=1e-6)
    rnd = np.random.default_rng(0).random(m.shape)
    assert aupro(m, rnd) == pytest.approx(0.15, abs=0.04)   # chance: PRO = FPR, so area / max_fpr = max_fpr / 2

def test_aupro_weights_regions_equally():
    m = np.zeros((1, 40, 40), bool); m[0, 2:4, 2:4] = True; m[0, 20:36, 20:36] = True   # tiny + large region
    s = np.zeros(m.shape); s[0, 20:36, 20:36] = 1.0      # only the large region is found
    assert aupro(m, s) < 0.6                              # PRO punishes missing the small one (pixel AUROC would not)

def test_evaluate_fields():
    y = [0, 0, 1, 1]; s = [0.1, 0.2, 0.8, 0.9]
    masks = np.zeros((4, 8, 8), bool); masks[2:, 2:4, 2:4] = True
    maps = masks.astype(float) + 0.01 * np.random.default_rng(0).random(masks.shape)
    r = evaluate(y, s, masks, maps, 0.5)
    assert r["image_auroc"] == 1 and r["f1"] == 1 and r["false_positive_rate"] == 0
    lo, hi = bootstrap_ci(np.array(y), np.array(s), n=50); assert lo <= hi

def test_coreset_is_covering_and_deterministic():
    g = torch.Generator().manual_seed(0)
    x = torch.cat([torch.randn(300, 16, generator=g) + c for c in (0, 20, 40)])
    a = greedy_coreset(x, 0.02, seed=1); b = greedy_coreset(x, 0.02, seed=1)
    assert torch.equal(a, b) and len(a) == 18
    assert {int(i) // 300 for i in a[:3]} == {0, 1, 2}     # first picks reach every cluster
    assert len(greedy_coreset(x, 1.0)) == len(x)
    assert torch.equal(a[:9], greedy_coreset(x, 0.01, seed=1))   # nested prefixes (used by the ablations)

def test_patch_embed_shapes():
    f2, f3 = torch.randn(2, 8, 16, 16), torch.randn(2, 16, 8, 8)
    e, grid = patch_embed([f2, f3], 32)
    assert tuple(grid) == (16, 16) and e.shape == (2 * 256, 32)

def test_ssim_identity():
    x = torch.rand(1, 3, 32, 32)
    assert float(ssim_map(x, x).min()) > 0.999

def test_backbone_outputs_and_missing_weights(tmp_path):
    net = Backbone(None, (2, 3)); f2, f3 = net(torch.randn(1, 3, 64, 64))
    assert f2.shape == (1, 512, 8, 8) and f3.shape == (1, 1024, 4, 4)
    with pytest.raises(FileNotFoundError): Backbone(str(tmp_path / "x.pth"))

def test_visa_adapter_splits(cfg):
    sp = load_splits(cfg.data)
    assert all(s.label == 0 for s in sp["train"] + sp["calib"]) and len(sp["calib"]) >= 1
    assert {s.label for s in sp["test"]} == {0, 1}
    assert not {s.path for s in sp["train"]} & {s.path for s in sp["calib"]}
    anomalous = [s for s in sp["test"] if s.label][0]
    assert anomalous.mask(64).any()
    with pytest.raises(FileNotFoundError): load_splits(load_config(None, ["data.root=/nonexistent"]).data)

@pytest.mark.parametrize("model", ["patchcore", "padim", "autoencoder"])
def test_end_to_end_and_inference_roundtrip(cfg, model):
    cfg.model.name = model
    res = run(cfg, tag=model)
    run_dir = f"{cfg.output}/{model}"
    assert 0 <= res["image_auroc"] <= 1 and 0 <= res["aupro"] <= 1
    for f in ("model.pt", "metrics.json", "run.json", "predictions.csv", "gallery.png"):
        assert (__import__("pathlib").Path(run_dir) / f).exists(), f
    torch.manual_seed(cfg.seed)      # checkpoints reference the backbone weights file; recreate the same random one
    insp = Inspector(f"{run_dir}/model.pt", "cpu", backbone=Backbone(None, (2, 3)))
    out = insp(Image.open(load_splits(cfg.data)["test"][0].path).convert("RGB"))
    assert out["map"].shape == (64, 64) and np.isfinite(out["score"])
    # reload must reproduce the stored predictions
    first = next(l for l in open(f"{run_dir}/predictions.csv").read().splitlines()[1:])
    assert float(first.split(",")[-2]) == pytest.approx(out["score"], rel=1e-3, abs=1e-4)

def test_reproducible(cfg):
    cfg.model.name = "patchcore"
    a = run(cfg, "a")["image_auroc"]; b = run(cfg, "b")["image_auroc"]
    assert a == b

def test_autoencoder_resume(cfg):
    from inspectiq.models import Autoencoder
    from pathlib import Path
    sp = load_splits(cfg.data); ck = Path(cfg.output) / "best.pt"
    cfg.model.ae_epochs = 1; m = Autoencoder(cfg, "cpu"); m.fit(sp["train"], checkpoint=ck)
    cfg.model.ae_epochs = 2; m2 = Autoencoder(cfg, "cpu"); m2.fit(sp["train"], checkpoint=ck)
    assert [h["epoch"] for h in m2.history] == [1, 2]

def test_cli_train_predict_runs(cfg, capsys, visa_root):
    from inspectiq import cli
    base = [f"data.root={visa_root}", "data.name=visa", "data.image_size=64", "data.n_train=0", "data.n_calib=0",
            "data.n_test_per_class=0", "model.weights=", "batch_size=4", "device=cpu", f"output={cfg.output}"]
    assert cli.main(["train", "--tag", "cli", *base]) == 0
    img = load_splits(cfg.data)["test"][0].path
    assert cli.main(["predict", f"{cfg.output}/cli/model.pt", img, "--out", f"{cfg.output}/p", "--device", "cpu"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["verdict"] in ("NORMAL", "DEFECTIVE")
    assert cli.main(["train", "data.root=/nope"]) == 1
    assert cli.main(["runs", "--output", cfg.output]) == 0

def test_onnx_parity(tmp_path):
    pytest.importorskip("onnx"); pytest.importorskip("onnxruntime")
    import inspectiq.export as ex
    orig = ex.Backbone
    ex.Backbone = lambda w, l: orig(None, l)          # random weights are enough to test numerical parity
    try:
        r = ex.export_onnx("unused", tmp_path / "b.onnx", size=64)
    finally:
        ex.Backbone = orig
    assert r["max_abs_error"] < 1e-3
