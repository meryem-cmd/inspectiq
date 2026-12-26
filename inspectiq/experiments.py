"""Full study: PatchCore + ablations from cached features, then PaDiM and the autoencoder.

Stages are resumable so each fits in limited memory/time: extract -> patchcore -> baselines.
"""
import argparse, json, logging
from pathlib import Path
import numpy as np
import torch
from .backbone import Backbone
from .config import load_config
from .data import load_splits, batches
from .models import PatchCore, patch_embed, greedy_coreset
from .pipeline import finalize, run, seed_all

log = logging.getLogger("inspectiq")
LAYERSETS = {"l23": (2, 3), "l2": (2,), "l3": (3,)}

def extract(cfg, splits, cache):
    cache.mkdir(parents=True, exist_ok=True)
    net = Backbone(cfg.model.weights, (2, 3))
    for split, samples in splits.items():
        if all((cache / f"{split}-{k}.npy").exists() for k in LAYERSETS):
            continue
        mm, pos = {}, 0
        for x in batches(samples, cfg.data.image_size, cfg.batch_size):
            with torch.inference_mode():
                f2, f3 = net(x)
                feats = {"l23": [f2, f3], "l2": [f2], "l3": [f3]}
                for k, v in feats.items():
                    emb, grid = patch_embed(v, cfg.model.embed_dim)
                    emb = emb.reshape(len(x), -1, emb.shape[1]).numpy().astype(np.float16)
                    if k not in mm:
                        mm[k] = np.lib.format.open_memmap(cache / f"{split}-{k}.tmp", "w+", np.float16,
                                                          (len(samples), *emb.shape[1:]))
                    mm[k][pos:pos + len(x)] = emb
            pos += len(x)
        for k, a in mm.items():
            a.flush()
            (cache / f"{split}-{k}.tmp").rename(cache / f"{split}-{k}.npy")
        log.info("cached %s (%d images)", split, len(samples))

class Cached(PatchCore):
    """PatchCore scoring from cached embeddings instead of re-running the backbone."""
    def __init__(self, cfg, arrays, splits):
        super().__init__(cfg, "cpu", backbone=Backbone(cfg.model.weights, cfg.model.layers))
        self.lookup = {id(splits[k]): arrays[k] for k in ("calib", "test")}

    def _batches(self, samples):
        a = self.lookup[id(samples)]
        for i in range(0, len(a), self.cfg.batch_size):
            yield torch.from_numpy(np.array(a[i:i + self.cfg.batch_size], dtype=np.float32))

    def predict(self, x):
        side = int(round(x.shape[1] ** 0.5))
        return self.score_embeddings(x.reshape(-1, x.shape[2]), (side, side))

def patchcore(cfg, splits, cache, only=None):
    variants = {"patchcore": ("l23", 0.1), "abl-coreset-0.05": ("l23", 0.05), "abl-coreset-0.01": ("l23", 0.01),
                "abl-layer2": ("l2", 0.01), "abl-layer3": ("l3", 0.01)}
    for layer_key in LAYERSETS:
        todo = {n: r for n, (k, r) in variants.items()
                if k == layer_key and not (Path(cfg.output) / n / "metrics.json").exists() and (not only or n in only)}
        if not todo:
            continue
        arrays = {s: np.load(cache / f"{s}-{layer_key}.npy", mmap_mode="r") for s in splits}
        train = torch.from_numpy(np.array(arrays["train"], np.float32)).flatten(0, 1)
        top = max(todo.values())
        order_file = cache / f"coreset-{layer_key}-{top}.pt"
        if order_file.exists():
            order = torch.load(order_file, weights_only=True)
        else:
            order = greedy_coreset(train, top, seed=cfg.seed)
            torch.save(order, order_file)
        banks = {n: train[order[: max(1, round(len(train) * r))]].clone() for n, r in todo.items()}
        del train
        for name, ratio in todo.items():
            cfg.model.layers, cfg.model.coreset_ratio = LAYERSETS[layer_key], ratio
            model = Cached(cfg, arrays, splits)
            model.set_bank(banks[name])          # greedy order is nested: prefixes are smaller coresets
            finalize(model, cfg, splits, Path(cfg.output) / name,
                     {"layers": list(cfg.model.layers), "coreset_ratio": ratio, "bank_size": len(banks[name])})

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "patchcore", "padim", "autoencoder"])
    p.add_argument("--config", default="configs/deeppcb.yaml")
    p.add_argument("--only", nargs="*")
    p.add_argument("overrides", nargs="*")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg.seed)
    cache = Path(cfg.output) / "cache"
    if a.stage in ("extract", "patchcore"):
        splits = load_splits(cfg.data, cfg.seed)
        extract(cfg, splits, cache) if a.stage == "extract" else patchcore(cfg, splits, cache, a.only)
    else:
        cfg.model.name = a.stage
        if a.stage == "autoencoder":
            cfg.data.n_train = 1200
        run(cfg, tag=a.stage)

if __name__ == "__main__":
    main()
