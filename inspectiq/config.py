"""Typed configuration: defaults < YAML file < dotted CLI overrides."""
from dataclasses import dataclass, field, asdict, fields, is_dataclass
import yaml

@dataclass
class Data:
    name: str = "deeppcb"          # deeppcb | visa | mvtec
    root: str = "data/DeepPCB"
    category: str = "pcb1"         # VisA / MVTec only
    image_size: int = 224
    tile: int = 160                # DeepPCB tile edge in source pixels
    n_train: int = 200             # 0 = use everything
    n_calib: int = 100
    n_test_per_class: int = 150    # 0 = use everything

@dataclass
class Model:
    name: str = "patchcore"        # patchcore | padim | autoencoder
    weights: str = "weights/wide_resnet50.pth"
    layers: tuple = (2, 3)
    embed_dim: int = 1024
    coreset_ratio: float = 0.1
    reweight_k: int = 9
    sigma: float = 4.0
    padim_dim: int = 100
    ae_size: int = 128
    ae_epochs: int = 15
    ae_lr: float = 1e-3
    ae_patience: int = 4

@dataclass
class Config:
    data: Data = field(default_factory=Data)
    model: Model = field(default_factory=Model)
    seed: int = 42
    batch_size: int = 8
    device: str = "auto"
    threshold_quantile: float = 0.95
    output: str = "runs"

    def to_dict(self):
        return asdict(self)

def _apply(obj, updates):
    known = {f.name for f in fields(obj)}
    for k, v in updates.items():
        if k not in known:
            raise ValueError(f"Unknown config key '{k}' in {type(obj).__name__}")
        cur = getattr(obj, k)
        if is_dataclass(cur):
            _apply(cur, v)
        else:
            setattr(obj, k, tuple(v) if isinstance(cur, tuple) else v)

def load_config(path=None, overrides=()):
    cfg = Config()
    if path:
        with open(path) as f:
            _apply(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must be key=value, got '{item}'")
        tree = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            tree = {part: tree}
        _apply(cfg, tree)
    return cfg
