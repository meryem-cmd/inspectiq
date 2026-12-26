"""ONNX export of the PatchCore feature extractor, numerical parity check and latency benchmark."""
import json, time
from pathlib import Path
import numpy as np
import torch
from .backbone import Backbone
from .pipeline import Inspector

class Extractor(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x):
        return self.net(x)

def export_onnx(weights, out, size=224, layers=(2, 3)):
    net = Backbone(weights, layers)
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, size, size)
    wrapper = Extractor(net).eval()
    torch.onnx.export(wrapper, x, str(out), input_names=["image"], output_names=[f"layer{i}" for i in layers],
                      dynamic_axes={"image": {0: "batch"}}, opset_version=17, dynamo=False)
    net.eval()                      # export restores the wrapper's previous mode; keep inference mode
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ref = net(x)
    got = sess.run(None, {"image": x.numpy()})
    err = max(float(np.abs(r.numpy() - g).max()) for r, g in zip(ref, got))
    return {"path": str(out), "max_abs_error": err, "size_mb": out.stat().st_size / 1e6}

def _time(fn, n, warm=3):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append(1000 * (time.perf_counter() - s))
    return {"mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95)), "std_ms": float(np.std(t))}

def benchmark(checkpoint, onnx_path, n=20):
    import onnxruntime as ort
    insp = Inspector(checkpoint, device="cpu")
    size = insp.cfg.data.image_size
    x = torch.randn(1, 3, size, size)
    net = insp.model.net
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    xn = x.numpy()
    res = {"device": "cpu", "threads": torch.get_num_threads(), "image_size": size, "runs": n,
           "backbone_torch": _time(lambda: net(x), n), "backbone_onnxruntime": _time(lambda: sess.run(None, {"image": xn}), n),
           "end_to_end_torch": _time(lambda: insp.model.predict(x), n)}
    if hasattr(insp.model, "bank"):
        res["bank_patches"] = int(len(insp.model.bank))
    return res

def save(res, path):
    Path(path).write_text(json.dumps(res, indent=2))
