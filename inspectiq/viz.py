import numpy as np
from matplotlib import colormaps
from PIL import Image

def overlay(image, amap, vmin, vmax, alpha=0.6):
    """Heatmap overlay; opacity follows the anomaly strength so normal copper stays readable."""
    base = np.array(image.convert("RGB").resize(amap.shape[::-1]), float) / 255
    t = np.clip((amap - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    heat = colormaps["inferno"](t)[..., :3]
    a = (alpha * t)[..., None]
    return Image.fromarray((255 * (base * (1 - a) + heat * a)).astype(np.uint8))
