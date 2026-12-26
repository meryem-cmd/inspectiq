"""WideResNet-50-2 up to layer3 (parameter names match torchvision / timm checkpoints)."""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

class Bottleneck(nn.Module):
    def __init__(self, cin, planes, stride=1):
        super().__init__()
        width, cout = planes * 2, planes * 4
        self.conv1, self.bn1 = nn.Conv2d(cin, width, 1, bias=False), nn.BatchNorm2d(width)
        self.conv2, self.bn2 = nn.Conv2d(width, width, 3, stride, 1, bias=False), nn.BatchNorm2d(width)
        self.conv3, self.bn3 = nn.Conv2d(width, cout, 1, bias=False), nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))

def _stage(cin, planes, n, stride):
    return nn.Sequential(Bottleneck(cin, planes, stride), *[Bottleneck(planes * 4, planes) for _ in range(n - 1)])

class Backbone(nn.Module):
    def __init__(self, weights=None, layers=(2, 3)):
        super().__init__()
        self.layers = tuple(layers)
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64)
        self.layer1, self.layer2, self.layer3 = _stage(64, 64, 3, 1), _stage(256, 128, 4, 2), _stage(512, 256, 6, 2)
        if weights:
            if not Path(weights).exists():
                raise FileNotFoundError(f"Pretrained weights missing: {weights}. Run scripts: python -m inspectiq.cli fetch")
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state = {k: v for k, v in state.items() if not k.startswith(("layer4", "fc"))}
            self.load_state_dict(state, strict=True)
        self.eval().requires_grad_(False)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        out = {}
        x = self.layer1(x); out[1] = x
        x = self.layer2(x); out[2] = x
        x = self.layer3(x); out[3] = x
        return tuple(out[i] for i in self.layers)
