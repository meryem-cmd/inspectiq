"""PatchCore (Roth et al., 2022), PaDiM (Defard et al., 2021) and a convolutional autoencoder baseline."""
import logging, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
try:
    import faiss
except ImportError:          # exact torch search is used instead
    faiss = None
from .backbone import Backbone
from .data import batches

log = logging.getLogger(__name__)

def upsample(maps, size, sigma):
    m = F.interpolate(maps[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    return np.stack([gaussian_filter(a, sigma) for a in m]) if sigma > 0 else m

class Detector:
    normalize = True
    def __init__(self, cfg, device):
        self.cfg, self.m, self.size, self.device = cfg, cfg.model, cfg.data.image_size, device
    def _batches(self, samples):
        for b in batches(samples, self.size, self.cfg.batch_size, self.normalize):
            yield b.to(self.device)
    def predict(self, x):
        """x: preprocessed NCHW batch -> (image scores [N], anomaly maps [N,H,W])."""
        raise NotImplementedError

# ---------------------------------------------------------------- PatchCore
def patch_embed(feats, dim):
    """3x3 neighbourhood aggregation per layer, align to the finest grid, pool channels to `dim`."""
    grid = feats[0].shape[-2:]
    out = []
    for f in feats:
        f = F.avg_pool2d(f, 3, 1, 1)
        if f.shape[-2:] != grid:
            f = F.interpolate(f, grid, mode="bilinear", align_corners=False)
        n, c, h, w = f.shape
        out.append(F.adaptive_avg_pool1d(f.permute(0, 2, 3, 1).reshape(n * h * w, c), dim))
    x = F.adaptive_avg_pool1d(torch.stack(out, 1).flatten(1), dim)
    return x, grid

def greedy_coreset(x, ratio, proj_dim=128, seed=0):
    """Greedy k-center selection in a Johnson-Lindenstrauss random projection; returns indices."""
    n = len(x)
    k = max(1, int(round(n * ratio)))
    if k >= n:
        return torch.arange(n, device=x.device)
    g = torch.Generator().manual_seed(seed)
    if x.shape[1] > proj_dim:
        x = x @ (torch.randn(x.shape[1], proj_dim, generator=g) / proj_dim ** 0.5).to(x.device)
    sq = (x * x).sum(1)
    idx = torch.empty(k, dtype=torch.long, device=x.device)
    cur = int(torch.randint(n, (1,), generator=g))
    mind = torch.full((n,), float("inf"), device=x.device)
    for i in range(k):
        idx[i] = cur
        mind = torch.minimum(mind, torch.addmv(sq + sq[cur], x, x[cur], alpha=-2))
        mind[cur] = -1
        cur = int(mind.argmax())
    return idx

class PatchCore(Detector):
    def __init__(self, cfg, device, backbone=None):
        super().__init__(cfg, device)
        self.net = (backbone or Backbone(self.m.weights, self.m.layers)).to(device)
        self.bank = None

    @torch.inference_mode()
    def embed(self, x):
        return patch_embed(self.net(x), self.m.embed_dim)

    def fit(self, train, cache=None):
        feats = cache if cache is not None else torch.cat([self.embed(b)[0] for b in self._batches(train)])
        t = time.time()
        idx = greedy_coreset(feats, self.m.coreset_ratio, seed=self.cfg.seed)
        self.set_bank(feats[idx].clone())
        log.info("coreset %d -> %d patches in %.0fs", len(feats), len(idx), time.time() - t)
        return feats

    def set_bank(self, bank):
        self.bank = bank
        self.index = None
        if faiss is not None:
            self.index = faiss.IndexFlatL2(bank.shape[1])
            self.index.add(bank.cpu().numpy())

    def knn(self, q, k):
        k = min(k, len(self.bank))
        if self.index is not None:
            d, i = self.index.search(q.cpu().numpy(), k)
            return torch.from_numpy(np.sqrt(np.maximum(d, 0))).to(q.device), torch.from_numpy(i).to(q.device)
        return torch.cdist(q, self.bank).topk(k, largest=False)

    def score_embeddings(self, emb, grid):
        d, nn_idx = self.knn(emb, 1)
        h, w = grid
        d, nn_idx = d[:, 0].reshape(-1, h * w), nn_idx[:, 0].reshape(-1, h * w)
        emb = emb.reshape(len(d), h * w, -1)
        scores = []
        for i in range(len(d)):      # image score with the paper's neighbourhood re-weighting (eq. 7)
            p = int(d[i].argmax())
            m_star = self.bank[nn_idx[i, p]][None]
            _, near = self.knn(m_star, self.m.reweight_k)
            dist = torch.cdist(emb[i, p][None], self.bank[near[0]])[0]
            star = int((near[0] == nn_idx[i, p]).nonzero()[0]) if (near[0] == nn_idx[i, p]).any() else 0
            weight = 1 - torch.softmax(dist, 0)[star] if len(dist) > 1 else 1.0
            scores.append(float(weight * d[i, p]))
        return np.array(scores), upsample(d.reshape(-1, h, w), self.size, self.m.sigma)

    def predict(self, x):
        return self.score_embeddings(*self.embed(x))

    def state(self):
        return {"bank": self.bank.cpu()}

    def load_state(self, s):
        self.set_bank(s["bank"].to(self.device))

# ---------------------------------------------------------------- PaDiM
class PaDiM(Detector):
    """Per-position Gaussian. Assumes roughly aligned images."""
    def __init__(self, cfg, device, backbone=None):
        super().__init__(cfg, device)
        self.net = (backbone or Backbone(self.m.weights, (1, 2, 3))).to(device)
        self.net.layers = (1, 2, 3)

    @torch.inference_mode()
    def _features(self, x):
        feats = self.net(x)
        grid = feats[0].shape[-2:]
        f = torch.cat([F.interpolate(v, grid, mode="nearest") for v in feats], 1)
        return f[:, self.dims]

    def fit(self, train):
        g = torch.Generator().manual_seed(self.cfg.seed)
        self.dims = torch.randperm(1792, generator=g)[: self.m.padim_dim]
        n, total, outer = 0, None, None
        for b in self._batches(train):              # streaming, in-place mean/covariance
            f = self._features(b).flatten(2).permute(2, 0, 1).double().contiguous()   # P,N,D
            if outer is None:
                total = f.new_zeros(f.shape[0], f.shape[2])
                outer = f.new_zeros(f.shape[0], f.shape[2], f.shape[2])
            n += f.shape[1]
            total += f.sum(1)
            outer.baddbmm_(f.transpose(1, 2), f)
        total /= n
        outer.baddbmm_(total[:, :, None], total[:, None, :], alpha=-n)
        outer /= max(1, n - 1)
        outer.diagonal(dim1=-2, dim2=-1).add_(0.01)
        self.mean = total.float()
        self.precision = torch.cat([torch.linalg.inv(c).float() for c in outer.split(256)])

    def predict(self, x):
        f = self._features(x)
        n, d, h, w = f.shape
        delta = f.flatten(2).permute(2, 0, 1) - self.mean[:, None]      # P,N,D
        maha = ((delta @ self.precision) * delta).sum(-1).clamp_min(0).sqrt().T.reshape(n, h, w)
        maps = upsample(maha, self.size, self.m.sigma)
        return maps.reshape(n, -1).max(1), maps

    def state(self):
        return {"dims": self.dims, "mean": self.mean.cpu(), "precision": self.precision.cpu()}

    def load_state(self, s):
        self.dims, self.mean, self.precision = (s[k].to(self.device) for k in ("dims", "mean", "precision"))

# ---------------------------------------------------------------- Autoencoder
def ssim_map(a, b, w=11):
    pool = lambda t: F.avg_pool2d(t, w, 1, w // 2, count_include_pad=False)
    ma, mb = pool(a), pool(b)
    va, vb, cov = pool(a * a) - ma ** 2, pool(b * b) - mb ** 2, pool(a * b) - ma * mb
    return ((2 * ma * mb + 1e-4) * (2 * cov + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (va + vb + 9e-4))

class AENet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o, t=False):
            conv = nn.ConvTranspose2d(i, o, 4, 2, 1) if t else nn.Conv2d(i, o, 4, 2, 1)
            return nn.Sequential(conv, nn.BatchNorm2d(o), nn.LeakyReLU(0.2))
        self.encoder = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128), nn.Conv2d(128, 64, 1))
        self.decoder = nn.Sequential(nn.Conv2d(64, 128, 1), block(128, 128, True), block(128, 64, True),
                                     block(64, 32, True), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
    def forward(self, x):
        return self.decoder(self.encoder(x))

class Autoencoder(Detector):
    normalize = False
    def __init__(self, cfg, device, backbone=None):
        super().__init__(cfg, device)
        self.size = cfg.data.image_size
        self.net = AENet().to(device)
        self.history = []

    def _small(self, x):
        return F.interpolate(x, (self.m.ae_size,) * 2, mode="bilinear", align_corners=False)

    def _loss(self, x):
        y = self.net(x)
        return (y - x).abs().mean() + (1 - ssim_map(x, y)).mean()

    def fit(self, train, checkpoint=None):
        data = torch.cat([self._small(b) for b in self._batches(train)])
        n_val = max(1, len(data) // 10)
        val, data = data[:n_val], data[n_val:]
        opt = torch.optim.AdamW(self.net.parameters(), self.m.ae_lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.m.ae_epochs)
        best, wait, best_state = float("inf"), 0, None
        start, last = 0, checkpoint.with_name("last.pt") if checkpoint else None
        if last and last.exists():                 # resume an interrupted run
            ck = torch.load(last, weights_only=True)
            self.net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            start, best, wait, best_state, self.history = (ck[k] for k in ("epoch", "best", "wait", "best_state", "history"))
            log.info("resuming after epoch %d", start)
        for epoch in range(start, self.m.ae_epochs):
            if wait >= self.m.ae_patience:
                break
            self.net.train()
            losses = []
            for i in torch.randperm(len(data)).split(16):
                if len(i) < 2:
                    continue
                loss = self._loss(data[i])
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            sched.step()
            self.net.eval()
            with torch.inference_mode():
                v = self._loss(val).item()
            self.history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": v})
            log.info("epoch %d train %.4f val %.4f", epoch + 1, self.history[-1]["train_loss"], v)
            if v < best:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
                if checkpoint:
                    torch.save(best_state, checkpoint)
            else:
                wait += 1
            if last:
                torch.save({"net": self.net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "epoch": epoch + 1, "best": best, "wait": wait, "best_state": best_state,
                            "history": self.history}, last)
        if best_state is None:
            raise RuntimeError("Autoencoder training diverged: no finite validation loss")
        self.net.load_state_dict(best_state)

    @torch.inference_mode()
    def predict(self, x):
        self.net.eval()
        s = self._small(x)
        y = self.net(s)
        err = 0.5 * (y - s).abs().mean(1) + 0.5 * (1 - ssim_map(s, y).mean(1))
        maps = upsample(err, self.size, self.m.sigma)
        flat = np.sort(maps.reshape(len(maps), -1), 1)
        return flat[:, -max(1, flat.shape[1] // 100):].mean(1), maps   # mean of top 1% pixels

    def state(self):
        return {k: v.cpu() for k, v in self.net.state_dict().items()}

    def load_state(self, s):
        self.net.load_state_dict(s)
        self.net.eval()

REGISTRY = {"patchcore": PatchCore, "padim": PaDiM, "autoencoder": Autoencoder}
