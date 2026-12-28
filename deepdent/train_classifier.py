"""Whole-image CNN predicting P(unhealthy), optionally supervised by lesion boxes.

    python -m deepdent.train_classifier --config lesion

Heads:
  plain   GeM-pooled backbone features -> logit (no box supervision)
  mil     lesion heatmaps -> top-k pooling -> logit (no global pathway)
  lesion  sum of both logits, heatmaps supervised by the annotated boxes

The epoch count is fixed and the last (weight-averaged) model is scored once on
the held-out fold, so the test fold influences nothing.
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch import nn
from torchvision.models.feature_extraction import create_feature_extractor

from .data import HEALTHY_CLASS, N_FOLDS, ROOT, load_gray, load_scans
from .evaluate import evaluate

OUT = ROOT / "experiments" / "classifier"
# Heatmap channels: classes 0-4, healthy tooth (5), any pathology (6).
N_HEAT, ANY = 7, 6
PATHOLOGY = [0, 1, 2, 3, 4, ANY]
# Nodes at stride 8, 16 and 32, plus the map used for global pooling.
BACKBONES = {
    "efficientnet_b0": dict(c3="features.3", c4="features.5", c5="features.7", top="features.8"),
    "convnext_tiny": dict(c3="features.3", c4="features.5", c5="features.7"),
}
CONFIGS = {
    "plain": dict(head="plain"),
    "lesion": dict(head="lesion"),
    "lesion_mil": dict(head="mil"),
    # At 3e-4 two "plain" folds collapsed to a constant output (training loss
    # stuck at chance), so the with/without-boxes comparison is repeated at 1e-4.
    "plain_lowlr": dict(head="plain", lr=1e-4),
    "lesion_lowlr": dict(head="lesion", lr=1e-4),
}
DEFAULTS = dict(backbone="efficientnet_b0", height=384, batch=8, epochs=13, lr=3e-4)


# ---------------------------------------------------------------- input
def preprocess(img, height=384):
    """PIL image -> uint8 array (height, 2*height), contrast-stretched per scan."""
    a = np.asarray(img.convert("L").resize((2 * height, height), Image.BILINEAR), np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return (np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)


def normalise(x):
    """(B,1,H,W) in 0..1 -> three-channel network input."""
    return ((x - 0.449) / 0.226).expand(-1, 3, -1, -1)


def augment(x, rng):
    """Random geometry and photometry. Also returns theta (output -> input coords)."""
    b, dev = len(x), x.device
    u = lambda lo, hi: torch.tensor(rng.uniform(lo, hi, b), dtype=torch.float32)
    ang, zoom = u(-7, 7) * math.pi / 180, u(0.85, 1.1)
    sx, sy = zoom * u(0.93, 1.07), zoom * u(0.93, 1.07)
    flip = torch.tensor(rng.choice([-1.0, 1.0], b), dtype=torch.float32)
    # Normalised axes are anisotropic (image is 2:1): x_px = 2 * x, y_px = y.
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = ang.cos() * sx * flip
    theta[:, 0, 1] = -ang.sin() * sy / 2
    theta[:, 1, 0] = ang.sin() * sx * 2 * flip
    theta[:, 1, 1] = ang.cos() * sy
    theta[:, 0, 2] = u(-1, 1) * (0.05 + (1 - zoom).clamp(min=0))
    theta[:, 1, 2] = u(-1, 1) * (0.05 + (1 - zoom).clamp(min=0))
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False).to(dev),
                      align_corners=False)
    v = lambda lo, hi: u(lo, hi).view(-1, 1, 1, 1).to(dev)
    x = x.clamp(1e-4, 1) ** v(-0.5, 0.5).exp()
    x = (x - 0.5) * v(0.65, 1.4) + 0.5 + v(-0.15, 0.15)
    if rng.random() < 0.35:
        x = torchvision.transforms.functional.gaussian_blur(x, 5, float(rng.uniform(0.4, 1.6)))
    x = x + torch.randn_like(x) * v(0, 0.05)
    x = x.clamp(0, 1)
    # Blank out corners, where burned-in text and side markers sit.
    h, w = x.shape[-2:]
    for i in range(b):
        for top in (True, False):
            for left in (True, False):
                if rng.random() < 0.3:
                    eh, ew = int(h * rng.uniform(.05, .2)), int(w * rng.uniform(.05, .15))
                    ys = slice(0, eh) if top else slice(h - eh, h)
                    xs = slice(0, ew) if left else slice(w - ew, w)
                    x[i, :, ys, xs] = float(rng.random())
    return x, theta


def heat_targets(scans, theta, gh, gw):
    """Targets and weights on the output grid.

    Each cell centre is mapped back to original coordinates and compared with
    the original boxes, so any affine augmentation is handled exactly.
    """
    grid = (F.affine_grid(theta, (len(scans), 1, gh, gw), align_corners=False) + 1) / 2
    target = torch.zeros(len(scans), N_HEAT, gh, gw)
    weight = torch.zeros_like(target)
    for i, s in enumerate(scans):
        # Unannotated teeth in an unhealthy scan may well be diseased.
        weight[i, PATHOLOGY] = 0.1 if s.label else 1.0
        weight[i, HEALTHY_CLASS] = 0.05
        for c, x0, y0, x1, y1 in s.boxes:
            dx = (grid[i, ..., 0] - (x0 + x1) / 2) / max((x1 - x0) / 2, 1e-3)
            dy = (grid[i, ..., 1] - (y0 + y1) / 2) / max((y1 - y0) / 2, 1e-3)
            inside = (dx.abs() < 1) & (dy.abs() < 1)
            bump = torch.exp(-(dx ** 2 + dy ** 2)) * inside
            weight[i][:, inside] = 1.0
            for ch in ([c] if c == HEALTHY_CLASS else [c, ANY]):
                target[i, ch] = torch.maximum(target[i, ch], bump)
    return target, weight


def heat_loss(logit, target, weight):
    """Quality focal loss, normalised by the amount of positive target."""
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    mod = (target - logit.sigmoid()).abs() ** 2
    return (bce * mod * weight).sum() / target.sum().clamp(min=1)


# ---------------------------------------------------------------- model
class DentalNet(nn.Module):
    def __init__(self, backbone="efficientnet_b0", head="lesion", pretrained=True, width=128):
        super().__init__()
        base = getattr(torchvision.models, backbone)(weights="DEFAULT" if pretrained else None)
        nodes = dict(BACKBONES[backbone])
        self.has_top = "top" in nodes
        self.body = create_feature_extractor(base, {v: k for k, v in nodes.items()})
        with torch.no_grad():
            ch = {k: v.shape[1] for k, v in self.body.eval()(torch.zeros(1, 3, 64, 64)).items()}
        self.head = head
        if head != "mil":
            n = ch["top" if self.has_top else "c5"]
            self.p = nn.Parameter(torch.tensor(3.0))
            self.cls = nn.Sequential(nn.LayerNorm(n), nn.Dropout(0.4), nn.Linear(n, 1))
        if head != "plain":
            self.lat = nn.ModuleDict({k: nn.Conv2d(ch[k], width, 1) for k in ("c3", "c4", "c5")})
            block = lambda: nn.Sequential(nn.Conv2d(width, width, 3, padding=1),
                                          nn.GroupNorm(16, width), nn.SiLU())
            self.dense = nn.Sequential(block(), block(), nn.Dropout2d(0.1),
                                       nn.Conv2d(width, N_HEAT, 1))
            nn.init.constant_(self.dense[-1].bias, -3.0)
            self.mil = nn.Linear(2 * len(PATHOLOGY), 1)
            nn.init.constant_(self.mil.weight, 0.1)
            nn.init.constant_(self.mil.bias, 3.0)

    def forward(self, x):
        """Returns (image logit, heatmap logits at stride 16 or None)."""
        f = self.body(x)
        logit, heat = 0, None
        if self.head != "mil":
            t = f["top" if self.has_top else "c5"].clamp(min=1e-5)
            logit = self.cls(t.pow(self.p).mean((2, 3)).pow(1 / self.p)).squeeze(1)
        if self.head != "plain":
            size = f["c4"].shape[-2:]
            y = (self.lat["c4"](f["c4"]) + F.avg_pool2d(self.lat["c3"](f["c3"]), 2)
                 + F.interpolate(self.lat["c5"](f["c5"]), size=size, mode="nearest"))
            heat = self.dense(y)
            top = heat[:, PATHOLOGY].flatten(2).topk(12, dim=2).values
            pooled = torch.cat([top[..., :3].mean(2), top.mean(2)], 1)
            logit = logit + self.mil(pooled).squeeze(1)
        return logit, heat


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = DentalNet(ck["backbone"], ck["head"], pretrained=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v
                         for k, v in ck["state_dict"].items()})
    net.height = ck["height"]
    return net.to(device).eval()


@torch.no_grad()
def predict(net, x):
    """P(unhealthy) for (B,1,H,W) in 0..1, averaged over a horizontal flip."""
    x = normalise(x)
    return ((net(x)[0].sigmoid() + net(x.flip(3))[0].sigmoid()) / 2).cpu()


# ---------------------------------------------------------------- training
def batches(scans, size, rng):
    """One pass over the unhealthy scans; 3 in 8 of each batch are healthy repeats."""
    pos = [s for s in scans if s.label]
    neg = [s for s in scans if not s.label]
    n_neg = round(size * 3 / 8)
    rng.shuffle(pos)
    step, queue = size - n_neg, []
    for i in range(0, len(pos) - step + 1, step):
        while len(queue) < n_neg:
            queue += [neg[j] for j in rng.permutation(len(neg))]
        yield pos[i:i + step] + queue[:n_neg]
        queue = queue[n_neg:]


def train_fold(cfg, scans, images, fold, seed, dev, max_steps=None):
    torch.manual_seed(seed * 100 + fold)
    random.seed(seed * 100 + fold)
    rng = np.random.default_rng(seed * 100 + fold)
    train = [s for s in scans if s.fold != fold]
    net = DentalNet(cfg["backbone"], cfg["head"]).to(dev)
    body = list(net.body.parameters())
    ids = {id(p) for p in body}
    new = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=body, lr=cfg["lr"]), dict(params=new, lr=cfg["lr"] * 3)],
                            weight_decay=0.02)
    total = cfg["epochs"] * len(list(batches(train, cfg["batch"], np.random.default_rng(0))))
    warm = max(1, total // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(i / total, 1))) + 0.01))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    step, t0 = 0, time.time()
    for ep in range(cfg["epochs"]):
        net.train()
        for m in net.body.modules():     # keep ImageNet statistics: batches are tiny
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        log = []
        for batch in batches(train, cfg["batch"], rng):
            x = torch.stack([images[s.id] for s in batch]).to(dev).float()[:, None] / 255
            x, theta = augment(x, rng)
            y = torch.tensor([float(s.label) for s in batch], device=dev)
            logit, heat = net(normalise(x))
            cls = F.binary_cross_entropy_with_logits(logit, y * 0.9 + 0.05)
            hl = torch.zeros((), device=dev)
            if heat is not None:
                t, w = heat_targets(batch, theta, *heat.shape[-2:])
                hl = heat_loss(heat, t.to(dev), w.to(dev))
            opt.zero_grad()
            (cls + hl).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            d = min(0.98, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    if v.is_floating_point():
                        ema[k].lerp_(v, 1 - d)
                    else:
                        ema[k].copy_(v)
            log.append(torch.stack([cls.detach(), hl.detach()]))
            if max_steps and step >= max_steps:
                break
        c, h = torch.stack(log).mean(0).tolist()
        print(f"  fold {fold} epoch {ep + 1}/{cfg['epochs']} cls {c:.3f} heat {h:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
        if max_steps and step >= max_steps:
            break
    net.load_state_dict(ema)
    return net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=CONFIGS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", type=int, help="train this many steps on fold 0, save nothing")
    a = ap.parse_args()
    cfg = {**DEFAULTS, **CONFIGS[a.config]}
    name = a.config + (f"_seed{a.seed}" if a.seed else "")
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    scans = load_scans()
    images = {s.id: torch.from_numpy(preprocess(load_gray(s.path), cfg["height"])) for s in scans}
    out = OUT / name
    probs = {}
    print(name, cfg, flush=True)
    for fold in range(1 if a.smoke else N_FOLDS):
        saved = out / f"fold{fold}.json"
        if saved.exists() and not a.smoke:
            probs.update({int(k): v for k, v in json.loads(saved.read_text()).items()})
            continue
        net = train_fold(cfg, scans, images, fold, a.seed, dev, a.smoke)
        test = [s for s in scans if s.fold == fold]
        res = {}
        for i in range(0, len(test), 8):
            b = test[i:i + 8]
            x = torch.stack([images[s.id] for s in b]).to(dev).float()[:, None] / 255
            res.update({s.id: float(p) for s, p in zip(b, predict(net, x))})
        if a.smoke:
            print(res)
            return
        out.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().half() if v.is_floating_point() else v.cpu()
              for k, v in net.state_dict().items()}
        torch.save(dict(state_dict=sd, backbone=cfg["backbone"], head=cfg["head"],
                        height=cfg["height"]), out / f"fold{fold}.pt")
        saved.write_text(json.dumps(res))
        probs.update(res)
        del net
        if dev == "mps":
            torch.mps.empty_cache()
    with open(OUT / f"{name}_oof.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "prob"])
        w.writerows(sorted(probs.items()))
    metrics = evaluate(probs)
    (OUT / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
