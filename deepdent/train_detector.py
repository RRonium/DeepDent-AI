"""Localise tooth pathology with Faster R-CNN, then score the scan.

    python -m deepdent.train_detector --config r50 --arch r50

Every fold is trained for a fixed number of epochs and evaluated once on its
held-out scans. P(unhealthy) is a parameter-free noisy-OR over pathology boxes.
Finished folds are cached in experiments/detector/ and skipped on a rerun.
"""
import argparse
import csv
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import detection as D
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou, nms

from .data import CLASS_NAMES, HEALTHY_CLASS, N_FOLDS, ROOT, load_gray, load_scans
from .evaluate import evaluate

OUT = ROOT / "experiments" / "detector"
ARCHS = {"mnv3": D.fasterrcnn_mobilenet_v3_large_fpn,
         "r50": D.fasterrcnn_resnet50_fpn,
         "r50v2": D.fasterrcnn_resnet50_fpn_v2}


def build_model(arch, size, pretrained=True, trainable=None):
    """Detector with 7 outputs: background 0, then class_id + 1."""
    kw = dict(min_size=size[0], max_size=size[1], box_score_thresh=0.01,
              box_detections_per_img=60, box_batch_size_per_image=128,
              rpn_post_nms_top_n_train=500, rpn_post_nms_top_n_test=300)
    if pretrained:
        model = ARCHS[arch](weights="DEFAULT", trainable_backbone_layers=trainable, **kw)
    else:
        model = ARCHS[arch](weights=None, weights_backbone=None, **kw)
    head = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(head, len(CLASS_NAMES) + 1)
    return model


def load_image(path, size):
    """Grayscale uint8 tensor (1, H, W); all scans have an aspect ratio near 2."""
    return torch.from_numpy(np.array(load_gray(path).resize(size[::-1], 2)))[None]


def to_input(img):
    return (img.float() / 255).expand(3, -1, -1)


def augment(img, boxes, labels, rng):
    """Random flip, scale, shift and intensity; boxes follow the geometry."""
    x, (h, w) = img.float() / 255, img.shape[-2:]
    sx, sy = rng.uniform(0.85, 1.25) * rng.uniform(0.93, 1.07, 2)
    tx, ty = rng.uniform(-0.12, 0.12, 2)
    flip = rng.random() < 0.5
    fx = -sx if flip else sx
    # Output coordinate u (in -1..1) samples the input at (u - t) / f.
    theta = torch.tensor([[[1 / fx, 0, -tx / fx], [0, 1 / sy, -ty / sy]]], dtype=torch.float32)
    grid = F.affine_grid(theta, [1, 1, h, w], align_corners=False)
    x = F.grid_sample(x[None], grid, align_corners=False)[0]
    b = boxes * 2 - 1
    b = b * torch.tensor([fx, sy, fx, sy]) + torch.tensor([tx, ty, tx, ty])
    b = (b.float() + 1) / 2
    if flip:
        b = b[:, [2, 1, 0, 3]]
    clipped = b.clamp(0, 1)
    area = lambda t: (t[:, 2] - t[:, 0]).clamp(0) * (t[:, 3] - t[:, 1]).clamp(0)
    keep = area(clipped) > 0.5 * area(b)
    x = x.clamp(0, 1) ** float(np.exp(rng.uniform(-0.4, 0.4)))
    x = (x - x.mean()) * rng.uniform(0.7, 1.3) + x.mean() + rng.uniform(-0.12, 0.12)
    if rng.random() < 0.3:
        x = x + torch.from_numpy(rng.normal(0, 0.03, x.shape)).float()
    return x.clamp(0, 1).expand(3, -1, -1), clipped[keep], labels[keep]


def scan_probability(dets, how="noisy_or", floor=0.05):
    """Combine pathology detections [(class, score, x0, y0, x1, y1)] into P(unhealthy)."""
    d = [t for t in dets if t[0] != HEALTHY_CLASS]
    if not d:
        return 0.0
    t = torch.tensor(d)
    if how == "max":
        return float(t[:, 1].max())
    # One vote per location, so a tooth hit under two classes is not counted twice.
    s = t[nms(t[:, 2:], t[:, 1], 0.5), 1]
    kept = s[s >= floor] if (s >= floor).any() else s[:1]
    return float(1 - torch.prod(1 - kept))


@torch.no_grad()
def detect(model, img, device):
    """Detections with normalised coordinates for one (1, H, W) uint8 image."""
    model.eval()
    h, w = img.shape[-2:]
    o = {k: v.cpu() for k, v in model([to_input(img).to(device)])[0].items()}
    boxes = o["boxes"] / torch.tensor([w, h, w, h])
    return [[int(c) - 1, round(float(s), 4), *(round(float(v), 4) for v in b)]
            for c, s, b in zip(o["labels"], o["scores"], boxes)]


def train_fold(fold, scans, images, args, device):
    torch.manual_seed(args.seed + fold)
    rng = np.random.default_rng(args.seed + fold)
    size = (args.height, args.width)
    model = build_model(args.arch, size, trainable=args.trainable).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    train = [s for s in scans if s.fold != fold]
    steps = args.epochs * (len(train) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    scale = torch.tensor([size[1], size[0], size[1], size[0]])
    model.train()
    for m in model.modules():   # batches are too small to update BatchNorm
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
    done, start = 0, time.time()
    for epoch in range(args.epochs):
        order, total = rng.permutation(len(train)), 0.0
        for k in range(len(train) // args.batch):
            xs, ts = [], []
            for i in order[k * args.batch:(k + 1) * args.batch]:
                s = train[i]
                arr = torch.tensor(s.boxes, dtype=torch.float32)
                x, b, c = augment(images[s.id], arr[:, 1:], arr[:, 0].long() + 1, rng)
                xs.append(x.to(device))
                ts.append({"boxes": (b * scale).to(device), "labels": c.to(device)})
            loss = sum(model(xs, ts).values())
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 5.0)
            if torch.isfinite(norm):
                opt.step()
            else:
                print("  skipped a non-finite step", flush=True)
            sched.step()
            total += loss.item()
            done += 1
            if args.smoke and done == args.smoke:
                print(f"smoke: {(time.time() - start) / done:.2f}s/step, loss {loss.item():.3f}")
                return model
        print(f"fold {fold} epoch {epoch + 1}/{args.epochs} loss {total / (k + 1):.3f} "
              f"{time.time() - start:.0f}s", flush=True)
    return model


def detection_quality(dets, scans, iou=0.5):
    """Per-class AP and recall/precision at score 0.3, plus class-agnostic pathology."""
    def score(match):
        n_gt = sum(match(b[0]) for s in scans for b in s.boxes)
        rows = []
        for s in scans:
            gt = torch.tensor([b[1:] for b in s.boxes if match(b[0])]).reshape(-1, 4)
            used = set()
            ds = sorted((d for d in dets[s.id] if match(d[0])), key=lambda d: -d[1])
            for d in ds:
                hit = False
                if len(gt):
                    v, j = box_iou(torch.tensor([d[2:]]), gt)[0].max(0)
                    hit = float(v) >= iou and int(j) not in used
                    if hit:
                        used.add(int(j))
                rows.append((d[1], hit))
        rows.sort(key=lambda r: -r[0])
        if not rows:
            return {"n": n_gt, "ap50": 0.0, "recall@0.3": 0.0, "precision@0.3": None}
        sc, tp = np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float)
        rec, prec = tp.cumsum() / n_gt, tp.cumsum() / np.arange(1, len(tp) + 1)
        env = np.maximum.accumulate(prec[::-1])[::-1]
        ap = float(np.sum(np.diff(np.r_[0, rec]) * env))
        m = sc >= 0.3
        return {"n": n_gt, "ap50": round(ap, 3), "recall@0.3": round(tp[m].sum() / n_gt, 3),
                "precision@0.3": round(float(tp[m].mean()), 3) if m.any() else None}
    out = {n: score(lambda c, i=i: c == i) for i, n in enumerate(CLASS_NAMES)}
    out["any pathology"] = score(lambda c: c != HEALTHY_CLASS)
    return out


def summarise(name, dets, scans, args):
    result = {"args": vars(args)}
    for how in ("noisy_or", "max"):
        probs = {s.id: scan_probability(dets[s.id], how) for s in scans}
        suffix = "" if how == "noisy_or" else "_max"
        with open(OUT / f"{name}{suffix}_oof.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([("id", "prob"), *probs.items()])
        result[how] = evaluate(probs)
    result["detection_iou50"] = detection_quality(dets, scans)
    (OUT / f"{name}_metrics.json").write_text(json.dumps(result, indent=2))
    (OUT / f"{name}_detections.json").write_text(json.dumps(dets))
    print(json.dumps(result, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="name used for the output files")
    ap.add_argument("--arch", choices=ARCHS, default="r50")
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trainable", type=int, help="backbone stages to train (default: torchvision's)")
    ap.add_argument("--smoke", type=int, default=0, help="time this many steps, then stop")
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    parts = OUT / "folds" / args.config
    parts.mkdir(parents=True, exist_ok=True)
    scans = load_scans()
    images = {s.id: load_image(s.path, (args.height, args.width)) for s in scans}
    dets = {}
    for fold in range(N_FOLDS):
        cache = parts / f"fold{fold}.json"
        if not cache.exists() or args.smoke:
            model = train_fold(fold, scans, images, args, device)
            found = {s.id: detect(model, images[s.id], device)
                     for s in [s for s in scans if s.fold == fold][:3 if args.smoke else None]}
            if args.smoke:
                print({i: d[:3] for i, d in found.items()})
                return
            torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu()
                        for k, v in model.state_dict().items()}, parts / f"fold{fold}.pt")
            cache.write_text(json.dumps(found))
            del model
            torch.mps.empty_cache() if device == "mps" else None
        dets.update({int(i): d for i, d in json.loads(cache.read_text()).items()})
    summarise(args.config, dets, scans, args)


if __name__ == "__main__":
    main()
