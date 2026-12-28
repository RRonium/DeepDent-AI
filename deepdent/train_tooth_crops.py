"""Second opinion on teeth found by the detector: classify each tooth crop.

    python -m deepdent.train_tooth_crops --config crops_r18 --detections mnv3_512

For each fold a ResNet-18 learns the 6 classes from annotated boxes in the other
folds, then classifies the out-of-fold detections in the held-out scans.
P(unhealthy) = mean of the 3 highest crop pathology probabilities (fixed rule).
"""
import argparse
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision.models import resnet18
from torchvision.ops import nms

from .data import HEALTHY_CLASS, N_FOLDS, load_scans
from .evaluate import evaluate
from .train_detector import OUT, load_image

SIZE, CROP, CONTEXT = (640, 1280), 128, 1.2


def crop(img, box, rng=None):
    """Square crop with context around a normalised box, resized to CROP pixels."""
    h, w = img.shape[-2:]
    cx, cy = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h
    bw, bh = (box[2] - box[0]) * w, (box[3] - box[1]) * h
    half, flip = max(bw, bh) * CONTEXT / 2, 1
    if rng is not None:
        cx, cy = cx + rng.uniform(-0.12, 0.12) * bw, cy + rng.uniform(-0.12, 0.12) * bh
        half, flip = half * rng.uniform(0.85, 1.2), rng.choice([-1, 1])
    theta = torch.tensor([[[flip * half * 2 / w, 0, cx * 2 / w - 1],
                           [0, half * 2 / h, cy * 2 / h - 1]]], dtype=torch.float32)
    grid = F.affine_grid(theta, [1, 1, CROP, CROP], align_corners=False)
    x = F.grid_sample(img[None].float() / 255, grid, align_corners=False)[0]
    # Per-crop standardisation removes most exposure differences between machines.
    x = (x - x.mean()) / (x.std() + 0.05)
    if rng is not None:
        x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
    return x.expand(3, -1, -1)


def tooth_locations(dets, floor=0.15):
    """Distinct boxes from the detector, whatever class it gave them."""
    d = [t for t in dets if t[1] >= floor] or dets[:1]
    t = torch.tensor(d).reshape(-1, 6)
    return t[nms(t[:, 2:], t[:, 1], 0.5), 2:].tolist()


def train_fold(fold, scans, images, args, device):
    torch.manual_seed(args.seed + fold)
    rng = np.random.default_rng(args.seed + fold)
    items = [(s.id, b[0], b[1:]) for s in scans if s.fold != fold for b in s.boxes]
    model = resnet18(weights="DEFAULT")
    model.fc = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(512, 6))
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    n = len(items) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=n * args.epochs)
    for epoch in range(args.epochs):
        order, total = rng.permutation(len(items)), 0.0
        for k in range(n):
            batch = [items[i] for i in order[k * args.batch:(k + 1) * args.batch]]
            x = torch.stack([crop(images[i], b, rng) for i, _, b in batch]).to(device)
            y = torch.tensor([c for _, c, _ in batch]).to(device)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"fold {fold} epoch {epoch + 1}/{args.epochs} loss {total / n:.3f}", flush=True)
    return model.eval()


@torch.no_grad()
def pathology_probs(model, img, boxes, device):
    x = torch.stack([crop(img, b) for b in boxes]).to(device)
    p = (model(x).softmax(1) + model(x.flip(-1)).softmax(1)) / 2
    return (1 - p[:, HEALTHY_CLASS]).cpu().tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--detections", required=True, help="detector config supplying OOF boxes")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    scans = load_scans()
    images = {s.id: load_image(s.path, SIZE) for s in scans}
    dets = json.loads((OUT / f"{args.detections}_detections.json").read_text())
    parts = OUT / "folds" / args.config
    parts.mkdir(parents=True, exist_ok=True)
    probs, teeth, gt_y, gt_p = {}, {}, [], []
    for fold in range(N_FOLDS):
        model = train_fold(fold, scans, images, args, device)
        torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu()
                    for k, v in model.state_dict().items()}, parts / f"fold{fold}.pt")
        for s in [s for s in scans if s.fold == fold]:
            boxes = tooth_locations(dets[str(s.id)])
            p = pathology_probs(model, images[s.id], boxes, device)
            teeth[s.id] = [[round(v, 4), *b] for v, b in zip(p, boxes)]
            probs[s.id] = float(np.mean(sorted(p)[-3:]))
            gt_p += pathology_probs(model, images[s.id], [b[1:] for b in s.boxes], device)
            gt_y += [int(b[0] != HEALTHY_CLASS) for b in s.boxes]
    with open(OUT / f"{args.config}_oof.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("id", "prob"), *probs.items()])
    result = {"args": vars(args), "top3_mean": evaluate(probs),
              "crop_auc_on_annotated_boxes": round(roc_auc_score(gt_y, gt_p), 3)}
    (OUT / f"{args.config}_metrics.json").write_text(json.dumps(result, indent=2))
    (OUT / f"{args.config}_detections.json").write_text(json.dumps(teeth))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
