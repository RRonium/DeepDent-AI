"""Inference: average of a tooth-pathology detector and a lesion-aware CNN.

    python -m deepdent.predict scan.jpg [more.jpg ...]
    python -m deepdent.predict --build     # re-score out-of-fold, write deploy.json
"""
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou, nms

from .data import CLASS_NAMES, N_FOLDS, ROOT
from .train_classifier import load_model
from .train_classifier import predict as classify
from .train_classifier import preprocess
from .train_detector import build_model, detect, scan_probability

DEPLOY = Path(__file__).resolve().parent / "deploy.json"
DETECTOR_DIR = ROOT / "experiments" / "detector" / "folds" / "r50_448"
CLASSIFIER_DIR = ROOT / "experiments" / "classifier" / "lesion"
DETECTOR_SIZE = (448, 896)
# Only these classes are located reliably enough to draw on a scan. In
# cross-validation fewer than 1 in 10 caries boxes were right, and no
# infection or fracture was found.
SHOWN_CLASSES = (2, 4)
MIN_BOX_SCORE = 0.5


@dataclass
class Finding:
    label: str
    score: float
    box: tuple          # x0, y0, x1, y1 normalised to 0..1


@dataclass
class Result:
    prob_unhealthy: float   # a score, not a calibrated probability
    threshold: float
    findings: list

    @property
    def is_unhealthy(self):
        return self.prob_unhealthy >= self.threshold


def _merge_findings(dets_per_model):
    """Pool boxes from the fold models; keep locations most of them agree on."""
    d = [(m, *t) for m, dets in enumerate(dets_per_model) for t in dets
         if t[0] in SHOWN_CLASSES and t[1] >= MIN_BOX_SCORE]
    if not d:
        return []
    t = torch.tensor(d, dtype=torch.float32)
    boxes, out = t[:, 3:], []
    for i in nms(boxes, t[:, 2], 0.4).tolist():
        votes = t[box_iou(boxes[i:i + 1], boxes)[0] >= 0.4, 0].unique()
        if len(votes) * 2 > len(dets_per_model):
            out.append(Finding(CLASS_NAMES[d[i][1]], d[i][2], tuple(d[i][3:])))
    return out


class Predictor:
    def __init__(self, folds=range(N_FOLDS), device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        paths = [(DETECTOR_DIR / f"fold{k}.pt", CLASSIFIER_DIR / f"fold{k}.pt") for k in folds]
        missing = [str(p.relative_to(ROOT)) for pair in paths for p in pair
                   if not p.exists() or p.stat().st_size < 1000]   # tiny file = Git LFS pointer
        if missing:
            raise FileNotFoundError("Missing model weights: " + ", ".join(missing)
                                    + ". Run: git lfs pull")
        config = json.loads(DEPLOY.read_text()) if DEPLOY.exists() else {}
        self.threshold = config.get("threshold", 0.5)
        self.metrics = config.get("metrics", {})
        self.models = []
        for det_path, cls_path in paths:
            det = build_model("r50", DETECTOR_SIZE, pretrained=False)
            det.load_state_dict(torch.load(det_path, map_location="cpu", weights_only=True))
            self.models.append((det.to(self.device).eval(), load_model(cls_path, self.device)))

    def predict(self, image):
        gray = image.convert("L")
        det_in = torch.from_numpy(np.array(gray.resize(DETECTOR_SIZE[::-1], 2)))[None]
        scores, boxes = [], []
        for det, cnn in self.models:
            dets = detect(det, det_in, self.device)
            x = torch.from_numpy(preprocess(gray, cnn.height))[None, None].float() / 255
            scores.append((scan_probability(dets, "max") + float(classify(cnn, x.to(self.device)))) / 2)
            boxes.append(dets)
        return Result(float(np.mean(scores)), self.threshold, _merge_findings(boxes))


def load_predictor():
    return Predictor()


def build():
    """Combine the saved out-of-fold scores; store the metrics and threshold."""
    from .evaluate import evaluate

    def read(path):
        with open(path) as fh:
            return {int(r["id"]): float(r["prob"]) for r in csv.DictReader(fh)}
    exp = ROOT / "experiments"
    a = read(exp / "detector" / "r50_448_max_oof.csv")
    b = read(exp / "classifier" / "lesion_oof.csv")
    oof = {i: (a[i] + b[i]) / 2 for i in a}
    m = evaluate(oof)
    DEPLOY.write_text(json.dumps({"threshold": m.pop("deploy_threshold"), "metrics": m}, indent=2))
    with open(exp / "final_oof.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "prob"])
        w.writerows(sorted(oof.items()))
    print(DEPLOY.read_text())


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        build()
    else:
        predictor = load_predictor()
        for name in sys.argv[1:]:
            r = predictor.predict(Image.open(name))
            print(f"{name}: {'signs of problems' if r.is_unhealthy else 'no problems detected'} "
                  f"(score {r.prob_unhealthy:.2f}, threshold {r.threshold:.2f})",
                  *(f"\n   {f.label} {f.score:.2f}" for f in r.findings))
