"""Dataset definition: labels, duplicate-patient groups and frozen CV folds.

A scan is *unhealthy* (1) if any annotated tooth has a pathology class (0-4) and
*healthy* (0) if every annotated tooth is class 5. Only Original_Data is used:
Augmented_Data holds rotated copies of the same patients.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "raw_data" / "Dental OPG XRAY Dataset" / "Original_Data"
SPLITS_PATH = Path(__file__).resolve().parent / "splits.json"

# IDs verified against the per-class image counts published with the dataset.
CLASS_NAMES = ["Caries", "Infection", "Impacted tooth", "Fractured tooth",
               "Broken-down crown/root", "Healthy tooth"]
HEALTHY_CLASS = 5
N_FOLDS = 5
# Same-patient repeats: normalised correlation >= 0.58, checked by eye.
DUPLICATE_PAIRS = [(65, 128), (67, 130), (86, 102), (139, 229), (44, 185),
                   (70, 87), (79, 134), (73, 94), (109, 114), (68, 85),
                   (82, 128), (65, 82), (80, 97), (27, 31), (102, 123), (86, 123)]


@dataclass
class Scan:
    id: int
    path: Path
    label: int            # 1 = unhealthy, 0 = healthy
    group: int            # scans of the same patient share a group
    fold: int = -1
    # (class_id, x0, y0, x1, y1), coordinates normalised to 0..1
    boxes: list = field(default_factory=list)


def read_boxes(txt):
    """Parse YOLO rows; polygon rows are reduced to their bounding box."""
    boxes = []
    for line in Path(txt).read_text().splitlines():
        if not line.strip():
            continue
        c, *v = line.split()
        v = np.array(v, float)
        if len(v) == 4:
            x, y, w, h = v
            b = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        else:
            b = (v[::2].min(), v[1::2].min(), v[::2].max(), v[1::2].max())
        boxes.append((int(c), *(float(t) for t in np.clip(b, 0, 1))))
    return boxes


def load_scans(data_dir=DATA_DIR):
    ids = sorted(int(p.stem) for p in Path(data_dir).glob("*.jpg"))
    group = {i: i for i in ids}
    for a, b in DUPLICATE_PAIRS:
        ga, gb = group[a], group[b]
        for i in ids:
            if group[i] in (ga, gb):
                group[i] = min(ga, gb)
    folds = json.loads(SPLITS_PATH.read_text()) if SPLITS_PATH.exists() else {}
    scans = []
    for i in ids:
        path = Path(data_dir) / f"{i}.jpg"
        boxes = read_boxes(path.with_suffix(".txt"))
        label = int(any(b[0] != HEALTHY_CLASS for b in boxes))
        scans.append(Scan(i, path, label, group[i], folds.get(str(i), -1), boxes))
    return scans


def load_gray(path):
    return Image.open(path).convert("L")


def make_splits(seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    scans = load_scans()
    # Also stratify on id > 230: a mostly healthy, separately sourced batch.
    strat = [s.label * 2 + (s.id > 230) for s in scans]
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    out = {}
    for f, (_, te) in enumerate(cv.split(scans, strat, [s.group for s in scans])):
        out.update({str(scans[i].id): f for i in te})
    SPLITS_PATH.write_text(json.dumps(out, indent=0))


if __name__ == "__main__":
    make_splits()
