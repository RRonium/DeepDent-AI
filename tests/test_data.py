import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepdent.data import HEALTHY_CLASS, N_FOLDS, load_scans, read_boxes  # noqa: E402


@pytest.fixture(scope="module")
def scans():
    return load_scans()


def test_label_rule(scans):
    for s in scans:
        assert s.label == int(any(b[0] != HEALTHY_CLASS for b in s.boxes)), s.id


@pytest.mark.parametrize("rows, label", [
    ("5 0.5 0.5 0.1 0.1\n5 0.2 0.2 0.1 0.1\n", 0),
    ("5 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n", 1),
    ("4 0.5 0.5 0.1 0.1\n", 1),
])
def test_label_from_files(tmp_path, monkeypatch, rows, label):
    # The duplicate list refers to IDs of the real dataset.
    monkeypatch.setattr("deepdent.data.DUPLICATE_PAIRS", [])
    (tmp_path / "1.jpg").touch()
    (tmp_path / "1.txt").write_text(rows)
    assert load_scans(tmp_path)[0].label == label


def test_yolo_box_and_polygon_parsing(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("0 0.5 0.5 0.2 0.4\n\n2 0.1 0.2 0.4 0.3 0.25 0.9 0.05 0.5\n"
                   "1 0.0 0.0 0.4 0.4\n")
    box, polygon, clipped = read_boxes(txt)
    assert box == pytest.approx((0, 0.4, 0.3, 0.6, 0.7))
    assert polygon == pytest.approx((2, 0.05, 0.2, 0.4, 0.9))
    assert clipped == pytest.approx((1, 0.0, 0.0, 0.2, 0.2))


def test_no_patient_group_spans_two_folds(scans):
    folds = defaultdict(set)
    for s in scans:
        folds[s.group].add(s.fold)
    assert {g: f for g, f in folds.items() if len(f) > 1} == {}


def test_every_scan_has_a_fold(scans):
    assert {s.fold for s in scans} == set(range(N_FOLDS))


def test_class_balance(scans):
    assert Counter(s.label for s in scans) == {0: 49, 1: 183}
