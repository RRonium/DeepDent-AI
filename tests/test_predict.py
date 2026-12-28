import csv

import pytest
from PIL import Image

from deepdent import predict
from deepdent.data import load_scans


def test_boxes_need_a_majority_and_a_reliable_class():
    box = [0.1, 0.1, 0.2, 0.3]
    hit, caries = [2, 0.9, *box], [0, 0.9, 0.6, 0.6, 0.7, 0.8]
    assert predict._merge_findings([[hit], [], []]) == []
    found = predict._merge_findings([[hit, caries], [hit, caries], [caries]])
    assert [f.label for f in found] == ["Impacted tooth"]


def test_missing_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "ROOT", tmp_path)
    monkeypatch.setattr(predict, "DETECTOR_DIR", tmp_path / "d")
    monkeypatch.setattr(predict, "CLASSIFIER_DIR", tmp_path / "c")
    with pytest.raises(FileNotFoundError):
        predict.load_predictor()


@pytest.mark.skipif(not (predict.DETECTOR_DIR / "fold0.pt").exists(), reason="no weights")
def test_reproduces_held_out_scores():
    with open(predict.ROOT / "experiments" / "final_oof.csv") as fh:
        saved = {int(r["id"]): float(r["prob"]) for r in csv.DictReader(fh)}
    p = predict.Predictor([0])
    held_out = [s for s in load_scans() if s.fold == 0]
    for s in held_out[:6]:
        assert p.predict(Image.open(s.path)).prob_unhealthy == pytest.approx(saved[s.id], abs=0.02)
