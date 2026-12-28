"""App tests with a fake predictor; no weights or torch model needed."""
import io
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import streamlit
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app  # noqa: E402

METRICS = {"auc": 0.87, "balanced_accuracy": 0.8,
           "sensitivity_unhealthy": 0.82, "specificity_healthy": 0.78}


@dataclass
class Finding:
    label: str
    score: float
    box: tuple


class FakePredictor:
    metrics = METRICS

    def __init__(self, prob=0.9, findings=()):
        self.prob, self.findings, self.seen = prob, list(findings), []

    def predict(self, image):
        self.seen.append(image)
        return types.SimpleNamespace(prob_unhealthy=self.prob, threshold=0.4,
                                     is_unhealthy=self.prob >= 0.4, findings=self.findings)


def encode(image, fmt="PNG", **kw):
    buf = io.BytesIO()
    image.save(buf, fmt, **kw)
    buf.seek(0)
    return buf


def scan(size=(1000, 500), mode="L", color=80):
    return Image.new(mode, size, color)


@pytest.fixture
def run(monkeypatch):
    """Run the app with a fake deepdent.predict and, optionally, a fake upload."""
    def _run(predictor=None, upload=None):
        def load_predictor():
            if predictor is None:
                raise FileNotFoundError("weights/model.pt not found")
            return predictor

        module = types.ModuleType("deepdent.predict")
        module.load_predictor = load_predictor
        monkeypatch.setitem(sys.modules, "deepdent.predict", module)
        if upload is not None:  # AppTest cannot drive file_uploader itself
            upload.name = "scan.png"
            monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **k: upload)
        streamlit.cache_resource.clear()
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
        assert not at.exception, [e.message for e in at.exception]
        return at

    yield _run
    streamlit.cache_resource.clear()


def text(at):
    return " ".join(m.value for m in at.markdown)


def test_initial_page_shows_metrics_from_predictor(run):
    page = text(run(FakePredictor()))
    for expected in ("0.87", "80%", "82%", "78%"):
        assert expected in page
    assert "Val Accuracy" not in page and "100%</div>" not in page
    assert 'class="result-card' not in page


def test_unhealthy_verdict_with_findings(run):
    fake = FakePredictor(0.91, [Finding("Caries", 0.8, (0.1, 0.2, 0.2, 0.4)),
                                Finding("<Infection>", 0.6, (0.5, 0.5, 0.6, 0.7))])
    at = run(fake, encode(scan()))
    page = text(at)
    assert "Signs of dental problems" in page
    assert "No problems detected" not in page
    assert "1. Caries" in page and "2. &lt;Infection&gt;" in page
    assert "0.91" in page and "0.40 or higher" in page
    assert "screening aid, not a diagnosis</strong>" in page
    assert "confidence" not in page.lower()
    assert fake.seen[0].mode == "L"


def test_healthy_verdict_is_hedged(run):
    page = text(run(FakePredictor(0.1), encode(scan())))
    assert "No problems detected" in page
    assert "Signs of dental problems" not in page
    assert "This does not rule them out" in page
    assert "screening aid, not a diagnosis</strong>" in page
    assert "structurally healthy" not in page


def test_missing_weights(run):
    at = run(None)
    assert "weights are missing" in at.error[0].value
    assert "result-card {" in text(at) and 'class="result-card' not in text(at)


@pytest.mark.parametrize("data", [b"", b"not an image", encode(scan()).getvalue()[:60]])
def test_corrupt_upload(run, data):
    fake = FakePredictor()
    at = run(fake, io.BytesIO(data))
    assert "Could not read" in at.error[0].value
    assert not fake.seen


def test_tiny_image_rejected(run):
    fake = FakePredictor()
    at = run(fake, encode(scan((40, 20))))
    assert "too small" in at.error[0].value
    assert not fake.seen


def test_odd_shape_and_colour_warn_but_still_screen(run):
    fake = FakePredictor()
    at = run(fake, encode(scan((600, 600), "RGB", (200, 40, 40))))
    warnings = " ".join(w.value for w in at.warning)
    assert "colour" in warnings and "shape" in warnings
    assert len(fake.seen) == 1


def test_normal_scan_has_no_warnings():
    assert app.load_image(encode(scan()))[1] == []


def test_16_bit_png_is_rescaled_not_clipped():
    ramp = np.tile(np.linspace(1000, 4000, 1000).astype(np.uint16), (500, 1))
    gray, _ = app.load_image(encode(Image.fromarray(ramp)))
    assert gray.mode == "L" and gray.getextrema() == (0, 255)
    assert 120 < np.asarray(gray).mean() < 135


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "RGB"])
def test_other_png_modes(mode):
    gray, warnings = app.load_image(encode(scan().convert(mode)))
    assert gray.mode == "L" and gray.getpixel((5, 5)) == 80 and not warnings


def test_transparency_composited_on_black():
    gray, _ = app.load_image(encode(scan(mode="RGBA", color=(255, 255, 255, 0))))
    assert gray.getpixel((5, 5)) == 0


def test_exif_orientation_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    gray, _ = app.load_image(encode(scan((500, 1000)), "JPEG", exif=exif))
    assert gray.size == (1000, 500)


def test_draw_findings_handles_edges_and_keeps_input():
    image = scan()
    out = app.draw_findings(image, [Finding("Caries", 0.5, (0.0, 0.0, 1.0, 1.0)),
                                    Finding("Caries", 0.4, (0.99, 0.99, 1.2, 1.0))])
    assert out.mode == "RGB" and out.size == image.size
    assert out.getpixel((500, 499)) != (80, 80, 80)
    assert image.getextrema() == (80, 80)
