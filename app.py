"""DeepDent AI: Streamlit screening aid for panoramic dental X-rays (OPGs)."""
import html
import logging

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

MAX_PIXELS = 50_000_000   # stops small files that unpack into huge images
MIN_WIDTH, MIN_HEIGHT = 200, 100        # smaller than this is rejected
LOW_RES_WIDTH, LOW_RES_HEIGHT = 480, 240  # smaller than this is warned about
# The training scans span roughly 1.3 to 2.6.
MIN_ASPECT, MAX_ASPECT = 1.3, 3.2
COLOUR_LIMIT = 8.0                      # mean difference between RGB channels
PALETTE = ["#f87171", "#fbbf24", "#60a5fa", "#a78bfa", "#34d399", "#f472b6"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #0b0f1a;
    color: #e8eaf0;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Animated top accent bar */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #2563eb, #7c3aed, #2563eb);
    background-size: 200% 100%;
    animation: slide 3s linear infinite;
    z-index: 9999;
}
@keyframes slide {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
}
.hero-badge {
    display: inline-block;
    background: rgba(37,99,235,0.15);
    border: 1px solid rgba(37,99,235,0.4);
    color: #60a5fa;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.3rem 0.9rem;
    border-radius: 100px;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    font-weight: 400;
    color: #f1f3f9;
    line-height: 1.1;
    margin: 0 0 0.8rem;
}
.hero-title span {
    background: linear-gradient(135deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: #8b95b0;
    font-size: 1rem;
    font-weight: 300;
    max-width: 420px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Stat row */
.stat-row {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 2rem;
    margin: 2rem 0;
}
.stat-item { text-align: center; }
.stat-number {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #60a5fa;
}
.stat-label {
    font-size: 0.75rem;
    color: #64748b;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* Divider */
.custom-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(148,163,184,0.15), transparent);
    margin: 1.5rem 0;
}

/* Upload zone */
[data-testid="stFileUploader"] {
    background: rgba(15,23,42,0.8) !important;
    border: 1.5px dashed rgba(37,99,235,0.35) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(37,99,235,0.65) !important;
}

/* Result cards */
.result-card {
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin: 1.5rem 0 0.5rem;
    border: 1.5px solid;
    display: flex;
    align-items: flex-start;
    gap: 1rem;
}
.result-card.flagged {
    background: rgba(239,68,68,0.08);
    border-color: rgba(239,68,68,0.3);
}
.result-card.clear {
    background: rgba(16,185,129,0.08);
    border-color: rgba(16,185,129,0.3);
}
.result-icon { font-size: 2rem; line-height: 1; }
.result-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    margin: 0 0 0.3rem;
}
.flagged .result-title { color: #f87171; }
.clear .result-title { color: #34d399; }
.result-desc {
    color: #94a3b8;
    font-size: 0.88rem;
    line-height: 1.5;
    margin: 0;
}

/* Score */
.score-label {
    font-size: 0.78rem;
    color: #64748b;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.score-value {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: #f1f3f9;
    margin-bottom: 0.6rem;
}

/* Score bar with decision threshold */
.score-track {
    position: relative;
    height: 10px;
    border-radius: 100px;
    background: rgba(30,41,59,0.8);
    margin: 0.2rem 0 0.5rem;
}
.score-fill { height: 100%; border-radius: 100px; }
.score-mark {
    position: absolute;
    top: -4px;
    width: 2px;
    height: 18px;
    background: #f1f3f9;
}
.score-note { color: #8b95b0; font-size: 0.82rem; line-height: 1.5; }

/* Findings legend */
.legend { list-style: none; padding: 0; margin: 0.4rem 0 0; }
.legend li {
    color: #cbd5e1;
    font-size: 0.88rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.25rem 0;
}
.legend .swatch { width: 12px; height: 12px; border-radius: 3px; flex: none; }
.legend .muted { color: #64748b; }
.stat-note { text-align: center; color: #475569; font-size: 0.75rem; margin-top: -1.2rem; }

/* Disclaimer pills */
.disclaimer {
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.25);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    color: #fbbf24;
    font-size: 0.83rem;
    line-height: 1.5;
    margin-top: 1rem;
}
.disclaimer.info {
    background: rgba(99,102,241,0.08);
    border-color: rgba(99,102,241,0.25);
    color: #a5b4fc;
}

/* Footer */
.footer {
    text-align: center;
    padding: 2.5rem 0 1rem;
    color: #334155;
    font-size: 0.78rem;
    letter-spacing: 0.04em;
}
.footer span { color: #475569; }
</style>
"""

NOTICE = (
    "<div class=\"disclaimer\">⚠️ This is a <strong>screening aid, not a diagnosis</strong>. "
    "It can miss problems and it can raise false alarms. Always consult a qualified dentist, "
    "especially if you have pain, swelling or any other concern.</div>"
)


# ── IMAGE HANDLING ─────────────────────────────────────────────────────────────
def load_image(file) -> tuple[Image.Image, list[str]]:
    """
    Decode an upload into an 8-bit greyscale image, plus warnings for the user.
    Raises ValueError with a readable message if the file cannot be used.
    """
    try:
        img = Image.open(file, formats=("PNG", "JPEG"))
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("too many pixels")
        img.load()  # decode now so truncated files fail here
        img = ImageOps.exif_transpose(img)
        warnings = []

        if img.mode.startswith(("I", "F")):
            # 16/32-bit: convert("L") would clip to white, so rescale the range.
            arr = np.nan_to_num(np.asarray(img, dtype=np.float64))
            lo, hi = arr.min(), arr.max()
            arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
            gray = Image.fromarray(arr.round().astype(np.uint8))
        else:
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                img = img.convert("RGBA")
                img = Image.alpha_composite(Image.new("RGBA", img.size, "black"), img)
            rgb = img.convert("RGB")
            small = np.asarray(rgb.resize((256, 256)), dtype=np.float32)
            if np.abs(np.diff(small, axis=2)).mean() > COLOUR_LIMIT:
                warnings.append(
                    "This looks like a colour picture. X-rays are greyscale, so the "
                    "result is unlikely to mean anything unless this is an OPG scan."
                )
            gray = rgb.convert("L")
    except Exception as exc:
        raise ValueError(
            "Could not read this file as an image. It may be corrupt or not really "
            "a PNG or JPEG, or it is too large."
        ) from exc

    w, h = gray.size
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        raise ValueError(
            f"The image is too small to screen ({w}×{h} pixels). "
            f"It needs to be at least {MIN_WIDTH}×{MIN_HEIGHT}."
        )
    if w < LOW_RES_WIDTH or h < LOW_RES_HEIGHT:
        warnings.append(f"Low resolution ({w}×{h} pixels): small problems may be missed.")
    if not MIN_ASPECT <= w / h <= MAX_ASPECT:
        warnings.append(
            f"The shape of this image (width/height {w / h:.2f}) is not typical of a "
            "panoramic (OPG) X-ray. The model was built for OPG scans only."
        )
    return gray, warnings


def label_colours(findings) -> dict[str, str]:
    labels = sorted({f.label for f in findings})
    return {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}


def draw_findings(image: Image.Image, findings) -> Image.Image:
    """Return an RGB copy of the scan with numbered boxes, one colour per label."""
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    w, h = out.size
    line = max(2, round(w / 500))
    font = ImageFont.load_default(size=max(12, round(w / 60)))
    colours = label_colours(findings)
    for number, f in enumerate(findings, 1):
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in f.box)
        box = (min(x0, x1) * (w - 1), min(y0, y1) * (h - 1),
               max(x0, x1) * (w - 1), max(y0, y1) * (h - 1))
        draw.rectangle(box, outline=colours[f.label], width=line)
        left, top, right, bottom = draw.textbbox((0, 0), str(number), font=font)
        tw, th = right - left + 2 * line, bottom - top + 2 * line
        tx = min(box[0], w - tw)
        ty = box[1] - th if box[1] >= th else box[1]
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=colours[f.label])
        draw.text((tx + line - left, ty + line - top), str(number), fill="black", font=font)
    return out


# ── HTML BLOCKS ────────────────────────────────────────────────────────────────
# Kept free of indentation and blank lines so Markdown does not treat it as code.
def hero_html() -> str:
    return (
        '<div class="hero">'
        '<div class="hero-badge">🦷 AI-Assisted Screening</div>'
        '<h1 class="hero-title">Deep<span>Dent</span> AI</h1>'
        '<p class="hero-sub">Upload a panoramic (OPG) dental X-ray to screen for signs of '
        'caries, infection, impacted, fractured or broken-down teeth.</p>'
        '</div>'
    )


def stats_html(metrics: dict) -> str:
    items = [
        (f"{metrics['auc']:.2f}", "AUC"),
        (f"{metrics['balanced_accuracy']:.0%}", "Balanced accuracy"),
        (f"{metrics['sensitivity_unhealthy']:.0%}", "Problem scans caught"),
        (f"{metrics['specificity_healthy']:.0%}", "Healthy scans passed"),
    ]
    cells = "".join(
        f'<div class="stat-item"><div class="stat-number">{n}</div>'
        f'<div class="stat-label">{label}</div></div>'
        for n, label in items
    )
    return (
        f'<div class="stat-row">{cells}</div>'
        '<div class="stat-note">Cross-validation on the training dataset. '
        'Accuracy on scans from other clinics or machines may be lower.</div>'
    )


def verdict_html(unhealthy: bool) -> str:
    if unhealthy:
        css, icon, title = "flagged", "🚨", "Signs of dental problems"
        desc = ("The model found patterns it associates with caries, infection, impacted, "
                "fractured or broken-down teeth. Please have a dentist examine you.")
    else:
        css, icon, title = "clear", "✅", "No problems detected"
        desc = ("The model did not pick up signs of the problems it looks for. This does not "
                "rule them out, and it does not check for anything else. Keep up regular "
                "dental check-ups.")
    return (
        f'<div class="result-card {css}"><div class="result-icon">{icon}</div>'
        f'<div><p class="result-title">{title}</p><p class="result-desc">{desc}</p></div></div>'
    )


def score_html(score: float, threshold: float, unhealthy: bool) -> str:
    colour = "#f87171" if unhealthy else "#34d399"
    pct = min(max(score, 0.0), 1.0) * 100
    mark = min(max(threshold, 0.0), 1.0) * 100
    return (
        '<div class="score-label">Model score</div>'
        f'<div class="score-value">{score:.2f}</div>'
        f'<div class="score-track"><div class="score-fill" style="width:{pct:.1f}%;background:{colour}"></div>'
        f'<div class="score-mark" style="left:{mark:.1f}%"></div></div>'
        f'<div class="score-note">Scans scoring {threshold:.2f} or higher (white mark) are flagged. '
        'The score runs from 0 to 1. It is not the probability that something is wrong.</div>'
    )


def legend_html(findings) -> str:
    colours = label_colours(findings)
    rows = "".join(
        f'<li><span class="swatch" style="background:{colours[f.label]}"></span>'
        f'<span>{number}. {html.escape(f.label)}</span>'
        f'<span class="muted">score {f.score:.2f}</span></li>'
        for number, f in enumerate(findings, 1)
    )
    return f'<ul class="legend">{rows}</ul>'


# ── LOAD MODEL ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def get_predictor():
    """Load the predictor once and share it across sessions."""
    from deepdent.predict import load_predictor

    return load_predictor()


# ── PAGE ───────────────────────────────────────────────────────────────────────
def show_result(predictor, image: Image.Image) -> None:
    try:
        with st.spinner("Screening the scan…"):
            result = predictor.predict(image)
    except Exception as exc:
        st.image(image, caption="Uploaded X-ray", width="stretch")
        st.error("❌ The model could not process this image.")
        logging.getLogger(__name__).error("App error", exc_info=exc)
        return

    findings = sorted(result.findings, key=lambda f: f.score, reverse=True)
    if findings:
        st.image(draw_findings(image, findings), caption="Areas marked by the model", width="stretch")
        st.markdown(legend_html(findings), unsafe_allow_html=True)
    else:
        st.image(image, caption="Uploaded X-ray", width="stretch")

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    st.markdown(verdict_html(result.is_unhealthy), unsafe_allow_html=True)
    st.markdown(score_html(result.prob_unhealthy, result.threshold, result.is_unhealthy),
                unsafe_allow_html=True)
    if result.is_unhealthy and not findings:
        st.caption("The model flagged the scan as a whole but could not point to a specific area.")
    elif findings and not result.is_unhealthy:
        st.caption("The marked areas did not push the scan over the threshold, "
                   "but show them to your dentist.")
    if not result.is_unhealthy:
        st.warning("This model often misses cavities: in testing it caught only about 1 in 4 scans "
                   "where cavities were the only problem. This result does not rule them out.")
    st.markdown(NOTICE, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="DeepDent AI", page_icon="🦷", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(hero_html(), unsafe_allow_html=True)

    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        st.error("The trained model weights are missing, so scans cannot be screened yet. "
                 "Train the model or copy the weight files into the project, then reload.")
        st.caption(str(exc))
        st.stop()
    except Exception as exc:
        st.error("The model could not be loaded.")
        logging.getLogger(__name__).error("App error", exc_info=exc)
        st.stop()

    st.markdown(stats_html(predictor.metrics) + '<hr class="custom-divider">',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload a panoramic (OPG) dental X-ray",
        type=["png", "jpg", "jpeg"],
        help="Accepted formats: JPG · PNG · JPEG",
    )
    if uploaded is not None:
        try:
            image, warnings = load_image(uploaded)
        except ValueError as exc:
            st.error(f"❌ {exc}")
        else:
            for message in warnings:
                st.warning(message)
            show_result(predictor, image)

    st.markdown(
        '<div class="footer">DeepDent AI &nbsp;·&nbsp; Built with <span>PyTorch + Streamlit</span>'
        ' &nbsp;·&nbsp; Screening aid, not a diagnosis</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
