import base64
import io
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Artifact Origin",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "page" not in st.session_state:
    st.session_state.page = "welcome"


# ============================================================
# LOAD ML MODEL — ORIGINAL LOGIC PRESERVED
# ============================================================

@st.cache_resource(show_spinner=False)
def load_bundle():
    return joblib.load(Path(__file__).parent / "model.joblib")


b = load_bundle()
leak_re = re.compile(b["leak_pattern"])


def clean(text):
    if not text:
        return "unknown"

    return leak_re.sub(" ", text.lower()[:300]).strip() or "unknown"


def predict(material, period, y0, y1, length, width, height):

    y0, y1 = sorted([y0, y1])

    dims = {
        k: (v if v > 0 else np.nan)
        for k, v in {
            "length": length,
            "width": width,
            "height": height,
        }.items()
    }

    row = {
        "year_start": y0,
        "year_end": y1,
        "mid_year": (y0 + y1) / 2,
        "duration": y1 - y0,
    }

    for k, v in dims.items():
        row[f"has_{k}"] = int(pd.notna(v))
        row[f"log_{k}"] = np.log1p(v)

    row["log_area"] = np.log1p(
        dims["width"] * dims["height"]
    )

    row["aspect_ratio"] = min(
        dims["height"] / dims["width"], 50
    )

    material = material.strip()
    period = period.strip()

    row["material_count"] = (
        len(re.findall(r"[|,;]", material)) + 1
        if material else 0
    )

    row["material_clean"] = clean(material)
    row["period_clean"] = clean(period)

    row["primary_material"] = re.split(
        r"[|,;]", row["material_clean"]
    )[0].strip()

    X = pd.DataFrame([row])[b["features"]]

    X[b["numeric_features"]] = (
        X[b["numeric_features"]].astype("float32")
    )

    probs = b["model"].predict_proba(
        b["preprocessor"].transform(X).astype(np.float32)
    )[0]

    return pd.Series(
        probs,
        index=b["classes"]
    ).nlargest(5)


def to_float(value, default=0.0):
    try:
        return float(value.strip()) if value.strip() else default
    except (ValueError, AttributeError):
        return default


# ============================================================
# IMAGE LOADING — AUTO-TRIM TRANSPARENT PADDING + CACHED
# ============================================================

@st.cache_data(show_spinner=False)
def img_to_b64(rel_path):

    image_path = Path(__file__).parent / rel_path

    if not image_path.exists():
        return None

    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            alpha = rgba.getchannel("A")
            mask = alpha.point(lambda p: 255 if p > 10 else 0)
            bbox = mask.getbbox()
            if bbox:
                rgba = rgba.crop(bbox)
            buf = io.BytesIO()
            rgba.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")

    return base64.b64encode(
        image_path.read_bytes()
    ).decode("utf-8")


amphora_b64 = img_to_b64("assets/amphora.png")
bronze_b64 = img_to_b64("assets/bronze.png")
shard_b64 = img_to_b64("assets/shard.png")
sculpture_b64 = img_to_b64("assets/sculpture.png")


# ============================================================
# DESIGN — CSS ONLY
# ============================================================

st.markdown(
"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
:root {
    --paper: #F5F3ED;
    --card: #FBFAF6;
    --ink: #171917;
    --muted: #62645F;
    --line: rgba(36, 39, 34, 0.16);
    --wine: #650B16;
    --wine-hover: #4E0710;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--paper) !important;
    color: var(--ink) !important;
    font-family: 'Inter', sans-serif !important;
    overflow-x: hidden !important;
}
[data-testid="stAppViewContainer"] {
    background-image:
        linear-gradient(to right, rgba(52, 54, 48, 0.055) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(52, 54, 48, 0.055) 1px, transparent 1px) !important;
    background-size: 205px 205px !important;
}
#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stHeaderActionElements"] {
    visibility: hidden !important;
    display: none !important;
    height: 0 !important;
}
.block-container {
    max-width: 100% !important;
    padding: 0 6.25vw 3.5rem !important;
    position: relative;
    z-index: 2;
}
[data-testid="stMarkdownContainer"] {
    width: 100% !important;
}
/* DECORATIVE ARTIFACTS */
.artifact-layer {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}
.artifact-layer img {
    position: absolute;
    display: block;
    width: auto;
    max-width: none;
    object-fit: contain;
    filter: drop-shadow(0 22px 28px rgba(30, 24, 16, 0.18));
}
.p1-amphora {
    height: clamp(300px, 48vh, 520px);
    top: 14vh;
    left: -2.4vw;
    transform: rotate(11deg);
}
.p1-sculpture {
    height: clamp(280px, 44vh, 490px);
    bottom: 10vh;
    right: -1.6vw;
    transform: rotate(-3deg);
}
.p1-shard {
    height: clamp(190px, 28vh, 320px);
    bottom: -9vh;
    left: 14vw;
    transform: rotate(-5deg);
}
.p2-amphora {
    height: clamp(270px, 44vh, 470px);
    top: 21vh;
    left: -2.0vw;
    transform: rotate(-14deg);
}
.p2-shard {
    height: clamp(150px, 21vh, 240px);
    bottom: 7vh;
    left: 7.5vw;
    transform: rotate(-13deg);
}
.p2-bronze {
    height: clamp(270px, 42vh, 460px);
    bottom: 10vh;
    right: -2.0vw;
    transform: rotate(9deg);
}
/* NAVIGATION */
.top-nav {
    width: calc(100% + 12.5vw);
    margin-left: -6.25vw;
    box-sizing: border-box;
    min-height: 70px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 6.25vw;
    border-bottom: 1px solid var(--line);
    background: rgba(248, 247, 242, 0.72);
    position: relative;
    z-index: 3;
    color: #4F514C;
    font-size: 0.92rem;
}
.top-nav-brand {
    color: var(--ink);
    font-size: 1.22rem;
    font-weight: 800;
    letter-spacing: 0.12em;
}
.nav-links {
    display: flex;
    align-items: center;
    gap: clamp(18px, 2.4vw, 42px);
    font-size: 0.9rem;
}
/* TYPOGRAPHY */
.eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 13px;
    color: var(--wine);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    margin-bottom: 1.2rem;
}
.eyebrow::after {
    content: "";
    display: inline-block;
    width: 42px;
    height: 1px;
    background: var(--wine);
    opacity: 0.42;
}
/* Keep hero eyebrow text dead-center while the line extends right */
.eyebrow-hero {
    position: relative;
    display: inline-block;
    color: var(--wine);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    margin: 0 auto 1.25rem !important;
    line-height: 1 !important;
}
.eyebrow-hero::after {
    content: "";
    position: absolute;
    left: calc(100% + 14px);
    top: 50%;
    transform: translateY(-50%);
    width: 48px;
    height: 1px;
    background: var(--wine);
    opacity: 0.4;
}
/* LANDING PAGE */
.hero-wrap {
    width: 100% !important;
    max-width: 860px !important;
    margin: clamp(4.2rem, 11vh, 7.2rem) auto 1.4rem !important;
    padding: 0 1.5rem !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    text-align: center !important;
    box-sizing: border-box !important;
}
[data-testid="stMarkdownContainer"] .hero-wrap h1.hero-title {
    color: var(--ink) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: clamp(3.3rem, 5.5vw, 5.2rem) !important;
    font-weight: 800 !important;
    line-height: 1.03 !important;
    letter-spacing: -0.05em !important;
    margin: 0 auto 1.4rem !important;
    padding: 0 !important;
    text-align: center !important;
    width: 100% !important;
}
[data-testid="stMarkdownContainer"] .hero-wrap p.hero-sub {
    max-width: 560px !important;
    margin: 0 auto !important;
    padding: 0 !important;
    color: var(--muted) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1.1rem !important;
    font-weight: 400 !important;
    line-height: 1.62 !important;
    text-align: center !important;
    text-wrap: balance;
}
/* BUTTONS */
div.stButton > button {
    min-height: 52px;
    background: var(--wine) !important;
    color: #FBFAF6 !important;
    border: 1px solid var(--wine) !important;
    border-radius: 6px !important;
    padding: 0.85rem 2.1rem !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    box-shadow: none !important;
    transition: background 140ms ease;
}
div.stButton > button p,
div[data-testid="stFormSubmitButton"] > button p {
    margin: 0 !important;
    line-height: 1 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    font-size: inherit !important;
}
div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--wine-hover) !important;
    border-color: var(--wine-hover) !important;
    color: #FFFFFF !important;
}
/* Landing page START PREDICTION button — dead center */
.st-key-start_btn {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
    margin: 0.25rem auto 0.2rem !important;
}
.st-key-start_btn div.stButton {
    display: flex !important;
    justify-content: center !important;
    width: auto !important;
}
.st-key-start_btn div.stButton > button {
    width: auto !important;
    min-width: 248px !important;
    margin: 0 auto !important;
    white-space: nowrap !important;
}
/* Page 2 Back button — left aligned */
.st-key-back_btn {
    margin-top: 1.25rem !important;
}
.st-key-back_btn div.stButton > button {
    min-height: 36px !important;
    background: rgba(251, 250, 246, 0.78) !important;
    color: #4F514C !important;
    border: 1px solid rgba(39, 41, 36, 0.19) !important;
    border-radius: 3px !important;
    padding: 0.4rem 0.95rem !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.05em !important;
    width: auto !important;
}
.st-key-back_btn div.stButton > button:hover {
    background: #FFFFFF !important;
    color: var(--ink) !important;
    border-color: rgba(39, 41, 36, 0.35) !important;
}
/* PREDICTION CARD */
[data-testid="stVerticalBlockBorderWrapper"] {
    max-width: 740px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    background: rgba(251, 250, 246, 0.97) !important;
    border: 1px solid rgba(42, 43, 38, 0.18) !important;
    border-radius: 0 !important;
    box-shadow: 0 12px 40px rgba(35, 30, 22, 0.035) !important;
}
[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 2.4rem 2.6rem 2.1rem !important;
}
[data-testid="stMarkdownContainer"] h2.form-title {
    color: var(--ink) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: clamp(2.4rem, 3.2vw, 3rem) !important;
    font-weight: 800 !important;
    line-height: 1.04 !important;
    letter-spacing: -0.05em !important;
    margin: 0 0 0.95rem !important;
    padding: 0 !important;
}
[data-testid="stMarkdownContainer"] p.form-sub {
    max-width: 540px !important;
    color: var(--muted) !important;
    font-size: 0.98rem !important;
    line-height: 1.65 !important;
    margin: 0 0 2rem !important;
}
/* FORM INPUTS */
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {
    color: #4F514C !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.69rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.085em !important;
    text-transform: uppercase !important;
    margin-bottom: 0.38rem !important;
}
[data-testid="stTextInput"] input {
    min-height: 41px !important;
    background: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid rgba(39, 41, 36, 0.20) !important;
    border-radius: 3px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.94rem !important;
    padding: 0.55rem 0.75rem !important;
    box-shadow: none !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: var(--wine) !important;
    box-shadow: 0 0 0 1px var(--wine) !important;
}
[data-testid="stForm"] {
    border: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}
div[data-testid="stFormSubmitButton"] > button {
    width: 100% !important;
    min-height: 48px !important;
    margin-top: 0.75rem !important;
    background: var(--wine) !important;
    color: #FBFAF6 !important;
    border: 1px solid var(--wine) !important;
    border-radius: 4px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.10em !important;
    text-transform: uppercase !important;
}
/* RESULTS */
.result-box {
    margin-top: 1.5rem;
    margin-bottom: 1rem;
    padding: 1.25rem 1.4rem;
    background: #F1EEE6;
    border-left: 3px solid var(--wine);
}
.result-label {
    color: var(--wine);
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.result-value {
    color: var(--ink);
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: -0.035em;
}
.stProgress > div > div > div > div {
    background-color: var(--wine) !important;
}
/* FOOTER */
.meta-footer {
    width: 100% !important;
    color: #777972;
    font-size: 0.75rem;
    letter-spacing: 0.025em;
    text-align: center !important;
    margin: 0.9rem auto 0 !important;
}
/* RESPONSIVE DESIGN */
@media (max-width: 1050px) {
    .artifact-layer { opacity: 0.22; }
    .p1-amphora, .p1-sculpture, .p1-shard,
    .p2-amphora, .p2-shard, .p2-bronze {
        height: auto;
        max-width: 24vw;
    }
    .hero-wrap { margin-top: 5rem !important; }
}
@media (max-width: 720px) {
    .block-container { padding: 0 1rem 2rem !important; }
    .top-nav {
        width: calc(100% + 2rem);
        margin-left: -1rem;
        padding: 0 1rem;
        min-height: 62px;
    }
    .top-nav-brand { font-size: 0.95rem; }
    .nav-links { gap: 10px; font-size: 0.68rem; }
    .nav-links span:nth-child(2), .nav-links span:nth-child(3) { display: none; }
    .hero-wrap { margin-top: 4rem !important; padding: 0 0.5rem !important; }
    .eyebrow-hero::after { width: 28px; }
    [data-testid="stMarkdownContainer"] .hero-wrap h1.hero-title {
        font-size: clamp(2.6rem, 11vw, 3.8rem) !important;
    }
    [data-testid="stMarkdownContainer"] .hero-wrap p.hero-sub {
        font-size: 0.98rem !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div { padding: 1.4rem 1rem 1.25rem !important; }
    [data-testid="stMarkdownContainer"] h2.form-title { font-size: 2.25rem !important; }
    .artifact-layer { opacity: 0.12; }
}
</style>""",
unsafe_allow_html=True,
)


# ============================================================
# PAGE 1 — WELCOME SCREEN
# ============================================================

if st.session_state.page == "welcome":

    artifact_html = '<div class="artifact-layer">'

    if amphora_b64:
        artifact_html += (
            f'<img src="data:image/png;base64,{amphora_b64}" '
            'class="p1-amphora" alt="Ancient amphora" />'
        )

    if sculpture_b64:
        artifact_html += (
            f'<img src="data:image/png;base64,{sculpture_b64}" '
            'class="p1-sculpture" alt="Ancient sculpture" />'
        )

    if shard_b64:
        artifact_html += (
            f'<img src="data:image/png;base64,{shard_b64}" '
            'class="p1-shard" alt="Ceramic fragment" />'
        )

    artifact_html += "</div>"

    st.markdown(artifact_html, unsafe_allow_html=True)

    st.markdown(
"""<div class="top-nav">
<span class="top-nav-brand">ARTIFACT ORIGIN</span>
<div class="nav-links">
<span>Collection</span>
<span>About</span>
<span>Contact</span>
<span>Sign In</span>
</div>
</div>
<div class="hero-wrap">
<div class="eyebrow-hero">ARTIFACT ORIGIN</div>
<h1 class="hero-title">Discover the origin<br>of any artifact.</h1>
<p class="hero-sub">Analyze materials, periods, and proportions to predict<br>an object's most likely country of origin.</p>
</div>""",
        unsafe_allow_html=True,
    )

    if st.button("START PREDICTION  →", key="start_btn"):
        st.session_state.page = "predict"
        st.rerun()

    st.markdown(
        '<div class="meta-footer">Methodology &nbsp;·&nbsp; Archival Database &nbsp;·&nbsp; Documentation</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 2 — PREDICTION SCREEN
# ============================================================

elif st.session_state.page == "predict":

    artifact_html = '<div class="artifact-layer">'

    if amphora_b64:
        artifact_html += (
            f'<img src="data:image/png;base64,{amphora_b64}" '
            'class="p2-amphora" alt="Ancient amphora" />'
        )

    if shard_b64:
        artifact_html += (
            f'<img src="data:image/png;base64,{shard_b64}" '
            'class="p2-shard" alt="Ceramic fragment" />'
        )

    if bronze_b64:
        artifact_html += (
            f'<img src="data:image/png;base64,{bronze_b64}" '
            'class="p2-bronze" alt="Ancient bronze artifact" />'
        )

    artifact_html += "</div>"

    st.markdown(artifact_html, unsafe_allow_html=True)

    if st.button("← Back", key="back_btn"):
        st.session_state.page = "welcome"
        st.rerun()

    empty_left, center, empty_right = st.columns(
        [0.8, 2.4, 0.8]
    )

    with center:
        with st.container(border=True):

            st.markdown(
"""<div class="eyebrow">ARTIFACT ORIGIN</div>
<h2 class="form-title">Where is this<br>artifact from?</h2>
<p class="form-sub">Describe what you know about an object. The model reads the material, period and proportions, then names the most likely country.</p>""",
                unsafe_allow_html=True,
            )

            with st.form("prediction_form", clear_on_submit=False):
                material = st.text_input("Material", value="")
                period = st.text_input("Period or style", value="")

                col1, col2 = st.columns(2)
                with col1:
                    y0_raw = st.text_input("Earliest year (negative = BCE)", value="")
                with col2:
                    y1_raw = st.text_input("Latest year (negative = BCE)", value="")

                col1, col2, col3 = st.columns(3)
                with col1:
                    len_raw = st.text_input("Length, cm (0 = unknown)", value="")
                with col2:
                    wid_raw = st.text_input("Width, cm (0 = unknown)", value="")
                with col3:
                    hei_raw = st.text_input("Height, cm (0 = unknown)", value="")

                submitted = st.form_submit_button("PREDICT", use_container_width=True)

            if submitted:
                y0 = to_float(y0_raw, 0.0)
                y1 = to_float(y1_raw, y0)
                length = to_float(len_raw, 0.0)
                width = to_float(wid_raw, 0.0)
                height = to_float(hei_raw, 0.0)

                if width <= 0 and height <= 0:
                    st.error("Please enter at least a width or a height.")
                else:
                    top = predict(material, period, y0, y1, length, width, height)

                    st.markdown(
f"""<div class="result-box">
<div class="result-label">Most Likely Country of Origin</div>
<div class="result-value">{top.index[0]}</div>
</div>""",
                        unsafe_allow_html=True,
                    )

                    for country, probability in top.items():
                        st.progress(float(probability), text=f"{country}: {probability:.1%}")

            st.markdown(
                '<div class="meta-footer">Student machine learning project. Predictions can be wrong.</div>',
                unsafe_allow_html=True,
            )
