import base64
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Artifact Origin",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "page" not in st.session_state:
    st.session_state.page = "welcome"

@st.cache_resource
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
    dims = {k: (v if v > 0 else np.nan) for k, v in {"length": length, "width": width, "height": height}.items()}
    row = {"year_start": y0, "year_end": y1, "mid_year": (y0 + y1) / 2, "duration": y1 - y0}
    for k, v in dims.items():
        row[f"has_{k}"] = int(pd.notna(v))
        row[f"log_{k}"] = np.log1p(v)
    row["log_area"] = np.log1p(dims["width"] * dims["height"])
    row["aspect_ratio"] = min(dims["height"] / dims["width"], 50)
    material, period = material.strip(), period.strip()
    row["material_count"] = len(re.findall(r"[|,;]", material)) + 1 if material else 0
    row["material_clean"] = clean(material)
    row["period_clean"] = clean(period)
    row["primary_material"] = re.split(r"[|,;]", row["material_clean"])[0].strip()
    X = pd.DataFrame([row])[b["features"]]
    X[b["numeric_features"]] = X[b["numeric_features"]].astype("float32")
    probs = b["model"].predict_proba(b["preprocessor"].transform(X).astype(np.float32))[0]
    return pd.Series(probs, index=b["classes"]).nlargest(5)

def img_to_b64(rel_path):
    p = Path(__file__).parent / rel_path
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode()

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        background-color: #F4F1EA !important;
        color: #1A1A1A !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    [data-testid="stAppViewContainer"] {
        background-image:
            linear-gradient(to right, rgba(26, 26, 26, 0.045) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(26, 26, 26, 0.045) 1px, transparent 1px);
        background-size: 96px 96px;
    }

    #MainMenu, footer, header, [data-testid="stToolbar"] {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
        position: relative;
        z-index: 2;
    }

    /* 3D Artifact Layer */
    .artifact-layer {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 1;
        overflow: hidden;
    }
    .artifact-layer img {
        position: absolute;
        filter: drop-shadow(0 22px 32px rgba(0, 0, 0, 0.16));
        opacity: 0.98;
    }

    /* PAGE 1: WELCOME POSITIONS */
    .p1-amphora {
        width: 340px;
        top: 12%;
        left: -75px;
        transform: rotate(10deg);
    }
    .p1-sculpture {
        width: 340px;
        bottom: 6%;
        right: -55px;
        transform: rotate(-4deg);
    }
    .p1-shard {
        width: 280px;
        bottom: -65px;
        left: 16vw;
        transform: rotate(-6deg);
    }

    /* PAGE 2: PREDICTION FORM POSITIONS */
    .p2-amphora {
        width: 310px;
        top: 22%;
        left: -45px;
        transform: rotate(-14deg);
    }
    .p2-shard {
        width: 230px;
        bottom: 10%;
        left: 8vw;
        transform: rotate(-12deg);
    }
    .p2-bronze {
        width: 310px;
        bottom: 2%;
        right: -45px;
        transform: rotate(8deg);
    }

    @media (max-width: 1050px) {
        .artifact-layer { display: none; }
    }

    .top-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 1.25rem;
        border-bottom: 1px solid rgba(26, 26, 26, 0.1);
        margin-bottom: 5rem;
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #4A4A4A;
    }
    .top-nav-brand {
        font-weight: 700;
        color: #1A1A1A;
        letter-spacing: 0.14em;
    }

    .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 12px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #5C040E;
        margin-bottom: 1.25rem;
    }
    .eyebrow::after {
        content: "";
        display: inline-block;
        width: 36px;
        height: 1px;
        background-color: #5C040E;
        opacity: 0.55;
    }

    .hero-wrap {
        text-align: center;
        max-width: 680px;
        margin: 0 auto 2.5rem auto;
        padding: 3rem 1.5rem 0 1.5rem;
    }
    .hero-title {
        font-size: 4.2rem;
        font-weight: 700;
        line-height: 1.02;
        letter-spacing: -0.04em;
        color: #161616;
        margin: 0 0 1.5rem 0;
        text-align: center;
    }
    .hero-sub {
        font-size: 1.08rem;
        font-weight: 400;
        line-height: 1.55;
        color: #4A4A4A;
        max-width: 500px;
        margin: 0 auto;
        text-align: center !important;
    }

    .form-card {
        background-color: #FAF9F5;
        border: 1px solid rgba(26, 26, 26, 0.12);
        padding: 3rem 3.25rem 2.75rem 3.25rem;
        position: relative;
        max-width: 660px;
        margin: 0 auto;
    }
    .form-card::before, .form-card::after {
        content: "";
        position: absolute;
        width: 14px;
        height: 14px;
        border-color: rgba(26, 26, 26, 0.35);
        border-style: solid;
    }
    .form-card::before { top: -1px; left: -1px; border-width: 1px 0 0 1px; }
    .form-card::after { bottom: -1px; right: -1px; border-width: 0 1px 1px 0; }

    .form-title {
        font-size: 2.65rem;
        font-weight: 700;
        line-height: 1.06;
        letter-spacing: -0.035em;
        color: #161616;
        margin: 0 0 0.85rem 0;
    }
    .form-sub {
        font-size: 0.92rem;
        line-height: 1.55;
        color: #555555;
        margin-bottom: 2.25rem;
    }

    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {
        font-family: 'Inter', sans-serif !important;
        font-size: 0.68rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.11em !important;
        text-transform: uppercase !important;
        color: #4F4F4F !important;
        margin-bottom: 0.35rem !important;
    }

    [data-testid="stTextInput"] input {
        background-color: #FFFFFF !important;
        border: 1px solid rgba(26, 26, 26, 0.18) !important;
        border-radius: 2px !important;
        color: #161616 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.92rem !important;
        padding: 0.65rem 0.8rem !important;
        box-shadow: none !important;
    }
    [data-testid="stTextInput"] input:focus {
        border-color: #5C040E !important;
        outline: none !important;
        box-shadow: none !important;
    }

    div.stButton > button {
        background-color: #5C040E !important;
        color: #FAF9F5 !important;
        border: none !important;
        border-radius: 2px !important;
        padding: 0.85rem 2rem !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.16em !important;
        text-transform: uppercase !important;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #46030B !important;
        color: #FFFFFF !important;
    }

    .back-btn div.stButton > button {
        background-color: transparent !important;
        color: #4A4A4A !important;
        border: 1px solid rgba(26, 26, 26, 0.2) !important;
        padding: 0.45rem 1rem !important;
        font-size: 0.7rem !important;
        width: auto !important;
    }

    .result-box {
        margin-top: 1.75rem;
        padding: 1.5rem;
        background-color: #F4F1EA;
        border-left: 3px solid #5C040E;
        margin-bottom: 1rem;
    }
    .result-label {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #5C040E;
        margin-bottom: 0.25rem;
    }
    .result-value {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #161616;
    }
    .stProgress > div > div > div > div {
        background-color: #5C040E !important;
    }
    .meta-footer {
        text-align: center;
        font-size: 0.72rem;
        letter-spacing: 0.06em;
        color: #7A7A7A;
        margin-top: 1.25rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Load artifact images ---
amphora_b64 = img_to_b64("assets/amphora.png")
bronze_b64 = img_to_b64("assets/bronze.png")
shard_b64 = img_to_b64("assets/shard.png")
sculpture_b64 = img_to_b64("assets/sculpture.png")

# ==========================================
# PAGE 1: WELCOME LANDING SCREEN
# ==========================================
if st.session_state.page == "welcome":
    artifact_html = '<div class="artifact-layer">'
    if amphora_b64:
        artifact_html += f'<img src="data:image/png;base64,{amphora_b64}" class="p1-amphora" />'
    if sculpture_b64:
        artifact_html += f'<img src="data:image/png;base64,{sculpture_b64}" class="p1-sculpture" />'
    if shard_b64:
        artifact_html += f'<img src="data:image/png;base64,{shard_b64}" class="p1-shard" />'
    artifact_html += '</div>'
    st.markdown(artifact_html, unsafe_allow_html=True)

    st.markdown("""
        <div class="top-nav">
            <span class="top-nav-brand">ARTIFACT ORIGIN</span>
            <span>Archival Database &nbsp;·&nbsp; Predictive Engine</span>
        </div>
        <div class="hero-wrap">
            <div class="eyebrow">ARTIFACT ORIGIN</div>
            <h1 class="hero-title">Discover the origin<br>of any artifact.</h1>
            <p class="hero-sub">
                Analyze materials, periods, and proportions to predict an object's
                most likely country of origin.
            </p>
        </div>
    """, unsafe_allow_html=True)

    _, col_c, _ = st.columns([1.4, 1, 1.4])
    with col_c:
        if st.button("START PREDICTION  →"):
            st.session_state.page = "predict"
            st.rerun()

    st.markdown(
        '<div class="meta-footer">Methodology &nbsp;·&nbsp; 2D & 3D Museum Records &nbsp;·&nbsp; Classification</div>',
        unsafe_allow_html=True,
    )

# ==========================================
# PAGE 2: PREDICTION FORM (BLANK INPUTS)
# ==========================================
elif st.session_state.page == "predict":
    artifact_html = '<div class="artifact-layer">'
    if amphora_b64:
        artifact_html += f'<img src="data:image/png;base64,{amphora_b64}" class="p2-amphora" />'
    if shard_b64:
        artifact_html += f'<img src="data:image/png;base64,{shard_b64}" class="p2-shard" />'
    if bronze_b64:
        artifact_html += f'<img src="data:image/png;base64,{bronze_b64}" class="p2-bronze" />'
    artifact_html += '</div>'
    st.markdown(artifact_html, unsafe_allow_html=True)

    st.markdown('<div class="back-btn">', unsafe_allow_html=True)
    if st.button("← Back"):
        st.session_state.page = "welcome"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    _, center, _ = st.columns([0.18, 0.64, 0.18])
    with center:
        st.markdown("""
            <div class="form-card">
                <div class="eyebrow">ARTIFACT ORIGIN</div>
                <h2 class="form-title">Where is this<br>artifact from?</h2>
                <p class="form-sub">
                    Describe what you know about an object. The model reads the material,
                    period and proportions, then names the most likely country.
                </p>
        """, unsafe_allow_html=True)

        material = st.text_input("Material", value="", placeholder="")
        period = st.text_input("Period or style", value="", placeholder="")

        c1, c2 = st.columns(2)
        y0_raw = c1.text_input("Earliest year (negative = BCE)", value="", placeholder="")
        y1_raw = c2.text_input("Latest year (negative = BCE)", value="", placeholder="")

        c1, c2, c3 = st.columns(3)
        len_raw = c1.text_input("Length, cm (0 = unknown)", value="", placeholder="")
        wid_raw = c2.text_input("Width, cm (0 = unknown)", value="", placeholder="")
        hei_raw = c3.text_input("Height, cm (0 = unknown)", value="", placeholder="")

        st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

        if st.button("PREDICT"):
            def to_float(val, default=0.0):
                try:
                    return float(val.strip()) if val.strip() != "" else default
                except ValueError:
                    return default

            y0 = to_float(y0_raw, 0.0)
            y1 = to_float(y1_raw, y0)
            length = to_float(len_raw, 0.0)
            width = to_float(wid_raw, 0.0)
            height = to_float(hei_raw, 0.0)

            if width <= 0 and height <= 0:
                st.error("Please enter at least a width or a height.")
            else:
                top = predict(material, period, y0, y1, length, width, height)
                st.markdown(f"""
                    <div class="result-box">
                        <div class="result-label">Most Likely Country of Origin</div>
                        <div class="result-value">{top.index[0]}</div>
                    </div>
                """, unsafe_allow_html=True)
                for country, p in top.items():
                    st.progress(float(p), text=f"{country}: {p:.1%}")

        st.markdown('<div class="meta-footer">Student machine learning project. Predictions can be wrong.</div></div>', unsafe_allow_html=True)
