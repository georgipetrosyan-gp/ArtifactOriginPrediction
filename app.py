import base64
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
# IMAGE LOADING — CACHED FOR PERFORMANCE
# ============================================================

@st.cache_data(show_spinner=False)
def img_to_b64(rel_path):

    image_path = Path(__file__).parent / rel_path

    if not image_path.exists():
        return None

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
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap'
    );

    :root {
        --paper: #F5F3ED;
        --card: #FBFAF6;
        --ink: #171917;
        --muted: #62645F;
        --line: rgba(36, 39, 34, 0.16);
        --wine: #650B16;
        --wine-hover: #4E0710;
    }

    html, body, .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: var(--paper) !important;
        color: var(--ink) !important;
        font-family: 'Inter', sans-serif !important;
    }

    [data-testid="stAppViewContainer"] {
        background-image:
            linear-gradient(
                to right,
                rgba(52, 54, 48, 0.055) 1px,
                transparent 1px
            ),
            linear-gradient(
                to bottom,
                rgba(52, 54, 48, 0.055) 1px,
                transparent 1px
            ) !important;

        background-size: 205px 205px !important;
    }

    #MainMenu,
    footer,
    header,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        visibility: hidden !important;
        height: 0 !important;
    }

    .block-container {
        max-width: 100% !important;
        padding: 0 6.25vw 3.5rem !important;
        position: relative;
        z-index: 2;
    }

    /* ========================================
       DECORATIVE ARTIFACTS
    ======================================== */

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
        height: auto;
        object-fit: contain;
        filter: drop-shadow(
            0 22px 27px rgba(30, 24, 16, 0.18)
        );
    }

    /* Landing page */

    .p1-amphora {
        width: clamp(245px, 22vw, 360px);
        top: 15%;
        left: -76px;
        transform: rotate(9deg);
    }

    .p1-sculpture {
        width: clamp(250px, 22vw, 365px);
        bottom: 5%;
        right: -68px;
        transform: rotate(-4deg);
    }

    .p1-shard {
        width: clamp(230px, 19vw, 310px);
        bottom: -75px;
        left: 18vw;
        transform: rotate(-6deg);
    }

    /* Prediction page */

    .p2-amphora {
        width: clamp(250px, 21vw, 340px);
        top: 26%;
        left: -55px;
        transform: rotate(-12deg);
    }

    .p2-shard {
        width: clamp(190px, 16vw, 260px);
        bottom: 9%;
        left: 9vw;
        transform: rotate(-12deg);
    }

    .p2-bronze {
        width: clamp(260px, 21vw, 345px);
        bottom: 8%;
        right: -58px;
        transform: rotate(7deg);
    }

    /* ========================================
       NAVIGATION
    ======================================== */

    .top-nav {
        width: 100vw;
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

    /* ========================================
       TYPOGRAPHY
    ======================================== */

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

    /* ========================================
       LANDING PAGE
    ======================================== */

    .hero-wrap {
        max-width: 850px;
        margin: 7.2rem auto 2.5rem;
        padding: 0 1.5rem;
        text-align: center;
    }

    .hero-title {
        color: var(--ink);

        font-size: clamp(3.4rem, 5.6vw, 5.25rem);
        font-weight: 800;
        line-height: 1.02;
        letter-spacing: -0.055em;

        margin: 0 0 1.55rem;
        text-align: center;
    }

    .hero-sub {
        max-width: 600px;
        margin: 0 auto;

        color: var(--muted);

        font-size: 1.12rem;
        font-weight: 400;
        line-height: 1.65;

        text-align: center;
    }

    /* ========================================
       BUTTONS
    ======================================== */

    div.stButton > button {
        min-height: 53px;

        background: var(--wine) !important;
        color: #FBFAF6 !important;

        border: 1px solid var(--wine) !important;
        border-radius: 6px !important;

        padding: 0.85rem 1.7rem !important;

        font-family: 'Inter', sans-serif !important;
        font-size: 0.84rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.07em !important;
        text-transform: uppercase !important;

        box-shadow: none !important;
        transition: background 140ms ease;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {

        background: var(--wine-hover) !important;
        border-color: var(--wine-hover) !important;
        color: #FFFFFF !important;
    }

    /* ========================================
       PREDICTION CARD
    ======================================== */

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

    .form-title {
        color: var(--ink);

        font-size: clamp(2.4rem, 3.2vw, 3rem);
        font-weight: 800;
        line-height: 1.04;
        letter-spacing: -0.05em;

        margin: 0 0 0.95rem;
    }

    .form-sub {
        max-width: 540px;

        color: var(--muted);

        font-size: 0.98rem;
        line-height: 1.65;

        margin: 0 0 2rem;
    }

    /* ========================================
       FORM INPUTS
    ======================================== */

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

    /* ========================================
       BACK BUTTON
    ======================================== */

    .back-btn div.stButton > button {

        min-height: 36px !important;

        background: rgba(251, 250, 246, 0.72) !important;
        color: #4F514C !important;

        border: 1px solid rgba(39, 41, 36, 0.19) !important;
        border-radius: 3px !important;

        padding: 0.35rem 0.9rem !important;

        font-size: 0.68rem !important;
        letter-spacing: 0.04em !important;

        width: auto !important;
    }

    /* ========================================
       RESULTS
    ======================================== */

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

    /* ========================================
       FOOTER
    ======================================== */

    .meta-footer {
        color: #777972;

        font-size: 0.73rem;
        letter-spacing: 0.025em;

        text-align: center;
        margin-top: 1.25rem;
    }

    /* ========================================
       RESPONSIVE DESIGN
    ======================================== */

    @media (max-width: 1050px) {

        .artifact-layer {
            opacity: 0.22;
        }

        .p1-amphora,
        .p1-sculpture,
        .p1-shard,
        .p2-amphora,
        .p2-shard,
        .p2-bronze {
            max-width: 28vw;
        }

        .hero-wrap {
            margin-top: 5rem;
        }
    }

    @media (max-width: 720px) {

        .block-container {
            padding: 0 1rem 2rem !important;
        }

        .top-nav {
            width: calc(100% + 2rem);
            margin-left: -1rem;
            padding: 0 1rem;
            min-height: 62px;
        }

        .top-nav-brand {
            font-size: 0.95rem;
        }

        .nav-links {
            gap: 10px;
            font-size: 0.68rem;
        }

        .nav-links span:nth-child(2),
        .nav-links span:nth-child(3) {
            display: none;
        }

        .hero-wrap {
            margin-top: 4rem;
            padding: 0 0.5rem;
        }

        .hero-title {
            font-size: clamp(2.7rem, 11vw, 4rem);
        }

        .hero-sub {
            font-size: 0.98rem;
        }

        [data-testid="stVerticalBlockBorderWrapper"] > div {
            padding: 1.4rem 1rem 1.25rem !important;
        }

        .form-title {
            font-size: 2.25rem;
        }

        .artifact-layer {
            opacity: 0.12;
        }
    }

    </style>
    """,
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

    st.markdown(
        artifact_html,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="top-nav">

            <span class="top-nav-brand">
                ARTIFACT ORIGIN
            </span>

            <div class="nav-links">
                <span>Collection</span>
                <span>About</span>
                <span>Contact</span>
                <span>Sign In</span>
            </div>

        </div>

        <div class="hero-wrap">

            <div class="eyebrow">
                ARTIFACT ORIGIN
            </div>

            <h1 class="hero-title">
                Discover the origin<br>
                of any artifact.
            </h1>

            <p class="hero-sub">
                Analyze materials, periods, and proportions to predict
                an object's most likely country of origin.
            </p>

        </div>
        """,
        unsafe_allow_html=True,
    )

    empty_left, button_column, empty_right = st.columns(
        [1.4, 1, 1.4]
    )

    with button_column:

        if st.button("START PREDICTION  →"):

            st.session_state.page = "predict"
            st.rerun()

    st.markdown(
        """
        <div class="meta-footer">
            Methodology &nbsp;·&nbsp;
            Archival Database &nbsp;·&nbsp;
            Documentation
        </div>
        """,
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

    st.markdown(
        artifact_html,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="back-btn">',
        unsafe_allow_html=True
    )

    if st.button("← Back"):

        st.session_state.page = "welcome"
        st.rerun()

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

    empty_left, center, empty_right = st.columns(
        [0.8, 2.4, 0.8]
    )

    with center:

        with st.container(border=True):

            st.markdown(
                """
                <div class="eyebrow">
                    ARTIFACT ORIGIN
                </div>

                <h2 class="form-title">
                    Where is this<br>
                    artifact from?
                </h2>

                <p class="form-sub">
                    Describe what you know about an object. The model reads
                    the material, period and proportions, then names the
                    most likely country.
                </p>
                """,
                unsafe_allow_html=True,
            )

            # The form prevents reruns while the user types.
            # The app processes the inputs only after PREDICT is clicked.

            with st.form(
                "prediction_form",
                clear_on_submit=False
            ):

                material = st.text_input(
                    "Material",
                    value=""
                )

                period = st.text_input(
                    "Period or style",
                    value=""
                )

                col1, col2 = st.columns(2)

                with col1:
                    y0_raw = st.text_input(
                        "Earliest year (negative = BCE)",
                        value=""
                    )

                with col2:
                    y1_raw = st.text_input(
                        "Latest year (negative = BCE)",
                        value=""
                    )

                col1, col2, col3 = st.columns(3)

                with col1:
                    len_raw = st.text_input(
                        "Length, cm (0 = unknown)",
                        value=""
                    )

                with col2:
                    wid_raw = st.text_input(
                        "Width, cm (0 = unknown)",
                        value=""
                    )

                with col3:
                    hei_raw = st.text_input(
                        "Height, cm (0 = unknown)",
                        value=""
                    )

                submitted = st.form_submit_button(
                    "PREDICT",
                    use_container_width=True
                )

            # ====================================================
            # PREDICTION
            # ====================================================

            if submitted:

                y0 = to_float(y0_raw, 0.0)
                y1 = to_float(y1_raw, y0)

                length = to_float(len_raw, 0.0)
                width = to_float(wid_raw, 0.0)
                height = to_float(hei_raw, 0.0)

                if width <= 0 and height <= 0:

                    st.error(
                        "Please enter at least a width or a height."
                    )

                else:

                    top = predict(
                        material,
                        period,
                        y0,
                        y1,
                        length,
                        width,
                        height
                    )

                    st.markdown(
                        f"""
                        <div class="result-box">

                            <div class="result-label">
                                Most Likely Country of Origin
                            </div>

                            <div class="result-value">
                                {top.index[0]}
                            </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    for country, probability in top.items():

                        st.progress(
                            float(probability),
                            text=f"{country}: {probability:.1%}"
                        )

            st.markdown(
                """
                <div class="meta-footer">
                    Student machine learning project.
                    Predictions can be wrong.
                </div>
                """,
                unsafe_allow_html=True
            )
