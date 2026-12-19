import re
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Artifact Origin", page_icon="🏺", layout="centered")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300;9..144,400&family=Inter:wght@400;500&display=swap');

:root {
    --ink: #1c1917;
    --muted: #8a847c;
    --line: #e4dfd7;
    --paper: #faf8f5;
    --accent: #b4532a;
}

/* strip the default chrome */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.stApp { background: var(--paper); }
html, body, .stApp, .stApp p, .stApp label, .stApp input {
    font-family: 'Inter', -apple-system, sans-serif;
    color: var(--ink);
}
.block-container { max-width: 620px; padding-top: 5.5rem; padding-bottom: 4rem; }

/* header */
.eyebrow {
    font-size: .72rem; letter-spacing: .24em; text-transform: uppercase;
    color: var(--accent); margin-bottom: 1.2rem;
}
.stApp h1.headline {
    font-family: 'Fraunces', Georgia, serif !important; font-weight: 300 !important;
    font-size: 3.2rem; line-height: 1.04; letter-spacing: -.025em;
    margin: 0 0 1.2rem; padding: 0;
}
.stApp p.lede {
    color: var(--muted); font-size: 1.02rem; line-height: 1.65;
    max-width: 29rem; margin-bottom: 3.2rem;
}

/* form: no box, hairline inputs */
div[data-testid="stForm"] { border: none; padding: 0; background: transparent; }
[data-testid="stWidgetLabel"] p {
    font-size: .68rem !important; letter-spacing: .16em; text-transform: uppercase;
    color: var(--muted) !important;
}
div[data-testid="stTextInputRootElement"], div[data-testid="stNumberInputContainer"],
div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background: transparent !important; border: none !important; box-shadow: none !important;
    border-bottom: 1px solid var(--line) !important; border-radius: 0 !important;
    transition: border-color .25s;
}
div[data-testid="stTextInputRootElement"]:focus-within,
div[data-testid="stNumberInputContainer"]:focus-within { border-bottom-color: var(--ink) !important; }
.stApp input {
    background: transparent !important; font-size: 1.08rem !important;
    padding-left: 0 !important;
}
.stApp input::placeholder { color: #c9c3ba !important; }
button[data-testid="stNumberInputStepUp"],
button[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"],
[data-testid="stNumberInputStepDown"] { display: none; }

/* button */
[data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
[data-testid="stFormSubmitButton"] { width: 100% !important; }
[data-testid="stFormSubmitButton"] button {
    width: 100% !important; margin-top: 1.4rem; padding: .95rem 0;
    background: var(--ink) !important; border: none !important; border-radius: 999px;
    transition: background .3s, transform .3s;
}
[data-testid="stFormSubmitButton"] button p {
    color: var(--paper) !important; font-size: .74rem !important;
    letter-spacing: .24em; text-transform: uppercase;
}
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stFormSubmitButton"] button:focus { background: var(--accent) !important; border: none !important; transform: translateY(-1px); }

/* result */
.result {
    margin-top: 3.6rem; padding-top: 2.6rem; border-top: 1px solid var(--line);
    animation: rise .8s ease both;
}
.result .label {
    font-size: .68rem; letter-spacing: .24em; text-transform: uppercase; color: var(--muted);
}
.result .top {
    font-family: 'Fraunces', Georgia, serif; font-weight: 300;
    font-size: 3.5rem; line-height: 1.04; letter-spacing: -.025em; margin: .7rem 0 .4rem;
}
.result .conf { color: var(--accent); font-size: .92rem; margin-bottom: 2.6rem; }
.row {
    display: grid; grid-template-columns: 9rem 1fr 3.6rem; gap: 1rem;
    align-items: center; padding: .6rem 0; font-size: .93rem;
}
.track { position: relative; height: 2px; background: var(--line); }
.fill {
    position: absolute; left: 0; top: 0; height: 2px; background: var(--ink);
    animation: grow 1.1s cubic-bezier(.2,.7,.2,1) both;
}
.row.first .fill { background: var(--accent); }
.pct { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.foot { margin-top: 5rem; font-size: .75rem; color: var(--muted); letter-spacing: .02em; }

@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { width: 0; } }

@media (max-width: 640px) {
    .headline { font-size: 2.4rem; }
    .result .top { font-size: 2.6rem; }
    .row { grid-template-columns: 6.5rem 1fr 3.2rem; }
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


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
    dims = {k: (v if v > 0 else np.nan)
            for k, v in {"length": length, "width": width, "height": height}.items()}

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


def render_result(top):
    rows = "".join(
        f'<div class="row{" first" if i == 0 else ""}">'
        f'<span>{escape(str(country))}</span>'
        f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div></div>'
        f'<span class="pct">{p:.1%}</span></div>'
        for i, (country, p) in enumerate(top.items())
    )
    st.markdown(
        f'<div class="result">'
        f'<div class="label">Most likely origin</div>'
        f'<div class="top">{escape(str(top.index[0]))}</div>'
        f'<div class="conf">{top.iloc[0]:.1%} confidence</div>'
        f'{rows}</div>',
        unsafe_allow_html=True,
    )


st.markdown(
    '<div class="eyebrow">Artifact Origin</div>'
    '<h1 class="headline">Where is this<br>artifact from?</h1>'
    '<p class="lede">Describe what you know about an object. '
    'The model reads the material, period and proportions, then names the most likely country.</p>',
    unsafe_allow_html=True,
)

with st.form("artifact", border=False):
    material = st.text_input("Material", placeholder="woodblock print")
    period = st.text_input("Period or style", placeholder="Edo")

    c1, c2 = st.columns(2, gap="large")
    y0 = c1.number_input("Earliest year (negative = BCE)", -10000, 2026, 1800)
    y1 = c2.number_input("Latest year (negative = BCE)", -10000, 2026, 1850)

    c1, c2, c3 = st.columns(3, gap="large")
    length = c1.number_input("Length, cm (0 = unknown)", 0.0, 1000.0, 0.0)
    width = c2.number_input("Width, cm (0 = unknown)", 0.0, 1000.0, 25.0)
    height = c3.number_input("Height, cm (0 = unknown)", 0.0, 1000.0, 37.0)

    submitted = st.form_submit_button("Predict")

if submitted:
    if width <= 0 and height <= 0:
        st.error("Please enter at least a width or a height.")
    else:
        render_result(predict(material, period, y0, y1, length, width, height))

st.markdown(
    '<div class="foot">A student machine learning project. Predictions can be wrong.</div>',
    unsafe_allow_html=True,
)
