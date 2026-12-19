import base64
import re
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Artifact Origin", page_icon="🏺", layout="centered")

page = st.query_params.get("page", "home")
if page not in ("home", "predict"):
    page = "home"


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "model.joblib")


@st.cache_data
def art(name):
    data = (Path(__file__).parent / "assets" / f"{name}.webp").read_bytes()
    return "data:image/webp;base64," + base64.b64encode(data).decode()


# ---------------------------------------------------------------- design
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');

:root {
    --paper: #f4f2ed;
    --card: #fbfaf7;
    --ink: #151515;
    --soft: #4a4640;
    --muted: #7d776e;
    --line: #dcd7cd;
    --mark: #b8b0a2;
    --wine: #650b17;
    --wine-dark: #45060f;
}

/* strip the default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}
html { background: radial-gradient(ellipse at 50% 40%, #f8f6f2 0%, #f1eee8 100%) fixed, #f4f2ed; }
body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }
.stApp { color: var(--ink); }
[data-testid="stElementContainer"]:has(.deco) { display: contents; }
.stApp a { text-decoration: none; }

/* top bar */
.nav {
    position: fixed; top: 0; left: 0; right: 0; height: 64px; z-index: 50;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 6.2%; border-bottom: 1px solid var(--line);
    background: rgba(244,242,237,.88); backdrop-filter: blur(6px);
}
.stApp .nav .brand {
    color: var(--ink); font-weight: 800; font-size: 1.12rem;
    letter-spacing: .16em; text-transform: uppercase;
}
.nav .links { display: flex; gap: 2.2rem; }
.stApp .nav .links a {
    color: var(--soft); font-size: .98rem; padding: 4px 0;
    border-bottom: 1px solid transparent; transition: color .2s, border-color .2s;
}
.stApp .nav .links a:hover { color: var(--ink); }
.stApp .nav .links a.on { color: var(--ink); border-bottom-color: var(--wine); }

/* blueprint backdrop */
.deco { position: fixed; inset: 0; z-index: -1; pointer-events: none; overflow: hidden; }
.deco .v, .deco .h { position: absolute; background: var(--line); }
.deco .v { top: 64px; bottom: 0; width: 1px; }
.deco .h { left: 0; right: 0; height: 1px; }
.deco .x {
    position: absolute; width: 26px; height: 26px; margin: -13px 0 0 -13px;
    background:
        linear-gradient(var(--mark), var(--mark)) center / 1px 100% no-repeat,
        linear-gradient(var(--mark), var(--mark)) center / 100% 1px no-repeat;
}
.deco .rh {
    position: absolute; left: 63%; right: 6.2%; bottom: 10%; height: 18px;
    background:
        repeating-linear-gradient(90deg, var(--mark) 0 1px, transparent 1px 14px) bottom / 100% 8px no-repeat,
        repeating-linear-gradient(90deg, var(--mark) 0 1px, transparent 1px 70px) bottom / 100% 16px no-repeat;
}
.deco .rv {
    position: absolute; left: 0; width: 6.2%; max-width: 40px; top: 66%; height: 24%;
    background:
        repeating-linear-gradient(180deg, var(--mark) 0 1px, transparent 1px 14px) left / 8px 100% no-repeat,
        repeating-linear-gradient(180deg, var(--mark) 0 1px, transparent 1px 70px) left / 16px 100% no-repeat;
}
.obj {
    position: fixed; z-index: -1; pointer-events: none;
    background-repeat: no-repeat; background-size: contain; background-position: center;
    filter: drop-shadow(14px 22px 20px rgba(80,52,30,.26));
}

/* shared type */
.stApp .eyebrow {
    display: inline-flex; align-items: center; color: var(--wine);
    font-weight: 600; font-size: .86rem; letter-spacing: .2em; text-transform: uppercase;
}
.stApp .eyebrow::after {
    content: ""; width: 120px; height: 14px; margin-left: 1.1rem;
    background:
        linear-gradient(var(--mark), var(--mark)) left center / 1px 100% no-repeat,
        linear-gradient(var(--mark), var(--mark)) left center / 100% 1px no-repeat;
}
.stApp h1.headline {
    color: var(--ink); font-weight: 800 !important; letter-spacing: -.045em !important;
    line-height: 1.0 !important; padding: 0 !important; text-wrap: balance;
}
.stApp p.lede { color: var(--soft); line-height: 1.55; }
.stApp .finep { color: var(--muted); font-size: .78rem; letter-spacing: .02em; }

@media (max-width: 900px) {
    .obj { display: none; }
    .nav .links { gap: 1.2rem; }
    .deco .rh, .deco .rv { display: none; }
}
</style>
"""

HOME_CSS = """
<style>
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 920px; padding: 21vh 1.5rem 4rem; text-align: center; position: relative;
}
.stApp [data-testid="stMarkdownContainer"] { text-align: center; }
.stApp h1.headline { font-size: clamp(2.3rem, 5.1vw, 5.6rem) !important; margin: 1.6rem auto 1.6rem !important; max-width: 11.5em; }
.stApp p.lede { font-size: clamp(1.02rem, 1.5vw, 1.4rem); max-width: 32em; margin: 0 auto 2.6rem; }
.stApp a.cta {
    display: inline-flex; align-items: center; gap: .8rem;
    background: var(--wine); color: #fff; font-weight: 600; font-size: 1.02rem;
    letter-spacing: .04em; text-transform: uppercase; padding: 1.1rem 2.3rem; border-radius: 6px;
    box-shadow: 0 14px 28px -14px rgba(101,11,23,.7);
    transition: background .25s, transform .25s, box-shadow .25s;
}
.stApp a.cta:hover { background: var(--wine-dark); transform: translateY(-2px); color: #fff; }
.stApp a.cta span { transition: transform .25s; }
.stApp a.cta:hover span { transform: translateX(4px); }
.stApp .finep { margin-top: 1.6rem; }
.o-amphora { left: 0; top: 19%; width: min(15vw, 300px); aspect-ratio: 221 / 411; background-image: url(__AMPHORA__); }
.o-torso   { right: 0; bottom: 8%; width: min(14vw, 280px); aspect-ratio: 221 / 370; background-image: url(__TORSO__); }
.o-bowl    { left: 19vw; bottom: 0; width: min(20vw, 400px); aspect-ratio: 296 / 141; background-image: url(__BOWL__); }
@media (max-width: 900px) { .block-container, [data-testid="stMainBlockContainer"] { padding-top: 22vh; } }
</style>
"""

PREDICT_CSS = """
<style>
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 720px; margin: 5.4rem auto 4rem; padding: 3.3rem 3.4rem 2.8rem;
    background: var(--card); border: 1px solid #d9d3c7; position: relative;
    box-shadow: 0 40px 70px -40px rgba(70,45,25,.35);
}
.block-container::before, [data-testid="stMainBlockContainer"]::before {
    content: ""; position: absolute; inset: -12px; pointer-events: none;
    background:
        linear-gradient(var(--mark), var(--mark)) left 0 top 12px / 24px 1px no-repeat,
        linear-gradient(var(--mark), var(--mark)) left 12px top 0 / 1px 24px no-repeat,
        linear-gradient(var(--mark), var(--mark)) right 0 top 12px / 24px 1px no-repeat,
        linear-gradient(var(--mark), var(--mark)) right 12px top 0 / 1px 24px no-repeat,
        linear-gradient(var(--mark), var(--mark)) left 0 bottom 12px / 24px 1px no-repeat,
        linear-gradient(var(--mark), var(--mark)) left 12px bottom 0 / 1px 24px no-repeat,
        linear-gradient(var(--mark), var(--mark)) right 0 bottom 12px / 24px 1px no-repeat,
        linear-gradient(var(--mark), var(--mark)) right 12px bottom 0 / 1px 24px no-repeat;
}
.stApp h1.headline { font-size: clamp(2.1rem, 3.6vw, 3.3rem) !important; margin: 1.3rem 0 1.1rem !important; }
.stApp p.lede { font-size: 1.04rem; max-width: 30em; margin: 0 0 2.4rem; }

/* form */
div[data-testid="stForm"] { border: none; padding: 0; background: transparent; }
[data-testid="stWidgetLabel"] p {
    font-size: .74rem !important; font-weight: 500; letter-spacing: .1em; text-transform: uppercase;
    color: #3d3934 !important;
}
div[data-testid="stTextInputRootElement"], div[data-testid="stNumberInputContainer"],
div[data-baseweb="input"], div[data-baseweb="base-input"] {
    background: #fff !important; border: 1px solid #d9d2c6 !important; border-radius: 3px !important;
    box-shadow: none !important; transition: border-color .2s;
}
div[data-testid="stTextInputRootElement"]:focus-within,
div[data-testid="stNumberInputContainer"]:focus-within { border-color: var(--wine) !important; }
.stApp input { background: transparent !important; font-size: .98rem !important; color: var(--ink) !important; }
.stApp input::placeholder { color: #bdb6aa !important; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"], button[data-testid="stNumberInputStepDown"] { display: none; }

[data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
[data-testid="stFormSubmitButton"] { width: 100% !important; }
[data-testid="stFormSubmitButton"] button {
    width: 100% !important; margin-top: 1rem; padding: 1rem 0; border: none !important;
    background: var(--wine) !important; border-radius: 4px; transition: background .25s, transform .25s;
}
[data-testid="stFormSubmitButton"] button p {
    color: #fff !important; font-size: .9rem !important; font-weight: 600; letter-spacing: .16em; text-transform: uppercase;
}
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stFormSubmitButton"] button:focus { background: var(--wine-dark) !important; border: none !important; transform: translateY(-1px); }

/* result */
.result { margin-top: 2.6rem; padding-top: 2.2rem; border-top: 1px solid var(--line); animation: rise .8s ease both; }
.result .label { font-size: .72rem; font-weight: 500; letter-spacing: .2em; text-transform: uppercase; color: var(--muted); }
.result .top { font-weight: 800; font-size: clamp(2.2rem, 4vw, 3.4rem); line-height: 1.02; letter-spacing: -.04em; margin: .6rem 0 .3rem; }
.result .conf { color: var(--wine); font-weight: 500; font-size: .95rem; margin-bottom: 2rem; }
.row { display: grid; grid-template-columns: 8.5rem 1fr 3.6rem; gap: 1rem; align-items: center; padding: .55rem 0; font-size: .93rem; }
.track { position: relative; height: 3px; background: #e7e1d5; }
.fill { position: absolute; left: 0; top: 0; height: 3px; background: var(--ink); animation: grow 1.1s cubic-bezier(.2,.7,.2,1) both; }
.row.first .fill { background: var(--wine); }
.pct { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.stApp .finep { margin-top: 2.4rem; }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes grow { from { width: 0; } }

.o-cluster { left: 0; top: 25%; width: min(22vw, 400px); aspect-ratio: 345 / 529; background-image: url(__CLUSTER__); }
.o-vase    { right: 0; top: 44%; width: min(13.5vw, 260px); aspect-ratio: 208 / 350; background-image: url(__VASE__); }

@media (max-width: 900px) {
    .block-container, [data-testid="stMainBlockContainer"] { margin: 5rem .75rem 2rem; padding: 2rem 1.4rem; max-width: none; }
    .row { grid-template-columns: 6.5rem 1fr 3.2rem; }
}
</style>
"""

DECO = (
    '<div class="deco">'
    '<i class="v" style="left:6.2%"></i><i class="v" style="left:25%"></i>'
    '<i class="v" style="left:75%"></i><i class="v" style="left:93.8%"></i>'
    '<i class="h" style="top:9.5%"></i><i class="h" style="top:50%"></i><i class="h" style="top:90%"></i>'
    '<i class="x" style="left:6.2%;top:9.5%"></i><i class="x" style="left:93.8%;top:9.5%"></i>'
    '<i class="x" style="left:6.2%;top:90%"></i><i class="x" style="left:93.8%;top:90%"></i>'
    '<i class="rh"></i><i class="rv"></i>'
    '</div>'
)

NAV = (
    '<div class="nav">'
    '<a class="brand" href="?page=home" target="_self">Artifact Origin</a>'
    '<div class="links">'
    f'<a href="?page=home" target="_self" class="{"on" if page == "home" else ""}">Home</a>'
    f'<a href="?page=predict" target="_self" class="{"on" if page == "predict" else ""}">Predict</a>'
    '</div></div>'
)


def objects(*names):
    return "".join(f'<div class="obj o-{n}"></div>' for n in names)


def with_art(css, **tokens):
    for key, name in tokens.items():
        css = css.replace(f"__{key}__", art(name))
    return css


if page == "home":
    css = BASE_CSS + with_art(HOME_CSS, AMPHORA="amphora", TORSO="torso", BOWL="bowl")
    st.markdown(css + NAV + DECO + objects("amphora", "torso", "bowl"), unsafe_allow_html=True)
    st.markdown(
        '<div class="eyebrow">Artifact Origin</div>'
        '<h1 class="headline">Discover the origin of any artifact.</h1>'
        '<p class="lede">Analyze materials, periods, and proportions to predict an object\'s most likely country of origin.</p>'
        '<a class="cta" href="?page=predict" target="_self">Start prediction <span>&rarr;</span></a>'
        '<div class="finep">A student machine learning project. Predictions can be wrong.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# ---------------------------------------------------------------- predict page
css = BASE_CSS + with_art(PREDICT_CSS, CLUSTER="cluster", VASE="vase")
st.markdown(css + NAV + DECO + objects("cluster", "vase"), unsafe_allow_html=True)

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

with st.form("artifact"):
    material = st.text_input("Material", placeholder="woodblock print")
    period = st.text_input("Period or style", placeholder="Edo")

    c1, c2 = st.columns(2, gap="medium")
    y0 = c1.number_input("Earliest year (negative = BCE)", -10000, 2026, 1800)
    y1 = c2.number_input("Latest year (negative = BCE)", -10000, 2026, 1850)

    c1, c2, c3 = st.columns(3, gap="medium")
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
    '<div class="finep">A student machine learning project. Predictions can be wrong.</div>',
    unsafe_allow_html=True,
)
