import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Artifact Origin Predictor", page_icon="🏺")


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


st.title("🏺 Where is this artifact from?")
st.write("Enter what you know about an artifact and the model will guess its country of origin.")

with st.form("artifact"):
    material = st.text_input("Material", placeholder="woodblock print")
    period = st.text_input("Period or style", placeholder="Edo")

    c1, c2 = st.columns(2)
    y0 = c1.number_input("Earliest year (negative = BCE)", -10000, 2026, 1800)
    y1 = c2.number_input("Latest year (negative = BCE)", -10000, 2026, 1850)

    c1, c2, c3 = st.columns(3)
    length = c1.number_input("Length, cm (0 = unknown)", 0.0, 1000.0, 0.0)
    width = c2.number_input("Width, cm (0 = unknown)", 0.0, 1000.0, 25.0)
    height = c3.number_input("Height, cm (0 = unknown)", 0.0, 1000.0, 37.0)

    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    if width <= 0 and height <= 0:
        st.error("Please enter at least a width or a height.")
    else:
        top = predict(material, period, y0, y1, length, width, height)
        st.subheader(f"Most likely: {top.index[0]}")
        for country, p in top.items():
            st.progress(float(p), text=f"{country}: {p:.1%}")

st.caption("Student machine learning project. Predictions can be wrong.")
