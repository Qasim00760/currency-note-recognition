"""Streamlit app: recognise Afghani and Pakistani banknotes from a photo."""
from __future__ import annotations

import random
from pathlib import Path

import streamlit as st
from PIL import Image

from utils.data import discover
from utils.model import load_checkpoint, predict

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "model.pth"
DATA_DIR = ROOT / "dataset"
LOW_CONFIDENCE = 0.50
SYMBOL = {"Afghani": "AFN", "PKR": "Rs"}

st.set_page_config(page_title="Currency Note Recognition", page_icon="💵", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .result {border: 2px solid #1f6f50; border-radius: 14px; padding: 1.2rem 1.4rem; background: #f3faf6;}
    .result.low {border-color: #b7791f; background: #fffaf0;}
    .result .currency {font-size: 1rem; color: #35524a; margin: 0;}
    .result .value {font-size: 3.2rem; font-weight: 700; color: #123d2e; line-height: 1.1; margin: .2rem 0;}
    .result .conf {font-size: .95rem; color: #35524a; margin: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_checkpoint(MODEL_PATH)


@st.cache_data
def sample_paths():
    if not DATA_DIR.exists():
        return {}
    by_label = {}
    for s in discover(DATA_DIR):
        by_label.setdefault(s.label, []).append(str(s.path))
    return by_label


def show_result(preds):
    best = preds[0]
    low = best["confidence"] < LOW_CONFIDENCE
    st.markdown(
        f"""
        <div class="result {'low' if low else ''}">
          <p class="currency">{best['currency_name']}</p>
          <p class="value">{SYMBOL.get(best['currency'], '')} {best['value']:,}</p>
          <p class="conf">Confidence {best['confidence']:.0%}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if low:
        st.warning("The model is not sure about this one. Retake the photo with the whole note in frame, flat and well lit.")
    st.markdown("**Top 3 predictions**")
    for p in preds:
        st.progress(p["confidence"], text=f"{p['currency']} {p['value']:,}  ({p['confidence']:.1%})")


model, ckpt = get_model()
classes = ckpt["classes"]
metrics = ckpt.get("metrics", {})

st.title("Currency Note Recognition")
st.write("Upload or take a photo of an Afghani or Pakistani banknote. The app tells you the currency and its value.")

with st.sidebar:
    st.header("About the model")
    st.write(f"Fine-tuned **{ckpt['arch']}** (ImageNet weights) on 263 scanned notes, 13 classes.")
    st.write("Afghani: 10, 20, 50, 100, 500, 1000")
    st.write("PKR: 10, 20, 50, 100, 500, 1000, 5000")
    if "holdout_accuracy" in metrics:
        st.metric("Held-out accuracy", f"{metrics['holdout_accuracy']:.1%}")
    st.caption("Works best when the whole note fills most of the photo. It was trained on flat scans, so busy backgrounds and folded notes lower accuracy.")

left, right = st.columns([1.1, 1], gap="large")

with left:
    source = st.radio("Image source", ["Upload", "Camera", "Try a sample"], horizontal=True)
    image = None
    if source == "Upload":
        f = st.file_uploader("Banknote photo", type=["jpg", "jpeg", "png", "webp"])
        if f:
            image = Image.open(f)
    elif source == "Camera":
        f = st.camera_input("Point the camera at the note")
        if f:
            image = Image.open(f)
    else:
        samples = sample_paths()
        if samples:
            label = st.selectbox("Note", list(samples), format_func=lambda l: l.replace("_", " "))
            if st.button("Pick a random photo of this note") or "sample" not in st.session_state or st.session_state.get("sample_label") != label:
                st.session_state.sample = random.choice(samples[label])
                st.session_state.sample_label = label
            image = Image.open(st.session_state.sample)
            st.caption("Sample photos come from the training data, so they are easier than your own photos.")
        else:
            st.info("Sample images are not available in this deployment.")
    if image is not None:
        preview = image.copy()
        preview.thumbnail((900, 420))  # keep tall photos from pushing the result off screen
        st.image(preview)

with right:
    if image is None:
        st.info("Add a photo on the left to see the prediction.")
    else:
        with st.spinner("Recognising..."):
            preds = predict(model, classes, image, top_k=3)
        show_result(preds)
