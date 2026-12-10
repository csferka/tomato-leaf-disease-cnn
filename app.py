"""Plant Leaf Disease Detection - Streamlit UI.

Run from inside the CNN folder:
    python -m streamlit run app.py

The app only loads the saved CNN (models/leaf_cnn.keras) and runs inference.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.artifacts import ArtifactsMissingError  # noqa: E402
from src.data import InvalidImageError, open_image  # noqa: E402
from src.predict import LeafPredictor  # noqa: E402
from src.ui_style import badge, inject_css, note, page_header, prob_bars, result_card, section_label  # noqa: E402

st.set_page_config(page_title="Plant Leaf Disease Detection", page_icon="🍃", layout="wide")
inject_css()
page_header("Plant Leaf Disease Detection", "Upload a leaf image to detect visible signs of disease.")


@st.cache_resource(show_spinner="Loading trained CNN…")
def load_predictor(models_dir: str) -> LeafPredictor:
    return LeafPredictor(Path(models_dir))


@st.cache_data
def held_out_examples() -> pd.DataFrame:
    """A few TEST-split images (never seen in training), if the dataset is present locally."""
    if not config.SPLIT_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(config.SPLIT_PATH)
    df = df[df["split"] == "test"]
    picks = pd.concat([g.sample(4, random_state=1) for _, g in df.groupby("folder")])
    picks["abs_path"] = [str(config.DATA_DIR / p) for p in picks["path"]]
    picks["label_name"] = picks["label"].map(dict(enumerate(config.CLASS_NAMES)))
    picks["option"] = [f"Test image {i + 1} (true label: {n})" for i, n in enumerate(picks["label_name"])]
    return picks.reset_index(drop=True)


try:
    predictor = load_predictor(str(config.MODELS_DIR))
except ArtifactsMissingError as exc:
    st.warning("No trained model found, so leaf analysis is unavailable.")
    st.code(str(exc), language="text")
    st.stop()
except Exception as exc:
    st.error(f"The trained model could not be loaded: {exc}")
    st.info("Re-train it from the CNN folder with:  python -m src.train")
    st.stop()

st.info(
    "This model was trained on **two classes of tomato leaves only: Healthy and Late blight**. "
    "It cannot diagnose other plants or other diseases — any image will be forced into one of these two classes.",
    icon="ℹ️",
)

left, right = st.columns(2, gap="large")

with left:
    section_label("Leaf image")
    uploaded = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"], key="upload",
                                help="Supported formats: JPG, JPEG, PNG · up to 10 MB")
    note("Supported formats: JPG, JPEG, PNG.")
    examples = held_out_examples()
    sample_choice = None
    if uploaded is None and not examples.empty:
        with st.expander("No photo at hand? Use a held-out test image"):
            sample_choice = st.selectbox("Test image", ["—"] + examples["option"].tolist(), key="sample")
            if sample_choice == "—":
                sample_choice = None

    source, source_name = None, None
    if uploaded is not None:
        source, source_name = uploaded.getvalue(), uploaded.name
    elif sample_choice is not None:
        row = examples[examples["option"] == sample_choice].iloc[0]
        source, source_name = Path(row["abs_path"]).read_bytes(), sample_choice

    preview_ok = False
    if source is not None:
        try:
            img = open_image(source, max_bytes=config.MAX_UPLOAD_MB * 1024 * 1024)
            st.image(img, caption=f"{source_name} · {img.size[0]}×{img.size[1]} px", width="stretch")
            preview_ok = True
        except InvalidImageError as exc:
            st.error(f"Cannot use this file: {exc}")

    analyze = st.button("Analyze Leaf", type="primary", key="analyze", disabled=not preview_ok)

with right:
    section_label("Result")
    if analyze and preview_ok:
        try:
            with st.spinner("Analyzing leaf…"):
                result = predictor.predict(source)
        except InvalidImageError as exc:
            st.error(f"Cannot analyze this file: {exc}")
        else:
            tone = "danger" if result.diseased else "success"
            status = "Diseased" if result.diseased else "Healthy"
            result_card("Predicted class", result.class_name, f"Probability {result.confidence:.1%}", tone=tone,
                        extra_html=f'<div style="margin-top:.5rem">{badge(status, tone)}</div>')
            colors = {"Healthy": "#16a34a", "Late blight": "#dc2626"}
            prob_bars([(name, p, colors.get(name, "#2563eb")) for name, p in result.probabilities.items()])
            if result.uncertain:
                st.warning(
                    f"The model is not confident (top probability below {config.UNCERTAIN_BELOW:.0%}). "
                    "The photo may be unclear, or it may not show a tomato leaf of the trained kinds."
                )
            if result.diseased:
                st.markdown("The network found visual patterns it associates with **late blight** "
                            "(dark, water-soaked lesions). Confirm with an expert before acting.")
            else:
                st.markdown("The network found **no visual patterns of late blight** on this leaf. "
                            "Other diseases are not covered by this model.")
    else:
        st.markdown('<div class="card"><div class="card-sub">Upload an image and click <b>Analyze Leaf</b> '
                    "to see the prediction.</div></div>", unsafe_allow_html=True)
    note("Field photos (different lighting, backgrounds, several leaves) may differ from the lab-style "
         "training images, and accuracy can drop on them.")

st.divider()
m = predictor.metadata["metrics"]["test"]
note(f"Model: CNN trained from scratch on PlantVillage tomato leaves ({predictor.img_size}×{predictor.img_size} px input) · "
     f"held-out test set ({m['n']} images, grouped so no leaf appears in both training and test): accuracy "
     f"{m['accuracy']:.1%}. Dataset licence: CC BY-SA 3.0. Not a substitute for expert diagnosis.")
