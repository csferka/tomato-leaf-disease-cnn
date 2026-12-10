"""Headless UI tests with Streamlit's AppTest (runs app.py like a browser session)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.artifacts import artifact_paths
from src.predict import LeafPredictor

APP = str(Path(__file__).resolve().parents[1] / "app.py")
ready = artifact_paths()["model"].exists() and config.SPLIT_PATH.exists()


@pytest.mark.skipif(not ready, reason="Train the model first.")
def test_app_analyzes_held_out_image_with_real_model():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    options = at.selectbox(key="sample").options
    choice = next(o for o in options if "Late blight" in o)
    at.selectbox(key="sample").set_value(choice).run()
    assert not at.exception and not at.error
    at.button(key="analyze").click().run()
    assert not at.exception, at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "Predicted class" in page

    # Displayed probability must equal the real model's output for the same file.
    import pandas as pd
    df = pd.read_csv(config.SPLIT_PATH)
    df = df[df["split"] == "test"]
    picks = pd.concat([g.sample(4, random_state=1) for _, g in df.groupby("folder")]).reset_index(drop=True)
    idx = options.index(choice) - 1
    expected = LeafPredictor().predict(config.DATA_DIR / picks.iloc[idx]["path"])
    assert f"{expected.confidence:.1%}" in page
    assert expected.class_name in page


def test_app_shows_training_hint_when_model_missing(tmp_path, monkeypatch):
    import src.config as cfg
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("No trained model" in w.value for w in at.warning)
