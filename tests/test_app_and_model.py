"""Smoke tests: run with `pytest`."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]


def test_artifacts_and_inference():
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    model = keras.models.load_model(ROOT / "models" / "seeds_model.keras")
    scaler = joblib.load(ROOT / "models" / "scaler.joblib")
    x = np.array([[meta["feature_means"][f] for f in meta["features"]]], dtype="float32")
    p = model.predict(scaler.transform(x), verbose=0)
    assert p.shape == (1, 3) and abs(p.sum() - 1) < 1e-4


def test_streamlit_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
