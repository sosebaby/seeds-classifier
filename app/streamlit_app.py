"""Streamlit app: interactive inference for the wheat seed classifier."""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"

st.set_page_config(page_title="Wheat Seed Classifier", page_icon="🌾", layout="wide")


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(MODELS / "seeds_model.keras")
    scaler = joblib.load(MODELS / "scaler.joblib")
    meta = json.loads((MODELS / "metadata.json").read_text())
    return model, scaler, meta


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data" / "seeds.csv")
    return df


model, scaler, meta = load_artifacts()
data = load_data()
FEATS = meta["features"]
CLASSES = [meta["classes"][str(i)] for i in range(3)]
class_means = data.groupby("Type")[FEATS].mean()


def predict(df: pd.DataFrame) -> np.ndarray:
    return model.predict(scaler.transform(df[FEATS].values.astype("float32")), verbose=0)


st.title("🌾 Wheat Seed Variety Classifier")
st.caption("Deep learning (Keras MLP) trained on the UCI seeds dataset. Predicts Kama, Rosa or Canadian "
           "from seven geometric kernel measurements.")

tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch prediction (CSV)", "Model & data insights"])

# ---------------------------------------------------------------- single
with tab1:
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Kernel measurements")
        preset = st.selectbox("Start from a typical sample of…", ["Dataset average"] + CLASSES)
        base = (data[FEATS].mean() if preset == "Dataset average"
                else class_means.loc[CLASSES.index(preset) + 1])
        vals = {}
        for f in FEATS:
            lo, hi = meta["feature_ranges"][f]
            pad = (hi - lo) * 0.1
            step = 0.0001 if f == "Compactness" else 0.001
            vals[f] = st.slider(f, float(lo - pad), float(hi + pad), float(base[f]), step=step,
                                key=f"{f}-{preset}")
        row = pd.DataFrame([vals])
        out_of_range = [f for f in FEATS if not meta["feature_ranges"][f][0] <= vals[f] <= meta["feature_ranges"][f][1]]
        if out_of_range:
            st.warning("Outside the training range (less reliable): " + ", ".join(out_of_range))
    with right:
        probs = predict(row)[0]
        top = int(probs.argmax())
        st.subheader(f"Prediction: {CLASSES[top]}")
        st.metric("Confidence", f"{probs[top]:.1%}")
        fig = go.Figure(go.Bar(x=CLASSES, y=probs, text=[f"{p:.1%}" for p in probs], textposition="outside",
                               marker_color=["#2a9d8f" if i == top else "#adb5bd" for i in range(3)]))
        fig.update_layout(yaxis=dict(range=[0, 1.1], title="Probability"), height=320, margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)

        # input vs class averages (standardised so features share one scale)
        z_in = scaler.transform(row[FEATS].values.astype("float32"))[0]
        fig2 = go.Figure()
        for t, name in enumerate(CLASSES, start=1):
            z = scaler.transform(class_means.loc[[t]][FEATS].values.astype("float32"))[0]
            fig2.add_trace(go.Scatter(x=FEATS, y=z, mode="lines+markers", name=f"{name} avg", opacity=0.55))
        fig2.add_trace(go.Scatter(x=FEATS, y=z_in, mode="lines+markers", name="Your input",
                                  line=dict(color="black", width=4)))
        fig2.update_layout(title="Your input vs. variety averages (standardised)", height=340,
                           yaxis_title="z-score", margin=dict(t=50))
        st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------- batch
with tab2:
    st.write("Upload a CSV with these columns: `" + "`, `".join(FEATS) + "`. A `Type` column is ignored.")
    st.download_button("Download example CSV", data[FEATS].head(5).to_csv(index=False), "example_seeds.csv")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        try:
            df_in = pd.read_csv(up)
            missing = [c for c in FEATS if c not in df_in.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            elif df_in[FEATS].isna().any().any():
                st.error("File contains missing values in the feature columns.")
            else:
                P = predict(df_in)
                res = df_in.copy()
                res["Predicted_variety"] = [CLASSES[i] for i in P.argmax(1)]
                res["Confidence"] = P.max(1).round(4)
                st.dataframe(res, use_container_width=True)
                st.bar_chart(res["Predicted_variety"].value_counts())
                st.download_button("Download predictions", res.to_csv(index=False), "predictions.csv")
        except Exception as e:  # malformed upload
            st.error(f"Could not process file: {e}")

# ---------------------------------------------------------------- insights
with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("5-fold CV accuracy", f"{meta['cv_accuracy_mean']:.1%}", f"± {meta['cv_accuracy_std']:.1%}", delta_color="off")
    c2.metric("Holdout test accuracy (n=40)", f"{meta['test_accuracy']:.1%}")
    c3.metric("Holdout macro-F1", f"{meta['test_macro_f1']:.3f}")
    st.caption("The holdout set is small (40 seeds), so its accuracy is noisy; cross-validation is the more reliable estimate.")
    for title, f in [("Training curves", "training_curves.png"), ("Confusion matrix", "confusion_matrix.png"),
                     ("PCA projection", "pca_projection.png"), ("Feature distributions", "feature_distributions.png"),
                     ("Correlation heatmap", "correlation_heatmap.png")]:
        if (FIGS / f).exists():
            st.subheader(title); st.image(str(FIGS / f))
