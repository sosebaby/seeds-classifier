🌾 Wheat Seed Variety Classifier — End-to-End Deep Learning Project

An end-to-end machine learning pipeline: **data → EDA/visualization → Keras neural network → MLflow tracking → deployed web app**.
The model classifies wheat kernels into three varieties (**Kama, Rosa, Canadian**) from seven geometric measurements.

- **Live app:** `<(https://seeds-classifier-uqupgrrhpvksir5qjjry3e.streamlit.app)>`
- **Dataset:** UCI Seeds dataset (199 samples, 7 numeric features, 3 balanced classes, no missing values)

## Pipeline

| Stage | What was done | Where |
|---|---|---|
| Data discovery / exploration | Class balance, correlation heatmap, per-class KDE distributions, PCA projection | `notebooks/seeds_end_to_end.ipynb`, `reports/figures/` |
| Data preparation | Stratified 80/20 train/holdout split; `StandardScaler` fit on training data only (no leakage) | notebook |
| Modeling | TensorFlow/Keras MLP (Dense+ReLU+L2+Dropout, softmax output) fed by a `tf.data` pipeline; early stopping on an inner validation split | notebook |
| Model selection | 3 architectures compared (their CV scores differ by under 1 point, so the choice is nearly a tie) by stratified **5-fold CV** on the training set; test set never used for selection | notebook |
| Tracking | Params, per-epoch curves, CV/test metrics, figures and the model logged to **MLflow** | `mlflow.db` (generated) |
| Deployment | Streamlit app (single prediction, batch CSV, insights tab), Dockerized | `app/streamlit_app.py`, `Dockerfile` |

## Results

| Metric | Value |
|---|---|
| 5-fold CV accuracy (selected model, 1 hidden layer of 16 units) | **97.5% ± 2.3%** |
| Holdout test accuracy (n = 40) | 85.0% (macro-F1 0.848) |

The holdout set is only 40 seeds, so one misclassification moves accuracy by 2.5 points. A logistic-regression baseline scores 87.5% on the same split, so this split is simply harder than average; the cross-validated figure is the more reliable estimate. The random seed was fixed up front and not tuned to improve the holdout number.

Visualizations: `reports/figures/` (class balance, correlation heatmap, feature distributions, PCA, training curves, confusion matrix). The app's *Model & data insights* tab and prediction tab (probability bars, input vs. variety averages) also visualize the model.

## Reproduce

```bash
git clone <YOUR_REPO_URL> && cd seeds-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter

jupyter nbconvert --to notebook --execute --inplace notebooks/seeds_end_to_end.ipynb   # or open it in Jupyter and Run All
# (EDA + CV + training + MLflow logging; writes models/ and reports/figures/)
mlflow ui --backend-store-uri sqlite:///mlflow.db     # open http://127.0.0.1:5000
streamlit run app/streamlit_app.py                    # open http://localhost:8501
pytest                                                # smoke tests
```

## Project structure

```
data/seeds.csv            raw dataset
notebooks/seeds_end_to_end.ipynb   full pipeline with explanations (EDA, CV, MLflow, export)
docs/APP_WALKTHROUGH.md   decisions and line-by-line notes for the app
models/                   seeds_model.keras, scaler.joblib, metadata.json (committed so the app can deploy)
app/streamlit_app.py      inference app
reports/                  figures + classification report
tests/                    smoke tests
Dockerfile, requirements.txt
```

## Deploy

**Option A: Streamlit Community Cloud (free, simplest)**
1. Push this repo to GitHub (public).
2. At share.streamlit.io choose *New app* → select the repo, branch `main`, main file `app/streamlit_app.py`.
3. Deploy; the URL it gives is your deployed model link.

**Option B: Hugging Face Spaces (Docker)**
1. Create a new Space, SDK = Docker. Add `app_port: 7860` in the Space README front matter.
2. Push this repo to the Space. The included `Dockerfile` serves Streamlit on port 7860.

## Limitations

Small dataset (199 samples), so metrics have wide uncertainty; inputs outside the training feature ranges trigger a warning in the app because predictions there are unreliable.
