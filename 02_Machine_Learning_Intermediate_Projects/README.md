# ⚡ Category 02 · Applied Machine Learning Intermediate Studio (`0041 – 0080`)

A modular, interactive **3D WebGL + Scikit-Learn Applied Machine Learning Workbench** covering all **40 intermediate projects (`PROJECT_0041` through `PROJECT_0080`)**. Projects `0041` and `0042` preserve their bespoke standalone Studios (HTML5 Digit Vision Canvas & Movie Review XAI), while `0043`–`0080` ship with dedicated 3D WebGL UIs, Streamlit analytics labs, and reproducible Python pipelines.

---

## 🏗️ Architecture & Specialization Suites

| Specialization Suite | Engine Key | Project Range | Interactive Capabilities |
|---|---|---|---|
| **Risk, Churn & Tabular Classification** | `tabular_risk` | `0041, 0043, 0045, 0046, 0053, 0057, 0072` | Imbalanced synthetic calibration, LogReg/RF/ET/HistGBR ROC tournaments, cutoff confusion matrices & probability probes |
| **Bayesian & Frequentist Experimentation** | `ab_testing` | `0060` | Beta-Binomial posterior conversion density, relative uplift estimator & rollout gatekeeper |
| **Gradient Boosting & Online Learning** | `boosting_online` | `0071, 0073, 0074, 0075` | Histogram-binned ensembles (`XGB/LGBM/CatBoost` parity) + streaming mini-batch `SGDClassifier.partial_fit` learning curves |
| **Temporal Forecasting & Anomaly Watch** | `time_series` | `0044, 0054–0056, 0059, 0065–0066, 0076–0077` | Multi-lag autoregressive forecasting, `±1.96σ` prediction intervals & rolling Z-score regime anomaly flags |
| **Revenue Regression & Elasticity Pricing** | `regression_pricing` | `0048, 0052, 0058` | Gradient-boosted non-linear regression + price elasticity profit maximization curves |
| **Clustering, SOM & Latent Manifolds** | `unsupervised` | `0049, 0051, 0061, 0078, 0079` | Standard-scaled K-Means clustering, silhouette diagnostics, PCA latent scatter & competitive topology |
| **Applied NLP, Embeddings & RecSys** | `nlp_recsys` | `0042, 0047, 0050, 0062–0064, 0067–0070, 0080` | N-gram TF-IDF cosine retrieval, TruncatedSVD semantic 2D projections & live query attribution |

---

## 🚀 Quickstart Launch Guide

### 1. Launch Unified 40-in-1 Browser Cockpit
```bash
python launch_studio.py
# Or open index.html directly in Chrome / Edge
```

### 2. Launch Unified Streamlit Analytics Hub
```bash
streamlit run app.py
```

### 3. Launch Any Individual Project Studio (`0041` – `0080`)
```bash
cd PROJECT_0043_customer_churn_prediction_model
streamlit run app.py        # Interactive Python / Plotly Workbench
# or double-click run_ui.bat (Windows) / open index.html for 3D WebGL UI
```

---

## 📂 Complete 40-Project Index

| # | Project | Specialization | Interactive UIs | CLI & Notebook |
|:---:|---|---|---|---|
| **0041** | [Image Classifier Using Scikit-Learn](PROJECT_0041_image_classifier_using_scikit_learn/README.md) | Vision Classification | [Streamlit](PROJECT_0041_image_classifier_using_scikit_learn/app.py) • [Digit Canvas](PROJECT_0041_image_classifier_using_scikit_learn/index.html) | [main.py](PROJECT_0041_image_classifier_using_scikit_learn/main.py) • [notebook](PROJECT_0041_image_classifier_using_scikit_learn/notebook.ipynb) |
| **0042** | [Sentiment Analysis for Movie Reviews](PROJECT_0042_sentiment_analysis_for_movie_reviews/README.md) | NLP + XAI | [Streamlit](PROJECT_0042_sentiment_analysis_for_movie_reviews/app.py) • [XAI Studio](PROJECT_0042_sentiment_analysis_for_movie_reviews/index.html) | [main.py](PROJECT_0042_sentiment_analysis_for_movie_reviews/main.py) • [notebook](PROJECT_0042_sentiment_analysis_for_movie_reviews/notebook.ipynb) |
| **0043–0080** | All 38 Remaining Applied ML Studios (`0043` Churn through `0080` Word2Vec) | 7 Applied Suites | Unified via [app.py](app.py) & [index.html](index.html) + standalone `app.py` / `index.html` inside each folder | Each folder ships `main.py`, `notebook.ipynb`, `requirements.txt`, `run_ui.bat` |
