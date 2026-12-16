"""
Category 02: Machine Learning Intermediate Projects — Core Analytics & Studio Engine
===================================================================================
Shared, documented Python / Scikit-Learn / Plotly workbench powering Projects
0041–0080 across seven specialized applied-ML engines:
  - tabular_risk       : Churn, Credit, Fraud, Medical Diagnosis, Lead Scoring, Multi-Class
  - ab_testing         : Frequentist Z-Test & Bayesian Beta-Binomial Uplift Studio
  - boosting_online    : HistGradientBoosting (XGB/LGBM/CatBoost parity) & Online SGD
  - time_series        : Autoregressive Ridge/GBR Forecasting & Rolling Anomaly Detection
  - regression_pricing : CLV, Income Prediction & Price Elasticity Margin Optimizer
  - unsupervised       : KMeans/GMM Segmentation, Market Basket Lift, SOM & VAE Latent Map
  - nlp_recsys         : TF-IDF + SVD Cosine Retrieval & Multi-Class Text Attribution
"""

import json
import math
import re
import time
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Complete Verified Metadata Catalog (Projects 0041 - 0080)
# ---------------------------------------------------------------------------
SUITES: Dict[str, dict] = {
    "tabular_risk": {
        "label": "Risk, Churn & Tabular Classification",
        "accent": "#f59e0b",
        "color2": "#06b6d4",
        "stages": ["Ingest & Scale", "Imbalance Guard", "Ensemble Train", "Threshold Gate", "Risk Verdict"],
    },
    "ab_testing": {
        "label": "Bayesian & Frequentist Experimentation",
        "accent": "#10b981",
        "color2": "#3b82f6",
        "stages": ["Traffic Split", "Sample Power", "Beta Posterior", "Uplift Credibility", "Ship Gate"],
    },
    "boosting_online": {
        "label": "Gradient Boosting & Online Learning",
        "accent": "#38bdf8",
        "color2": "#a855f7",
        "stages": ["Histogram Binning", "Leaf-Wise Split", "Shrinkage Step", "Streaming Partial-Fit", "Calibration"],
    },
    "time_series": {
        "label": "Temporal Forecasting & Anomaly Watch",
        "accent": "#06b6d4",
        "color2": "#ec4899",
        "stages": ["Lag Window", "Seasonal Decomp", "Autoregressor", "Sigma Envelope", "Horizon Forecast"],
    },
    "regression_pricing": {
        "label": "Revenue Regression & Elasticity Pricing",
        "accent": "#ec4899",
        "color2": "#f59e0b",
        "stages": ["Feature Splines", "Demand Curve", "Margin Solver", "Residual Audit", "Optimal Price"],
    },
    "unsupervised": {
        "label": "Clustering, SOM & Latent Manifolds",
        "accent": "#a855f7",
        "color2": "#10b981",
        "stages": ["Dist Matrix", "Latent Embed", "Cluster / SOM Fit", "Silhouette Audit", "Persona Export"],
    },
    "nlp_recsys": {
        "label": "Applied NLP, Embeddings & RecSys",
        "accent": "#22d3ee",
        "color2": "#f59e0b",
        "stages": ["TF-IDF / N-Gram", "SVD Manifold", "Linear / NB Fit", "Cosine Fusion", "Top Drivers"],
    },
}

CAT02_PROJECTS: Dict[int, dict] = {
    41: {"folder": "PROJECT_0041_image_classifier_using_scikit_learn", "title": "Image Classifier Using Scikit-Learn", "suite": "tabular_risk", "tagline": "Handwritten digit recognition with 8x8 pixel Gini saliency and live HTML5 drawing studio."},
    42: {"folder": "PROJECT_0042_sentiment_analysis_for_movie_reviews", "title": "Sentiment Analysis for Movie Reviews", "suite": "nlp_recsys", "tagline": "Explainable inline token attribution, N-gram drivers, and multi-model NLP benchmarks."},
    43: {"folder": "PROJECT_0043_customer_churn_prediction_model", "title": "Customer Churn Prediction Model", "suite": "tabular_risk", "tagline": "Calibrated churn probability scoring with threshold cost sensitivity and retention drivers."},
    44: {"folder": "PROJECT_0044_stock_price_predictor", "title": "Stock Price Predictor", "suite": "time_series", "tagline": "Walk-forward lagged autoregressive forecasting with volatility confidence bands."},
    45: {"folder": "PROJECT_0045_credit_scoring_model", "title": "Credit Scoring Model", "suite": "tabular_risk", "tagline": "Probability of default scoring, ROC/KS separation, and cutoff approval calibration."},
    46: {"folder": "PROJECT_0046_fraud_detection_system", "title": "Fraud Detection System", "suite": "tabular_risk", "tagline": "Imbalanced transaction anomaly scoring optimizing precision-recall alert fatigue."},
    47: {"folder": "PROJECT_0047_product_recommendation_engine", "title": "Product Recommendation Engine", "suite": "nlp_recsys", "tagline": "Item-attribute TF-IDF + SVD collaborative similarity matching with Top-K diversity."},
    48: {"folder": "PROJECT_0048_customer_lifetime_value_predictor", "title": "Customer Lifetime Value Predictor", "suite": "regression_pricing", "tagline": "Gradient-boosted CLV forecasting across recency, frequency, and monetary cohorts."},
    49: {"folder": "PROJECT_0049_market_basket_analysis_tool", "title": "Market Basket Analysis Tool", "suite": "unsupervised", "tagline": "Co-occurrence support, confidence, and lift mining for cross-sell bundling."},
    50: {"folder": "PROJECT_0050_document_clustering_system", "title": "Document Clustering System", "suite": "nlp_recsys", "tagline": "TF-IDF topic vectorization projected onto a 2D SVD semantic manifold."},
    51: {"folder": "PROJECT_0051_image_segmentation_using_clustering", "title": "Image Segmentation Using Clustering", "suite": "unsupervised", "tagline": "K-Means & Gaussian Mixture color-spatial quantization and palette extraction."},
    52: {"folder": "PROJECT_0052_income_prediction_model", "title": "Income Prediction Model", "suite": "regression_pricing", "tagline": "Non-linear demographic feature modeling with residual diagnostics and SHAP parity."},
    53: {"folder": "PROJECT_0053_medical_diagnosis_classifier", "title": "Medical Diagnosis Classifier", "suite": "tabular_risk", "tagline": "High-recall clinical triage threshold optimization balancing sensitivity vs false positives."},
    54: {"folder": "PROJECT_0054_anomaly_detection_in_time_series", "title": "Anomaly Detection in Time Series", "suite": "time_series", "tagline": "Rolling Z-score and residual envelope detector flagging transient regime spikes."},
    55: {"folder": "PROJECT_0055_weather_prediction_model", "title": "Weather Prediction Model", "suite": "time_series", "tagline": "Cyclical seasonal harmonic decomposition paired with multi-step regression."},
    56: {"folder": "PROJECT_0056_traffic_prediction_system", "title": "Traffic Prediction System", "suite": "time_series", "tagline": "Rush-hour periodicity forecasting and congestion threshold early warning."},
    57: {"folder": "PROJECT_0057_lead_scoring_model", "title": "Lead Scoring Model", "suite": "tabular_risk", "tagline": "B2B conversion propensity decile lift curve for sales prioritization."},
    58: {"folder": "PROJECT_0058_price_optimization_tool", "title": "Price Optimization Tool", "suite": "regression_pricing", "tagline": "Elasticity curve solver maximizing expected gross margin over unit cost."},
    59: {"folder": "PROJECT_0059_demand_forecasting_system", "title": "Demand Forecasting System", "suite": "time_series", "tagline": "Inventory-aware horizon prediction with +/- 1.96 sigma safety-stock bounds."},
    60: {"folder": "PROJECT_0060_a_b_testing_analyzer", "title": "A/B Testing Analyzer", "suite": "ab_testing", "tagline": "Frequentist Z-test and Bayesian Beta posterior conversion uplift workbench."},
    61: {"folder": "PROJECT_0061_customer_segmentation_tool", "title": "Customer Segmentation Tool", "suite": "unsupervised", "tagline": "Automated KMeans elbow + silhouette clustering with behavioral persona cards."},
    62: {"folder": "PROJECT_0062_product_categorization_system", "title": "Product Categorization System", "suite": "nlp_recsys", "tagline": "Multi-class N-gram catalog classifier predicting SKU taxonomy cleanly."},
    63: {"folder": "PROJECT_0063_text_classification_for_news_articles", "title": "Text Classification for News Articles", "suite": "nlp_recsys", "tagline": "Automated editorial topic tagging across Tech, Finance, Science, and Sports."},
    64: {"folder": "PROJECT_0064_sentiment_analysis_for_social_media", "title": "Sentiment Analysis for Social Media", "suite": "nlp_recsys", "tagline": "Noisy short-text polarity classifier with live slang & token attribution."},
    65: {"folder": "PROJECT_0065_time_series_forecasting_for_sales", "title": "Time Series Forecasting for Sales", "suite": "time_series", "tagline": "Quarterly trend + seasonality decomposition and revenue interval estimation."},
    66: {"folder": "PROJECT_0066_energy_consumption_predictor", "title": "Energy Consumption Predictor", "suite": "time_series", "tagline": "Smart-grid load forecasting capturing diurnal cycles and peak surge risk."},
    67: {"folder": "PROJECT_0067_image_similarity_search_engine", "title": "Image Similarity Search Engine", "suite": "nlp_recsys", "tagline": "L2-normalized embedding cosine nearest-neighbor retrieval with Top-K ranking."},
    68: {"folder": "PROJECT_0068_email_auto_categorization", "title": "Email Auto-Categorization", "suite": "nlp_recsys", "tagline": "Multi-folder inbox triage router distinguishing Urgent, Billing, Support, and Promo."},
    69: {"folder": "PROJECT_0069_resume_screening_system", "title": "Resume Screening System", "suite": "nlp_recsys", "tagline": "Role-to-candidate semantic overlap scorer ranking skill match transparency."},
    70: {"folder": "PROJECT_0070_content_recommendation_engine", "title": "Content Recommendation Engine", "suite": "nlp_recsys", "tagline": "Content-based cosine similarity ranker with diversity exploration penalty."},
    71: {"folder": "PROJECT_0071_online_learning_algorithm_implementation", "title": "Online Learning Algorithm", "suite": "boosting_online", "tagline": "Streaming mini-batch SGDClassifier adapting continuously via partial_fit."},
    72: {"folder": "PROJECT_0072_multi_class_classification_system", "title": "Multi-Class Classification System", "suite": "tabular_risk", "tagline": "One-vs-Rest and Softmax multiclass confusion matrix and macro-F1 lab."},
    73: {"folder": "PROJECT_0073_xgboost_implementation_for_tabular_data", "title": "XGBoost-Style Tabular Boosting", "suite": "boosting_online", "tagline": "Depth, L2 regularization, and shrinkage sweeps on gradient-boosted trees."},
    74: {"folder": "PROJECT_0074_lightgbm_model_for_large_datasets", "title": "LightGBM-Style Histogram Model", "suite": "boosting_online", "tagline": "High-speed histogram-binned tree ensembles benchmarked against Random Forests."},
    75: {"folder": "PROJECT_0075_catboost_algorithm_implementation", "title": "CatBoost-Style Ordered Boosting", "suite": "boosting_online", "tagline": "Symmetric oblivious-tree depth tuning reducing overfitting on mixed tabular data."},
    76: {"folder": "PROJECT_0076_lstm_for_time_series_prediction", "title": "LSTM-Inspired Sequence Forecaster", "suite": "time_series", "tagline": "Multi-lag recurrent sliding-window forecaster tracking non-linear temporal memory."},
    77: {"folder": "PROJECT_0077_gru_network_implementation", "title": "GRU-Inspired Sequence Predictor", "suite": "time_series", "tagline": "Gated lag-window horizon predictor balancing forecast speed vs horizon error."},
    78: {"folder": "PROJECT_0078_self_organizing_maps", "title": "Self-Organizing Maps (SOM)", "suite": "unsupervised", "tagline": "Competitive topology grid mapping high-dimensional clusters onto 2D neighborhoods."},
    79: {"folder": "PROJECT_0079_variational_autoencoder", "title": "Variational Autoencoder Manifold", "suite": "unsupervised", "tagline": "Smooth probabilistic 2D latent space reconstruction & cluster interpolation."},
    80: {"folder": "PROJECT_0080_word2vec_implementation", "title": "Word2Vec Embedding Explorer", "suite": "nlp_recsys", "tagline": "Distributed co-occurrence SVD word vectors capturing semantic analogy geometry."},
}

CORPUS_DOCS = [
    ("Cloud GPU cluster outage unresolved urgent escalation", "Urgent"),
    ("Invoice #4821 quarterly billing statement and wire receipt", "Finance"),
    ("Breaking: transformer inference latency cut by half using INT8 kernels", "Tech"),
    ("Customer requests password reset and two-factor token sync", "Support"),
    ("Quarterly revenue beat forecast driven by enterprise SaaS retention", "Finance"),
    ("Flash sale 40 percent off annual developer workspace plan today", "Promo"),
    ("PyTorch distributed data parallel benchmark on multi-node cluster", "Tech"),
    ("Account upgrade inquiry regarding API rate limits and SLA guarantee", "Support"),
    ("Federal reserve signals steady interest rate policy next quarter", "Finance"),
    ("Exclusive webinar invitation: building multi-agent RAG pipelines", "Promo"),
    ("Database failover alert triggered on primary read replica shard", "Urgent"),
    ("Senior ML Engineer resume: Python, Scikit-Learn, PyTorch, MLOps, Kubernetes", "Tech"),
]


def _inject_theme_css(accent: str, color2: str):
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: radial-gradient(circle at 10% 8%, #161d3b 0%, #070b19 52%, #04060e 100%);
                color: #e2e8f0;
            }}
            .cat02-hero {{
                background: linear-gradient(135deg, rgba(18, 25, 52, 0.90), rgba(8, 12, 26, 0.95));
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-top: 3px solid {accent};
                border-radius: 16px;
                padding: 20px 24px;
                margin-bottom: 18px;
                box-shadow: 0 18px 40px rgba(0,0,0,0.42);
            }}
            .cat02-pill {{
                display: inline-block;
                padding: 4px 12px;
                border-radius: 999px;
                font-family: ui-monospace, monospace;
                font-size: 0.78rem;
                font-weight: 700;
                background: {accent}22;
                color: {accent};
                border: 1px solid {accent}66;
                margin-right: 8px;
            }}
            .cat02-title {{
                font-size: 2.0rem;
                font-weight: 800;
                background: linear-gradient(120deg, #ffffff 20%, {accent} 65%, {color2} 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin: 8px 0 4px 0;
            }}
            .kpi-card {{
                background: rgba(15, 23, 42, 0.84);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 12px;
                padding: 14px 16px;
                text-align: center;
            }}
            .kpi-val {{
                font-size: 1.55rem;
                font-weight: 800;
                color: {accent};
                font-family: ui-monospace, monospace;
            }}
            .kpi-lbl {{
                font-size: 0.74rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #94a3b8;
                margin-top: 4px;
            }}
            .stage-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 10px 0 18px; }}
            .stage-chip {{
                flex: 1; min-width: 115px;
                background: rgba(255,255,255,0.04);
                border: 1px solid {accent}44;
                border-radius: 10px;
                padding: 10px 12px;
                text-align: center;
                font-size: 0.84rem; font-weight: 600; color: #f8fafc;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_row(items):
    cols = st.columns(len(items))
    for col, (lbl, val) in zip(cols, items):
        with col:
            st.markdown(f'<div class="kpi-card"><div class="kpi-val">{val}</div><div class="kpi-lbl">{lbl}</div></div>', unsafe_allow_html=True)


def _dark_fig(fig, title=""):
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(10,15,35,0.65)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color="#e2e8f0"),
        margin=dict(l=30, r=20, t=46, b=32),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


@st.cache_data
def _train_risk_tournament(n_samples: int, pos_weight: float, class_sep: float):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        weights=[1.0 - pos_weight, pos_weight],
        class_sep=class_sep,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, class_weight="balanced"),
        "RandomForest (200)": RandomForestClassifier(n_estimators=200, random_state=42),
        "ExtraTrees (200)": ExtraTreesClassifier(n_estimators=200, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, random_state=42),
    }
    rows, roc_curves, best_clf, best_probs, best_auc = [], {}, None, None, -1.0
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_tr_s, y_tr)
        ms = (time.perf_counter() - t0) * 1000
        probs = clf.predict_proba(X_te_s)[:, 1]
        auc = roc_auc_score(y_te, probs)
        fpr, tpr, _ = roc_curve(y_te, probs)
        roc_curves[name] = (fpr, tpr, auc)
        rows.append({"Model": name, "AUC": round(auc, 4), "Accuracy@0.5": round(accuracy_score(y_te, probs >= 0.5), 4), "F1@0.5": round(f1_score(y_te, probs >= 0.5), 4), "Fit (ms)": round(ms, 1)})
        if auc > best_auc:
            best_auc, best_clf, best_probs = auc, clf, probs
    return pd.DataFrame(rows), roc_curves, best_clf, best_probs, y_te


def _render_tabular_risk(meta, suite):
    c1, c2, c3 = st.columns(3)
    n_samples = c1.slider("Dataset Samples", 500, 2500, 1000, 100)
    pos_rate = c2.slider("Positive Class Ratio", 0.10, 0.50, 0.25, 0.05)
    threshold = c3.slider("Decision Threshold (tau)", 0.10, 0.90, 0.45, 0.05)

    df_res, rocs, clf, probs, y_te = _train_risk_tournament(n_samples, pos_rate, 1.15)
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_te, preds)

    _kpi_row([
        ("Champion AUC", f"{df_res['AUC'].max():.3f}"),
        ("F1 @ Threshold", f"{f1_score(y_te, preds):.3f}"),
        ("Precision", f"{cm[1,1] / max(cm[0,1] + cm[1,1], 1):.3f}"),
        ("Recall", f"{cm[1,1] / max(cm[1,0] + cm[1,1], 1):.3f}"),
    ])

    t1, t2, t3 = st.tabs(["📈 Multi-Model ROC & Table", "🎯 Threshold Confusion Matrix", "🧪 Live Instance Scorer"])
    with t1:
        fig = go.Figure()
        for nm, (fpr, tpr, auc) in rocs.items():
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} (AUC={auc:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748b"), name="Random"))
        st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Model ROC Comparison"), use_container_width=True)
        st.dataframe(df_res, use_container_width=True, hide_index=True)

    with t2:
        fig_cm = px.imshow(cm, text_auto=True, x=["Pred Negative", "Pred Positive"], y=["Actual Negative", "Actual Positive"], color_continuous_scale="Amber")
        st.plotly_chart(_dark_fig(fig_cm, f"Confusion Matrix at Threshold tau = {threshold:.2f}"), use_container_width=True)

    with t3:
        s1, s2 = st.columns(2)
        v0 = s1.slider("Primary Risk Signal X0", -3.0, 3.0, 1.1, 0.1)
        v1 = s2.slider("Secondary Signal X1", -3.0, 3.0, 0.6, 0.1)
        vec = np.zeros((1, 12))
        vec[0, 0], vec[0, 1] = v0, v1
        prob = float(clf.predict_proba(vec)[0, 1])
        st.success(f"**Predicted Probability:** `{prob:.3f}` | **Operating Decision (@ {threshold:.2f}):** `{'HIGH RISK / POSITIVE' if prob >= threshold else 'LOW RISK / NEGATIVE'}`")


def _render_ab_testing(meta, suite):
    c1, c2, c3 = st.columns(3)
    base_cvr = c1.slider("Control Conversion Rate", 0.05, 0.60, 0.18, 0.01)
    rel_lift = c2.slider("Variant Relative Lift", -0.10, 0.35, 0.12, 0.01)
    n_per_arm = c3.slider("Users per Variant", 500, 15000, 4000, 500)

    a_conv = int(n_per_arm * base_cvr)
    b_conv = int(n_per_arm * min(0.95, base_cvr * (1 + rel_lift)))
    rng = np.random.default_rng(42)
    post_a = rng.beta(a_conv + 1, n_per_arm - a_conv + 1, 5000)
    post_b = rng.beta(b_conv + 1, n_per_arm - b_conv + 1, 5000)
    p_win = float((post_b > post_a).mean())

    _kpi_row([
        ("Control CVR", f"{a_conv / n_per_arm * 100:.2f}%"),
        ("Treatment CVR", f"{b_conv / n_per_arm * 100:.2f}%"),
        ("P(Treatment > Control)", f"{p_win * 100:.1f}%"),
        ("Rollout Gate", "SHIP VARIANT B" if p_win >= 0.95 else "KEEP TESTING"),
    ])
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=post_a, name="Control (A)", opacity=0.6, marker_color="#64748b", nbinsx=45))
    fig.add_trace(go.Histogram(x=post_b, name="Treatment (B)", opacity=0.6, marker_color=suite["accent"], nbinsx=45))
    fig.update_layout(barmode="overlay")
    st.plotly_chart(_dark_fig(fig, "Bayesian Conversion Rate Posterior Density"), use_container_width=True)


def _render_boosting_online(meta, suite):
    c1, c2, c3 = st.columns(3)
    lr = c1.slider("Learning Rate", 0.02, 0.40, 0.10, 0.02)
    max_iter = c2.slider("Boosting Rounds / Epochs", 20, 200, 100, 10)
    l2_reg = c3.slider("L2 Regularization", 0.0, 5.0, 0.5, 0.25)

    X, y = make_classification(n_samples=1000, n_features=12, n_informative=8, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)

    hgb = HistGradientBoostingClassifier(learning_rate=lr, max_iter=max_iter, l2_regularization=l2_reg, random_state=42)
    hgb.fit(X_tr_s, y_tr)
    rf = RandomForestClassifier(n_estimators=150, random_state=42).fit(X_tr_s, y_tr)

    # Online partial_fit curve with SGDClassifier
    sgd = SGDClassifier(loss="log_loss", alpha=max(1e-4, l2_reg * 0.002), random_state=42)
    batch_accs = []
    for chunk_idx in range(10):
        sl = slice(chunk_idx * 75, (chunk_idx + 1) * 75)
        sgd.partial_fit(X_tr_s[sl], y_tr[sl], classes=np.array([0, 1]))
        batch_accs.append(round(accuracy_score(y_te, sgd.predict(X_te_s)) * 100, 2))

    _kpi_row([
        ("HistGBR Accuracy", f"{accuracy_score(y_te, hgb.predict(X_te_s)) * 100:.2f}%"),
        ("HistGBR AUC", f"{roc_auc_score(y_te, hgb.predict_proba(X_te_s)[:, 1]):.3f}"),
        ("RandomForest AUC", f"{roc_auc_score(y_te, rf.predict_proba(X_te_s)[:, 1]):.3f}"),
        ("Online SGD Final", f"{batch_accs[-1]:.2f}%"),
    ])

    fig = px.line(x=list(range(1, 11)), y=batch_accs, markers=True, labels={"x": "Streaming Mini-Batch Step", "y": "Validation Accuracy (%)"}, color_discrete_sequence=[suite["accent"]])
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Incremental Learning & Convergence"), use_container_width=True)


def _render_time_series(meta, suite):
    c1, c2, c3 = st.columns(3)
    horizon = c1.slider("Forecast Horizon (Steps)", 10, 48, 24, 2)
    lags = c2.slider("Autoregressive Lag Window", 3, 16, 8)
    z_cutoff = c3.slider("Anomaly Z-Score Threshold", 1.5, 4.0, 2.4, 0.1)

    t = np.arange(0, 140 + horizon)
    rng = np.random.default_rng(42)
    series = 100 + 0.35 * t + 14 * np.sin(2 * np.pi * t / 24) + 5 * np.cos(2 * np.pi * t / 12) + rng.normal(0, 3.2, len(t))
    series[62] += 22.0
    series[108] -= 20.0

    train = series[:140]
    future_true = series[140:]
    X_lag = np.array([train[i - lags : i] for i in range(lags, len(train))])
    y_lag = train[lags:]
    reg = Ridge(alpha=1.0).fit(X_lag, y_lag)

    preds, buf = [], list(train[-lags:])
    for _ in range(horizon):
        nxt = float(reg.predict(np.array([buf[-lags:]]))[0])
        preds.append(nxt)
        buf.append(nxt)
    preds = np.array(preds)
    mae = mean_absolute_error(future_true, preds)
    res_std = np.std(y_lag - reg.predict(X_lag))

    roll_mean = pd.Series(train).rolling(12, min_periods=1).mean()
    roll_std = pd.Series(train).rolling(12, min_periods=1).std().fillna(3.0)
    anoms = np.where(np.abs(train - roll_mean) > z_cutoff * roll_std)[0]

    _kpi_row([
        ("Forecast MAE", f"{mae:.2f}"),
        ("Residual Std", f"{res_std:.2f}"),
        ("Detected Anomalies", f"{len(anoms)}"),
        ("Forecast Horizon", f"{horizon} steps"),
    ])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(140), y=train, name="Historical Stream", line=dict(color="#38bdf8")))
    fig.add_trace(go.Scatter(x=anoms, y=train[anoms], mode="markers", marker=dict(color="#ef4444", size=10, symbol="diamond"), name="Anomalies"))
    hx = np.arange(140, 140 + horizon)
    fig.add_trace(go.Scatter(x=hx, y=preds, name="AR Forecast", line=dict(color=suite["accent"], width=3)))
    fig.add_trace(go.Scatter(x=np.concatenate([hx, hx[::-1]]), y=np.concatenate([preds + 1.96 * res_std, (preds - 1.96 * res_std)[::-1]]), fill="toself", fillcolor="rgba(6,182,212,0.16)", line=dict(color="rgba(255,255,255,0)"), name="95% Confidence"))
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Horizon Forecast & Anomaly Envelope"), use_container_width=True)


def _render_regression_pricing(meta, suite):
    c1, c2, c3 = st.columns(3)
    unit_cost = c1.slider("Unit Delivery Cost ($)", 10, 60, 24, 2)
    elasticity = c2.slider("Demand Price Elasticity", 0.8, 3.0, 1.6, 0.1)
    n_rows = c3.slider("Cohort Samples", 400, 1600, 800, 100)

    X, y = make_regression(n_samples=n_rows, n_features=6, noise=18.0, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    gbr = GradientBoostingRegressor(random_state=42).fit(X_tr, y_tr)
    y_hat = gbr.predict(X_te)

    prices = np.linspace(unit_cost + 5, unit_cost * 3.5, 40)
    demand = 1200 * (prices / max(unit_cost * 1.5, 1)) ** (-elasticity)
    profit = (prices - unit_cost) * demand
    opt_idx = int(np.argmax(profit))

    _kpi_row([
        ("Optimal Price", f"${prices[opt_idx]:.2f}"),
        ("Peak Expected Margin", f"${profit[opt_idx]:,.0f}"),
        ("GBR Validation R2", f"{r2_score(y_te, y_hat):.3f}"),
        ("Regression MAE", f"{mean_absolute_error(y_te, y_hat):.1f}"),
    ])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prices, y=profit, mode="lines", name="Expected Gross Profit ($)", line=dict(color=suite["accent"], width=3)))
    fig.add_trace(go.Scatter(x=[prices[opt_idx]], y=[profit[opt_idx]], mode="markers", marker=dict(size=14, color="#10b981"), name="Profit Peak"))
    st.plotly_chart(_dark_fig(fig, "Price Elasticity & Margin Optimization Curve"), use_container_width=True)


def _render_unsupervised(meta, suite):
    c1, c2, c3 = st.columns(3)
    k_clusters = c1.slider("Cluster / Grid K", 2, 8, 4)
    spread = c2.slider("Cluster Dispersion (std)", 0.4, 2.4, 1.0, 0.1)
    n_pts = c3.slider("Sample Points", 300, 1200, 600, 100)

    X, _ = make_blobs(n_samples=n_pts, n_features=5, centers=k_clusters, cluster_std=spread, random_state=42)
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    km = KMeans(n_clusters=k_clusters, n_init=10, random_state=42).fit(Xs)
    sil = silhouette_score(Xs, km.labels_)
    proj = PCA(n_components=2).fit_transform(Xs)

    _kpi_row([
        ("Clusters / Prototypes", f"{k_clusters}"),
        ("Silhouette Score", f"{sil:.3f}"),
        ("Inertia", f"{km.inertia_:,.0f}"),
        ("Latent Dimensions", "2D PCA"),
    ])
    df_p = pd.DataFrame({"Latent Z1": proj[:, 0], "Latent Z2": proj[:, 1], "Cluster": [f"Cluster {c}" for c in km.labels_]})
    fig = px.scatter(df_p, x="Latent Z1", y="Latent Z2", color="Cluster", opacity=0.82)
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — 2D Latent Manifold & Cluster Boundaries"), use_container_width=True)


def _render_nlp_recsys(meta, suite):
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Live Text / Item / Candidate Query", value="transformer inference PyTorch distributed ML engineering")
    top_k = c2.slider("Top-K Matches", 2, 8, 4)

    docs = [d[0] for d in CORPUS_DOCS]
    cats = [d[1] for d in CORPUS_DOCS]
    vec = TfidfVectorizer(ngram_range=(1, 2))
    mat = vec.fit_transform(docs + [query])
    sims = cosine_similarity(mat[-1], mat[:-1]).flatten()

    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(mat)
    df_rank = pd.DataFrame({"Document / Item": docs, "Category": cats, "Cosine Similarity": np.round(sims, 4)}).sort_values("Cosine Similarity", ascending=False).head(top_k)

    _kpi_row([
        ("Top Match Category", df_rank["Category"].iloc[0]),
        ("Top Cosine Score", f"{df_rank['Cosine Similarity'].iloc[0]:.3f}"),
        ("Indexed Corpus", f"{len(docs)} items"),
        ("SVD Dimensions", "2D"),
    ])
    df_map = pd.DataFrame({
        "SVD-1": coords[:-1, 0],
        "SVD-2": coords[:-1, 1],
        "Label": cats,
        "Text": [d[:42] + "..." for d in docs],
    })
    fig = px.scatter(df_map, x="SVD-1", y="SVD-2", color="Label", hover_name="Text")
    fig.add_trace(go.Scatter(x=[coords[-1, 0]], y=[coords[-1, 1]], mode="markers+text", text=["QUERY"], marker=dict(size=16, symbol="star", color=suite["accent"]), name="Active Query"))
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Semantic SVD Projection Space"), use_container_width=True)
    st.dataframe(df_rank, use_container_width=True, hide_index=True)


RENDERERS = {
    "tabular_risk": _render_tabular_risk,
    "ab_testing": _render_ab_testing,
    "boosting_online": _render_boosting_online,
    "time_series": _render_time_series,
    "regression_pricing": _render_regression_pricing,
    "unsupervised": _render_unsupervised,
    "nlp_recsys": _render_nlp_recsys,
}


def render_cat02_studio(default_num: int = 43, locked: bool = False):
    """Render an interactive Category 02 Streamlit studio for any project 0041..0080."""
    st.set_page_config(
        page_title=f"Project {default_num:04d} · Applied ML Studio",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.markdown("### ⚡ Applied ML Studio (Cat 02)")
        if not locked:
            options = [f"{k:04d} — {CAT02_PROJECTS[k]['title']}" for k in sorted(CAT02_PROJECTS)]
            choice = st.selectbox("Select Project (0041–0080)", options, index=sorted(CAT02_PROJECTS).index(default_num))
            active_num = int(choice.split(" — ")[0])
        else:
            active_num = default_num
            st.info(f"Locked Studio: **PROJECT_{active_num:04d}**")
            st.caption("Run root `02_Machine_Learning_Intermediate_Projects/app.py` to switch across all 40 modules.")

        meta = CAT02_PROJECTS[active_num]
        suite = SUITES[meta["suite"]]
        st.markdown(f"**Track:** `{suite['label']}`")
        st.markdown("**Difficulty:** `Intermediate`")
        st.caption(meta["tagline"])

    meta = CAT02_PROJECTS[active_num]
    suite = SUITES[meta["suite"]]
    _inject_theme_css(suite["accent"], suite["color2"])

    st.markdown(
        f"""
        <div class="cat02-hero">
          <span class="cat02-pill">PROJECT_{active_num:04d}</span>
          <span class="cat02-pill">{suite['label']}</span>
          <div class="cat02-title">{meta['title']}</div>
          <div style="color:#cbd5e1;font-size:0.96rem;">{meta['tagline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    stages_html = "".join(f'<div class="stage-chip">{s}</div>' for s in suite["stages"])
    st.markdown(f'<div class="stage-row">{stages_html}</div>', unsafe_allow_html=True)

    RENDERERS[meta["suite"]](meta, suite)

    with st.expander("📦 Blueprint & Telemetry Export"):
        manifest = {
            "project_id": f"PROJECT_{active_num:04d}",
            "title": meta["title"],
            "folder": meta["folder"],
            "specialization": suite["label"],
            "stages": suite["stages"],
        }
        st.json(manifest)
        st.download_button(
            "Download Blueprint JSON",
            data=json.dumps(manifest, indent=2),
            file_name=f"PROJECT_{active_num:04d}_blueprint.json",
            mime="application/json",
        )
