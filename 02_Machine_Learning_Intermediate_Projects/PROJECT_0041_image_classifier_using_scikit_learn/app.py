import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import plotly.express as px
import plotly.graph_objects as go
import time

# Page Configuration
st.set_page_config(
    page_title="Scikit-Learn Image Classifier Studio",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.2rem;
    }
    .stat-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .stat-val {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        font-family: monospace;
    }
    .stat-lbl {
        font-size: 0.75rem;
        text-transform: uppercase;
        color: #94a3b8;
        margin-top: 4px;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown("## 🖼️ Vision ML Studio")
st.sidebar.markdown("### Classifier & Pipeline")

model_choice = st.sidebar.selectbox(
    "Classification Model:",
    [
        "Random Forest (300 Trees - Baseline)",
        "Extra Trees Classifier",
        "Support Vector Machine (RBF)",
        "K-Nearest Neighbors (k=5)",
        "Logistic Regression (Multinomial)"
    ],
    index=0
)

n_estimators = 300
if "Forest" in model_choice or "Extra Trees" in model_choice:
    n_estimators = st.sidebar.slider("Number of Trees:", 50, 500, 300, 50)

use_scaler = st.sidebar.checkbox("Apply StandardScaler", value=("SVM" in model_choice or "Logistic" in model_choice))
use_pca = st.sidebar.checkbox("Apply PCA Compression", value=False)
pca_components = 32
if use_pca:
    pca_components = st.sidebar.slider("PCA Components (out of 64):", 8, 60, 32, 4)

test_split = st.sidebar.slider("Test Split Ratio:", 0.15, 0.45, 0.25, 0.05)

# ----------------- DATA & TRAINING -----------------
@st.cache_data
def get_digits_data():
    d = load_digits()
    return d.data, d.images, d.target

X_all, imgs_all, y_all = get_digits_data()
X_train, X_test, imgs_train, imgs_test, y_train, y_test = train_test_split(
    X_all, imgs_all, y_all, test_size=test_split, random_state=42, stratify=y_all
)

@st.cache_resource
def train_vision_pipeline(m_name, n_est, scaled, pca_on, n_comp, t_split):
    t0 = time.time()
    X_tr, X_te = X_train.copy(), X_test.copy()

    scaler_obj = None
    if scaled:
        scaler_obj = StandardScaler()
        X_tr = scaler_obj.fit_transform(X_tr)
        X_te = scaler_obj.transform(X_te)

    pca_obj = None
    if pca_on:
        pca_obj = PCA(n_components=n_comp, random_state=42)
        X_tr = pca_obj.fit_transform(X_tr)
        X_te = pca_obj.transform(X_te)

    if m_name.startswith("Random Forest"):
        clf = RandomForestClassifier(n_estimators=n_est, random_state=42, n_jobs=1)
    elif m_name.startswith("Extra Trees"):
        clf = ExtraTreesClassifier(n_estimators=n_est, random_state=42, n_jobs=1)
    elif m_name.startswith("Support Vector"):
        clf = SVC(gamma=0.001 if not scaled else "scale", probability=True, random_state=42)
    elif m_name.startswith("K-Nearest"):
        clf = KNeighborsClassifier(n_neighbors=5)
    else:
        clf = LogisticRegression(max_iter=1500, random_state=42)

    clf.fit(X_tr, y_train)
    train_ms = (time.time() - t0) * 1000

    t1 = time.time()
    preds = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    inf_ms = (time.time() - t1) * 1000

    return clf, scaler_obj, pca_obj, preds, probs, train_ms, inf_ms

clf, scaler_obj, pca_obj, y_pred, y_probs, train_ms, inf_ms = train_vision_pipeline(
    model_choice, n_estimators, use_scaler, use_pca, pca_components, test_split
)

acc = accuracy_score(y_test, y_pred) * 100
macro_f1 = f1_score(y_test, y_pred, average="macro") * 100
err_count = int((y_pred != y_test).sum())

# ----------------- HEADER & KPI ROW -----------------
st.markdown('<div class="main-title">Scikit-Learn Image Classifier Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Intermediate computer vision pipeline on 8×8 handwritten digits: confusion matrices, pixel saliency heatmaps, error galleries, and live inference.</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#10b981;">{acc:.2f}%</div><div class="stat-lbl">Test Accuracy</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#38bdf8;">{macro_f1:.2f}%</div><div class="stat-lbl">Macro F1-Score</div></div>""", unsafe_allow_html=True)
with c3:
    err_color = "#ef4444" if err_count > 15 else "#facc15"
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:{err_color};">{err_count} / {len(y_test)}</div><div class="stat-lbl">Misclassified Images</div></div>""", unsafe_allow_html=True)
with c4:
    dims = pca_components if use_pca else 64
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#a855f7;">{dims} px</div><div class="stat-lbl">Feature Dimensions</div></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#f472b6;">{train_ms:.0f} ms</div><div class="stat-lbl">Training Latency</div></div>""", unsafe_allow_html=True)

st.markdown("")

# ----------------- TABS INTERFACE -----------------
tab_cm, tab_saliency, tab_errors, tab_infer, tab_bench = st.tabs([
    "🎯 10×10 Confusion Matrix & Report",
    "🔥 8×8 Pixel Saliency Map",
    "🔍 Misclassified Image Gallery",
    "🧪 Live Image Upload & Robustness Lab",
    "⚖️ Multi-Model Vision Benchmark"
])

# ----------------- TAB 1: CONFUSION MATRIX -----------------
with tab_cm:
    col_m1, col_m2 = st.columns([3, 2])

    with col_m1:
        st.subheader("10-Class Confusion Matrix (Digits 0–9)")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm,
            x=[str(i) for i in range(10)],
            y=[str(i) for i in range(10)],
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted Digit", y="Actual Digit", color="Count")
        )
        fig_cm.update_layout(
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            height=460, margin=dict(l=10, r=10, t=20, b=20)
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_m2:
        st.subheader("Per-Digit Precision, Recall & F1")
        rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        rep_df = pd.DataFrame([
            {
                "Digit": str(d),
                "Precision": round(rep[str(d)]["precision"] * 100, 1),
                "Recall": round(rep[str(d)]["recall"] * 100, 1),
                "F1 (%)": round(rep[str(d)]["f1-score"] * 100, 1),
                "Support": int(rep[str(d)]["support"])
            }
            for d in range(10)
        ])
        st.dataframe(rep_df, hide_index=True, use_container_width=True)

# ----------------- TAB 2: PIXEL SALIENCY MAP -----------------
with tab_saliency:
    st.subheader("8×8 Pixel Importance Saliency Heatmap")
    if hasattr(clf, "feature_importances_") and not use_pca:
        imp_grid = clf.feature_importances_.reshape(8, 8)
        col_s1, col_s2 = st.columns([2, 2])
        with col_s1:
            fig_sal = px.imshow(
                imp_grid,
                text_auto=".3f",
                color_continuous_scale="Magma",
                title=f"Pixel Gini Importance ({model_choice.split()[0]})"
            )
            fig_sal.update_layout(paper_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=420)
            st.plotly_chart(fig_sal, use_container_width=True)
        with col_s2:
            mean_digit = X_train.mean(axis=0).reshape(8, 8)
            fig_avg = px.imshow(
                mean_digit,
                color_continuous_scale="Greys_r",
                title="Average Training Digit Silhouette"
            )
            fig_avg.update_layout(paper_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=420)
            st.plotly_chart(fig_avg, use_container_width=True)
    else:
        st.info("Select a tree-based model (Random Forest or Extra Trees) with PCA disabled to inspect the 8×8 pixel Gini importance map.")

# ----------------- TAB 3: MISCLASSIFIED GALLERY -----------------
with tab_errors:
    st.subheader("Misclassified Test Images Inspector")
    err_indices = np.where(y_pred != y_test)[0]

    if len(err_indices) == 0:
        st.success("Zero misclassifications on this test split!")
    else:
        st.caption(f"Displaying up to 12 misclassified digits out of {len(err_indices)} total errors.")
        show_n = min(12, len(err_indices))
        cols = st.columns(4)
        for i in range(show_n):
            idx = err_indices[i]
            with cols[i % 4]:
                true_lbl = y_test[idx]
                pred_lbl = y_pred[idx]
                conf = y_probs[idx, pred_lbl] * 100
                fig_e = px.imshow(imgs_test[idx], color_continuous_scale="Gray_r")
                fig_e.update_layout(
                    coloraxis_showscale=False,
                    height=160,
                    margin=dict(l=5, r=5, t=34, b=5),
                    title=dict(text=f"True: {true_lbl} | Pred: {pred_lbl} ({conf:.0f}%)", font=dict(size=12, color="#f43f5e"))
                )
                fig_e.update_xaxes(showticklabels=False)
                fig_e.update_yaxes(showticklabels=False)
                st.plotly_chart(fig_e, use_container_width=True)

# ----------------- TAB 4: LIVE INFERENCE & UPLOAD -----------------
with tab_infer:
    st.subheader("🧪 Live Digit Classification & Noise Robustness Lab")

    input_mode = st.radio("Choose Input Source:", ["Test Set Sample + Noise Stress Test", "Upload Custom Digit Image (PNG/JPG)"], horizontal=True)

    sample_vec = None
    sample_img = None
    true_label_txt = ""

    if input_mode.startswith("Test Set"):
        c_in1, c_in2 = st.columns(2)
        with c_in1:
            sample_idx = st.slider("Pick Test Image Index:", 0, len(X_test) - 1, 0)
        with c_in2:
            noise_std = st.slider("Inject Gaussian Pixel Noise (σ):", 0.0, 6.0, 0.0, 0.5)

        rng = np.random.default_rng(42)
        raw_img = imgs_test[sample_idx].copy()
        noisy_img = np.clip(raw_img + rng.normal(0, noise_std, raw_img.shape), 0, 16)
        sample_img = noisy_img
        sample_vec = noisy_img.flatten().reshape(1, -1)
        true_label_txt = f"Ground Truth Label: **{y_test[sample_idx]}**"
    else:
        up_file = st.file_uploader("Upload an image containing a single digit:", type=["png", "jpg", "jpeg"])
        invert_colors = st.checkbox("Auto-Invert (if dark digit on light/white paper)", value=True)
        if up_file is not None:
            pil_img = Image.open(up_file).convert("L")
            if invert_colors:
                pil_img = ImageOps.invert(pil_img)
            resized = pil_img.resize((8, 8), Image.Resampling.BILINEAR)
            arr_8x8 = np.array(resized, dtype=float)
            # Scale [0..255] -> [0..16] matching load_digits
            if arr_8x8.max() > 0:
                arr_8x8 = (arr_8x8 / arr_8x8.max()) * 16.0
            sample_img = arr_8x8
            sample_vec = arr_8x8.flatten().reshape(1, -1)
            true_label_txt = "Custom Uploaded Image (downsampled to 8×8)"

    if sample_vec is not None:
        vec_proc = sample_vec
        if scaler_obj is not None:
            vec_proc = scaler_obj.transform(vec_proc)
        if pca_obj is not None:
            vec_proc = pca_obj.transform(vec_proc)

        pred_digit = int(clf.predict(vec_proc)[0])
        prob_vec = clf.predict_proba(vec_proc)[0]

        col_v1, col_v2 = st.columns([1, 2])
        with col_v1:
            fig_in = px.imshow(sample_img, color_continuous_scale="Magma", title="Model 8×8 Input")
            fig_in.update_layout(coloraxis_showscale=False, height=280, margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_in, use_container_width=True)
            st.markdown(true_label_txt)
            st.success(f"Predicted Digit: **{pred_digit}** ({prob_vec[pred_digit]*100:.1f}% confidence)")

        with col_v2:
            prob_df = pd.DataFrame({
                "Digit": [str(d) for d in range(10)],
                "Probability (%)": np.round(prob_vec * 100, 2)
            })
            fig_prob = px.bar(
                prob_df, x="Digit", y="Probability (%)",
                color="Probability (%)", color_continuous_scale="Viridis", text_auto=".1f",
                title="10-Class Predicted Probability Distribution"
            )
            fig_prob.update_layout(
                paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
                yaxis=dict(range=[0, 105]), height=340, coloraxis_showscale=False
            )
            st.plotly_chart(fig_prob, use_container_width=True)

# ----------------- TAB 5: MULTI-MODEL BENCHMARK -----------------
with tab_bench:
    st.subheader("Multi-Model Vision Classifier Comparison")
    st.caption("Head-to-head comparison on identical train/test splits of the 64-pixel digits benchmark.")

    @st.cache_data
    def benchmark_vision_models(t_split):
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=t_split, random_state=42, stratify=y_all)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        candidates = [
            ("Random Forest (300)", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1), False),
            ("Extra Trees (300)", ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=1), False),
            ("SVC (RBF Scaled)", SVC(probability=True, random_state=42), True),
            ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5), False),
            ("Logistic Regression", LogisticRegression(max_iter=1500, random_state=42), True)
        ]

        rows = []
        for name, est, need_scale in candidates:
            t0 = time.time()
            est.fit(X_tr_s if need_scale else X_tr, y_tr)
            fit_t = (time.time() - t0) * 1000
            preds = est.predict(X_te_s if need_scale else X_te)
            rows.append({
                "Model": name,
                "Accuracy (%)": round(accuracy_score(y_te, preds) * 100, 2),
                "Macro F1 (%)": round(f1_score(y_te, preds, average="macro") * 100, 2),
                "Fit Time (ms)": round(fit_t, 1)
            })
        return pd.DataFrame(rows)

    bench_df = benchmark_vision_models(test_split)
    fig_b = px.bar(
        bench_df, x="Model", y="Accuracy (%)", color="Accuracy (%)",
        color_continuous_scale="Teal", text_auto=".2f",
        title="Vision Classifier Accuracy Leaderboard"
    )
    fig_b.update_layout(
        paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
        yaxis=dict(range=[85, 101]), height=380, coloraxis_showscale=False
    )
    st.plotly_chart(fig_b, use_container_width=True)
    st.dataframe(bench_df.sort_values("Accuracy (%)", ascending=False), hide_index=True, use_container_width=True)
