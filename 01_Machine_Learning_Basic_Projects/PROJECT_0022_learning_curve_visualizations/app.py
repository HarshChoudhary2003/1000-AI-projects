import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
import plotly.express as px
import plotly.graph_objects as go
import io

# Page Configuration
st.set_page_config(
    page_title="Learning Curve & Bias-Variance Studio",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #22d3ee, #6366f1, #ec4899);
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
        font-size: 1.6rem;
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
st.sidebar.markdown("## 📉 Learning Curve Studio")
st.sidebar.markdown("### Dataset & Cross-Validation")

dataset_name = st.sidebar.selectbox(
    "Dataset:",
    ["Digits Handwritten (Project 022 Baseline)", "Breast Cancer Diagnostic", "Wine Recognition"],
    index=0
)

cv_folds = st.sidebar.slider("Cross-Validation Folds (K):", min_value=2, max_value=8, value=3)
n_steps = st.sidebar.slider("Sample Size Steps:", min_value=5, max_value=12, value=6)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🧠 Primary Model & Complexity")

model_type = st.sidebar.selectbox(
    "Algorithm:",
    ["Support Vector Machine (SVC)", "Decision Tree", "Random Forest", "Logistic Regression", "Gaussian Naive Bayes"],
    index=0
)

if model_type == "Support Vector Machine (SVC)":
    gamma_str = st.sidebar.select_slider(
        "SVC Gamma (Complexity):",
        options=["0.0001", "0.001", "0.005", "0.01", "0.05", "0.1"],
        value="0.001"
    )
    param_val = float(gamma_str)
    use_scaler = st.sidebar.checkbox("Apply StandardScaler", value=False)
elif model_type == "Decision Tree":
    param_val = st.sidebar.slider("Max Tree Depth:", min_value=1, max_value=20, value=6)
    use_scaler = False
elif model_type == "Random Forest":
    param_val = st.sidebar.slider("Max Depth:", min_value=1, max_value=20, value=8)
    use_scaler = False
elif model_type == "Logistic Regression":
    c_str = st.sidebar.select_slider(
        "Regularization Inverse (C):",
        options=["0.001", "0.01", "0.1", "1.0", "10.0", "100.0"],
        value="1.0"
    )
    param_val = float(c_str)
    use_scaler = st.sidebar.checkbox("Apply StandardScaler", value=True)
else:
    param_val = None
    use_scaler = st.sidebar.checkbox("Apply StandardScaler", value=False)

# ----------------- DATA & ESTIMATOR BUILDERS -----------------
@st.cache_data
def get_dataset(name):
    if name.startswith("Digits"):
        d = load_digits()
    elif name.startswith("Breast"):
        d = load_breast_cancer()
    else:
        d = load_wine()
    return d.data, d.target, d.target_names

X, y, target_names = get_dataset(dataset_name)

def build_estimator(m_type, p_val, scaled=False):
    if m_type == "Support Vector Machine (SVC)":
        est = SVC(gamma=p_val, random_state=42)
    elif m_type == "Decision Tree":
        est = DecisionTreeClassifier(max_depth=int(p_val), random_state=42)
    elif m_type == "Random Forest":
        est = RandomForestClassifier(n_estimators=50, max_depth=int(p_val), random_state=42)
    elif m_type == "Logistic Regression":
        est = LogisticRegression(C=p_val, max_iter=1000, random_state=42)
    else:
        est = GaussianNB()

    return make_pipeline(StandardScaler(), est) if scaled else est

@st.cache_data
def compute_learning_curve_data(d_name, m_type, p_val, scaled, cv, steps):
    X_d, y_d, _ = get_dataset(d_name)
    est = build_estimator(m_type, p_val, scaled)
    train_sizes_grid = np.linspace(0.15, 1.0, steps)
    train_sizes, train_scores, test_scores, fit_times, score_times = learning_curve(
        est, X_d, y_d,
        cv=cv,
        n_jobs=1,
        train_sizes=train_sizes_grid,
        return_times=True
    )
    return train_sizes, train_scores, test_scores, fit_times, score_times

with st.spinner("Computing cross-validated learning curves..."):
    train_sizes, train_scores, test_scores, fit_times, score_times = compute_learning_curve_data(
        dataset_name, model_type, param_val, use_scaler, cv_folds, n_steps
    )

train_mean = train_scores.mean(axis=1) * 100
train_std = train_scores.std(axis=1) * 100
val_mean = test_scores.mean(axis=1) * 100
val_std = test_scores.std(axis=1) * 100
fit_ms = fit_times.mean(axis=1) * 1000

final_train = train_mean[-1]
final_val = val_mean[-1]
gen_gap = final_train - final_val
val_gain = val_mean[-1] - val_mean[0]

# Bias-Variance Diagnosis Logic
if final_val < 82.0 and gen_gap < 8.0:
    diagnosis = "High Bias (Underfitting)"
    diag_color = "#f59e0b"
    diag_advice = "Both training and validation scores plateau low. Increase model complexity (higher gamma / deeper trees / larger C) or engineer richer features."
elif gen_gap >= 8.0:
    diagnosis = "High Variance (Overfitting)"
    diag_color = "#ef4444"
    diag_advice = f"Large generalization gap ({gen_gap:.1f}%). Collect more training samples, strengthen regularization, or reduce model complexity."
else:
    diagnosis = "Well-Balanced Fit"
    diag_color = "#10b981"
    diag_advice = f"Strong validation accuracy ({final_val:.1f}%) with a healthy generalization gap ({gen_gap:.1f}%)."

# ----------------- HEADER & KPI ROW -----------------
st.markdown('<div class="main-title">Learning Curve &amp; Bias-Variance Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Diagnose underfitting vs. overfitting, inspect sample efficiency, and profile model scalability across training set sizes.</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#38bdf8;">{final_train:.2f}%</div><div class="stat-lbl">Final Train Accuracy</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#10b981;">{final_val:.2f}%</div><div class="stat-lbl">Final CV Val Accuracy</div></div>""", unsafe_allow_html=True)
with c3:
    gap_color = "#ef4444" if gen_gap >= 8.0 else "#a855f7"
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:{gap_color};">{gen_gap:.2f}%</div><div class="stat-lbl">Generalization Gap</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#facc15;">+{val_gain:.2f}%</div><div class="stat-lbl">Data Scaling Gain</div></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:{diag_color}; font-size:1.05rem; line-height:2.1rem;">{diagnosis}</div><div class="stat-lbl">Model Fit Diagnosis</div></div>""", unsafe_allow_html=True)

st.markdown("")

# ----------------- TABS INTERFACE -----------------
tab_lc, tab_compare, tab_valcurve, tab_scale, tab_data = st.tabs([
    "📉 Learning Curve & Confidence Bands",
    "⚖️ Multi-Model Sample Efficiency",
    "🎚️ Validation Curve (Complexity Sweep)",
    "⏱️ Scalability & Fit Latency",
    "🔢 Dataset Explorer & Table"
])

# ----------------- TAB 1: LEARNING CURVE -----------------
with tab_lc:
    col_l1, col_l2 = st.columns([3, 1])

    with col_l1:
        st.subheader(f"Learning Curve — {model_type}")
        fig_lc = go.Figure()

        # Train Confidence Band
        fig_lc.add_trace(go.Scatter(
            x=np.concatenate([train_sizes, train_sizes[::-1]]),
            y=np.concatenate([np.minimum(100, train_mean + train_std), np.maximum(0, train_mean - train_std)[::-1]]),
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Train ±1σ",
            hoverinfo="skip"
        ))
        # Val Confidence Band
        fig_lc.add_trace(go.Scatter(
            x=np.concatenate([train_sizes, train_sizes[::-1]]),
            y=np.concatenate([np.minimum(100, val_mean + val_std), np.maximum(0, val_mean - val_std)[::-1]]),
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Validation ±1σ",
            hoverinfo="skip"
        ))

        fig_lc.add_trace(go.Scatter(
            x=train_sizes, y=train_mean,
            mode="lines+markers",
            name="Training Score",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=8)
        ))
        fig_lc.add_trace(go.Scatter(
            x=train_sizes, y=val_mean,
            mode="lines+markers",
            name="Cross-Validation Score",
            line=dict(color="#10b981", width=3),
            marker=dict(size=8)
        ))

        fig_lc.update_layout(
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#0b0f19",
            font=dict(color="#e2e8f0"),
            xaxis_title="Training Set Size (Samples)",
            yaxis_title="Accuracy (%)",
            yaxis=dict(range=[max(40, min(val_mean.min(), train_mean.min()) - 8), 102], gridcolor="#1e293b"),
            xaxis=dict(gridcolor="#1e293b"),
            height=460,
            margin=dict(l=15, r=15, t=20, b=20),
            legend=dict(yanchor="bottom", y=0.05, xanchor="right", x=0.98, bgcolor="rgba(15,23,42,0.75)")
        )
        st.plotly_chart(fig_lc, use_container_width=True)

    with col_l2:
        st.subheader("Diagnostic Verdict")
        st.markdown(f"""
        <div style="background:#1e293b; border-left:5px solid {diag_color}; border-radius:10px; padding:16px; margin-bottom:14px;">
            <div style="font-size:1.1rem; font-weight:700; color:{diag_color};">{diagnosis}</div>
            <p style="font-size:0.85rem; color:#cbd5e1; margin-top:8px; line-height:1.5;">
                {diag_advice}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Generalization Gap by Size")
        gap_df = pd.DataFrame({
            "Samples": train_sizes,
            "Train (%)": np.round(train_mean, 2),
            "Val (%)": np.round(val_mean, 2),
            "Gap (%)": np.round(train_mean - val_mean, 2)
        })
        st.dataframe(gap_df, hide_index=True, use_container_width=True)

# ----------------- TAB 2: MULTI-MODEL SAMPLE EFFICIENCY -----------------
with tab_compare:
    st.subheader("Compare Validation Learning Curves Across Models")
    st.caption("Evaluate which algorithm achieves higher accuracy with limited training data vs. full dataset saturation.")

    compare_models = st.multiselect(
        "Select Models to Compare:",
        ["SVC (gamma=0.001)", "Random Forest", "Decision Tree (depth=6)", "Logistic Regression", "Gaussian Naive Bayes"],
        default=["SVC (gamma=0.001)", "Random Forest", "Logistic Regression", "Gaussian Naive Bayes"]
    )

    @st.cache_data
    def run_model_comparison(d_name, models_tuple, cv):
        X_d, y_d, _ = get_dataset(d_name)
        t_grid = np.linspace(0.2, 1.0, 5)
        out = {}
        for m in models_tuple:
            if m == "SVC (gamma=0.001)":
                est = SVC(gamma=0.001, random_state=42)
            elif m == "Random Forest":
                est = RandomForestClassifier(n_estimators=50, random_state=42)
            elif m == "Decision Tree (depth=6)":
                est = DecisionTreeClassifier(max_depth=6, random_state=42)
            elif m == "Logistic Regression":
                est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
            else:
                est = GaussianNB()
            sizes, tr_s, te_s = learning_curve(est, X_d, y_d, cv=cv, n_jobs=1, train_sizes=t_grid)
            out[m] = (sizes, te_s.mean(axis=1) * 100)
        return out

    if compare_models:
        cmp_res = run_model_comparison(dataset_name, tuple(compare_models), cv_folds)
        fig_cmp = go.Figure()
        colors = ["#38bdf8", "#10b981", "#a855f7", "#f59e0b", "#ec4899"]
        for i, (m_name, (sz, v_sc)) in enumerate(cmp_res.items()):
            fig_cmp.add_trace(go.Scatter(
                x=sz, y=v_sc,
                mode="lines+markers",
                name=m_name,
                line=dict(color=colors[i % len(colors)], width=3),
                marker=dict(size=8)
            ))
        fig_cmp.update_layout(
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="Training Samples", yaxis_title="Validation Accuracy (%)",
            height=430, margin=dict(l=15, r=15, t=20, b=20)
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

# ----------------- TAB 3: VALIDATION CURVE -----------------
with tab_valcurve:
    st.subheader("Validation Curve — Diagnosing Underfitting vs. Overfitting Across Complexity")
    st.caption("Sweep a single hyperparameter from low complexity (high bias) to high complexity (high variance).")

    @st.cache_data
    def compute_val_curve(d_name, m_type, cv):
        X_d, y_d, _ = get_dataset(d_name)
        if m_type == "Support Vector Machine (SVC)":
            p_name = "gamma"
            p_range = np.logspace(-5, -1, 7)
            est = SVC(random_state=42)
            is_log = True
        elif m_type in ["Decision Tree", "Random Forest"]:
            p_name = "max_depth"
            p_range = np.array([1, 2, 3, 5, 8, 12, 16, 20])
            est = DecisionTreeClassifier(random_state=42) if m_type == "Decision Tree" else RandomForestClassifier(n_estimators=40, random_state=42)
            is_log = False
        else:
            p_name = "logisticregression__C"
            p_range = np.logspace(-3, 2, 6)
            est = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
            is_log = True

        tr_s, te_s = validation_curve(est, X_d, y_d, param_name=p_name, param_range=p_range, cv=cv, n_jobs=1)
        return p_name, p_range, tr_s.mean(axis=1) * 100, te_s.mean(axis=1) * 100, is_log

    p_name, p_range, vc_train, vc_val, is_log = compute_val_curve(dataset_name, model_type, cv_folds)

    fig_vc = go.Figure()
    fig_vc.add_trace(go.Scatter(x=p_range, y=vc_train, mode="lines+markers", name="Training Score", line=dict(color="#38bdf8", width=3)))
    fig_vc.add_trace(go.Scatter(x=p_range, y=vc_val, mode="lines+markers", name="Validation Score", line=dict(color="#10b981", width=3)))
    fig_vc.update_layout(
        paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
        xaxis_title=p_name, yaxis_title="Accuracy (%)",
        xaxis_type="log" if is_log else "linear",
        height=430, margin=dict(l=15, r=15, t=20, b=20)
    )
    st.plotly_chart(fig_vc, use_container_width=True)

# ----------------- TAB 4: SCALABILITY & FIT LATENCY -----------------
with tab_scale:
    st.subheader("Computational Scalability & Fit Time")
    col_s1, col_s2 = st.columns(2)

    with col_s1:
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(
            x=train_sizes, y=fit_ms,
            mode="lines+markers",
            name="Mean Fit Time (ms)",
            line=dict(color="#a855f7", width=3),
            fill="tozeroy",
            fillcolor="rgba(168, 85, 247, 0.15)"
        ))
        fig_time.update_layout(
            title="Training Time vs. Dataset Size",
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="Training Samples", yaxis_title="Fit Time (ms)", height=360
        )
        st.plotly_chart(fig_time, use_container_width=True)

    with col_s2:
        fig_eff = go.Figure()
        fig_eff.add_trace(go.Scatter(
            x=fit_ms, y=val_mean,
            mode="lines+markers+text",
            text=[f"N={n}" for n in train_sizes],
            textposition="top center",
            line=dict(color="#facc15", width=3),
            marker=dict(size=9)
        ))
        fig_eff.update_layout(
            title="Accuracy vs. Compute Budget (Latency)",
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="Fit Time (ms)", yaxis_title="Validation Accuracy (%)", height=360
        )
        st.plotly_chart(fig_eff, use_container_width=True)

# ----------------- TAB 5: DATASET EXPLORER & EXPORT -----------------
with tab_data:
    st.subheader("Learning Curve Breakdown & Dataset Preview")

    export_df = pd.DataFrame({
        "Train_Samples": train_sizes,
        "Train_Acc_Mean_%": np.round(train_mean, 3),
        "Train_Acc_Std_%": np.round(train_std, 3),
        "Val_Acc_Mean_%": np.round(val_mean, 3),
        "Val_Acc_Std_%": np.round(val_std, 3),
        "Gen_Gap_%": np.round(train_mean - val_mean, 3),
        "Mean_Fit_Time_ms": np.round(fit_ms, 2)
    })

    st.dataframe(export_df, hide_index=True, use_container_width=True)

    csv_buf = io.StringIO()
    export_df.to_csv(csv_buf, index=False)
    st.download_button(
        label="📥 Download Learning Curve Metrics CSV",
        data=csv_buf.getvalue(),
        file_name=f"learning_curve_{model_type.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )

    if dataset_name.startswith("Digits"):
        st.markdown("#### Sample Handwritten Digits (`8×8` Pixels from `load_digits`)")
        digits = load_digits()
        cols_img = st.columns(8)
        for i in range(8):
            with cols_img[i]:
                fig_d = px.imshow(digits.images[i], color_continuous_scale="Magma")
                fig_d.update_layout(
                    coloraxis_showscale=False,
                    margin=dict(l=0, r=0, t=22, b=0),
                    height=110,
                    title=dict(text=f"Label: {digits.target[i]}", font=dict(size=11, color="#e2e8f0"))
                )
                fig_d.update_xaxes(showticklabels=False)
                fig_d.update_yaxes(showticklabels=False)
                st.plotly_chart(fig_d, use_container_width=True)
