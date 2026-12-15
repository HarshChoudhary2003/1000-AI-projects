import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
)
import plotly.express as px
import plotly.graph_objects as go
import io

# Page Configuration
st.set_page_config(
    page_title="ROC Curve Generator & Threshold Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8, #818cf8, #c084fc);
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
st.sidebar.markdown("## 📈 ROC Curve Studio")
st.sidebar.markdown("### Dataset Configuration")

dataset_source = st.sidebar.selectbox(
    "Dataset Source:",
    ["Project 020 Synthetic (N=1000)", "Custom Synthetic Generator", "Breast Cancer Diagnostic"],
    index=0
)

if dataset_source == "Custom Synthetic Generator":
    n_samples = st.sidebar.slider("Sample Size (N):", 300, 3000, 1000, 100)
    class_sep = st.sidebar.slider("Class Separability (Difficulty):", 0.2, 2.5, 1.0, 0.1)
    pos_weight = st.sidebar.slider("Positive Class Ratio:", 0.10, 0.50, 0.50, 0.05)
    test_size = st.sidebar.slider("Test Split Ratio:", 0.15, 0.50, 0.30, 0.05)
else:
    n_samples = 1000
    class_sep = 1.0
    pos_weight = 0.50
    test_size = st.sidebar.slider("Test Split Ratio:", 0.15, 0.50, 0.30, 0.05)

seed = st.sidebar.number_input("Random Seed:", value=42, step=1)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Model Selection")
available_models = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "Support Vector Machine (SVC)",
    "K-Nearest Neighbors"
]
selected_models = st.sidebar.multiselect(
    "Compare Models on ROC:",
    available_models,
    default=["Logistic Regression", "Random Forest", "Gradient Boosting"]
)
if not selected_models:
    selected_models = ["Logistic Regression"]

primary_model_name = st.sidebar.selectbox(
    "Primary Model for Threshold Analysis:",
    selected_models,
    index=0
)

# ----------------- DATA & MODEL PIPELINE -----------------
@st.cache_data
def prepare_data(source, n_samp, sep, pos_w, t_size, rnd_seed):
    if source == "Breast Cancer Diagnostic":
        data = load_breast_cancer()
        X, y = data.data, data.target
    elif source == "Custom Synthetic Generator":
        X, y = make_classification(
            n_samples=n_samp,
            n_features=10,
            n_informative=6,
            class_sep=sep,
            weights=[1.0 - pos_w, pos_w],
            random_state=rnd_seed
        )
    else:
        # Exact Project 020 baseline
        X, y = make_classification(n_samples=1000, n_features=10, random_state=rnd_seed)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=t_size, random_state=rnd_seed)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)
    return X_tr_scaled, X_te_scaled, y_tr, y_te

X_train, X_test, y_train, y_test = prepare_data(
    dataset_source, n_samples, class_sep, pos_weight, test_size, int(seed)
)

@st.cache_data
def train_and_evaluate(model_names, X_tr, X_te, y_tr, y_te, rnd_seed):
    results = {}
    for name in model_names:
        if name == "Logistic Regression":
            clf = LogisticRegression(random_state=rnd_seed)
        elif name == "Random Forest":
            clf = RandomForestClassifier(n_estimators=100, random_state=rnd_seed)
        elif name == "Gradient Boosting":
            clf = GradientBoostingClassifier(random_state=rnd_seed)
        elif name == "Support Vector Machine (SVC)":
            clf = SVC(probability=True, random_state=rnd_seed)
        else:
            clf = KNeighborsClassifier(n_neighbors=7)

        clf.fit(X_tr, y_tr)
        y_scores = clf.predict_proba(X_te)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_te, y_scores)
        roc_auc_val = auc(fpr, tpr)
        prec, rec, pr_thresh = precision_recall_curve(y_te, y_scores)
        ap_val = average_precision_score(y_te, y_scores)

        # Youden's J Statistic: maximize (TPR - FPR)
        j_scores = tpr - fpr
        best_j_idx = int(np.argmax(j_scores))
        opt_thresh = float(np.clip(thresholds[best_j_idx], 0.0, 1.0))

        results[name] = {
            "y_scores": y_scores,
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "auc": roc_auc_val,
            "gini": 2.0 * roc_auc_val - 1.0,
            "prec": prec,
            "rec": rec,
            "ap": ap_val,
            "opt_thresh": opt_thresh,
            "opt_tpr": float(tpr[best_j_idx]),
            "opt_fpr": float(fpr[best_j_idx]),
            "max_j": float(j_scores[best_j_idx])
        }
    return results

model_results = train_and_evaluate(tuple(selected_models), X_train, X_test, y_train, y_test, int(seed))
primary_res = model_results[primary_model_name]

# Threshold control in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 🎚️ Decision Threshold (τ)")
snap_youden = st.sidebar.button("✨ Snap to Optimal Youden's J", use_container_width=True)
if "tau_val" not in st.session_state:
    st.session_state.tau_val = 0.50
if snap_youden:
    st.session_state.tau_val = round(primary_res["opt_thresh"], 2)

tau = st.sidebar.slider(
    "Operating Cutoff Threshold (τ):",
    min_value=0.01,
    max_value=0.99,
    value=float(np.clip(st.session_state.tau_val, 0.01, 0.99)),
    step=0.01
)
st.session_state.tau_val = tau

# Compute live metrics at operating threshold tau
y_scores_primary = primary_res["y_scores"]
y_pred_tau = (y_scores_primary >= tau).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_tau).ravel()
tpr_tau = tp / (tp + fn) if (tp + fn) > 0 else 0.0
fpr_tau = fp / (fp + tn) if (fp + tn) > 0 else 0.0
prec_tau = tp / (tp + fp) if (tp + fp) > 0 else 0.0
acc_tau = accuracy_score(y_test, y_pred_tau)
f1_tau = f1_score(y_test, y_pred_tau, zero_division=0)
youden_tau = tpr_tau - fpr_tau

# ----------------- HEADER & KPI ROW -----------------
st.markdown('<div class="main-title">ROC Curve Generator & Threshold Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Compare classifier discrimination (AUC-ROC), optimize operating cutoffs via Youden\'s J, and inspect probability separation.</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#38bdf8;">{primary_res['auc']:.4f}</div><div class="stat-lbl">AUC-ROC ({primary_model_name.split()[0]})</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#a855f7;">{primary_res['gini']:.4f}</div><div class="stat-lbl">Gini Coefficient</div></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#10b981;">{tpr_tau * 100:.1f}%</div><div class="stat-lbl">TPR / Sensitivity @ τ</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#f43f5e;">{fpr_tau * 100:.1f}%</div><div class="stat-lbl">FPR / False Alarm @ τ</div></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#facc15;">{youden_tau:.3f}</div><div class="stat-lbl">Youden's J (Opt: {primary_res['opt_thresh']:.2f})</div></div>""", unsafe_allow_html=True)

st.markdown("")

# ----------------- TABS INTERFACE -----------------
tab_roc, tab_dist, tab_3d, tab_ks, tab_table = st.tabs([
    "📈 Interactive ROC & Comparison",
    "📊 Score Distribution & Operating Errors",
    "🪐 3D ROC-Threshold Manifold",
    "📐 Precision-Recall & KS Statistic",
    "📋 Threshold Sweep Table & Export"
])

# ----------------- TAB 1: ROC CURVE & COMPARISON -----------------
with tab_roc:
    col_r1, col_r2 = st.columns([3, 2])

    with col_r1:
        st.subheader("Multi-Model ROC Curve")
        palette = ["#38bdf8", "#a855f7", "#10b981", "#f472b6", "#fbbf24"]
        fig_roc = go.Figure()

        # Diagonal chance baseline
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.500)",
            line=dict(color="#64748b", dash="dash", width=2)
        ))

        for idx, (m_name, m_data) in enumerate(model_results.items()):
            color = palette[idx % len(palette)]
            is_primary = (m_name == primary_model_name)
            fig_roc.add_trace(go.Scatter(
                x=m_data["fpr"],
                y=m_data["tpr"],
                mode="lines",
                name=f"{m_name} (AUC = {m_data['auc']:.4f})",
                line=dict(color=color, width=3.5 if is_primary else 2),
                fill="tozeroy" if is_primary else None,
                fillcolor="rgba(56, 189, 248, 0.12)" if is_primary else None
            ))

        # Optimal Youden's J point on primary model
        fig_roc.add_trace(go.Scatter(
            x=[primary_res["opt_fpr"]],
            y=[primary_res["opt_tpr"]],
            mode="markers+text",
            name=f"Optimal Youden's J (τ={primary_res['opt_thresh']:.2f})",
            marker=dict(size=12, color="#10b981", symbol="star", line=dict(color="#ffffff", width=1.5)),
            text=[f"Opt J ({primary_res['opt_thresh']:.2f})"],
            textposition="bottom right"
        ))

        # Active threshold operating point
        fig_roc.add_trace(go.Scatter(
            x=[fpr_tau],
            y=[tpr_tau],
            mode="markers+text",
            name=f"Active Cutoff (τ={tau:.2f})",
            marker=dict(size=13, color="#facc15", symbol="circle", line=dict(color="#0f172a", width=2)),
            text=[f"τ={tau:.2f}"],
            textposition="top left"
        ))

        fig_roc.update_layout(
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#0b0f19",
            font=dict(color="#e2e8f0"),
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Sensitivity / Recall)",
            xaxis=dict(range=[-0.02, 1.02], gridcolor="#1e293b"),
            yaxis=dict(range=[-0.02, 1.05], gridcolor="#1e293b"),
            height=480,
            margin=dict(l=15, r=15, t=20, b=20),
            legend=dict(yanchor="bottom", y=0.04, xanchor="right", x=0.98, bgcolor="rgba(15,23,42,0.7)")
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_r2:
        st.subheader(f"Operating Point @ τ = {tau:.2f}")
        st.markdown(f"""
        <div style="background:#1e293b; border-radius:12px; padding:16px; border:1px solid #334155; margin-bottom:14px;">
            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:10px; font-size:0.85rem;">
                <div style="background:rgba(16, 185, 129, 0.15); border:1px solid #10b981; padding:10px; border-radius:8px;">
                    <span style="color:#6ee7b7; font-weight:bold;">True Positive (TP):</span><br>
                    <span style="font-size:1.3rem; font-family:monospace; color:#f8fafc;">{tp}</span>
                </div>
                <div style="background:rgba(244, 63, 94, 0.15); border:1px solid #f43f5e; padding:10px; border-radius:8px;">
                    <span style="color:#fda4af; font-weight:bold;">False Positive (FP):</span><br>
                    <span style="font-size:1.3rem; font-family:monospace; color:#f8fafc;">{fp}</span>
                </div>
                <div style="background:rgba(245, 158, 11, 0.15); border:1px solid #f59e0b; padding:10px; border-radius:8px;">
                    <span style="color:#fcd34d; font-weight:bold;">False Negative (FN):</span><br>
                    <span style="font-size:1.3rem; font-family:monospace; color:#f8fafc;">{fn}</span>
                </div>
                <div style="background:rgba(56, 189, 248, 0.15); border:1px solid #38bdf8; padding:10px; border-radius:8px;">
                    <span style="color:#7dd3fc; font-weight:bold;">True Negative (TN):</span><br>
                    <span style="font-size:1.3rem; font-family:monospace; color:#f8fafc;">{tn}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Accuracy", f"{acc_tau * 100:.1f}%")
        m_col2.metric("Precision", f"{prec_tau * 100:.1f}%")
        m_col3.metric("F1-Score", f"{f1_tau * 100:.1f}%")

        st.markdown("#### Model Leaderboard")
        lb_rows = [
            {
                "Model": name,
                "AUC-ROC": f"{d['auc']:.4f}",
                "Gini": f"{d['gini']:.4f}",
                "PR-AUC": f"{d['ap']:.4f}",
                "Best τ": f"{d['opt_thresh']:.2f}"
            }
            for name, d in model_results.items()
        ]
        st.dataframe(pd.DataFrame(lb_rows).sort_values("AUC-ROC", ascending=False), hide_index=True, use_container_width=True)

# ----------------- TAB 2: SCORE DISTRIBUTION -----------------
with tab_dist:
    st.subheader("Predicted Probability Distribution & Threshold Cutoff")
    st.caption("Notice how overlapping class score distributions dictate the irreducible trade-off between False Positives and False Negatives as you slide τ.")

    neg_scores = y_scores_primary[y_test == 0]
    pos_scores = y_scores_primary[y_test == 1]

    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=neg_scores,
        nbinsx=25,
        name="Actual Negative (Class 0)",
        marker_color="rgba(56, 189, 248, 0.65)",
        opacity=0.75
    ))
    fig_dist.add_trace(go.Histogram(
        x=pos_scores,
        nbinsx=25,
        name="Actual Positive (Class 1)",
        marker_color="rgba(236, 72, 153, 0.65)",
        opacity=0.75
    ))

    fig_dist.add_vline(
        x=tau,
        line_width=3,
        line_dash="dash",
        line_color="#facc15",
        annotation_text=f"Cutoff τ = {tau:.2f}",
        annotation_position="top right",
        annotation_font_color="#facc15"
    )

    fig_dist.update_layout(
        barmode="overlay",
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#0b0f19",
        font=dict(color="#e2e8f0"),
        xaxis_title="Predicted Probability P(y = 1 | x)",
        yaxis_title="Sample Count",
        xaxis=dict(range=[0, 1], gridcolor="#1e293b"),
        yaxis=dict(gridcolor="#1e293b"),
        height=440,
        margin=dict(l=15, r=15, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# ----------------- TAB 3: 3D ROC MANIFOLD -----------------
with tab_3d:
    st.subheader("3D ROC-Threshold Trajectory (FPR × TPR × Threshold τ)")
    st.caption("Rotate the 3D manifold to inspect how the threshold parameter τ traces out the ROC curve from (0, 0) to (1, 1).")

    thresh_clipped = np.clip(primary_res["thresholds"], 0.0, 1.0)
    fig_3d = go.Figure()

    fig_3d.add_trace(go.Scatter3d(
        x=primary_res["fpr"],
        y=primary_res["tpr"],
        z=thresh_clipped,
        mode="lines+markers",
        name="ROC-Threshold Trajectory",
        line=dict(color=thresh_clipped, colorscale="Viridis", width=6),
        marker=dict(size=4, color=thresh_clipped, colorscale="Viridis", colorbar=dict(title="Threshold τ"))
    ))

    fig_3d.add_trace(go.Scatter3d(
        x=[fpr_tau],
        y=[tpr_tau],
        z=[tau],
        mode="markers+text",
        name=f"Active Operating Point (τ={tau:.2f})",
        marker=dict(size=10, color="#facc15", symbol="diamond"),
        text=[f"τ={tau:.2f}"],
        textposition="top center"
    ))

    fig_3d.update_layout(
        scene=dict(
            xaxis_title="FPR (1 - Specificity)",
            yaxis_title="TPR (Sensitivity)",
            zaxis_title="Threshold (τ)",
            bgcolor="#0b0f19",
            xaxis=dict(backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[0, 1]),
            yaxis=dict(backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[0, 1]),
            zaxis=dict(backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[0, 1])
        ),
        paper_bgcolor="#030712",
        font=dict(color="#e2e8f0"),
        height=520,
        margin=dict(l=0, r=0, t=10, b=10)
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# ----------------- TAB 4: PR CURVE & KS STATISTIC -----------------
with tab_ks:
    col_k1, col_k2 = st.columns(2)

    with col_k1:
        st.subheader("Precision-Recall (PR) Curve")
        fig_pr = go.Figure()
        for idx, (m_name, m_data) in enumerate(model_results.items()):
            fig_pr.add_trace(go.Scatter(
                x=m_data["rec"], y=m_data["prec"],
                mode="lines",
                name=f"{m_name} (AP = {m_data['ap']:.3f})",
                line=dict(width=2.5)
            ))
        fig_pr.update_layout(
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="Recall", yaxis_title="Precision",
            height=380, margin=dict(l=10, r=10, t=20, b=20)
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with col_k2:
        st.subheader("TPR & FPR vs Threshold (KS Separation)")
        t_clean = np.clip(primary_res["thresholds"], 0.0, 1.0)
        fig_ks = go.Figure()
        fig_ks.add_trace(go.Scatter(x=t_clean, y=primary_res["tpr"], mode="lines", name="TPR (Sensitivity)", line=dict(color="#10b981", width=2.5)))
        fig_ks.add_trace(go.Scatter(x=t_clean, y=primary_res["fpr"], mode="lines", name="FPR (False Positive Rate)", line=dict(color="#f43f5e", width=2.5)))
        fig_ks.add_vline(x=primary_res["opt_thresh"], line_dash="dash", line_color="#facc15", annotation_text=f"Max KS / Youden J = {primary_res['max_j']:.3f}")
        fig_ks.update_layout(
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="Decision Threshold (τ)", yaxis_title="Rate",
            xaxis=dict(range=[0, 1]), height=380, margin=dict(l=10, r=10, t=20, b=20)
        )
        st.plotly_chart(fig_ks, use_container_width=True)

# ----------------- TAB 5: THRESHOLD SWEEP TABLE -----------------
with tab_table:
    st.subheader("Threshold Operating Table & Export")
    sweep_df = pd.DataFrame({
        "Threshold": np.round(np.clip(primary_res["thresholds"], 0.0, 1.0), 4),
        "FPR": np.round(primary_res["fpr"], 4),
        "TPR": np.round(primary_res["tpr"], 4),
        "Specificity (1-FPR)": np.round(1.0 - primary_res["fpr"], 4),
        "Youden_J (TPR-FPR)": np.round(primary_res["tpr"] - primary_res["fpr"], 4)
    })

    st.dataframe(
        sweep_df.style.highlight_max(subset=["Youden_J (TPR-FPR)"], color="#065f46"),
        use_container_width=True,
        hide_index=True
    )

    csv_buf = io.StringIO()
    sweep_df.to_csv(csv_buf, index=False)
    st.download_button(
        label="📥 Download ROC Threshold Curve CSV",
        data=csv_buf.getvalue(),
        file_name=f"roc_curve_{primary_model_name.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )
