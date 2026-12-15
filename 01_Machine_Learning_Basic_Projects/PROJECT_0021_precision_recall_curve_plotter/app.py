import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    roc_curve, auc, confusion_matrix, accuracy_score
)
import plotly.graph_objects as go
import io

# Page Configuration
st.set_page_config(
    page_title="Precision-Recall Curve Plotter Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #f43f5e, #a855f7, #38bdf8);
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
st.sidebar.markdown("## 🎯 PR Curve Studio")
st.sidebar.markdown("### Imbalanced Dataset Setup")

dataset_source = st.sidebar.selectbox(
    "Dataset Source:",
    ["Project 021 Baseline (90:10, N=1200)", "Custom Imbalance Lab", "Breast Cancer Diagnostic"],
    index=0
)

if dataset_source == "Custom Imbalance Lab":
    n_samples = st.sidebar.slider("Total Samples (N):", 400, 3000, 1200, 100)
    pos_ratio = st.sidebar.slider("Positive Class Prevalence (π):", 0.02, 0.50, 0.10, 0.02)
    class_sep = st.sidebar.slider("Class Separability:", 0.3, 2.5, 1.0, 0.1)
    test_size = st.sidebar.slider("Test Split Ratio:", 0.15, 0.50, 0.30, 0.05)
else:
    n_samples = 1200
    pos_ratio = 0.10
    class_sep = 1.0
    test_size = st.sidebar.slider("Test Split Ratio:", 0.15, 0.50, 0.30, 0.05)

seed = st.sidebar.number_input("Random Seed:", value=42, step=1)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Model Comparison")
all_models = [
    "Random Forest (Baseline)",
    "Random Forest (Balanced Weights)",
    "Gradient Boosting",
    "Logistic Regression",
    "Logistic Regression (Balanced)",
    "Support Vector Machine (SVC)"
]
selected_models = st.sidebar.multiselect(
    "Models to Plot:",
    all_models,
    default=["Random Forest (Baseline)", "Gradient Boosting", "Logistic Regression"]
)
if not selected_models:
    selected_models = ["Random Forest (Baseline)"]

primary_model_name = st.sidebar.selectbox(
    "Primary Model for Threshold Tuning:",
    selected_models,
    index=0
)

# F-beta weight
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚖️ F-Beta & Cutoff Threshold")
beta_val = st.sidebar.slider(
    "F-Beta Priority (β):",
    min_value=0.25,
    max_value=3.0,
    value=1.0,
    step=0.25,
    help="β < 1 prioritizes Precision; β = 1 is balanced F1; β > 1 prioritizes Recall."
)

# ----------------- DATA & MODEL PIPELINE -----------------
@st.cache_data
def load_dataset(source, n_samp, pos_r, sep, t_size, rnd_seed):
    if source == "Breast Cancer Diagnostic":
        data = load_breast_cancer()
        X, y = data.data, data.target
    elif source == "Custom Imbalance Lab":
        X, y = make_classification(
            n_samples=n_samp,
            n_features=10,
            n_informative=6,
            class_sep=sep,
            weights=[1.0 - pos_r, pos_r],
            random_state=rnd_seed
        )
    else:
        # Exact Project 021 baseline
        X, y = make_classification(
            n_samples=1200,
            n_features=10,
            weights=[0.9, 0.1],
            random_state=rnd_seed
        )

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=t_size, random_state=rnd_seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    return X_tr_s, X_te_s, y_tr, y_te, float(y.mean())

X_train, X_test, y_train, y_test, full_prevalence = load_dataset(
    dataset_source, n_samples, pos_ratio, class_sep, test_size, int(seed)
)
test_prevalence = float(y_test.mean())

@st.cache_data
def train_models(model_names, X_tr, X_te, y_tr, y_te, beta, rnd_seed):
    results = {}
    for name in model_names:
        if name == "Random Forest (Baseline)":
            clf = RandomForestClassifier(n_estimators=100, random_state=rnd_seed)
        elif name == "Random Forest (Balanced Weights)":
            clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=rnd_seed)
        elif name == "Gradient Boosting":
            clf = GradientBoostingClassifier(random_state=rnd_seed)
        elif name == "Logistic Regression":
            clf = LogisticRegression(random_state=rnd_seed)
        elif name == "Logistic Regression (Balanced)":
            clf = LogisticRegression(class_weight="balanced", random_state=rnd_seed)
        else:
            clf = SVC(probability=True, random_state=rnd_seed)

        clf.fit(X_tr, y_tr)
        y_scores = clf.predict_proba(X_te)[:, 1]
        prec, rec, pr_thresh = precision_recall_curve(y_te, y_scores)
        ap = average_precision_score(y_te, y_scores)
        fpr, tpr, _ = roc_curve(y_te, y_scores)
        roc_auc = auc(fpr, tpr)

        # Compute F-beta across valid thresholds (prec[:-1], rec[:-1], pr_thresh)
        p_t = prec[:-1]
        r_t = rec[:-1]
        denom = (beta**2 * p_t) + r_t
        f_beta = np.where(denom > 0, (1 + beta**2) * (p_t * r_t) / denom, 0.0)
        best_idx = int(np.argmax(f_beta)) if len(f_beta) > 0 else 0

        results[name] = {
            "y_scores": y_scores,
            "prec": prec,
            "rec": rec,
            "pr_thresh": pr_thresh,
            "ap": ap,
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": roc_auc,
            "opt_thresh": float(pr_thresh[best_idx]) if len(pr_thresh) > 0 else 0.5,
            "opt_prec": float(p_t[best_idx]) if len(p_t) > 0 else 0.0,
            "opt_rec": float(r_t[best_idx]) if len(r_t) > 0 else 0.0,
            "opt_fbeta": float(f_beta[best_idx]) if len(f_beta) > 0 else 0.0
        }
    return results

model_results = train_models(tuple(selected_models), X_train, X_test, y_train, y_test, beta_val, int(seed))
primary_res = model_results[primary_model_name]

snap_btn = st.sidebar.button(f"✨ Snap to Max F{beta_val:g}", use_container_width=True)
if "pr_tau" not in st.session_state:
    st.session_state.pr_tau = 0.50
if snap_btn:
    st.session_state.pr_tau = round(float(np.clip(primary_res["opt_thresh"], 0.01, 0.99)), 2)

tau = st.sidebar.slider(
    "Decision Threshold (τ):",
    min_value=0.01,
    max_value=0.99,
    value=float(np.clip(st.session_state.pr_tau, 0.01, 0.99)),
    step=0.01
)
st.session_state.pr_tau = tau

# Live metrics at cutoff tau
y_scores_p = primary_res["y_scores"]
y_pred_tau = (y_scores_p >= tau).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_tau).ravel()
prec_tau = tp / (tp + fp) if (tp + fp) > 0 else 1.0
rec_tau = tp / (tp + fn) if (tp + fn) > 0 else 0.0
denom_tau = (beta_val**2 * prec_tau) + rec_tau
fbeta_tau = ((1 + beta_val**2) * prec_tau * rec_tau / denom_tau) if denom_tau > 0 else 0.0
ap_lift = primary_res["ap"] / test_prevalence if test_prevalence > 0 else 0.0

# ----------------- HEADER & KPI ROW -----------------
st.markdown('<div class="main-title">Precision-Recall Curve Plotter Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Evaluate rare-event & imbalanced classifiers using Average Precision (AP), iso-F1 contours, and precision-recall trade-offs.</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#f43f5e;">{primary_res['ap']:.4f}</div><div class="stat-lbl">Average Precision (AP)</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#38bdf8;">{test_prevalence * 100:.1f}%</div><div class="stat-lbl">Baseline Random AP</div></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#10b981;">{prec_tau * 100:.1f}%</div><div class="stat-lbl">Precision @ τ={tau:.2f}</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#a855f7;">{rec_tau * 100:.1f}%</div><div class="stat-lbl">Recall @ τ={tau:.2f}</div></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#facc15;">{fbeta_tau:.3f}</div><div class="stat-lbl">F{beta_val:g}-Score ({ap_lift:.1f}x Lift)</div></div>""", unsafe_allow_html=True)

st.markdown("")

# ----------------- TABS WORKSPACE -----------------
tab_pr, tab_pr_vs_roc, tab_thresh, tab_3d, tab_data = st.tabs([
    "🎯 Precision-Recall & Iso-F1 Contours",
    "⚖️ Why PR Beats ROC on Imbalance",
    "🎚️ Precision & Recall vs. Threshold",
    "🪐 3D Precision-Recall-Threshold",
    "📋 Cutoff Table & Export"
])

# ----------------- TAB 1: PR CURVE & ISO-F1 CONTOURS -----------------
with tab_pr:
    col_p1, col_p2 = st.columns([3, 2])

    with col_p1:
        st.subheader("Precision-Recall Curve with Iso-F1 Contours")
        show_iso = st.checkbox("Show Iso-F1 Reference Curves (0.2, 0.4, 0.6, 0.8)", value=True)

        fig_pr = go.Figure()

        # Iso-F1 contour curves
        if show_iso:
            r_grid = np.linspace(0.01, 1.0, 120)
            for f_val in [0.2, 0.4, 0.6, 0.8]:
                valid = r_grid > (f_val / 2.0)
                r_valid = r_grid[valid]
                p_valid = (f_val * r_valid) / (2.0 * r_valid - f_val)
                keep = p_valid <= 1.0
                fig_pr.add_trace(go.Scatter(
                    x=r_valid[keep],
                    y=p_valid[keep],
                    mode="lines",
                    line=dict(color="rgba(148, 163, 184, 0.25)", dash="dot", width=1.2),
                    name=f"Iso-F1 = {f_val:.1f}",
                    hoverinfo="skip",
                    showlegend=False
                ))

        # No-skill baseline = test prevalence
        fig_pr.add_trace(go.Scatter(
            x=[0, 1], y=[test_prevalence, test_prevalence],
            mode="lines",
            name=f"No-Skill Baseline (AP = {test_prevalence:.3f})",
            line=dict(color="#64748b", dash="dash", width=2)
        ))

        palette = ["#f43f5e", "#38bdf8", "#10b981", "#a855f7", "#fbbf24", "#2dd4bf"]
        for idx, (m_name, m_data) in enumerate(model_results.items()):
            color = palette[idx % len(palette)]
            is_primary = (m_name == primary_model_name)
            fig_pr.add_trace(go.Scatter(
                x=m_data["rec"],
                y=m_data["prec"],
                mode="lines",
                name=f"{m_name} (AP = {m_data['ap']:.4f})",
                line=dict(color=color, width=3.5 if is_primary else 2, shape="hv"),
                fill="tozeroy" if is_primary else None,
                fillcolor="rgba(244, 63, 94, 0.12)" if is_primary else None
            ))

        # Optimal F-beta marker
        fig_pr.add_trace(go.Scatter(
            x=[primary_res["opt_rec"]],
            y=[primary_res["opt_prec"]],
            mode="markers+text",
            name=f"Max F{beta_val:g} (τ={primary_res['opt_thresh']:.2f})",
            marker=dict(size=12, color="#10b981", symbol="star", line=dict(color="#ffffff", width=1.5)),
            text=[f"Max F{beta_val:g}"],
            textposition="bottom left"
        ))

        # Active threshold marker
        fig_pr.add_trace(go.Scatter(
            x=[rec_tau],
            y=[prec_tau],
            mode="markers+text",
            name=f"Active Cutoff (τ={tau:.2f})",
            marker=dict(size=13, color="#facc15", symbol="circle", line=dict(color="#0f172a", width=2)),
            text=[f"τ={tau:.2f}"],
            textposition="top right"
        ))

        fig_pr.update_layout(
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#0b0f19",
            font=dict(color="#e2e8f0"),
            xaxis_title="Recall (True Positive Rate)",
            yaxis_title="Precision (Positive Predictive Value)",
            xaxis=dict(range=[-0.02, 1.03], gridcolor="#1e293b"),
            yaxis=dict(range=[-0.02, 1.05], gridcolor="#1e293b"),
            height=480,
            margin=dict(l=15, r=15, t=20, b=20),
            legend=dict(yanchor="bottom", y=0.04, xanchor="left", x=0.02, bgcolor="rgba(15,23,42,0.75)")
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with col_p2:
        st.subheader(f"Confusion Counts @ τ = {tau:.2f}")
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

        st.markdown("#### Model Leaderboard (AP vs. ROC-AUC)")
        lb_df = pd.DataFrame([
            {
                "Model": name,
                "AP (PR-AUC)": f"{d['ap']:.4f}",
                "ROC-AUC": f"{d['roc_auc']:.4f}",
                f"Best F{beta_val:g}": f"{d['opt_fbeta']:.3f}",
                "Opt τ": f"{d['opt_thresh']:.2f}"
            }
            for name, d in model_results.items()
        ]).sort_values("AP (PR-AUC)", ascending=False)
        st.dataframe(lb_df, hide_index=True, use_container_width=True)

# ----------------- TAB 2: PR VS ROC ON IMBALANCE -----------------
with tab_pr_vs_roc:
    st.subheader("PR Curve vs. ROC Curve Comparison")
    st.info(
        f"Current positive class prevalence is **{test_prevalence*100:.1f}%**. "
        "Because ROC uses False Positive Rate (`FP / (FP + TN)`), massive True Negative counts can hide large numbers of False Alarms. "
        "Precision (`TP / (TP + FP)`) ignores True Negatives completely, making the PR curve an honest indicator for imbalanced tasks."
    )

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        fig_pr_cmp = go.Figure()
        for name, d in model_results.items():
            fig_pr_cmp.add_trace(go.Scatter(x=d["rec"], y=d["prec"], mode="lines", name=f"{name} (AP={d['ap']:.3f})"))
        fig_pr_cmp.add_hline(y=test_prevalence, line_dash="dash", line_color="#64748b", annotation_text="Random Baseline")
        fig_pr_cmp.update_layout(
            title="Precision-Recall Curves",
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="Recall", yaxis_title="Precision", height=380, margin=dict(l=10, r=10, t=35, b=20)
        )
        st.plotly_chart(fig_pr_cmp, use_container_width=True)

    with col_c2:
        fig_roc_cmp = go.Figure()
        for name, d in model_results.items():
            fig_roc_cmp.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines", name=f"{name} (AUC={d['roc_auc']:.3f})"))
        fig_roc_cmp.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.50)", line=dict(dash="dash", color="#64748b")))
        fig_roc_cmp.update_layout(
            title="ROC Curves (Same Models)",
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
            xaxis_title="FPR", yaxis_title="TPR", height=380, margin=dict(l=10, r=10, t=35, b=20)
        )
        st.plotly_chart(fig_roc_cmp, use_container_width=True)

# ----------------- TAB 3: PRECISION & RECALL VS THRESHOLD -----------------
with tab_thresh:
    st.subheader("Precision, Recall & F-Beta Across Decision Thresholds")
    p_t = primary_res["prec"][:-1]
    r_t = primary_res["rec"][:-1]
    t_arr = primary_res["pr_thresh"]
    denom_arr = (beta_val**2 * p_t) + r_t
    f_arr = np.where(denom_arr > 0, (1 + beta_val**2) * (p_t * r_t) / denom_arr, 0.0)

    fig_tr = go.Figure()
    fig_tr.add_trace(go.Scatter(x=t_arr, y=p_t, mode="lines", name="Precision", line=dict(color="#10b981", width=2.5)))
    fig_tr.add_trace(go.Scatter(x=t_arr, y=r_t, mode="lines", name="Recall", line=dict(color="#a855f7", width=2.5)))
    fig_tr.add_trace(go.Scatter(x=t_arr, y=f_arr, mode="lines", name=f"F{beta_val:g}-Score", line=dict(color="#f43f5e", width=2.5, dash="dot")))
    fig_tr.add_vline(x=tau, line_dash="dash", line_color="#facc15", annotation_text=f"Active τ = {tau:.2f}")

    fig_tr.update_layout(
        paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
        xaxis_title="Decision Threshold (τ)", yaxis_title="Score",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1.05]),
        height=420, margin=dict(l=10, r=10, t=20, b=20)
    )
    st.plotly_chart(fig_tr, use_container_width=True)

# ----------------- TAB 4: 3D PR-THRESHOLD MANIFOLD -----------------
with tab_3d:
    st.subheader("3D Precision × Recall × Threshold Trajectory")
    t_3d = primary_res["pr_thresh"]
    p_3d = primary_res["prec"][:-1]
    r_3d = primary_res["rec"][:-1]

    fig_3d = go.Figure()
    fig_3d.add_trace(go.Scatter3d(
        x=r_3d, y=p_3d, z=t_3d,
        mode="lines+markers",
        name="PR-Threshold Trajectory",
        line=dict(color=t_3d, colorscale="Plasma", width=6),
        marker=dict(size=4, color=t_3d, colorscale="Plasma", colorbar=dict(title="Threshold τ"))
    ))
    fig_3d.add_trace(go.Scatter3d(
        x=[rec_tau], y=[prec_tau], z=[tau],
        mode="markers+text",
        name=f"Active Cutoff (τ={tau:.2f})",
        marker=dict(size=10, color="#facc15", symbol="diamond"),
        text=[f"τ={tau:.2f}"],
        textposition="top center"
    ))

    fig_3d.update_layout(
        scene=dict(
            xaxis_title="Recall",
            yaxis_title="Precision",
            zaxis_title="Threshold (τ)",
            bgcolor="#0b0f19",
            xaxis=dict(backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[0, 1]),
            yaxis=dict(backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[0, 1]),
            zaxis=dict(backgroundcolor="#0b0f19", gridcolor="#1e293b", range=[0, 1])
        ),
        paper_bgcolor="#030712", font=dict(color="#e2e8f0"),
        height=520, margin=dict(l=0, r=0, t=10, b=10)
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# ----------------- TAB 5: CUTOFF TABLE & EXPORT -----------------
with tab_data:
    st.subheader("Precision-Recall Cutoff Table")
    p_c = primary_res["prec"][:-1]
    r_c = primary_res["rec"][:-1]
    t_c = primary_res["pr_thresh"]
    d_c = (beta_val**2 * p_c) + r_c
    f_c = np.where(d_c > 0, (1 + beta_val**2) * (p_c * r_c) / d_c, 0.0)

    pr_df = pd.DataFrame({
        "Threshold": np.round(t_c, 4),
        "Precision": np.round(p_c, 4),
        "Recall": np.round(r_c, 4),
        f"F{beta_val:g}_Score": np.round(f_c, 4)
    })

    st.dataframe(
        pr_df.style.highlight_max(subset=[f"F{beta_val:g}_Score"], color="#065f46"),
        use_container_width=True,
        hide_index=True
    )

    csv_buf = io.StringIO()
    pr_df.to_csv(csv_buf, index=False)
    st.download_button(
        label="📥 Download Precision-Recall Curve CSV",
        data=csv_buf.getvalue(),
        file_name=f"pr_curve_{primary_model_name.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )
