import streamlit as st
import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
    QuantileTransformer, PowerTransformer, Normalizer
)
from sklearn.datasets import load_wine, make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go
import io

# Page Configuration
st.set_page_config(
    page_title="Data Normalization & Scaling Studio",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10b981, #38bdf8, #a855f7);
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
st.sidebar.markdown("## ⚖️ Normalization Studio")
st.sidebar.markdown("### Dataset & Outlier Controls")

dataset_source = st.sidebar.selectbox(
    "Choose Dataset:",
    [
        "Project 023 Baseline (Wide Scale + Outlier)",
        "Skewed Multi-Scale Synthetic (N=250)",
        "Wine Chemical Features (Multi-Scale Real)",
        "Upload Custom CSV"
    ],
    index=0
)

include_outlier = True
outlier_multiplier = 1.0
if dataset_source.startswith("Project 023"):
    include_outlier = st.sidebar.checkbox("Include Extreme Outlier ([95, 50000])", value=True)
    if include_outlier:
        outlier_multiplier = st.sidebar.slider("Outlier Magnitude Scale:", 0.2, 3.0, 1.0, 0.2)

uploaded_csv = None
if dataset_source == "Upload Custom CSV":
    uploaded_csv = st.sidebar.file_uploader("Upload Numeric CSV:", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 Active Scaler")
SCALER_NAMES = [
    "StandardScaler (Z-Score)",
    "MinMaxScaler [0, 1]",
    "RobustScaler (Median & IQR)",
    "MaxAbsScaler [-1, 1]",
    "PowerTransformer (Yeo-Johnson)",
    "QuantileTransformer (Normal)",
    "L2 Normalizer (Unit Row Norm)"
]
active_scaler_name = st.sidebar.selectbox("Primary Scaler to Inspect:", SCALER_NAMES, index=2)

# ----------------- DATA LOADING -----------------
def get_baseline_df(with_outlier=True, mult=1.0):
    rows = [
        [10.0, 1000.0],
        [12.0, 1100.0],
        [15.0, 1050.0],
        [11.0, 980.0],
    ]
    if with_outlier:
        rows.append([round(95.0 * mult, 1), round(50000.0 * mult, 1)])
    return pd.DataFrame(rows, columns=["Feature_1_Small", "Feature_2_Large"])

@st.cache_data
def get_synthetic_skewed():
    np.random.seed(42)
    n = 250
    f1 = np.random.normal(50, 8, n)
    f2 = np.random.lognormal(mean=7.0, sigma=1.1, size=n)  # Heavily skewed
    f3 = np.concatenate([np.random.normal(10, 2, n - 5), np.array([180, 210, 250, 195, 230])])
    return pd.DataFrame({"Normal_F1": f1, "Skewed_Income_F2": f2, "Outlier_Sensor_F3": f3})

@st.cache_data
def get_wine_df():
    wine = load_wine(as_frame=True)
    cols = ["alcohol", "malic_acid", "magnesium", "proline", "flavanoids"]
    return wine.frame[cols]

if "p23_df" not in st.session_state:
    st.session_state.p23_df = get_baseline_df(True, 1.0)

if dataset_source.startswith("Project 023"):
    df_raw = get_baseline_df(include_outlier, outlier_multiplier)
elif dataset_source.startswith("Skewed"):
    df_raw = get_synthetic_skewed()
elif dataset_source.startswith("Wine"):
    df_raw = get_wine_df()
else:
    if uploaded_csv is not None:
        df_tmp = pd.read_csv(uploaded_csv).select_dtypes(include=[np.number]).dropna()
        if df_tmp.empty:
            st.error("Uploaded CSV has no valid numeric columns.")
            st.stop()
        df_raw = df_tmp
    else:
        st.info("Upload a CSV file in the sidebar or pick a preset dataset.")
        st.stop()

# ----------------- SCALER FACTORY -----------------
def apply_scaler(name, dataframe):
    vals = dataframe.values.astype(float)
    if name.startswith("StandardScaler"):
        scaler = StandardScaler()
    elif name.startswith("MinMaxScaler"):
        scaler = MinMaxScaler()
    elif name.startswith("RobustScaler"):
        scaler = RobustScaler()
    elif name.startswith("MaxAbsScaler"):
        scaler = MaxAbsScaler()
    elif name.startswith("PowerTransformer"):
        scaler = PowerTransformer(method="yeo-johnson")
    elif name.startswith("QuantileTransformer"):
        n_q = min(100, max(2, len(dataframe)))
        scaler = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=42)
    else:
        scaler = Normalizer(norm="l2")

    scaled_vals = scaler.fit_transform(vals)
    return pd.DataFrame(scaled_vals, columns=dataframe.columns, index=dataframe.index)

df_scaled = apply_scaler(active_scaler_name, df_raw)
df_std = apply_scaler("StandardScaler (Z-Score)", df_raw)
df_minmax = apply_scaler("MinMaxScaler [0, 1]", df_raw)
df_robust = apply_scaler("RobustScaler (Median & IQR)", df_raw)

# ----------------- KPI STATS -----------------
st.markdown('<div class="main-title">Data Normalization &amp; Scaling Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Compare StandardScaler, MinMaxScaler, RobustScaler, Power &amp; Quantile transforms under wide feature scales and extreme outliers.</div>', unsafe_allow_html=True)

col_names = df_raw.columns.tolist()
raw_ranges = df_raw.max() - df_raw.min()
scale_ratio = float(raw_ranges.max() / max(raw_ranges.min(), 1e-9))

scaled_ranges = df_scaled.max() - df_scaled.min()
after_ratio = float(scaled_ranges.max() / max(scaled_ranges.min(), 1e-9))

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#38bdf8;">{len(df_raw)} × {df_raw.shape[1]}</div><div class="stat-lbl">Dataset Shape</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#f43f5e;">{scale_ratio:,.1f}×</div><div class="stat-lbl">Raw Scale Disparity</div></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#10b981;">{after_ratio:.2f}×</div><div class="stat-lbl">Scaled Range Ratio</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#a855f7;">{df_scaled.mean().mean():+.3f}</div><div class="stat-lbl">Global Mean After</div></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#facc15;">{df_scaled.median().median():+.3f}</div><div class="stat-lbl">Global Median After</div></div>""", unsafe_allow_html=True)

st.markdown("")

# ----------------- TABS WORKSPACE -----------------
tab_compare, tab_space, tab_ml, tab_editor, tab_math = st.tabs([
    "📊 Scaler Comparison & Outlier Impact",
    "🪐 2D Feature Space Alignment",
    "🤖 Downstream ML Accuracy Benchmark",
    "✏️ Live Matrix Editor & Export",
    "📖 Mathematical Guide & Cheat Sheet"
])

# ----------------- TAB 1: SCALER COMPARISON -----------------
with tab_compare:
    st.subheader("Side-by-Side Comparison: Standard vs. MinMax vs. Robust")
    target_col = st.selectbox("Inspect Feature Distribution:", col_names, index=min(1, len(col_names) - 1))

    if len(df_raw) <= 20:
        # Small dataset: strip/bar comparison per sample so every point (and outlier squishing) is crystal clear
        comp_df = pd.DataFrame({
            "Sample": [f"Row {i}" for i in range(len(df_raw))],
            "Raw": df_raw[target_col].values,
            "StandardScaler": df_std[target_col].values,
            "MinMaxScaler": df_minmax[target_col].values,
            "RobustScaler": df_robust[target_col].values,
            active_scaler_name.split()[0]: df_scaled[target_col].values
        })

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_raw = px.bar(
                comp_df, x="Sample", y="Raw",
                title=f"Raw Values — {target_col}",
                color="Raw", color_continuous_scale="Reds", text_auto=".1f"
            )
            fig_raw.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=360, coloraxis_showscale=False)
            st.plotly_chart(fig_raw, use_container_width=True)

        with col_c2:
            melted = comp_df.melt(id_vars="Sample", value_vars=["StandardScaler", "MinMaxScaler", "RobustScaler"], var_name="Scaler", value_name="Scaled Value")
            fig_cmp = px.bar(
                melted, x="Sample", y="Scaled Value", color="Scaler", barmode="group",
                title=f"Scaled Values Comparison — {target_col}",
                color_discrete_map={"StandardScaler": "#38bdf8", "MinMaxScaler": "#f43f5e", "RobustScaler": "#10b981"}
            )
            fig_cmp.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=360)
            st.plotly_chart(fig_cmp, use_container_width=True)

        if dataset_source.startswith("Project 023") and include_outlier:
            st.warning(
                "🔍 **Outlier Squishing Effect**: Notice in `MinMaxScaler`, the extreme outlier (`50,000`) forces rows 0–3 to compress near `0.00`, erasing differences among normal points. "
                "`RobustScaler` centers the median at `0.0` and scales via IQR so normal points remain cleanly separated!"
            )
    else:
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            fig_h1 = px.histogram(df_raw, x=target_col, nbins=30, marginal="box", title=f"Raw Distribution: {target_col}", color_discrete_sequence=["#f43f5e"])
            fig_h1.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=380)
            st.plotly_chart(fig_h1, use_container_width=True)
        with col_h2:
            fig_h2 = px.histogram(df_scaled, x=target_col, nbins=30, marginal="box", title=f"{active_scaler_name}: {target_col}", color_discrete_sequence=["#10b981"])
            fig_h2.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=380)
            st.plotly_chart(fig_h2, use_container_width=True)

    # Summary Statistics Table
    st.markdown("#### Statistical Summary Comparison")
    stats_summary = pd.DataFrame({
        "Feature": col_names,
        "Raw Mean": np.round(df_raw.mean().values, 2),
        "Raw Std": np.round(df_raw.std().values, 2),
        "Raw Median": np.round(df_raw.median().values, 2),
        "Scaled Mean": np.round(df_scaled.mean().values, 3),
        "Scaled Std": np.round(df_scaled.std().values, 3),
        "Scaled Min": np.round(df_scaled.min().values, 3),
        "Scaled Max": np.round(df_scaled.max().values, 3)
    })
    st.dataframe(stats_summary, hide_index=True, use_container_width=True)

# ----------------- TAB 2: 2D FEATURE SPACE -----------------
with tab_space:
    st.subheader("2D Geometry Before vs. After Scaling")
    if len(col_names) >= 2:
        c_x, c_y = st.columns(2)
        with c_x:
            fx = st.selectbox("X Feature:", col_names, index=0, key="sp_x")
        with c_y:
            fy = st.selectbox("Y Feature:", [c for c in col_names if c != fx], index=0, key="sp_y")

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_raw_sp = px.scatter(
                df_raw, x=fx, y=fy, title="Raw Unscaled Space (Skewed Axes)",
                color_discrete_sequence=["#f43f5e"]
            )
            fig_raw_sp.update_traces(marker=dict(size=10, line=dict(width=1, color="#ffffff")))
            fig_raw_sp.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=380)
            st.plotly_chart(fig_raw_sp, use_container_width=True)

        with col_s2:
            fig_sc_sp = px.scatter(
                df_scaled, x=fx, y=fy, title=f"Normalized Space ({active_scaler_name.split()[0]})",
                color_discrete_sequence=["#10b981"]
            )
            fig_sc_sp.update_traces(marker=dict(size=10, line=dict(width=1, color="#ffffff")))
            fig_sc_sp.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=380)
            st.plotly_chart(fig_sc_sp, use_container_width=True)
    else:
        st.info("At least 2 features are required for 2D feature space visualization.")

# ----------------- TAB 3: DOWNSTREAM ML BENCHMARK -----------------
with tab_ml:
    st.subheader("Downstream ML Accuracy Benchmark: Raw vs. Scaled")
    st.caption("Evaluates how distance- and gradient-sensitive models (KNN, RBF-SVC, Logistic Regression) benefit from proper feature normalization on the Wine multi-scale benchmark.")

    @st.cache_data
    def run_ml_benchmark():
        wine = load_wine()
        X_tr, X_te, y_tr, y_te = train_test_split(wine.data, wine.target, test_size=0.3, random_state=42, stratify=wine.target)
        scalers = {
            "Raw (Unscaled)": None,
            "StandardScaler": StandardScaler(),
            "MinMaxScaler": MinMaxScaler(),
            "RobustScaler": RobustScaler(),
            "PowerTransformer": PowerTransformer()
        }
        models = {
            "KNN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
            "SVC (RBF)": lambda: SVC(random_state=42),
            "LogisticRegression": lambda: LogisticRegression(max_iter=2000, random_state=42)
        }
        rows = []
        for s_name, sc in scalers.items():
            if sc is not None:
                X_tr_s = sc.fit_transform(X_tr)
                X_te_s = sc.transform(X_te)
            else:
                X_tr_s, X_te_s = X_tr, X_te

            for m_name, m_fn in models.items():
                clf = m_fn()
                clf.fit(X_tr_s, y_tr)
                acc = accuracy_score(y_te, clf.predict(X_te_s)) * 100
                rows.append({"Scaler": s_name, "Model": m_name, "Test Accuracy (%)": round(acc, 2)})
        return pd.DataFrame(rows)

    bench_df = run_ml_benchmark()
    fig_bench = px.bar(
        bench_df, x="Model", y="Test Accuracy (%)", color="Scaler", barmode="group",
        text_auto=".1f", title="Wine Classification Accuracy Before vs. After Scaling"
    )
    fig_bench.update_layout(
        paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"),
        yaxis=dict(range=[40, 105]), height=420
    )
    st.plotly_chart(fig_bench, use_container_width=True)
    st.dataframe(bench_df.pivot(index="Scaler", columns="Model", values="Test Accuracy (%)"), use_container_width=True)

# ----------------- TAB 4: LIVE MATRIX EDITOR & EXPORT -----------------
with tab_editor:
    st.subheader("Inspect & Export Transformed Data")
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("#### Raw Input Matrix")
        edited_raw = st.data_editor(df_raw.head(25), use_container_width=True, key="raw_editor")
    with col_e2:
        st.markdown(f"#### Scaled Output ({active_scaler_name.split()[0]})")
        re_scaled = apply_scaler(active_scaler_name, edited_raw)
        st.dataframe(re_scaled.style.format("{:.4f}"), use_container_width=True)

    csv_buf = io.StringIO()
    df_scaled.to_csv(csv_buf, index=False)
    st.download_button(
        label="📥 Download Scaled Dataset CSV",
        data=csv_buf.getvalue(),
        file_name=f"normalized_{active_scaler_name.split()[0].lower()}.csv",
        mime="text/csv"
    )

# ----------------- TAB 5: MATHEMATICAL GUIDE -----------------
with tab_math:
    st.subheader("Normalization Formulas & Production Guidelines")
    st.markdown("""
    ### 1. StandardScaler (Z-Score Standardization)
    $$z = \\frac{x - \\mu}{\\sigma}$$
    - **Best for**: Gaussian-like features, Linear/Logistic Regression, SVM, PCA, Neural Networks.
    - **Caveat**: Sensitive to extreme outliers because both $\\mu$ and $\\sigma$ are pulled by extremes.

    ### 2. MinMaxScaler
    $$x_{\\text{scaled}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}$$
    - **Best for**: Bounded inputs ($[0, 1]$), image pixel intensities, neural networks with sigmoid/tanh activations.
    - **Caveat**: A single outlier inflates $x_{\\max} - x_{\\min}$ and crushes all normal values into a narrow band.

    ### 3. RobustScaler
    $$x_{\\text{robust}} = \\frac{x - \\text{Median}(x)}{Q_{75}(x) - Q_{25}(x)}$$
    - **Best for**: Datasets containing heavy outliers or extreme spikes (sensor glitches, financial transactions).

    ### 4. PowerTransformer (Yeo-Johnson) & QuantileTransformer
    - **Best for**: Fixing heavily skewed distributions (e.g., income, transaction amounts) to make them approximate a Normal distribution.

    ---
    ### ⚠️ Production Rule: Prevent Data Leakage
    Always call `.fit()` **only on the training split**, then call `.transform()` on validation and test splits!
    """)
