# Project 023: Data normalization techniques

**Category:** Machine Learning - Basic Projects  
**Difficulty:** Beginner  
**Domain:** foundational machine learning  
**Tags:** `Beginner`, `data`, `normalization`, `techniques`, `machine`, `learning`, `scaling`, `streamlit`, `ui`

---

## 📖 Project Overview
This project builds an interactive Data Normalization & Scaling Studio demonstrating why feature scaling is critical before distance-based (KNN, K-Means) and gradient-based (Logistic Regression, SVM, Neural Networks) algorithms. It compares **StandardScaler**, **MinMaxScaler**, **RobustScaler**, **MaxAbsScaler**, **PowerTransformer**, and **QuantileTransformer** on datasets with wide scale disparities and extreme outliers—with both a **Streamlit Analytics Studio** and a **Standalone Zero-Dependency Web UI**.

---

## 🎯 Learning Objectives (What You Will Build)
1. Understand why unscaled features (`[10..15]` vs. `[980..50000]`) distort Euclidean distances and gradient steps.
2. Observe how a single extreme outlier crushes normal points under `MinMaxScaler` and shifts `StandardScaler`, while `RobustScaler` preserves resolution via Median and IQR.
3. Benchmark downstream classification accuracy (KNN, RBF-SVC, Logistic Regression) before and after scaling.
4. Apply fit-on-train-only pipelines to prevent data leakage in production.

---

## 🏗️ Implementation Blueprint
### Problem Frame
Normalize heterogeneous numerical features into aligned, outlier-resilient scales.

### Baseline
Compare `StandardScaler`, `MinMaxScaler`, and `RobustScaler` on the 5×2 baseline matrix containing an extreme outlier (`[95.0, 50000.0]`).

### Scaling Formulas
- **StandardScaler**: $z = \frac{x - \mu}{\sigma}$
- **MinMaxScaler**: $x_{\text{norm}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$
- **RobustScaler**: $x_{\text{robust}} = \frac{x - \text{Median}(x)}{\text{IQR}(x)}$

### Deployment & UI
Interactive Streamlit application (`app.py`) with Plotly visualizers, plus a zero-dependency standalone web dashboard (`index.html`).

---

## 🛠️ Stack & Validation Plan

### Recommended Tools & Libraries
- Python 3.x
- NumPy
- scikit-learn
- pandas
- Streamlit
- Plotly
- Chart.js (Standalone Web UI)

---

## 🚀 Quickstart Guide

### 1. Environment Setup
```bash
# Optional: Create and activate virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Baseline CLI
```bash
python main.py
```

### 3. Launch Interactive UIs

#### Option A: Streamlit Normalization Studio
```bash
streamlit run app.py
```
*(Or double-click `run_ui.bat` on Windows)*

**Features:**
- 📊 **Scaler Comparison & Outlier Impact**: Compare Standard, MinMax, Robust, MaxAbs, Power (Yeo-Johnson), Quantile, and L2 normalization with an interactive outlier toggle.
- 🪐 **2D Feature Space Alignment**: Side-by-side raw vs. scaled scatter geometry.
- 🤖 **Downstream ML Benchmark**: Compare KNN, SVC (RBF), and Logistic Regression accuracy before vs. after scaling on the Wine dataset.
- ✏️ **Live Matrix Editor & Export**: Edit input values live and download normalized CSVs.
- 📖 **Mathematical Guide**: Formulas and production anti-leakage best practices.

#### Option B: Standalone Web Interface (Zero Dependency)
- Open **[`index.html`](index.html)** directly in any web browser.
- Toggle the extreme outlier on/off or drag its magnitude (`1,100` → `100,000`) to see `MinMaxScaler` collapse normal points vs. `RobustScaler` stability in real time.

---

## 📈 Production Hardening & Next Steps
- Wrap scalers inside `sklearn.pipeline.Pipeline` or `ColumnTransformer` so test data never leaks into fit statistics.
- Monitor feature drift (mean, IQR, tail quantiles) in production before applying frozen scalers.

---
*Part of the 1,000 AI Projects Implementation Library.*
