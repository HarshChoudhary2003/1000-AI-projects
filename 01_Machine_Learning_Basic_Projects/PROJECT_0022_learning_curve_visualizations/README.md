# Project 022: Learning curve visualizations

**Category:** Machine Learning - Basic Projects  
**Difficulty:** Beginner  
**Domain:** foundational machine learning  
**Tags:** `Beginner`, `learning`, `curve`, `visualizations`, `machine`, `bias-variance`, `streamlit`, `ui`

---

## 📖 Project Overview
This project builds an interactive Learning Curve & Bias-Variance Diagnostic Studio. Learning curves reveal how training and cross-validation scores evolve as dataset size grows—allowing practitioners to instantly diagnose **High Bias (Underfitting)**, **High Variance (Overfitting)**, and computational scalability before investing in more data collection. This project includes both a **Streamlit Analytics Studio** and a **Standalone Zero-Dependency Web UI**.

---

## 🎯 Learning Objectives (What You Will Build)
1. Compute cross-validated learning curves (`learning_curve`) across varying sample counts.
2. Diagnose **High Bias (Underfitting)** vs. **High Variance (Overfitting)** from the Train-Validation generalization gap.
3. Sweep hyperparameter complexity using **Validation Curves** (`validation_curve`) to locate the optimal sweet spot.
4. Profile model fit latency and sample efficiency across competing classifiers.

---

## 🏗️ Implementation Blueprint
### Problem Frame
Determine whether additional training data or model complexity adjustments will improve generalization.

### Baseline
Support Vector Classifier (`SVC(gamma=0.001)`) evaluated on `load_digits()` ($N=1,797$, $64$ pixel features) across 5 training sizes (`[239, 479, 718, 958, 1198]`), scaling validation accuracy from `83.31%` up to `97.50%`.

### Evaluation Metrics
- **Training & Cross-Validation Accuracy ($\pm 1\sigma$ confidence bands)**
- **Generalization Gap** ($\text{Train Accuracy} - \text{Validation Accuracy}$)
- **Data Scaling Gain** & **Fit Latency (ms)**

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

#### Option A: Streamlit Learning Curve Studio
```bash
streamlit run app.py
```
*(Or double-click `run_ui.bat` on Windows)*

**Features:**
- 📉 **Learning Curves & $\pm 1\sigma$ Bands**: Visualize SVC, Decision Tree, Random Forest, Logistic Regression, and Naive Bayes across Digits, Breast Cancer, or Wine datasets with an automated fit diagnosis verdict.
- ⚖️ **Multi-Model Sample Efficiency**: Compare which models learn fastest at small sample sizes.
- 🎚️ **Validation Curve Sweep**: Trace training vs. validation accuracy across `gamma`, `max_depth`, or `C`.
- ⏱️ **Scalability & Fit Latency**: Plot training time (ms) vs. sample size and compute budget efficiency.
- 🔢 **Digits Pixel Preview & Export**: Inspect `8×8` handwritten digit images and export curve metrics to CSV.

#### Option B: Standalone Web Interface (Zero Dependency)
- Open **[`index.html`](index.html)** directly in any web browser.
- Switch between **Project 022 Baseline**, **Overfitting (High Variance)**, **Underfitting (High Bias)**, and **Balanced Fit** regimes.
- Animate data scaling from 20% to 100% of samples and watch the generalization gap contract.

---

## 📈 Production Hardening & Next Steps
- Combine learning curves with learning-rate schedules and early stopping for deep learning pipelines.
- Track data-scaling ROI curves to estimate how many labeled samples are needed to hit production accuracy targets.

---
*Part of the 1,000 AI Projects Implementation Library.*
