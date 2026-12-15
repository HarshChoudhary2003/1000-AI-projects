# Project 020: ROC curve generator

**Category:** Machine Learning - Basic Projects  
**Difficulty:** Beginner  
**Domain:** foundational machine learning  
**Tags:** `Beginner`, `roc`, `curve`, `generator`, `machine`, `learning`, `auc`, `streamlit`, `ui`

---

## 📖 Project Overview
This project builds a production-minded ROC Curve Generator & Threshold Analytics Studio. It computes Receiver Operating Characteristic (ROC) curves, Area Under the Curve (AUC), Gini coefficients, Precision-Recall curves, Kolmogorov-Smirnov (KS) separation, and optimal operating cutoffs via Youden's $J$ statistic. It provides both a full-featured **Streamlit ML Studio** and a **Standalone Zero-Dependency Web Dashboard**.

---

## 🎯 Learning Objectives (What You Will Build)
1. Understand the threshold-invariant discrimination power measured by **AUC-ROC** and **Gini**.
2. Inspect how sweeping the decision cutoff $\tau \in (0, 1)$ trades off **True Positive Rate (Sensitivity)** against **False Positive Rate (1 − Specificity)**.
3. Locate the mathematically optimal threshold $\tau^*$ maximizing Youden's $J = \text{TPR} - \text{FPR}$.
4. Compare multiple classifiers simultaneously across synthetic and diagnostic datasets.

---

## 🏗️ Implementation Blueprint
### Problem Frame
Evaluate binary classifier ranking quality across every possible probability decision threshold.

### Baseline
Logistic Regression trained on `make_classification(n_samples=1000, n_features=10, random_state=42)` with a 70/30 split, yielding $\text{AUC} \approx 0.9227$.

### Evaluation Metrics
- **AUC-ROC** & **Gini Coefficient** ($2 \cdot \text{AUC} - 1$)
- **Precision-Recall AUC (Average Precision)**
- **Youden's $J$ Statistic / KS Separation** ($\max_\tau |\text{TPR}(\tau) - \text{FPR}(\tau)|$)
- **Operating Point Confusion Matrix** (TP, FP, FN, TN, Precision, Specificity, F1)

### Deployment & UI
Interactive Streamlit application (`app.py`) with Plotly 2D/3D visualizers, plus a zero-dependency standalone web dashboard (`index.html`).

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

#### Option A: Streamlit ROC & Threshold Studio
```bash
streamlit run app.py
```
*(Or double-click `run_ui.bat` on Windows)*

**Features:**
- 📈 **Multi-Model ROC Comparison**: Overlay Logistic Regression, Random Forest, Gradient Boosting, SVC, and KNN with live operating point markers.
- 📊 **Score Probability Distributions**: Histogram of Class 0 vs. Class 1 predicted probabilities with a live threshold cutoff line.
- 🪐 **3D ROC-Threshold Manifold**: Interactive 3D trajectory of $(\text{FPR}, \text{TPR}, \tau)$.
- 📐 **PR Curve & KS Separation**: Precision-Recall curves and TPR/FPR divergence plots.
- 📋 **Threshold Sweep Table & CSV Export**: Export complete threshold tables with Youden's $J$ highlighted.

#### Option B: Standalone Web Interface (Zero Dependency)
- Open **[`index.html`](index.html)** directly in any web browser.
- Sweep threshold $\tau$ automatically or snap directly to optimal Youden's $J$.
- Adjust class separability $d'$ to observe how score overlap affects AUC and the ROC curve.

---

## 📈 Production Hardening & Next Steps
- Use Precision-Recall AUC alongside ROC-AUC when positive classes are severely imbalanced ($< 5\%$).
- Calibrate raw model probabilities (`CalibratedClassifierCV`) before setting business-critical thresholds.
- Monitor probability score drift (PSI / KS) in production to detect decaying class separability early.

---
*Part of the 1,000 AI Projects Implementation Library.*
