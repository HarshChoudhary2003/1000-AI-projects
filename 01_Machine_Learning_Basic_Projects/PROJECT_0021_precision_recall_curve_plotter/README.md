# Project 021: Precision-recall curve plotter

**Category:** Machine Learning - Basic Projects  
**Difficulty:** Beginner  
**Domain:** foundational machine learning  
**Tags:** `Beginner`, `precision`, `recall`, `curve`, `plotter`, `machine`, `imbalanced`, `streamlit`, `ui`

---

## 📖 Project Overview
This project builds an interactive Precision-Recall Curve Plotter & Imbalanced Classification Studio. Because real-world rare-event tasks (fraud detection, medical screening, anomaly alerts) exhibit severe class imbalance, **Precision-Recall (PR) Curves** and **Average Precision (AP)** provide a much sharper evaluation signal than standard ROC curves. This project includes both a **Streamlit Analytics Studio** and a **Standalone Zero-Dependency Browser UI**.

---

## 🎯 Learning Objectives (What You Will Build)
1. Measure ranking quality on imbalanced datasets (90:10 baseline) using **Average Precision (AP)** vs. random prevalence baseline.
2. Overlay **Iso-$F_1$ Contours** ($F_1 \in \{0.2, 0.4, 0.6, 0.8\}$) to locate high-$F_1$ regions on the PR manifold.
3. Optimize cutoff thresholds $\tau$ for precision-focused ($\beta < 1$) or recall-focused ($\beta > 1$) objectives using **$F_\beta$**.
4. Compare PR Curves against ROC Curves side by side under varying positive class prevalence.

---

## 🏗️ Implementation Blueprint
### Problem Frame
Evaluate minority-class detection performance on imbalanced classification data.

### Baseline
Random Forest (`n_estimators=100`, `random_state=42`) trained on `make_classification(n_samples=1200, n_features=10, weights=[0.9, 0.1])`, achieving $\text{AP} \approx 0.9635$ vs. random baseline $\pi \approx 0.1050$.

### Evaluation Metrics
- **Average Precision (AP / PR-AUC)** & **Lift over Prevalence** ($\text{AP} / \pi$)
- **Precision** ($\frac{\text{TP}}{\text{TP} + \text{FP}}$) & **Recall** ($\frac{\text{TP}}{\text{TP} + \text{FN}}$)
- **$F_1$ & $F_\beta$ Score**: $F_\beta = (1 + \beta^2) \frac{P \cdot R}{\beta^2 P + R}$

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

#### Option A: Streamlit Precision-Recall Studio
```bash
streamlit run app.py
```
*(Or double-click `run_ui.bat` on Windows)*

**Features:**
- 🎯 **PR Curve with Iso-$F_1$ Contours**: Compare Random Forest, Balanced Random Forest, Gradient Boosting, Logistic Regression, and SVC with live cutoff and max-$F_\beta$ markers.
- ⚖️ **PR vs. ROC on Imbalance**: Side-by-side plots demonstrating why PR exposes false-alarm inflation when ROC remains optimistic.
- 🎚️ **Precision, Recall & $F_\beta$ vs. Threshold**: Trace metric trade-offs across all probability cutoffs.
- 🪐 **3D Precision-Recall-Threshold Manifold**: Interactive 3D trajectory of $(\text{Recall}, \text{Precision}, \tau)$.
- 📋 **Cutoff Table & CSV Export**: Inspect and export precision/recall/F-score cutoffs.

#### Option B: Standalone Web Interface (Zero Dependency)
- Open **[`index.html`](index.html)** directly in any web browser.
- Drag the **Prevalence ($\pi$)** slider down to 2% to watch Precision and the No-Skill baseline react in real time.
- Customize **$\beta$ weight** and snap directly to the optimal $F_\beta$ threshold or run an automated $\tau$ sweep.

---

## 📈 Production Hardening & Next Steps
- Evaluate class-weighted loss functions or focal loss alongside probability calibration before deploying rare-event thresholds.
- Track production Precision@k and alert volume budgets rather than relying solely on offline accuracy.

---
*Part of the 1,000 AI Projects Implementation Library.*
