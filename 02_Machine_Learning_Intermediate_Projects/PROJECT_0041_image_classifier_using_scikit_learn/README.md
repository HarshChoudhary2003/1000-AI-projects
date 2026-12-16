# Project 041: Image classifier using scikit-learn

**Category:** Machine Learning - Intermediate Projects  
**Difficulty:** Intermediate  
**Domain:** applied machine learning  
**Tags:** `Intermediate`, `image`, `classifier`, `scikit`, `learn`, `vision`, `streamlit`, `ui`

---

## 📖 Project Overview
This project builds an interactive Computer Vision & Image Classification Studio using scikit-learn on the 64-pixel handwritten digits benchmark (`load_digits`, 1,797 images across classes 0–9). It features both a full-featured **Streamlit Vision ML Studio** (`app.py`) and an interactive **Zero-Dependency HTML5 Drawing Canvas Web UI** (`index.html`) for live digit sketching, 8×8 downsampling, pixel saliency inspection, and misclassification debugging.

---

## 🎯 Learning Objectives (What You Will Build)
1. Formulate multi-class image classification over flattened pixel feature vectors ($\mathbb{R}^{64}$).
2. Train and benchmark Random Forest (300 trees), Extra Trees, RBF-SVC, KNN, and Multinomial Logistic Regression.
3. Inspect `8×8` pixel Gini saliency maps and visually debug misclassified images.
4. Test robustness against Gaussian pixel noise and classify custom uploaded/drawn digit images.

---

## 🏗️ Implementation Blueprint
### Data
Handwritten `8×8` grayscale digit images (`[0..16]` pixel intensity) split 75/25 with stratified sampling.

### Model
`RandomForestClassifier(n_estimators=300, random_state=42)` baseline achieving **96.89% accuracy** and **96.83% macro F1** on 450 test images.

### Evaluation & Interpretability
10×10 confusion matrix, per-digit precision/recall/F1 tables, 8×8 pixel importance heatmaps, and misclassified image galleries.

### Deployment & UI
Interactive Streamlit application (`app.py`) with Plotly visualizers & image upload, plus a zero-dependency drawing-canvas web dashboard (`index.html`).

---

## 🛠️ Stack & Validation Plan

### Recommended Tools & Libraries
- Python 3.x
- scikit-learn
- pandas
- Pillow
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

#### Option A: Standalone Drawing Canvas Web Studio (Zero Dependency)
- Open **[`index.html`](index.html)** directly in any web browser.
- Draw digits `0–9` with your mouse or touch screen, watch live `8×8` downsampling, inject pixel noise, and inspect the 8×8 Random Forest pixel saliency map.

#### Option B: Streamlit Vision ML Studio
```bash
streamlit run app.py
```
*(Or double-click `run_ui.bat` on Windows)*

**Features:**
- 🎯 **10×10 Confusion Matrix & Classification Report**: Per-digit precision, recall, and F1 scores.
- 🔥 **8×8 Pixel Saliency Map**: Visualize Gini pixel importance across the 64-pixel grid.
- 🔍 **Misclassified Image Gallery**: Inspect actual test digits where predictions erred, with confidence scores.
- 🧪 **Live Image Upload & Noise Lab**: Upload PNG/JPG digits or inject Gaussian noise ($\sigma$) into test samples.
- ⚖️ **Multi-Model Vision Benchmark**: Compare Random Forest, Extra Trees, SVC (RBF), KNN, and Logistic Regression.

---

## 📈 Production Hardening & Next Steps
- Add HOG (Histogram of Oriented Gradients) or Sobel edge features before feeding tabular classifiers.
- Benchmark lightweight CNNs or MobileNet embeddings against classical baselines.
- Add input validation checks (aspect ratio, inversion detection, out-of-distribution entropy thresholds).

---
*Part of the 1,000 AI Projects Implementation Library.*
