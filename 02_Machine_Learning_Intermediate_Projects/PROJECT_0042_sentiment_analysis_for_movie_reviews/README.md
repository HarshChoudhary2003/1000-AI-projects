# Project 042: Sentiment analysis for movie reviews

**Category:** Machine Learning - Intermediate Projects  
**Difficulty:** Intermediate  
**Domain:** applied machine learning  
**Tags:** `Intermediate`, `sentiment`, `analysis`, `movie`, `reviews`, `nlp`, `xai`, `streamlit`, `ui`

---

## 📖 Project Overview
This project builds an advanced, explainable Movie Review Sentiment Analysis NLP Studio. Going beyond basic black-box classification, it pairs TF-IDF N-gram pipelines (Logistic Regression, Calibrated LinearSVC, Multinomial/Complement Naive Bayes, SGD) with **token-level attribution heatmaps**, **aspect-based sentiment breakdown**, **2D TruncatedSVD latent semantic projections**, and **negation stress-testing**—delivered via both a **Streamlit NLP Studio** (`app.py`) and a **Zero-Dependency Browser Web UI** (`index.html`).

---

## 🎯 Learning Objectives (What You Will Build)
1. Vectorize movie reviews using Word N-grams `(1, 2)` / `(1, 3)` and Character N-grams `char_wb (3, 5)` with sublinear TF scaling.
2. Attribute prediction confidence down to individual tokens (`tfidf_value × classifier_coef`) and cinematic aspects (*Plot*, *Acting*, *Visuals*, *Pacing*).
3. Evaluate how stopwords and unigrams fail on linguistic negations (`"not bad"`, `"not worth watching"`) compared to bigram representations.
4. Score bulk review queues and export annotated CSV reports.

---

## 🏗️ Implementation Blueprint
### Corpus
80 balanced movie review examples covering acting, cinematography, pacing, plot twists, CGI, soundtrack, and negation/mixed-sentiment edge cases.

### Features & Models
`TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` paired with Logistic Regression, Calibrated LinearSVC, Multinomial NB, Complement NB, and SGD Log-Loss.

### Explainability & Evaluation
Inline token attribution highlighting, driving N-gram waterfall bars, ROC-AUC, Confusion Matrix, TruncatedSVD semantic scatter, and edge-case stress checks.

### Deployment & UI
Interactive Streamlit application (`app.py`) with Plotly visualizers, plus a zero-dependency standalone web studio (`index.html`).

---

## 🛠️ Stack & Validation Plan

### Recommended Tools & Libraries
- Python 3.x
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

#### Option A: Streamlit Movie Review NLP Studio
```bash
streamlit run app.py
```
*(Or double-click `run_ui.bat` on Windows)*

**Features:**
- 🔍 **Live Review XAI & Aspect Scoring**: Inline positive/negative token highlighting, driving N-gram waterfall charts, star ratings, and aspect-level scoring (*Plot*, *Acting*, *Visuals*, *Pacing*).
- ⚖️ **Multi-Model NLP Benchmark**: Compare Logistic Regression, Calibrated LinearSVC, Multinomial NB, and Complement NB with ROC curves and confusion matrices.
- 🧠 **Vocabulary Polarity & 2D Semantic Map**: Top learned unigrams/bigrams and TruncatedSVD 2D projection.
- 📂 **Batch Review Scanner & Export**: Score multiple pasted lines or uploaded CSVs and export annotated results.
- 🧪 **Negation & Edge-Case Stress Lab**: Test how negation and contrast conjunctions impact predictions.

#### Option B: Standalone Web Interface (Zero Dependency)
- Open **[`index.html`](index.html)** directly in any web browser.
- Toggle **Negation Scope Engine** on/off to watch how `"not bad"` and `"not boring"` flip predictions in real time.
- Inspect **Cinematic Aspect Polarity Radar**, **Token Attribution Heatmap**, and **Batch Scanner Queue**.

---

## 📈 Production Hardening & Next Steps
- Benchmark fine-tuned transformer encoders (DistilBERT / RoBERTa) against the TF-IDF linear baseline.
- Add PII scrubbing, toxicity guardrails, and out-of-vocabulary drift alerts before serving behind FastAPI.

---
*Part of the 1,000 AI Projects Implementation Library.*
