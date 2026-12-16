import streamlit as st
import numpy as np
import pandas as pd
import html
import re
import io
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve, auc
)
import plotly.express as px
import plotly.graph_objects as go

# Page Configuration
st.set_page_config(
    page_title="Movie Review Sentiment NLP Studio",
    page_icon="🎬",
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
    .token-box {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
        line-height: 2.2;
        font-size: 1.05rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- CURATED MOVIE REVIEW CORPUS -----------------
@st.cache_data
def get_movie_corpus():
    pos_reviews = [
        "An absolute masterpiece of modern cinema with breathtaking cinematography and unforgettable acting.",
        "Brilliant screenplay, razor-sharp dialogue, and deeply moving performances from the entire cast.",
        "One of the best thrillers I have seen in years. Kept me on the edge of my seat until the final frame.",
        "Visually stunning, emotionally resonant, and anchored by a phenomenal lead performance.",
        "A triumphant sci-fi epic with clever world-building, soaring music, and genuine heart.",
        "Hilarious, witty, and surprisingly tender. Every joke lands effortlessly.",
        "Not bad at all! In fact, it turned out to be a remarkably compelling and well-crafted drama.",
        "The pacing is brisk, the direction is confident, and the ending hits like a thunderbolt.",
        "Spectacular action choreography paired with rich character development and zero wasted scenes.",
        "A triumph of storytelling. Smart, atmospheric, and endlessly rewatchable.",
        "The soundtrack elevates every single scene, creating a hypnotic and immersive experience.",
        "Superb direction and nuanced acting make this quiet character study an instant classic.",
        "Far better than expected. Clever twists, authentic emotion, and gorgeous lighting.",
        "An inspiring and heartwarming film that balances humor and grief with remarkable grace.",
        "Masterful tension from start to finish. Easily the standout picture of the decade.",
        "The chemistry between the leads is electric, turning a familiar premise into pure magic.",
        "Inventive editing, bold visual flair, and a genuinely satisfying conclusion.",
        "Not boring for a single second. Relentless momentum and sharp storytelling.",
        "Deeply poignant and visually poetic. A rare sequel that surpasses the original.",
        "Crisp cinematography, compelling mystery, and an extraordinary supporting cast.",
        "A joyous, vibrant musical bursting with energy, charm, and memorable melodies.",
        "Thought-provoking, tightly paced, and brilliantly acted without a weak link.",
        "I loved every minute of this gripping courtroom drama. Smart, tense, and deeply human.",
        "Stunning visual effects that serve the story rather than overwhelming it. Truly remarkable.",
        "Witty, inventive, and brimming with warmth. A delightful theater experience.",
        "The director weaves multiple storylines seamlessly into a powerful and cohesive finale.",
        "Unforgettable score, remarkable set design, and career-best performances.",
        "A refreshing, original comedy that is genuinely clever and uplifting.",
        "Quietly devastating yet hopeful. Exceptional writing and restrained, powerful acting.",
        "Riveting from the opening shot. A masterclass in suspense and atmosphere.",
        "This response to classic noir was fast, sharp, well structured, and thoroughly entertaining.",
        "A wonderful balance of spectacle and intimacy. Truly worth watching on the big screen.",
        "Engaging characters, smart humor, and breathtaking landscapes make this a must-see.",
        "Surprisingly heartfelt and consistently funny. Left the audience cheering.",
        "Impressive visual craft and tight narrative focus deliver a deeply satisfying ride.",
        "Not overrated in the slightest; every accolade is completely deserved.",
        "Compelling moral dilemmas and stellar acting elevate this gripping mystery.",
        "A dazzling achievement in animation, full of wonder, humor, and soul.",
        "Powerful, urgent, and impeccably paced from beginning to end.",
        "A charming gem with sparkling dialogue and a genuinely moving final act."
    ]
    neg_reviews = [
        "A dull, bloated mess with wooden acting, atrocious pacing, and a completely nonsensical plot.",
        "Painfully predictable and utterly boring. I struggled to stay awake through the second half.",
        "Terrible dialogue, hollow characters, and cheap CGI that looks worse than a video game.",
        "Not good. An uninspired cash grab that wastes a talented cast on a lazy script.",
        "A total disaster from start to finish. Confusing editing and zero emotional payoff.",
        "I wanted to love this film, but the pacing dragged endlessly and the ending felt absurd.",
        "Not worth watching. Clumsy exposition, awkward humor, and an infuriatingly weak finale.",
        "Boring, repetitive, and painfully cliché. Every single twist is telegraphed a mile away.",
        "A loud, incoherent CGI spectacle with zero heart, flat performances, and awful writing.",
        "Unfunny, cringeworthy, and needlessly long. Easily one of the worst comedies of the year.",
        "The plot makes no sense, the villains are laughable, and the tone shifts wildly.",
        "Overlong, self-indulgent, and emotionally hollow. A complete waste of two hours.",
        "Stiff performances and clunky dialogue sink what could have been an interesting premise.",
        "Not entertaining at all. Slow, dreary, and devoid of any genuine suspense.",
        "A catastrophic misfire filled with massive plot holes and grating, unlikeable characters.",
        "Despite flashy visuals, the story is paper-thin, tedious, and utterly forgettable.",
        "Painfully slow and relentlessly bleak without earning any of its melodrama.",
        "Poorly directed and sloppily edited; action scenes are an incomprehensible blur.",
        "A joyless slog that recycles tired tropes and delivers zero originality.",
        "The worst pacing I have endured in a theater. Nothing happens for nearly ninety minutes.",
        "Cheap jumpscares, dreadful sound mixing, and laughable horror clichés.",
        "Not funny, not clever, and definitely not worth the ticket price.",
        "Lifeless chemistry between the leads makes every romantic scene painful to watch.",
        "Bloated runtime, shallow themes, and a frustratingly abrupt, unsatisfying ending.",
        "A cynical, formulaic remake that strips away everything charming about the original.",
        "Exhausting noise paired with weak storytelling and forgettable music.",
        "Amateurish writing and awkward pacing ruin an otherwise promising setup.",
        "Predictable melodrama bogged down by corny speeches and cardboard characters.",
        "A tedious, confusing thriller that mistakes convoluted twists for intelligence.",
        "Flat cinematography, uninspired direction, and zero narrative momentum.",
        "Disappointing in almost every aspect; dull plot and terribly uneven tone.",
        "Not compelling for a moment. Feels cobbled together from leftover scripts.",
        "A painfully contrived script that insults the audience's intelligence.",
        "Mediocre effects, terrible pacing, and an ending that falls completely flat.",
        "Bland, unoriginal, and shockingly boring for a big-budget adventure.",
        "Grating performances and a messy third act make this impossible to recommend.",
        "Lackluster direction turns a gripping true story into a lifeless slog.",
        "Unwatchable trash with terrible pacing, cringe dialogue, and awful sound.",
        "Nothing works here: the jokes bomb, the drama feels fake, and the finale drags.",
        "A frustratingly mediocre slog that wastes every good idea in its first ten minutes."
    ]
    texts = pos_reviews + neg_reviews
    labels = [1] * len(pos_reviews) + [0] * len(neg_reviews)
    return pd.DataFrame({"review": texts, "sentiment": labels})

corpus_df = get_movie_corpus()

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown("## 🎬 NLP Sentiment Studio")
st.sidebar.markdown("### Vectorizer & Classifier")

classifier_name = st.sidebar.selectbox(
    "Classifier Algorithm:",
    [
        "Logistic Regression (L2)",
        "Linear SVC (Calibrated)",
        "Multinomial Naive Bayes",
        "Complement Naive Bayes",
        "SGD Classifier (Log-Loss)"
    ],
    index=0
)

vec_mode = st.sidebar.selectbox(
    "TF-IDF Representation:",
    ["Word N-Grams (1, 2)", "Word N-Grams (1, 3)", "Unigrams Only (1, 1)", "Char-WB N-Grams (3, 5)"],
    index=0
)

reg_c = st.sidebar.slider("Regularization Strength (C):", 0.1, 10.0, 2.0, 0.1)
use_sublinear = st.sidebar.checkbox("Sublinear TF Scaling (1 + log(tf))", value=True)
remove_stopwords = st.sidebar.checkbox("Remove English Stopwords", value=False, help="Keep OFF to preserve negations like 'not', 'no', 'never'!")
threshold = st.sidebar.slider("Positive Decision Threshold (τ):", 0.10, 0.90, 0.50, 0.05)

# ----------------- MODEL PIPELINE -----------------
@st.cache_resource
def train_nlp_pipeline(clf_name, v_mode, c_val, sublin, stop_w):
    t0 = time.time()
    X_tr, X_te, y_tr, y_te = train_test_split(
        corpus_df["review"], corpus_df["sentiment"],
        test_size=0.25, random_state=42, stratify=corpus_df["sentiment"]
    )

    if v_mode == "Word N-Grams (1, 2)":
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=sublin, stop_words="english" if stop_w else None, min_df=1)
    elif v_mode == "Word N-Grams (1, 3)":
        vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=sublin, stop_words="english" if stop_w else None, min_df=1)
    elif v_mode == "Unigrams Only (1, 1)":
        vec = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=sublin, stop_words="english" if stop_w else None, min_df=1)
    else:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=sublin, min_df=1)

    if clf_name.startswith("Logistic"):
        clf = LogisticRegression(C=c_val, max_iter=1500, random_state=42)
    elif clf_name.startswith("Linear SVC"):
        clf = CalibratedClassifierCV(LinearSVC(C=c_val, random_state=42), cv=3)
    elif clf_name.startswith("Multinomial"):
        clf = MultinomialNB(alpha=1.0 / max(0.1, c_val))
    elif clf_name.startswith("Complement"):
        clf = ComplementNB(alpha=1.0 / max(0.1, c_val))
    else:
        clf = SGDClassifier(loss="log_loss", alpha=1e-3 / c_val, max_iter=1500, random_state=42)

    pipe = Pipeline([("tfidf", vec), ("clf", clf)])
    pipe.fit(X_tr, y_tr)
    train_ms = (time.time() - t0) * 1000

    y_prob = pipe.predict_proba(X_te)[:, 1]
    return pipe, X_tr, X_te, y_tr, y_te, y_prob, train_ms

pipe, X_train, X_test, y_train, y_test, y_test_probs, train_ms = train_nlp_pipeline(
    classifier_name, vec_mode, reg_c, use_sublinear, remove_stopwords
)

y_test_pred = (y_test_probs >= threshold).astype(int)
acc = accuracy_score(y_test, y_test_pred) * 100
f1 = f1_score(y_test, y_test_pred, zero_division=0) * 100
roc_auc_val = roc_auc_score(y_test, y_test_probs)
vocab_size = len(pipe.named_steps["tfidf"].vocabulary_)

# ----------------- HEADER & KPI ROW -----------------
st.markdown('<div class="main-title">Movie Review Sentiment NLP Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Advanced explainable sentiment analysis with TF-IDF token attribution, aspect-level scoring, semantic embeddings, and negation stress-testing.</div>', unsafe_allow_html=True)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#10b981;">{acc:.1f}%</div><div class="stat-lbl">Holdout Accuracy</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#38bdf8;">{roc_auc_val:.3f}</div><div class="stat-lbl">ROC-AUC Score</div></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#a855f7;">{f1:.1f}%</div><div class="stat-lbl">F1-Score @ τ={threshold:.2f}</div></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#facc15;">{vocab_size:,}</div><div class="stat-lbl">TF-IDF N-Gram Vocab</div></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="stat-card"><div class="stat-val" style="color:#f43f5e;">{train_ms:.1f} ms</div><div class="stat-lbl">Pipeline Fit Time</div></div>""", unsafe_allow_html=True)

st.markdown("")

# ----------------- EXPLAINABILITY HELPER -----------------
def get_token_contributions(pipeline, text):
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    X_vec = vec.transform([text])
    feature_names = np.array(vec.get_feature_names_out())

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        # CalibratedClassifierCV fallback: average underlying LinearSVC coefs
        coefs = [c.estimator.coef_[0] for c in clf.calibrated_classifiers_ if hasattr(c.estimator, "coef_")]
        weights = np.mean(coefs, axis=0) if coefs else np.zeros(len(feature_names))

    nz_indices = X_vec.nonzero()[1]
    contribs = {}
    for idx in nz_indices:
        term = feature_names[idx]
        score = float(X_vec[0, idx] * weights[idx])
        contribs[term] = score
    return contribs, weights, feature_names

ASPECT_KEYWORDS = {
    "Plot & Story": ["plot", "story", "script", "screenplay", "writing", "twists", "ending", "finale", "premise", "narrative"],
    "Acting & Cast": ["acting", "cast", "performances", "performance", "chemistry", "leads", "characters", "character", "actors"],
    "Visuals & Audio": ["cinematography", "visuals", "visual", "cgi", "effects", "lighting", "music", "soundtrack", "score", "animation"],
    "Pacing & Direction": ["pacing", "paced", "direction", "directed", "editing", "runtime", "momentum", "dragged", "slow", "brisk"]
}

def score_aspects(pipeline, text):
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    if not sentences:
        sentences = [text]
    aspect_scores = {}
    for aspect, kws in ASPECT_KEYWORDS.items():
        matched_sents = [s for s in sentences if any(re.search(rf'\b{k}\b', s.lower()) for k in kws)]
        if matched_sents:
            probs = pipeline.predict_proba(matched_sents)[:, 1]
            aspect_scores[aspect] = float(np.mean(probs) * 100)
        else:
            aspect_scores[aspect] = None
    return aspect_scores

# ----------------- TABS INTERFACE -----------------
tab_analyze, tab_bench, tab_vocab, tab_batch, tab_stress = st.tabs([
    "🔍 Live Review XAI & Aspect Scoring",
    "⚖️ Multi-Model NLP Benchmark",
    "🧠 Vocabulary Polarity & 2D Semantic Map",
    "📂 Batch Review Scanner & Export",
    "🧪 Negation & Edge-Case Stress Lab"
])

# ----------------- TAB 1: LIVE ANALYZER & XAI -----------------
with tab_analyze:
    st.subheader("Analyze a Movie Review with Word-Level Attribution")

    presets = {
        "Masterpiece Rave": "An absolute masterpiece! Breathtaking cinematography, unforgettable acting, and a gripping ending that hits like a thunderbolt.",
        "Box-Office Disaster": "A dull, bloated mess with terrible dialogue, cheap CGI, and painfully slow pacing. Complete waste of time.",
        "Negation Edge Case": "Not bad at all! The opening was slow, yet the acting is not boring and the finale is actually brilliant.",
        "Mixed (Visuals vs. Plot)": "The cinematography and visual effects were breathtaking, but the script was predictable and the pacing dragged endlessly."
    }

    col_p1, col_p2 = st.columns([2, 3])
    with col_p1:
        chosen_preset = st.selectbox("Load Review Preset:", list(presets.keys()), index=0)
    with col_p2:
        st.caption("Edit the text below to test live predictions, star ratings, aspect scores, and token attributions.")

    review_text = st.text_area("Movie Review Text:", value=presets[chosen_preset], height=110)

    if review_text.strip():
        prob_pos = float(pipe.predict_proba([review_text])[0, 1])
        pred_cls = 1 if prob_pos >= threshold else 0
        star_rating = 1.0 + 4.0 * prob_pos

        col_res1, col_res2, col_res3 = st.columns([1.4, 1.8, 1.8])
        with col_res1:
            verdict_txt = "POSITIVE (FRESH) 🍿" if pred_cls == 1 else "NEGATIVE (ROTTEN) 🍅"
            verdict_col = "#10b981" if pred_cls == 1 else "#f43f5e"
            stars_vis = "★" * int(round(star_rating)) + "☆" * (5 - int(round(star_rating)))
            st.markdown(f"""
            <div style="background:#1e293b; border-left:6px solid {verdict_col}; border-radius:12px; padding:18px;">
                <div style="font-size:1.3rem; font-weight:800; color:{verdict_col};">{verdict_txt}</div>
                <div style="font-size:1.8rem; font-family:monospace; font-weight:700; color:#f8fafc; margin-top:6px;">
                    {prob_pos * 100:.1f}% Positive
                </div>
                <div style="font-size:1.05rem; color:#facc15; margin-top:4px;">
                    {stars_vis} ({star_rating:.1f} / 5.0)
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_res2:
            # Inline Token Highlighting (Word-level using unigram/bigram match)
            st.markdown("**Inline Word Attribution (Green = Positive, Red = Negative):**")
            contribs, _, _ = get_token_contributions(pipe, review_text)
            words = review_text.split()
            max_abs = max([abs(v) for v in contribs.values()] + [1e-6])

            highlighted_tokens = []
            for i, raw_w in enumerate(words):
                clean_w = re.sub(r'[^a-zA-Z0-9]', '', raw_w).lower()
                w_score = contribs.get(clean_w, 0.0)
                # Also incorporate bigram context if Word N-Grams active
                if i > 0:
                    prev_clean = re.sub(r'[^a-zA-Z0-9]', '', words[i - 1]).lower()
                    w_score += 0.5 * contribs.get(f"{prev_clean} {clean_w}", 0.0)
                if i < len(words) - 1:
                    next_clean = re.sub(r'[^a-zA-Z0-9]', '', words[i + 1]).lower()
                    w_score += 0.5 * contribs.get(f"{clean_w} {next_clean}", 0.0)

                safe_w = html.escape(raw_w)
                if abs(w_score) > 0.02 * max_abs:
                    alpha = min(0.65, max(0.15, abs(w_score) / max_abs * 0.7))
                    bg = f"rgba(16, 185, 129, {alpha:.2f})" if w_score > 0 else f"rgba(244, 63, 94, {alpha:.2f})"
                    border = "#10b981" if w_score > 0 else "#f43f5e"
                    highlighted_tokens.append(
                        f"<span title='Score: {w_score:+.3f}' style='background:{bg}; border-bottom:2px solid {border}; padding:2px 5px; border-radius:5px; margin:2px; display:inline-block;'>{safe_w}</span>"
                    )
                else:
                    highlighted_tokens.append(f"<span style='padding:2px 3px; color:#cbd5e1;'>{safe_w}</span>")

            st.markdown(f"<div class='token-box'>{' '.join(highlighted_tokens)}</div>", unsafe_allow_html=True)

        with col_res3:
            st.markdown("**Cinematic Aspect Breakdown:**")
            aspects = score_aspects(pipe, review_text)
            for asp, val in aspects.items():
                if val is None:
                    st.caption(f"• **{asp}**: Not mentioned")
                else:
                    bar_col = "#10b981" if val >= 50 else "#f43f5e"
                    st.markdown(f"""
                    <div style="margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; font-size:0.82rem;">
                            <span style="color:#e2e8f0; font-weight:600;">{asp}</span>
                            <span style="color:{bar_col}; font-family:monospace;">{val:.0f}% Pos</span>
                        </div>
                        <div style="background:#334155; height:6px; border-radius:999px; overflow:hidden; margin-top:2px;">
                            <div style="background:{bar_col}; width:{val:.1f}%; height:100%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Top N-Gram Waterfall Chart
        if contribs:
            st.markdown("---")
            top_terms = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:12]
            term_df = pd.DataFrame(top_terms, columns=["N-Gram", "Contribution"]).sort_values("Contribution")
            term_df["Polarity"] = np.where(term_df["Contribution"] >= 0, "Positive", "Negative")
            fig_wf = px.bar(
                term_df, x="Contribution", y="N-Gram", orientation="h",
                color="Polarity", color_discrete_map={"Positive": "#10b981", "Negative": "#f43f5e"},
                title="Top Driving TF-IDF N-Grams for This Review"
            )
            fig_wf.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=330)
            st.plotly_chart(fig_wf, use_container_width=True)

# ----------------- TAB 2: MULTI-MODEL NLP BENCHMARK -----------------
with tab_bench:
    st.subheader("Multi-Model NLP Benchmark (ROC, PR & Confusion Matrix)")

    @st.cache_data
    def benchmark_nlp_models(v_mode, c_val, sublin, stop_w):
        X_tr, X_te, y_tr, y_te = train_test_split(
            corpus_df["review"], corpus_df["sentiment"],
            test_size=0.25, random_state=42, stratify=corpus_df["sentiment"]
        )
        models = {
            "Logistic Regression": LogisticRegression(C=c_val, max_iter=1500, random_state=42),
            "Linear SVC (Calibrated)": CalibratedClassifierCV(LinearSVC(C=c_val, random_state=42), cv=3),
            "Multinomial NB": MultinomialNB(alpha=1.0 / max(0.1, c_val)),
            "Complement NB": ComplementNB(alpha=1.0 / max(0.1, c_val))
        }
        out = {}
        for m_name, m_clf in models.items():
            if v_mode == "Char-WB N-Grams (3, 5)":
                v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=sublin, min_df=1)
            else:
                ng = (1, 2) if "(1, 2)" in v_mode else ((1, 3) if "(1, 3)" in v_mode else (1, 1))
                v = TfidfVectorizer(ngram_range=ng, sublinear_tf=sublin, stop_words="english" if stop_w else None, min_df=1)
            p = Pipeline([("tfidf", v), ("clf", m_clf)]).fit(X_tr, y_tr)
            probs = p.predict_proba(X_te)[:, 1]
            preds = (probs >= 0.5).astype(int)
            fpr, tpr, _ = roc_curve(y_te, probs)
            prec, rec, _ = precision_recall_curve(y_te, probs)
            out[m_name] = {
                "acc": accuracy_score(y_te, preds) * 100,
                "f1": f1_score(y_te, preds) * 100,
                "auc": roc_auc_score(y_te, probs),
                "fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec
            }
        return out

    bench = benchmark_nlp_models(vec_mode, reg_c, use_sublinear, remove_stopwords)
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        fig_roc = go.Figure()
        for m_name, d in bench.items():
            fig_roc.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines", name=f"{m_name} (AUC={d['auc']:.3f})", line=dict(width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#64748b")))
        fig_roc.update_layout(title="ROC Curves Across NLP Classifiers", paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), xaxis_title="FPR", yaxis_title="TPR", height=360)
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_b2:
        cm = confusion_matrix(y_test, y_test_pred)
        fig_cm = px.imshow(
            cm, x=["Pred: Negative", "Pred: Positive"], y=["Actual: Negative", "Actual: Positive"],
            text_auto=True, color_continuous_scale="Purples",
            title=f"Confusion Matrix — {classifier_name} @ τ={threshold:.2f}"
        )
        fig_cm.update_layout(paper_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=360)
        st.plotly_chart(fig_cm, use_container_width=True)

    lb_df = pd.DataFrame([
        {"Model": k, "Accuracy (%)": round(v["acc"], 1), "F1-Score (%)": round(v["f1"], 1), "ROC-AUC": round(v["auc"], 4)}
        for k, v in bench.items()
    ]).sort_values("ROC-AUC", ascending=False)
    st.dataframe(lb_df, hide_index=True, use_container_width=True)

# ----------------- TAB 3: VOCABULARY POLARITY & 2D SEMANTIC MAP -----------------
with tab_vocab:
    st.subheader("Learned Sentiment Lexicon & Semantic Space")
    _, weights, feat_names = get_token_contributions(pipe, "sample")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        top_pos_idx = np.argsort(weights)[-12:]
        top_neg_idx = np.argsort(weights)[:12]
        sel_idx = np.concatenate([top_neg_idx, top_pos_idx])
        lex_df = pd.DataFrame({
            "Term": feat_names[sel_idx],
            "Weight": weights[sel_idx],
            "Sentiment": ["Positive" if w >= 0 else "Negative" for w in weights[sel_idx]]
        }).sort_values("Weight")

        fig_lex = px.bar(
            lex_df, x="Weight", y="Term", orientation="h", color="Sentiment",
            color_discrete_map={"Positive": "#10b981", "Negative": "#f43f5e"},
            title="Top Polarizing Unigrams & Bigrams Learned"
        )
        fig_lex.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=480)
        st.plotly_chart(fig_lex, use_container_width=True)

    with col_v2:
        X_tfidf_all = pipe.named_steps["tfidf"].transform(corpus_df["review"])
        svd = TruncatedSVD(n_components=2, random_state=42)
        coords = svd.fit_transform(X_tfidf_all)
        emb_df = pd.DataFrame({
            "SVD_1": coords[:, 0],
            "SVD_2": coords[:, 1],
            "Sentiment": ["Positive" if s == 1 else "Negative" for s in corpus_df["sentiment"]],
            "Review": corpus_df["review"].str[:75] + "..."
        })
        fig_emb = px.scatter(
            emb_df, x="SVD_1", y="SVD_2", color="Sentiment", hover_data=["Review"],
            color_discrete_map={"Positive": "#10b981", "Negative": "#f43f5e"},
            title="2D Latent Semantic Projection (TF-IDF + TruncatedSVD)"
        )
        fig_emb.update_traces(marker=dict(size=9, line=dict(width=1, color="#ffffff")))
        fig_emb.update_layout(paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e2e8f0"), height=480)
        st.plotly_chart(fig_emb, use_container_width=True)

# ----------------- TAB 4: BATCH REVIEW SCANNER -----------------
with tab_batch:
    st.subheader("📂 Batch Movie Review Sentiment Scanner")
    default_batch = "\n".join([
        "A breathtaking visual triumph with unforgettable acting!",
        "Boring, slow, and painfully predictable plot.",
        "Not bad at all; the chemistry between the leads is electric.",
        "Terrible CGI and awful dialogue ruined the entire movie.",
        "Stunning cinematography, though the third act dragged slightly."
    ])
    batch_text = st.text_area("Enter reviews (one per line):", value=default_batch, height=150)
    up_csv = st.file_uploader("Or upload a CSV with a 'review' column:", type=["csv"])

    if up_csv is not None:
        up_df = pd.read_csv(up_csv)
        col_pick = st.selectbox("Select Text Column:", up_df.columns)
        reviews_list = up_df[col_pick].dropna().astype(str).tolist()
    else:
        reviews_list = [line.strip() for line in batch_text.splitlines() if line.strip()]

    if reviews_list:
        probs_batch = pipe.predict_proba(reviews_list)[:, 1]
        preds_batch = ["Positive 🍿" if p >= threshold else "Negative 🍅" for p in probs_batch]
        out_df = pd.DataFrame({
            "Review": reviews_list,
            "Prediction": preds_batch,
            "Positive_Prob_%": np.round(probs_batch * 100, 1),
            "Star_Rating": np.round(1.0 + 4.0 * probs_batch, 1)
        })
        st.dataframe(out_df, hide_index=True, use_container_width=True)

        csv_buf = io.StringIO()
        out_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="📥 Download Annotated Reviews CSV",
            data=csv_buf.getvalue(),
            file_name="movie_sentiment_predictions.csv",
            mime="text/csv"
        )

# ----------------- TAB 5: NEGATION STRESS LAB -----------------
with tab_stress:
    st.subheader("🧪 Negation & Contrast Stress-Test Suite")
    st.caption("Evaluates why Bigrams (1, 2) without stopword removal outperform Unigrams (1, 1) on linguistic negations.")

    edge_cases = [
        ("Not bad at all! Actually a brilliant thriller.", 1),
        ("Not good. An uninspired and boring script.", 0),
        ("Not boring for a single second, sharp storytelling.", 1),
        ("Not worth watching, tedious and predictable.", 0),
        ("Visuals were stunning, yet the plot was painfully dull.", 0),
        ("Slow opening, but the finale is unforgettable and moving.", 1)
    ]

    stress_rows = []
    for txt, true_lbl in edge_cases:
        p_pos = float(pipe.predict_proba([txt])[0, 1])
        pred_lbl = 1 if p_pos >= threshold else 0
        stress_rows.append({
            "Edge-Case Review": txt,
            "True Sentiment": "Positive" if true_lbl == 1 else "Negative",
            "Predicted": "Positive" if pred_lbl == 1 else "Negative",
            "Confidence": f"{(p_pos if pred_lbl == 1 else 1 - p_pos)*100:.1f}%",
            "Status": "✅ Pass" if pred_lbl == true_lbl else "❌ Miss"
        })
    st.dataframe(pd.DataFrame(stress_rows), hide_index=True, use_container_width=True)
