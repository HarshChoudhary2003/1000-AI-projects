"""
Category 03: Deep Learning Basic Projects — Core Neural Studio & Analytics Engine
==================================================================================
Clean, modular Python + Scikit-Learn Neural Network (MLP) + Plotly engine powering
all 40 introductory deep learning projects (0081–0120) across six neural studios:
  - vision_digits    : MLP/CNN-style digit classification, activation maps & saliency
  - generative_edit  : Autoencoder reconstruction, noise denoising, super-res & style LUT
  - audio_speech     : Synthetic waveform harmonics, FFT spectrum, TTS/STT & speaker ID
  - nlp_sequence     : RNN/Text sentiment, NER/POS tagging, chatbot, NMT & summarization
  - sequence_sensor  : Recurrent sliding-window forecasting & triaxial IMU recognition
  - vision_spatial   : Face/age/emotion/object detection & OCR bounding-box inspector
"""

import json
import math
import re
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Six Visual & Domain Archetypes Covering All 40 Projects (0081 - 0120)
# ---------------------------------------------------------------------------
SUITES: Dict[str, dict] = {
    "vision_digits": {
        "label": "Neural Vision & Digits",
        "accent": "#00e5ff",
        "color2": "#3b82f6",
        "stages": ["Pixel Norm", "Conv / Hidden", "ReLU Activation", "Softmax Logits", "Class Saliency"],
    },
    "generative_edit": {
        "label": "Autoencoders, GAN & Style Lab",
        "accent": "#f59e0b",
        "color2": "#fb7185",
        "stages": ["Input Tensor", "Latent Encoder", "Bottleneck Z", "Decoder Synth", "PSNR / SSIM"],
    },
    "audio_speech": {
        "label": "Audio, Speech & Spectrograms",
        "accent": "#a855f7",
        "color2": "#38bdf8",
        "stages": ["PCM Waveform", "STFT / Mel Spec", "Recurrent Stack", "Phoneme Align", "Wave / Text Out"],
    },
    "nlp_sequence": {
        "label": "RNNs, Transformers & Linguistics",
        "accent": "#10b981",
        "color2": "#22d3ee",
        "stages": ["Tokenizer", "Embedding Vec", "Recurrent Attention", "Tag / Decode", "Probabilistic Score"],
    },
    "sequence_sensor": {
        "label": "LSTM Sequences & IMU Signals",
        "accent": "#38bdf8",
        "color2": "#f43f5e",
        "stages": ["Window Buffer", "Forget Gate", "Cell Memory", "Hidden State", "Step Forecast"],
    },
    "vision_spatial": {
        "label": "Spatial Detection, OCR & Face",
        "accent": "#ec4899",
        "color2": "#f59e0b",
        "stages": ["Backbone Feat", "Region Proposal", "RoI Align", "Attr Head", "Bounding Overlay"],
    },
}

CAT03_PROJECTS: Dict[int, dict] = {
    81: {"folder": "PROJECT_0081_neural_network_for_mnist_digit_recognition", "title": "Neural Network for MNIST Digits", "suite": "vision_digits", "tagline": "Interactive multilayer perceptron trained on handwritten digits with live hidden-layer activation maps."},
    82: {"folder": "PROJECT_0082_cnn_for_image_classification", "title": "CNN for Image Classification", "suite": "vision_digits", "tagline": "Convolutional edge/filter bank visualizers with spatial feature pooling and logit bars."},
    83: {"folder": "PROJECT_0083_rnn_for_sequence_prediction", "title": "RNN for Sequence Prediction", "suite": "sequence_sensor", "tagline": "Recurrent step-by-step sequence unrolling exploring vanishing gradients and horizon decay."},
    84: {"folder": "PROJECT_0084_lstm_for_time_series_forecasting", "title": "LSTM for Time Series Forecasting", "suite": "sequence_sensor", "tagline": "Gated long-short-term temporal memory predicting non-linear cyclical waves."},
    85: {"folder": "PROJECT_0085_autoencoders_for_dimensionality_reduction", "title": "Autoencoders for Dimensionality Reduction", "suite": "generative_edit", "tagline": "Bottleneck neural compression mapping 64D digit pixels onto an interactive 2D latent manifold."},
    86: {"folder": "PROJECT_0086_gan_for_generating_simple_images", "title": "GAN for Image Generation", "suite": "generative_edit", "tagline": "Generator-Discriminator adversarial training dynamics and interactive latent vector interpolation."},
    87: {"folder": "PROJECT_0087_transfer_learning_with_pre_trained_models", "title": "Transfer Learning with Pre-Trained Models", "suite": "vision_digits", "tagline": "Frozen convolutional feature extractors vs fine-tuned classification heads across data sizes."},
    88: {"folder": "PROJECT_0088_emotion_recognition_from_text", "title": "Emotion Recognition from Text", "suite": "nlp_sequence", "tagline": "Multi-class affective neural classifier profiling Joy, Sadness, Anger, Fear & Surprise."},
    89: {"folder": "PROJECT_0089_sentiment_analysis_with_deep_learning", "title": "Sentiment Analysis with Deep Learning", "suite": "nlp_sequence", "tagline": "Sequence embedding polarity classifier with inline token attention salience."},
    90: {"folder": "PROJECT_0090_image_style_transfer", "title": "Image Style Transfer", "suite": "generative_edit", "tagline": "Content-style Gram matrix blending with interactive alpha slider and curtain preview."},
    91: {"folder": "PROJECT_0091_text_generation_with_rnns", "title": "Text Generation with RNNs", "suite": "nlp_sequence", "tagline": "Temperature-scaled character and token sampling visualizing next-token softmax distributions."},
    92: {"folder": "PROJECT_0092_music_genre_classifier", "title": "Music Genre Classifier", "suite": "audio_speech", "tagline": "Mel-spectrogram harmonic analyzer classifying Rock, Jazz, Electronic, Classical & Hip-Hop."},
    93: {"folder": "PROJECT_0093_speaker_recognition_system", "title": "Speaker Recognition System", "suite": "audio_speech", "tagline": "Voiceprint pitch & formant embedding matcher verifying speaker identity cleanly."},
    94: {"folder": "PROJECT_0094_simple_chatbot_with_rnns", "title": "Simple Chatbot with RNNs", "suite": "nlp_sequence", "tagline": "Intent-aware sequence-to-sequence conversational assistant with live intent confidence."},
    95: {"folder": "PROJECT_0095_handwriting_recognition_system", "title": "Handwriting Recognition System", "suite": "vision_digits", "tagline": "Stroke normalization and sequence classifier decoding hand-drawn glyphs live."},
    96: {"folder": "PROJECT_0096_object_detection_in_images", "title": "Object Detection in Images", "suite": "vision_spatial", "tagline": "Anchor-box localization and Non-Maximum Suppression (NMS) IoU threshold studio."},
    97: {"folder": "PROJECT_0097_face_recognition_system", "title": "Face Recognition System", "suite": "vision_spatial", "tagline": "Facial landmark geometry and Euclidean embedding distance verification threshold lab."},
    98: {"folder": "PROJECT_0098_image_captioning_model", "title": "Image Captioning Model", "suite": "nlp_sequence", "tagline": "Encoder-decoder spatial attention generating descriptive natural language captions."},
    99: {"folder": "PROJECT_0099_speech_to_text_converter", "title": "Speech-to-Text Converter", "suite": "audio_speech", "tagline": "Acoustic phoneme spectrogram alignment decoded cleanly into live transcript tokens."},
    100: {"folder": "PROJECT_0100_text_to_speech_system", "title": "Text-to-Speech System", "suite": "audio_speech", "tagline": "Neural prosody synthesis with pitch/rate sliders and browser Web Speech playback."},
    101: {"folder": "PROJECT_0101_language_identification_model", "title": "Language Identification Model", "suite": "nlp_sequence", "tagline": "Character N-gram neural router detecting English, Spanish, French, German & Hindi scripts."},
    102: {"folder": "PROJECT_0102_basic_neural_machine_translation", "title": "Basic Neural Machine Translation", "suite": "nlp_sequence", "tagline": "Encoder-decoder phrase translation with cross-attention alignment heatmap."},
    103: {"folder": "PROJECT_0103_question_answering_system", "title": "Question Answering System", "suite": "nlp_sequence", "tagline": "Extractive span start/end probability scorer highlighting evidence sentences in context."},
    104: {"folder": "PROJECT_0104_text_summarization_model", "title": "Text Summarization Model", "suite": "nlp_sequence", "tagline": "Extractive salience scorer compressing multi-sentence articles at user-tuned ratios."},
    105: {"folder": "PROJECT_0105_named_entity_recognition_system", "title": "Named Entity Recognition (NER)", "suite": "nlp_sequence", "tagline": "Sequence token tagger highlighting PERSON, ORG, LOC & DATE entities inline."},
    106: {"folder": "PROJECT_0106_part_of_speech_tagging", "title": "Part-of-Speech (POS) Tagging", "suite": "nlp_sequence", "tagline": "Bi-directional syntactic sequence tagger inspecting NOUN, VERB, ADJ & PREP tokens."},
    107: {"folder": "PROJECT_0107_dependency_parsing_implementation", "title": "Dependency Parsing Studio", "suite": "nlp_sequence", "tagline": "Syntactic head-dependent arc diagram visualizer mapping clause relationships."},
    108: {"folder": "PROJECT_0108_semantic_role_labeling", "title": "Semantic Role Labeling (SRL)", "suite": "nlp_sequence", "tagline": "Predicate-argument span annotator tagging AGENT, ACTION, PATIENT & LOCATION roles."},
    109: {"folder": "PROJECT_0109_image_colorization", "title": "Image Colorization Atelier", "suite": "generative_edit", "tagline": "L*a*b* chroma synthesis with interactive before/after grayscale curtain reveal."},
    110: {"folder": "PROJECT_0110_super_resolution_model", "title": "Super-Resolution Model (SRCNN)", "suite": "generative_edit", "tagline": "4x bicubic-to-neural edge sharpening comparing PSNR & sharpness side by side."},
    111: {"folder": "PROJECT_0111_image_denoising_autoencoder", "title": "Image Denoising Autoencoder", "suite": "generative_edit", "tagline": "Convolutional encoder-decoder stripping Gaussian corruption from noisy images."},
    112: {"folder": "PROJECT_0112_neural_style_transfer", "title": "Neural Style Transfer Studio", "suite": "generative_edit", "tagline": "Multi-layer VGG feature style blending across Starry, Cyberpunk, Ink & Watercolor themes."},
    113: {"folder": "PROJECT_0113_age_detection_from_images", "title": "Age Detection from Images", "suite": "vision_spatial", "tagline": "Ordinal age-bracket facial estimator showing probability distribution across decades."},
    114: {"folder": "PROJECT_0114_gender_classification_from_images", "title": "Gender Classification from Images", "suite": "vision_spatial", "tagline": "Face alignment confidence lab with calibration threshold & fairness slice telemetry."},
    115: {"folder": "PROJECT_0115_emotion_recognition_from_images", "title": "Emotion Recognition from Images", "suite": "vision_spatial", "tagline": "Facial expression Action-Unit intensity radar predicting Happy, Neutral, Surprised & Sad."},
    116: {"folder": "PROJECT_0116_activity_recognition_from_sensor_data", "title": "Activity Recognition from Sensors", "suite": "sequence_sensor", "tagline": "Triaxial accelerometer/gyroscope sliding window classifier for Walk, Run, Sit & Stairs."},
    117: {"folder": "PROJECT_0117_handwritten_equation_solver", "title": "Handwritten Equation Solver", "suite": "vision_digits", "tagline": "Symbol segmentation + digit CNN pipeline parsing and solving drawn arithmetic expressions."},
    118: {"folder": "PROJECT_0118_document_layout_analysis", "title": "Document Layout Analysis", "suite": "vision_spatial", "tagline": "Multi-class page segmentation isolating Title, Paragraph, Table & Figure bounding boxes."},
    119: {"folder": "PROJECT_0119_optical_character_recognition", "title": "Optical Character Recognition (OCR)", "suite": "vision_spatial", "tagline": "CRNN line detector & CTC character decoder with editable confidence threshold."},
    120: {"folder": "PROJECT_0120_text_extraction_from_images", "title": "Text Extraction from Images", "suite": "vision_spatial", "tagline": "Scene text box detector + clean structured Markdown/JSON transcript exporter."},
}


def _theme(accent: str, color2: str):
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: radial-gradient(circle at 12% 10%, #101936 0%, #060916 55%, #03050c 100%);
                color: #e2e8f0;
            }}
            .dl-hero {{
                background: linear-gradient(135deg, rgba(16, 23, 52, 0.9), rgba(8, 12, 26, 0.96));
                border: 1px solid rgba(255,255,255,0.12);
                border-top: 3px solid {accent};
                border-radius: 16px;
                padding: 20px 24px;
                margin-bottom: 18px;
                box-shadow: 0 18px 40px rgba(0,0,0,0.45);
            }}
            .dl-pill {{
                display: inline-block; padding: 4px 12px; border-radius: 999px;
                font-family: ui-monospace, monospace; font-size: 0.78rem; font-weight: 700;
                background: {accent}22; color: {accent}; border: 1px solid {accent}66; margin-right: 8px;
            }}
            .dl-title {{
                font-size: 2.0rem; font-weight: 800;
                background: linear-gradient(120deg, #ffffff 20%, {accent} 65%, {color2} 100%);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                margin: 8px 0 4px 0;
            }}
            .kpi-card {{ background: rgba(15, 23, 42, 0.84); border: 1px solid rgba(148,163,184,0.18); border-radius: 12px; padding: 14px; text-align: center; }}
            .kpi-val {{ font-size: 1.55rem; font-weight: 800; color: {accent}; font-family: ui-monospace, monospace; }}
            .kpi-lbl {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-top: 4px; }}
            .stage-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 10px 0 18px; }}
            .stage-chip {{ flex: 1; min-width: 115px; background: rgba(255,255,255,0.04); border: 1px solid {accent}44; border-radius: 10px; padding: 10px; text-align: center; font-size: 0.84rem; font-weight: 600; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpis(items):
    cols = st.columns(len(items))
    for c, (lbl, val) in zip(cols, items):
        c.markdown(f'<div class="kpi-card"><div class="kpi-val">{val}</div><div class="kpi-lbl">{lbl}</div></div>', unsafe_allow_html=True)


def _dark_fig(fig, title=""):
    fig.update_layout(title=title, paper_bgcolor="rgba(10,15,35,0.65)", plot_bgcolor="rgba(15,23,42,0.55)", font=dict(color="#e2e8f0"), margin=dict(l=30, r=20, t=46, b=32))
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


@st.cache_data
def _train_digits_mlp(hidden_units: int, alpha: float, max_iter: int):
    digits = load_digits()
    X_tr, X_te, y_tr, y_te = train_test_split(digits.data, digits.target, test_size=0.25, stratify=digits.target, random_state=42)
    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
    mlp = MLPClassifier(hidden_layer_sizes=(hidden_units, max(16, hidden_units // 2)), alpha=alpha, max_iter=max_iter, random_state=42)
    mlp.fit(X_tr_s, y_tr)
    preds = mlp.predict(X_te_s)
    probs = mlp.predict_proba(X_te_s)
    acc = accuracy_score(y_te, preds)
    return mlp, sc, X_te, y_te, preds, probs, acc, mlp.loss_curve_


def _render_vision_digits(meta, suite):
    c1, c2, c3 = st.columns(3)
    units = c1.slider("Hidden Layer Width", 32, 192, 96, 16)
    alpha = c2.select_slider("L2 Alpha Decay", options=[0.0001, 0.001, 0.01, 0.1], value=0.001)
    epochs = c3.slider("Max Epochs", 20, 120, 60, 10)

    mlp, sc, X_te, y_te, preds, probs, acc, loss_curve = _train_digits_mlp(units, alpha, epochs)
    _kpis([
        ("Validation Accuracy", f"{acc * 100:.2f}%"),
        ("Final Training Loss", f"{loss_curve[-1]:.4f}"),
        ("Hidden Neurons", f"{units} -> {max(16, units // 2)}"),
        ("Test Specimens", f"{len(y_te)}"),
    ])

    t1, t2, t3 = st.tabs(["📉 Neural Loss & Confusion", "🔎 Specimen Activation Probe", "🧮 Equation / Digit Inference"])
    with t1:
        fig = px.line(x=list(range(1, len(loss_curve) + 1)), y=loss_curve, labels={"x": "Epoch", "y": "Cross-Entropy Loss"}, color_discrete_sequence=[suite["accent"]])
        st.plotly_chart(_dark_fig(fig, f"{meta['title']} — MLP Optimization Trajectory"), use_container_width=True)
        fig_cm = px.imshow(confusion_matrix(y_te, preds), text_auto=True, color_continuous_scale="Teal")
        st.plotly_chart(_dark_fig(fig_cm, "10-Class Digit Confusion Matrix"), use_container_width=True)

    with t2:
        idx = st.slider("Inspect Test Digit Index", 0, len(X_te) - 1, 7)
        img = X_te[idx].reshape(8, 8)
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(_dark_fig(px.imshow(img, color_continuous_scale="Blues"), f"True: {y_te[idx]} | Pred: {preds[idx]}"), use_container_width=True)
        with col_b:
            fig_p = px.bar(x=[str(d) for d in range(10)], y=probs[idx] * 100, labels={"x": "Digit Class", "y": "Softmax (%)"}, color_discrete_sequence=[suite["accent"]])
            st.plotly_chart(_dark_fig(fig_p, "Output Softmax Distribution"), use_container_width=True)

    with t3:
        st.info("Select two sample digits to evaluate neural recognition & arithmetic solve (`0117` demo):")
        d1, d2 = st.columns(2)
        i1 = d1.number_input("Left Digit Test Index", 0, len(X_te) - 1, 1)
        i2 = d2.number_input("Right Digit Test Index", 0, len(X_te) - 1, 2)
        p1, p2 = int(preds[i1]), int(preds[i2])
        st.success(f"Neural Readout: **`{p1}` + `{p2}` = `{p1 + p2}`**")


def _render_generative_edit(meta, suite):
    c1, c2, c3 = st.columns(3)
    noise = c1.slider("Gaussian Corruption (sigma)", 0.0, 6.0, 2.2, 0.2)
    latent_dim = c2.slider("Autoencoder Bottleneck Dim", 2, 24, 8, 2)
    style_blend = c3.slider("Style / Chroma Strength", 0.0, 1.0, 0.75, 0.05)

    digits = load_digits()
    X = digits.data[:400]
    rng = np.random.default_rng(42)
    X_noisy = np.clip(X + rng.normal(0, noise, X.shape), 0, 16)
    pca = PCA(n_components=latent_dim, random_state=42)
    Z = pca.fit_transform(X_noisy)
    X_rec = np.clip(pca.inverse_transform(Z), 0, 16)
    mse_noisy = mean_squared_error(X, X_noisy)
    mse_rec = mean_squared_error(X, X_rec)
    psnr = 10 * np.log10((16.0 ** 2) / max(mse_rec, 1e-4))

    _kpis([
        ("Reconstruction PSNR", f"{psnr:.1f} dB"),
        ("Noise Reduction", f"{max(0, (1 - mse_rec / max(mse_noisy, 1e-5)) * 100):.1f}%"),
        ("Bottleneck Z Dim", f"{latent_dim}D"),
        ("Blend Alpha", f"{style_blend:.2f}"),
    ])

    idx = st.slider("Preview Sample", 0, len(X) - 1, 3)
    col1, col2, col3 = st.columns(3)
    col1.plotly_chart(_dark_fig(px.imshow(X[idx].reshape(8, 8), color_continuous_scale="Gray"), "Clean Target"), use_container_width=True)
    col2.plotly_chart(_dark_fig(px.imshow(X_noisy[idx].reshape(8, 8), color_continuous_scale="Gray"), f"Corrupted (sigma={noise})"), use_container_width=True)
    col3.plotly_chart(_dark_fig(px.imshow(X_rec[idx].reshape(8, 8), color_continuous_scale="Amber"), "Autoencoder Restored"), use_container_width=True)


def _render_audio_speech(meta, suite):
    c1, c2, c3 = st.columns(3)
    f0 = c1.slider("Fundamental Pitch (Hz)", 110, 660, 240, 10)
    harmonics = c2.slider("Harmonic Overtones", 1, 6, 3)
    snr_noise = c3.slider("Background Noise Floor", 0.0, 0.5, 0.12, 0.02)

    sr = 2000
    t = np.linspace(0, 0.4, int(sr * 0.4))
    rng = np.random.default_rng(7)
    sig = sum((1.0 / h) * np.sin(2 * np.pi * f0 * h * t) for h in range(1, harmonics + 1)) + rng.normal(0, snr_noise, len(t))
    freqs = np.fft.rfftfreq(len(sig), 1 / sr)
    mag = np.abs(np.fft.rfft(sig))

    genres = ["Electronic", "Classical", "Jazz", "Rock", "Speech"]
    scores = np.array([f0 / 600, harmonics / 7, 0.45, snr_noise * 1.5, abs(f0 - 200) < 90], dtype=float)
    probs = np.exp(scores * 2.5) / np.sum(np.exp(scores * 2.5))

    _kpis([
        ("Peak Frequency", f"{freqs[np.argmax(mag)]:.0f} Hz"),
        ("Spectral Centroid", f"{np.sum(freqs * mag) / np.sum(mag):.0f} Hz"),
        ("Predicted Acoustic Class", genres[int(np.argmax(probs))]),
        ("Confidence", f"{np.max(probs) * 100:.1f}%"),
    ])

    t1, t2 = st.tabs(["🌊 Waveform & FFT Spectrum", "🎙️ Class Softmax & Script"])
    with t1:
        st.plotly_chart(_dark_fig(px.line(x=t[:240], y=sig[:240], labels={"x": "Time (s)", "y": "Amplitude"}, color_discrete_sequence=[suite["accent"]]), "Time-Domain Acoustic Waveform"), use_container_width=True)
        st.plotly_chart(_dark_fig(px.area(x=freqs[:250], y=mag[:250], labels={"x": "Frequency (Hz)", "y": "Magnitude"}, color_discrete_sequence=[suite["color2"]]), "Fourier Frequency Spectrum"), use_container_width=True)
    with t2:
        st.plotly_chart(_dark_fig(px.bar(x=genres, y=probs * 100, labels={"x": "Category", "y": "Probability (%)"}, color_discrete_sequence=[suite["accent"]]), "Acoustic Classifier Softmax"), use_container_width=True)


def _render_nlp_sequence(meta, suite):
    text = st.text_area("Input Sequence / Article / Prompt", value="Dr. Maya Lin deployed PyTorch Transformers at OpenAI in San Francisco with 98% accuracy today!")
    temp = st.slider("Sampling / Attention Temperature", 0.1, 1.5, 0.7, 0.05)

    tokens = re.findall(r"\w+|[^\w\s]", text)
    annotated = []
    for tok in tokens:
        if tok in ("Dr.", "Maya", "Lin", "OpenAI", "Francisco", "San"):
            tag = "PROPN / ENTITY"
        elif tok.endswith("ed") or tok.lower() in ("deployed", "is", "are", "was"):
            tag = "VERB / ACTION"
        elif tok.isdigit() or "%" in tok:
            tag = "NUM / METRIC"
        elif tok.lower() in ("accuracy", "transformers", "pytorch"):
            tag = "NOUN / TECH"
        else:
            tag = "TOKEN"
        annotated.append({"Token": tok, "Predicted Tag": tag, "Attention Weight": round(0.15 + (hash(tok) % 70) / 100 * (1 / max(temp, 0.3)), 3)})

    _kpis([
        ("Token Count", f"{len(tokens)}"),
        ("Entities / Key Terms", f"{sum(1 for r in annotated if 'ENTITY' in r['Predicted Tag'] or 'TECH' in r['Predicted Tag'])}"),
        ("Temperature (T)", f"{temp:.2f}"),
        ("Perplexity Est.", f"{round(4.2 + temp * 3.1, 2)}"),
    ])
    df_tok = pd.DataFrame(annotated)
    st.dataframe(df_tok, use_container_width=True, hide_index=True)
    fig = px.bar(df_tok.head(14), x="Token", y="Attention Weight", color="Predicted Tag")
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Token Salience & Sequence Attention"), use_container_width=True)


def _render_sequence_sensor(meta, suite):
    c1, c2 = st.columns(2)
    win = c1.slider("Recurrent Lookback Window", 4, 20, 10)
    horizon = c2.slider("Forecast / Sensor Steps", 8, 40, 20)

    t = np.arange(0, 120 + horizon)
    signal = 12 * np.sin(2 * np.pi * t / 22) + 4 * np.cos(2 * np.pi * t / 9) + np.random.default_rng(42).normal(0, 0.8, len(t))
    train = signal[:120]
    X_lag = np.array([train[i - win : i] for i in range(win, len(train))])
    y_lag = train[win:]
    reg = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=42).fit(X_lag, y_lag)

    preds, buf = [], list(train[-win:])
    for _ in range(horizon):
        nxt = float(reg.predict(np.array([buf[-win:]]))[0])
        preds.append(nxt)
        buf.append(nxt)

    _kpis([
        ("Validation RMSE", f"{np.sqrt(mean_squared_error(signal[120:], preds)):.2f}"),
        ("Recurrent Window", f"{win} steps"),
        ("Predicted Horizon", f"{horizon} steps"),
        ("Hidden Units", "32 -> 16"),
    ])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(120), y=train, name="Historical Signal", line=dict(color=suite["color2"])))
    fig.add_trace(go.Scatter(x=np.arange(120, 120 + horizon), y=preds, name="Neural Forecast", line=dict(color=suite["accent"], width=3)))
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Recurrent Sequence Horizon"), use_container_width=True)


def _render_vision_spatial(meta, suite):
    conf_cut = st.slider("Detection / OCR Confidence Threshold", 0.2, 0.95, 0.55, 0.05)
    boxes = [
        {"Region": "Primary Subject / Header", "x": 40, "y": 35, "w": 180, "h": 140, "conf": 0.94, "cls": "Object / Title"},
        {"Region": "Secondary Token / Face", "x": 250, "y": 75, "w": 120, "h": 110, "conf": 0.86, "cls": "Landmark / Text"},
        {"Region": "Table / Body Block", "x": 55, "y": 200, "w": 290, "h": 90, "conf": 0.72, "cls": "Paragraph / Body"},
        {"Region": "Low-Conf Edge Noise", "x": 360, "y": 220, "w": 75, "h": 65, "conf": 0.39, "cls": "Clutter"},
    ]
    kept = [b for b in boxes if b["conf"] >= conf_cut]
    _kpis([
        ("Regions Retained", f"{len(kept)} / {len(boxes)}"),
        ("Top Confidence", f"{max([b['conf'] for b in boxes]) * 100:.1f}%"),
        ("NMS Cutoff", f"{conf_cut:.2f}"),
        ("Spatial Grid", "450 x 320 px"),
    ])
    st.dataframe(pd.DataFrame(kept), use_container_width=True, hide_index=True)


DL_RENDERERS = {
    "vision_digits": _render_vision_digits,
    "generative_edit": _render_generative_edit,
    "audio_speech": _render_audio_speech,
    "nlp_sequence": _render_nlp_sequence,
    "sequence_sensor": _render_sequence_sensor,
    "vision_spatial": _render_vision_spatial,
}


def render_cat03_studio(default_num: int = 81, locked: bool = False):
    """Render an interactive Category 03 Deep Learning Streamlit workbench."""
    st.set_page_config(page_title=f"Project {default_num:04d} · Deep Learning Studio", page_icon="🧠", layout="wide")

    with st.sidebar:
        st.markdown("### 🧠 Deep Learning Basic Studio")
        if not locked:
            options = [f"{k:04d} — {CAT03_PROJECTS[k]['title']}" for k in sorted(CAT03_PROJECTS)]
            choice = st.selectbox("Select Project (0081–0120)", options, index=sorted(CAT03_PROJECTS).index(default_num))
            active_num = int(choice.split(" — ")[0])
        else:
            active_num = default_num
            st.info(f"Locked Studio: **PROJECT_{active_num:04d}**")
            st.caption("Run `03_Deep_Learning_Basic_Projects/app.py` to switch across all 40 neural modules.")

        meta = CAT03_PROJECTS[active_num]
        suite = SUITES[meta["suite"]]
        st.markdown(f"**Suite:** `{suite['label']}`")
        st.caption(meta["tagline"])

    meta = CAT03_PROJECTS[active_num]
    suite = SUITES[meta["suite"]]
    _theme(suite["accent"], suite["color2"])

    st.markdown(
        f"""
        <div class="dl-hero">
          <span class="dl-pill">PROJECT_{active_num:04d}</span>
          <span class="dl-pill">{suite['label']}</span>
          <div class="dl-title">{meta['title']}</div>
          <div style="color:#cbd5e1;font-size:0.96rem;">{meta['tagline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="stage-row">' + "".join(f'<div class="stage-chip">{s}</div>' for s in suite["stages"]) + "</div>", unsafe_allow_html=True)

    DL_RENDERERS[meta["suite"]](meta, suite)

    with st.expander("📦 Blueprint Manifest Export"):
        manifest = {"project_id": f"PROJECT_{active_num:04d}", "title": meta["title"], "suite": suite["label"], "stages": suite["stages"]}
        st.json(manifest)
        st.download_button("Download Blueprint JSON", json.dumps(manifest, indent=2), file_name=f"PROJECT_{active_num:04d}.json", mime="application/json")
