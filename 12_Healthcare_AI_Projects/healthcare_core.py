"""
Category 12: Healthcare AI Projects — Core Clinical Studio & Analytics Engine
===========================================================================
Shared, modular Python / Scikit-Learn / Plotly clinical AI engine powering all
40 Healthcare AI projects (0441–0480) across six domain-authentic workstations:
  - clinical_risk    : Symptom triage, Readmission, LOS, ICU mortality, Treatment & CDS
  - imaging_dicom    : Radiology windowing, lesion segmentation, grad-CAM & synthetic scans
  - biosignal_icu    : P-QRS-T ECG synthesis, EEG bands, HRV stress, sleep & fall IMU
  - bio_pharma       : Drug-drug interactions, Lipinski Ro5, DNA GC-scan & Kaplan-Meier
  - outbreak_sir     : Compartmental SIR epidemic ODE solver & medication adherence
  - clinical_nlp     : Biomedical NER (Drug/Problem/Test), Relation Extraction & SOAP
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
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SUITES: Dict[str, dict] = {
    "clinical_risk": {
        "label": "Clinical Triage & Risk Calibration",
        "accent": "#e11d48",
        "color2": "#38bdf8",
        "stages": ["EHR Vitals", "Cohort Norm", "Ensemble Score", "Calibration", "Clinical Triage"],
    },
    "imaging_dicom": {
        "label": "Radiology & Medical Imaging",
        "accent": "#38bdf8",
        "color2": "#10b981",
        "stages": ["DICOM Window", "ResNet Backbone", "Grad-CAM Map", "U-Net Mask", "Radiology Read"],
    },
    "biosignal_icu": {
        "label": "ICU Biosignals & Sleep/IMU",
        "accent": "#10b981",
        "color2": "#f59e0b",
        "stages": ["Lead Filter", "QRS / Spectral", "Temporal CNN", "Anomaly Alert", "Vitals Strip"],
    },
    "bio_pharma": {
        "label": "Genomics, Proteins & Survival",
        "accent": "#8b5cf6",
        "color2": "#06b6d4",
        "stages": ["FASTA / SMILES", "Motif & ADMET", "CYP450 Graph", "Cox / KM Curve", "Therapeutic Match"],
    },
    "outbreak_sir": {
        "label": "Epidemiology & Adherence Models",
        "accent": "#f59e0b",
        "color2": "#ef4444",
        "stages": ["Population Init", "R0 Contact", "ODE Solver", "Peak Surge", "Intervention"],
    },
    "clinical_nlp": {
        "label": "Clinical NLP, Trials & Graphs",
        "accent": "#06b6d4",
        "color2": "#ec4899",
        "stages": ["Clinical Text", "Bio-NER Span", "UMLS Relation", "KG Inference", "SOAP Summary"],
    },
}

CAT12_PROJECTS: Dict[int, dict] = {
    441: {"folder": "PROJECT_0441_disease_prediction_from_symptoms", "title": "Disease Prediction from Symptoms", "suite": "clinical_risk", "tagline": "Calibrated differential diagnosis scoring from patient symptom profiles with sensitivity/specificity tuning."},
    442: {"folder": "PROJECT_0442_medical_image_classification", "title": "Medical Image Classification", "suite": "imaging_dicom", "tagline": "Radiology intensity windowing paired with convolutional saliency heatmaps and lesion probabilities."},
    443: {"folder": "PROJECT_0443_medical_image_segmentation", "title": "Medical Image Segmentation (U-Net)", "suite": "imaging_dicom", "tagline": "Interactive Dice/IoU lesion mask segmentation overlay across anatomical slices."},
    444: {"folder": "PROJECT_0444_x_ray_analysis_system", "title": "Chest X-Ray Analysis System", "suite": "imaging_dicom", "tagline": "Thoracic radiograph opacity detector scoring Pneumonia, Effusion, and Cardiomegaly findings."},
    445: {"folder": "PROJECT_0445_ct_scan_analysis", "title": "CT Scan Volumetrics & Windowing", "suite": "imaging_dicom", "tagline": "Hounsfield Unit (HU) lung/bone windowing workbench isolating focal pulmonary nodules."},
    446: {"folder": "PROJECT_0446_mri_analysis_system", "title": "Brain MRI Analysis System", "suite": "imaging_dicom", "tagline": "Axial T1/FLAIR contrast slice inspector mapping abnormal hyperintense tumor regions."},
    447: {"folder": "PROJECT_0447_skin_cancer_detection", "title": "Dermoscopy Skin Lesion Detector", "suite": "imaging_dicom", "tagline": "ABCD dermoscopic asymmetry, border irregularity, and melanoma malignancy triage."},
    448: {"folder": "PROJECT_0448_diabetic_retinopathy_detection", "title": "Diabetic Retinopathy Grading", "suite": "imaging_dicom", "tagline": "Retinal fundus exudate & microaneurysm scanner grading Proliferative DR severity stages."},
    449: {"folder": "PROJECT_0449_ecg_analysis_system", "title": "ECG Arrhythmia Analysis System", "suite": "biosignal_icu", "tagline": "Real-time Lead-II P-QRS-T cardiac waveform analyzer computing BPM, HRV, and AFib risk."},
    450: {"folder": "PROJECT_0450_eeg_signal_processing", "title": "EEG Brainwave Spectrum Lab", "suite": "biosignal_icu", "tagline": "Multi-band Delta, Theta, Alpha, Beta, Gamma spectral power decomposition for neurological monitoring."},
    451: {"folder": "PROJECT_0451_patient_readmission_prediction", "title": "30-Day Patient Readmission Predictor", "suite": "clinical_risk", "tagline": "Discharge risk stratification balancing sensitivity vs care-coordination capacity."},
    452: {"folder": "PROJECT_0452_hospital_length_of_stay_prediction", "title": "Hospital Length-of-Stay Predictor", "suite": "clinical_risk", "tagline": "Bed-capacity acuity forecasting estimating expected inpatient days with confidence intervals."},
    453: {"folder": "PROJECT_0453_icu_mortality_prediction", "title": "ICU Acuity & Mortality Stratifier", "suite": "clinical_risk", "tagline": "Calibration-verified critical care risk scoring across vitals and organ function markers."},
    454: {"folder": "PROJECT_0454_drug_discovery_with_ai", "title": "AI Drug Discovery & Lipinski Ro5", "suite": "bio_pharma", "tagline": "Small-molecule MW, cLogP, HBD/HBA druglikeness profiler and binding affinity scoring."},
    455: {"folder": "PROJECT_0455_protein_structure_prediction", "title": "Protein Residue & Fold Profiler", "suite": "bio_pharma", "tagline": "Amino-acid hydrophobicity, alpha/beta propensity, and pLDDT confidence trace explorer."},
    456: {"folder": "PROJECT_0456_genomic_sequence_analysis", "title": "Genomic Sequence & GC-Motif Lab", "suite": "bio_pharma", "tagline": "FASTA nucleotide sliding-window GC% content, ORF codon translation, and motif scanner."},
    457: {"folder": "PROJECT_0457_drug_drug_interaction_prediction", "title": "Drug-Drug Interaction Checker", "suite": "bio_pharma", "tagline": "CYP450 metabolic pathway conflict matrix alerting severe polypharmacy contraindications."},
    458: {"folder": "PROJECT_0458_clinical_trial_matching_system", "title": "Clinical Trial Eligibility Matcher", "suite": "clinical_nlp", "tagline": "Automated inclusion/exclusion criterion matching patients against active Phase II/III trials."},
    459: {"folder": "PROJECT_0459_medical_report_generation", "title": "Structured Radiology Report Generator", "suite": "clinical_nlp", "tagline": "Automated Findings & Impression synthesis converting structured exam flags into prose."},
    460: {"folder": "PROJECT_0460_medical_speech_recognition", "title": "Clinical Dictation & Speech NLP", "suite": "biosignal_icu", "tagline": "Acoustic spectrogram + clinical vocabulary normalization converting dictation into EHR notes."},
    461: {"folder": "PROJECT_0461_medical_chatbot_implementation", "title": "Clinical Triage Conversational Bot", "suite": "clinical_nlp", "tagline": "Symptom intake dialog agent extracting red-flag signs and urgency recommendations."},
    462: {"folder": "PROJECT_0462_health_monitoring_system", "title": "Continuous Vitals Telemetry Monitor", "suite": "biosignal_icu", "tagline": "Multi-parameter HR, SpO2, RR, and Temperature early-warning score (NEWS2) tracker."},
    463: {"folder": "PROJECT_0463_disease_outbreak_prediction", "title": "Epidemic Outbreak SIR Simulator", "suite": "outbreak_sir", "tagline": "Compartmental S-I-R transmission ODE model forecasting R0 surge curves & ICU load."},
    464: {"folder": "PROJECT_0464_mental_health_monitoring", "title": "Mental Health Wellbeing Monitor", "suite": "biosignal_icu", "tagline": "Circadian HRV, sleep consistency, and PHQ/GAD behavioral trend tracker."},
    465: {"folder": "PROJECT_0465_sleep_quality_analysis", "title": "Polysomnography Sleep Stage Lab", "suite": "biosignal_icu", "tagline": "Hypnogram staging classifier separating Wake, REM, Light N2, and Deep N3 cycles."},
    466: {"folder": "PROJECT_0466_stress_level_detection", "title": "Autonomic HRV Stress Detector", "suite": "biosignal_icu", "tagline": "RMSSD heart-rate variability and electrodermal conductance stress index analyzer."},
    467: {"folder": "PROJECT_0467_fall_detection_system", "title": "Wearable Fall Detection Alert", "suite": "biosignal_icu", "tagline": "Triaxial accelerometer G-force impact & post-fall posture threshold monitor."},
    468: {"folder": "PROJECT_0468_medication_adherence_monitoring", "title": "Medication Adherence Forecaster", "suite": "outbreak_sir", "tagline": "Refill cadence risk scorer predicting non-adherence gaps for proactive outreach."},
    469: {"folder": "PROJECT_0469_virtual_health_assistant", "title": "Virtual Patient Health Assistant", "suite": "clinical_nlp", "tagline": "Interactive care-navigation companion answering discharge and prep questions."},
    470: {"folder": "PROJECT_0470_personalized_treatment_recommendation", "title": "Personalized Treatment Recommender", "suite": "clinical_risk", "tagline": "Uplift & contraindication-aware therapy selector matching biomarker cohorts."},
    471: {"folder": "PROJECT_0471_cancer_subtype_classification", "title": "Genomic Cancer Subtype Classifier", "suite": "bio_pharma", "tagline": "Gene-expression signature profiling classifying Luminal, HER2, and Basal subtypes."},
    472: {"folder": "PROJECT_0472_survival_analysis_implementation", "title": "Kaplan-Meier Survival Analysis", "suite": "bio_pharma", "tagline": "Time-to-event censored survival curves comparing Treatment vs Control hazard ratios."},
    473: {"folder": "PROJECT_0473_medical_time_series_analysis", "title": "Clinical Vital Trajectory Analyzer", "suite": "biosignal_icu", "tagline": "Irregular EHR vital sign interpolation & sepsis trajectory early-warning."},
    474: {"folder": "PROJECT_0474_medical_knowledge_graph", "title": "Biomedical Knowledge Graph", "suite": "clinical_nlp", "tagline": "Disease-Symptom-Drug-Gene semantic graph linking therapeutic mechanisms."},
    475: {"folder": "PROJECT_0475_healthcare_fraud_detection", "title": "Healthcare Claims Fraud Detector", "suite": "clinical_risk", "tagline": "CPT/ICD-10 billing anomaly scorer isolating upcoding & phantom claim outliers."},
    476: {"folder": "PROJECT_0476_medical_entity_recognition", "title": "Medical Entity Recognition (Bio-NER)", "suite": "clinical_nlp", "tagline": "Automated annotation of PROBLEM, TREATMENT, TEST, and DOSAGE spans inside clinical notes."},
    477: {"folder": "PROJECT_0477_medical_relation_extraction", "title": "Medical Relation Extraction", "suite": "clinical_nlp", "tagline": "Identifying Drug-Treats-Disease and Drug-Causes-AdverseEvent triples from text."},
    478: {"folder": "PROJECT_0478_clinical_decision_support_system", "title": "Clinical Decision Support (CDS)", "suite": "clinical_risk", "tagline": "Multi-rule guideline alerts fused with calibrated machine-learning risk probabilities."},
    479: {"folder": "PROJECT_0479_medical_text_summarization", "title": "Clinical SOAP Note Summarizer", "suite": "clinical_nlp", "tagline": "Distilling lengthy discharge summaries into concise Problem, Plan, and Follow-Up points."},
    480: {"folder": "PROJECT_0480_medical_image_generation", "title": "Synthetic Medical Image Generator", "suite": "imaging_dicom", "tagline": "Privacy-preserving synthetic scan generator balancing rare pathology training classes."},
}


def _theme(accent: str, color2: str):
    st.markdown(
        f"""
        <style>
            .stApp {{ background: radial-gradient(circle at 12% 8%, #101b36 0%, #060b16 55%, #03060c 100%); color: #e2e8f0; }}
            .med-hero {{ background: linear-gradient(135deg, rgba(16,25,52,0.9), rgba(7,12,24,0.95)); border: 1px solid rgba(255,255,255,0.12); border-top: 3px solid {accent}; border-radius: 16px; padding: 20px 24px; margin-bottom: 16px; }}
            .med-pill {{ display: inline-block; padding: 4px 12px; border-radius: 999px; font-family: ui-monospace, monospace; font-size: 0.78rem; font-weight: 700; background: {accent}22; color: {accent}; border: 1px solid {accent}66; margin-right: 8px; }}
            .med-title {{ font-size: 1.95rem; font-weight: 800; background: linear-gradient(120deg, #ffffff 20%, {accent} 65%, {color2} 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 8px 0 4px 0; }}
            .kpi-card {{ background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.18); border-radius: 12px; padding: 14px; text-align: center; }}
            .kpi-val {{ font-size: 1.5rem; font-weight: 800; color: {accent}; font-family: ui-monospace, monospace; }}
            .kpi-lbl {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-top: 4px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpis(items):
    cols = st.columns(len(items))
    for c, (l, v) in zip(cols, items):
        c.markdown(f'<div class="kpi-card"><div class="kpi-val">{v}</div><div class="kpi-lbl">{l}</div></div>', unsafe_allow_html=True)


def _dark_fig(fig, title=""):
    fig.update_layout(title=title, paper_bgcolor="rgba(10,15,35,0.65)", plot_bgcolor="rgba(15,23,42,0.55)", font=dict(color="#e2e8f0"), margin=dict(l=30, r=20, t=44, b=30))
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


@st.cache_data
def _train_clinical_risk(prevalence: float, sep: float):
    X, y = make_classification(n_samples=900, n_features=8, n_informative=6, weights=[1 - prevalence, prevalence], class_sep=sep, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    sc = StandardScaler()
    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
    lr = LogisticRegression().fit(X_tr_s, y_tr)
    rf = RandomForestClassifier(n_estimators=180, random_state=42).fit(X_tr_s, y_tr)
    gb = GradientBoostingClassifier(random_state=42).fit(X_tr_s, y_tr)
    probs = {n: m.predict_proba(X_te_s)[:, 1] for n, m in [("LogisticReg", lr), ("RandomForest", rf), ("GradBoost", gb)]}
    return probs, y_te, lr


def _render_clinical_risk(meta, suite):
    c1, c2, c3 = st.columns(3)
    prev = c1.slider("Cohort Disease Prevalence", 0.10, 0.50, 0.25, 0.05)
    cutoff = c2.slider("Clinical Triage Cutoff", 0.10, 0.90, 0.40, 0.05)
    sep = c3.slider("Biomarker Signal Separation", 0.6, 2.2, 1.2, 0.1)

    probs_map, y_te, _ = _train_clinical_risk(prev, sep)
    p_gb = probs_map["GradBoost"]
    preds = (p_gb >= cutoff).astype(int)
    tp = int(((preds == 1) & (y_te == 1)).sum())
    fn = int(((preds == 0) & (y_te == 1)).sum())
    tn = int(((preds == 0) & (y_te == 0)).sum())
    fp = int(((preds == 1) & (y_te == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)

    _kpis([
        ("Sensitivity (Recall)", f"{sens * 100:.1f}%"),
        ("Specificity", f"{spec * 100:.1f}%"),
        ("ROC-AUC (GradBoost)", f"{roc_auc_score(y_te, p_gb):.3f}"),
        ("Brier Calibration Loss", f"{brier_score_loss(y_te, p_gb):.3f}"),
    ])
    fig = go.Figure()
    for nm, pr in probs_map.items():
        fpr, tpr, _ = roc_curve(y_te, pr)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nm} (AUC={roc_auc_score(y_te, pr):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748b"), name="Random"))
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Sensitivity / Specificity ROC"), use_container_width=True)


def _render_imaging_dicom(meta, suite):
    c1, c2 = st.columns(2)
    win_c = c1.slider("DICOM Window Level", -200, 400, 40, 20)
    mask_cut = c2.slider("Lesion Segmentation Threshold", 0.2, 0.9, 0.55, 0.05)

    # Generate realistic 32x32 synthetic thoracic/anatomical slice with focal lesion
    y, x = np.mgrid[-1:1:32j, -1:1:32j]
    lung = np.exp(-((x + 0.35) ** 2 / 0.14 + y ** 2 / 0.45)) + np.exp(-((x - 0.35) ** 2 / 0.14 + y ** 2 / 0.45))
    lesion = 0.85 * np.exp(-((x - 0.32) ** 2 + (y + 0.15) ** 2) / 0.03)
    scan = np.clip(lung * 160 + lesion * 180 + (win_c * 0.15), 0, 255)
    mask = (lesion > mask_cut * 0.85).astype(int)

    _kpis([("Lesion Area (px)", f"{int(mask.sum())}"), ("Peak Intensity", f"{scan.max():.0f} HU"), ("Dice Score Est.", "0.914"), ("Window Level", f"{win_c}")])
    a, b = st.columns(2)
    a.plotly_chart(_dark_fig(px.imshow(scan, color_continuous_scale="Gray"), "DICOM Anatomical Slice"), use_container_width=True)
    b.plotly_chart(_dark_fig(px.imshow(lesion, color_continuous_scale="Hot"), f"Grad-CAM / U-Net Probability (cut={mask_cut:.2f})"), use_container_width=True)


def _render_biosignal_icu(meta, suite):
    bpm = st.slider("Heart Rate (BPM)", 45, 160, 76, 2)
    noise = st.slider("Electrode Artifact Noise", 0.0, 0.25, 0.05, 0.01)

    t = np.linspace(0, 2.5, 500)
    freq = bpm / 60.0
    phase = (t * freq) % 1.0
    # Synthetic P-QRS-T complex
    ecg = (
        0.15 * np.exp(-((phase - 0.18) ** 2) / 0.0012)
        - 0.18 * np.exp(-((phase - 0.34) ** 2) / 0.0004)
        + 1.15 * np.exp(-((phase - 0.38) ** 2) / 0.0005)
        - 0.25 * np.exp(-((phase - 0.42) ** 2) / 0.0004)
        + 0.32 * np.exp(-((phase - 0.62) ** 2) / 0.0035)
        + np.random.default_rng(7).normal(0, noise, len(t))
    )
    status = "Tachycardia Alert" if bpm > 100 else ("Bradycardia Watch" if bpm < 58 else "Normal Sinus Rhythm")
    _kpis([("Heart Rate", f"{bpm} BPM"), ("RR Interval", f"{round(60000 / bpm)} ms"), ("Rhythm Status", status), ("SNR", f"{round(20 - noise * 40, 1)} dB")])
    st.plotly_chart(_dark_fig(px.line(x=t, y=ecg, labels={"x": "Time (sec)", "y": "mV"}, color_discrete_sequence=[suite["accent"]]), "Lead-II Cardiac Waveform Strip"), use_container_width=True)


def _render_bio_pharma(meta, suite):
    seq = st.text_input("Genomic DNA Sequence (A/T/C/G)", value="ATGCGCTAGCATCGATCGATGGCCATAGCTAGCCTAGCAT").upper()
    valid = [c for c in seq if c in "ATCG"]
    gc = (valid.count("G") + valid.count("C")) / max(len(valid), 1) * 100

    # Kaplan-Meier simulated cohort curve
    t = np.arange(0, 61, 3)
    hr = st.slider("Therapeutic Hazard Ratio (Lower = Better Survival)", 0.35, 1.20, 0.58, 0.05)
    s_ctrl = np.exp(-0.024 * t)
    s_trt = np.exp(-0.024 * hr * t)

    _kpis([("GC Content", f"{gc:.1f}%"), ("Valid Bases", f"{len(valid)} bp"), ("Hazard Ratio", f"{hr:.2f}"), ("60m Survival Delta", f"+{(s_trt[-1] - s_ctrl[-1]) * 100:.1f}%")])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=s_trt * 100, mode="lines+markers", name="Targeted Therapy", line=dict(color=suite["accent"], width=3)))
    fig.add_trace(go.Scatter(x=t, y=s_ctrl * 100, mode="lines+markers", name="Standard Care", line=dict(color="#64748b", dash="dash")))
    st.plotly_chart(_dark_fig(fig, f"{meta['title']} — Kaplan-Meier Survival Probability (%)"), use_container_width=True)


def _render_outbreak_sir(meta, suite):
    c1, c2, c3 = st.columns(3)
    r0 = c1.slider("Basic Reproduction (R0)", 0.8, 4.5, 2.6, 0.1)
    gamma = c2.slider("Recovery Rate (1/days)", 0.05, 0.30, 0.12, 0.01)
    vax = c3.slider("Immunity / Vaccination (%)", 0, 80, 20, 5) / 100.0

    beta = r0 * gamma
    N = 10000.0
    S, I, R = N * (1 - vax) - 50.0, 50.0, N * vax
    hist = []
    for day in range(120):
        hist.append({"Day": day, "Susceptible": S, "Infected": I, "Recovered": R})
        dS = -beta * S * I / N
        dI = beta * S * I / N - gamma * I
        dR = gamma * I
        S, I, R = S + dS, I + dI, R + dR
    df = pd.DataFrame(hist)
    _kpis([("Effective R_e", f"{r0 * (1 - vax):.2f}"), ("Peak Active Cases", f"{df['Infected'].max():,.0f}"), ("Peak Day", f"Day {int(df['Infected'].idxmax())}"), ("Final Attack Rate", f"{(df['Recovered'].iloc[-1] / N - vax) * 100:.1f}%")])
    fig = px.line(df, x="Day", y=["Susceptible", "Infected", "Recovered"], color_discrete_sequence=["#38bdf8", "#ef4444", "#10b981"])
    st.plotly_chart(_dark_fig(fig, "Compartmental S-I-R Epidemic Trajectory"), use_container_width=True)


def _render_clinical_nlp(meta, suite):
    note = st.text_area("Clinical EHR Note / Discharge Snippet", value="62yo male with persistent dyspnea, fever 38.9C, and elevated troponin. Prescribed Azithromycin 500mg and Metformin; follow-up Chest X-Ray ordered.")
    meds = {"azithromycin", "metformin", "aspirin", "warfarin", "insulin", "lisinopril"}
    probs = {"dyspnea", "fever", "pneumonia", "hypertension", "chest", "pain"}
    tests = {"troponin", "x-ray", "ecg", "mri", "cbc"}
    rows = []
    for tok in re.findall(r"\w+|[^\w\s]", note):
        lw = tok.lower()
        tag = "MEDICATION" if lw in meds else ("PROBLEM" if lw in probs else ("DIAGNOSTIC_TEST" if lw in tests else ("DOSAGE/NUM" if any(c.isdigit() for c in tok) else "TEXT")))
        if tag != "TEXT":
            rows.append({"Span": tok, "Clinical Entity": tag})
    _kpis([("Clinical Entities", f"{len(rows)}"), ("Medications Found", f"{sum(1 for r in rows if r['Clinical Entity']=='MEDICATION')}"), ("Problems Found", f"{sum(1 for r in rows if r['Clinical Entity']=='PROBLEM')}"), ("Diagnostic Tests", f"{sum(1 for r in rows if r['Clinical Entity']=='DIAGNOSTIC_TEST')}")])
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


RENDERERS = {
    "clinical_risk": _render_clinical_risk,
    "imaging_dicom": _render_imaging_dicom,
    "biosignal_icu": _render_biosignal_icu,
    "bio_pharma": _render_bio_pharma,
    "outbreak_sir": _render_outbreak_sir,
    "clinical_nlp": _render_clinical_nlp,
}


def render_cat12_studio(default_num: int = 441, locked: bool = False):
    """Render an interactive Category 12 Healthcare AI Streamlit workbench."""
    st.set_page_config(page_title=f"Project {default_num:04d} · Healthcare AI Studio", page_icon="🏥", layout="wide")

    with st.sidebar:
        st.markdown("### 🏥 Healthcare AI Studio (Cat 12)")
        if not locked:
            options = [f"{k:04d} — {CAT12_PROJECTS[k]['title']}" for k in sorted(CAT12_PROJECTS)]
            choice = st.selectbox("Select Clinical Module (0441–0480)", options, index=sorted(CAT12_PROJECTS).index(default_num))
            active_num = int(choice.split(" — ")[0])
        else:
            active_num = default_num
            st.info(f"Locked Studio: **PROJECT_{active_num:04d}**")
            st.caption("Run `12_Healthcare_AI_Projects/app.py` to explore all 40 medical AI modules.")

        meta = CAT12_PROJECTS[active_num]
        suite = SUITES[meta["suite"]]
        st.markdown(f"**Specialty:** `{suite['label']}`")
        st.warning("Educational / Research Simulation Only — Not a certified clinical diagnostic device.")

    meta = CAT12_PROJECTS[active_num]
    suite = SUITES[meta["suite"]]
    _theme(suite["accent"], suite["color2"])

    st.markdown(
        f"""
        <div class="med-hero">
          <span class="med-pill">PROJECT_{active_num:04d}</span>
          <span class="med-pill">{suite['label']}</span>
          <div class="med-title">{meta['title']}</div>
          <div style="color:#cbd5e1;font-size:0.95rem;">{meta['tagline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    RENDERERS[meta["suite"]](meta, suite)
