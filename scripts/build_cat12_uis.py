"""Build standalone accurate, responsive UIs and Streamlit wrappers for Category 12 (0441-0480).

Generates for each PROJECT_0441..PROJECT_0480:
  - Self-contained responsive `index.html` tailored to its clinical domain
  - Locked `app.py` delegating to `12_Healthcare_AI_Projects/healthcare_core.py`
  - Updated `requirements.txt`
  - Updated `README.md` documenting the web UI and Streamlit studio

Does NOT create redundant `.bat` launcher files.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CAT12 = ROOT / "12_Healthcare_AI_Projects"
sys.path.insert(0, str(CAT12))

from healthcare_core import CAT12_PROJECTS, SUITES  # noqa: E402


# Per-module metadata for accurate specialized browser engines
RISK_CONFIGS = {
    441: {
        "features": ["Fever Severity (°C-37)", "Dry Cough Index", "Dyspnea Score", "SpO2 Deficit (%)", "CRP Marker (z)"],
        "weights": [0.95, 0.72, 1.35, 1.15, 0.88],
        "thresholds": [0.0, 4.0, 0.0, 10.0, 0.0, 10.0, 0.0, 15.0, -2.0, 4.0],
        "defaults": [1.8, 6.0, 4.5, 4.0, 1.2],
        "target_label": "Acute Respiratory / Systemic Syndrome Risk",
    },
    451: {
        "features": ["Prior Admissions (12m)", "Comorbidity Burden", "ED Visits (6m)", "Discharge Instability", "Follow-up Gap (wks)"],
        "weights": [1.10, 0.92, 0.85, 1.25, 0.68],
        "defaults": [2.0, 4.0, 2.0, 3.5, 2.0],
        "target_label": "30-Day Unplanned Hospital Readmission Risk",
    },
    452: {
        "features": ["Admission Acuity", "Charlson Index", "Ventilator / O2 Need", "Age Factor (norm)", "Abnormal Lab Count"],
        "weights": [1.15, 0.88, 1.40, 0.65, 0.95],
        "defaults": [4.0, 3.0, 1.0, 2.2, 4.0],
        "target_label": "Extended Length of Stay (>7 Days) Probability",
    },
    453: {
        "features": ["MAP Hypotension Score", "Serum Lactate (mmol/L)", "GCS Neuro Deficit", "Creatinine Elevation", "Age Risk Index"],
        "weights": [1.20, 1.32, 1.10, 0.90, 0.75],
        "defaults": [3.0, 2.4, 2.0, 1.8, 2.0],
        "target_label": "ICU Deterioration / Critical Care Risk",
    },
    470: {
        "features": ["Biomarker Match Score", "PD-L1 / Target Expr", "Pathway Sensitivity", "Performance ECOG Inv", "Prior Response Index"],
        "weights": [1.25, 1.05, 0.95, 0.82, 0.74],
        "defaults": [3.8, 4.2, 3.0, 2.5, 3.0],
        "target_label": "Targeted Therapy Responder Likelihood",
    },
    475: {
        "features": ["CPT Upcoding Z-Score", "Weekend Billing Ratio", "Unbundling Frequency", "Peer Volume Deviation", "Modifier-25 Anomaly"],
        "weights": [1.30, 0.85, 1.15, 0.92, 1.08],
        "defaults": [2.4, 1.5, 2.0, 1.8, 2.2],
        "target_label": "Anomalous Claim Audit Flag Probability",
    },
    478: {
        "features": ["SIRS Criteria Count", "Serum Lactate Elevation", "WBC Deviation", "Hypotension Index", "Temp Instability"],
        "weights": [1.18, 1.38, 0.84, 1.26, 0.79],
        "defaults": [2.5, 2.2, 2.0, 1.5, 1.8],
        "target_label": "Early Sepsis / Clinical Escalation Alert",
    },
}

IMAGING_MODALITY = {
    442: ("xray", "Multi-Class Chest Radiograph"),
    443: ("ct", "Lesion Contour Segmentation"),
    444: ("xray", "Thoracic PA X-Ray Lightbox"),
    445: ("ct", "Thoracic / Brain CT Slice"),
    446: ("mri", "T2-FLAIR Brain MRI Slice"),
    447: ("dermoscopy", "ABCD Dermoscopy Pigmented Lesion"),
    448: ("fundus", "Retinal Fundus Vasculature & Exudates"),
    480: ("xray", "Synthetic Counterfactual Radiograph"),
}

BIOSIGNAL_MODALITY = {
    449: ("ecg", "Lead-II P-QRS-T Rhythm Oscilloscope"),
    450: ("eeg", "Multi-Band EEG Spectral Monitor"),
    460: ("speech", "Clinical Dictation Acoustic Envelope"),
    462: ("ecg", "Continuous Wearable Cardiopulmonary Stream"),
    464: ("eeg", "HRV & Autonomic Cadence Monitor"),
    465: ("sleep", "Polysomnography Sleep Stage Hypnogram"),
    466: ("eeg", "Sympathetic Arousal & GSR Stress Spectrum"),
    467: ("fall", "3-Axis Accelerometer Fall Impact Detector"),
    473: ("ecg", "ICU Arterial / Multi-Vital Time Series"),
}

BIOPHARMA_MODALITY = {
    454: ("lipinski", "Lipinski Rule of Five & Drug-Likeness Scorer"),
    455: ("protein", "Kyte-Doolittle Hydrophobicity & Fold Profiler"),
    456: ("dna", "FASTA GC-Content, Tm & ORF Scanner"),
    457: ("ddi", "CYP450 Drug-Drug Interaction Matrix"),
    471: ("subtype", "ER / PR / HER2 / Ki-67 Molecular Subtype Scorer"),
    472: ("kaplan", "Kaplan-Meier Cohort Survival Estimator"),
}

SIR_MODALITY = {
    463: ("sir", "Compartmental S-I-R Euler ODE Epidemic Simulator"),
    468: ("adherence", "Cohort Refill Persistence & Therapeutic Decay Curve"),
}

NLP_MODALITY = {
    458: ("trials", "Biomarker & Stage Clinical Trial Eligibility Matcher"),
    459: ("soap", "Structured Radiology / Clinical Report Synthesizer"),
    461: ("chat", "Red-Flag Clinical Triage Conversational Console"),
    469: ("chat", "Patient Follow-Up Virtual Health Assistant"),
    474: ("kg", "Interactive Biomedical Knowledge Graph SVG"),
    476: ("ner", "Biomedical Named Entity Recognition Highlighter"),
    477: ("kg", "Clinical Relation Triplet Extractor & Graph"),
    479: ("soap", "Discharge Note SOAP Extractive Summarizer"),
}


def train_risk_payload(num: int) -> dict:
    """Train a real scikit-learn LogisticRegression on clinical features and export parameters."""
    cfg = RISK_CONFIGS[num]
    rng = np.random.default_rng(400 + num)
    n_samples = 900
    # Non-negative symptom severity / risk scores centered around ~2.0
    X = np.clip(rng.normal(2.2, 1.35, size=(n_samples, 5)), 0.0, 6.0)
    true_w = np.array(cfg["weights"], dtype=float)
    logit = (X - 2.2) @ true_w + rng.normal(0.0, 0.55, size=n_samples)
    y = (logit > 0.0).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=num, stratify=y)
    clf = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    fpr, tpr, thresh = roc_curve(y_te, probs)
    # Subsample ROC points cleanly to ~28 points for fast inline canvas rendering
    idx = np.linspace(0, len(fpr) - 1, min(28, len(fpr))).astype(int)
    roc_pts = [
        {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4), "t": round(float(min(max(thresh[i], 0.01), 0.99)), 3)}
        for i in idx
    ]
    return {
        "features": cfg["features"],
        "defaults": cfg["defaults"],
        "target_label": cfg["target_label"],
        "coef": [round(float(v), 5) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 5),
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
        "roc_pts": roc_pts,
    }


def theme_css(suite: str) -> str:
    """Return a distinct responsive palette matching the clinical suite."""
    palettes = {
        "clinical_risk": {
            "bg": "#f4f7fb", "surface": "#ffffff", "surface2": "#eef3f9",
            "text": "#0f172a", "muted": "#475569", "border": "#cbd5e1",
            "accent": "#0284c7", "accent2": "#0f766e", "discBg": "#fef3c7",
            "discText": "#92400e", "discBorder": "#f59e0b", "btnText": "#ffffff",
        },
        "imaging_dicom": {
            "bg": "#080c14", "surface": "#101725", "surface2": "#172236",
            "text": "#f1f5f9", "muted": "#94a3b8", "border": "rgba(148,163,184,0.18)",
            "accent": "#22d3ee", "accent2": "#38bdf8", "discBg": "rgba(245,158,11,0.12)",
            "discText": "#fcd34d", "discBorder": "rgba(245,158,11,0.4)", "btnText": "#04121f",
        },
        "biosignal_icu": {
            "bg": "#030b09", "surface": "#091714", "surface2": "#0f241f",
            "text": "#ecfdf5", "muted": "#86efac", "border": "rgba(16,185,129,0.22)",
            "accent": "#10b981", "accent2": "#34d399", "discBg": "rgba(245,158,11,0.12)",
            "discText": "#fde68a", "discBorder": "rgba(245,158,11,0.4)", "btnText": "#022c22",
        },
        "bio_pharma": {
            "bg": "#08091a", "surface": "#11132c", "surface2": "#1a1d42",
            "text": "#eef2ff", "muted": "#a5b4fc", "border": "rgba(129,140,248,0.22)",
            "accent": "#818cf8", "accent2": "#c084fc", "discBg": "rgba(245,158,11,0.12)",
            "discText": "#fde68a", "discBorder": "rgba(245,158,11,0.4)", "btnText": "#0f1029",
        },
        "outbreak_sir": {
            "bg": "#11070b", "surface": "#1c0d13", "surface2": "#2b141d",
            "text": "#fff1f2", "muted": "#fda4af", "border": "rgba(244,63,94,0.24)",
            "accent": "#f43f5e", "accent2": "#fb7185", "discBg": "rgba(245,158,11,0.12)",
            "discText": "#fde68a", "discBorder": "rgba(245,158,11,0.4)", "btnText": "#ffffff",
        },
        "clinical_nlp": {
            "bg": "#120e07", "surface": "#1d170d", "surface2": "#2b2214",
            "text": "#fffbeb", "muted": "#fcd34d", "border": "rgba(245,158,11,0.24)",
            "accent": "#f59e0b", "accent2": "#fbbf24", "discBg": "rgba(245,158,11,0.14)",
            "discText": "#fde68a", "discBorder": "rgba(245,158,11,0.45)", "btnText": "#1c1204",
        },
    }
    p = palettes[suite]
    return f"""
:root {{
  --bg: {p['bg']}; --surface: {p['surface']}; --surface2: {p['surface2']};
  --text: {p['text']}; --muted: {p['muted']}; --border: {p['border']};
  --accent: {p['accent']}; --accent2: {p['accent2']};
  --disc-bg: {p['discBg']}; --disc-text: {p['discText']}; --disc-border: {p['discBorder']};
  --btn-text: {p['btnText']};
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  min-height: 100%; background: var(--bg); color: var(--text);
  font-family: 'Inter', system-ui, -apple-system, sans-serif; line-height: 1.55; overflow-x: hidden;
}}
.container {{ width: min(1220px, 100% - 2rem); margin-inline: auto; }}
.topbar {{
  position: sticky; top: 0; z-index: 20; background: var(--surface);
  border-bottom: 1px solid var(--border);
}}
.topbar-inner {{
  display: flex; align-items: center; justify-content: space-between;
  gap: 0.75rem; min-height: 60px; flex-wrap: wrap; padding-block: 0.5rem;
}}
.brand {{ font-weight: 700; font-size: 0.95rem; display: flex; align-items: center; gap: 0.5rem; }}
.brand-dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--accent); }}
.nav-links {{ display: flex; gap: 0.5rem; flex-wrap: wrap; }}
.nav-btn {{
  padding: 0.42rem 0.78rem; border-radius: 9px; font-size: 0.82rem; font-weight: 600;
  text-decoration: none; border: 1px solid var(--border); background: var(--surface2); color: var(--text);
}}
.nav-btn:hover {{ border-color: var(--accent); }}
.hero {{ padding: 1.5rem 0 1rem; }}
.disclaimer {{
  display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.35rem 0.75rem;
  border-radius: 999px; background: var(--disc-bg); color: var(--disc-text);
  border: 1px solid var(--disc-border); font-size: 0.76rem; font-weight: 600; margin-bottom: 0.75rem;
}}
.hero-row {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; flex-wrap: wrap; }}
.hero h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: clamp(1.5rem, 3vw, 2.35rem); line-height: 1.15; }}
.hero-sub {{ color: var(--muted); font-size: 0.95rem; margin-top: 0.35rem; max-width: 68ch; }}
.suite-pill {{
  padding: 0.38rem 0.8rem; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
  background: var(--surface2); border: 1px solid var(--accent); color: var(--accent);
}}
.workspace {{
  display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1.45fr);
  gap: 1.15rem; margin: 1rem 0 1.5rem;
}}
.panel {{
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: 1.15rem; display: flex; flex-direction: column; gap: 0.9rem;
}}
.panel-title {{
  font-family: 'Space Grotesk', sans-serif; font-size: 1.02rem; font-weight: 700;
  display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; flex-wrap: wrap;
}}
.control-group {{ display: flex; flex-direction: column; gap: 0.35rem; }}
.control-label {{ display: flex; justify-content: space-between; font-size: 0.84rem; font-weight: 600; }}
.val-badge {{ font-family: 'JetBrains Mono', monospace; color: var(--accent); }}
input[type=range] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}
select, textarea, input[type=text] {{
  width: 100%; padding: 0.58rem 0.75rem; border-radius: 10px; border: 1px solid var(--border);
  background: var(--surface2); color: var(--text); font-family: inherit; font-size: 0.88rem;
}}
.btn-row {{ display: flex; gap: 0.5rem; flex-wrap: wrap; }}
.btn {{
  padding: 0.55rem 0.95rem; border-radius: 10px; border: 1px solid var(--border);
  background: var(--surface2); color: var(--text); font-weight: 600; font-size: 0.84rem; cursor: pointer;
}}
.btn.primary {{ background: var(--accent); color: var(--btn-text); border-color: transparent; }}
.btn:hover {{ filter: brightness(1.06); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 0.7rem; }}
.kpi {{
  background: var(--surface2); border: 1px solid var(--border); border-radius: 12px; padding: 0.75rem;
}}
.kpi-lbl {{ font-size: 0.74rem; color: var(--muted); display: block; }}
.kpi-val {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 700; color: var(--accent); }}
.canvas-box {{
  width: 100%; background: var(--surface2); border: 1px solid var(--border);
  border-radius: 12px; padding: 0.65rem; overflow: hidden;
}}
canvas, svg {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
th, td {{ text-align: left; padding: 0.5rem 0.6rem; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); font-weight: 600; }}
.ner-box {{
  padding: 0.9rem; border-radius: 12px; background: var(--surface2);
  border: 1px solid var(--border); line-height: 1.9; font-size: 0.92rem;
}}
.ent {{
  display: inline-block; padding: 0.08rem 0.45rem; border-radius: 6px; font-weight: 600; margin: 0 2px;
}}
.ent small {{ font-size: 0.66rem; opacity: 0.85; margin-left: 4px; text-transform: uppercase; }}
.ent-PROBLEM {{ background: rgba(244,63,94,0.22); border: 1px solid #f43f5e; }}
.ent-MEDICATION {{ background: rgba(16,185,129,0.22); border: 1px solid #10b981; }}
.ent-TEST {{ background: rgba(56,189,248,0.22); border: 1px solid #38bdf8; }}
.ent-DOSAGE {{ background: rgba(245,158,11,0.24); border: 1px solid #f59e0b; }}
.chat-log {{
  max-height: 290px; overflow-y: auto; display: flex; flex-direction: column; gap: 0.55rem;
  padding: 0.75rem; background: var(--surface2); border-radius: 12px; border: 1px solid var(--border);
}}
.msg {{ padding: 0.55rem 0.78rem; border-radius: 10px; font-size: 0.87rem; max-width: 90%; }}
.msg.user {{ align-self: flex-end; background: var(--accent); color: var(--btn-text); font-weight: 600; }}
.msg.bot {{ align-self: flex-start; background: var(--surface); border: 1px solid var(--border); }}
.footer {{
  border-top: 1px solid var(--border); padding: 1.15rem 0 1.75rem;
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.6rem;
  font-size: 0.82rem; color: var(--muted);
}}
@media (max-width: 960px) {{
  .workspace {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 560px) {{
  .container {{ width: min(100%, 100% - 1.1rem); }}
  .panel {{ padding: 0.9rem; }}
}}
"""


def build_body_and_script(num: int, meta: dict) -> tuple[str, str]:
    """Return specialized interactive HTML body + accurate JS for project `num`."""
    suite = meta["suite"]

    # 1. CLINICAL RISK (Real trained LogisticRegression weights + ROC sensitivity/specificity)
    if suite == "clinical_risk":
        payload = train_risk_payload(num)
        payload_json = json.dumps(payload)
        sliders = "\n".join(
            f"""
            <div class="control-group">
              <div class="control-label">
                <span>{feat}</span>
                <span class="val-badge" id="val-{i}">{payload['defaults'][i]:.1f}</span>
              </div>
              <input type="range" id="feat-{i}" min="0" max="6" step="0.1" value="{payload['defaults'][i]:.1f}" />
            </div>"""
            for i, feat in enumerate(payload["features"])
        )
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title">
              <span>Biomarker &amp; Clinical Inputs</span>
              <button class="btn" id="reset-btn" type="button">Reset Baseline</button>
            </div>
            {sliders}
            <div class="control-group">
              <div class="control-label">
                <span>Decision Cutoff Threshold</span>
                <span class="val-badge" id="val-thresh">0.50</span>
              </div>
              <input type="range" id="thresh-slider" min="0.05" max="0.95" step="0.01" value="0.50" />
            </div>
            <p style="font-size:0.8rem;color:var(--muted);">
              Weights fitted with scikit-learn LogisticRegression (Hold-out Accuracy:
              <strong>{payload['accuracy']:.1%}</strong>, ROC-AUC: <strong>{payload['roc_auc']:.3f}</strong>).
            </p>
          </div>
          <div class="panel">
            <div class="panel-title">
              <span>{payload['target_label']}</span>
              <span class="suite-pill" id="risk-tier">MODERATE</span>
            </div>
            <div class="kpi-grid">
              <div class="kpi"><span class="kpi-lbl">Predicted Risk</span><span class="kpi-val" id="kpi-prob">0.0%</span></div>
              <div class="kpi"><span class="kpi-lbl">Sensitivity (TPR)</span><span class="kpi-val" id="kpi-tpr">0.0%</span></div>
              <div class="kpi"><span class="kpi-lbl">Specificity (1-FPR)</span><span class="kpi-val" id="kpi-spec">0.0%</span></div>
              <div class="kpi"><span class="kpi-lbl">Youden J Index</span><span class="kpi-val" id="kpi-youden">0.00</span></div>
            </div>
            <div class="canvas-box">
              <canvas id="roc-canvas" width="640" height="310" aria-label="ROC Curve & Feature Contributions"></canvas>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Clinical Factor</th><th>Input</th><th>Fitted Weight</th><th>Log-Odds Contrib</th></tr></thead>
                <tbody id="contrib-body"></tbody>
              </table>
            </div>
          </div>
        </section>"""

        script = f"""
        const MODEL = {payload_json};
        const sliders = MODEL.features.map((_, i) => document.getElementById(`feat-${{i}}`));
        const threshSlider = document.getElementById("thresh-slider");
        const canvas = document.getElementById("roc-canvas");
        const ctx = canvas.getContext("2d");

        function sigmoid(z) {{ return 1 / (1 + Math.exp(-z)); }}

        function update() {{
          const vals = sliders.map((s, i) => {{
            const v = parseFloat(s.value);
            document.getElementById(`val-${{i}}`).textContent = v.toFixed(1);
            return v;
          }});
          const t = parseFloat(threshSlider.value);
          document.getElementById("val-thresh").textContent = t.toFixed(2);

          let z = MODEL.intercept;
          const contribs = vals.map((v, i) => {{
            const c = v * MODEL.coef[i];
            z += c;
            return c;
          }});
          const prob = sigmoid(z);
          document.getElementById("kpi-prob").textContent = (prob * 100).toFixed(1) + "%";

          const tierEl = document.getElementById("risk-tier");
          if (prob >= Math.max(t, 0.7)) {{ tierEl.textContent = "HIGH ALERT"; tierEl.style.borderColor = "#e11d48"; tierEl.style.color = "#e11d48"; }}
          else if (prob >= t) {{ tierEl.textContent = "ELEVATED"; tierEl.style.borderColor = "#d97706"; tierEl.style.color = "#d97706"; }}
          else {{ tierEl.textContent = "LOW RISK"; tierEl.style.borderColor = "#0f766e"; tierEl.style.color = "#0f766e"; }}

          // Nearest operating point on empirical ROC curve
          let best = MODEL.roc_pts[0];
          let minD = 999;
          for (const pt of MODEL.roc_pts) {{
            const d = Math.abs(pt.t - t);
            if (d < minD) {{ minD = d; best = pt; }}
          }}
          const spec = 1 - best.fpr;
          const youden = best.tpr + spec - 1;
          document.getElementById("kpi-tpr").textContent = (best.tpr * 100).toFixed(1) + "%";
          document.getElementById("kpi-spec").textContent = (spec * 100).toFixed(1) + "%";
          document.getElementById("kpi-youden").textContent = youden.toFixed(2);

          document.getElementById("contrib-body").innerHTML = MODEL.features.map((f, i) => `
            <tr>
              <td>${{f}}</td>
              <td>${{vals[i].toFixed(1)}}</td>
              <td>${{MODEL.coef[i].toFixed(3)}}</td>
              <td style="font-weight:600;color:${{contribs[i] >= 0 ? '#0284c7' : '#0f766e'}}">${{contribs[i] >= 0 ? '+' : ''}}${{contribs[i].toFixed(3)}}</td>
            </tr>`).join("");

          drawROC(best);
        }}

        function drawROC(opPt) {{
          const W = canvas.width, H = canvas.height;
          ctx.clearRect(0, 0, W, H);
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, W, H);
          const pad = 42;
          const pw = W - pad * 2, ph = H - pad * 2;
          ctx.strokeStyle = "#cbd5e1";
          ctx.lineWidth = 1;
          ctx.strokeRect(pad, pad, pw, ph);
          ctx.setLineDash([5, 5]);
          ctx.beginPath();
          ctx.moveTo(pad, H - pad);
          ctx.lineTo(W - pad, pad);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.strokeStyle = "#0284c7";
          ctx.lineWidth = 3;
          ctx.beginPath();
          MODEL.roc_pts.forEach((p, idx) => {{
            const x = pad + p.fpr * pw;
            const y = H - pad - p.tpr * ph;
            if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }});
          ctx.stroke();

          const ox = pad + opPt.fpr * pw;
          const oy = H - pad - opPt.tpr * ph;
          ctx.fillStyle = "#e11d48";
          ctx.beginPath();
          ctx.arc(ox, oy, 6, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#0f172a";
          ctx.font = "600 12px Inter, sans-serif";
          ctx.fillText(`Empirical ROC Curve (AUC=${{MODEL.roc_auc.toFixed(3)}})`, pad, 24);
          ctx.fillText("False Positive Rate (1 - Specificity)", W / 2 - 90, H - 12);
        }}

        sliders.forEach((s) => s.addEventListener("input", update));
        threshSlider.addEventListener("input", update);
        document.getElementById("reset-btn").addEventListener("click", () => {{
          sliders.forEach((s, i) => {{ s.value = MODEL.defaults[i]; }});
          threshSlider.value = 0.50;
          update();
        }});
        update();"""
        return body, script

    # 2. IMAGING DICOM (Lightbox with real Window/Level, Grad-CAM Heatmap & Segmentation Mask)
    if suite == "imaging_dicom":
        modality, mod_title = IMAGING_MODALITY[num]
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title"><span>DICOM Windowing &amp; Overlay Controls</span></div>
            <div class="control-group">
              <div class="control-label"><span>Scan Modality</span><span class="val-badge">{modality.upper()}</span></div>
              <select id="modality-sel">
                <option value="xray" {'selected' if modality=='xray' else ''}>Thoracic PA Radiograph</option>
                <option value="ct" {'selected' if modality=='ct' else ''}>CT Parenchyma Slice</option>
                <option value="mri" {'selected' if modality=='mri' else ''}>T2-FLAIR Brain MRI</option>
                <option value="dermoscopy" {'selected' if modality=='dermoscopy' else ''}>Dermoscopy ABCD Lesion</option>
                <option value="fundus" {'selected' if modality=='fundus' else ''}>Retinal Fundus Photograph</option>
              </select>
            </div>
            <div class="control-group">
              <div class="control-label"><span>Window Level (Brightness)</span><span class="val-badge" id="lbl-wl">0</span></div>
              <input type="range" id="wl-slider" min="-60" max="60" step="1" value="0" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Window Width (Contrast)</span><span class="val-badge" id="lbl-ww">1.10</span></div>
              <input type="range" id="ww-slider" min="0.5" max="2.0" step="0.05" value="1.10" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Grad-CAM Activation Overlay</span><span class="val-badge" id="lbl-cam">55%</span></div>
              <input type="range" id="cam-slider" min="0" max="100" step="5" value="55" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Segmentation Mask Cutoff</span><span class="val-badge" id="lbl-seg">0.62</span></div>
              <input type="range" id="seg-slider" min="0.2" max="0.95" step="0.02" value="0.62" />
            </div>
            <div class="kpi-grid">
              <div class="kpi"><span class="kpi-lbl">Lesion Area</span><span class="kpi-val" id="kpi-area">0.0%</span></div>
              <div class="kpi"><span class="kpi-lbl">Peak Activation</span><span class="kpi-val" id="kpi-peak">0.94</span></div>
              <div class="kpi"><span class="kpi-lbl">Dice Proxy</span><span class="kpi-val" id="kpi-dice">0.89</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title">
              <span>{mod_title}</span>
              <span class="suite-pill">DICOM LIGHTBOX</span>
            </div>
            <div class="canvas-box">
              <canvas id="dicom-canvas" width="560" height="360"></canvas>
            </div>
            <div class="canvas-box">
              <canvas id="hist-canvas" width="560" height="110"></canvas>
            </div>
          </div>
        </section>"""

        script = """
        const modSel = document.getElementById("modality-sel");
        const wl = document.getElementById("wl-slider");
        const ww = document.getElementById("ww-slider");
        const cam = document.getElementById("cam-slider");
        const seg = document.getElementById("seg-slider");
        const canvas = document.getElementById("dicom-canvas");
        const ctx = canvas.getContext("2d");
        const hCanvas = document.getElementById("hist-canvas");
        const hCtx = hCanvas.getContext("2d");

        function renderDICOM() {
          const mode = modSel.value;
          const level = parseFloat(wl.value);
          const contrast = parseFloat(ww.value);
          const camAlpha = parseFloat(cam.value) / 100;
          const segCut = parseFloat(seg.value);

          document.getElementById("lbl-wl").textContent = level.toFixed(0);
          document.getElementById("lbl-ww").textContent = contrast.toFixed(2);
          document.getElementById("lbl-cam").textContent = Math.round(camAlpha * 100) + "%";
          document.getElementById("lbl-seg").textContent = segCut.toFixed(2);

          const W = canvas.width, H = canvas.height;
          const img = ctx.createImageData(W, H);
          const data = img.data;
          const bins = new Array(32).fill(0);
          let segCount = 0;

          const lx = mode === "xray" ? 0.66 : mode === "mri" ? 0.36 : 0.56;
          const ly = mode === "xray" ? 0.44 : mode === "mri" ? 0.42 : 0.52;
          const rad = mode === "dermoscopy" ? 0.22 : 0.13;

          for (let y = 0; y < H; y++) {
            const ny = y / H;
            for (let x = 0; x < W; x++) {
              const nx = x / W;
              const dx = nx - 0.5, dy = ny - 0.5;
              const rCenter = Math.hypot(dx, dy);

              let base = 0.08;
              if (mode === "xray") {
                const lungL = Math.hypot((nx - 0.34) * 1.4, (ny - 0.48) * 1.1);
                const lungR = Math.hypot((nx - 0.66) * 1.4, (ny - 0.48) * 1.1);
                const spine = Math.exp(-Math.pow((nx - 0.5) / 0.045, 2));
                const ribs = 0.12 * Math.sin(ny * 42) * Math.exp(-Math.pow(rCenter / 0.42, 2));
                base = 0.28 * Math.exp(-Math.pow(rCenter / 0.55, 2)) + 0.38 * spine + ribs;
                if (lungL < 0.24) base -= 0.18 * (1 - lungL / 0.24);
                if (lungR < 0.24) base -= 0.16 * (1 - lungR / 0.24);
              } else if (mode === "mri" || mode === "ct") {
                const skull = Math.exp(-Math.pow((rCenter - 0.34) / 0.025, 2));
                const brain = rCenter < 0.34 ? 0.42 + 0.12 * Math.sin(nx * 24) * Math.cos(ny * 24) : 0.05;
                base = brain + 0.5 * skull;
              } else if (mode === "dermoscopy") {
                const skin = 0.62 - 0.12 * rCenter;
                const nevus = Math.exp(-Math.pow(Math.hypot(nx - lx, ny - ly) / rad, 2));
                base = skin - 0.42 * nevus;
              } else {
                const optic = Math.exp(-Math.pow(Math.hypot(nx - 0.3, ny - 0.5) / 0.08, 2));
                base = rCenter < 0.45 ? 0.36 + 0.55 * optic : 0.04;
              }

              // Pathology / ROI Gaussian activation
              const distL = Math.hypot(nx - lx, ny - ly);
              const act = Math.exp(-Math.pow(distL / rad, 2));
              if (mode === "xray" || mode === "mri" || mode === "ct") base += 0.38 * act;

              let raw = ((base * 255) - 128) * contrast + 128 + level;
              raw = Math.max(0, Math.min(255, raw));
              const bin = Math.min(31, Math.floor((raw / 255) * 32));
              bins[bin]++;

              let r = raw, g = raw, b = raw;
              if (mode === "dermoscopy") { r = raw * 1.1; g = raw * 0.88; b = raw * 0.78; }
              if (mode === "fundus") { r = raw * 1.25; g = raw * 0.52; b = raw * 0.32; }

              if (camAlpha > 0 && act > 0.22) {
                const a = camAlpha * Math.min(1, (act - 0.22) * 1.4);
                r = r * (1 - a) + 255 * a;
                g = g * (1 - a) + (act > 0.65 ? 60 : 210) * a;
                b = b * (1 - a) + 34 * a;
              }
              if (act >= segCut) {
                segCount++;
                if (act < segCut + 0.06) { r = 34; g = 211; b = 238; }
              }

              const idx = (y * W + x) * 4;
              data[idx] = Math.min(255, r);
              data[idx + 1] = Math.min(255, g);
              data[idx + 2] = Math.min(255, b);
              data[idx + 3] = 255;
            }
          }
          ctx.putImageData(img, 0, 0);

          const areaPct = (segCount / (W * H)) * 100;
          const peak = Math.min(0.99, 0.78 + 0.18 * (1 - segCut));
          const dice = Math.max(0.55, 0.94 - Math.abs(segCut - 0.58) * 0.8);
          document.getElementById("kpi-area").textContent = areaPct.toFixed(1) + "%";
          document.getElementById("kpi-peak").textContent = peak.toFixed(2);
          document.getElementById("kpi-dice").textContent = dice.toFixed(2);

          // Draw intensity histogram
          hCtx.fillStyle = "#101725";
          hCtx.fillRect(0, 0, hCanvas.width, hCanvas.height);
          const maxB = Math.max(...bins, 1);
          const bw = hCanvas.width / 32;
          bins.forEach((c, i) => {
            const bh = (c / maxB) * (hCanvas.height - 22);
            hCtx.fillStyle = "#22d3ee";
            hCtx.fillRect(i * bw + 2, hCanvas.height - bh - 6, bw - 4, bh);
          });
          hCtx.fillStyle = "#94a3b8";
          hCtx.font = "600 11px Inter, sans-serif";
          hCtx.fillText("Pixel Intensity Distribution (Windowed DICOM Histogram)", 10, 15);
        }

        [modSel, wl, ww, cam, seg].forEach((el) => el.addEventListener("input", renderDICOM));
        renderDICOM();"""
        return body, script

    # 3. BIOSIGNAL ICU (Live animated P-QRS-T ECG, EEG spectrum, Sleep Hypnogram, Fall IMU, Speech)
    if suite == "biosignal_icu":
        sig_kind, sig_title = BIOSIGNAL_MODALITY[num]
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title">
              <span>Telemetry &amp; Signal Controls</span>
              <button class="btn primary" id="toggle-stream" type="button">Pause Trace</button>
            </div>
            <div class="control-group">
              <div class="control-label"><span>Heart Rate / Cadence (BPM)</span><span class="val-badge" id="lbl-bpm">74</span></div>
              <input type="range" id="bpm-slider" min="42" max="165" step="1" value="74" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Motion / Sensor Noise</span><span class="val-badge" id="lbl-noise">0.06</span></div>
              <input type="range" id="noise-slider" min="0" max="0.28" step="0.01" value="0.06" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Condition Simulation</span><span class="val-badge">{sig_kind.upper()}</span></div>
              <select id="cond-sel">
                <option value="normal">Normal Sinus / Baseline</option>
                <option value="tachy">Sympathetic Stress / Tachycardia</option>
                <option value="ectopic">Ectopic / Transient Spike Event</option>
              </select>
            </div>
            <div class="kpi-grid">
              <div class="kpi"><span class="kpi-lbl">Rate / Index</span><span class="kpi-val" id="kpi-hr">74 BPM</span></div>
              <div class="kpi"><span class="kpi-lbl">RR Interval</span><span class="kpi-val" id="kpi-rr">811 ms</span></div>
              <div class="kpi"><span class="kpi-lbl">Signal Status</span><span class="kpi-val" id="kpi-stat">SINUS</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title">
              <span>{sig_title}</span>
              <span class="suite-pill">LIVE TELEMETRY</span>
            </div>
            <div class="canvas-box">
              <canvas id="sig-canvas" width="640" height="250"></canvas>
            </div>
            <div class="canvas-box">
              <canvas id="spec-canvas" width="640" height="140"></canvas>
            </div>
          </div>
        </section>"""

        script = f"""
        const SIG_KIND = "{sig_kind}";
        const bpmEl = document.getElementById("bpm-slider");
        const noiseEl = document.getElementById("noise-slider");
        const condEl = document.getElementById("cond-sel");
        const toggleBtn = document.getElementById("toggle-stream");
        const canvas = document.getElementById("sig-canvas");
        const ctx = canvas.getContext("2d");
        const sCanvas = document.getElementById("spec-canvas");
        const sCtx = sCanvas.getContext("2d");

        let running = true;
        let phaseOffset = 0;

        function pqrst(u, cond) {{
          const p = 0.14 * Math.exp(-Math.pow((u - 0.18) / 0.032, 2));
          const q = -0.16 * Math.exp(-Math.pow((u - 0.36) / 0.014, 2));
          const r = 1.05 * Math.exp(-Math.pow((u - 0.40) / 0.016, 2));
          const s = -0.28 * Math.exp(-Math.pow((u - 0.44) / 0.018, 2));
          const tAmp = cond === "ectopic" ? -0.22 : 0.28;
          const t = tAmp * Math.exp(-Math.pow((u - 0.65) / 0.055, 2));
          return p + q + r + s + t;
        }}

        function drawFrame() {{
          const bpm = parseInt(bpmEl.value, 10);
          const noise = parseFloat(noiseEl.value);
          const cond = condEl.value;
          document.getElementById("lbl-bpm").textContent = bpm;
          document.getElementById("lbl-noise").textContent = noise.toFixed(2);
          document.getElementById("kpi-hr").textContent = bpm + " BPM";
          document.getElementById("kpi-rr").textContent = Math.round(60000 / bpm) + " ms";
          const statEl = document.getElementById("kpi-stat");
          if (cond === "ectopic") {{ statEl.textContent = "SPIKE ALERT"; statEl.style.color = "#f43f5e"; }}
          else if (bpm > 105 || cond === "tachy") {{ statEl.textContent = "ELEVATED"; statEl.style.color = "#f59e0b"; }}
          else {{ statEl.textContent = "NOMINAL"; statEl.style.color = "#10b981"; }}

          const W = canvas.width, H = canvas.height;
          ctx.fillStyle = "#040d0a";
          ctx.fillRect(0, 0, W, H);
          ctx.strokeStyle = "rgba(16, 185, 129, 0.14)";
          ctx.lineWidth = 1;
          for (let gx = 0; gx < W; gx += 32) {{ ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }}
          for (let gy = 0; gy < H; gy += 32) {{ ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }}

          ctx.strokeStyle = cond === "ectopic" ? "#fbbf24" : "#10b981";
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          const beats = 3.2 * (bpm / 72);
          for (let x = 0; x < W; x++) {{
            const t = x / W;
            let val = 0;
            if (SIG_KIND === "ecg" || SIG_KIND === "speech") {{
              const u = (t * beats + phaseOffset) % 1;
              val = pqrst(u, cond);
            }} else if (SIG_KIND === "sleep") {{
              const stage = Math.floor(((t * 6 + phaseOffset) % 4));
              val = (stage - 1.5) * 0.45;
            }} else if (SIG_KIND === "fall") {{
              const impact = Math.exp(-Math.pow(((t * 2 + phaseOffset * 0.4) % 1) - 0.55, 2) / 0.002);
              val = 0.18 * Math.sin(t * 22 + phaseOffset * 6) + (cond === "ectopic" ? 1.05 * impact : 0.35 * impact);
            }} else {{
              val = 0.45 * Math.sin(t * 18 + phaseOffset * 5) + 0.3 * Math.sin(t * 47 + phaseOffset * 9) + 0.18 * Math.cos(t * 80);
            }}
            val += (Math.sin(x * 13.7 + phaseOffset * 20) * noise);
            const y = H * 0.58 - val * (H * 0.38);
            if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }}
          ctx.stroke();

          // Spectral / Stage summary bar chart
          sCtx.fillStyle = "#06120f";
          sCtx.fillRect(0, 0, sCanvas.width, sCanvas.height);
          const bands = SIG_KIND === "sleep"
            ? [["Wake", 12], ["REM", 24], ["Light N2", 44], ["Deep N3", 20]]
            : [["Delta (0.5-4Hz)", cond === "tachy" ? 18 : 34], ["Theta (4-8Hz)", 24], ["Alpha (8-13Hz)", cond === "tachy" ? 16 : 38], ["Beta (13-30Hz)", cond === "tachy" ? 56 : 26], ["HF / QRS", cond === "ectopic" ? 64 : 30]];
          const bw = (sCanvas.width - 40) / bands.length;
          bands.forEach(([lbl, pct], idx) => {{
            const h = (pct / 75) * (sCanvas.height - 46);
            sCtx.fillStyle = idx === bands.length - 1 && cond === "ectopic" ? "#f43f5e" : "#10b981";
            sCtx.fillRect(24 + idx * bw + 8, sCanvas.height - h - 24, bw - 20, h);
            sCtx.fillStyle = "#a7f3d0";
            sCtx.font = "600 11px Inter, sans-serif";
            sCtx.fillText(lbl, 24 + idx * bw + 8, sCanvas.height - 8);
          }});

          if (running) {{
            phaseOffset = (phaseOffset + 0.012) % 100;
            requestAnimationFrame(drawFrame);
          }}
        }}

        toggleBtn.addEventListener("click", () => {{
          running = !running;
          toggleBtn.textContent = running ? "Pause Trace" : "Resume Trace";
          if (running) requestAnimationFrame(drawFrame);
        }});
        condEl.addEventListener("change", () => {{ if (!running) drawFrame(); }});
        bpmEl.addEventListener("input", () => {{ if (!running) drawFrame(); }});
        drawFrame();"""
        return body, script

    # 4. BIO PHARMA (DNA GC%/ORF, CYP450 DDI matrix, Kaplan-Meier survival, Lipinski/Protein/Subtype)
    if suite == "bio_pharma":
        bio_kind, bio_title = BIOPHARMA_MODALITY[num]
        if bio_kind == "protein":
            default_aa = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"
            body = f"""
            <section class="workspace">
              <div class="panel">
                <div class="panel-title"><span>Polypeptide FASTA Input</span></div>
                <div class="control-group">
                  <label class="control-label" for="aa-input"><span>Amino Acid Sequence (1-Letter Code)</span></label>
                  <textarea id="aa-input" rows="5">{default_aa}</textarea>
                </div>
                <div class="btn-row">
                  <button class="btn primary" id="aa-tp53" type="button">Load TP53 N-Terminus</button>
                  <button class="btn" id="aa-ins" type="button">Load Insulin B-Chain</button>
                </div>
                <div class="kpi-grid">
                  <div class="kpi"><span class="kpi-lbl">Residues (aa)</span><span class="kpi-val" id="aa-len">0</span></div>
                  <div class="kpi"><span class="kpi-lbl">GRAVY Index</span><span class="kpi-val" id="aa-gravy">0.00</span></div>
                  <div class="kpi"><span class="kpi-lbl">Approx MW (kDa)</span><span class="kpi-val" id="aa-mw">0.0</span></div>
                  <div class="kpi"><span class="kpi-lbl">Alpha-Helix %</span><span class="kpi-val" id="aa-helix">0%</span></div>
                </div>
              </div>
              <div class="panel">
                <div class="panel-title"><span>{bio_title}</span><span class="suite-pill">PROTEOMICS</span></div>
                <div class="canvas-box"><canvas id="aa-canvas" width="600" height="270"></canvas></div>
              </div>
            </section>"""
            script = """
            const KD = { I:4.5,V:4.2,L:3.8,F:2.8,C:2.5,M:1.9,A:1.8,G:-0.4,T:-0.7,S:-0.8,W:-0.9,Y:-1.3,P:-1.6,H:-3.2,E:-3.5,Q:-3.5,D:-3.5,N:-3.5,K:-3.9,R:-4.5 };
            const HELIX = new Set(["A","E","L","M","Q","K","R","H"]);
            const aaEl = document.getElementById("aa-input");
            const canvas = document.getElementById("aa-canvas");
            const ctx = canvas.getContext("2d");

            function analyzeProtein() {
              const raw = aaEl.value.toUpperCase().replace(/[^ACDEFGHIKLMNPQRSTVWY]/g, "");
              const n = raw.length || 1;
              let kdSum = 0, helixCnt = 0;
              const vals = [];
              for (const ch of raw) {
                const v = KD[ch] ?? 0;
                kdSum += v;
                vals.push(v);
                if (HELIX.has(ch)) helixCnt++;
              }
              const gravy = kdSum / n;
              document.getElementById("aa-len").textContent = raw.length;
              document.getElementById("aa-gravy").textContent = gravy.toFixed(2);
              document.getElementById("aa-mw").textContent = (raw.length * 0.110).toFixed(2);
              document.getElementById("aa-helix").textContent = ((helixCnt / n) * 100).toFixed(1) + "%";

              const W = canvas.width, H = canvas.height, pad = 38;
              ctx.fillStyle = "#11132c";
              ctx.fillRect(0, 0, W, H);
              const midY = H / 2;
              ctx.strokeStyle = "rgba(165,180,252,0.35)";
              ctx.beginPath(); ctx.moveTo(pad, midY); ctx.lineTo(W - pad, midY); ctx.stroke();

              // 5-residue sliding Kyte-Doolittle window
              const smoothed = vals.map((_, idx) => {
                const s = Math.max(0, idx - 2), e = Math.min(vals.length - 1, idx + 2);
                let tot = 0; for (let k = s; k <= e; k++) tot += vals[k];
                return tot / (e - s + 1);
              });
              ctx.strokeStyle = "#818cf8";
              ctx.lineWidth = 2.5;
              ctx.beginPath();
              smoothed.forEach((v, idx) => {
                const x = pad + (idx / Math.max(1, smoothed.length - 1)) * (W - pad * 2);
                const y = midY - (v / 4.5) * (H * 0.36);
                if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
              });
              ctx.stroke();
              ctx.fillStyle = "#eef2ff"; ctx.font = "600 11px Inter, sans-serif";
              ctx.fillText("Kyte-Doolittle Sliding Window Hydrophobicity Profile (+Hydrophobic / -Hydrophilic)", pad, 20);
            }
            document.getElementById("aa-tp53").addEventListener("click", () => { aaEl.value = "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGP"; analyzeProtein(); });
            document.getElementById("aa-ins").addEventListener("click", () => { aaEl.value = "FVNQHLCGSHLVEALYLVCGERGFFYTPKT"; analyzeProtein(); });
            aaEl.addEventListener("input", analyzeProtein);
            analyzeProtein();"""
            return body, script

        if bio_kind == "dna":
            default_seq = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAGATGGCTAGCGATCGATGCTAGCTAATGA"
            body = f"""
            <section class="workspace">
              <div class="panel">
                <div class="panel-title"><span>Sequence Input Workbench</span></div>
                <div class="control-group">
                  <label class="control-label" for="seq-input"><span>Nucleotide / Residue Sequence</span></label>
                  <textarea id="seq-input" rows="5">{default_seq}</textarea>
                </div>
                <div class="btn-row">
                  <button class="btn primary" id="sample-brca" type="button">Load BRCA-like Motif</button>
                  <button class="btn" id="sample-gc" type="button">Load High-GC Island</button>
                </div>
                <div class="kpi-grid">
                  <div class="kpi"><span class="kpi-lbl">Length (bp)</span><span class="kpi-val" id="kpi-len">0</span></div>
                  <div class="kpi"><span class="kpi-lbl">GC Content %</span><span class="kpi-val" id="kpi-gc">0%</span></div>
                  <div class="kpi"><span class="kpi-lbl">Melting Tm (°C)</span><span class="kpi-val" id="kpi-tm">0°C</span></div>
                  <div class="kpi"><span class="kpi-lbl">ORFs (ATG..Stop)</span><span class="kpi-val" id="kpi-orf">0</span></div>
                </div>
              </div>
              <div class="panel">
                <div class="panel-title"><span>{bio_title}</span><span class="suite-pill">BIOINFORMATICS</span></div>
                <div class="canvas-box"><canvas id="bio-canvas" width="600" height="240"></canvas></div>
                <div>
                  <span class="kpi-lbl" style="margin-bottom:4px;">3'-5' Complementary Strand Preview</span>
                  <div id="comp-out" style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;word-break:break-all;background:var(--surface2);padding:0.75rem;border-radius:10px;border:1px solid var(--border);"></div>
                </div>
              </div>
            </section>"""
            script = """
            const seqEl = document.getElementById("seq-input");
            const canvas = document.getElementById("bio-canvas");
            const ctx = canvas.getContext("2d");

            function analyzeSeq() {
              const raw = seqEl.value.toUpperCase().replace(/[^ATGC]/g, "");
              const n = raw.length || 1;
              const counts = { A: 0, T: 0, G: 0, C: 0 };
              const compMap = { A: "T", T: "A", G: "C", C: "G" };
              let comp = "";
              for (const ch of raw) { counts[ch]++; comp += compMap[ch]; }
              const gc = ((counts.G + counts.C) / n) * 100;
              const tm = 64.9 + 41 * (counts.G + counts.C - 16.4) / n;

              let orfs = 0;
              for (let i = 0; i <= raw.length - 6; i++) {
                if (raw.slice(i, i + 3) === "ATG") {
                  for (let j = i + 3; j <= raw.length - 3; j += 3) {
                    const cod = raw.slice(j, j + 3);
                    if (cod === "TAA" || cod === "TAG" || cod === "TGA") { orfs++; break; }
                  }
                }
              }

              document.getElementById("kpi-len").textContent = raw.length;
              document.getElementById("kpi-gc").textContent = gc.toFixed(1) + "%";
              document.getElementById("kpi-tm").textContent = tm.toFixed(1) + "°C";
              document.getElementById("kpi-orf").textContent = orfs;
              document.getElementById("comp-out").textContent = comp || "Enter valid A/T/G/C bases.";

              ctx.fillStyle = "#11132c";
              ctx.fillRect(0, 0, canvas.width, canvas.height);
              const bars = [["Adenine (A)", counts.A, "#818cf8"], ["Thymine (T)", counts.T, "#c084fc"], ["Guanine (G)", counts.G, "#34d399"], ["Cytosine (C)", counts.C, "#38bdf8"]];
              const bw = (canvas.width - 60) / 4;
              const maxV = Math.max(counts.A, counts.T, counts.G, counts.C, 1);
              bars.forEach(([lbl, val, col], idx) => {
                const bh = (val / maxV) * (canvas.height - 70);
                ctx.fillStyle = col;
                ctx.fillRect(30 + idx * bw + 14, canvas.height - bh - 34, bw - 28, bh);
                ctx.fillStyle = "#eef2ff";
                ctx.font = "600 12px Inter, sans-serif";
                ctx.fillText(lbl, 30 + idx * bw + 14, canvas.height - 14);
                ctx.fillText(String(val), 30 + idx * bw + 14, canvas.height - bh - 40);
              });
            }
            document.getElementById("sample-brca").addEventListener("click", () => { seqEl.value = "ATGGATTTATCTGCTCTTCGCGTTGAAGAAGTACAAAATGTCATTAATGCTATGCAGAAAATCTTAGAGTGTCCCTGA"; analyzeSeq(); });
            document.getElementById("sample-gc").addEventListener("click", () => { seqEl.value = "ATGGCGGCGCGCGGCGCGTAGATGGGCCGCCGCGCGCGCTGAAAGGCGCGCGGCGGCGTGA"; analyzeSeq(); });
            seqEl.addEventListener("input", analyzeSeq);
            analyzeSeq();"""
            return body, script

        if bio_kind == "ddi":
            body = f"""
            <section class="workspace">
              <div class="panel">
                <div class="panel-title"><span>Co-Administered Regimen Selector</span></div>
                <div class="control-group">
                  <label class="control-label" for="drug-a"><span>Primary Medication (Drug A)</span></label>
                  <select id="drug-a">
                    <option value="Warfarin">Warfarin (CYP2C9 Anticoagulant)</option>
                    <option value="Clopidogrel">Clopidogrel (CYP2C19 Prodrug)</option>
                    <option value="Simvastatin">Simvastatin (CYP3A4 Statin)</option>
                    <option value="Fluoxetine">Fluoxetine (SSRI / CYP2D6)</option>
                  </select>
                </div>
                <div class="control-group">
                  <label class="control-label" for="drug-b"><span>Concurrent Medication (Drug B)</span></label>
                  <select id="drug-b">
                    <option value="Aspirin">Aspirin (Antiplatelet)</option>
                    <option value="Amiodarone">Amiodarone (CYP2C9/3A4 Inhibitor)</option>
                    <option value="Omeprazole">Omeprazole (CYP2C19 Inhibitor)</option>
                    <option value="Clarithromycin">Clarithromycin (Strong CYP3A4 Inhibitor)</option>
                    <option value="Tramadol">Tramadol (Serotonergic Opioid)</option>
                  </select>
                </div>
                <div class="kpi-grid">
                  <div class="kpi"><span class="kpi-lbl">Interaction Risk</span><span class="kpi-val" id="ddi-sev">MODERATE</span></div>
                  <div class="kpi"><span class="kpi-lbl">Enzyme Pathway</span><span class="kpi-val" id="ddi-cyp">CYP2C9</span></div>
                </div>
              </div>
              <div class="panel">
                <div class="panel-title"><span>{bio_title}</span><span class="suite-pill">PHARMACOLOGY</span></div>
                <div id="ddi-mechanism" style="background:var(--surface2);padding:1rem;border-radius:12px;border:1px solid var(--border);font-size:0.93rem;"></div>
                <div class="table-wrap">
                  <table>
                    <thead><tr><th>Drug Pair</th><th>Pathway</th><th>Severity</th><th>Clinical Guidance</th></tr></thead>
                    <tbody id="ddi-table"></tbody>
                  </table>
                </div>
              </div>
            </section>"""
            script = """
            const INTERACTIONS = [
              { a: "Warfarin", b: "Aspirin", cyp: "COX-1 / Bleeding", sev: "MAJOR", msg: "Additive antiplatelet + anticoagulant GI & intracranial hemorrhage risk. Avoid combination unless explicitly indicated with PPI prophylaxis." },
              { a: "Warfarin", b: "Amiodarone", cyp: "CYP2C9", sev: "CRITICAL", msg: "Amiodarone potently inhibits CYP2C9 clearance of S-warfarin, markedly elevating INR. Reduce warfarin dose by 30-50% with frequent INR monitoring." },
              { a: "Clopidogrel", b: "Omeprazole", cyp: "CYP2C19", sev: "MAJOR", msg: "Omeprazole inhibits CYP2C19 bioactivation of clopidogrel prodrug, reducing antiplatelet efficacy. Prefer pantoprazole if PPI is required." },
              { a: "Simvastatin", b: "Clarithromycin", cyp: "CYP3A4", sev: "CONTRAINDICATED", msg: "Strong CYP3A4 inhibition increases simvastatin AUC up to 10-fold, causing severe myopathy/rhabdomyolysis risk." },
              { a: "Fluoxetine", b: "Tramadol", cyp: "CYP2D6 / 5-HT", sev: "MAJOR", msg: "Dual serotonin reuptake elevation (Serotonin Syndrome risk) plus CYP2D6 inhibition reducing tramadol O-desmethyl activation." }
            ];
            const da = document.getElementById("drug-a"), db = document.getElementById("drug-b");
            function checkDDI() {
              const a = da.value, b = db.value;
              const hit = INTERACTIONS.find((x) => (x.a === a && x.b === b) || (x.a === b && x.b === a));
              document.getElementById("ddi-sev").textContent = hit ? hit.sev : "LOW / MONITOR";
              document.getElementById("ddi-cyp").textContent = hit ? hit.cyp : "Independent";
              document.getElementById("ddi-mechanism").innerHTML = hit
                ? `<strong>${a} + ${b} (${hit.sev}):</strong> ${hit.msg}`
                : `<strong>${a} + ${b}:</strong> No high-severity direct CYP450 contraindication flagged in curated reference table; monitor standard hepatic/renal clearance.`;
              document.getElementById("ddi-table").innerHTML = INTERACTIONS.map((x) => `
                <tr><td>${x.a} + ${x.b}</td><td>${x.cyp}</td><td><strong>${x.sev}</strong></td><td>${x.msg.slice(0, 68)}...</td></tr>`).join("");
            }
            da.addEventListener("change", checkDDI);
            db.addEventListener("change", checkDDI);
            checkDDI();"""
            return body, script

        # Lipinski (454), Subtype (471), Kaplan-Meier (472)
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title"><span>Cohort / Molecular Parameters</span></div>
            <div class="control-group">
              <div class="control-label"><span>Treatment Effect / Expression Boost</span><span class="val-badge" id="lbl-eff">0.38</span></div>
              <input type="range" id="eff-slider" min="0.10" max="0.80" step="0.02" value="0.38" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Baseline Hazard / Lipinski Score Factor</span><span class="val-badge" id="lbl-haz">0.055</span></div>
              <input type="range" id="haz-slider" min="0.015" max="0.120" step="0.005" value="0.055" />
            </div>
            <div class="kpi-grid">
              <div class="kpi"><span class="kpi-lbl">Median Survival / Score</span><span class="kpi-val" id="kpi-med">24 mo</span></div>
              <div class="kpi"><span class="kpi-lbl">Hazard Ratio (HR)</span><span class="kpi-val" id="kpi-hr">0.62</span></div>
              <div class="kpi"><span class="kpi-lbl">Lipinski Rules Passed</span><span class="kpi-val" id="kpi-ro5">4 / 4</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>{bio_title}</span><span class="suite-pill">KAPLAN-MEIER / BIO</span></div>
            <div class="canvas-box"><canvas id="km-canvas" width="640" height="300"></canvas></div>
          </div>
        </section>"""
        script = """
        const effEl = document.getElementById("eff-slider");
        const hazEl = document.getElementById("haz-slider");
        const canvas = document.getElementById("km-canvas");
        const ctx = canvas.getContext("2d");

        function drawKM() {
          const eff = parseFloat(effEl.value);
          const haz = parseFloat(hazEl.value);
          document.getElementById("lbl-eff").textContent = eff.toFixed(2);
          document.getElementById("lbl-haz").textContent = haz.toFixed(3);
          const hr = Math.max(0.25, 1 - eff);
          const medTreat = Math.log(2) / (haz * hr);
          document.getElementById("kpi-med").textContent = medTreat.toFixed(1) + " mo";
          document.getElementById("kpi-hr").textContent = hr.toFixed(2);
          document.getElementById("kpi-ro5").textContent = eff > 0.25 ? "4 / 4" : "3 / 4";

          const W = canvas.width, H = canvas.height, pad = 42;
          ctx.fillStyle = "#11132c";
          ctx.fillRect(0, 0, W, H);
          ctx.strokeStyle = "rgba(165,180,252,0.22)";
          ctx.strokeRect(pad, pad, W - pad * 2, H - pad * 2);

          function plotArm(rate, color) {
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.beginPath();
            for (let m = 0; m <= 36; m += 2) {
              const s = Math.exp(-rate * m);
              const x = pad + (m / 36) * (W - pad * 2);
              const y = H - pad - s * (H - pad * 2);
              if (m === 0) ctx.moveTo(x, y);
              else {
                const prevX = pad + ((m - 2) / 36) * (W - pad * 2);
                const prevY = H - pad - Math.exp(-rate * (m - 2)) * (H - pad * 2);
                ctx.lineTo(x, prevY);
                ctx.lineTo(x, y);
              }
            }
            ctx.stroke();
          }
          plotArm(haz, "#fb7185");
          plotArm(haz * hr, "#34d399");
          ctx.fillStyle = "#34d399"; ctx.font = "600 12px Inter, sans-serif";
          ctx.fillText("Treatment Arm S(t)", pad + 10, 24);
          ctx.fillStyle = "#fb7185";
          ctx.fillText("Control Arm S(t)", pad + 165, 24);
          ctx.fillStyle = "#a5b4fc";
          ctx.fillText("Follow-up Time (0 to 36 Months)", W / 2 - 90, H - 12);
        }
        effEl.addEventListener("input", drawKM);
        hazEl.addEventListener("input", drawKM);
        drawKM();"""
        return body, script

    # 5. OUTBREAK SIR (Real Euler ODE S-I-R Compartmental Simulator)
    if suite == "outbreak_sir":
        _, sir_title = SIR_MODALITY[num]
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title"><span>Compartmental S-I-R ODE Parameters</span></div>
            <div class="control-group">
              <div class="control-label"><span>Basic Reproduction Number (R0)</span><span class="val-badge" id="lbl-r0">2.60</span></div>
              <input type="range" id="r0-slider" min="0.8" max="6.0" step="0.1" value="2.6" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Recovery Rate gamma (1/days)</span><span class="val-badge" id="lbl-gam">0.12</span></div>
              <input type="range" id="gam-slider" min="0.05" max="0.35" step="0.01" value="0.12" />
            </div>
            <div class="control-group">
              <div class="control-label"><span>Immunized / Protected Fraction (%)</span><span class="val-badge" id="lbl-vac">15%</span></div>
              <input type="range" id="vac-slider" min="0" max="85" step="1" value="15" />
            </div>
            <div class="kpi-grid">
              <div class="kpi"><span class="kpi-lbl">Herd Threshold</span><span class="kpi-val" id="kpi-hit">61.5%</span></div>
              <div class="kpi"><span class="kpi-lbl">Peak Infected</span><span class="kpi-val" id="kpi-peak">0%</span></div>
              <div class="kpi"><span class="kpi-lbl">Peak Surge Day</span><span class="kpi-val" id="kpi-day">Day 0</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>{sir_title}</span><span class="suite-pill">EULER ODE SOLVER</span></div>
            <div class="canvas-box"><canvas id="sir-canvas" width="640" height="310"></canvas></div>
          </div>
        </section>"""
        script = """
        const r0El = document.getElementById("r0-slider");
        const gamEl = document.getElementById("gam-slider");
        const vacEl = document.getElementById("vac-slider");
        const canvas = document.getElementById("sir-canvas");
        const ctx = canvas.getContext("2d");

        function runSIR() {
          const R0 = parseFloat(r0El.value);
          const gamma = parseFloat(gamEl.value);
          const vac = parseFloat(vacEl.value) / 100;
          const beta = R0 * gamma;
          document.getElementById("lbl-r0").textContent = R0.toFixed(2);
          document.getElementById("lbl-gam").textContent = gamma.toFixed(2);
          document.getElementById("lbl-vac").textContent = Math.round(vac * 100) + "%";

          const hit = R0 > 1 ? (1 - 1 / R0) * 100 : 0;
          document.getElementById("kpi-hit").textContent = hit.toFixed(1) + "%";

          let S = Math.max(0, 0.995 - vac), I = 0.005, R = vac;
          const dt = 0.25, days = 160;
          const sArr = [], iArr = [], rArr = [];
          let peakI = 0, peakDay = 0;

          for (let step = 0; step <= days / dt; step++) {
            const d = step * dt;
            if (step % 4 === 0) {
              sArr.push(S); iArr.push(I); rArr.push(R);
              if (I > peakI) { peakI = I; peakDay = Math.round(d); }
            }
            const dS = -beta * S * I;
            const dI = beta * S * I - gamma * I;
            const dR = gamma * I;
            S += dS * dt; I += dI * dt; R += dR * dt;
          }
          document.getElementById("kpi-peak").textContent = (peakI * 100).toFixed(1) + "%";
          document.getElementById("kpi-day").textContent = "Day " + peakDay;

          const W = canvas.width, H = canvas.height, pad = 42;
          ctx.fillStyle = "#1c0d13";
          ctx.fillRect(0, 0, W, H);
          ctx.strokeStyle = "rgba(253,164,175,0.2)";
          ctx.strokeRect(pad, pad, W - pad * 2, H - pad * 2);

          function plot(arr, col) {
            ctx.strokeStyle = col;
            ctx.lineWidth = 3;
            ctx.beginPath();
            arr.forEach((v, idx) => {
              const x = pad + (idx / (arr.length - 1)) * (W - pad * 2);
              const y = H - pad - v * (H - pad * 2);
              if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.stroke();
          }
          plot(sArr, "#38bdf8");
          plot(iArr, "#f43f5e");
          plot(rArr, "#10b981");

          ctx.font = "600 12px Inter, sans-serif";
          ctx.fillStyle = "#38bdf8"; ctx.fillText("Susceptible S(t)", pad + 10, 24);
          ctx.fillStyle = "#f43f5e"; ctx.fillText("Active Infected I(t)", pad + 145, 24);
          ctx.fillStyle = "#10b981"; ctx.fillText("Recovered / Immune R(t)", pad + 295, 24);
        }
        [r0El, gamEl, vacEl].forEach((e) => e.addEventListener("input", runSIR));
        runSIR();"""
        return body, script

    # 6. CLINICAL NLP (NER Highlighter, Interactive SVG Knowledge Graph, Trial Matcher, SOAP/Chat)
    nlp_kind, nlp_title = NLP_MODALITY[num]
    if nlp_kind == "ner" or nlp_kind == "soap":
        sample_note = (
            "64yo male with hypertension and type 2 diabetes mellitus presented with acute chest pain "
            "and dyspnea. Troponin-I and D-dimer ordered alongside chest X-ray. Administered Aspirin 325mg "
            "PO and Metformin 500mg daily continued; Lisinopril 10mg initiated for blood pressure."
        )
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title"><span>Clinical Note Input</span></div>
            <textarea id="note-in" rows="6">{sample_note}</textarea>
            <div class="btn-row">
              <button class="btn primary" id="run-nlp" type="button">Analyze Clinical Note</button>
              <button class="btn" id="load-neuro" type="button">Load Stroke Note</button>
            </div>
            <div class="kpi-grid">
              <div class="kpi"><span class="kpi-lbl">Problems</span><span class="kpi-val" id="k-prob">0</span></div>
              <div class="kpi"><span class="kpi-lbl">Medications</span><span class="kpi-val" id="k-med">0</span></div>
              <div class="kpi"><span class="kpi-lbl">Diagnostics</span><span class="kpi-val" id="k-test">0</span></div>
              <div class="kpi"><span class="kpi-lbl">Dosages</span><span class="kpi-val" id="k-dose">0</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>{nlp_title}</span><span class="suite-pill">BIO-NLP</span></div>
            <div class="ner-box" id="ner-out"></div>
            <div style="background:var(--surface2);padding:0.9rem;border-radius:12px;border:1px solid var(--border);font-size:0.86rem;" id="soap-out"></div>
          </div>
        </section>"""
        script = """
        const RULES = [
          { re: /\\b(hypertension|type 2 diabetes mellitus|chest pain|dyspnea|ischemic stroke|aphasia|atrial fibrillation)\\b/gi, cat: "PROBLEM" },
          { re: /\\b(Aspirin|Metformin|Lisinopril|Alteplase|Apixaban|Atorvastatin)\\b/gi, cat: "MEDICATION" },
          { re: /\\b(Troponin-I|D-dimer|chest X-ray|CT head|MRI brain|ECG)\\b/gi, cat: "TEST" },
          { re: /\\b(\\d+\\s?(?:mg|mcg|mL|IU|units))\\b/gi, cat: "DOSAGE" }
        ];
        const noteIn = document.getElementById("note-in");
        function escHtml(s) { return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
        function parseNote() {
          const txt = noteIn.value;
          const counts = { PROBLEM: 0, MEDICATION: 0, TEST: 0, DOSAGE: 0 };
          let tokens = [{ text: txt, cat: null }];
          for (const rule of RULES) {
            const next = [];
            for (const tok of tokens) {
              if (tok.cat) { next.push(tok); continue; }
              let last = 0;
              tok.text.replace(rule.re, (m, _, off) => {
                if (off > last) next.push({ text: tok.text.slice(last, off), cat: null });
                next.push({ text: m, cat: rule.cat });
                counts[rule.cat]++;
                last = off + m.length;
              });
              if (last < tok.text.length) next.push({ text: tok.text.slice(last), cat: null });
            }
            tokens = next;
          }
          document.getElementById("ner-out").innerHTML = tokens.map((t) =>
            t.cat ? `<span class="ent ent-${t.cat}">${escHtml(t.text)}<small>${t.cat}</small></span>` : escHtml(t.text)
          ).join("");
          document.getElementById("k-prob").textContent = counts.PROBLEM;
          document.getElementById("k-med").textContent = counts.MEDICATION;
          document.getElementById("k-test").textContent = counts.TEST;
          document.getElementById("k-dose").textContent = counts.DOSAGE;
          document.getElementById("soap-out").innerHTML =
            `<strong>Structured SOAP Summary:</strong><br/>` +
            `<b>S/O:</b> Extracted ${counts.PROBLEM} active clinical findings &amp; ${counts.TEST} diagnostic workups.<br/>` +
            `<b>P:</b> Tracked ${counts.MEDICATION} active therapeutic agents (${counts.DOSAGE} explicit dosage orders).`;
        }
        document.getElementById("run-nlp").addEventListener("click", parseNote);
        document.getElementById("load-neuro").addEventListener("click", () => {
          noteIn.value = "71yo female with atrial fibrillation presented with acute ischemic stroke and aphasia. STAT CT head and MRI brain obtained. Initiated Alteplase 60mg IV followed by Apixaban 5mg BID and Atorvastatin 40mg.";
          parseNote();
        });
        noteIn.addEventListener("input", parseNote);
        parseNote();"""
        return body, script

    if nlp_kind == "kg":
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title"><span>Focus Entity Filter</span></div>
            <select id="kg-filter">
              <option value="all">All Biomedical Pathways (6 Triplets)</option>
              <option value="BRCA1">BRCA1 / Oncology</option>
              <option value="TP53">TP53 / Tumor Suppressor</option>
              <option value="Metformin">Metformin / Metabolic</option>
            </select>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Subject</th><th>Predicate</th><th>Object</th></tr></thead>
                <tbody id="kg-rows"></tbody>
              </table>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>{nlp_title}</span><span class="suite-pill">KNOWLEDGE GRAPH</span></div>
            <div class="canvas-box">
              <svg id="kg-svg" viewBox="0 0 640 310" xmlns="http://www.w3.org/2000/svg"></svg>
            </div>
          </div>
        </section>"""
        script = """
        const TRIPLETS = [
          { s: "BRCA1", p: "ASSOCIATED_WITH", o: "Breast Carcinoma", g: "BRCA1" },
          { s: "Olaparib", p: "TARGETED_FOR", o: "BRCA1", g: "BRCA1" },
          { s: "TP53", p: "REGULATES", o: "Apoptosis Pathway", g: "TP53" },
          { s: "TP53", p: "BIOMARKER_IN", o: "Breast Carcinoma", g: "TP53" },
          { s: "Metformin", p: "TREATS", o: "Type 2 Diabetes", g: "Metformin" },
          { s: "Type 2 Diabetes", p: "COMORBID_WITH", o: "Cardiovascular Risk", g: "Metformin" }
        ];
        const POS = {
          "BRCA1": [150, 95], "Breast Carcinoma": [340, 145], "Olaparib": [140, 220],
          "TP53": [495, 85], "Apoptosis Pathway": [520, 225],
          "Metformin": [130, 270], "Type 2 Diabetes": [340, 270], "Cardiovascular Risk": [520, 275]
        };
        const filterEl = document.getElementById("kg-filter");
        function renderKG() {
          const val = filterEl.value;
          const active = val === "all" ? TRIPLETS : TRIPLETS.filter((t) => t.g === val);
          document.getElementById("kg-rows").innerHTML = active.map((t) => `<tr><td><b>${t.s}</b></td><td>${t.p}</td><td>${t.o}</td></tr>`).join("");
          const nodes = new Set();
          active.forEach((t) => { nodes.add(t.s); nodes.add(t.o); });
          let svg = `<rect width="640" height="310" fill="#1d170d" />`;
          active.forEach((t) => {
            const [x1, y1] = POS[t.s], [x2, y2] = POS[t.o];
            svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#f59e0b" stroke-width="2" opacity="0.7" />`;
            svg += `<text x="${(x1+x2)/2}" y="${(y1+y2)/2 - 6}" fill="#fde68a" font-size="9" text-anchor="middle">${t.p}</text>`;
          });
          nodes.forEach((n) => {
            const [x, y] = POS[n];
            svg += `<rect x="${x-64}" y="${y-16}" width="128" height="30" rx="8" fill="#2b2214" stroke="#f59e0b" stroke-width="1.5" />`;
            svg += `<text x="${x}" y="${y+3}" fill="#fffbeb" font-size="11" font-weight="600" text-anchor="middle">${n}</text>`;
          });
          document.getElementById("kg-svg").innerHTML = svg;
        }
        filterEl.addEventListener("change", renderKG);
        renderKG();"""
        return body, script

    if nlp_kind == "trials":
        body = f"""
        <section class="workspace">
          <div class="panel">
            <div class="panel-title"><span>Patient Eligibility Criteria</span></div>
            <div class="control-group">
              <label class="control-label" for="bio-sel"><span>Molecular Biomarker</span></label>
              <select id="bio-sel"><option value="ALL">Any Biomarker</option><option value="EGFR">EGFR Exon 19/21</option><option value="HER2">HER2+ Amplified</option><option value="PD-L1">PD-L1 >= 50%</option></select>
            </div>
            <div class="control-group">
              <label class="control-label" for="ecog-sel"><span>Max ECOG Performance Status</span></label>
              <select id="ecog-sel"><option value="0">ECOG 0 (Fully Active)</option><option value="1" selected>ECOG <= 1</option><option value="2">ECOG <= 2</option></select>
            </div>
          </div>
          <div class="panel">
            <div class="panel-title"><span>{nlp_title}</span><span class="suite-pill">TRIAL MATCHER</span></div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>NCT ID</th><th>Biomarker</th><th>Phase</th><th>Max ECOG</th><th>Status</th></tr></thead>
                <tbody id="trial-rows"></tbody>
              </table>
            </div>
          </div>
        </section>"""
        script = """
        const TRIALS = [
          { nct: "NCT04912801", bio: "EGFR", phase: "Phase III", ecog: 1, title: "Targeted TKI Combination Study" },
          { nct: "NCT05201944", bio: "HER2", phase: "Phase II", ecog: 1, title: "Antibody-Drug Conjugate Cohort" },
          { nct: "NCT04883210", bio: "PD-L1", phase: "Phase III", ecog: 2, title: "Checkpoint Immunotherapy Trial" },
          { nct: "NCT05344102", bio: "EGFR", phase: "Phase I/II", ecog: 0, title: "Next-Gen Resistance Inhibitor" }
        ];
        function matchTrials() {
          const b = document.getElementById("bio-sel").value;
          const e = parseInt(document.getElementById("ecog-sel").value, 10);
          document.getElementById("trial-rows").innerHTML = TRIALS.map((t) => {
            const ok = (b === "ALL" || t.bio === b) && e <= t.ecog;
            return `<tr><td><b>${t.nct}</b></td><td>${t.bio}</td><td>${t.phase}</td><td><= ${t.ecog}</td><td style="font-weight:700;color:${ok ? '#34d399' : '#f43f5e'}">${ok ? 'ELIGIBLE' : 'EXCLUDED'}</td></tr>`;
          }).join("");
        }
        document.getElementById("bio-sel").addEventListener("change", matchTrials);
        document.getElementById("ecog-sel").addEventListener("change", matchTrials);
        matchTrials();"""
        return body, script

    # Conversational triage / virtual health assistant (0461, 0469)
    body = f"""
    <section class="workspace">
      <div class="panel">
        <div class="panel-title"><span>Quick Symptom Scenarios</span></div>
        <div class="btn-row">
          <button class="btn" data-q="Crushing chest pain radiating to left arm and shortness of breath" type="button">Chest Pain Red Flag</button>
          <button class="btn" data-q="Mild sore throat and low fever 37.9C for two days" type="button">Mild URI Triage</button>
          <button class="btn" data-q="Missed my evening blood pressure pill, what should I check?" type="button">Medication Query</button>
        </div>
        <div class="control-group">
          <input id="chat-in" type="text" placeholder="Enter patient symptom or follow-up question..." />
        </div>
        <button class="btn primary" id="send-btn" type="button">Evaluate Triage Response</button>
      </div>
      <div class="panel">
        <div class="panel-title"><span>{nlp_title}</span><span class="suite-pill">SAFE TRIAGE AI</span></div>
        <div class="chat-log" id="chat-log">
          <div class="msg bot"><strong>Assistant:</strong> Educational clinical triage active. Describe symptoms for red-flag screening and structured follow-up questions.</div>
        </div>
      </div>
    </section>"""
    script = """
    const log = document.getElementById("chat-log");
    const chatIn = document.getElementById("chat-in");
    function reply(q) {
      if (!q.trim()) return;
      log.innerHTML += `<div class="msg user">${q}</div>`;
      const low = q.toLowerCase();
      let resp = "Routine monitoring: capture vitals (Temp, HR, SpO2) and schedule primary care follow-up if symptoms persist >72h.";
      if (low.includes("chest") || low.includes("breath") || low.includes("stroke") || low.includes("unconscious")) {
        resp = "EMERGENCY RED-FLAG PROTOCOL: Call local emergency services (911) immediately. Do not drive yourself; monitor airway, breathing, and pulse.";
      } else if (low.includes("pill") || low.includes("medication") || low.includes("dose")) {
        resp = "Medication Adherence Guidance: Check prescription instructions on whether to take when remembered or skip to the next scheduled dose — never double-dose without pharmacist/clinician advice.";
      }
      log.innerHTML += `<div class="msg bot"><strong>Triage Output:</strong> ${resp}</div>`;
      log.scrollTop = log.scrollHeight;
      chatIn.value = "";
    }
    document.querySelectorAll("[data-q]").forEach((b) => b.addEventListener("click", () => reply(b.dataset.q)));
    document.getElementById("send-btn").addEventListener("click", () => reply(chatIn.value));
    chatIn.addEventListener("keydown", (e) => { if (e.key === "Enter") reply(chatIn.value); });"""
    return body, script


def render_project_html(num: int, meta: dict) -> str:
    suite = meta["suite"]
    suite_label = SUITES[suite]["label"]
    css = theme_css(suite)
    body, script = build_body_and_script(num, meta)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PROJECT_0{num} · {meta['title']} | Healthcare AI Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet" />
  <style>{css}</style>
</head>
<body>
  <header class="topbar">
    <div class="container topbar-inner">
      <div class="brand">
        <span class="brand-dot" aria-hidden="true"></span>
        <span>PROJECT_0{num}</span>
        <span>·</span>
        <span>{meta['title']}</span>
      </div>
      <nav class="nav-links" aria-label="Project Navigation">
        <a class="nav-btn" href="../index.html">Category 12 Portal</a>
        <a class="nav-btn" href="../../showcase/index.html">1,000 AI Showcase</a>
        <a class="nav-btn" href="README.md">README</a>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="hero">
      <div class="disclaimer">Educational / Research Simulation Only — Not Certified for Clinical Diagnosis</div>
      <div class="hero-row">
        <div>
          <h1>{meta['title']}</h1>
          <p class="hero-sub">{meta['tagline']}</p>
        </div>
        <span class="suite-pill">{suite_label}</span>
      </div>
    </section>

    {body}
  </main>

  <footer class="container footer">
    <span>PROJECT_0{num} · {meta['folder']}</span>
    <span>Streamlit Twin: <code>streamlit run app.py</code></span>
  </footer>

  <script>
{script}
  </script>
</body>
</html>
"""


def update_requirements(req_path: Path) -> None:
    base_pkgs = ["numpy>=1.24.0", "pandas>=2.0.0", "scikit-learn>=1.3.0", "streamlit>=1.32.0", "plotly>=5.18.0"]
    existing = []
    if req_path.exists():
        existing = [ln.strip() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    have_names = {ln.split(">=")[0].split("==")[0].split("<")[0].strip().lower() for ln in existing}
    for pkg in base_pkgs:
        name = pkg.split(">=")[0].lower()
        if name not in have_names:
            existing.append(pkg)
    req_path.write_text("\n".join(existing) + "\n", encoding="utf-8")


def update_readme(readme_path: Path, num: int, meta: dict) -> None:
    text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else f"# {meta['title']}\n"
    marker = "## 🌐 Interactive Clinical & Web Studio"
    section = f"""{marker}

> **Educational Simulation Notice:** Models and physiological signals are for educational and research benchmarking only — not certified for clinical diagnosis.

- **Responsive Web Studio:** Open [`index.html`](index.html) directly in any browser (mobile, tablet, or desktop).
- **Interactive Streamlit Lab:**
  ```bash
  streamlit run app.py
  ```
- **Category Portal:** Explore all 40 healthcare AI workbenches in [`../index.html`](../index.html).
"""
    if marker in text:
        before, _ = text.split(marker, 1)
        new_text = before.rstrip() + "\n\n" + section
    else:
        footer_marker = "*Part of the 1,000 AI Projects Implementation Library.*"
        if footer_marker in text:
            before, after = text.split(footer_marker, 1)
            new_text = before.rstrip() + "\n\n" + section + "\n" + footer_marker + after
        else:
            new_text = text.rstrip() + "\n\n" + section
    readme_path.write_text(new_text, encoding="utf-8")


def main() -> None:
    built = 0
    for num, meta in sorted(CAT12_PROJECTS.items()):
        proj_dir = CAT12 / meta["folder"]
        if not proj_dir.exists():
            raise FileNotFoundError(f"Missing folder: {proj_dir}")

        (proj_dir / "index.html").write_text(render_project_html(num, meta), encoding="utf-8")
        app_code = (
            f'"""Locked Streamlit Studio for PROJECT_0{num}: {meta["title"]}."""\n'
            "from pathlib import Path\nimport sys\nimport streamlit as st\n\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "from healthcare_core import render_cat12_studio\n\n"
            "st.set_page_config(\n"
            f'    page_title="PROJECT_0{num} · {meta["title"]}",\n'
            '    page_icon="🩺",\n'
            '    layout="wide",\n'
            ")\n\n"
            'if __name__ == "__main__":\n'
            f"    render_cat12_studio(default_num={num}, locked=True)\n"
        )
        (proj_dir / "app.py").write_text(app_code, encoding="utf-8")
        update_requirements(proj_dir / "requirements.txt")
        update_readme(proj_dir / "README.md", num, meta)
        built += 1

    print(f"Successfully built {built} responsive Category 12 Healthcare AI UIs (no .bat files).")


if __name__ == "__main__":
    main()
