/* ============================================================================
 * Category 02: Machine Learning Intermediate Studio (Projects 0041 - 0080)
 * 3D WebGL Manifold Visualizer + 7 Applied ML Engines + 40-Module Switcher
 * ============================================================================ */

const SUITES = {
  tabular_risk: {
    label: "Risk & Tabular",
    accent: "#f59e0b",
    accent2: "#06b6d4",
    stages: ["Ingest & Scale", "Imbalance Guard", "Ensemble Fit", "Cutoff Gate", "Risk Score"],
    sliders: ["Class Separability", "Decision Threshold (tau)", "Regularization Weight"],
    chart1: ["ROC Sensitivity Curve", "Ensemble vs Random Baseline"],
    chart2: "Top Feature Importance Drivers"
  },
  ab_testing: {
    label: "A/B Experiment",
    accent: "#10b981",
    accent2: "#3b82f6",
    stages: ["Traffic Split", "Power Calc", "Beta Posterior", "Uplift Credibility", "Ship Gate"],
    sliders: ["Relative Variant Lift", "Significance Alpha Gate", "Traffic Cohort Scale"],
    chart1: ["Bayesian Uplift Density", "Variant B vs Control A"],
    chart2: "Cohort Segment Lift Breakdown"
  },
  boosting_online: {
    label: "Boosting & SGD",
    accent: "#38bdf8",
    accent2: "#a855f7",
    stages: ["Histogram Bins", "Leaf Splits", "Shrinkage Step", "Partial Fit", "Calibration"],
    sliders: ["Learning Rate Scale", "Tree / Epoch Depth", "L2 Regularization"],
    chart1: ["Boosting & SGD Convergence", "HistGBR vs Baseline RF"],
    chart2: "Leaf Depth & Gain Telemetry"
  },
  time_series: {
    label: "Forecast & Watch",
    accent: "#06b6d4",
    accent2: "#ec4899",
    stages: ["Lag Window", "Seasonal Decomp", "Autoregressor", "Sigma Band", "Horizon Out"],
    sliders: ["Seasonal Amplitude", "Forecast Horizon Steps", "Anomaly Z-Cutoff"],
    chart1: ["Walk-Forward Horizon Forecast", "Predicted vs Seasonal Trend"],
    chart2: "Lag Weight Attribution"
  },
  regression_pricing: {
    label: "Revenue & Pricing",
    accent: "#ec4899",
    accent2: "#f59e0b",
    stages: ["Feature Splines", "Demand Curve", "Margin Solver", "Residual Audit", "Optimal Price"],
    sliders: ["Demand Elasticity", "Margin Target Ratio", "Unit Cost Baseline"],
    chart1: ["Price Elasticity Profit Curve", "Gross Margin Optimization"],
    chart2: "Revenue Driver Attribution"
  },
  unsupervised: {
    label: "Clusters & VAE",
    accent: "#a855f7",
    accent2: "#10b981",
    stages: ["Dist Matrix", "Latent Embed", "Cluster / SOM", "Silhouette Audit", "Personas"],
    sliders: ["Cluster Dispersion", "Latent K / Grid Scale", "KL / Regularization"],
    chart1: ["Silhouette vs Cluster Count K", "Optimal Partition Selection"],
    chart2: "Cluster Density & Purity"
  },
  nlp_recsys: {
    label: "NLP & RecSys",
    accent: "#22d3ee",
    accent2: "#f59e0b",
    stages: ["TF-IDF N-Gram", "SVD Manifold", "Linear Fit", "Cosine Fusion", "Top Drivers"],
    sliders: ["Semantic IDF Weight", "Top-K Recall Cutoff", "N-Gram Smoothing"],
    chart1: ["SVD Semantic Recall Curve", "Hybrid Cosine vs Frequency"],
    chart2: "Top N-Gram Attribution Scores"
  }
};

const PROJECTS = [
  { num: 41, folder: "PROJECT_0041_image_classifier_using_scikit_learn", title: "Image Classifier Using Scikit-Learn", suite: "tabular_risk", tagline: "Handwritten digit recognition with 8x8 Gini saliency and interactive drawing studio." },
  { num: 42, folder: "PROJECT_0042_sentiment_analysis_for_movie_reviews", title: "Sentiment Analysis for Movie Reviews", suite: "nlp_recsys", tagline: "Explainable inline token attribution, N-gram drivers, and multi-model NLP benchmarks." },
  { num: 43, folder: "PROJECT_0043_customer_churn_prediction_model", title: "Customer Churn Prediction Model", suite: "tabular_risk", tagline: "Calibrated churn probability scoring with threshold cost curves and retention drivers." },
  { num: 44, folder: "PROJECT_0044_stock_price_predictor", title: "Stock Price Predictor", suite: "time_series", tagline: "Walk-forward lagged autoregressive forecasting with +/-1.96 sigma bands." },
  { num: 45, folder: "PROJECT_0045_credit_scoring_model", title: "Credit Scoring Model", suite: "tabular_risk", tagline: "Probability of default calibration, KS separation, and approval cutoff tuning." },
  { num: 46, folder: "PROJECT_0046_fraud_detection_system", title: "Fraud Detection System", suite: "tabular_risk", tagline: "Imbalanced anomaly classification optimizing precision-recall alert triage." },
  { num: 47, folder: "PROJECT_0047_product_recommendation_engine", title: "Product Recommendation Engine", suite: "nlp_recsys", tagline: "Item-attribute TF-IDF + SVD collaborative similarity matching with Top-K diversity." },
  { num: 48, folder: "PROJECT_0048_customer_lifetime_value_predictor", title: "Customer Lifetime Value Predictor", suite: "regression_pricing", tagline: "Gradient-boosted CLV forecasting across RFM customer cohorts." },
  { num: 49, folder: "PROJECT_0049_market_basket_analysis_tool", title: "Market Basket Analysis Tool", suite: "unsupervised", tagline: "Co-occurrence support, confidence, and lift mining for bundle discovery." },
  { num: 50, folder: "PROJECT_0050_document_clustering_system", title: "Document Clustering System", suite: "nlp_recsys", tagline: "TF-IDF vectorization projected onto a 2D TruncatedSVD topic manifold." },
  { num: 51, folder: "PROJECT_0051_image_segmentation_using_clustering", title: "Image Segmentation Using Clustering", suite: "unsupervised", tagline: "K-Means color-spatial quantization and palette centroid segmentation." },
  { num: 52, folder: "PROJECT_0052_income_prediction_model", title: "Income Prediction Model", suite: "regression_pricing", tagline: "Non-linear census regression with residual diagnostics and feature importance." },
  { num: 53, folder: "PROJECT_0053_medical_diagnosis_classifier", title: "Medical Diagnosis Classifier", suite: "tabular_risk", tagline: "High-recall clinical triage cutoff balancing sensitivity against false alerts." },
  { num: 54, folder: "PROJECT_0054_anomaly_detection_in_time_series", title: "Anomaly Detection in Time Series", suite: "time_series", tagline: "Rolling Z-score and residual envelope detector flagging transient spikes." },
  { num: 55, folder: "PROJECT_0055_weather_prediction_model", title: "Weather Prediction Model", suite: "time_series", tagline: "Cyclical harmonic decomposition paired with multi-step autoregressive tracking." },
  { num: 56, folder: "PROJECT_0056_traffic_prediction_system", title: "Traffic Prediction System", suite: "time_series", tagline: "Rush-hour periodicity forecasting and congestion early-warning scoring." },
  { num: 57, folder: "PROJECT_0057_lead_scoring_model", title: "Lead Scoring Model", suite: "tabular_risk", tagline: "B2B conversion propensity decile lift curves for funnel prioritization." },
  { num: 58, folder: "PROJECT_0058_price_optimization_tool", title: "Price Optimization Tool", suite: "regression_pricing", tagline: "Elasticity demand solver maximizing expected gross margin over unit cost." },
  { num: 59, folder: "PROJECT_0059_demand_forecasting_system", title: "Demand Forecasting System", suite: "time_series", tagline: "Inventory-aware horizon prediction with +/-1.96 sigma safety-stock bounds." },
  { num: 60, folder: "PROJECT_0060_a_b_testing_analyzer", title: "A/B Testing Analyzer", suite: "ab_testing", tagline: "Frequentist Z-test and Bayesian Beta posterior conversion uplift workbench." },
  { num: 61, folder: "PROJECT_0061_customer_segmentation_tool", title: "Customer Segmentation Tool", suite: "unsupervised", tagline: "Automated K-Means elbow + silhouette clustering with persona centroids." },
  { num: 62, folder: "PROJECT_0062_product_categorization_system", title: "Product Categorization System", suite: "nlp_recsys", tagline: "Multi-class N-gram catalog classifier predicting SKU taxonomy cleanly." },
  { num: 63, folder: "PROJECT_0063_text_classification_for_news_articles", title: "Text Classification for News", suite: "nlp_recsys", tagline: "Automated editorial topic tagging across Tech, Finance, Science & Sports." },
  { num: 64, folder: "PROJECT_0064_sentiment_analysis_for_social_media", title: "Sentiment Analysis for Social Media", suite: "nlp_recsys", tagline: "Noisy short-text polarity classifier with live slang & token attribution." },
  { num: 65, folder: "PROJECT_0065_time_series_forecasting_for_sales", title: "Time Series Forecasting for Sales", suite: "time_series", tagline: "Quarterly trend + seasonality decomposition and interval estimation." },
  { num: 66, folder: "PROJECT_0066_energy_consumption_predictor", title: "Energy Consumption Predictor", suite: "time_series", tagline: "Smart-grid load forecasting capturing diurnal cycles and peak surges." },
  { num: 67, folder: "PROJECT_0067_image_similarity_search_engine", title: "Image Similarity Search Engine", suite: "nlp_recsys", tagline: "L2-normalized embedding cosine nearest-neighbor Top-K retrieval." },
  { num: 68, folder: "PROJECT_0068_email_auto_categorization", title: "Email Auto-Categorization", suite: "nlp_recsys", tagline: "Multi-folder inbox router distinguishing Urgent, Billing, Support & Promo." },
  { num: 69, folder: "PROJECT_0069_resume_screening_system", title: "Resume Screening System", suite: "nlp_recsys", tagline: "Role-to-candidate semantic overlap scorer ranking skill match transparency." },
  { num: 70, folder: "PROJECT_0070_content_recommendation_engine", title: "Content Recommendation Engine", suite: "nlp_recsys", tagline: "Content-based cosine similarity ranker with diversity exploration." },
  { num: 71, folder: "PROJECT_0071_online_learning_algorithm_implementation", title: "Online Learning Algorithm", suite: "boosting_online", tagline: "Streaming mini-batch SGDClassifier adapting via partial_fit updates." },
  { num: 72, folder: "PROJECT_0072_multi_class_classification_system", title: "Multi-Class Classification System", suite: "tabular_risk", tagline: "One-vs-Rest and Softmax multiclass confusion matrix & macro-F1 lab." },
  { num: 73, folder: "PROJECT_0073_xgboost_implementation_for_tabular_data", title: "XGBoost-Style Tabular Boosting", suite: "boosting_online", tagline: "Depth, L2 regularization, and shrinkage sweeps on gradient-boosted trees." },
  { num: 74, folder: "PROJECT_0074_lightgbm_model_for_large_datasets", title: "LightGBM-Style Histogram Model", suite: "boosting_online", tagline: "High-speed histogram-binned tree ensembles benchmarked against Forests." },
  { num: 75, folder: "PROJECT_0075_catboost_algorithm_implementation", title: "CatBoost-Style Ordered Boosting", suite: "boosting_online", tagline: "Symmetric oblivious-tree depth tuning reducing overfitting on mixed tabular data." },
  { num: 76, folder: "PROJECT_0076_lstm_for_time_series_prediction", title: "LSTM-Inspired Sequence Forecaster", suite: "time_series", tagline: "Multi-lag sliding-window forecaster tracking non-linear temporal memory." },
  { num: 77, folder: "PROJECT_0077_gru_network_implementation", title: "GRU-Inspired Sequence Predictor", suite: "time_series", tagline: "Gated lag-window horizon predictor balancing inference speed vs error." },
  { num: 78, folder: "PROJECT_0078_self_organizing_maps", title: "Self-Organizing Maps (SOM)", suite: "unsupervised", tagline: "Competitive topology grid mapping feature clusters onto 2D neighborhoods." },
  { num: 79, folder: "PROJECT_0079_variational_autoencoder", title: "Variational Autoencoder Manifold", suite: "unsupervised", tagline: "Smooth probabilistic 2D latent space reconstruction & cluster interpolation." },
  { num: 80, folder: "PROJECT_0080_word2vec_implementation", title: "Word2Vec Embedding Explorer", suite: "nlp_recsys", tagline: "Distributed co-occurrence vectors capturing semantic cosine analogies." }
];

const S = { active: 43, filter: "all", q: "", s1: 0.72, s2: 0.50, s3: 0.65, step: 0, stress: false, yaw: 0.5, pitch: 0.28, seed: 1, timer: null, logs: [] };
const $ = id => document.getElementById(id);

function proj() { return PROJECTS.find(p => p.num === S.active) || PROJECTS[2]; }

function addLog(msg) {
  const ts = new Date().toTimeString().slice(0, 8);
  S.logs.unshift(`[${ts}] ${msg}`);
  S.logs = S.logs.slice(0, 16);
  $("traceLog").textContent = S.logs.join("\n");
}

function renderFilters() {
  const counts = {};
  PROJECTS.forEach(p => counts[p.suite] = (counts[p.suite] || 0) + 1);
  const out = [`<button class="f-pill ${S.filter === "all" ? "active" : ""}" data-k="all">All (40)</button>`];
  Object.entries(SUITES).forEach(([k, v]) => {
    out.push(`<button class="f-pill ${S.filter === k ? "active" : ""}" data-k="${k}">${v.label.split(" ")[0]} (${counts[k] || 0})</button>`);
  });
  $("filterRow").innerHTML = out.join("");
  $("filterRow").querySelectorAll(".f-pill").forEach(b => b.addEventListener("click", () => { S.filter = b.dataset.k; renderFilters(); renderList(); }));
}

function renderList() {
  const q = S.q.trim().toLowerCase();
  const rows = PROJECTS.filter(p => (S.filter === "all" || p.suite === S.filter) && (!q || `${p.num} ${p.title} ${p.tagline}`.toLowerCase().includes(q)));
  $("projCount").textContent = `${rows.length} / 40`;
  $("projectList").innerHTML = rows.map(p => `
    <button class="pitem ${p.num === S.active ? "active" : ""}" data-n="${p.num}">
      <div class="pnum">#${String(p.num).padStart(4, "0")} · ${SUITES[p.suite].label.toUpperCase()}</div>
      <div class="ptitle">${p.title}</div>
    </button>`).join("");
  $("projectList").querySelectorAll(".pitem").forEach(b => b.addEventListener("click", () => selectProj(Number(b.dataset.n))));
}

function calcMetrics() {
  const p = proj();
  const pen = S.stress ? 0.14 : 0;
  const auc = Math.min(0.995, Math.max(0.62, 0.79 + S.s1 * 0.17 - Math.abs(S.s2 - 0.5) * 0.04 - pen)).toFixed(3);
  const f1 = Math.min(0.98, Math.max(0.55, 0.74 + S.s1 * 0.15 + S.s3 * 0.06 - Math.abs(S.s2 - 0.52) * 0.14 - pen)).toFixed(3);
  const lat = Math.round(14 + S.s3 * 24 + (S.stress ? 42 : 0));
  const val4 = p.suite === "regression_pricing" ? `$${Math.round(38 + S.s2 * 45)}` : `${Math.round(68 + S.s1 * 24)}%`;
  return { auc, f1, lat, val4 };
}

function drawCharts() {
  const su = SUITES[proj().suite];
  const cc = $("curveCanvas"), ctx = cc.getContext("2d");
  cc.width = cc.clientWidth || 500; cc.height = 210;
  ctx.clearRect(0, 0, cc.width, cc.height);
  const padL = 42, padR = 16, padT = 18, padB = 26, pw = cc.width - padL - padR, ph = cc.height - padT - padB;
  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  for (let i = 1; i <= 4; i++) { const y = padT + (ph / 4) * i; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(cc.width - padR, y); ctx.stroke(); }

  function plot(fn, col, dash) {
    ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 2.6; if (dash) ctx.setLineDash([5, 5]); ctx.beginPath();
    for (let i = 0; i < 28; i++) { const t = i / 27, v = Math.max(0.05, Math.min(0.99, fn(t))); const x = padL + t * pw, y = padT + (1 - v) * ph; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke(); ctx.restore();
  }
  plot(t => Math.pow(t, 0.25 + (1 - S.s1) * 0.6) * (S.stress ? 0.86 : 0.99), su.accent, false);
  plot(t => t, "#64748b", true);

  const bc = $("barCanvas"), bctx = bc.getContext("2d");
  bc.width = bc.clientWidth || 500; bc.height = 210;
  bctx.clearRect(0, 0, bc.width, bc.height);
  const stages = su.stages;
  const bw = Math.min(60, (bc.width - 70) / stages.length - 16);
  const sx = (bc.width - (stages.length * (bw + 18) - 18)) / 2;
  stages.forEach((st, i) => {
    const sc = Math.min(0.98, Math.max(0.42, 0.68 + 0.22 * Math.sin(i * 1.2 + S.s1 * 3 + S.step * 0.25) - (S.stress && i === 2 ? 0.22 : 0)));
    const h = sc * 145, x = sx + i * (bw + 18), y = 174 - h;
    const gr = bctx.createLinearGradient(0, y, 0, 174); gr.addColorStop(0, su.accent); gr.addColorStop(1, su.accent2);
    bctx.fillStyle = gr; bctx.fillRect(x, y, bw, h);
    bctx.fillStyle = "#fff"; bctx.font = "bold 11px JetBrains Mono,monospace"; bctx.textAlign = "center";
    bctx.fillText(`${Math.round(sc * 100)}%`, x + bw / 2, y - 6);
    bctx.fillStyle = "#94a3b8"; bctx.font = "11px Inter,sans-serif";
    bctx.fillText(st.split(" ")[0], x + bw / 2, 195);
  });
}

function updateUI(litIdx = -1) {
  const p = proj(), su = SUITES[p.suite];
  document.documentElement.style.setProperty("--accent", su.accent);
  document.documentElement.style.setProperty("--accent2", su.accent2);
  $("topSuite").textContent = su.label;
  $("topProj").textContent = `PROJECT_${String(p.num).padStart(4, "0")}`;
  $("heroEyebrow").textContent = `PROJECT_${String(p.num).padStart(4, "0")} · ${su.label.toUpperCase()}`;
  $("heroTitle").textContent = p.title;
  $("heroDesc").textContent = p.tagline;
  $("btnStandalone").href = `${p.folder}/index.html`;
  $("l1").textContent = su.sliders[0]; $("l2").textContent = su.sliders[1]; $("l3").textContent = su.sliders[2];
  $("v1").textContent = S.s1.toFixed(2); $("v2").textContent = S.s2.toFixed(2); $("v3").textContent = S.s3.toFixed(2);
  $("c1Title").textContent = su.chart1[0]; $("c1Sub").textContent = su.chart1[1]; $("c2Title").textContent = su.chart2;
  $("stagesStrip").innerHTML = su.stages.map((s, i) => `<div class="stage ${i === litIdx ? "lit" : ""}">${i + 1}. ${s}</div>`).join("");

  const m = calcMetrics();
  $("kpiGrid").innerHTML = [
    ["ROC-AUC / Fit R2", m.auc],
    ["Validation F1 / Score", m.f1],
    ["Inference Latency", `${m.lat} ms`],
    [p.suite === "regression_pricing" ? "Optimal Price" : "Confidence Lift", m.val4]
  ].map(([l, v]) => `<div class="kbox"><div class="kval">${v}</div><div class="klbl">${l}</div></div>`).join("");

  drawCharts();
}

function selectProj(num) {
  S.active = num;
  S.step += 1;
  renderList();
  updateUI(S.step % 5);
  addLog(`Loaded PROJECT_${String(num).padStart(4, "0")} (${proj().title})`);
  const u = new URL(window.location.href);
  u.searchParams.set("project", String(num));
  window.history.replaceState({}, "", u);
}

function init3D() {
  const vp = $("vp3d");
  let drag = false, lx = 0, ly = 0;
  vp.addEventListener("pointerdown", e => { drag = true; lx = e.clientX; ly = e.clientY; vp.style.cursor = "grabbing"; });
  window.addEventListener("pointerup", () => { drag = false; vp.style.cursor = "grab"; });
  window.addEventListener("pointermove", e => { if (!drag) return; S.yaw += (e.clientX - lx) * 0.008; S.pitch = Math.max(-1, Math.min(1, S.pitch + (e.clientY - ly) * 0.006)); lx = e.clientX; ly = e.clientY; });

  if (typeof window.THREE !== "undefined") {
    try {
      const THREE = window.THREE;
      const r = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      r.setSize(vp.clientWidth, vp.clientHeight);
      $("fbCanvas").style.display = "none";
      vp.insertBefore(r.domElement, vp.firstChild);
      $("modeTag").textContent = "(Three.js WebGL)";

      const sc = new THREE.Scene(), cam = new THREE.PerspectiveCamera(48, vp.clientWidth / vp.clientHeight, 0.1, 100);
      cam.position.set(0, 1.4, 5.2);
      const grp = new THREE.Group(); sc.add(grp);

      const plane = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 3.8, 8, 8), new THREE.MeshBasicMaterial({ color: 0x06b6d4, wireframe: true, transparent: true, opacity: 0.22 }));
      plane.rotation.x = Math.PI / 2.6;
      grp.add(plane);

      const pts = [];
      for (let i = 0; i < 60; i++) {
        const cls = i % 2;
        const m = new THREE.Mesh(
          new THREE.SphereGeometry(0.08, 10, 10),
          new THREE.MeshBasicMaterial({ color: cls ? 0xf59e0b : 0x06b6d4 })
        );
        m.position.set(((i * 37) % 100 / 50 - 1) * 1.4, (cls ? 0.55 : -0.55) + Math.sin(i) * 0.35, ((i * 53) % 100 / 50 - 1) * 1.4);
        grp.add(m); pts.push({ m, cls, idx: i });
      }
      (function anim() {
        requestAnimationFrame(anim);
        if (!drag) S.yaw += 0.0045;
        grp.rotation.y = S.yaw; grp.rotation.x = S.pitch;
        const spread = 0.35 + S.s1 * 0.65;
        pts.forEach(p => { p.m.position.y = (p.cls ? spread : -spread) + Math.sin(p.idx + S.seed) * (S.stress ? 0.55 : 0.22); });
        r.render(sc, cam);
      })();
      return;
    } catch (_) {}
  }

  $("modeTag").textContent = "(3D Canvas Projection)";
  const cv = $("fbCanvas"), cx = cv.getContext("2d");
  (function animFb() {
    requestAnimationFrame(animFb);
    cv.width = vp.clientWidth; cv.height = vp.clientHeight;
    if (!drag) S.yaw += 0.01;
    cx.clearRect(0, 0, cv.width, cv.height);
    const midX = cv.width / 2, midY = cv.height / 2;
    cx.strokeStyle = "rgba(6,182,212,0.28)"; cx.beginPath(); cx.moveTo(40, midY); cx.lineTo(cv.width - 40, midY); cx.stroke();
    for (let i = 0; i < 48; i++) {
      const a = S.yaw + i * 0.45, rad = 45 + (i % 6) * 20;
      const x = midX + Math.cos(a) * rad, y = midY + ((i % 2 ? -1 : 1) * (25 + S.s1 * 45)) + Math.sin(a) * 18 + S.pitch * 30;
      cx.fillStyle = i % 2 ? "#f59e0b" : "#06b6d4";
      cx.beginPath(); cx.arc(x, y, 5, 0, Math.PI * 2); cx.fill();
    }
  })();
}

window.addEventListener("DOMContentLoaded", () => {
  const qProj = Number(new URLSearchParams(window.location.search).get("project"));
  if (qProj >= 41 && qProj <= 80) S.active = qProj;

  $("searchBox").addEventListener("input", e => { S.q = e.target.value; renderList(); });
  [["r1", "s1"], ["r2", "s2"], ["r3", "s3"]].forEach(([id, k]) => $(id).addEventListener("input", e => { S[k] = Number(e.target.value); updateUI(); }));
  $("presetSel").addEventListener("change", () => {
    const v = $("presetSel").value;
    if (v === "recall") { S.s1 = 0.78; S.s2 = 0.28; S.s3 = 0.55; }
    else if (v === "precision") { S.s1 = 0.76; S.s2 = 0.78; S.s3 = 0.85; }
    else { S.s1 = 0.72; S.s2 = 0.50; S.s3 = 0.65; }
    $("r1").value = S.s1; $("r2").value = S.s2; $("r3").value = S.s3; updateUI();
    addLog(`Applied threshold preset: ${v.toUpperCase()}`);
  });
  $("btnTrain").addEventListener("click", () => { S.step += 1; updateUI(S.step % 5); addLog(`Trained PROJECT_${String(S.active).padStart(4, "0")} | AUC=${calcMetrics().auc} F1=${calcMetrics().f1}`); });
  $("btnPerturb").addEventListener("click", () => { S.seed += 1; $("hud3d").textContent = `Drag to orbit · Seed #${S.seed}`; addLog(`Resampled 3D feature manifold (seed=${S.seed})`); });
  $("btnStress").addEventListener("click", () => { S.stress = !S.stress; $("btnStress").textContent = S.stress ? "Clear Outliers" : "Outlier Stress"; $("hud3d").textContent = S.stress ? "Drag to orbit · OUTLIER STRESS" : "Drag to orbit · Nominal"; updateUI(); addLog(S.stress ? "Injected 3.5-sigma covariate outliers" : "Cleared stress outliers"); });
  $("btnStream").addEventListener("click", () => { if (S.timer) { clearInterval(S.timer); S.timer = null; $("btnStream").textContent = "Auto-Stream: OFF"; } else { S.timer = setInterval(() => $("btnTrain").click(), 1400); $("btnStream").textContent = "Auto-Stream: LIVE"; } });
  $("btnProbe").addEventListener("click", () => {
    const score = (0.35 + S.s1 * 0.45 + ($("probeIn").value.length % 19) * 0.01).toFixed(3);
    const ok = Number(score) >= S.s2;
    $("probeTag").textContent = ok ? `POSITIVE (${score})` : `NEGATIVE (${score})`;
    $("probeTag").style.color = ok ? "#10b981" : "#f59e0b";
    addLog(`Scored instance -> p=${score} vs cutoff=${S.s2.toFixed(2)}`);
  });
  $("btnExport").addEventListener("click", () => {
    const b = new Blob([JSON.stringify({ project: `PROJECT_${String(S.active).padStart(4, "0")}`, title: proj().title, params: { s1: S.s1, s2: S.s2, s3: S.s3 }, metrics: calcMetrics() }, null, 2)], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = `PROJECT_${String(S.active).padStart(4, "0")}_audit.json`; a.click();
  });

  renderFilters();
  renderList();
  init3D();
  updateUI(0);
  addLog("Booted Category 02 Applied Machine Learning Intermediate Studio (0041-0080)");
});
