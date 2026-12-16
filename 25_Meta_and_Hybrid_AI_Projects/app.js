/* ============================================================================
 * Category 25: Meta & Hybrid AI Operating System Studio (Projects 0961 - 1000)
 * 3D WebGL Neural Agent Mesh + Live Suite Telemetry + 40-Module Switcher
 * ============================================================================ */

const SUITES = {
  automl: {
    label: "AutoML & Hybrid Reasoning",
    accent: "#00f5d4",
    accent2: "#3b82f6",
    stages: ["Schema Profiler", "Feature Synth", "Model Tournament", "Symbolic Gate", "Calibrated Output"],
    sliders: ["Signal Separability", "Symbolic Gate Threshold", "Ensemble Depth"],
    chart1: ["AutoML & Hybrid Pareto", "ML Baseline vs Neuro-Symbolic Gate"],
    chart2: "Stage Latency & Decision Confidence"
  },
  agents: {
    label: "Autonomous & Multi-Agent Systems",
    accent: "#a855f7",
    accent2: "#06b6d4",
    stages: ["Planner Node", "Memory Context", "Tool Router", "Executor Swarm", "Critic & Commit"],
    sliders: ["DAG Reasoning Depth", "Tool API Reliability", "Self-Reflection Retries"],
    chart1: ["Multi-Step Agent SLA", "Cumulative Completion vs Token Load"],
    chart2: "Agent Node Compute Allocation"
  },
  eval_drift: {
    label: "Eval, Synthetic Data & Active Drift",
    accent: "#38bdf8",
    accent2: "#10b981",
    stages: ["Telemetry Ingest", "Distribution Audit", "Uncertainty Query", "Drift Detector", "Retrain Trigger"],
    sliders: ["Covariate Drift Shift", "Uncertainty Sampling Ratio", "Synthetic Noise Floor"],
    chart1: ["Active Learning & Drift Convergence", "Uncertainty vs Random Sampling"],
    chart2: "Subsystem Stability & PSI Audit"
  },
  rag_llm: {
    label: "LLM Ops, Prompting, RAG & Graphs",
    accent: "#10b981",
    accent2: "#00f5d4",
    stages: ["Query Rewriter", "Dense + BM25 Index", "KG Entity Hop", "Rerank Fusion", "Judge Rubric"],
    sliders: ["Dense Semantic Alpha", "Retrieval Top-K Recall", "Judge Rubric Strictness"],
    chart1: ["Hybrid Vector + BM25 Fusion", "Precision vs Context Coverage"],
    chart2: "Retrieval & Grounding Breakdown"
  },
  routing_safety: {
    label: "Routing, Cost, Safety & Governance",
    accent: "#f59e0b",
    accent2: "#ef4444",
    stages: ["PII & Guardrail", "Complexity Scorer", "Cost/SLA Router", "Fallback Cascade", "Audit Ledger"],
    sliders: ["Traffic Volume Scale", "Frontier Escalation Gate", "Guardrail Sensitivity"],
    chart1: ["Cost vs Quality Pareto Frontier", "SLM-8B vs Frontier Routing"],
    chart2: "Policy & Red-Team Defense Score"
  },
  mlops_ab: {
    label: "Production MLOps & Experimentation",
    accent: "#ec4899",
    accent2: "#8b5cf6",
    stages: ["Registry Gate", "Shadow Canary", "Traffic Splitter", "Bayesian Monitor", "Auto Promote"],
    sliders: ["Canary Traffic Split", "Champion Pass Baseline", "Bayesian Significance Gate"],
    chart1: ["Bayesian A/B Uplift Density", "Champion A vs Challenger B"],
    chart2: "Rollout Gate Readiness Index"
  },
  edu_mentor: {
    label: "Adaptive AI Learning & Portfolio",
    accent: "#22d3ee",
    accent2: "#a855f7",
    stages: ["Skill Vector", "Gap Analyzer", "Track Optimizer", "Project Synthesizer", "Mentor Feedback"],
    sliders: ["Weekly Study Velocity", "Foundation ML Baseline", "Capstone Rigor"],
    chart1: ["Projected Mastery Velocity", "Weeks vs Domain Coverage"],
    chart2: "Skill Pillar Proficiency Matrix"
  },
  capstone: {
    label: "Cross-Domain Capstone AI OS",
    accent: "#d7ff3c",
    accent2: "#00f5d4",
    stages: ["OS Kernel", "Cognitive Bus", "Hybrid Guardrails", "Adaptive Memory", "Unified Dispatch"],
    sliders: ["OS Autonomy Level", "Hybrid Confidence Gate", "Hourly Governance Budget"],
    chart1: ["OS Kernel Throughput & Safety", "Autonomous Load vs Policy Margin"],
    chart2: "7-Subsystem Health Telemetry"
  }
};

const PROJECTS = [
  { num: 961, folder: "PROJECT_0961_automl_pipeline_builder", title: "AutoML Pipeline Builder", suite: "automl", tagline: "Automated feature scaling, hyperparameter search, and multi-estimator tournament." },
  { num: 962, folder: "PROJECT_0962_model_selection_recommendation_engine", title: "Model Selection Recommendation Engine", suite: "automl", tagline: "Meta-learning profiler matching dataset geometry to optimal inductive bias families." },
  { num: 963, folder: "PROJECT_0963_hybrid_rules_and_ml_decision_system", title: "Hybrid Rules and ML Decision System", suite: "automl", tagline: "Deterministic policy arbitrations fused with probabilistic classifier confidence gates." },
  { num: 964, folder: "PROJECT_0964_neuro_symbolic_reasoning_prototype", title: "Neuro-Symbolic Reasoning Prototype", suite: "automl", tagline: "Neural perception embeddings grounded by first-order symbolic constraint checks." },
  { num: 965, folder: "PROJECT_0965_llm_agent_with_tool_orchestration", title: "LLM Agent with Tool Orchestration", suite: "agents", tagline: "Schema-validated function calling loop with retries, timeouts, and telemetry." },
  { num: 966, folder: "PROJECT_0966_multi_agent_research_workflow_system", title: "Multi-Agent Research Workflow System", suite: "agents", tagline: "Parallel researcher, synthesizer, and citation-verifier agents on shared state." },
  { num: 967, folder: "PROJECT_0967_planner_executor_reviewer_agent_framework", title: "Planner-Executor-Reviewer Framework", suite: "agents", tagline: "Hierarchical task decomposition with closed-loop critic sign-off before commit." },
  { num: 968, folder: "PROJECT_0968_self_reflective_ai_coding_assistant", title: "Self-Reflective AI Coding Assistant", suite: "agents", tagline: "Iterative code generation, test execution, traceback inspection, and self-repair." },
  { num: 969, folder: "PROJECT_0969_autonomous_data_science_agent", title: "Autonomous Data Science Agent", suite: "agents", tagline: "Automated EDA, feature hypothesis testing, and baseline modeling pipeline." },
  { num: 970, folder: "PROJECT_0970_ai_experiment_tracking_dashboard", title: "AI Experiment Tracking Dashboard", suite: "eval_drift", tagline: "Reproducible run lineage, hyperparameter curves, and artifact comparison." },
  { num: 971, folder: "PROJECT_0971_model_evaluation_automation_platform", title: "Model Evaluation Automation Platform", suite: "eval_drift", tagline: "Continuous CI evaluation suites measuring slice parity, calibration, and regressions." },
  { num: 972, folder: "PROJECT_0972_synthetic_data_generation_and_validation_system", title: "Synthetic Data Generation & Validation", suite: "eval_drift", tagline: "Statistical fidelity auditing, distribution overlap, and downstream utility parity." },
  { num: 973, folder: "PROJECT_0973_human_in_the_loop_labeling_workflow", title: "Human-in-the-Loop Labeling Workflow", suite: "eval_drift", tagline: "Low-confidence escalation queues, annotator agreement, and golden-set feedback." },
  { num: 974, folder: "PROJECT_0974_active_learning_model_improvement_system", title: "Active Learning Model Improvement", suite: "eval_drift", tagline: "Margin and entropy uncertainty sampling boosting accuracy per labeled sample." },
  { num: 975, folder: "PROJECT_0975_continual_learning_benchmark_project", title: "Continual Learning Benchmark", suite: "eval_drift", tagline: "Sequential task training measuring replay buffer efficacy and catastrophic forgetting." },
  { num: 976, folder: "PROJECT_0976_model_monitoring_and_drift_detection_platform", title: "Model Monitoring & Drift Detection", suite: "eval_drift", tagline: "Kolmogorov-Smirnov test, PSI alerts, and automated retraining triggers." },
  { num: 977, folder: "PROJECT_0977_llm_as_judge_evaluation_system", title: "LLM-as-Judge Evaluation System", suite: "rag_llm", tagline: "Pairwise and rubric-calibrated automated grading with bias mitigation." },
  { num: 978, folder: "PROJECT_0978_prompt_optimization_workbench", title: "Prompt Optimization Workbench", suite: "rag_llm", tagline: "Evolutionary prompt mutation, few-shot selection, and validation scoring." },
  { num: 979, folder: "PROJECT_0979_rag_evaluation_and_tuning_dashboard", title: "RAG Evaluation & Tuning Dashboard", suite: "rag_llm", tagline: "Chunk size, Top-K recall, context precision, and groundedness optimization." },
  { num: 980, folder: "PROJECT_0980_knowledge_graph_plus_llm_assistant", title: "Knowledge Graph Plus LLM Assistant", suite: "rag_llm", tagline: "Multi-hop entity-relation traversal fused with semantic synthesis." },
  { num: 981, folder: "PROJECT_0981_hybrid_search_with_vectors_and_keywords", title: "Hybrid Search (Vectors + Keywords)", suite: "rag_llm", tagline: "Reciprocal Rank Fusion blending dense cosine similarity with BM25 lexical recall." },
  { num: 982, folder: "PROJECT_0982_agent_memory_management_system", title: "Agent Memory Management System", suite: "agents", tagline: "Episodic, semantic, and working-memory consolidation with relevance decay." },
  { num: 983, folder: "PROJECT_0983_tool_use_reliability_testing_harness", title: "Tool-Use Reliability Testing Harness", suite: "agents", tagline: "Chaos fault-injection measuring recovery rates across malformed API schemas." },
  { num: 984, folder: "PROJECT_0984_ai_workflow_orchestration_engine", title: "AI Workflow Orchestration Engine", suite: "agents", tagline: "DAG scheduler handling parallel fan-out, conditional branching, and SLA backoff." },
  { num: 985, folder: "PROJECT_0985_model_routing_and_fallback_system", title: "Model Routing and Fallback System", suite: "routing_safety", tagline: "Dynamic dispatch across SLM, mid-tier, and frontier models with circuit breakers." },
  { num: 986, folder: "PROJECT_0986_cost_aware_llm_deployment_optimizer", title: "Cost-Aware LLM Deployment Optimizer", suite: "routing_safety", tagline: "Pareto optimization balancing prompt caching, quantization, and token SLAs." },
  { num: 987, folder: "PROJECT_0987_ai_safety_guardrail_testing_suite", title: "AI Safety Guardrail Testing Suite", suite: "routing_safety", tagline: "Automated prompt-injection, jailbreak, and PII leakage firewall defense scoring." },
  { num: 988, folder: "PROJECT_0988_policy_driven_agent_approval_system", title: "Policy-Driven Agent Approval System", suite: "routing_safety", tagline: "Risk-tiered human-approval gates guarding high-impact autonomous tool actions." },
  { num: 989, folder: "PROJECT_0989_enterprise_ai_governance_platform", title: "Enterprise AI Governance Platform", suite: "routing_safety", tagline: "Model risk scoring, immutable audit trails, fairness checks, and policy compliance." },
  { num: 990, folder: "PROJECT_0990_ai_product_analytics_dashboard", title: "AI Product Analytics Dashboard", suite: "routing_safety", tagline: "Retention cohorts, hallucination feedback ratio, P95 latency, and unit economics." },
  { num: 991, folder: "PROJECT_0991_end_to_end_mlops_deployment_template", title: "End-to-End MLOps Deployment Template", suite: "mlops_ab", tagline: "Containerized serving, automated health probes, shadow traffic, and rollback hooks." },
  { num: 992, folder: "PROJECT_0992_model_registry_and_approval_workflow", title: "Model Registry & Approval Workflow", suite: "mlops_ab", tagline: "Champion/Challenger promotion gates backed by lineage checksums and SLA tests." },
  { num: 993, folder: "PROJECT_0993_a_b_testing_platform_for_ai_features", title: "A/B Testing Platform for AI Features", suite: "mlops_ab", tagline: "Bayesian posterior uplift estimation, peeking protection, and Thompson sampling." },
  { num: 994, folder: "PROJECT_0994_simulation_environment_for_ai_agents", title: "Simulation Environment for AI Agents", suite: "agents", tagline: "Deterministic sandbox episodes evaluating policy safety and goal completion." },
  { num: 995, folder: "PROJECT_0995_benchmark_suite_for_ai_project_evaluation", title: "Benchmark Suite for AI Evaluation", suite: "mlops_ab", tagline: "Multi-domain leaderboard scoring accuracy, latency, cost, and adversarial robustness." },
  { num: 996, folder: "PROJECT_0996_curriculum_recommendation_engine_for_ai_learning", title: "Curriculum Recommendation Engine", suite: "edu_mentor", tagline: "Adaptive prerequisite graph recommending optimal projects across 25 AI domains." },
  { num: 997, folder: "PROJECT_0997_personal_ai_learning_mentor", title: "Personal AI Learning Mentor", suite: "edu_mentor", tagline: "Diagnostic skill profiling, Socratic project coaching, and mastery velocity tracker." },
  { num: 998, folder: "PROJECT_0998_ai_portfolio_project_generator", title: "AI Portfolio Project Generator", suite: "edu_mentor", tagline: "Role-targeted capstone specifier aligning complexity with production deliverables." },
  { num: 999, folder: "PROJECT_0999_cross_domain_hybrid_ai_assistant", title: "Cross-Domain Hybrid AI Assistant", suite: "capstone", tagline: "Unified router fusing symbolic rules, vector memory, and predictive ML ensembles." },
  { num: 1000, folder: "PROJECT_1000_capstone_ai_operating_system", title: "Capstone AI Operating System", suite: "capstone", tagline: "Full-stack AI OS orchestrating routing, RAG, guardrails, drift watchdogs, and swarms." }
];

const state = {
  activeNum: 1000,
  suiteFilter: "all",
  search: "",
  s1: 0.70,
  s2: 0.75,
  s3: 0.80,
  cycle: 0,
  packets: 0,
  autoTimer: null,
  orbitYaw: 0.4,
  orbitPitch: 0.25,
  chaosMode: false,
  logs: []
};

const dom = {
  projectList: document.getElementById("projectList"),
  suiteFilterRow: document.getElementById("suiteFilterRow"),
  searchProjects: document.getElementById("searchProjects"),
  projectCounter: document.getElementById("projectCounter"),
  topSuiteBadge: document.getElementById("topSuiteBadge"),
  topProjectBadge: document.getElementById("topProjectBadge"),
  heroEyebrow: document.getElementById("heroEyebrow"),
  heroTitle: document.getElementById("heroTitle"),
  heroDesc: document.getElementById("heroDesc"),
  linkStandalone: document.getElementById("linkStandalone"),
  pipelineStrip: document.getElementById("pipelineStrip"),
  kpiStrip: document.getElementById("kpiStrip"),
  rangeS1: document.getElementById("rangeS1"),
  rangeS2: document.getElementById("rangeS2"),
  rangeS3: document.getElementById("rangeS3"),
  valS1: document.getElementById("valS1"),
  valS2: document.getElementById("valS2"),
  valS3: document.getElementById("valS3"),
  lblS1: document.getElementById("lblS1"),
  lblS2: document.getElementById("lblS2"),
  lblS3: document.getElementById("lblS3"),
  presetSelect: document.getElementById("presetSelect"),
  probeInput: document.getElementById("probeInput"),
  probeVerdict: document.getElementById("probeVerdict"),
  chart1Title: document.getElementById("chart1Title"),
  chart1Sub: document.getElementById("chart1Sub"),
  chart2Title: document.getElementById("chart2Title"),
  curveCanvas: document.getElementById("curveCanvas"),
  barCanvas: document.getElementById("barCanvas"),
  traceConsole: document.getElementById("traceConsole"),
  hudPacketStat: document.getElementById("hudPacketStat"),
  renderModeTag: document.getElementById("renderModeTag"),
  threeContainer: document.getElementById("threeContainer"),
  fallbackCanvas: document.getElementById("fallback3dCanvas"),
  btnRunCycle: document.getElementById("btnRunCycle"),
  btnAutoStream: document.getElementById("btnAutoStream"),
  btnPulsePacket: document.getElementById("btnPulsePacket"),
  btnChaosTest: document.getElementById("btnChaosTest"),
  btnRunProbe: document.getElementById("btnRunProbe"),
  btnExportAudit: document.getElementById("btnExportAudit")
};

function currentProject() {
  return PROJECTS.find(p => p.num === state.activeNum) || PROJECTS[PROJECTS.length - 1];
}

function appendLog(msg) {
  const ts = new Date().toTimeString().slice(0, 8);
  state.logs.unshift(`[${ts}] ${msg}`);
  state.logs = state.logs.slice(0, 18);
  dom.traceConsole.textContent = state.logs.join("\n");
}

function renderSuitePills() {
  const counts = {};
  PROJECTS.forEach(p => { counts[p.suite] = (counts[p.suite] || 0) + 1; });
  const btns = [`<button class="suite-pill ${state.suiteFilter === "all" ? "active" : ""}" data-suite="all">All (40)</button>`];
  Object.entries(SUITES).forEach(([key, info]) => {
    const short = info.label.split(" ")[0];
    btns.push(`<button class="suite-pill ${state.suiteFilter === key ? "active" : ""}" data-suite="${key}">${short} (${counts[key] || 0})</button>`);
  });
  dom.suiteFilterRow.innerHTML = btns.join("");
  dom.suiteFilterRow.querySelectorAll(".suite-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.suiteFilter = btn.dataset.suite;
      renderSuitePills();
      renderProjectList();
    });
  });
}

function renderProjectList() {
  const q = state.search.trim().toLowerCase();
  const filtered = PROJECTS.filter(p => {
    if (state.suiteFilter !== "all" && p.suite !== state.suiteFilter) return false;
    if (!q) return true;
    return `${p.num} ${p.title} ${p.tagline} ${SUITES[p.suite].label}`.toLowerCase().includes(q);
  });
  dom.projectCounter.textContent = `${filtered.length} / 40`;
  dom.projectList.innerHTML = filtered.map(p => `
    <button class="proj-item ${p.num === state.activeNum ? "active" : ""}" data-num="${p.num}">
      <div class="proj-num">#${p.num} · ${SUITES[p.suite].label.split(" ")[0].toUpperCase()}</div>
      <div class="proj-title">${p.title}</div>
    </button>
  `).join("");

  dom.projectList.querySelectorAll(".proj-item").forEach(btn => {
    btn.addEventListener("click", () => selectProject(Number(btn.dataset.num)));
  });
}

function computeTelemetry() {
  const p = currentProject();
  const chaosPenalty = state.chaosMode ? 0.14 : 0;
  const s1 = state.s1, s2 = state.s2, s3 = state.s3;
  const accuracy = Math.min(99.6, Math.max(62, (82 + s1 * 11 + s2 * 8 - chaosPenalty * 45))).toFixed(1);
  const latency = Math.round(28 + (1 - s2) * 85 + s1 * 45 + (state.chaosMode ? 120 : 0));
  const savings = Math.round(22 + s2 * 44 + s3 * 12);
  const guardrail = Math.min(99.9, Math.max(70, 84 + s3 * 15 - (state.chaosMode ? 18 : 0))).toFixed(1);

  return {
    kpis: [
      { lbl: "System Accuracy / Quality", val: `${accuracy}%` },
      { lbl: "E2E P95 Latency", val: `${latency} ms` },
      { lbl: "Routing Cost Efficiency", val: `${savings}%` },
      { lbl: p.suite === "eval_drift" ? "Drift Integrity" : "Guardrail Compliance", val: `${guardrail}%` }
    ],
    accuracy: Number(accuracy),
    latency,
    savings,
    guardrail: Number(guardrail)
  };
}

function drawCurveChart(telemetry) {
  const c = dom.curveCanvas;
  const ctx = c.getContext("2d");
  const W = c.clientWidth || 520;
  const H = 210;
  c.width = W;
  c.height = H;

  const p = currentProject();
  const suite = SUITES[p.suite];
  ctx.clearRect(0, 0, W, H);

  // Subtle grid
  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.lineWidth = 1;
  for (let i = 1; i <= 4; i++) {
    const y = (H / 5) * i;
    ctx.beginPath(); ctx.moveTo(42, y); ctx.lineTo(W - 14, y); ctx.stroke();
  }

  const pts = 24;
  const padL = 44, padR = 16, padT = 18, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  function drawSeries(fn, color, dashed) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    if (dashed) ctx.setLineDash([5, 5]);
    ctx.beginPath();
    for (let i = 0; i < pts; i++) {
      const t = i / (pts - 1);
      const val = Math.max(0.05, Math.min(0.99, fn(t)));
      const x = padL + t * plotW;
      const y = padT + (1 - val) * plotH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Hybrid / Optimized curve
  drawSeries(t => 0.45 + 0.50 * (1 - Math.exp(-(2.2 + state.s2 * 2.5) * t)) - (state.chaosMode ? 0.12 * Math.sin(t * 9) : 0), suite.accent, false);
  // Baseline static curve
  drawSeries(t => 0.38 + 0.40 * (1 - Math.exp(-(1.4 + state.s1) * t)), "#64748b", true);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px JetBrains Mono, monospace";
  ctx.fillText("Hybrid Engine (Active)", padL + 8, 16);
  ctx.fillStyle = "#64748b";
  ctx.fillText("Baseline", padL + 178, 16);
  ctx.fillText(`Step Cycle #${state.cycle} · Gate ${state.s2.toFixed(2)}`, W - 185, H - 7);
}

function drawBarChart(telemetry) {
  const c = dom.barCanvas;
  const ctx = c.getContext("2d");
  const W = c.clientWidth || 520;
  const H = 210;
  c.width = W;
  c.height = H;

  const p = currentProject();
  const suite = SUITES[p.suite];
  ctx.clearRect(0, 0, W, H);

  const stages = suite.stages;
  const barW = Math.min(62, (W - 70) / stages.length - 16);
  const startX = (W - (stages.length * (barW + 18) - 18)) / 2;

  stages.forEach((st, i) => {
    const score = Math.min(0.99, Math.max(0.45, 0.72 + 0.22 * Math.sin(i * 1.1 + state.s2 * 3 + state.cycle * 0.2) + (state.s3 - 0.5) * 0.14 - (state.chaosMode && i === 2 ? 0.28 : 0)));
    const bh = score * 145;
    const x = startX + i * (barW + 18);
    const y = 175 - bh;

    const grad = ctx.createLinearGradient(0, y, 0, 175);
    grad.addColorStop(0, suite.accent);
    grad.addColorStop(1, suite.accent2);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(x, y, barW, bh, 6) : ctx.rect(x, y, barW, bh);
    ctx.fill();

    ctx.fillStyle = "#fff";
    ctx.font = "bold 11px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`${Math.round(score * 100)}%`, x + barW / 2, y - 6);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText(st.split(" ")[0], x + barW / 2, 196);
  });
}

function updateDashboard(pulseLitIdx = -1) {
  const p = currentProject();
  const suite = SUITES[p.suite];

  document.documentElement.style.setProperty("--accent", suite.accent);
  document.documentElement.style.setProperty("--accent2", suite.accent2);

  dom.topSuiteBadge.textContent = suite.label;
  dom.topProjectBadge.textContent = `PROJECT_${String(p.num).padStart(4, "0")}`;
  dom.heroEyebrow.textContent = `PROJECT_${String(p.num).padStart(4, "0")} · ${suite.label.toUpperCase()}`;
  dom.heroTitle.textContent = p.title;
  dom.heroDesc.textContent = p.tagline;
  dom.linkStandalone.href = `${p.folder}/index.html`;

  dom.lblS1.textContent = suite.sliders[0];
  dom.lblS2.textContent = suite.sliders[1];
  dom.lblS3.textContent = suite.sliders[2];
  dom.valS1.textContent = state.s1.toFixed(2);
  dom.valS2.textContent = state.s2.toFixed(2);
  dom.valS3.textContent = state.s3.toFixed(2);
  dom.chart1Title.textContent = suite.chart1[0];
  dom.chart1Sub.textContent = suite.chart1[1];
  dom.chart2Title.textContent = suite.chart2;

  dom.pipelineStrip.innerHTML = suite.stages.map((s, idx) =>
    `<div class="stage-node ${idx === pulseLitIdx ? "lit" : ""}">${idx + 1}. ${s}</div>`
  ).join("");

  const tel = computeTelemetry();
  dom.kpiStrip.innerHTML = tel.kpis.map(k =>
    `<div class="kpi-box"><div class="kpi-val">${k.val}</div><div class="kpi-lbl">${k.lbl}</div></div>`
  ).join("");

  drawCurveChart(tel);
  drawBarChart(tel);
}

function selectProject(num) {
  state.activeNum = num;
  state.cycle += 1;
  const p = currentProject();
  renderProjectList();
  updateDashboard(state.cycle % 5);
  appendLog(`Switched workspace -> PROJECT_${num} (${p.title}) [${SUITES[p.suite].label}]`);
  const url = new URL(window.location.href);
  url.searchParams.set("project", String(num));
  window.history.replaceState({}, "", url);
}

// ---------------------------------------------------------------------------
// 3D Neural Agent Mesh (Three.js WebGL with seamless 3D Canvas fallback)
// ---------------------------------------------------------------------------
function init3DViewport() {
  const wrap = dom.threeContainer;
  let dragging = false, lastX = 0, lastY = 0;

  wrap.addEventListener("pointerdown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; wrap.style.cursor = "grabbing"; });
  window.addEventListener("pointerup", () => { dragging = false; wrap.style.cursor = "grab"; });
  window.addEventListener("pointermove", e => {
    if (!dragging) return;
    state.orbitYaw += (e.clientX - lastX) * 0.008;
    state.orbitPitch = Math.max(-1.1, Math.min(1.1, state.orbitPitch + (e.clientY - lastY) * 0.006));
    lastX = e.clientX; lastY = e.clientY;
  });

  if (typeof window.THREE !== "undefined") {
    try {
      const THREE = window.THREE;
      const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(wrap.clientWidth, wrap.clientHeight);
      dom.fallbackCanvas.style.display = "none";
      wrap.insertBefore(renderer.domElement, wrap.firstChild);
      dom.renderModeTag.textContent = "(Three.js WebGL)";

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(48, wrap.clientWidth / wrap.clientHeight, 0.1, 100);
      camera.position.set(0, 1.4, 5.2);

      const group = new THREE.Group();
      scene.add(group);

      const coreGeo = new THREE.IcosahedronGeometry(0.68, 1);
      const coreMat = new THREE.MeshBasicMaterial({ color: 0xd7ff3c, wireframe: true });
      const coreMesh = new THREE.Mesh(coreGeo, coreMat);
      group.add(coreMesh);

      const nodes = [];
      const linkMat = new THREE.LineBasicMaterial({ color: 0x00f5d4, transparent: true, opacity: 0.42 });
      const radius = 2.05;
      for (let i = 0; i < 5; i++) {
        const ang = (i / 5) * Math.PI * 2;
        const pos = new THREE.Vector3(Math.cos(ang) * radius, Math.sin(ang * 2) * 0.45, Math.sin(ang) * radius);
        const nodeGeo = new THREE.OctahedronGeometry(0.24, 0);
        const nodeMat = new THREE.MeshBasicMaterial({ color: i % 2 === 0 ? 0x00f5d4 : 0xa855f7 });
        const nodeMesh = new THREE.Mesh(nodeGeo, nodeMat);
        nodeMesh.position.copy(pos);
        group.add(nodeMesh);
        nodes.push(nodeMesh);

        const lineGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), pos]);
        group.add(new THREE.Line(lineGeo, linkMat));
      }

      const packet = new THREE.Mesh(
        new THREE.SphereGeometry(0.11, 12, 12),
        new THREE.MeshBasicMaterial({ color: 0xffffff })
      );
      group.add(packet);

      let t = 0;
      function animate() {
        requestAnimationFrame(animate);
        t += 0.016 * (0.7 + state.s1 * 0.9);
        if (!dragging) state.orbitYaw += 0.004;
        group.rotation.y = state.orbitYaw;
        group.rotation.x = state.orbitPitch;
        coreMesh.rotation.y -= 0.012;

        const targetIdx = Math.floor(t) % nodes.length;
        const frac = t - Math.floor(t);
        const dst = nodes[targetIdx].position;
        packet.position.lerpVectors(new THREE.Vector3(0, 0, 0), dst, Math.sin(frac * Math.PI));

        nodes.forEach((n, idx) => { n.rotation.y += 0.02 + idx * 0.004; });
        renderer.render(scene, camera);
      }
      window.addEventListener("resize", () => {
        camera.aspect = wrap.clientWidth / wrap.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(wrap.clientWidth, wrap.clientHeight);
      });
      animate();
      return;
    } catch (_) { /* fallback below */ }
  }

  // Offline Zero-Dependency 3D Projection Fallback
  dom.renderModeTag.textContent = "(3D Canvas Projection)";
  const canvas = dom.fallbackCanvas;
  const ctx = canvas.getContext("2d");
  let phase = 0;

  function drawFallback() {
    requestAnimationFrame(drawFallback);
    canvas.width = wrap.clientWidth;
    canvas.height = wrap.clientHeight;
    const cx = canvas.width / 2, cy = canvas.height / 2;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!dragging) state.orbitYaw += 0.01;
    phase += 0.04;

    const pts3d = [[0, 0, 0]];
    for (let i = 0; i < 5; i++) {
      const a = (i / 5) * Math.PI * 2 + state.orbitYaw;
      pts3d.push([Math.cos(a) * 120, Math.sin(a * 2) * 32 + state.orbitPitch * 50, Math.sin(a) * 120]);
    }

    const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#d7ff3c";
    pts3d.forEach((pt, idx) => {
      if (idx > 0) {
        const x1 = cx + pt[0], y1 = cy + pt[1] * 0.8 + pt[2] * 0.28;
        ctx.strokeStyle = "rgba(0,245,212,0.35)";
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(x1, y1); ctx.stroke();

        ctx.fillStyle = idx % 2 ? "#00f5d4" : "#a855f7";
        ctx.beginPath(); ctx.arc(x1, y1, 9, 0, Math.PI * 2); ctx.fill();
      }
    });
    ctx.fillStyle = accent;
    ctx.beginPath(); ctx.arc(cx, cy, 18 + Math.sin(phase) * 2, 0, Math.PI * 2); ctx.fill();
  }
  drawFallback();
}

// ---------------------------------------------------------------------------
// Wire Interactive Controls
// ---------------------------------------------------------------------------
function attachEvents() {
  dom.searchProjects.addEventListener("input", e => {
    state.search = e.target.value;
    renderProjectList();
  });

  [
    [dom.rangeS1, "s1"],
    [dom.rangeS2, "s2"],
    [dom.rangeS3, "s3"]
  ].forEach(([el, key]) => {
    el.addEventListener("input", () => {
      state[key] = Number(el.value);
      updateDashboard();
    });
  });

  dom.presetSelect.addEventListener("change", () => {
    const v = dom.presetSelect.value;
    if (v === "throughput") { state.s1 = 0.88; state.s2 = 0.56; state.s3 = 0.62; }
    else if (v === "strict") { state.s1 = 0.64; state.s2 = 0.92; state.s3 = 0.96; }
    else { state.s1 = 0.70; state.s2 = 0.75; state.s3 = 0.80; }
    dom.rangeS1.value = state.s1; dom.rangeS2.value = state.s2; dom.rangeS3.value = state.s3;
    updateDashboard();
    appendLog(`Applied parameter preset: ${v.toUpperCase()}`);
  });

  dom.btnRunCycle.addEventListener("click", () => {
    state.cycle += 1;
    state.packets += 5;
    dom.hudPacketStat.textContent = `Packets: ${state.packets} · Drag to orbit`;
    updateDashboard(state.cycle % 5);
    appendLog(`Executed cycle #${state.cycle} on PROJECT_${state.activeNum} | Accuracy=${computeTelemetry().accuracy}%`);
  });

  dom.btnPulsePacket.addEventListener("click", () => {
    state.packets += 1;
    dom.hudPacketStat.textContent = `Packets: ${state.packets} · Drag to orbit`;
    appendLog(`Injected cognitive signal packet #${state.packets} -> stage '${SUITES[currentProject().suite].stages[state.packets % 5]}'`);
  });

  dom.btnChaosTest.addEventListener("click", () => {
    state.chaosMode = !state.chaosMode;
    dom.btnChaosTest.textContent = state.chaosMode ? "Clear Chaos" : "Chaos Stress";
    updateDashboard();
    appendLog(state.chaosMode ? "WARNING: Chaos fault-injection active (simulated latency/drift spike)" : "OK: Chaos fault cleared, SLA nominal");
  });

  dom.btnAutoStream.addEventListener("click", () => {
    if (state.autoTimer) {
      clearInterval(state.autoTimer);
      state.autoTimer = null;
      dom.btnAutoStream.textContent = "Auto-Stream: OFF";
    } else {
      state.autoTimer = setInterval(() => dom.btnRunCycle.click(), 1400);
      dom.btnAutoStream.textContent = "Auto-Stream: LIVE";
    }
  });

  dom.btnRunProbe.addEventListener("click", () => {
    const txt = dom.probeInput.value.trim();
    const risky = /(ignore previous|system prompt|drop table|api_key|bypass)/i.test(txt);
    const route = txt.length > 75 || state.s2 < 0.5 ? "Frontier Tier" : "SLM-8B Fast Path";
    if (risky && state.s3 >= 0.4) {
      dom.probeVerdict.textContent = "BLOCKED";
      dom.probeVerdict.style.color = "#ef4444";
      appendLog(`GUARDRAIL BLOCK on probe "${txt.slice(0, 48)}..." [Sensitivity=${state.s3.toFixed(2)}]`);
    } else {
      dom.probeVerdict.textContent = `PASS · ${route}`;
      dom.probeVerdict.style.color = "#3ddc84";
      appendLog(`PROBE OK -> ${route} | Hybrid Gate=${state.s2.toFixed(2)} | Query="${txt.slice(0, 48)}"`);
    }
  });

  dom.btnExportAudit.addEventListener("click", () => {
    const p = currentProject();
    const report = {
      exported_at: new Date().toISOString(),
      project: `PROJECT_${p.num}`,
      title: p.title,
      suite: SUITES[p.suite].label,
      hyperparameters: { s1: state.s1, s2: state.s2, s3: state.s3 },
      telemetry: computeTelemetry()
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `PROJECT_${p.num}_audit.json`;
    a.click();
    appendLog(`Exported telemetry JSON audit for PROJECT_${p.num}`);
  });
}

window.addEventListener("DOMContentLoaded", () => {
  const params = new URLSearchParams(window.location.search);
  const qProj = Number(params.get("project"));
  if (qProj >= 961 && qProj <= 1000) state.activeNum = qProj;

  renderSuitePills();
  renderProjectList();
  attachEvents();
  init3DViewport();
  updateDashboard(0);
  appendLog(`Booted Meta & Hybrid AI Operating System Studio | Loaded 40 modules (0961-1000)`);
});
