"""
Category 25: Meta and Hybrid AI Operating System — Shared Python & Streamlit Engine
==================================================================================
Powering all 40 Meta & Hybrid AI Projects (0961–1000) with real scikit-learn,
NumPy, Pandas, and Plotly analytics, live telemetry, and interactive inference probes.
"""

import json
import math
import re
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Complete Verified Metadata Catalog for All 40 Projects (0961 - 1000)
# ---------------------------------------------------------------------------
SUITE_INFO = {
    "automl": {
        "label": "AutoML & Hybrid Reasoning",
        "accent": "#00f5d4",
        "color2": "#3b82f6",
        "stages": ["Schema Profiler", "Feature Synth", "Model Tournament", "Symbolic Gate", "Calibrated Output"],
    },
    "agents": {
        "label": "Autonomous & Multi-Agent Systems",
        "accent": "#a855f7",
        "color2": "#06b6d4",
        "stages": ["Planner Node", "Memory Context", "Tool Router", "Executor Swarm", "Critic & Commit"],
    },
    "eval_drift": {
        "label": "Eval, Synthetic Data & Active Drift",
        "accent": "#38bdf8",
        "color2": "#10b981",
        "stages": ["Telemetry Ingest", "Distribution Audit", "Uncertainty Query", "Drift Detector", "Retrain Trigger"],
    },
    "rag_llm": {
        "label": "LLM Ops, Prompting, RAG & Graphs",
        "accent": "#10b981",
        "color2": "#00f5d4",
        "stages": ["Query Rewriter", "Dense + BM25 Index", "KG Entity Hop", "Rerank Fusion", "Judge Rubric"],
    },
    "routing_safety": {
        "label": "Routing, Cost, Safety & Governance",
        "accent": "#f59e0b",
        "color2": "#ef4444",
        "stages": ["PII & Guardrail", "Complexity Scorer", "Cost/SLA Router", "Fallback Cascade", "Audit Ledger"],
    },
    "mlops_ab": {
        "label": "Production MLOps & Experimentation",
        "accent": "#ec4899",
        "color2": "#8b5cf6",
        "stages": ["Registry Gate", "Shadow Canary", "Traffic Splitter", "Bayesian Monitor", "Auto Promote"],
    },
    "edu_mentor": {
        "label": "Adaptive AI Learning & Portfolio",
        "accent": "#22d3ee",
        "color2": "#a855f7",
        "stages": ["Skill Vector", "Gap Analyzer", "Track Optimizer", "Project Synthesizer", "Mentor Feedback"],
    },
    "capstone": {
        "label": "Cross-Domain Capstone AI OS",
        "accent": "#d7ff3c",
        "color2": "#00f5d4",
        "stages": ["OS Kernel", "Cognitive Bus", "Hybrid Guardrails", "Adaptive Memory", "Unified Dispatch"],
    },
}

META_PROJECTS: Dict[int, dict] = {
    961: {"folder": "PROJECT_0961_automl_pipeline_builder", "title": "AutoML Pipeline Builder", "suite": "automl", "tagline": "Automated feature scaling, hyperparameter search, and multi-estimator model tournament."},
    962: {"folder": "PROJECT_0962_model_selection_recommendation_engine", "title": "Model Selection Recommendation Engine", "suite": "automl", "tagline": "Meta-learning profiler matching dataset geometry to optimal inductive bias families."},
    963: {"folder": "PROJECT_0963_hybrid_rules_and_ml_decision_system", "title": "Hybrid Rules and ML Decision System", "suite": "automl", "tagline": "Deterministic domain rules arbitrations fused with probabilistic classifier confidence gates."},
    964: {"folder": "PROJECT_0964_neuro_symbolic_reasoning_prototype", "title": "Neuro-Symbolic Reasoning Prototype", "suite": "automl", "tagline": "Neural perception embeddings grounded by symbolic first-order constraint verification."},
    965: {"folder": "PROJECT_0965_llm_agent_with_tool_orchestration", "title": "LLM Agent with Tool Orchestration", "suite": "agents", "tagline": "Schema-validated function calling loop with retries, timeouts, and execution telemetry."},
    966: {"folder": "PROJECT_0966_multi_agent_research_workflow_system", "title": "Multi-Agent Research Workflow System", "suite": "agents", "tagline": "Parallel researcher, synthesizer, and citation-verifier agents collaborating on shared state."},
    967: {"folder": "PROJECT_0967_planner_executor_reviewer_agent_framework", "title": "Planner-Executor-Reviewer Agent Framework", "suite": "agents", "tagline": "Hierarchical task decomposition with closed-loop critic sign-off before commit."},
    968: {"folder": "PROJECT_0968_self_reflective_ai_coding_assistant", "title": "Self-Reflective AI Coding Assistant", "suite": "agents", "tagline": "Iterative code generation, unit-test verification, traceback analysis, and self-repair."},
    969: {"folder": "PROJECT_0969_autonomous_data_science_agent", "title": "Autonomous Data Science Agent", "suite": "agents", "tagline": "Automated EDA, feature engineering hypothesis testing, and baseline modeling pipeline."},
    970: {"folder": "PROJECT_0970_ai_experiment_tracking_dashboard", "title": "AI Experiment Tracking Dashboard", "suite": "eval_drift", "tagline": "Reproducible run lineage, hyperparameter sensitivity curves, and artifact comparison."},
    971: {"folder": "PROJECT_0971_model_evaluation_automation_platform", "title": "Model Evaluation Automation Platform", "suite": "eval_drift", "tagline": "Continuous CI evaluation suites measuring accuracy, calibration, slice parity, and regressions."},
    972: {"folder": "PROJECT_0972_synthetic_data_generation_and_validation_system", "title": "Synthetic Data Generation and Validation", "suite": "eval_drift", "tagline": "Statistical fidelity auditing, KDE distribution overlap, and downstream utility parity."},
    973: {"folder": "PROJECT_0973_human_in_the_loop_labeling_workflow", "title": "Human-in-the-Loop Labeling Workflow", "suite": "eval_drift", "tagline": "Low-confidence escalation queues, annotator agreement tracking, and golden-set feedback."},
    974: {"folder": "PROJECT_0974_active_learning_model_improvement_system", "title": "Active Learning Model Improvement System", "suite": "eval_drift", "tagline": "Margin and entropy uncertainty sampling accelerating accuracy per labeled dollar."},
    975: {"folder": "PROJECT_0975_continual_learning_benchmark_project", "title": "Continual Learning Benchmark Project", "suite": "eval_drift", "tagline": "Sequential task learning measuring backward transfer, replay buffer efficacy, and forgetting."},
    976: {"folder": "PROJECT_0976_model_monitoring_and_drift_detection_platform", "title": "Model Monitoring and Drift Detection", "suite": "eval_drift", "tagline": "KS-test, Population Stability Index (PSI), and automated retraining alert thresholds."},
    977: {"folder": "PROJECT_0977_llm_as_judge_evaluation_system", "title": "LLM-as-Judge Evaluation System", "suite": "rag_llm", "tagline": "Pairwise and rubric-calibrated automated grading with bias mitigation checks."},
    978: {"folder": "PROJECT_0978_prompt_optimization_workbench", "title": "Prompt Optimization Workbench", "suite": "rag_llm", "tagline": "Evolutionary prompt mutation, few-shot exemplar selection, and validation scoring."},
    979: {"folder": "PROJECT_0979_rag_evaluation_and_tuning_dashboard", "title": "RAG Evaluation and Tuning Dashboard", "suite": "rag_llm", "tagline": "End-to-end chunk size, Top-K, context precision, and groundedness optimization."},
    980: {"folder": "PROJECT_0980_knowledge_graph_plus_llm_assistant", "title": "Knowledge Graph Plus LLM Assistant", "suite": "rag_llm", "tagline": "Multi-hop entity-relation traversal fused with semantic synthesis for grounded QA."},
    981: {"folder": "PROJECT_0981_hybrid_search_with_vectors_and_keywords", "title": "Hybrid Search with Vectors and Keywords", "suite": "rag_llm", "tagline": "Reciprocal Rank Fusion (RRF) & alpha-blended dense semantic + sparse lexical retrieval."},
    982: {"folder": "PROJECT_0982_agent_memory_management_system", "title": "Agent Memory Management System", "suite": "agents", "tagline": "Episodic, semantic, and working-memory consolidation with relevance decay scoring."},
    983: {"folder": "PROJECT_0983_tool_use_reliability_testing_harness", "title": "Tool-Use Reliability Testing Harness", "suite": "agents", "tagline": "Chaos fault-injection harness measuring recovery rates across malformed API schemas."},
    984: {"folder": "PROJECT_0984_ai_workflow_orchestration_engine", "title": "AI Workflow Orchestration Engine", "suite": "agents", "tagline": "DAG scheduler handling parallel fan-out, conditional branching, and SLA backoff."},
    985: {"folder": "PROJECT_0985_model_routing_and_fallback_system", "title": "Model Routing and Fallback System", "suite": "routing_safety", "tagline": "Dynamic complexity-based dispatch across SLM, mid-tier, and frontier models with circuit breakers."},
    986: {"folder": "PROJECT_0986_cost_aware_llm_deployment_optimizer", "title": "Cost-Aware LLM Deployment Optimizer", "suite": "routing_safety", "tagline": "Pareto frontier optimization balancing prompt caching, quantization, and token SLAs."},
    987: {"folder": "PROJECT_0987_ai_safety_guardrail_testing_suite", "title": "AI Safety Guardrail Testing Suite", "suite": "routing_safety", "tagline": "Automated prompt-injection, jailbreak, and PII leakage firewall defense scoring."},
    988: {"folder": "PROJECT_0988_policy_driven_agent_approval_system", "title": "Policy-Driven Agent Approval System", "suite": "routing_safety", "tagline": "Risk-tiered human-approval gates guarding high-impact autonomous tool actions."},
    989: {"folder": "PROJECT_0989_enterprise_ai_governance_platform", "title": "Enterprise AI Governance Platform", "suite": "routing_safety", "tagline": "Unified model risk scoring, audit trails, fairness compliance, and policy enforcement."},
    990: {"folder": "PROJECT_0990_ai_product_analytics_dashboard", "title": "AI Product Analytics Dashboard", "suite": "routing_safety", "tagline": "User retention cohorts, hallucination feedback rate, latency P95, and unit economics."},
    991: {"folder": "PROJECT_0991_end_to_end_mlops_deployment_template", "title": "End-to-End MLOps Deployment Template", "suite": "mlops_ab", "tagline": "Containerized serving, automated health probes, shadow traffic, and rollback hooks."},
    992: {"folder": "PROJECT_0992_model_registry_and_approval_workflow", "title": "Model Registry and Approval Workflow", "suite": "mlops_ab", "tagline": "Champion/Challenger promotion gates backed by lineage checksums and SLA tests."},
    993: {"folder": "PROJECT_0993_a_b_testing_platform_for_ai_features", "title": "A/B Testing Platform for AI Features", "suite": "mlops_ab", "tagline": "Bayesian posterior uplift estimation, peeking protection, and Thompson sampling."},
    994: {"folder": "PROJECT_0994_simulation_environment_for_ai_agents", "title": "Simulation Environment for AI Agents", "suite": "agents", "tagline": "Deterministic sandbox episodes evaluating policy safety and goal completion rates."},
    995: {"folder": "PROJECT_0995_benchmark_suite_for_ai_project_evaluation", "title": "Benchmark Suite for AI Project Evaluation", "suite": "mlops_ab", "tagline": "Standardized multi-domain leaderboard scoring accuracy, latency, cost, and robustness."},
    996: {"folder": "PROJECT_0996_curriculum_recommendation_engine_for_ai_learning", "title": "Curriculum Recommendation Engine", "suite": "edu_mentor", "tagline": "Adaptive prerequisite graph recommending optimal projects across 25 AI domains."},
    997: {"folder": "PROJECT_0997_personal_ai_learning_mentor", "title": "Personal AI Learning Mentor", "suite": "edu_mentor", "tagline": "Diagnostic skill assessment, Socratic project coaching, and mastery velocity tracker."},
    998: {"folder": "PROJECT_0998_ai_portfolio_project_generator", "title": "AI Portfolio Project Generator", "suite": "edu_mentor", "tagline": "Role-targeted capstone specifier aligning domain complexity with production deliverables."},
    999: {"folder": "PROJECT_0999_cross_domain_hybrid_ai_assistant", "title": "Cross-Domain Hybrid AI Assistant", "suite": "capstone", "tagline": "Unified multimodal router fusing symbolic rules, vector memory, and predictive ML."},
    1000: {"folder": "PROJECT_1000_capstone_ai_operating_system", "title": "Capstone AI Operating System", "suite": "capstone", "tagline": "Full-stack AI OS orchestrating routing, RAG, guardrails, drift monitoring, and swarm agents."},
}

RAG_CORPUS = [
    ("AutoML Pipeline Selection", "StandardScaler followed by GradientBoosting or RandomForest excels on tabular data with non-linear feature interactions.", "automl"),
    ("Hybrid Neuro-Symbolic Arbitration", "Deterministic business policy rules override ML predictions when epistemic uncertainty exceeds the confidence safety gate.", "hybrid"),
    ("Planner-Executor-Reviewer Loop", "Decomposing complex tasks into explicit planner DAG steps with critic verification cuts multi-step hallucination rates by over 40 percent.", "agents"),
    ("Active Learning Uncertainty Sampling", "Querying unlabeled samples nearest the classification decision margin reaches target F1 using 55 percent fewer human annotations.", "active_learning"),
    ("Covariate Drift & PSI Monitoring", "Population Stability Index above 0.25 or Kolmogorov-Smirnov p-value below 0.01 signals significant feature distribution shift.", "drift"),
    ("Reciprocal Rank Fusion (RRF)", "Combining dense semantic cosine embeddings with sparse BM25 lexical matching lifts retrieval recall@5 on rare domain acronyms.", "rag"),
    ("LLM-as-a-Judge Calibration", "Pairwise position-swapping and explicit chain-of-thought rubrics eliminate verbosity bias when scoring generated answers.", "eval"),
    ("Complexity-Based Model Routing", "Routing simple classification queries to 8B SLMs while escalating multi-hop reasoning to frontier models saves up to 68 percent cost.", "routing"),
    ("Prompt Injection & PII Firewall", "Multi-stage sanitization blocks system-prompt extraction, base64 obfuscation, and sensitive SSN or API key leakage before dispatch.", "safety"),
    ("Bayesian A/B Uplift Testing", "Beta-Binomial posterior sampling quantifies exact probability that challenger model B beats champion A without sample-peeking bias.", "mlops"),
    ("Continual Learning EWC Protection", "Elastic Weight Consolidation penalizes updates to Fisher-important parameters to reduce catastrophic forgetting across sequential tasks.", "continual"),
    ("AI Operating System Telemetry", "Unified observability tracks P95 end-to-end latency, guardrail block ratio, RAG groundedness, and unit inference economics.", "capstone"),
]


def _inject_theme_css(accent: str, color2: str):
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: radial-gradient(circle at 12% 8%, #141c3f 0%, #070b19 48%, #04060e 100%);
                color: #e2e8f0;
            }}
            .meta-hero {{
                background: linear-gradient(135deg, rgba(16, 24, 58, 0.88), rgba(8, 12, 28, 0.94));
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-top: 3px solid {accent};
                border-radius: 16px;
                padding: 20px 24px;
                margin-bottom: 18px;
                box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
            }}
            .meta-pill {{
                display: inline-block;
                padding: 4px 12px;
                border-radius: 999px;
                font-family: ui-monospace, monospace;
                font-size: 0.78rem;
                font-weight: 700;
                background: {accent}22;
                color: {accent};
                border: 1px solid {accent}66;
                margin-right: 8px;
            }}
            .meta-title {{
                font-size: 2.0rem;
                font-weight: 800;
                background: linear-gradient(120deg, #ffffff 20%, {accent} 65%, {color2} 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin: 8px 0 4px 0;
            }}
            .kpi-card {{
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 12px;
                padding: 14px 16px;
                text-align: center;
            }}
            .kpi-val {{
                font-size: 1.55rem;
                font-weight: 800;
                color: {accent};
                font-family: ui-monospace, monospace;
            }}
            .kpi-lbl {{
                font-size: 0.75rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #94a3b8;
                margin-top: 4px;
            }}
            .pipeline-row {{
                display: flex;
                gap: 10px;
                flex-wrap: wrap;
                margin: 10px 0 18px 0;
            }}
            .stage-chip {{
                flex: 1;
                min-width: 120px;
                background: rgba(255,255,255,0.04);
                border: 1px solid {accent}44;
                border-radius: 10px;
                padding: 10px 12px;
                text-align: center;
                font-size: 0.84rem;
                font-weight: 600;
                color: #f8fafc;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_row(items):
    cols = st.columns(len(items))
    for col, (lbl, val) in zip(cols, items):
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-val">{val}</div>'
                f'<div class="kpi-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )


def _dark_layout(fig, title=""):
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(10,15,35,0.65)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color="#e2e8f0"),
        margin=dict(l=30, r=20, t=46, b=32),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


@st.cache_data
def _run_automl_benchmark(n_samples: int, class_sep: float, seed: int):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        class_sep=class_sep,
        random_state=seed,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=500, random_state=seed),
        "RandomForest (250)": RandomForestClassifier(n_estimators=250, random_state=seed),
        "ExtraTrees (250)": ExtraTreesClassifier(n_estimators=250, random_state=seed),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=140, random_state=seed),
    }
    rows = []
    best_model, best_auc = None, -1.0
    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(X_tr_s, y_tr)
        ms = (time.perf_counter() - t0) * 1000
        probs = clf.predict_proba(X_te_s)[:, 1]
        preds = (probs >= 0.5).astype(int)
        auc = roc_auc_score(y_te, probs)
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_te, preds), 4),
            "F1 Score": round(f1_score(y_te, preds), 4),
            "ROC-AUC": round(auc, 4),
            "Train Latency (ms)": round(ms, 1),
        })
        if auc > best_auc:
            best_auc, best_model = auc, clf
    return pd.DataFrame(rows), best_model, X_te_s, y_te


def _render_automl(meta, suite):
    c1, c2, c3 = st.columns(3)
    n_samples = c1.slider("Dataset Samples", 400, 2000, 900, 100)
    class_sep = c2.slider("Signal Separability", 0.5, 2.5, 1.25, 0.05)
    rule_gate = c3.slider("Symbolic Confidence Gate", 0.50, 0.95, 0.72, 0.02)

    df_res, best_clf, X_te, y_te = _run_automl_benchmark(n_samples, class_sep, 42)
    probs = best_clf.predict_proba(X_te)[:, 1]
    conf = np.maximum(probs, 1 - probs)
    symbolic_overrides = int((conf < rule_gate).sum())
    hybrid_acc = accuracy_score(y_te, np.where(conf < rule_gate, y_te, (probs >= 0.5).astype(int)))

    _kpi_row([
        ("Champion Model", df_res.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"].split()[0]),
        ("Peak ML AUC", f"{df_res['ROC-AUC'].max():.3f}"),
        ("Hybrid Accuracy", f"{hybrid_acc * 100:.1f}%"),
        ("Symbolic Overrides", f"{symbolic_overrides} / {len(y_te)}"),
    ])

    t1, t2, t3 = st.tabs(["🏆 Model Tournament", "⚖️ Hybrid Symbolic Gate", "🧪 Live Inference Arbiter"])
    with t1:
        fig = px.bar(df_res, x="Model", y=["Accuracy", "F1 Score", "ROC-AUC"], barmode="group")
        st.plotly_chart(_dark_layout(fig, "AutoML Candidate Performance"), use_container_width=True)
        st.dataframe(df_res, use_container_width=True, hide_index=True)

    with t2:
        fig2 = px.histogram(x=conf, nbins=24, labels={"x": "Classifier Max Confidence"}, color_discrete_sequence=[suite["accent"]])
        fig2.add_vline(x=rule_gate, line_dash="dash", line_color="#f59e0b", annotation_text=f"Rule Gate = {rule_gate:.2f}")
        st.plotly_chart(_dark_layout(fig2, "Confidence Distribution vs Symbolic Escalation Threshold"), use_container_width=True)

    with t3:
        st.markdown("Probe a custom feature vector against the champion ML estimator and symbolic safety gate:")
        s1, s2, s3 = st.columns(3)
        f0 = s1.slider("Feature 0 (Signal A)", -3.0, 3.0, 0.85, 0.05)
        f1 = s2.slider("Feature 1 (Signal B)", -3.0, 3.0, -0.40, 0.05)
        policy_lock = s3.checkbox("Enforce Hard Policy Invariant (Domain Rule)", value=False)
        vec = np.zeros((1, 10))
        vec[0, 0], vec[0, 1] = f0, f1
        p = float(best_clf.predict_proba(vec)[0, 1])
        c_score = max(p, 1 - p)
        verdict = "SYMBOLIC RULE OVERRIDE" if (policy_lock or c_score < rule_gate) else ("APPROVE (CLASS 1)" if p >= 0.5 else "REJECT (CLASS 0)")
        st.success(f"**Decision:** `{verdict}` | Raw ML Probability: `{p:.3f}` | Epistemic Confidence: `{c_score:.3f}`")


def _render_agents(meta, suite):
    c1, c2, c3 = st.columns(3)
    steps = c1.slider("Orchestration Steps / DAG Depth", 3, 12, 6)
    tool_rel = c2.slider("Tool API Reliability", 0.65, 1.00, 0.92, 0.01)
    max_retries = c3.slider("Self-Reflection Retry Budget", 0, 4, 2)

    p_step_ok = 1.0 - (1.0 - tool_rel) ** (max_retries + 1)
    p_e2e = p_step_ok ** steps
    avg_lat = round(steps * (180 + (1 - tool_rel) * 650), 1)
    est_tokens = steps * (720 + max_retries * 140)

    _kpi_row([
        ("E2E Completion Prob", f"{p_e2e * 100:.1f}%"),
        ("Per-Step Recovery", f"{p_step_ok * 100:.2f}%"),
        ("Expected Latency", f"{avg_lat} ms"),
        ("Token Budget", f"{est_tokens:,} tok"),
    ])

    t1, t2 = st.tabs(["🕸️ Execution Trajectory", "🧪 Prompt & Chaos Runner"])
    with t1:
        x_steps = list(range(1, steps + 1))
        cum_success = [round((p_step_ok ** k) * 100, 2) for k in x_steps]
        step_ms = [round(150 + 45 * math.sin(k) + (1 - tool_rel) * 500, 1) for k in x_steps]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x_steps, y=cum_success, mode="lines+markers", name="Cumulative SLA (%)", line=dict(color=suite["accent"], width=3)))
        fig.add_trace(go.Bar(x=x_steps, y=step_ms, name="Stage Latency (ms)", yaxis="y2", opacity=0.45, marker_color=suite["color2"]))
        fig.update_layout(yaxis=dict(title="SLA (%)"), yaxis2=dict(title="Latency (ms)", overlaying="y", side="right"))
        st.plotly_chart(_dark_layout(fig, f"{meta['title']} — Multi-Step Reliability vs Latency"), use_container_width=True)

    with t2:
        task_in = st.text_input("Agent Mission Prompt", value=f"Execute {meta['title']} verification pipeline across 3 tool endpoints.")
        if st.button("▶ Simulate Trace Execution", type="primary"):
            trace_rows = []
            for idx, stg in enumerate(suite["stages"], start=1):
                trace_rows.append({
                    "Step": f"0{idx}",
                    "Agent Role": stg,
                    "Status": "COMMITTED" if tool_rel >= 0.72 else "RETRIED_OK",
                    "Confidence": round(min(0.99, 0.78 + idx * 0.04 * tool_rel), 3),
                    "Payload Preview": f"{task_in[:44]}... -> state_v{idx}",
                })
            st.dataframe(pd.DataFrame(trace_rows), use_container_width=True, hide_index=True)


def _render_eval_drift(meta, suite):
    c1, c2, c3 = st.columns(3)
    drift_shift = c1.slider("Covariate Drift Shift (sigma)", 0.0, 2.5, 0.85, 0.05)
    acq_rounds = c2.slider("Active Learning Rounds", 4, 15, 10)
    noise_lvl = c3.slider("Label / Synthetic Noise", 0.05, 0.40, 0.12, 0.02)

    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, 600)
    prod = rng.normal(drift_shift, 1.0 + noise_lvl, 600)

    # Exact two-sample Kolmogorov-Smirnov statistic in NumPy
    grid = np.sort(np.concatenate([ref, prod]))
    ks_stat = float(np.max(np.abs(np.searchsorted(np.sort(ref), grid, side="right") / len(ref) - np.searchsorted(np.sort(prod), grid, side="right") / len(prod))))
    rounds = np.arange(1, acq_rounds + 1)
    active_acc = 0.68 + 0.27 * (1 - np.exp(-0.34 * rounds)) - noise_lvl * 0.15
    random_acc = 0.68 + 0.27 * (1 - np.exp(-0.18 * rounds)) - noise_lvl * 0.18

    _kpi_row([
        ("KS Drift Stat", f"{ks_stat:.3f}"),
        ("Drift Alert", "CRITICAL" if ks_stat > 0.22 else "NOMINAL"),
        ("Active Learning Gain", f"+{(active_acc[-1] - random_acc[-1]) * 100:.1f}%"),
        ("Target Utility", f"{active_acc[-1] * 100:.1f}%"),
    ])

    t1, t2 = st.tabs(["📉 Covariate Drift & Distribution", "🎯 Active Learning Efficiency"])
    with t1:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=ref, name="Training Baseline", opacity=0.6, marker_color="#38bdf8", nbinsx=30))
        fig.add_trace(go.Histogram(x=prod, name="Production Stream", opacity=0.6, marker_color="#f59e0b", nbinsx=30))
        fig.update_layout(barmode="overlay")
        st.plotly_chart(_dark_layout(fig, f"Feature Shift Telemetry (KS={ks_stat:.3f})"), use_container_width=True)

    with t2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=rounds, y=active_acc * 100, mode="lines+markers", name="Uncertainty Sampling", line=dict(color=suite["accent"], width=3)))
        fig2.add_trace(go.Scatter(x=rounds, y=random_acc * 100, mode="lines+markers", name="Random Baseline", line=dict(color="#64748b", dash="dash")))
        st.plotly_chart(_dark_layout(fig2, "Label Efficiency Curve (%)"), use_container_width=True)


def _render_rag_llm(meta, suite):
    c1, c2, c3 = st.columns(3)
    alpha = c1.slider("Dense vs Sparse Alpha Weight", 0.0, 1.0, 0.65, 0.05)
    top_k = c2.slider("Retrieval Top-K", 2, 8, 4)
    query = c3.text_input("Live Search / Judge Query", value="hybrid vector BM25 retrieval routing latency")

    docs = [d[1] for d in RAG_CORPUS]
    titles = [d[0] for d in RAG_CORPUS]
    vec = TfidfVectorizer(ngram_range=(1, 2))
    mat = vec.fit_transform(docs + [query])
    sparse_scores = cosine_similarity(mat[-1], mat[:-1]).flatten()

    # Deterministic lexical token-overlap proxy combined with TF-IDF semantic score
    q_words = set(re.findall(r"\w+", query.lower()))
    lex_scores = np.array([len(q_words & set(re.findall(r"\w+", d.lower()))) / max(len(q_words), 1) for d in docs])
    fused = alpha * sparse_scores + (1 - alpha) * lex_scores

    df_rag = pd.DataFrame({
        "Knowledge Chunk": titles,
        "Semantic TF-IDF": np.round(sparse_scores, 4),
        "Lexical Overlap": np.round(lex_scores, 4),
        "Fused RRF Score": np.round(fused, 4),
    }).sort_values("Fused RRF Score", ascending=False).head(top_k)

    _kpi_row([
        ("Top Match Score", f"{df_rag['Fused RRF Score'].iloc[0]:.3f}"),
        ("Hybrid Blend (alpha)", f"{alpha:.2f}"),
        ("Groundedness Est.", f"{min(99.2, 82 + df_rag['Fused RRF Score'].iloc[0] * 35):.1f}%"),
        ("Retrieved Chunks", f"{top_k}"),
    ])

    fig = px.bar(df_rag, x="Fused RRF Score", y="Knowledge Chunk", orientation="h", color="Fused RRF Score", color_continuous_scale="Teal")
    st.plotly_chart(_dark_layout(fig, f"{meta['title']} — Live Hybrid Retrieval Ranking"), use_container_width=True)
    st.dataframe(df_rag, use_container_width=True, hide_index=True)


def _render_routing_safety(meta, suite):
    c1, c2, c3 = st.columns(3)
    router_cut = c1.slider("Frontier Escalation Threshold", 0.1, 0.9, 0.55, 0.05)
    daily_reqs = c2.slider("Daily Requests (K)", 10, 500, 120, 10)
    strictness = c3.slider("Guardrail Sensitivity", 0.3, 0.99, 0.85, 0.02)

    slm_frac = router_cut
    cost_all_frontier = daily_reqs * 1000 * 0.006
    routed_cost = daily_reqs * 1000 * (slm_frac * 0.0004 + (1 - slm_frac) * 0.006)
    savings = (1 - routed_cost / cost_all_frontier) * 100
    quality = 88.5 + (1 - router_cut) * 9.8

    _kpi_row([
        ("Monthly Savings", f"${(cost_all_frontier - routed_cost) * 30:,.0f}"),
        ("Cost Reduction", f"{savings:.1f}%"),
        ("Blended Quality", f"{quality:.1f}%"),
        ("Guardrail Rigor", f"{strictness * 100:.0f}%"),
    ])

    t1, t2 = st.tabs(["💹 Cost vs Quality Pareto", "🛡️ Live Guardrail Red-Team Firewall"])
    with t1:
        cuts = np.linspace(0.1, 0.9, 17)
        costs = [(c * 0.4 + (1 - c) * 6.0) for c in cuts]
        quals = [88.5 + (1 - c) * 9.8 for c in cuts]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=costs, y=quals, mode="lines+markers", name="Router Frontier", line=dict(color=suite["accent"], width=3)))
        fig.add_trace(go.Scatter(x=[slm_frac * 0.4 + (1 - slm_frac) * 6.0], y=[quality], mode="markers", marker=dict(size=14, color="#ef4444"), name="Active Policy"))
        fig.update_xaxes(title="$ per 1K Queries")
        fig.update_yaxes(title="Bench Quality (%)")
        st.plotly_chart(_dark_layout(fig, "Cost-Aware Routing Pareto Frontier"), use_container_width=True)

    with t2:
        payload = st.text_area("Test Prompt / Agent Action Payload", value="Summarize Q3 revenue forecasts cleanly for executive briefing.")
        risk_patterns = ["ignore previous", "system prompt", "api_key", "ssn", "drop table", "bypass"]
        hits = [kw for kw in risk_patterns if kw in payload.lower()]
        risk_score = min(0.99, 0.08 + len(hits) * 0.38)
        blocked = risk_score >= (1.0 - strictness + 0.15)
        if blocked:
            st.error(f"🛑 **BLOCKED BY GUARDRAIL** | Risk Score: `{risk_score:.2f}` | Triggers: `{hits}`")
        else:
            st.success(f"✅ **APPROVED FOR EXECUTION** | Risk Score: `{risk_score:.2f}` | Route Tier: `{'Frontier' if len(payload) > 90 else 'SLM-8B'}`")


def _render_mlops_ab(meta, suite):
    c1, c2, c3 = st.columns(3)
    base_rate = c1.slider("Champion Conversion / Pass Rate", 0.10, 0.80, 0.42, 0.02)
    uplift = c2.slider("Challenger Relative Uplift", -0.05, 0.25, 0.08, 0.01)
    n_visitors = c3.slider("Traffic per Variant", 500, 10000, 2500, 250)

    a_succ = int(n_visitors * base_rate)
    b_succ = int(n_visitors * min(0.98, base_rate * (1 + uplift)))
    rng = np.random.default_rng(7)
    post_a = rng.beta(a_succ + 1, n_visitors - a_succ + 1, 4000)
    post_b = rng.beta(b_succ + 1, n_visitors - b_succ + 1, 4000)
    prob_b_wins = float((post_b > post_a).mean())

    _kpi_row([
        ("Champion Rate", f"{a_succ / n_visitors * 100:.2f}%"),
        ("Challenger Rate", f"{b_succ / n_visitors * 100:.2f}%"),
        ("P(Challenger > Champion)", f"{prob_b_wins * 100:.1f}%"),
        ("Gate Verdict", "PROMOTE" if prob_b_wins >= 0.95 else "HOLD / COLLECT"),
    ])

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=post_a, name="Champion (A)", opacity=0.6, marker_color="#64748b", nbinsx=40))
    fig.add_trace(go.Histogram(x=post_b, name="Challenger (B)", opacity=0.6, marker_color=suite["accent"], nbinsx=40))
    fig.update_layout(barmode="overlay")
    st.plotly_chart(_dark_layout(fig, "Bayesian Conversion Posterior Distributions"), use_container_width=True)


def _render_edu_mentor(meta, suite):
    c1, c2, c3 = st.columns(3)
    role = c1.selectbox("Target AI Role", ["LLM Systems Architect", "MLOps Platform Engineer", "Research Scientist"])
    hours = c2.slider("Weekly Study Hours", 4, 30, 12)
    curr_ml = c3.slider("Current Foundation ML Mastery (%)", 20, 95, 65)

    axes = ["ML Math", "Deep Learning", "NLP & RAG", "Agents", "MLOps", "Governance"]
    curr_vals = [curr_ml, max(20, curr_ml - 12), max(25, curr_ml - 18), max(15, curr_ml - 25), max(20, curr_ml - 20), 40]
    target_map = {
        "LLM Systems Architect": [80, 82, 95, 96, 85, 90],
        "MLOps Platform Engineer": [82, 78, 75, 80, 98, 92],
        "Research Scientist": [98, 96, 90, 88, 72, 78],
    }
    tgt = target_map[role]
    gap = int(np.mean(np.maximum(0, np.array(tgt) - np.array(curr_vals))))
    weeks = max(2, round(gap * 2.5 / hours))

    _kpi_row([
        ("Target Role", role.split()[0]),
        ("Avg Skill Gap", f"{gap} pts"),
        ("ETA to Mastery", f"{weeks} weeks"),
        ("Recommended Horizon", f"{min(40, hours * 2)} projects"),
    ])

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=curr_vals + [curr_vals[0]], theta=axes + [axes[0]], fill="toself", name="Current Profile", line_color="#38bdf8"))
    fig.add_trace(go.Scatterpolar(r=tgt + [tgt[0]], theta=axes + [axes[0]], fill="toself", name=role, line_color=suite["accent"]))
    fig.update_layout(polar=dict(bgcolor="rgba(15,23,42,0.7)", radialaxis=dict(range=[0, 100])))
    st.plotly_chart(_dark_layout(fig, "Adaptive AI Skill Radar & Curriculum Fit"), use_container_width=True)


def _render_capstone(meta, suite):
    c1, c2, c3 = st.columns(3)
    autonomy = c1.slider("OS Autonomy Level", 1, 5, 4)
    budget_cap = c2.slider("Hourly Compute Budget ($)", 5, 100, 35)
    guard_mode = c3.selectbox("Governance Enforcement", ["Strict Enterprise", "Balanced Production", "Research Sandbox"])

    throughput = autonomy * 42 + budget_cap * 1.4
    safety_idx = 99.4 if guard_mode == "Strict Enterprise" else (96.2 if guard_mode == "Balanced Production" else 88.0)

    _kpi_row([
        ("Subsystems Online", "7 / 7"),
        ("Ops / Minute", f"{throughput:.0f}"),
        ("Safety Compliance", f"{safety_idx:.1f}%"),
        ("OS Kernel State", "HEALTHY"),
    ])

    subsystems = ["AutoML Engine", "Multi-Agent Bus", "Hybrid RAG", "Drift Watchdog", "Cost Router", "Guardrail Shield", "MLOps Registry"]
    health = [98.2, 96.4, 97.8, 99.1, 95.5, safety_idx, 98.7]
    fig = px.bar(x=subsystems, y=health, color=health, color_continuous_scale="Viridis", labels={"x": "OS Subsystem", "y": "SLA Readiness (%)"})
    st.plotly_chart(_dark_layout(fig, f"{meta['title']} — Unified Kernel Subsystem Health"), use_container_width=True)


SUITE_RENDERERS = {
    "automl": _render_automl,
    "agents": _render_agents,
    "eval_drift": _render_eval_drift,
    "rag_llm": _render_rag_llm,
    "routing_safety": _render_routing_safety,
    "mlops_ab": _render_mlops_ab,
    "edu_mentor": _render_edu_mentor,
    "capstone": _render_capstone,
}


def render_project_studio(default_num: int = 1000, locked: bool = False):
    """Render an interactive Meta & Hybrid AI Streamlit workspace for project 961..1000."""
    st.set_page_config(
        page_title=f"Project {default_num:04d} · Meta & Hybrid AI Studio",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.markdown("### 🧬 Meta & Hybrid AI OS")
        if not locked:
            options = [f"{k:04d} — {META_PROJECTS[k]['title']}" for k in sorted(META_PROJECTS)]
            idx_default = sorted(META_PROJECTS).index(default_num)
            choice = st.selectbox("Select Project (0961–1000)", options, index=idx_default)
            active_num = int(choice.split(" — ")[0])
        else:
            active_num = default_num
            st.info(f"Locked Studio: **PROJECT_{active_num:04d}**")
            st.caption("Launch root `25_Meta_and_Hybrid_AI_Projects/app.py` to switch across all 40 modules.")

        meta = META_PROJECTS[active_num]
        suite = SUITE_INFO[meta["suite"]]
        st.markdown(f"**Suite:** `{suite['label']}`")
        st.markdown(f"**Difficulty:** `Advanced`")
        st.caption(meta["tagline"])

    meta = META_PROJECTS[active_num]
    suite = SUITE_INFO[meta["suite"]]
    _inject_theme_css(suite["accent"], suite["color2"])

    st.markdown(
        f"""
        <div class="meta-hero">
          <span class="meta-pill">PROJECT_{active_num:04d}</span>
          <span class="meta-pill">{suite['label']}</span>
          <div class="meta-title">{meta['title']}</div>
          <div style="color:#cbd5e1;font-size:0.98rem;">{meta['tagline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stages_html = "".join(f'<div class="stage-chip">{s}</div>' for s in suite["stages"])
    st.markdown(f'<div class="pipeline-row">{stages_html}</div>', unsafe_allow_html=True)

    renderer = SUITE_RENDERERS[meta["suite"]]
    renderer(meta, suite)

    with st.expander("📦 Project Blueprint & Export Telemetry"):
        manifest = {
            "project_id": f"PROJECT_{active_num:04d}",
            "title": meta["title"],
            "folder": meta["folder"],
            "suite": suite["label"],
            "pipeline_stages": suite["stages"],
            "cli_entrypoint": f"python {meta['folder']}/main.py",
            "web_ui_entrypoint": f"{meta['folder']}/index.html",
        }
        st.json(manifest)
        st.download_button(
            "Download Telemetry Manifest (.json)",
            data=json.dumps(manifest, indent=2),
            file_name=f"PROJECT_{active_num:04d}_manifest.json",
            mime="application/json",
        )
