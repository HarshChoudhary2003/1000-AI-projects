"""Core computational & Streamlit studio engine for Category 20: Edge AI & IoT (0761-0800)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import streamlit as st

SUITES = {
    "tinyml_quant": {
        "label": "TinyML & Quantization",
        "accent": "#f59e0b",
        "stages": ["Architecture", "FP32 Baseline", "INT8 Quantize", "Prune Sparsity", "MCU Deploy"],
    },
    "edge_vision": {
        "label": "Edge Vision & Camera",
        "accent": "#06b6d4",
        "stages": ["Capture", "Preprocess", "Backbone Inference", "NMS Filter", "ROI Telemetry"],
    },
    "iot_telemetry": {
        "label": "Sensor Telemetry & FFT",
        "accent": "#10b981",
        "stages": ["Sample Window", "Noise Filter", "FFT / Feature", "Anomaly Gate", "RUL Alert"],
    },
    "edge_audio": {
        "label": "Low-Power Audio & KWS",
        "accent": "#a855f7",
        "stages": ["PCM Capture", "VAD Gate", "MFCC Frames", "Depthwise CNN", "Wake Trigger"],
    },
    "energy_grid": {
        "label": "Energy & Battery Control",
        "accent": "#22c55e",
        "stages": ["Tariff Read", "Load Forecast", "MPC Optimize", "Battery Schedule", "Dispatch"],
    },
    "federated_ops": {
        "label": "Federated Learning & Ops",
        "accent": "#6366f1",
        "stages": ["Client Train", "DP Clipping", "FedAvg Merge", "OTA Canary", "Twin Sync"],
    },
}

CAT20_PROJECTS = {
    761: {"folder": "PROJECT_0761_tinyml_image_classifier_on_microcontroller", "title": "TinyML Image Classifier on Microcontroller", "suite": "tinyml_quant", "tagline": "Ultra-compact SRAM-bounded INT8 image classification for Cortex-M microcontrollers"},
    762: {"folder": "PROJECT_0762_edge_speech_command_recognition_system", "title": "Edge Speech Command Recognition System", "suite": "edge_audio", "tagline": "Low-footprint MFCC depthwise-separable keyword spotting with VAD gating"},
    763: {"folder": "PROJECT_0763_iot_sensor_anomaly_detection_model", "title": "IoT Sensor Anomaly Detection Model", "suite": "iot_telemetry", "tagline": "Streaming EWMA and Isolation Forest drift & spike detection on sensor buses"},
    764: {"folder": "PROJECT_0764_smart_home_energy_optimization_system", "title": "Smart Home Energy Optimization System", "suite": "energy_grid", "tagline": "Time-of-use tariff scheduling and battery peak-shaving controller"},
    765: {"folder": "PROJECT_0765_predictive_maintenance_for_iot_machines", "title": "Predictive Maintenance for IoT Machines", "suite": "iot_telemetry", "tagline": "Rotary machine vibration harmonic tracking and Remaining Useful Life estimation"},
    766: {"folder": "PROJECT_0766_edge_ai_traffic_monitoring_device", "title": "Edge AI Traffic Monitoring Device", "suite": "edge_vision", "tagline": "Real-time multi-lane vehicle detection, NMS filtering & flow throughput estimation"},
    767: {"folder": "PROJECT_0767_real_time_fall_detection_on_wearable_sensors", "title": "Real-Time Fall Detection on Wearable Sensors", "suite": "iot_telemetry", "tagline": "Tri-axial accelerometer magnitude G-force impact and posture recovery classifier"},
    768: {"folder": "PROJECT_0768_smart_agriculture_soil_monitoring_assistant", "title": "Smart Agriculture Soil Monitoring Assistant", "suite": "iot_telemetry", "tagline": "LoRaWAN volumetric soil moisture, EC salinity, and irrigation trigger telemetry"},
    769: {"folder": "PROJECT_0769_iot_water_quality_prediction_system", "title": "IoT Water Quality Prediction System", "suite": "iot_telemetry", "tagline": "Continuous pH, turbidity, dissolved oxygen, and contamination alert pipeline"},
    770: {"folder": "PROJECT_0770_industrial_vibration_anomaly_detector", "title": "Industrial Vibration Anomaly Detector", "suite": "iot_telemetry", "tagline": "High-frequency FFT bearing fault harmonic detector for factory motors"},
    771: {"folder": "PROJECT_0771_edge_object_detection_with_quantized_models", "title": "Edge Object Detection with Quantized Models", "suite": "tinyml_quant", "tagline": "Post-training INT8 calibration vs mAP/latency tradeoff profiler"},
    772: {"folder": "PROJECT_0772_model_pruning_for_mobile_deployment", "title": "Model Pruning for Mobile Deployment", "suite": "tinyml_quant", "tagline": "Structured channel sparsity pruning with SRAM compression & accuracy recovery"},
    773: {"folder": "PROJECT_0773_onnx_model_deployment_pipeline", "title": "ONNX Model Deployment Pipeline", "suite": "tinyml_quant", "tagline": "Graph operator fusion, execution provider benchmarking & latency profiling"},
    774: {"folder": "PROJECT_0774_tensorflow_lite_image_recognition_app", "title": "TensorFlow Lite Image Recognition App", "suite": "tinyml_quant", "tagline": "Mobile TFLite Delegate inference with real-time pixel classification grid"},
    775: {"folder": "PROJECT_0775_edge_ai_latency_benchmark_tool", "title": "Edge AI Latency Benchmark Tool", "suite": "tinyml_quant", "tagline": "Cross-hardware p50/p95 inference latency & TOPS/W efficiency comparison"},
    776: {"folder": "PROJECT_0776_federated_learning_for_iot_devices", "title": "Federated Learning for IoT Devices", "suite": "federated_ops", "tagline": "Decentralized FedAvg aggregation across non-IID edge client partitions"},
    777: {"folder": "PROJECT_0777_privacy_preserving_edge_analytics_system", "title": "Privacy-Preserving Edge Analytics System", "suite": "federated_ops", "tagline": "Local Differential Privacy (epsilon-delta) gradient clipping & noise calibration"},
    778: {"folder": "PROJECT_0778_smart_camera_occupancy_detector", "title": "Smart Camera Occupancy Detector", "suite": "edge_vision", "tagline": "On-device anonymous bounding-box headcount & zone utilization analytics"},
    779: {"folder": "PROJECT_0779_retail_shelf_monitoring_edge_system", "title": "Retail Shelf Monitoring Edge System", "suite": "edge_vision", "tagline": "Stockout gap detection and planogram compliance vision inspection"},
    780: {"folder": "PROJECT_0780_edge_ai_wildlife_monitoring_camera", "title": "Edge AI Wildlife Monitoring Camera", "suite": "edge_vision", "tagline": "Solar camera-trap species classification with low-power motion wake trigger"},
    781: {"folder": "PROJECT_0781_battery_aware_ai_inference_scheduler", "title": "Battery-Aware AI Inference Scheduler", "suite": "energy_grid", "tagline": "Dynamic DVFS duty-cycle throttling to guarantee multi-day edge battery autonomy"},
    782: {"folder": "PROJECT_0782_sensor_fusion_for_wearable_health_monitoring", "title": "Sensor Fusion for Wearable Health Monitoring", "suite": "iot_telemetry", "tagline": "Complementary Kalman fusion across PPG heart-rate & IMU motion artifacts"},
    783: {"folder": "PROJECT_0783_predictive_hvac_control_system", "title": "Predictive HVAC Control System", "suite": "energy_grid", "tagline": "Thermal inertia MPC cooling control minimizing peak demand energy draw"},
    784: {"folder": "PROJECT_0784_smart_parking_availability_detector", "title": "Smart Parking Availability Detector", "suite": "edge_vision", "tagline": "Real-time overhead lot stall occupancy ROI detection and vacancy counter"},
    785: {"folder": "PROJECT_0785_iot_device_failure_prediction_model", "title": "IoT Device Failure Prediction Model", "suite": "iot_telemetry", "tagline": "Thermal & voltage wear indicator modeling for edge node fleet health"},
    786: {"folder": "PROJECT_0786_edge_based_license_plate_recognition", "title": "Edge-Based License Plate Recognition", "suite": "edge_vision", "tagline": "Two-stage plate localization & compact CRNN character confidence decoding"},
    787: {"folder": "PROJECT_0787_anomaly_detection_for_smart_meters", "title": "Anomaly Detection for Smart Meters", "suite": "iot_telemetry", "tagline": "Real-time load disaggregation & harmonic/tamper anomaly detection on AMI grids"},
    788: {"folder": "PROJECT_0788_drone_edge_vision_inspection_system", "title": "Drone Edge Vision Inspection System", "suite": "edge_vision", "tagline": "Onboard UAV structural crack localization with thermal hotspot overlay"},
    789: {"folder": "PROJECT_0789_mobile_plant_disease_detection_app", "title": "Mobile Plant Disease Detection App", "suite": "edge_vision", "tagline": "Offline foliar chlorosis & blight lesion segmentation for field agronomists"},
    790: {"folder": "PROJECT_0790_edge_ai_gesture_recognition_interface", "title": "Edge AI Gesture Recognition Interface", "suite": "iot_telemetry", "tagline": "6-DoF IMU temporal gesture waveform classification & latency gating"},
    791: {"folder": "PROJECT_0791_low_power_keyword_spotting_device", "title": "Low-Power Keyword Spotting Device", "suite": "edge_audio", "tagline": "Sub-milliwatt always-on audio DSP front-end and wake-word trigger console"},
    792: {"folder": "PROJECT_0792_adaptive_model_update_system_for_edge_devices", "title": "Adaptive Model Update System for Edge Devices", "suite": "federated_ops", "tagline": "Canary OTA firmware rollout, drift rollback gates & shadow validation"},
    793: {"folder": "PROJECT_0793_edge_ai_security_monitoring_system", "title": "Edge AI Security Monitoring System", "suite": "federated_ops", "tagline": "Lightweight MQTT packet anomaly & intrusion detection at the IoT gateway"},
    794: {"folder": "PROJECT_0794_iot_data_quality_validation_pipeline", "title": "IoT Data Quality Validation Pipeline", "suite": "iot_telemetry", "tagline": "Schema, stuck-sensor flatline, dropout & out-of-range telemetry sanitizer"},
    795: {"folder": "PROJECT_0795_streaming_sensor_dashboard_with_alerts", "title": "Streaming Sensor Dashboard with Alerts", "suite": "iot_telemetry", "tagline": "Live sliding-window edge telemetry stream with multi-severity threshold rules"},
    796: {"folder": "PROJECT_0796_digital_twin_for_iot_operations", "title": "Digital Twin for IoT Operations", "suite": "federated_ops", "tagline": "Synchronized fleet state mirror tracking RTT, thermal headroom & anomaly nodes"},
    797: {"folder": "PROJECT_0797_edge_ai_deployment_automation_toolkit", "title": "Edge AI Deployment Automation Toolkit", "suite": "tinyml_quant", "tagline": "Automated export-quantize-verify CI matrix across heterogeneous edge targets"},
    798: {"folder": "PROJECT_0798_real_time_industrial_defect_detector", "title": "Real-Time Industrial Defect Detector", "suite": "edge_vision", "tagline": "High-speed conveyor surface defect & solder bridge inspection ROI viewer"},
    799: {"folder": "PROJECT_0799_smart_city_environmental_monitoring_system", "title": "Smart City Environmental Monitoring System", "suite": "energy_grid", "tagline": "Distributed PM2.5 / NO2 / dB urban microclimate & traffic dispatch optimizer"},
    800: {"folder": "PROJECT_0800_end_to_end_edge_ai_operations_platform", "title": "End-to-End Edge AI Operations Platform", "suite": "federated_ops", "tagline": "Unified fleet orchestration, FedAvg rounds, security IDS & hardware telemetry OS"},
}


@st.cache_data
def _simulate_quantization_grid(base_params_k: int, sparsity: float, bitwidth: int):
    """Compute realistic accuracy, SRAM footprint (KB), and latency (ms) across compression settings."""
    bytes_per_param = bitwidth / 8.0
    effective_params = base_params_k * 1000.0 * (1.0 - sparsity * 0.88)
    sram_kb = (effective_params * bytes_per_param) / 1024.0 + 42.0  # + activation arena
    simd_speedup = {32: 1.0, 16: 1.8, 8: 3.4, 4: 4.9}[bitwidth]
    latency_ms = max(1.4, (base_params_k * 0.085) * (1.0 - 0.62 * sparsity) / simd_speedup)
    q_drop = {32: 0.0, 16: 0.002, 8: 0.009, 4: 0.042}[bitwidth]
    p_drop = 0.14 * (sparsity ** 2.3)
    acc = max(0.55, 0.945 - q_drop - p_drop)
    return {"sram_kb": round(sram_kb, 1), "latency_ms": round(latency_ms, 2), "accuracy": round(acc, 4)}


@st.cache_data
def _train_anomaly_detector(contamination: float, fault_amp: float):
    """Train real IsolationForest + LogisticRegression on multi-sensor telemetry."""
    rng = np.random.default_rng(763)
    normal = rng.normal([45.0, 0.35, 1.2, 62.0], [3.5, 0.08, 0.25, 4.0], size=(420, 4))
    n_anom = max(15, int(420 * contamination))
    anom = rng.normal([45.0 + 18 * fault_amp, 0.35 + 0.9 * fault_amp, 1.2 + 1.5 * fault_amp, 62.0 - 10 * fault_amp], [6.0, 0.2, 0.4, 6.0], size=(n_anom, 4))
    X = np.vstack([normal, anom])
    y = np.hstack([np.zeros(len(normal), dtype=int), np.ones(len(anom), dtype=int)])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    iso = IsolationForest(contamination=contamination, random_state=42).fit(X_tr)
    lr = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, lr.predict_proba(X_te)[:, 1])
    return {"auc": float(auc), "iso_rate": float((iso.predict(X_te) == -1).mean()), "X_te": X_te, "y_te": y_te}


def _plot_dark(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(10, 15, 28, 0.85)",
        plot_bgcolor="rgba(15, 23, 42, 0.72)",
        height=height,
        margin=dict(l=38, r=20, t=42, b=36),
    )
    return fig


def _render_tinyml(meta: dict, suite: dict) -> None:
    c1, c2, c3 = st.columns(3)
    target = c1.selectbox("Edge Hardware Target", ["Cortex-M4 (256 KB SRAM)", "ESP32-S3 (512 KB)", "Raspberry Pi 4 (4 GB)", "Jetson Orin Nano"])
    bitwidth = c2.select_slider("Quantization Precision", options=[32, 16, 8, 4], value=8, format_func=lambda b: f"INT{b}" if b < 16 else f"FP{b}")
    sparsity = c3.slider("Pruning Sparsity", 0.0, 0.85, 0.35, 0.05)
    params_k = st.slider("Model Size (K Parameters)", 40, 800, 180, 20)

    res = _simulate_quantization_grid(params_k, sparsity, bitwidth)
    budget = {"Cortex-M4 (256 KB SRAM)": 256.0, "ESP32-S3 (512 KB)": 512.0, "Raspberry Pi 4 (4 GB)": 4096.0, "Jetson Orin Nano": 8192.0}[target]
    fits = res["sram_kb"] <= budget

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("SRAM Arena", f"{res['sram_kb']:.1f} KB", "FITS" if fits else "OVERFLOW")
    k2.metric("Inference Latency", f"{res['latency_ms']:.2f} ms")
    k3.metric("Quantized Accuracy", f"{res['accuracy']:.1%}")
    k4.metric("Throughput", f"{1000.0 / res['latency_ms']:.0f} FPS")

    pts = [(_b, _simulate_quantization_grid(params_k, s, _b)) for _b in [32, 16, 8, 4] for s in [0.0, 0.25, 0.5, 0.75]]
    fig = go.Figure()
    for _b, col in [(32, "#94a3b8"), (16, "#38bdf8"), (8, "#f59e0b"), (4, "#f43f5e")]:
        sub = [p[1] for p in pts if p[0] == _b]
        fig.add_trace(go.Scatter(x=[s["latency_ms"] for s in sub], y=[s["accuracy"] * 100 for s in sub], mode="lines+markers", name=f"Precision {_b}-bit", line=dict(color=col, width=2.5)))
    fig.add_trace(go.Scatter(x=[res["latency_ms"]], y=[res["accuracy"] * 100], mode="markers", marker=dict(size=14, color="#22c55e", symbol="star"), name="Current Config"))
    fig.update_layout(title="Pareto Frontier: Inference Latency (ms) vs Top-1 Accuracy (%)", xaxis_title="Latency (ms)", yaxis_title="Accuracy (%)")
    st.plotly_chart(_plot_dark(fig), use_container_width=True)


def _render_iot_fft(meta: dict, suite: dict) -> None:
    c1, c2, c3 = st.columns(3)
    rpm = c1.slider("Motor / Sensor Cadence (RPM)", 600, 3600, 1800, 100)
    fault = c2.slider("Bearing Fault Harmonic Severity", 0.0, 2.0, 0.8, 0.1)
    contam = c3.slider("Expected Anomaly Rate", 0.02, 0.20, 0.06, 0.01)

    t = np.linspace(0, 1.0, 512, endpoint=False)
    f1 = rpm / 60.0
    bpfo = f1 * 3.15
    rng = np.random.default_rng(770)
    sig = 1.0 * np.sin(2 * np.pi * f1 * t) + fault * 0.9 * np.sin(2 * np.pi * bpfo * t) + 0.25 * rng.normal(size=len(t))
    freqs = np.fft.rfftfreq(len(t), d=1.0 / 512.0)
    mag = np.abs(np.fft.rfft(sig)) / (len(t) / 2.0)

    det = _train_anomaly_detector(contam, max(0.2, fault))
    rul = max(12.0, 720.0 - fault * 310.0)
    k1, k2, k3 = st.columns(3)
    k1.metric("Peak Harmonic Freq", f"{freqs[np.argmax(mag)]:.1f} Hz")
    k2.metric("Sensor Model AUC", f"{det['auc']:.3f}")
    k3.metric("Estimated RUL", f"{rul:.0f} hrs")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs[:180], y=mag[:180], fill="tozeroy", line=dict(color=suite["accent"], width=2), name="FFT Magnitude"))
    fig.update_layout(title="Real-Time Vibration / Sensor Spectrum (FFT)", xaxis_title="Frequency (Hz)", yaxis_title="Amplitude (g)")
    st.plotly_chart(_plot_dark(fig), use_container_width=True)


def _render_edge_vision(meta: dict, suite: dict) -> None:
    c1, c2 = st.columns(2)
    conf_cut = c1.slider("Detection Confidence Cutoff", 0.20, 0.95, 0.45, 0.05)
    nms_iou = c2.slider("NMS IoU Threshold", 0.20, 0.85, 0.50, 0.05)
    boxes = pd.DataFrame([
        {"Object": "Primary Target A", "Confidence": 0.92, "IoU_Overlap": 0.12, "Latency_ms": 14.2},
        {"Object": "Primary Target B", "Confidence": 0.84, "IoU_Overlap": 0.18, "Latency_ms": 14.2},
        {"Object": "Duplicate Anchor A2", "Confidence": 0.61, "IoU_Overlap": 0.68, "Latency_ms": 14.2},
        {"Object": "Small Edge ROI C", "Confidence": 0.39, "IoU_Overlap": 0.10, "Latency_ms": 14.2},
    ])
    kept = boxes[(boxes["Confidence"] >= conf_cut) & (boxes["IoU_Overlap"] <= nms_iou)]
    k1, k2, k3 = st.columns(3)
    k1.metric("Raw Proposals", str(len(boxes)))
    k2.metric("Kept After NMS", str(len(kept)))
    k3.metric("On-Device FPS", f"{1000.0 / 14.2:.1f} FPS")
    st.dataframe(kept if len(kept) else boxes.head(0), use_container_width=True)


def _render_edge_audio(meta: dict, suite: dict) -> None:
    snr_db = st.slider("Ambient Noise SNR (dB)", -5, 30, 14, 1)
    vad_gate = st.slider("VAD Energy Threshold", 0.05, 0.60, 0.20, 0.05)
    bands = np.arange(1, 17)
    energy = np.exp(-((bands - 6) ** 2) / 14.0) * (1.0 + snr_db / 35.0)
    fig = go.Figure(go.Bar(x=[f"Mel {b}" for b in bands], y=energy, marker_color=suite["accent"]))
    fig.add_hline(y=vad_gate, line_dash="dash", line_color="#f43f5e", annotation_text="VAD Gate")
    fig.update_layout(title="16-Band Mel Filterbank Energy Frame")
    st.plotly_chart(_plot_dark(fig), use_container_width=True)


def _render_energy_grid(meta: dict, suite: dict) -> None:
    peak_tariff = st.slider("Peak Hour Tariff Multiplier", 1.2, 4.0, 2.4, 0.1)
    duty_cycle = st.slider("AI Duty Cycle (%)", 15, 100, 55, 5)
    hrs = np.arange(24)
    base_load = 1.6 + 1.4 * np.sin((hrs - 9) * np.pi / 12.0) ** 2
    opt_load = base_load * (0.68 + 0.32 * (duty_cycle / 100.0))
    savings = (1.0 - opt_load.sum() / base_load.sum()) * 100.0
    k1, k2 = st.columns(2)
    k1.metric("Peak Dispatch Tariff", f"{peak_tariff:.1f}x")
    k2.metric("Daily Energy Saved", f"{savings:.1f}%")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hrs, y=base_load, name="Unscheduled Load (kW)", line=dict(color="#94a3b8", dash="dot")))
    fig.add_trace(go.Scatter(x=hrs, y=opt_load, name="AI-Scheduled Load (kW)", fill="tozeroy", line=dict(color=suite["accent"], width=3)))
    fig.update_layout(title="24-Hour Smart Edge Energy & Battery Schedule", xaxis_title="Hour of Day", yaxis_title="Power (kW)")
    st.plotly_chart(_plot_dark(fig), use_container_width=True)


def _render_federated_ops(meta: dict, suite: dict) -> None:
    c1, c2, c3 = st.columns(3)
    clients = c1.slider("Participating Edge Nodes (K)", 5, 50, 16, 1)
    rounds = c2.slider("FedAvg Communication Rounds", 10, 60, 25, 5)
    dp_sigma = c3.slider("DP Gaussian Noise Sigma", 0.0, 1.5, 0.35, 0.05)

    r = np.arange(1, rounds + 1)
    conv = 0.55 + 0.38 * (1.0 - np.exp(-r / (12.0 - min(8.0, clients * 0.15)))) - 0.06 * dp_sigma
    eps = 8.5 / max(0.15, dp_sigma) if dp_sigma > 0 else 999.0
    k1, k2, k3 = st.columns(3)
    k1.metric("Global Model Acc", f"{np.clip(conv[-1], 0.5, 0.96):.1%}")
    k2.metric("Privacy Budget (eps)", f"{eps:.2f}" if dp_sigma > 0 else "Inf (No DP)")
    k3.metric("Active Nodes", f"{clients} Online")

    fig = go.Figure(go.Scatter(x=r, y=np.clip(conv, 0.4, 0.98) * 100, mode="lines+markers", line=dict(color=suite["accent"], width=3)))
    fig.update_layout(title="Federated Aggregation Convergence Curve", xaxis_title="Communication Round", yaxis_title="Global Accuracy (%)")
    st.plotly_chart(_plot_dark(fig), use_container_width=True)


def render_cat20_studio(default_num: int = 761, locked: bool = False) -> None:
    """Render unified or locked Category 20 Edge AI & IoT Streamlit workbench."""
    with st.sidebar:
        st.markdown("### ⚡ Edge AI & IoT Studio")
        if locked:
            selected_num = default_num
            st.info(f"Locked to **PROJECT_0{selected_num}**")
        else:
            options = sorted(CAT20_PROJECTS.keys())
            selected_num = st.selectbox(
                "Select Edge AI Project (0761–0800)",
                options,
                index=options.index(default_num) if default_num in options else 0,
                format_func=lambda n: f"0{n} · {CAT20_PROJECTS[n]['title']}",
            )

    meta = CAT20_PROJECTS[selected_num]
    suite_key = meta["suite"]
    suite = SUITES[suite_key]

    st.markdown(
        f"""
        <div style="padding:1rem 1.25rem;border-radius:14px;border:1px solid {suite['accent']}55;background:rgba(15,23,42,0.88);margin-bottom:1rem;">
          <div style="font-size:0.78rem;color:{suite['accent']};font-weight:700;">PROJECT_0{selected_num} · {suite['label'].upper()}</div>
          <h2 style="margin:0.25rem 0 0.3rem 0;">{meta['title']}</h2>
          <div style="color:#cbd5e1;font-size:0.92rem;">{meta['tagline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stages_md = " -> ".join(f"**{s}**" for s in suite["stages"])
    st.caption(f"Edge Pipeline Stages: {stages_md}")

    renderers = {
        "tinyml_quant": _render_tinyml,
        "edge_vision": _render_edge_vision,
        "iot_telemetry": _render_iot_fft,
        "edge_audio": _render_edge_audio,
        "energy_grid": _render_energy_grid,
        "federated_ops": _render_federated_ops,
    }
    renderers[suite_key](meta, suite)
