const TRACKS = {
  tinyml_quant: { label: "TinyML & Quantization", color: "#f59e0b" },
  edge_vision: { label: "Edge Vision & Camera", color: "#06b6d4" },
  iot_telemetry: { label: "Telemetry & FFT", color: "#10b981" },
  edge_audio: { label: "Audio & KWS", color: "#a855f7" },
  energy_grid: { label: "Energy & Battery", color: "#22c55e" },
  federated_ops: { label: "Federated & Twin", color: "#6366f1" }
};

const MODULES = [
  { id: 761, folder: "PROJECT_0761_tinyml_image_classifier_on_microcontroller", title: "TinyML Image Classifier on Microcontroller", track: "tinyml_quant", desc: "16x16 edge pixel pad + Cortex-M SRAM arena INT8 quantization" },
  { id: 762, folder: "PROJECT_0762_edge_speech_command_recognition_system", title: "Edge Speech Command Recognition System", track: "edge_audio", desc: "16-band Mel spectrogram & VAD keyword spotting engine" },
  { id: 763, folder: "PROJECT_0763_iot_sensor_anomaly_detection_model", title: "IoT Sensor Anomaly Detection Model", track: "iot_telemetry", desc: "Streaming EWMA / Z-score telemetry spike detector & alarm feed" },
  { id: 764, folder: "PROJECT_0764_smart_home_energy_optimization_system", title: "Smart Home Energy Optimization System", track: "energy_grid", desc: "24-hour Time-of-Use tariff MPC battery & HVAC peak shaving" },
  { id: 765, folder: "PROJECT_0765_predictive_maintenance_for_iot_machines", title: "Predictive Maintenance for IoT Machines", track: "iot_telemetry", desc: "Rotary bearing FFT harmonic analyzer & Remaining Useful Life" },
  { id: 766, folder: "PROJECT_0766_edge_ai_traffic_monitoring_device", title: "Edge AI Traffic Monitoring Device", track: "edge_vision", desc: "Multi-lane camera vehicle NMS box inspector & flow counter" },
  { id: 767, folder: "PROJECT_0767_real_time_fall_detection_on_wearable_sensors", title: "Real-Time Fall Detection on Wearable Sensors", track: "iot_telemetry", desc: "3-axis IMU G-force impact threshold & orientation spike trace" },
  { id: 768, folder: "PROJECT_0768_smart_agriculture_soil_monitoring_assistant", title: "Smart Agriculture Soil Monitoring Assistant", track: "iot_telemetry", desc: "LoRaWAN volumetric soil moisture, EC salinity & irrigation alerts" },
  { id: 769, folder: "PROJECT_0769_iot_water_quality_prediction_system", title: "IoT Water Quality Prediction System", track: "iot_telemetry", desc: "Multi-probe pH, turbidity & dissolved oxygen drift monitor" },
  { id: 770, folder: "PROJECT_0770_industrial_vibration_anomaly_detector", title: "Industrial Vibration Anomaly Detector", track: "iot_telemetry", desc: "Live DFT motor vibration spectrum & BPFO fault spike gate" },
  { id: 771, folder: "PROJECT_0771_edge_object_detection_with_quantized_models", title: "Edge Object Detection with Quantized Models", track: "tinyml_quant", desc: "INT8 calibration precision vs mAP and NPU speedup profiler" },
  { id: 772, folder: "PROJECT_0772_model_pruning_for_mobile_deployment", title: "Model Pruning for Mobile Deployment", track: "tinyml_quant", desc: "Structured channel sparsity tradeoff against SRAM & latency" },
  { id: 773, folder: "PROJECT_0773_onnx_model_deployment_pipeline", title: "ONNX Model Deployment Pipeline", track: "tinyml_quant", desc: "Graph operator fusion & execution provider memory planner" },
  { id: 774, folder: "PROJECT_0774_tensorflow_lite_image_recognition_app", title: "TensorFlow Lite Image Recognition App", track: "tinyml_quant", desc: "Interactive TFLite 16x16 pixel inference & delegate bench" },
  { id: 775, folder: "PROJECT_0775_edge_ai_latency_benchmark_tool", title: "Edge AI Latency Benchmark Tool", track: "tinyml_quant", desc: "Cross-silicon Cortex-M4 / ESP32-S3 / Orin Nano Pareto frontier" },
  { id: 776, folder: "PROJECT_0776_federated_learning_for_iot_devices", title: "Federated Learning for IoT Devices", track: "federated_ops", desc: "Decentralized FedAvg multi-round convergence across edge clients" },
  { id: 777, folder: "PROJECT_0777_privacy_preserving_edge_analytics_system", title: "Privacy-Preserving Edge Analytics System", track: "federated_ops", desc: "Gaussian DP gradient noise vs epsilon privacy budget calibrator" },
  { id: 778, folder: "PROJECT_0778_smart_camera_occupancy_detector", title: "Smart Camera Occupancy Detector", track: "edge_vision", desc: "Anonymous edge bounding-box headcount & zone utilization ROI" },
  { id: 779, folder: "PROJECT_0779_retail_shelf_monitoring_edge_system", title: "Retail Shelf Monitoring Edge System", track: "edge_vision", desc: "Stockout gap box detection with confidence & NMS slider" },
  { id: 780, folder: "PROJECT_0780_edge_ai_wildlife_monitoring_camera", title: "Edge AI Wildlife Monitoring Camera", track: "edge_vision", desc: "Solar camera-trap night-vision species detection inspector" },
  { id: 781, folder: "PROJECT_0781_battery_aware_ai_inference_scheduler", title: "Battery-Aware AI Inference Scheduler", track: "energy_grid", desc: "Dynamic DVFS inference duty-cycle optimizer for battery autonomy" },
  { id: 782, folder: "PROJECT_0782_sensor_fusion_for_wearable_health_monitoring", title: "Sensor Fusion for Wearable Health Monitoring", track: "iot_telemetry", desc: "Multi-sensor PPG + IMU complementary telemetry oscilloscope" },
  { id: 783, folder: "PROJECT_0783_predictive_hvac_control_system", title: "Predictive HVAC Control System", track: "energy_grid", desc: "MPC thermal inertia cooling controller cutting peak kW" },
  { id: 784, folder: "PROJECT_0784_smart_parking_availability_detector", title: "Smart Parking Availability Detector", track: "edge_vision", desc: "Parking stall ROI bounding-box occupancy & vacancy counter" },
  { id: 785, folder: "PROJECT_0785_iot_device_failure_prediction_model", title: "IoT Device Failure Prediction Model", track: "iot_telemetry", desc: "Thermal/voltage degradation waveform & failure RUL estimator" },
  { id: 786, folder: "PROJECT_0786_edge_based_license_plate_recognition", title: "Edge-Based License Plate Recognition", track: "edge_vision", desc: "On-camera plate localization ROI & character confidence readout" },
  { id: 787, folder: "PROJECT_0787_anomaly_detection_for_smart_meters", title: "Anomaly Detection for Smart Meters", track: "iot_telemetry", desc: "AMI smart meter load spike & harmonic tamper detector" },
  { id: 788, folder: "PROJECT_0788_drone_edge_vision_inspection_system", title: "Drone Edge Vision Inspection System", track: "edge_vision", desc: "Onboard UAV structural crack ROI detector & thermal overlay" },
  { id: 789, folder: "PROJECT_0789_mobile_plant_disease_detection_app", title: "Mobile Plant Disease Detection App", track: "edge_vision", desc: "Offline foliar blight lesion localization & NMS threshold" },
  { id: 790, folder: "PROJECT_0790_edge_ai_gesture_recognition_interface", title: "Edge AI Gesture Recognition Interface", track: "iot_telemetry", desc: "6-DoF IMU gesture motion waveform & spectral classifier" },
  { id: 791, folder: "PROJECT_0791_low_power_keyword_spotting_device", title: "Low-Power Keyword Spotting Device", track: "edge_audio", desc: "Always-on mW DSP audio envelope & 16-band Mel gate" },
  { id: 792, folder: "PROJECT_0792_adaptive_model_update_system_for_edge_devices", title: "Adaptive Model Update System for Edge Devices", track: "federated_ops", desc: "Canary OTA firmware rollout mesh & drift rollback monitor" },
  { id: 793, folder: "PROJECT_0793_edge_ai_security_monitoring_system", title: "Edge AI Security Monitoring System", track: "federated_ops", desc: "MQTT gateway intrusion anomaly detector & fleet quarantine" },
  { id: 794, folder: "PROJECT_0794_iot_data_quality_validation_pipeline", title: "IoT Data Quality Validation Pipeline", track: "iot_telemetry", desc: "Live flatline, dropout & out-of-range telemetry validator" },
  { id: 795, folder: "PROJECT_0795_streaming_sensor_dashboard_with_alerts", title: "Streaming Sensor Dashboard with Alerts", track: "iot_telemetry", desc: "Real-time sliding-window sensor waveform & alarm audit table" },
  { id: 796, folder: "PROJECT_0796_digital_twin_for_iot_operations", title: "Digital Twin for IoT Operations", track: "federated_ops", desc: "Live fleet topology mesh mirroring RTT, temp & sync health" },
  { id: 797, folder: "PROJECT_0797_edge_ai_deployment_automation_toolkit", title: "Edge AI Deployment Automation Toolkit", track: "tinyml_quant", desc: "Automated export-quantize-verify hardware target matrix" },
  { id: 798, folder: "PROJECT_0798_real_time_industrial_defect_detector", title: "Real-Time Industrial Defect Detector", track: "edge_vision", desc: "High-speed conveyor defect bounding box & NMS gate" },
  { id: 799, folder: "PROJECT_0799_smart_city_environmental_monitoring_system", title: "Smart City Environmental Monitoring System", track: "energy_grid", desc: "Urban PM2.5 / AQI dispatch schedule & node power budget" },
  { id: 800, folder: "PROJECT_0800_end_to_end_edge_ai_operations_platform", title: "End-to-End Edge AI Operations Platform", track: "federated_ops", desc: "Full-stack EdgeOps fleet convergence, DP & OTA orchestrator" }
];

const grid = document.getElementById("cards-grid");
const searchInput = document.getElementById("search-input");
const resultsCount = document.getElementById("results-count");
const filterWrap = document.getElementById("track-filters");
const copyBtn = document.getElementById("copy-cli-btn");
const toast = document.getElementById("toast");

let activeTrack = "all";

function showToast(msg) {
  toast.textContent = msg;
  toast.classList.add("show");
  setTimeout(() => toast.classList.remove("show"), 2600);
}

function render() {
  const q = searchInput.value.trim().toLowerCase();
  const list = MODULES.filter((m) => {
    const okTrack = activeTrack === "all" || m.track === activeTrack;
    const okQ = !q || String(m.id).includes(q) || `0${m.id}`.includes(q) ||
      m.title.toLowerCase().includes(q) || m.desc.toLowerCase().includes(q) ||
      TRACKS[m.track].label.toLowerCase().includes(q);
    return okTrack && okQ;
  });
  resultsCount.textContent = `Showing ${list.length} of ${MODULES.length} studios`;
  grid.innerHTML = list.map((m) => {
    const t = TRACKS[m.track];
    return `
      <article class="card" style="--tc:${t.color}">
        <div>
          <div class="card-top">
            <span class="card-id">PROJECT_0${m.id}</span>
            <span class="badge">${t.label}</span>
          </div>
          <h2>${m.title}</h2>
          <p>${m.desc}</p>
        </div>
        <div class="card-actions">
          <a class="btn-launch" href="${m.folder}/index.html">Launch Web UI</a>
          <a class="btn-doc" href="${m.folder}/README.md">Docs</a>
        </div>
      </article>
    `;
  }).join("");
}

filterWrap.addEventListener("click", (e) => {
  const pill = e.target.closest(".pill");
  if (!pill) return;
  filterWrap.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
  pill.classList.add("active");
  activeTrack = pill.dataset.track;
  render();
});

searchInput.addEventListener("input", render);
copyBtn.addEventListener("click", async () => {
  const cmd = "cd AI_Projects/20_Edge_AI_and_IoT_Projects && streamlit run app.py";
  try { await navigator.clipboard.writeText(cmd); showToast("Copied Streamlit command"); }
  catch { showToast(cmd); }
});

render();
