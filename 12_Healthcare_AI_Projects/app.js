const TRACKS = {
  clinical_risk: { label: "Clinical Risk & Triage", color: "#38bdf8" },
  imaging_dicom: { label: "Radiology & DICOM", color: "#06b6d4" },
  biosignal_icu: { label: "ICU Biosignals", color: "#10b981" },
  bio_pharma: { label: "Genomics & Pharma", color: "#818cf8" },
  outbreak_sir: { label: "Epidemiology ODE", color: "#f43f5e" },
  clinical_nlp: { label: "Clinical NLP & KG", color: "#f59e0b" }
};

const MODULES = [
  { id: 441, folder: "PROJECT_0441_disease_prediction_from_symptoms", title: "Disease Prediction from Symptoms", track: "clinical_risk", desc: "Logistic clinical symptom triage & likelihood calibration" },
  { id: 442, folder: "PROJECT_0442_medical_image_classification", title: "Medical Image Classification", track: "imaging_dicom", desc: "Multi-class pathology DICOM lightbox & Grad-CAM overlay" },
  { id: 443, folder: "PROJECT_0443_medical_image_segmentation", title: "Medical Image Segmentation", track: "imaging_dicom", desc: "Lesion contour thresholding & Dice area estimation" },
  { id: 444, folder: "PROJECT_0444_x_ray_analysis_system", title: "X-Ray Analysis System", track: "imaging_dicom", desc: "Thoracic radiograph opacity & effusion triage viewer" },
  { id: 445, folder: "PROJECT_0445_ct_scan_analysis", title: "CT Scan Analysis", track: "imaging_dicom", desc: "Hounsfield window/level slice inspection & nodule localization" },
  { id: 446, folder: "PROJECT_0446_mri_analysis_system", title: "MRI Analysis System", track: "imaging_dicom", desc: "T1/T2 FLAIR contrast brain MRI boundary explorer" },
  { id: 447, folder: "PROJECT_0447_skin_cancer_detection", title: "Skin Cancer Detection", track: "imaging_dicom", desc: "ABCD dermoscopy asymmetry & border segmentation" },
  { id: 448, folder: "PROJECT_0448_diabetic_retinopathy_detection", title: "Diabetic Retinopathy Detection", track: "imaging_dicom", desc: "Retinal fundus microaneurysm & exudate grade viewer" },
  { id: 449, folder: "PROJECT_0449_ecg_analysis_system", title: "ECG Analysis System", track: "biosignal_icu", desc: "Lead-II P-QRS-T rhythm oscilloscope & BPM arrhythmia alert" },
  { id: 450, folder: "PROJECT_0450_eeg_signal_processing", title: "EEG Signal Processing", track: "biosignal_icu", desc: "Delta/Theta/Alpha/Beta EEG spectral power monitor" },
  { id: 451, folder: "PROJECT_0451_patient_readmission_prediction", title: "Patient Readmission Prediction", track: "clinical_risk", desc: "30-day LACE/logistic hospital readmission hazard scoring" },
  { id: 452, folder: "PROJECT_0452_hospital_length_of_stay_prediction", title: "Hospital Length of Stay Prediction", track: "clinical_risk", desc: "Acuity-weighted inpatient ward stay forecast" },
  { id: 453, folder: "PROJECT_0453_icu_mortality_prediction", title: "ICU Mortality Prediction", track: "clinical_risk", desc: "APACHE-style physiological deterioration & Youden threshold" },
  { id: 454, folder: "PROJECT_0454_drug_discovery_with_ai", title: "Drug Discovery with AI", track: "bio_pharma", desc: "Lipinski Rule of Five & cLogP bioavailability profiler" },
  { id: 455, folder: "PROJECT_0455_protein_structure_prediction", title: "Protein Structure Prediction", track: "bio_pharma", desc: "Kyte-Doolittle hydrophobicity & secondary fold profiler" },
  { id: 456, folder: "PROJECT_0456_genomic_sequence_analysis", title: "Genomic Sequence Analysis", track: "bio_pharma", desc: "Live FASTA GC-content, melting temp & ORF scanner" },
  { id: 457, folder: "PROJECT_0457_drug_drug_interaction_prediction", title: "Drug-Drug Interaction Prediction", track: "bio_pharma", desc: "CYP450 metabolic conflict & contraindication matrix" },
  { id: 458, folder: "PROJECT_0458_clinical_trial_matching_system", title: "Clinical Trial Matching System", track: "clinical_nlp", desc: "Biomarker & stage eligibility cohort matcher" },
  { id: 459, folder: "PROJECT_0459_medical_report_generation", title: "Medical Report Generation", track: "clinical_nlp", desc: "Structured radiology findings & impression synthesizer" },
  { id: 460, folder: "PROJECT_0460_medical_speech_recognition", title: "Medical Speech Recognition", track: "biosignal_icu", desc: "Dictation acoustic waveform & clinical term spotting" },
  { id: 461, folder: "PROJECT_0461_medical_chatbot_implementation", title: "Medical Chatbot Implementation", track: "clinical_nlp", desc: "Red-flag triage conversational intake console" },
  { id: 462, folder: "PROJECT_0462_health_monitoring_system", title: "Health Monitoring System", track: "biosignal_icu", desc: "Continuous multi-parameter wearable telemetry feed" },
  { id: 463, folder: "PROJECT_0463_disease_outbreak_prediction", title: "Disease Outbreak Prediction", track: "outbreak_sir", desc: "Compartmental S-I-R Euler ODE epidemic curve simulator" },
  { id: 464, folder: "PROJECT_0464_mental_health_monitoring", title: "Mental Health Monitoring", track: "biosignal_icu", desc: "HRV parasympathetic index & mood cadence tracker" },
  { id: 465, folder: "PROJECT_0465_sleep_quality_analysis", title: "Sleep Quality Analysis", track: "biosignal_icu", desc: "REM / Deep / Light polysomnography hypnogram stage plot" },
  { id: 466, folder: "PROJECT_0466_stress_level_detection", title: "Stress Level Detection", track: "biosignal_icu", desc: "Galvanic skin response & sympathetic arousal waveform" },
  { id: 467, folder: "PROJECT_0467_fall_detection_system", title: "Fall Detection System", track: "biosignal_icu", desc: "3-axis accelerometer G-force impact spike detector" },
  { id: 468, folder: "PROJECT_0468_medication_adherence_monitoring", title: "Medication Adherence Monitoring", track: "outbreak_sir", desc: "Cohort refill persistence & therapeutic decay curve" },
  { id: 469, folder: "PROJECT_0469_virtual_health_assistant", title: "Virtual Health Assistant", track: "clinical_nlp", desc: "Patient education & symptom follow-up assistant" },
  { id: 470, folder: "PROJECT_0470_personalized_treatment_recommendation", title: "Personalized Treatment Recommendation", track: "clinical_risk", desc: "Biomarker-guided regimen benefit-to-toxicity scorer" },
  { id: 471, folder: "PROJECT_0471_cancer_subtype_classification", title: "Cancer Subtype Classification", track: "bio_pharma", desc: "Molecular ER/PR/HER2 genomic expression classifier" },
  { id: 472, folder: "PROJECT_0472_survival_analysis_implementation", title: "Survival Analysis Implementation", track: "bio_pharma", desc: "Kaplan-Meier S(t) cohort survival curve & hazard ratio" },
  { id: 473, folder: "PROJECT_0473_medical_time_series_analysis", title: "Medical Time Series Analysis", track: "biosignal_icu", desc: "Arterial line MAP & SpO2 rolling anomaly monitor" },
  { id: 474, folder: "PROJECT_0474_medical_knowledge_graph", title: "Medical Knowledge Graph", track: "clinical_nlp", desc: "Interactive SVG Gene-Disease-Drug pathway explorer" },
  { id: 475, folder: "PROJECT_0475_healthcare_fraud_detection", title: "Healthcare Fraud Detection", track: "clinical_risk", desc: "CPT upcoding & anomalous billing risk scorer" },
  { id: 476, folder: "PROJECT_0476_medical_entity_recognition", title: "Medical Entity Recognition", track: "clinical_nlp", desc: "Live PROBLEM / MEDICATION / TEST / DOSAGE Bio-NER" },
  { id: 477, folder: "PROJECT_0477_medical_relation_extraction", title: "Medical Relation Extraction", track: "clinical_nlp", desc: "Clinical triplet extraction & dependency graph view" },
  { id: 478, folder: "PROJECT_0478_clinical_decision_support_system", title: "Clinical Decision Support System", track: "clinical_risk", desc: "Sepsis & guideline alert rule engine with ROC cutoff" },
  { id: 479, folder: "PROJECT_0479_medical_text_summarization", title: "Medical Text Summarization", track: "clinical_nlp", desc: "SOAP discharge note extractive & structured compressor" },
  { id: 480, folder: "PROJECT_0480_medical_image_generation", title: "Medical Image Generation", track: "imaging_dicom", desc: "Synthetic counterfactual radiograph & lesion generator" }
];

const grid = document.getElementById("cards-grid");
const searchInput = document.getElementById("search-input");
const resultsCount = document.getElementById("results-count");
const filterWrap = document.getElementById("track-filters");
const copyBtn = document.getElementById("copy-streamlit-btn");
const toast = document.getElementById("toast");

let activeTrack = "all";

function showToast(msg) {
  toast.textContent = msg;
  toast.classList.add("show");
  setTimeout(() => toast.classList.remove("show"), 2600);
}

function renderCards() {
  const q = searchInput.value.trim().toLowerCase();
  const filtered = MODULES.filter((m) => {
    const trackOk = activeTrack === "all" || m.track === activeTrack;
    const textOk = !q ||
      String(m.id).includes(q) ||
      `0${m.id}`.includes(q) ||
      m.title.toLowerCase().includes(q) ||
      m.desc.toLowerCase().includes(q) ||
      TRACKS[m.track].label.toLowerCase().includes(q);
    return trackOk && textOk;
  });

  resultsCount.textContent = `Showing ${filtered.length} of ${MODULES.length} studios`;
  grid.innerHTML = filtered.map((m) => {
    const t = TRACKS[m.track];
    return `
      <article class="card" style="--track-color:${t.color}">
        <div>
          <div class="card-top">
            <span class="card-id">PROJECT_0${m.id}</span>
            <span class="track-badge">${t.label}</span>
          </div>
          <h2>${m.title}</h2>
          <p>${m.desc}</p>
        </div>
        <div class="card-actions">
          <a class="card-btn" href="${m.folder}/index.html">Open Web Studio</a>
          <a class="card-btn-sec" href="${m.folder}/README.md">Docs</a>
        </div>
      </article>
    `;
  }).join("");
}

filterWrap.addEventListener("click", (e) => {
  const btn = e.target.closest(".pill");
  if (!btn) return;
  filterWrap.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
  btn.classList.add("active");
  activeTrack = btn.dataset.track;
  renderCards();
});

searchInput.addEventListener("input", renderCards);

copyBtn.addEventListener("click", async () => {
  const cmd = "cd AI_Projects/12_Healthcare_AI_Projects && streamlit run app.py";
  try {
    await navigator.clipboard.writeText(cmd);
    showToast("Copied Streamlit command to clipboard");
  } catch {
    showToast(cmd);
  }
});

renderCards();
