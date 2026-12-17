const PROJECTS = [
  { n:81, dir:"PROJECT_0081_neural_network_for_mnist_digit_recognition", t:"Neural Network for MNIST Digits", arch:"draw_pad", theme:"Obsidian Neural", col:"#00e5ff", d:"Interactive touch/mouse digit drawing canvas + live 8x8 activations + softmax bars." },
  { n:82, dir:"PROJECT_0082_cnn_for_image_classification", t:"CNN for Image Classification", arch:"draw_pad", theme:"Nordic Light", col:"#2563eb", d:"Interactive convolutional kernel playground with real-time Sobel/Edge filter visualization." },
  { n:83, dir:"PROJECT_0083_rnn_for_sequence_prediction", t:"RNN for Sequence Prediction", arch:"oscilloscope", theme:"Emerald Bio", col:"#10b981", d:"Step-by-step sequence unrolling oscilloscope analyzing horizon decay and memory." },
  { n:84, dir:"PROJECT_0084_lstm_for_time_series_forecasting", t:"LSTM for Time Series Forecasting", arch:"oscilloscope", theme:"Indigo Glass", col:"#8b5cf6", d:"Gated temporal memory waveform forecaster with forget/input gate telemetry." },
  { n:85, dir:"PROJECT_0085_autoencoders_for_dimensionality_reduction", t:"Autoencoders for Dim Reduction", arch:"curtain_gen", theme:"Copper Atelier", col:"#f59e0b", d:"Interactive 2D latent space explorer + encoder-decoder reconstruction split canvas." },
  { n:86, dir:"PROJECT_0086_gan_for_generating_simple_images", t:"GAN Image Generation", arch:"curtain_gen", theme:"Slate Swiss", col:"#ec4899", d:"Generator vs Discriminator training arena with interactive noise vector interpolator." },
  { n:87, dir:"PROJECT_0087_transfer_learning_with_pre_trained_models", t:"Transfer Learning Studio", arch:"draw_pad", theme:"Nordic Light", col:"#0284c7", d:"Frozen backbone vs fine-tuned head interactive sample accuracy comparator." },
  { n:88, dir:"PROJECT_0088_emotion_recognition_from_text", t:"Emotion Recognition from Text", arch:"linguistic", theme:"Copper Atelier", col:"#fb7185", d:"Live affective radar classifying Joy, Sadness, Anger, Fear & Surprise from text." },
  { n:89, dir:"PROJECT_0089_sentiment_analysis_with_deep_learning", t:"Deep Learning Sentiment Studio", arch:"linguistic", theme:"Obsidian Neural", col:"#22d3ee", d:"Inline token attention polarity highlighter and deep sequence probability meter." },
  { n:90, dir:"PROJECT_0090_image_style_transfer", t:"Image Style Transfer", arch:"curtain_gen", theme:"Indigo Glass", col:"#c084fc", d:"Draggable before/after style blend curtain across Starry, Neon & Watercolor palettes." },
  { n:91, dir:"PROJECT_0091_text_generation_with_rnns", t:"Text Generation with RNNs", arch:"linguistic", theme:"Emerald Bio", col:"#34d399", d:"Temperature-scaled autoregressive token sampler with next-word probability bars." },
  { n:92, dir:"PROJECT_0092_music_genre_classifier", t:"Music Genre Classifier", arch:"audio_daw", theme:"Indigo Glass", col:"#a855f7", d:"DAW spectrogram rack synthesizing genre harmonics and softmax frequency bands." },
  { n:93, dir:"PROJECT_0093_speaker_recognition_system", t:"Speaker Recognition System", arch:"audio_daw", theme:"Slate Swiss", col:"#38bdf8", d:"Acoustic pitch & formant fingerprint matcher with similarity gauge." },
  { n:94, dir:"PROJECT_0094_simple_chatbot_with_rnns", t:"Simple Chatbot with RNNs", arch:"chat_bot", theme:"Nordic Light", col:"#2563eb", d:"Clean interactive conversational assistant with live intent routing telemetry." },
  { n:95, dir:"PROJECT_0095_handwriting_recognition_system", t:"Handwriting Recognition System", arch:"draw_pad", theme:"Copper Atelier", col:"#f59e0b", d:"Interactive stroke pad normalizing handwritten glyphs into real-time logits." },
  { n:96, dir:"PROJECT_0096_object_detection_in_images", t:"Object Detection in Images", arch:"spatial_box", theme:"Obsidian Neural", col:"#00e5ff", d:"Interactive multi-object bounding box canvas with live NMS IoU & confidence filter." },
  { n:97, dir:"PROJECT_0097_face_recognition_system", t:"Face Recognition System", arch:"spatial_box", theme:"Slate Swiss", col:"#ec4899", d:"Facial landmark mesh inspector with Euclidean verification distance threshold." },
  { n:98, dir:"PROJECT_0098_image_captioning_model", t:"Image Captioning Model", arch:"spatial_box", theme:"Nordic Light", col:"#0ea5e9", d:"Visual encoder attention grid generating descriptive natural language captions." },
  { n:99, dir:"PROJECT_0099_speech_to_text_converter", t:"Speech-to-Text Converter", arch:"audio_daw", theme:"Emerald Bio", col:"#10b981", d:"Live acoustic phoneme spectrogram decoder streaming recognized transcript lines." },
  { n:100, dir:"PROJECT_0100_text_to_speech_system", t:"Text-to-Speech System", arch:"audio_daw", theme:"Copper Atelier", col:"#f59e0b", d:"Real Web Speech voice synthesizer with pitch/rate controls & live waveform visualizer." },
  { n:101, dir:"PROJECT_0101_language_identification_model", t:"Language Identification Model", arch:"linguistic", theme:"Nordic Light", col:"#6366f1", d:"Multilingual character N-gram router profiling EN, ES, FR, DE & HI probabilities." },
  { n:102, dir:"PROJECT_0102_basic_neural_machine_translation", t:"Neural Machine Translation", arch:"linguistic", theme:"Slate Swiss", col:"#38bdf8", d:"Interactive bilingual translator with cross-attention alignment heatmap grid." },
  { n:103, dir:"PROJECT_0103_question_answering_system", t:"Question Answering System", arch:"linguistic", theme:"Emerald Bio", col:"#10b981", d:"Extractive reading comprehension highlighting exact answer spans inside paragraphs." },
  { n:104, dir:"PROJECT_0104_text_summarization_model", t:"Text Summarization Model", arch:"linguistic", theme:"Copper Atelier", col:"#fb7185", d:"Salience-ranked sentence compressor with interactive compression ratio slider." },
  { n:105, dir:"PROJECT_0105_named_entity_recognition_system", t:"Named Entity Recognition (NER)", arch:"linguistic", theme:"Obsidian Neural", col:"#00e5ff", d:"Color-coded inline entity tagger highlighting PERSON, ORG, LOC & DATE spans." },
  { n:106, dir:"PROJECT_0106_part_of_speech_tagging", t:"Part-of-Speech (POS) Tagging", arch:"linguistic", theme:"Nordic Light", col:"#2563eb", d:"Interactive token grammar inspector tagging NOUN, VERB, ADJ & ADP parts live." },
  { n:107, dir:"PROJECT_0107_dependency_parsing_implementation", t:"Dependency Parsing Studio", arch:"dep_tree", theme:"Indigo Glass", col:"#a855f7", d:"Custom SVG syntactic dependency arc diagram linking head words to dependents." },
  { n:108, dir:"PROJECT_0108_semantic_role_labeling", t:"Semantic Role Labeling (SRL)", arch:"linguistic", theme:"Slate Swiss", col:"#22d3ee", d:"Predicate-argument span annotator highlighting AGENT, ACTION & PATIENT roles." },
  { n:109, dir:"PROJECT_0109_image_colorization", t:"Image Colorization Atelier", arch:"curtain_gen", theme:"Emerald Bio", col:"#10b981", d:"Interactive split-curtain revealing L*a*b* colorization over monochrome targets." },
  { n:110, dir:"PROJECT_0110_super_resolution_model", t:"Super-Resolution Model", arch:"curtain_gen", theme:"Nordic Light", col:"#0284c7", d:"Draggable 4x upscaling curtain comparing blocky low-res pixels vs sharp edges." },
  { n:111, dir:"PROJECT_0111_image_denoising_autoencoder", t:"Image Denoising Autoencoder", arch:"curtain_gen", theme:"Obsidian Neural", col:"#38bdf8", d:"Interactive noise injection vs denoised restoration curtain with PSNR telemetry." },
  { n:112, dir:"PROJECT_0112_neural_style_transfer", t:"Neural Style Transfer", arch:"curtain_gen", theme:"Copper Atelier", col:"#f59e0b", d:"Gram-matrix style intensity mixer with interactive canvas split comparison." },
  { n:113, dir:"PROJECT_0113_age_detection_from_images", t:"Age Detection from Images", arch:"spatial_box", theme:"Nordic Light", col:"#ec4899", d:"Demographic bracket distribution estimator with face crop confidence overlay." },
  { n:114, dir:"PROJECT_0114_gender_classification_from_images", t:"Gender Classification Studio", arch:"spatial_box", theme:"Indigo Glass", col:"#8b5cf6", d:"Face bounding detector with calibrated logits & fairness confidence readout." },
  { n:115, dir:"PROJECT_0115_emotion_recognition_from_images", t:"Facial Emotion Recognition", arch:"spatial_box", theme:"Copper Atelier", col:"#fb7185", d:"Facial Action-Unit expression detector scoring Happy, Surprise & Neutral." },
  { n:116, dir:"PROJECT_0116_activity_recognition_from_sensor_data", t:"Activity Recognition (Sensors)", arch:"oscilloscope", theme:"Obsidian Neural", col:"#00e5ff", d:"Live 3-axis accelerometer X/Y/Z oscilloscope classifying Walk, Run, Sit & Jump." },
  { n:117, dir:"PROJECT_0117_handwritten_equation_solver", t:"Handwritten Equation Solver", arch:"draw_pad", theme:"Slate Swiss", col:"#10b981", d:"Interactive symbol canvas solving drawn arithmetic expressions with step parsing." },
  { n:118, dir:"PROJECT_0118_document_layout_analysis", t:"Document Layout Analysis", arch:"spatial_box", theme:"Nordic Light", col:"#2563eb", d:"Multi-region document bounding analyzer separating Title, Table, Text & Figure." },
  { n:119, dir:"PROJECT_0119_optical_character_recognition", t:"Optical Character Recognition", arch:"spatial_box", theme:"Emerald Bio", col:"#10b981", d:"Scene line detector & CTC character decoder with interactive threshold tuning." },
  { n:120, dir:"PROJECT_0120_text_extraction_from_images", t:"Text Extraction from Images", arch:"spatial_box", theme:"Indigo Glass", col:"#a855f7", d:"Receipt/card bounding scanner extracting structured JSON & clean plain text." }
];

const ARCH_NAMES = {
  all: "All 40 Studios",
  draw_pad: "Interactive Canvas & Vision",
  curtain_gen: "Split-Curtain Generative Lab",
  audio_daw: "Audio & Speech Console",
  linguistic: "Linguistics & Transformers",
  dep_tree: "Dependency Tree & Chat",
  chat_bot: "Conversational RNN",
  oscilloscope: "Sequence & IMU Oscilloscope",
  spatial_box: "Bounding Box & OCR Inspector"
};

let activeArch = "all", query = "";
const $ = id => document.getElementById(id);

function renderPills() {
  const keys = ["all", "draw_pad", "curtain_gen", "audio_daw", "linguistic", "oscilloscope", "spatial_box"];
  $("archetypePills").innerHTML = keys.map(k => `<button class="pill ${activeArch === k ? "active" : ""}" data-k="${k}">${ARCH_NAMES[k]}</button>`).join("");
  $("archetypePills").querySelectorAll(".pill").forEach(b => b.addEventListener("click", () => { activeArch = b.dataset.k; renderPills(); renderGrid(); }));
}

function renderGrid() {
  const q = query.trim().toLowerCase();
  const list = PROJECTS.filter(p => {
    if (activeArch !== "all") {
      if (activeArch === "linguistic" && !["linguistic", "dep_tree", "chat_bot"].includes(p.arch)) return false;
      else if (activeArch !== "linguistic" && p.arch !== activeArch) return false;
    }
    return !q || `${p.n} ${p.t} ${p.d} ${p.theme}`.toLowerCase().includes(q);
  });
  $("countChip").textContent = `${list.length} / 40 Studios`;
  $("galleryGrid").innerHTML = list.map(p => `
    <article class="card">
      <div class="card-stripe" style="background:${p.col}"></div>
      <div class="card-top">
        <span class="num-tag" style="color:${p.col};background:${p.col}20;">#${String(p.n).padStart(4,"0")}</span>
        <span class="theme-tag">${p.theme}</span>
      </div>
      <h2>${p.t}</h2>
      <p>${p.d}</p>
      <div class="card-foot">
        <span class="arch-tag">${ARCH_NAMES[p.arch] || p.arch}</span>
        <a class="launch-btn" style="background:${p.col}" href="${p.dir}/index.html">Launch UI →</a>
      </div>
    </article>`).join("");
}

window.addEventListener("DOMContentLoaded", () => {
  $("qInput").addEventListener("input", e => { query = e.target.value; renderGrid(); });
  renderPills();
  renderGrid();
});
