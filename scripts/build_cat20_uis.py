"""Build fully functional, responsive UIs and Streamlit wrappers for Category 20 (0761-0800).

Generates for each PROJECT_0761..PROJECT_0800:
  - Self-contained responsive `index.html` tailored to its Edge AI / IoT domain
  - Locked `app.py` delegating to `20_Edge_AI_and_IoT_Projects/edge_core.py`
  - Updated `requirements.txt`
  - Updated `README.md` with Web UI & Streamlit docs

Does NOT create redundant `.bat` launcher files.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CAT20 = ROOT / "20_Edge_AI_and_IoT_Projects"
sys.path.insert(0, str(CAT20))

from edge_core import CAT20_PROJECTS, SUITES  # noqa: E402


VISION_MODES = {
    766: ("traffic", "Multi-Lane Vehicle & Flow Tracking"),
    778: ("occupancy", "Anonymous Zone Occupancy Headcount"),
    779: ("shelf", "Retail Planogram Stockout Gap Detection"),
    780: ("wildlife", "Solar Camera-Trap Species Classifier"),
    784: ("parking", "Stall Availability ROI Detector"),
    786: ("plate", "License Plate Localization & CRNN Readout"),
    788: ("drone", "UAV Structural Crack & Thermal Overlay"),
    789: ("leaf", "Offline Foliar Blight Lesion Detector"),
    798: ("pcb", "High-Speed Conveyor Defect Inspector"),
}


def theme_css(suite: str) -> str:
    palettes = {
        "tinyml_quant": {"bg": "#0b0d12", "s1": "#131722", "s2": "#1b2232", "tx": "#f8fafc", "mu": "#cbd5e1", "bd": "rgba(245,158,11,0.22)", "ac": "#f59e0b", "bt": "#111827"},
        "edge_vision": {"bg": "#060c14", "s1": "#0d1826", "s2": "#15253a", "tx": "#ecfeff", "mu": "#94a3b8", "bd": "rgba(6,182,212,0.24)", "ac": "#06b6d4", "bt": "#04121f"},
        "iot_telemetry": {"bg": "#040d0a", "s1": "#0a1914", "s2": "#112820", "tx": "#ecfdf5", "mu": "#86efac", "bd": "rgba(16,185,129,0.24)", "ac": "#10b981", "bt": "#022c22"},
        "edge_audio": {"bg": "#0b0714", "s1": "#140e24", "s2": "#1f1636", "tx": "#faf5ff", "mu": "#c4b5fd", "bd": "rgba(168,85,247,0.25)", "ac": "#a855f7", "bt": "#ffffff"},
        "energy_grid": {"bg": "#060f09", "s1": "#0c1b11", "s2": "#13291b", "tx": "#f0fdf4", "mu": "#86efac", "bd": "rgba(34,197,94,0.25)", "ac": "#22c55e", "bt": "#052e16"},
        "federated_ops": {"bg": "#070916", "s1": "#10142b", "s2": "#181f40", "tx": "#eef2ff", "mu": "#a5b4fc", "bd": "rgba(99,102,241,0.25)", "ac": "#6366f1", "bt": "#ffffff"},
    }
    p = palettes[suite]
    return f"""
:root {{
  --bg: {p['bg']}; --s1: {p['s1']}; --s2: {p['s2']}; --tx: {p['tx']};
  --mu: {p['mu']}; --bd: {p['bd']}; --ac: {p['ac']}; --bt: {p['bt']};
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  min-height: 100%; background: var(--bg); color: var(--tx);
  font-family: 'Inter', system-ui, sans-serif; line-height: 1.55; overflow-x: hidden;
}}
.container {{ width: min(1220px, 100% - 2rem); margin-inline: auto; }}
.topbar {{ position: sticky; top: 0; z-index: 20; background: var(--s1); border-bottom: 1px solid var(--bd); }}
.topbar-inner {{ display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; min-height: 60px; flex-wrap: wrap; padding-block: 0.45rem; }}
.brand {{ font-weight: 700; font-size: 0.94rem; display: flex; align-items: center; gap: 0.5rem; }}
.dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--ac); box-shadow: 0 0 8px var(--ac); }}
.nav {{ display: flex; gap: 0.5rem; flex-wrap: wrap; }}
.nav a {{
  padding: 0.42rem 0.78rem; border-radius: 9px; font-size: 0.82rem; font-weight: 600;
  text-decoration: none; border: 1px solid var(--bd); background: var(--s2); color: var(--tx);
}}
.nav a:hover {{ border-color: var(--ac); }}
.hero {{ padding: 1.4rem 0 1rem; display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; flex-wrap: wrap; }}
.hero h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: clamp(1.5rem, 3vw, 2.35rem); line-height: 1.15; }}
.hero p {{ color: var(--mu); font-size: 0.95rem; margin-top: 0.35rem; max-width: 68ch; }}
.badge {{ padding: 0.36rem 0.82rem; border-radius: 999px; font-size: 0.76rem; font-weight: 700; background: var(--s2); border: 1px solid var(--ac); color: var(--ac); }}
.grid {{ display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1.45fr); gap: 1.15rem; margin: 0.75rem 0 1.6rem; }}
.panel {{ background: var(--s1); border: 1px solid var(--bd); border-radius: 16px; padding: 1.15rem; display: flex; flex-direction: column; gap: 0.9rem; }}
.ptitle {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.02rem; font-weight: 700; display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; flex-wrap: wrap; }}
.ctrl {{ display: flex; flex-direction: column; gap: 0.35rem; }}
.clbl {{ display: flex; justify-content: space-between; font-size: 0.84rem; font-weight: 600; }}
.vtag {{ font-family: 'JetBrains Mono', monospace; color: var(--ac); }}
input[type=range] {{ width: 100%; accent-color: var(--ac); cursor: pointer; }}
select {{ width: 100%; padding: 0.56rem 0.75rem; border-radius: 10px; border: 1px solid var(--bd); background: var(--s2); color: var(--tx); font-size: 0.88rem; }}
.btns {{ display: flex; gap: 0.5rem; flex-wrap: wrap; }}
.btn {{ padding: 0.52rem 0.9rem; border-radius: 10px; border: 1px solid var(--bd); background: var(--s2); color: var(--tx); font-weight: 600; font-size: 0.82rem; cursor: pointer; }}
.btn.pri {{ background: var(--ac); color: var(--bt); border-color: transparent; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 0.65rem; }}
.kpi {{ background: var(--s2); border: 1px solid var(--bd); border-radius: 12px; padding: 0.72rem; }}
.klbl {{ font-size: 0.72rem; color: var(--mu); display: block; }}
.kval {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.2rem; font-weight: 700; color: var(--ac); }}
.cbox {{ width: 100%; background: var(--s2); border: 1px solid var(--bd); border-radius: 12px; padding: 0.6rem; overflow: hidden; }}
canvas, svg {{ width: 100%; height: auto; display: block; border-radius: 8px; }}
.twrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.83rem; }}
th, td {{ text-align: left; padding: 0.48rem 0.55rem; border-bottom: 1px solid var(--bd); }}
th {{ color: var(--mu); font-weight: 600; }}
.footer {{ border-top: 1px solid var(--bd); padding: 1.15rem 0 1.75rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.6rem; font-size: 0.82rem; color: var(--mu); }}
@media (max-width: 960px) {{ .grid {{ grid-template-columns: 1fr; }} }}
@media (max-width: 560px) {{ .container {{ width: min(100%, 100% - 1.1rem); }} .panel {{ padding: 0.9rem; }} }}
"""


def build_domain_ui(num: int, meta: dict) -> tuple[str, str]:
    suite = meta["suite"]

    # 1. TINYML & QUANTIZATION
    if suite == "tinyml_quant":
        has_pad = num in (761, 774)
        pad_html = """
            <div class="ptitle" style="margin-top:0.25rem;"><span>Interactive 16x16 MCU Input Grid</span></div>
            <div class="btns">
              <button class="btn pri" id="pre-bolt" type="button">Load Bolt</button>
              <button class="btn" id="pre-gear" type="button">Load Gear</button>
              <button class="btn" id="pre-clear" type="button">Clear</button>
            </div>
            <div class="cbox"><canvas id="pad-canvas" width="256" height="256" style="max-width:256px;cursor:crosshair;"></canvas></div>
            <div id="pad-pred" style="font-weight:700;color:var(--ac);font-size:0.9rem;"></div>
        """ if has_pad else ""

        body = f"""
        <section class="grid">
          <div class="panel">
            <div class="ptitle"><span>Hardware &amp; Compression Config</span></div>
            <div class="ctrl">
              <label class="clbl" for="hw-sel"><span>Target Silicon</span></label>
              <select id="hw-sel">
                <option value="256">ARM Cortex-M4 (256 KB SRAM)</option>
                <option value="512">ESP32-S3 Vector (512 KB SRAM)</option>
                <option value="4096">Raspberry Pi 4 (Cortex-A72)</option>
                <option value="8192">Jetson Orin Nano (NPU)</option>
              </select>
            </div>
            <div class="ctrl">
              <label class="clbl" for="bit-sel"><span>Quantization Precision</span></label>
              <select id="bit-sel">
                <option value="32">FP32 (Full Precision)</option>
                <option value="16">FP16 (Half Precision)</option>
                <option value="8" selected>INT8 (CMSIS-NN / TFLite Quantized)</option>
                <option value="4">INT4 (Ultra-Compact Weight Packing)</option>
              </select>
            </div>
            <div class="ctrl">
              <div class="clbl"><span>Channel Pruning Sparsity</span><span class="vtag" id="lbl-sp">35%</span></div>
              <input type="range" id="sp-sl" min="0" max="85" step="5" value="35" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>Base Model Parameters (K)</span><span class="vtag" id="lbl-pk">180K</span></div>
              <input type="range" id="pk-sl" min="40" max="800" step="20" value="180" />
            </div>
            {pad_html}
          </div>
          <div class="panel">
            <div class="ptitle"><span>Pareto Latency vs Accuracy &amp; SRAM Check</span><span class="badge" id="fit-badge">FITS IN SRAM</span></div>
            <div class="kpis">
              <div class="kpi"><span class="klbl">SRAM Arena</span><span class="kval" id="k-sram">0 KB</span></div>
              <div class="kpi"><span class="klbl">Latency</span><span class="kval" id="k-lat">0 ms</span></div>
              <div class="kpi"><span class="klbl">Top-1 Acc</span><span class="kval" id="k-acc">0%</span></div>
              <div class="kpi"><span class="klbl">Throughput</span><span class="kval" id="k-fps">0 FPS</span></div>
            </div>
            <div class="cbox"><canvas id="pareto-canvas" width="640" height="310"></canvas></div>
          </div>
        </section>"""

        pad_js = """
        const pad = document.getElementById("pad-canvas");
        const pCtx = pad.getContext("2d");
        const grid = new Float32Array(256);
        let drawing = false;

        function renderPad() {
          pCtx.fillStyle = "#0b0d12";
          pCtx.fillRect(0, 0, 256, 256);
          let edgeSum = 0, centerSum = 0, ringSum = 0;
          for (let y = 0; y < 16; y++) {
            for (let x = 0; x < 16; x++) {
              const v = grid[y * 16 + x];
              if (v > 0) {
                pCtx.fillStyle = `rgba(245, 158, 11, ${v})`;
                pCtx.fillRect(x * 16, y * 16, 15, 15);
              }
              const r = Math.hypot(x - 7.5, y - 7.5);
              if (r < 3.5) centerSum += v;
              else if (r < 6.5) ringSum += v;
              else edgeSum += v;
            }
          }
          const tot = centerSum + ringSum + edgeSum + 1e-5;
          const sBolt = Math.exp(centerSum * 0.6 - ringSum * 0.2);
          const sGear = Math.exp(ringSum * 0.7 - centerSum * 0.15);
          const sBlank = Math.exp(Math.max(0, 4 - tot));
          const norm = sBolt + sGear + sBlank;
          const cls = tot < 1.5 ? ["Idle / Blank", sBlank / norm] : sGear > sBolt ? ["Cog / Gear", sGear / norm] : ["Fastener / Bolt", sBolt / norm];
          document.getElementById("pad-pred").textContent = `INT8 Micro-Pred: ${cls[0]} (${(cls[1]*100).toFixed(1)}%)`;
        }
        function paintAt(ev) {
          const rect = pad.getBoundingClientRect();
          const gx = Math.floor(((ev.clientX - rect.left) / rect.width) * 16);
          const gy = Math.floor(((ev.clientY - rect.top) / rect.height) * 16);
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            const nx = gx + dx, ny = gy + dy;
            if (nx >= 0 && nx < 16 && ny >= 0 && ny < 16) grid[ny * 16 + nx] = 1;
          }
          renderPad();
        }
        pad.addEventListener("pointerdown", (e) => { drawing = true; paintAt(e); });
        pad.addEventListener("pointermove", (e) => { if (drawing) paintAt(e); });
        window.addEventListener("pointerup", () => { drawing = false; });
        document.getElementById("pre-clear").addEventListener("click", () => { grid.fill(0); renderPad(); });
        document.getElementById("pre-bolt").addEventListener("click", () => {
          grid.fill(0);
          for (let y = 3; y <= 12; y++) for (let x = 6; x <= 9; x++) grid[y * 16 + x] = 1;
          for (let x = 4; x <= 11; x++) { grid[3 * 16 + x] = 1; grid[4 * 16 + x] = 1; }
          renderPad();
        });
        document.getElementById("pre-gear").addEventListener("click", () => {
          grid.fill(0);
          for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
            const r = Math.hypot(x - 7.5, y - 7.5);
            if (r >= 3.5 && r <= 6.2) grid[y * 16 + x] = 1;
          }
          renderPad();
        });
        document.getElementById("pre-bolt").click();
        """ if has_pad else ""

        script = f"""
        const hwEl = document.getElementById("hw-sel"), bitEl = document.getElementById("bit-sel");
        const spEl = document.getElementById("sp-sl"), pkEl = document.getElementById("pk-sl");
        const canvas = document.getElementById("pareto-canvas"), ctx = canvas.getContext("2d");

        function sim(pk, sp, b) {{
          const eff = pk * 1000 * (1 - sp * 0.88);
          const sram = (eff * (b / 8)) / 1024 + 42;
          const simd = {{32:1, 16:1.8, 8:3.4, 4:4.9}}[b];
          const lat = Math.max(1.4, (pk * 0.085) * (1 - 0.62 * sp) / simd);
          const qDrop = {{32:0, 16:0.002, 8:0.009, 4:0.042}}[b];
          const acc = Math.max(0.55, 0.945 - qDrop - 0.14 * Math.pow(sp, 2.3));
          return {{ sram, lat, acc }};
        }}

        function update() {{
          const budget = parseFloat(hwEl.value), bits = parseInt(bitEl.value, 10);
          const sp = parseFloat(spEl.value) / 100, pk = parseFloat(pkEl.value);
          document.getElementById("lbl-sp").textContent = Math.round(sp * 100) + "%";
          document.getElementById("lbl-pk").textContent = pk + "K";

          const cur = sim(pk, sp, bits);
          const fits = cur.sram <= budget;
          document.getElementById("k-sram").textContent = cur.sram.toFixed(1) + " KB";
          document.getElementById("k-lat").textContent = cur.lat.toFixed(2) + " ms";
          document.getElementById("k-acc").textContent = (cur.acc * 100).toFixed(1) + "%";
          document.getElementById("k-fps").textContent = Math.round(1000 / cur.lat) + " FPS";
          const fb = document.getElementById("fit-badge");
          fb.textContent = fits ? "FITS IN SRAM" : "SRAM OVERFLOW";
          fb.style.color = fits ? "#34d399" : "#f43f5e";
          fb.style.borderColor = fits ? "#34d399" : "#f43f5e";

          const W = canvas.width, H = canvas.height, pad = 42;
          ctx.fillStyle = "#131722";
          ctx.fillRect(0, 0, W, H);
          ctx.strokeStyle = "rgba(255,255,255,0.14)";
          ctx.strokeRect(pad, pad, W - pad * 2, H - pad * 2);

          const maxLat = Math.max(25, sim(pk, 0, 32).lat * 1.1);
          const configs = [[32,"#94a3b8"],[16,"#38bdf8"],[8,"#f59e0b"],[4,"#f43f5e"]];
          configs.forEach(([b, col]) => {{
            ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.beginPath();
            [0, 0.25, 0.5, 0.75].forEach((s, idx) => {{
              const p = sim(pk, s, b);
              const x = pad + (p.lat / maxLat) * (W - pad * 2);
              const y = H - pad - ((p.acc - 0.55) / 0.42) * (H - pad * 2);
              if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }});
            ctx.stroke();
          }});
          const cx = pad + (cur.lat / maxLat) * (W - pad * 2);
          const cy = H - pad - ((cur.acc - 0.55) / 0.42) * (H - pad * 2);
          ctx.fillStyle = "#22c55e";
          ctx.beginPath(); ctx.arc(cx, cy, 7, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = "#cbd5e1"; ctx.font = "600 12px Inter, sans-serif";
          ctx.fillText("Latency (ms) vs Quantized Accuracy (%)", pad, 24);
        }}
        [hwEl, bitEl, spEl, pkEl].forEach((e) => e.addEventListener("input", update));
        update();
        {pad_js}"""
        return body, script

    # 2. EDGE VISION
    if suite == "edge_vision":
        v_mode, v_title = VISION_MODES[num]
        body = f"""
        <section class="grid">
          <div class="panel">
            <div class="ptitle"><span>Inference &amp; NMS Controls</span><button class="btn pri" id="pause-cam" type="button">Pause Feed</button></div>
            <div class="ctrl">
              <div class="clbl"><span>Confidence Threshold</span><span class="vtag" id="lbl-conf">0.45</span></div>
              <input type="range" id="conf-sl" min="0.20" max="0.90" step="0.05" value="0.45" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>NMS IoU Overlap Cutoff</span><span class="vtag" id="lbl-iou">0.50</span></div>
              <input type="range" id="iou-sl" min="0.15" max="0.85" step="0.05" value="0.50" />
            </div>
            <div class="ctrl">
              <label class="clbl" for="cam-mode"><span>Overlay Shader Mode</span></label>
              <select id="cam-mode">
                <option value="rgb">Edge Optical RGB</option>
                <option value="thermal">IR Thermal / High Contrast</option>
              </select>
            </div>
            <div class="twrap">
              <table>
                <thead><tr><th>ROI Label</th><th>Score</th><th>IoU</th><th>State</th></tr></thead>
                <tbody id="det-rows"></tbody>
              </table>
            </div>
          </div>
          <div class="panel">
            <div class="ptitle"><span>{v_title}</span><span class="badge" id="fps-badge">68.5 FPS</span></div>
            <div class="cbox"><canvas id="cam-canvas" width="620" height="350"></canvas></div>
          </div>
        </section>"""
        script = f"""
        const V_MODE = "{v_mode}";
        const confEl = document.getElementById("conf-sl"), iouEl = document.getElementById("iou-sl"), modeEl = document.getElementById("cam-mode");
        const canvas = document.getElementById("cam-canvas"), ctx = canvas.getContext("2d");
        let runCam = true, tick = 0;

        function iou(a, b) {{
          const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
          const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
          const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
          return inter / (a.w * a.h + b.w * b.h - inter + 1e-5);
        }}

        function drawCam() {{
          const conf = parseFloat(confEl.value), iouCut = parseFloat(iouEl.value), ir = modeEl.value === "thermal";
          document.getElementById("lbl-conf").textContent = conf.toFixed(2);
          document.getElementById("lbl-iou").textContent = iouCut.toFixed(2);
          const W = canvas.width, H = canvas.height;
          ctx.fillStyle = ir ? "#12091d" : "#0b1420";
          ctx.fillRect(0, 0, W, H);
          ctx.strokeStyle = ir ? "rgba(244,63,94,0.16)" : "rgba(6,182,212,0.14)";
          for (let g = 0; g < W; g += 40) {{ ctx.beginPath(); ctx.moveTo(g, 0); ctx.lineTo(g, H); ctx.stroke(); }}

          const dx = Math.sin(tick * 0.03) * 35;
          const raw = [
            {{ lbl: V_MODE.toUpperCase() + " #1", x: 110 + dx, y: 95, w: 135, h: 105, s: 0.93 }},
            {{ lbl: "DUP_ANCHOR", x: 132 + dx, y: 112, w: 130, h: 100, s: 0.62 }},
            {{ lbl: V_MODE.toUpperCase() + " #2", x: 370 - dx * 0.6, y: 135, w: 145, h: 110, s: 0.86 }},
            {{ lbl: "LOW_CONF_ROI", x: 265, y: 50, w: 80, h: 65, s: 0.37 }}
          ];
          const kept = [];
          const rows = [];
          raw.sort((a, b) => b.s - a.s).forEach((b) => {{
            let maxIou = 0;
            for (const k of kept) maxIou = Math.max(maxIou, iou(b, k));
            const pass = b.s >= conf && maxIou <= iouCut;
            if (pass) kept.push(b);
            rows.push(`<tr><td>${{b.lbl}}</td><td>${{(b.s*100).toFixed(0)}}%</td><td>${{maxIou.toFixed(2)}}</td><td style="font-weight:700;color:${{pass?'#34d399':'#f43f5e'}}">${{pass?'KEPT':'SUPPRESSED'}}</td></tr>`);
            if (pass) {{
              ctx.strokeStyle = ir ? "#f43f5e" : "#22d3ee"; ctx.lineWidth = 3;
              ctx.strokeRect(b.x, b.y, b.w, b.h);
              ctx.fillStyle = ir ? "#f43f5e" : "#22d3ee";
              ctx.fillRect(b.x, b.y - 20, b.w, 20);
              ctx.fillStyle = "#04121f"; ctx.font = "700 11px Inter, sans-serif";
              ctx.fillText(`${{b.lbl}} (${{(b.s*100).toFixed(0)}}%)`, b.x + 6, b.y - 6);
            }}
          }});
          document.getElementById("det-rows").innerHTML = rows.join("");
          if (runCam) {{ tick++; requestAnimationFrame(drawCam); }}
        }}
        document.getElementById("pause-cam").addEventListener("click", (e) => {{
          runCam = !runCam; e.target.textContent = runCam ? "Pause Feed" : "Resume Feed";
          if (runCam) requestAnimationFrame(drawCam);
        }});
        [confEl, iouEl, modeEl].forEach((el) => el.addEventListener("input", () => {{ if (!runCam) drawCam(); }}));
        drawCam();"""
        return body, script

    # 3. IOT TELEMETRY & REAL DFT SPECTRUM
    if suite == "iot_telemetry":
        body = f"""
        <section class="grid">
          <div class="panel">
            <div class="ptitle"><span>Sensor Bus &amp; Bearing Controls</span><button class="btn pri" id="run-btn" type="button">Pause Bus</button></div>
            <div class="ctrl">
              <div class="clbl"><span>Primary Cadence (RPM / Hz)</span><span class="vtag" id="lbl-rpm">1800 RPM</span></div>
              <input type="range" id="rpm-sl" min="600" max="3600" step="100" value="1800" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>Fault Harmonic / Spike Intensity</span><span class="vtag" id="lbl-flt">0.80 g</span></div>
              <input type="range" id="flt-sl" min="0" max="2.0" step="0.1" value="0.8" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>Z-Score Alarm Threshold</span><span class="vtag" id="lbl-z">2.5 sigma</span></div>
              <input type="range" id="z-sl" min="1.2" max="4.5" step="0.1" value="2.5" />
            </div>
            <div class="kpis">
              <div class="kpi"><span class="klbl">Peak FFT Freq</span><span class="kval" id="k-freq">30 Hz</span></div>
              <div class="kpi"><span class="klbl">Estimated RUL</span><span class="kval" id="k-rul">470 hrs</span></div>
              <div class="kpi"><span class="klbl">Bus Status</span><span class="kval" id="k-stat">NOMINAL</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="ptitle"><span>Time-Domain Signal &amp; Live DFT Magnitude</span><span class="badge">LIVE EDGE DSP</span></div>
            <div class="cbox"><canvas id="wave-c" width="640" height="190"></canvas></div>
            <div class="cbox"><canvas id="fft-c" width="640" height="180"></canvas></div>
          </div>
        </section>"""
        script = """
        const rpmEl = document.getElementById("rpm-sl"), fltEl = document.getElementById("flt-sl"), zEl = document.getElementById("z-sl");
        const wC = document.getElementById("wave-c"), wCtx = wC.getContext("2d");
        const fC = document.getElementById("fft-c"), fCtx = fC.getContext("2d");
        let run = true, ph = 0;

        function tickBus() {
          const rpm = parseInt(rpmEl.value, 10), flt = parseFloat(fltEl.value), zCut = parseFloat(zEl.value);
          document.getElementById("lbl-rpm").textContent = rpm + " RPM";
          document.getElementById("lbl-flt").textContent = flt.toFixed(2) + " g";
          document.getElementById("lbl-z").textContent = zCut.toFixed(1) + " sigma";

          const N = 128, fs = 256, f0 = rpm / 60, bpfo = f0 * 3.15;
          const samples = new Float32Array(N);
          let peakAbs = 0;
          for (let n = 0; n < N; n++) {
            const t = (n / fs) + ph * 0.04;
            const v = Math.sin(2 * Math.PI * f0 * t) + flt * Math.sin(2 * Math.PI * bpfo * t) + 0.16 * Math.sin(n * 19.3 + ph);
            samples[n] = v;
            if (Math.abs(v) > peakAbs) peakAbs = Math.abs(v);
          }

          // Real DFT across 48 frequency bins
          const bins = [];
          let maxMag = 0, peakBin = 0;
          for (let k = 1; k <= 48; k++) {
            let re = 0, im = 0;
            const f = (k * fs) / N;
            for (let n = 0; n < N; n++) {
              const ang = (2 * Math.PI * k * n) / N;
              re += samples[n] * Math.cos(ang);
              im -= samples[n] * Math.sin(ang);
            }
            const mag = Math.hypot(re, im) / (N / 2);
            bins.push({ f, mag });
            if (mag > maxMag) { maxMag = mag; peakBin = f; }
          }

          document.getElementById("k-freq").textContent = Math.round(peakBin) + " Hz";
          document.getElementById("k-rul").textContent = Math.max(12, Math.round(720 - flt * 310)) + " hrs";
          const st = document.getElementById("k-stat");
          const alertOn = peakAbs > zCut * 0.72;
          st.textContent = alertOn ? "FAULT ALARM" : "NOMINAL";
          st.style.color = alertOn ? "#f43f5e" : "#10b981";

          wCtx.fillStyle = "#040d0a"; wCtx.fillRect(0, 0, wC.width, wC.height);
          wCtx.strokeStyle = alertOn ? "#fbbf24" : "#10b981"; wCtx.lineWidth = 2.2; wCtx.beginPath();
          for (let i = 0; i < N; i++) {
            const x = (i / (N - 1)) * wC.width, y = wC.height * 0.5 - samples[i] * (wC.height * 0.16);
            if (i === 0) wCtx.moveTo(x, y); else wCtx.lineTo(x, y);
          }
          wCtx.stroke();

          fCtx.fillStyle = "#061510"; fCtx.fillRect(0, 0, fC.width, fC.height);
          const bw = (fC.width - 24) / bins.length;
          bins.forEach((b, i) => {
            const bh = Math.min(fC.height - 28, (b.mag / Math.max(1.5, maxMag)) * (fC.height - 32));
            fCtx.fillStyle = b.f > 50 && flt > 0.9 ? "#f43f5e" : "#34d399";
            fCtx.fillRect(12 + i * bw, fC.height - bh - 18, bw - 2, bh);
          });
          fCtx.fillStyle = "#86efac"; fCtx.font = "600 11px Inter, sans-serif";
          fCtx.fillText("Real-Time Discrete Fourier Transform (DFT) Harmonic Spectrum", 12, 15);
          if (run) { ph += 0.12; requestAnimationFrame(tickBus); }
        }
        document.getElementById("run-btn").addEventListener("click", (e) => {
          run = !run; e.target.textContent = run ? "Pause Bus" : "Resume Bus";
          if (run) requestAnimationFrame(tickBus);
        });
        [rpmEl, fltEl, zEl].forEach((e) => e.addEventListener("input", () => { if (!run) tickBus(); }));
        tickBus();"""
        return body, script

    # 4. EDGE AUDIO & KWS
    if suite == "edge_audio":
        body = f"""
        <section class="grid">
          <div class="panel">
            <div class="ptitle"><span>Wake-Word Phrase &amp; DSP Thresholds</span></div>
            <div class="btns">
              <button class="btn pri" data-kw="Hey Edge" type="button">"Hey Edge"</button>
              <button class="btn" data-kw="Lights On" type="button">"Lights On"</button>
              <button class="btn" data-kw="Fan Noise" type="button">Ambient Noise</button>
            </div>
            <div class="ctrl">
              <div class="clbl"><span>SNR (dB)</span><span class="vtag" id="lbl-snr">16 dB</span></div>
              <input type="range" id="snr-sl" min="-5" max="30" step="1" value="16" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>VAD Energy Gate</span><span class="vtag" id="lbl-vad">0.22</span></div>
              <input type="range" id="vad-sl" min="0.05" max="0.65" step="0.01" value="0.22" />
            </div>
            <div class="kpis">
              <div class="kpi"><span class="klbl">Detected KWS</span><span class="kval" id="k-kw">Hey Edge</span></div>
              <div class="kpi"><span class="klbl">Frame Energy</span><span class="kval" id="k-eng">0.72</span></div>
              <div class="kpi"><span class="klbl">Confidence</span><span class="kval" id="k-cf">94%</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="ptitle"><span>16-Band Mel Filterbank &amp; PCM Frame</span><span class="badge">ULTRA-LOW POWER DSP</span></div>
            <div class="cbox"><canvas id="mel-c" width="640" height="290"></canvas></div>
          </div>
        </section>"""
        script = """
        const snrEl = document.getElementById("snr-sl"), vadEl = document.getElementById("vad-sl");
        const canvas = document.getElementById("mel-c"), ctx = canvas.getContext("2d");
        let activeKw = "Hey Edge";

        function drawAudio() {
          const snr = parseFloat(snrEl.value), vad = parseFloat(vadEl.value);
          document.getElementById("lbl-snr").textContent = snr + " dB";
          document.getElementById("lbl-vad").textContent = vad.toFixed(2);
          const peakBand = activeKw === "Hey Edge" ? 5 : activeKw === "Lights On" ? 10 : 2;
          const baseAmp = activeKw === "Fan Noise" ? 0.24 : 0.86;
          const noise = Math.max(0.02, 0.35 * Math.pow(10, -snr / 25));

          const bands = [];
          let sumE = 0;
          for (let b = 0; b < 16; b++) {
            const val = Math.min(1, baseAmp * Math.exp(-Math.pow((b - peakBand) / 2.6, 2)) + noise * ((b % 3) + 1) * 0.35);
            bands.push(val); sumE += val;
          }
          const avgE = sumE / 16;
          const triggered = avgE >= vad && activeKw !== "Fan Noise";
          document.getElementById("k-eng").textContent = avgE.toFixed(2);
          document.getElementById("k-kw").textContent = avgE < vad ? "VAD SLEEP" : activeKw;
          document.getElementById("k-cf").textContent = triggered ? Math.min(98, Math.round(78 + snr * 0.6)) + "%" : "Idle";

          const W = canvas.width, H = canvas.height;
          ctx.fillStyle = "#140e24"; ctx.fillRect(0, 0, W, H);
          const bw = (W - 40) / 16;
          bands.forEach((v, i) => {
            const h = v * (H - 55);
            ctx.fillStyle = v > vad ? "#a855f7" : "#4c1d95";
            ctx.fillRect(20 + i * bw + 4, H - h - 24, bw - 8, h);
            ctx.fillStyle = "#c4b5fd"; ctx.font = "600 10px Inter, sans-serif";
            ctx.fillText("M" + (i + 1), 20 + i * bw + 6, H - 8);
          });
          const vy = H - vad * (H - 55) - 24;
          ctx.strokeStyle = "#f43f5e"; ctx.setLineDash([6, 4]);
          ctx.beginPath(); ctx.moveTo(20, vy); ctx.lineTo(W - 20, vy); ctx.stroke();
          ctx.setLineDash([]);
        }
        document.querySelectorAll("[data-kw]").forEach((b) => b.addEventListener("click", () => { activeKw = b.dataset.kw; drawAudio(); }));
        [snrEl, vadEl].forEach((e) => e.addEventListener("input", drawAudio));
        drawAudio();"""
        return body, script

    # 5. ENERGY & BATTERY MPC
    if suite == "energy_grid":
        body = f"""
        <section class="grid">
          <div class="panel">
            <div class="ptitle"><span>MPC &amp; Battery Constraints</span></div>
            <div class="ctrl">
              <div class="clbl"><span>AI Inference Duty Cycle</span><span class="vtag" id="lbl-dc">55%</span></div>
              <input type="range" id="dc-sl" min="15" max="100" step="5" value="55" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>Peak Tariff Multiplier</span><span class="vtag" id="lbl-tf">2.4x</span></div>
              <input type="range" id="tf-sl" min="1.2" max="4.0" step="0.1" value="2.4" />
            </div>
            <div class="ctrl">
              <div class="clbl"><span>Edge Battery Capacity (Wh)</span><span class="vtag" id="lbl-bat">48 Wh</span></div>
              <input type="range" id="bat-sl" min="12" max="240" step="6" value="48" />
            </div>
            <div class="kpis">
              <div class="kpi"><span class="klbl">Energy Saved</span><span class="kval" id="k-sav">0%</span></div>
              <div class="kpi"><span class="klbl">Battery Runtime</span><span class="kval" id="k-run">0 hrs</span></div>
              <div class="kpi"><span class="klbl">Peak Load Cut</span><span class="kval" id="k-cut">0 kW</span></div>
            </div>
          </div>
          <div class="panel">
            <div class="ptitle"><span>24-Hour MPC Dispatch Curve</span><span class="badge">SMART ENERGY MPC</span></div>
            <div class="cbox"><canvas id="mp-c" width="640" height="300"></canvas></div>
          </div>
        </section>"""
        script = """
        const dcEl = document.getElementById("dc-sl"), tfEl = document.getElementById("tf-sl"), batEl = document.getElementById("bat-sl");
        const canvas = document.getElementById("mp-c"), ctx = canvas.getContext("2d");

        function updateMPC() {
          const dc = parseFloat(dcEl.value) / 100, tf = parseFloat(tfEl.value), bat = parseFloat(batEl.value);
          document.getElementById("lbl-dc").textContent = Math.round(dc * 100) + "%";
          document.getElementById("lbl-tf").textContent = tf.toFixed(1) + "x";
          document.getElementById("lbl-bat").textContent = bat + " Wh";

          const base = [], opt = [];
          let bSum = 0, oSum = 0;
          for (let h = 0; h < 24; h++) {
            const b = 1.4 + 1.5 * Math.pow(Math.sin(((h - 8) * Math.PI) / 14), 2);
            const o = b * (0.58 + 0.42 * dc);
            base.push(b); opt.push(o); bSum += b; oSum += o;
          }
          const sav = ((bSum - oSum) / bSum) * 100;
          const avgW = 1.2 + 3.8 * dc;
          document.getElementById("k-sav").textContent = sav.toFixed(1) + "%";
          document.getElementById("k-run").textContent = (bat / avgW).toFixed(1) + " hrs";
          document.getElementById("k-cut").textContent = (Math.max(...base) - Math.max(...opt)).toFixed(2) + " kW";

          const W = canvas.width, H = canvas.height, pad = 40;
          ctx.fillStyle = "#0c1b11"; ctx.fillRect(0, 0, W, H);
          ctx.strokeStyle = "rgba(134,239,172,0.18)"; ctx.strokeRect(pad, pad, W - pad * 2, H - pad * 2);

          function plot(arr, col, dash) {
            ctx.strokeStyle = col; ctx.lineWidth = 3;
            ctx.setLineDash(dash ? [6, 5] : []);
            ctx.beginPath();
            arr.forEach((v, i) => {
              const x = pad + (i / 23) * (W - pad * 2), y = H - pad - (v / 3.4) * (H - pad * 2);
              if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.stroke(); ctx.setLineDash([]);
          }
          plot(base, "#94a3b8", true);
          plot(opt, "#22c55e", false);
          ctx.font = "600 12px Inter, sans-serif";
          ctx.fillStyle = "#94a3b8"; ctx.fillText("Baseline Demand (kW)", pad + 10, 24);
          ctx.fillStyle = "#22c55e"; ctx.fillText("AI-Scheduled MPC Load (kW)", pad + 175, 24);
        }
        [dcEl, tfEl, batEl].forEach((e) => e.addEventListener("input", updateMPC));
        updateMPC();"""
        return body, script

    # 6. FEDERATED LEARNING & EDGEOPS TWIN
    body = f"""
    <section class="grid">
      <div class="panel">
        <div class="ptitle"><span>FedAvg &amp; Security Controls</span><button class="btn" id="rogue-btn" type="button">Inject Rogue Node</button></div>
        <div class="ctrl">
          <div class="clbl"><span>Connected Edge Clients (K)</span><span class="vtag" id="lbl-cl">16</span></div>
          <input type="range" id="cl-sl" min="4" max="32" step="2" value="16" />
        </div>
        <div class="ctrl">
          <div class="clbl"><span>DP Gaussian Sigma (Privacy)</span><span class="vtag" id="lbl-dp">0.35</span></div>
          <input type="range" id="dp-sl" min="0" max="1.5" step="0.05" value="0.35" />
        </div>
        <div class="ctrl">
          <div class="clbl"><span>Communication Rounds (R)</span><span class="vtag" id="lbl-rd">25</span></div>
          <input type="range" id="rd-sl" min="10" max="60" step="5" value="25" />
        </div>
        <div class="kpis">
          <div class="kpi"><span class="klbl">Global Accuracy</span><span class="kval" id="k-gacc">89%</span></div>
          <div class="kpi"><span class="klbl">Privacy (eps)</span><span class="kval" id="k-eps">24.3</span></div>
          <div class="kpi"><span class="klbl">Fleet Security</span><span class="kval" id="k-sec">VERIFIED</span></div>
        </div>
      </div>
      <div class="panel">
        <div class="ptitle"><span>Edge Twin Mesh &amp; Convergence</span><span class="badge">FEDAVG + DP + IDS</span></div>
        <div class="cbox"><canvas id="fed-c" width="640" height="310"></canvas></div>
      </div>
    </section>"""
    script = """
    const clEl = document.getElementById("cl-sl"), dpEl = document.getElementById("dp-sl"), rdEl = document.getElementById("rd-sl");
    const canvas = document.getElementById("fed-c"), ctx = canvas.getContext("2d");
    let rogue = false;

    function updateFed() {
      const K = parseInt(clEl.value, 10), sigma = parseFloat(dpEl.value), R = parseInt(rdEl.value, 10);
      document.getElementById("lbl-cl").textContent = K;
      document.getElementById("lbl-dp").textContent = sigma.toFixed(2);
      document.getElementById("lbl-rd").textContent = R;

      const pts = [];
      for (let r = 1; r <= R; r++) {
        let a = 0.54 + 0.39 * (1 - Math.exp(-r / (12 - Math.min(8, K * 0.16)))) - 0.06 * sigma;
        if (rogue) a -= 0.14;
        pts.push(Math.max(0.35, Math.min(0.96, a)));
      }
      const eps = sigma > 0 ? (8.5 / Math.max(0.15, sigma)).toFixed(1) : "Inf";
      document.getElementById("k-gacc").textContent = (pts[pts.length - 1] * 100).toFixed(1) + "%";
      document.getElementById("k-eps").textContent = eps;
      const sc = document.getElementById("k-sec");
      sc.textContent = rogue ? "ALERT: QUARANTINE" : "VERIFIED";
      sc.style.color = rogue ? "#f43f5e" : "#34d399";

      const W = canvas.width, H = canvas.height, pad = 42;
      ctx.fillStyle = "#10142b"; ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(165,180,252,0.18)"; ctx.strokeRect(pad, pad, W - pad * 2, H - pad * 2);
      ctx.strokeStyle = rogue ? "#f43f5e" : "#818cf8"; ctx.lineWidth = 3; ctx.beginPath();
      pts.forEach((v, i) => {
        const x = pad + (i / (pts.length - 1)) * (W - pad * 2);
        const y = H - pad - ((v - 0.3) / 0.7) * (H - pad * 2);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Draw mini fleet ring indicator on right corner
      const cx = W - 110, cy = 110, rad = 48;
      ctx.fillStyle = "#6366f1"; ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
      for (let i = 0; i < Math.min(K, 12); i++) {
        const ang = (i / Math.min(K, 12)) * Math.PI * 2;
        const nx = cx + Math.cos(ang) * rad, ny = cy + Math.sin(ang) * rad;
        ctx.strokeStyle = "rgba(165,180,252,0.3)";
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(nx, ny); ctx.stroke();
        ctx.fillStyle = (rogue && i === 0) ? "#f43f5e" : "#34d399";
        ctx.beginPath(); ctx.arc(nx, ny, 4.5, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = "#eef2ff"; ctx.font = "600 12px Inter, sans-serif";
      ctx.fillText(`FedAvg Convergence Curve (R=${R}, K=${K} nodes)`, pad, 24);
    }
    document.getElementById("rogue-btn").addEventListener("click", (e) => {
      rogue = !rogue; e.target.textContent = rogue ? "Quarantine Rogue Node" : "Inject Rogue Node";
      updateFed();
    });
    [clEl, dpEl, rdEl].forEach((e) => e.addEventListener("input", updateFed));
    updateFed();"""
    return body, script


def render_html(num: int, meta: dict) -> str:
    suite = meta["suite"]
    css = theme_css(suite)
    body, script = build_domain_ui(num, meta)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PROJECT_0{num} · {meta['title']} | Edge AI Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet" />
  <style>{css}</style>
</head>
<body>
  <header class="topbar">
    <div class="container topbar-inner">
      <div class="brand"><span class="dot"></span><span>PROJECT_0{num}</span><span>·</span><span>{meta['title']}</span></div>
      <nav class="nav" aria-label="Navigation">
        <a href="../index.html">Category 20 Portal</a>
        <a href="../../showcase/index.html">1,000 AI Showcase</a>
        <a href="README.md">README</a>
      </nav>
    </div>
  </header>

  <main class="container">
    <section class="hero">
      <div>
        <h1>{meta['title']}</h1>
        <p>{meta['tagline']}</p>
      </div>
      <span class="badge">{SUITES[suite]['label']}</span>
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
    pkgs = ["numpy>=1.24.0", "pandas>=2.0.0", "scikit-learn>=1.3.0", "streamlit>=1.32.0", "plotly>=5.18.0"]
    existing = []
    if req_path.exists():
        existing = [ln.strip() for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    have = {ln.split(">=")[0].split("==")[0].split("<")[0].strip().lower() for ln in existing}
    for p in pkgs:
        if p.split(">=")[0].lower() not in have:
            existing.append(p)
    req_path.write_text("\n".join(existing) + "\n", encoding="utf-8")


def update_readme(readme_path: Path, num: int, meta: dict) -> None:
    text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else f"# {meta['title']}\n"
    marker = "## 🌐 Interactive Edge AI & IoT Studio"
    section = f"""{marker}

- **Responsive Web Studio:** Open [`index.html`](index.html) directly in any browser (desktop or mobile).
- **Interactive Streamlit Lab:**
  ```bash
  streamlit run app.py
  ```
- **Category Portal:** Browse all 40 Edge AI & IoT labs in [`../index.html`](../index.html).
"""
    if marker in text:
        before, _ = text.split(marker, 1)
        new_text = before.rstrip() + "\n\n" + section
    else:
        footer = "*Part of the 1,000 AI Projects Implementation Library.*"
        if footer in text:
            before, after = text.split(footer, 1)
            new_text = before.rstrip() + "\n\n" + section + "\n" + footer + after
        else:
            new_text = text.rstrip() + "\n\n" + section
    readme_path.write_text(new_text, encoding="utf-8")


def main() -> None:
    built = 0
    for num, meta in sorted(CAT20_PROJECTS.items()):
        pdir = CAT20 / meta["folder"]
        if not pdir.exists():
            raise FileNotFoundError(f"Missing folder: {pdir}")
        (pdir / "index.html").write_text(render_html(num, meta), encoding="utf-8")
        app_code = (
            f'"""Locked Streamlit Studio for PROJECT_0{num}: {meta["title"]}."""\n'
            "from pathlib import Path\nimport sys\nimport streamlit as st\n\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "from edge_core import render_cat20_studio\n\n"
            "st.set_page_config(\n"
            f'    page_title="PROJECT_0{num} · {meta["title"]}",\n'
            '    page_icon="⚡",\n'
            '    layout="wide",\n'
            ")\n\n"
            'if __name__ == "__main__":\n'
            f"    render_cat20_studio(default_num={num}, locked=True)\n"
        )
        (pdir / "app.py").write_text(app_code, encoding="utf-8")
        update_requirements(pdir / "requirements.txt")
        update_readme(pdir / "README.md", num, meta)
        built += 1
    print(f"Successfully built {built} responsive Category 20 Edge AI & IoT UIs (no .bat files).")


if __name__ == "__main__":
    main()
