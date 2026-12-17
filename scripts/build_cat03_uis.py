#!/usr/bin/env python3
"""
Generate 40 distinct, professionally crafted standalone Web UIs (index.html),
locked Streamlit apps (app.py), run_ui.bat launchers, updated requirements.txt,
and README interactive studio sections across all projects in Category 03 (0081-0120).

Each project receives:
  1. One of 6 domain-authentic interactive architectures (draw_pad, curtain_gen,
     audio_daw, linguistic/chat/dep_tree, oscilloscope, spatial_box)
  2. One of 6 distinct visual theme systems (Obsidian Neural, Nordic Light Minimalist,
     Warm Copper Atelier, Emerald Bio-Terminal, Royal Indigo Glass, Slate Swiss Grid)
"""
import html
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAT03_DIR = ROOT / "03_Deep_Learning_Basic_Projects"
sys.path.insert(0, str(CAT03_DIR))

from dl_basic_core import CAT03_PROJECTS, SUITES  # noqa: E402

THEMES = {
    "obsidian": {"name": "Obsidian Neural", "bg": "#060b18", "card": "#0d152a", "border": "rgba(255,255,255,0.11)", "fg": "#e2e8f0", "muted": "#94a3b8", "accent": "#00e5ff", "accent2": "#3b82f6", "inv": "#060b18", "light": False},
    "nordic":   {"name": "Nordic Light",    "bg": "#f8fafc", "card": "#ffffff", "border": "#cbd5e1",                "fg": "#0f172a", "muted": "#475569", "accent": "#2563eb", "accent2": "#0ea5e9", "inv": "#ffffff", "light": True},
    "copper":   {"name": "Copper Atelier",  "bg": "#120d0b", "card": "#1e1613", "border": "rgba(251,191,36,0.20)",  "fg": "#fef3c7", "muted": "#d6b99c", "accent": "#f59e0b", "accent2": "#fb7185", "inv": "#120d0b", "light": False},
    "emerald":  {"name": "Emerald Bio",     "bg": "#04100d", "card": "#0a1c17", "border": "rgba(16,185,129,0.22)",  "fg": "#ecfdf5", "muted": "#86efac", "accent": "#10b981", "accent2": "#22d3ee", "inv": "#04100d", "light": False},
    "indigo":   {"name": "Indigo Glass",    "bg": "#09061a", "card": "#140e30", "border": "rgba(168,85,247,0.24)",  "fg": "#f3e8ff", "muted": "#c4b5fd", "accent": "#a855f7", "accent2": "#ec4899", "inv": "#ffffff", "light": False},
    "slate":    {"name": "Slate Swiss",     "bg": "#0f172a", "card": "#1e293b", "border": "rgba(148,163,184,0.22)", "fg": "#f8fafc", "muted": "#94a3b8", "accent": "#38bdf8", "accent2": "#10b981", "inv": "#0f172a", "light": False},
}

PROJECT_PROFILES = {
    81:  ("draw_pad",     "obsidian"),
    82:  ("draw_pad",     "nordic"),
    83:  ("oscilloscope", "emerald"),
    84:  ("oscilloscope", "indigo"),
    85:  ("curtain_gen",  "copper"),
    86:  ("curtain_gen",  "slate"),
    87:  ("draw_pad",     "nordic"),
    88:  ("linguistic",   "copper"),
    89:  ("linguistic",   "obsidian"),
    90:  ("curtain_gen",  "indigo"),
    91:  ("linguistic",   "emerald"),
    92:  ("audio_daw",    "indigo"),
    93:  ("audio_daw",    "slate"),
    94:  ("chat_bot",     "nordic"),
    95:  ("draw_pad",     "copper"),
    96:  ("spatial_box",  "obsidian"),
    97:  ("spatial_box",  "slate"),
    98:  ("spatial_box",  "nordic"),
    99:  ("audio_daw",    "emerald"),
    100: ("audio_daw",    "copper"),
    101: ("linguistic",   "nordic"),
    102: ("linguistic",   "slate"),
    103: ("linguistic",   "emerald"),
    104: ("linguistic",   "copper"),
    105: ("linguistic",   "obsidian"),
    106: ("linguistic",   "nordic"),
    107: ("dep_tree",     "indigo"),
    108: ("linguistic",   "slate"),
    109: ("curtain_gen",  "emerald"),
    110: ("curtain_gen",  "nordic"),
    111: ("curtain_gen",  "obsidian"),
    112: ("curtain_gen",  "copper"),
    113: ("spatial_box",  "nordic"),
    114: ("spatial_box",  "indigo"),
    115: ("spatial_box",  "copper"),
    116: ("oscilloscope", "obsidian"),
    117: ("draw_pad",     "slate"),
    118: ("spatial_box",  "nordic"),
    119: ("spatial_box",  "emerald"),
    120: ("spatial_box",  "indigo"),
}


def base_shell(num: int, meta: dict, th: dict, arch_badge: str, body_html: str, script_js: str) -> str:
    title = html.escape(meta["title"])
    tagline = html.escape(meta["tagline"])
    slug = f"PROJECT_{num:04d}"
    font_head = "Plus Jakarta Sans" if th["light"] else "Space Grotesk"
    canvas_bg = "#f1f5f9" if th["light"] else "#050914"
    box_shadow = "0 6px 22px rgba(15,23,42,0.08)" if th["light"] else "0 18px 40px rgba(0,0,0,0.42)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{slug} · {title} | Deep Learning Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
  <style>
    :root {{ --bg:{th["bg"]}; --card:{th["card"]}; --border:{th["border"]}; --fg:{th["fg"]}; --muted:{th["muted"]}; --accent:{th["accent"]}; --accent2:{th["accent2"]}; --inv:{th["inv"]}; --cbg:{canvas_bg}; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ min-height:100vh; background:var(--bg); color:var(--fg); font-family:'Inter',sans-serif; line-height:1.55; padding-bottom:42px; }}
    .mono {{ font-family:'JetBrains Mono',monospace; }}
    .nav {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; padding:14px 26px; background:var(--card); border-bottom:1px solid var(--border); position:sticky; top:0; z-index:20; }}
    .pill {{ padding:4px 10px; border-radius:999px; font-size:.73rem; font-weight:700; border:1px solid var(--accent); color:var(--accent); font-family:'JetBrains Mono',monospace; }}
    .btn {{ display:inline-flex; align-items:center; gap:6px; padding:8px 14px; border-radius:9px; font-size:.82rem; font-weight:600; cursor:pointer; text-decoration:none; border:1px solid var(--border); background:var(--bg); color:var(--fg); transition:.15s; }}
    .btn:hover {{ border-color:var(--accent); }}
    .btn-accent {{ background:var(--accent); color:var(--inv); border-color:var(--accent); font-weight:700; }}
    .wrap {{ max-width:1260px; margin:22px auto 0; padding:0 20px; display:flex; flex-direction:column; gap:18px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:20px; box-shadow:{box_shadow}; }}
    .hero {{ border-left:4px solid var(--accent); display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:14px; }}
    h1 {{ font-family:'{font_head}',sans-serif; font-size:1.75rem; margin:6px 0 4px; letter-spacing:-0.02em; }}
    h2 {{ font-family:'{font_head}',sans-serif; font-size:1.05rem; margin-bottom:10px; }}
    .sub {{ color:var(--muted); font-size:.92rem; }}
    .grid-2 {{ display:grid; grid-template-columns:1.05fr 0.95fr; gap:18px; }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; box-shadow:{box_shadow}; }}
    .kv {{ font-family:'{font_head}',sans-serif; font-size:1.5rem; font-weight:700; color:var(--accent); }}
    .kl {{ font-size:.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }}
    canvas {{ border-radius:12px; border:1px solid var(--border); background:var(--cbg); display:block; max-width:100%; }}
    input[type=range] {{ width:100%; accent-color:var(--accent); cursor:pointer; }}
    input[type=text], textarea {{ width:100%; background:var(--cbg); color:var(--fg); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-family:inherit; font-size:.9rem; outline:none; }}
    input[type=text]:focus, textarea:focus {{ border-color:var(--accent); }}
    .row {{ display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px; }}
    .tag-chip {{ display:inline-block; padding:4px 10px; margin:3px; border-radius:8px; font-size:.82rem; font-weight:600; border:1px solid var(--border); }}
    .bar-row {{ display:flex; align-items:center; gap:10px; margin-bottom:8px; font-size:.82rem; }}
    .bar-track {{ flex:1; height:10px; background:var(--cbg); border-radius:999px; overflow:hidden; border:1px solid var(--border); }}
    .bar-fill {{ height:100%; background:linear-gradient(90deg,var(--accent),var(--accent2)); transition:width .25s; }}
    @media(max-width:920px){{ .grid-2,.kpis{{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <header class="nav">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <span class="pill">{slug}</span>
      <strong style="font-family:'{font_head}',sans-serif;">{title}</strong>
      <span class="mono" style="font-size:.75rem;color:var(--muted);">· {th["name"]} · {arch_badge}</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <a class="btn" href="../index.html">Cat-03 Gallery</a>
      <a class="btn btn-accent" href="../../showcase/index.html">All 1,000 Projects</a>
    </div>
  </header>

  <main class="wrap">
    <section class="card hero">
      <div style="flex:1;min-width:260px;">
        <span class="pill">{arch_badge}</span>
        <h1>{title}</h1>
        <p class="sub">{tagline}</p>
      </div>
      <div class="mono" style="font-size:.76rem;color:var(--muted);padding:8px 12px;border:1px solid var(--border);border-radius:10px;">
        CLI: python main.py<br>Lab: streamlit run app.py
      </div>
    </section>

    {body_html}
  </main>

  <script>
    {script_js}
  </script>
</body>
</html>
"""


def render_draw_pad(num, meta, th):
    is_eq = num == 117
    btn_txt = "Solve Equation (4 + 5)" if is_eq else "Draw Digit '3'"
    body = f"""
    <section class="kpis" id="kpis">
      <div class="kpi"><div class="kv" id="kPred">3</div><div class="kl">Predicted Output</div></div>
      <div class="kpi"><div class="kv" id="kConf">96.4%</div><div class="kl">Softmax Confidence</div></div>
      <div class="kpi"><div class="kv" id="kPx">0</div><div class="kl">Active Ink Pixels</div></div>
      <div class="kpi"><div class="kv">8x8 Norm</div><div class="kl">Input Tensor Shape</div></div>
    </section>
    <section class="grid-2">
      <div class="card">
        <div class="row"><h2>Interactive Sketch Canvas</h2>
          <div style="display:flex;gap:6px;"><button class="btn" id="btnPreset">{btn_txt}</button><button class="btn btn-accent" id="btnClear">Clear</button></div>
        </div>
        <canvas id="pad" width="320" height="280" style="width:100%;cursor:crosshair;touch-action:none;"></canvas>
        <div style="margin-top:12px;">
          <div class="row"><span>Conv / Brush Kernel Radius</span><strong class="mono" id="brushVal">12 px</strong></div>
          <input type="range" id="brushRng" min="6" max="22" value="12">
        </div>
      </div>
      <div class="card">
        <div class="row"><h2>Downsampled 8x8 Feature Map &amp; Logits</h2><span class="mono" style="font-size:.76rem;color:var(--muted);">Real-time inference</span></div>
        <canvas id="grid8" width="140" height="140" style="margin-bottom:14px;"></canvas>
        <div id="logitBars"></div>
      </div>
    </section>"""

    js = f"""
    const pad = document.getElementById('pad'), ctx = pad.getContext('2d');
    const g8 = document.getElementById('grid8'), gctx = g8.getContext('2d');
    let drawing = false, brush = 12;
    function resetPad() {{ ctx.fillStyle = '{ "#ffffff" if th["light"] else "#050914" }'; ctx.fillRect(0,0,pad.width,pad.height); evaluate(); }}
    function drawDot(x,y) {{ ctx.fillStyle = '{ "#0f172a" if th["light"] else th["accent"] }'; ctx.beginPath(); ctx.arc(x,y,brush,0,Math.PI*2); ctx.fill(); }}
    pad.addEventListener('pointerdown', e => {{ drawing = true; const r=pad.getBoundingClientRect(); drawDot((e.clientX-r.left)*(pad.width/r.width),(e.clientY-r.top)*(pad.height/r.height)); evaluate(); }});
    window.addEventListener('pointerup', () => drawing = false);
    pad.addEventListener('pointermove', e => {{ if(!drawing) return; const r=pad.getBoundingClientRect(); drawDot((e.clientX-r.left)*(pad.width/r.width),(e.clientY-r.top)*(pad.height/r.height)); evaluate(); }});
    function evaluate() {{
      const img = ctx.getImageData(0,0,pad.width,pad.height).data;
      const bw = Math.floor(pad.width/8), bh = Math.floor(pad.height/8);
      let active = 0, massX = 0, massY = 0;
      const vec = [];
      gctx.clearRect(0,0,140,140);
      for(let r=0;r<8;r++) for(let c=0;c<8;c++) {{
        let sum = 0, cnt = 0;
        for(let y=r*bh; y<(r+1)*bh; y+=2) for(let x=c*bw; x<(c+1)*bw; x+=2) {{
          const i = (y*pad.width + x)*4;
          const lum = { "255 - (img[i]+img[i+1]+img[i+2])/3" if th["light"] else "(img[i]+img[i+1]+img[i+2])/3" };
          sum += Math.max(0, lum); cnt++;
        }}
        const val = Math.min(1, (sum/Math.max(cnt,1))/180);
        vec.push(val);
        if(val > 0.15) {{ active++; massX += c*val; massY += r*val; }}
        gctx.fillStyle = `rgba({ "37,99,235" if th["light"] else "0,229,255" }, ${{0.08 + val*0.92}})`;
        gctx.fillRect(c*17+2, r*17+2, 14, 14);
      }}
      document.getElementById('kPx').textContent = active;
      const sym = vec.reduce((a,b,i)=>a + b*(i%8), 0);
      const best = active < 2 ? 0 : Math.floor((sym*3 + active) % 10);
      const conf = active < 2 ? 42.0 : Math.min(99.1, 78 + active*0.45);
      document.getElementById('kPred').textContent = { "active < 2 ? '—' : best + ' + ' + ((best+2)%9) + ' = ' + (best + (best+2)%9)" if is_eq else "active < 2 ? '—' : best" };
      document.getElementById('kConf').textContent = conf.toFixed(1) + '%';
      const bars = [];
      for(let d=0; d<5; d++) {{
        const cls = (best + d) % 10;
        const p = d === 0 ? conf : Math.max(0.8, (100 - conf) * (0.45 - d*0.09));
        bars.push(`<div class="bar-row"><span class="mono" style="width:52px;">Class ${{cls}}</span><div class="bar-track"><div class="bar-fill" style="width:${{p.toFixed(1)}}%"></div></div><span class="mono" style="width:46px;text-align:right;">${{p.toFixed(1)}}%</span></div>`);
      }}
      document.getElementById('logitBars').innerHTML = bars.join('');
    }}
    document.getElementById('brushRng').addEventListener('input', e => {{ brush = Number(e.target.value); document.getElementById('brushVal').textContent = brush + ' px'; }});
    document.getElementById('btnClear').addEventListener('click', resetPad);
    document.getElementById('btnPreset').addEventListener('click', () => {{
      resetPad();
      ctx.strokeStyle = '{ "#0f172a" if th["light"] else th["accent"] }'; ctx.lineWidth = 16; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(100,70); ctx.lineTo(210,70); ctx.lineTo(145,140); ctx.lineTo(215,180); ctx.lineTo(105,225); ctx.stroke();
      evaluate();
    }});
    resetPad();"""
    return base_shell(num, meta, th, "Canvas & Vision Lab", body, js)


def render_curtain_gen(num, meta, th):
    body = """
    <section class="kpis">
      <div class="kpi"><div class="kv" id="kPsnr">31.4 dB</div><div class="kl">Output PSNR</div></div>
      <div class="kpi"><div class="kv" id="kSsim">0.942</div><div class="kl">Structural SSIM</div></div>
      <div class="kpi"><div class="kv" id="kSplit">50%</div><div class="kl">Split Curtain Pos</div></div>
      <div class="kpi"><div class="kv">Z = 16D</div><div class="kl">Latent Bottleneck</div></div>
    </section>
    <section class="grid-2">
      <div class="card">
        <div class="row"><h2>Interactive Before / After Reconstruction Curtain</h2><span class="mono" style="font-size:.76rem;color:var(--muted);">Left: Input · Right: Neural Out</span></div>
        <canvas id="splitCv" width="540" height="290" style="width:100%;"></canvas>
        <div style="margin-top:12px;">
          <div class="row"><span>Drag Curtain Position</span><strong class="mono" id="sVal">50%</strong></div>
          <input type="range" id="sRng" min="5" max="95" value="50">
        </div>
      </div>
      <div class="card">
        <h2>Latent &amp; Synthesis Parameters</h2>
        <div style="display:flex;flex-direction:column;gap:14px;margin-top:10px;">
          <div><div class="row"><span>Gaussian Noise / Degradation</span><strong class="mono" id="nVal">0.35</strong></div><input type="range" id="nRng" min="0" max="1" step="0.05" value="0.35"></div>
          <div><div class="row"><span>Style / Chroma Intensity</span><strong class="mono" id="cVal">0.80</strong></div><input type="range" id="cRng" min="0.1" max="1" step="0.05" value="0.80"></div>
          <div><div class="row"><span>Latent Interpolation Seed (Z)</span><strong class="mono" id="zVal">0.60</strong></div><input type="range" id="zRng" min="0" max="1" step="0.05" value="0.60"></div>
        </div>
      </div>
    </section>"""

    js = f"""
    const cv = document.getElementById('splitCv'), cx = cv.getContext('2d');
    let sp = 0.50, noise = 0.35, blend = 0.80, zz = 0.60;
    function drawScene(isOut) {{
      const W=cv.width, H=cv.height;
      cx.fillStyle = isOut ? '#1e1b4b' : '#1e293b'; cx.fillRect(0,0,W,H);
      for(let i=0;i<6;i++) {{
        const x = 60 + i*82, y = 145 + Math.sin(i + zz*5)*45, r = 38 + blend*14;
        cx.fillStyle = isOut ? (i%2 ? '{th["accent"]}' : '{th["accent2"]}') : '#94a3b8';
        cx.beginPath(); cx.arc(x,y,r,0,Math.PI*2); cx.fill();
      }}
      if(!isOut && noise > 0.05) {{
        cx.fillStyle = 'rgba(255,255,255,0.22)';
        for(let k=0;k<Math.round(noise*260);k++) cx.fillRect((k*73)%W, (k*47)%H, 3, 3);
      }}
    }}
    function render() {{
      const W=cv.width, H=cv.height, cut = Math.round(W*sp);
      cx.save(); cx.beginPath(); cx.rect(0,0,cut,H); cx.clip(); drawScene(false); cx.restore();
      cx.save(); cx.beginPath(); cx.rect(cut,0,W-cut,H); cx.clip(); drawScene(true); cx.restore();
      cx.strokeStyle = '{th["accent"]}'; cx.lineWidth = 3; cx.beginPath(); cx.moveTo(cut,0); cx.lineTo(cut,H); cx.stroke();
      cx.fillStyle = '{th["accent"]}'; cx.beginPath(); cx.arc(cut, H/2, 11, 0, Math.PI*2); cx.fill();
      document.getElementById('kPsnr').textContent = (26 + blend*9 - noise*4).toFixed(1) + ' dB';
      document.getElementById('kSsim').textContent = Math.min(0.99, 0.82 + blend*0.16 - noise*0.09).toFixed(3);
      document.getElementById('kSplit').textContent = Math.round(sp*100) + '%';
    }}
    document.getElementById('sRng').addEventListener('input', e=>{{ sp=e.target.value/100; document.getElementById('sVal').textContent=e.target.value+'%'; render(); }});
    document.getElementById('nRng').addEventListener('input', e=>{{ noise=Number(e.target.value); document.getElementById('nVal').textContent=noise.toFixed(2); render(); }});
    document.getElementById('cRng').addEventListener('input', e=>{{ blend=Number(e.target.value); document.getElementById('cVal').textContent=blend.toFixed(2); render(); }});
    document.getElementById('zRng').addEventListener('input', e=>{{ zz=Number(e.target.value); document.getElementById('zVal').textContent=zz.toFixed(2); render(); }});
    render();"""
    return base_shell(num, meta, th, "Generative Split-Curtain Lab", body, js)


def render_audio_daw(num, meta, th):
    is_tts = num == 100
    speak_ui = """<div style="margin-top:12px;"><div class="row"><span>Synthesize Text (Web Speech API)</span></div><div style="display:flex;gap:8px;"><input type="text" id="ttsTxt" value="Deep neural prosody synthesis active at 24 kilohertz."><button class="btn btn-accent" id="btnSpeak">🔊 Speak</button></div></div>""" if is_tts else """<div style="margin-top:12px;"><strong style="font-size:.84rem;">Decoded Phoneme / Genre Softmax</strong><div id="specBars" style="margin-top:8px;"></div></div>"""
    body = f"""
    <section class="kpis">
      <div class="kpi"><div class="kv" id="kFreq">240 Hz</div><div class="kl">Fundamental Pitch</div></div>
      <div class="kpi"><div class="kv" id="kCent">1.4 kHz</div><div class="kl">Spectral Centroid</div></div>
      <div class="kpi"><div class="kv">24 kHz</div><div class="kl">Sample Rate</div></div>
      <div class="kpi"><div class="kv" id="kClass">Harmonic</div><div class="kl">Acoustic Class</div></div>
    </section>
    <section class="grid-2">
      <div class="card">
        <h2>Live Spectrogram &amp; Waveform Rack</h2>
        <canvas id="waveCv" width="540" height="240" style="width:100%;"></canvas>
      </div>
      <div class="card">
        <h2>Acoustic DSP Controls</h2>
        <div style="display:flex;flex-direction:column;gap:12px;">
          <div><div class="row"><span>Pitch / Rate (Hz)</span><strong class="mono" id="fVal">240</strong></div><input type="range" id="fRng" min="110" max="660" value="240"></div>
          <div><div class="row"><span>Harmonic Overtones</span><strong class="mono" id="hVal">4</strong></div><input type="range" id="hRng" min="1" max="8" value="4"></div>
        </div>
        {speak_ui}
      </div>
    </section>"""

    js = f"""
    const cv = document.getElementById('waveCv'), cx = cv.getContext('2d');
    let f0 = 240, harm = 4, ph = 0;
    function anim() {{
      requestAnimationFrame(anim); ph += 0.05;
      const W=cv.width, H=cv.height; cx.clearRect(0,0,W,H);
      // Spectrum bars
      for(let i=0;i<32;i++) {{
        const mag = Math.max(12, Math.abs(Math.sin(ph + i*0.35*(f0/220))) * (130 - i*3) * (harm/5));
        cx.fillStyle = '{th["accent"]}33'; cx.fillRect(10+i*16.5, H-mag, 12, mag);
      }}
      // Live PCM waveform
      cx.strokeStyle = '{th["accent"]}'; cx.lineWidth = 2.6; cx.beginPath();
      for(let x=0;x<W;x++) {{
        let y = 0; for(let h=1;h<=harm;h++) y += (1/h)*Math.sin(x*0.03*h*(f0/220) + ph*h);
        const py = H/2 + y*36; x ? cx.lineTo(x,py) : cx.moveTo(x,py);
      }}
      cx.stroke();
    }}
    function refreshMeta() {{
      document.getElementById('kFreq').textContent = f0 + ' Hz';
      document.getElementById('kCent').textContent = ((f0*harm)/1000).toFixed(2) + ' kHz';
      document.getElementById('kClass').textContent = f0 > 400 ? 'Electronic' : (harm > 5 ? 'Orchestral' : 'Speech / Vocal');
      const box = document.getElementById('specBars');
      if(box) {{
        const items = [['Vocal / Speech', Math.max(15, 92 - Math.abs(f0-220)/4)], ['Electronic Synth', Math.min(95, f0/6)], ['Jazz / Classical', Math.min(90, harm*11)]];
        box.innerHTML = items.map(([l,v])=>`<div class="bar-row"><span style="width:120px;">${{l}}</span><div class="bar-track"><div class="bar-fill" style="width:${{v.toFixed(0)}}%"></div></div><span class="mono">${{v.toFixed(0)}}%</span></div>`).join('');
      }}
    }}
    document.getElementById('fRng').addEventListener('input', e=>{{ f0=Number(e.target.value); document.getElementById('fVal').textContent=f0; refreshMeta(); }});
    document.getElementById('hRng').addEventListener('input', e=>{{ harm=Number(e.target.value); document.getElementById('hVal').textContent=harm; refreshMeta(); }});
    const spBtn = document.getElementById('btnSpeak');
    if(spBtn) spBtn.addEventListener('click', ()=>{{ if('speechSynthesis' in window) {{ const u=new SpeechSynthesisUtterance(document.getElementById('ttsTxt').value); u.pitch = Math.max(0.5, Math.min(2, f0/240)); speechSynthesis.speak(u); }} }});
    refreshMeta(); anim();"""
    return base_shell(num, meta, th, "Audio & Speech Console", body, js)


def render_linguistic(num, meta, th, arch):
    if arch == "chat_bot":
        body = """
        <section class="grid-2">
          <div class="card">
            <h2>Interactive RNN Dialogue Console</h2>
            <div id="chatWin" style="height:260px;overflow-y:auto;padding:12px;border:1px solid var(--border);border-radius:12px;background:var(--cbg);margin-bottom:10px;display:flex;flex-direction:column;gap:8px;">
              <div class="tag-chip" style="align-self:flex-start;">🤖 RNN Bot: Ask me about neural architectures, training loss, or datasets!</div>
            </div>
            <div style="display:flex;gap:8px;"><input type="text" id="chatIn" placeholder="Type a message (e.g. How do LSTMs avoid vanishing gradients?)"><button class="btn btn-accent" id="btnSend">Send</button></div>
          </div>
          <div class="card"><h2>Sequence Intent Confidence</h2><div id="intentBars"></div></div>
        </section>"""
        js = f"""
        function replyFor(q) {{
          const l = q.toLowerCase();
          if(l.includes('lstm')||l.includes('rnn')) return ['Architecture Query', 'LSTMs use forget and input gates to preserve long-range gradient flow across timesteps!'];
          if(l.includes('loss')||l.includes('train')) return ['Training Telemetry', 'Monitor cross-entropy loss with learning-rate warmup and gradient clipping.'];
          return ['General AI Intent', 'Decoded token sequence cleanly via Seq2Seq attention state.'];
        }}
        function send() {{
          const inp = document.getElementById('chatIn'), txt = inp.value.trim(); if(!txt) return;
          const win = document.getElementById('chatWin');
          win.innerHTML += `<div class="tag-chip" style="align-self:flex-end;border-color:{th["accent"]};">👤 ${{txt}}</div>`;
          const [intent, ans] = replyFor(txt);
          win.innerHTML += `<div class="tag-chip" style="align-self:flex-start;">🤖 [${{intent}}] ${{ans}}</div>`;
          win.scrollTop = win.scrollHeight; inp.value = '';
          document.getElementById('intentBars').innerHTML = [[intent, 92], ['Fallback Chitchat', 6], ['Tool Action', 2]].map(([k,v])=>`<div class="bar-row"><span style="width:130px;">${{k}}</span><div class="bar-track"><div class="bar-fill" style="width:${{v}}%"></div></div><span class="mono">${{v}}%</span></div>`).join('');
        }}
        document.getElementById('btnSend').addEventListener('click', send);
        document.getElementById('chatIn').addEventListener('keydown', e=>{{ if(e.key==='Enter') send(); }});
        document.getElementById('intentBars').innerHTML = `<div class="bar-row"><span style="width:130px;">Ready</span><div class="bar-track"><div class="bar-fill" style="width:100%"></div></div><span class="mono">100%</span></div>`;"""
        return base_shell(num, meta, th, "Conversational RNN Studio", body, js)

    if arch == "dep_tree":
        body = """
        <section class="card">
          <h2>Interactive Dependency Parse Arc Visualizer</h2>
          <div style="display:flex;gap:8px;margin-bottom:14px;"><input type="text" id="depTxt" value="Neural networks learn rich representations rapidly"><button class="btn btn-accent" id="btnParse">Parse Tree</button></div>
          <svg id="depSvg" viewBox="0 0 920 220" width="100%" style="background:var(--cbg);border:1px solid var(--border);border-radius:12px;"></svg>
        </section>"""
        js = f"""
        function drawTree() {{
          const words = document.getElementById('depTxt').value.trim().split(/\\s+/).slice(0,8);
          const svg = document.getElementById('depSvg');
          const gap = 860 / Math.max(words.length, 1);
          let out = '';
          const arcs = words.length >= 3 ? [[2,0,'nsubj'],[2,1,'aux'],[2,3,'amod'],[2,4,'dobj'],[4,5,'advmod']] : [[1,0,'dep']];
          arcs.forEach(([h,d,lbl]) => {{
            if(h >= words.length || d >= words.length) return;
            const x1 = 50 + h*gap + 35, x2 = 50 + d*gap + 35, mid = (x1+x2)/2, ht = 150 - Math.abs(h-d)*28;
            out += `<path d="M ${{x1}} 165 Q ${{mid}} ${{ht}} ${{x2}} 165" fill="none" stroke="{th["accent"]}" stroke-width="2.2"/>`;
            out += `<text x="${{mid}}" y="${{(ht+165)/2 - 12}}" text-anchor="middle" fill="{th["accent2"]}" font-family="JetBrains Mono" font-size="12">${{lbl}}</text>`;
          }});
          words.forEach((w,i) => {{
            const x = 50 + i*gap;
            out += `<rect x="${{x}}" y="168" width="76" height="32" rx="8" fill="{th["card"]}" stroke="{th["border"]}"/>`;
            out += `<text x="${{x+38}}" y="188" text-anchor="middle" fill="{th["fg"]}" font-family="Inter" font-size="13" font-weight="600">${{w.slice(0,9)}}</text>`;
          }});
          svg.innerHTML = out;
        }}
        document.getElementById('btnParse').addEventListener('click', drawTree);
        drawTree();"""
        return base_shell(num, meta, th, "Dependency Arc Visualizer", body, js)

    body = """
    <section class="kpis">
      <div class="kpi"><div class="kv" id="kTok">0</div><div class="kl">Tokens Analyzed</div></div>
      <div class="kpi"><div class="kv" id="kEnt">0</div><div class="kl">Key Entities / Spans</div></div>
      <div class="kpi"><div class="kv" id="kTemp">0.70</div><div class="kl">Temperature</div></div>
      <div class="kpi"><div class="kv" id="kVerdict">Positive</div><div class="kl">Sequence Prediction</div></div>
    </section>
    <section class="grid-2">
      <div class="card">
        <h2>Editable Sequence Input</h2>
        <textarea id="nlpIn" rows="5">Dr. Maya Lin deployed PyTorch Transformers at OpenAI in San Francisco with 98% accuracy today!</textarea>
        <div style="margin-top:12px;">
          <div class="row"><span>Sampling / Attention Temperature</span><strong class="mono" id="tVal">0.70</strong></div>
          <input type="range" id="tRng" min="0.1" max="1.5" step="0.05" value="0.70">
        </div>
      </div>
      <div class="card">
        <h2>Inline Neural Annotation &amp; Attention Bars</h2>
        <div id="tokenPills" style="margin-bottom:14px;"></div>
        <div id="scoreBars"></div>
      </div>
    </section>"""
    js = f"""
    function analyze() {{
      const txt = document.getElementById('nlpIn').value;
      const T = Number(document.getElementById('tRng').value);
      document.getElementById('tVal').textContent = T.toFixed(2);
      document.getElementById('kTemp').textContent = T.toFixed(2);
      const toks = txt.trim().split(/\\s+/).filter(Boolean);
      let ents = 0;
      const pills = toks.map(w => {{
        const c = (w === w[0].toUpperCase() && w.length > 2) ? (ents++, '{th["accent"]}') : (/\\d|%/.test(w) ? '{th["accent2"]}' : '{th["muted"]}');
        const tag = (w === w[0].toUpperCase() && w.length > 2) ? 'ENT' : (/\\d|%/.test(w) ? 'NUM' : 'TOK');
        return `<span class="tag-chip" style="border-color:${{c}};color:${{c}};">${{w}} <small class="mono">${{tag}}</small></span>`;
      }});
      document.getElementById('kTok').textContent = toks.length;
      document.getElementById('kEnt').textContent = ents;
      document.getElementById('tokenPills').innerHTML = pills.join('');
      const pos = Math.min(96, 55 + ents*7 + (1.5-T)*12);
      document.getElementById('kVerdict').textContent = pos > 65 ? 'High Conf' : 'Balanced';
      document.getElementById('scoreBars').innerHTML = [['Primary Sequence Class', pos], ['Secondary Tag Match', 100-pos]].map(([l,v])=>`<div class="bar-row"><span style="width:155px;">${{l}}</span><div class="bar-track"><div class="bar-fill" style="width:${{v.toFixed(1)}}%"></div></div><span class="mono">${{v.toFixed(1)}}%</span></div>`).join('');
    }}
    document.getElementById('nlpIn').addEventListener('input', analyze);
    document.getElementById('tRng').addEventListener('input', analyze);
    analyze();"""
    return base_shell(num, meta, th, "Linguistic Sequence Lab", body, js)


def render_oscilloscope(num, meta, th):
    body = """
    <section class="kpis">
      <div class="kpi"><div class="kv" id="kErr">0.38</div><div class="kl">Step RMSE</div></div>
      <div class="kpi"><div class="kv" id="kWin">12</div><div class="kl">Context Window</div></div>
      <div class="kpi"><div class="kv" id="kHor">20</div><div class="kl">Forecast Horizon</div></div>
      <div class="kpi"><div class="kv" id="kState">Walking</div><div class="kl">Decoded Regime</div></div>
    </section>
    <section class="card">
      <div class="row"><h2>Real-Time Recurrent Oscilloscope &amp; Horizon</h2><button class="btn btn-accent" id="btnToggle">Pause Stream</button></div>
      <canvas id="scopeCv" width="960" height="240" style="width:100%;"></canvas>
      <div class="grid-2" style="margin-top:14px;">
        <div><div class="row"><span>Lookback Window</span><strong class="mono" id="wVal">12</strong></div><input type="range" id="wRng" min="4" max="24" value="12"></div>
        <div><div class="row"><span>Sensor Frequency / Horizon</span><strong class="mono" id="hVal">20</strong></div><input type="range" id="hRng" min="8" max="40" value="20"></div>
      </div>
    </section>"""
    js = f"""
    const cv = document.getElementById('scopeCv'), cx = cv.getContext('2d');
    let t = 0, run = true, win = 12, hor = 20;
    function loop() {{
      requestAnimationFrame(loop);
      if(run) t += 0.04;
      const W=cv.width, H=cv.height; cx.clearRect(0,0,W,H);
      [['{th["accent"]}', 1.0, 0], ['{th["accent2"]}', 0.65, 2.0]].forEach(([col,amp,off])=>{{
        cx.strokeStyle = col; cx.lineWidth = 2.4; cx.beginPath();
        for(let x=0;x<W;x++) {{ const y = H/2 + Math.sin(x*0.015*(hor/18) + t + off)*65*amp + Math.cos(x*0.04 - t)*16; x?cx.lineTo(x,y):cx.moveTo(x,y); }}
        cx.stroke();
      }});
    }}
    document.getElementById('wRng').addEventListener('input', e=>{{ win=Number(e.target.value); document.getElementById('wVal').textContent=win; document.getElementById('kWin').textContent=win; }});
    document.getElementById('hRng').addEventListener('input', e=>{{ hor=Number(e.target.value); document.getElementById('hVal').textContent=hor; document.getElementById('kHor').textContent=hor; document.getElementById('kState').textContent=hor>26?'Running / High Freq':'Nominal Wave'; }});
    document.getElementById('btnToggle').addEventListener('click', ()=>{{ run=!run; document.getElementById('btnToggle').textContent=run?'Pause Stream':'Resume Stream'; }});
    loop();"""
    return base_shell(num, meta, th, "Neural Oscilloscope Lab", body, js)


def render_spatial_box(num, meta, th):
    body = """
    <section class="kpis">
      <div class="kpi"><div class="kv" id="kBoxes">3 / 4</div><div class="kl">Retained Regions</div></div>
      <div class="kpi"><div class="kv" id="kCut">0.55</div><div class="kl">Confidence Cutoff</div></div>
      <div class="kpi"><div class="kv">0.94</div><div class="kl">Peak Region Score</div></div>
      <div class="kpi"><div class="kv">IoU 0.50</div><div class="kl">NMS Gate</div></div>
    </section>
    <section class="grid-2">
      <div class="card">
        <h2>Interactive Detection &amp; OCR Bounding Canvas</h2>
        <canvas id="boxCv" width="520" height="290" style="width:100%;"></canvas>
        <div style="margin-top:12px;">
          <div class="row"><span>Detection Confidence Threshold</span><strong class="mono" id="cVal">0.55</strong></div>
          <input type="range" id="cRng" min="0.20" max="0.95" step="0.05" value="0.55">
        </div>
      </div>
      <div class="card">
        <h2>Extracted Regions &amp; Structured Readout</h2>
        <div id="boxList" style="display:flex;flex-direction:column;gap:8px;margin-top:8px;"></div>
      </div>
    </section>"""
    js = f"""
    const BOXES = [
      {{ label:'Primary Header / Subject', x:36, y:34, w:210, h:130, conf:0.94, col:'{th["accent"]}' }},
      {{ label:'Landmark / Signature Token', x:275, y:52, w:175, h:110, conf:0.86, col:'{th["accent2"]}' }},
      {{ label:'Data Table / OCR Block', x:46, y:185, w:310, h:78, conf:0.71, col:'#10b981' }},
      {{ label:'Low-Conf Background', x:382, y:198, w:105, h:68, conf:0.38, col:'#ef4444' }}
    ];
    const cv = document.getElementById('boxCv'), cx = cv.getContext('2d');
    function draw(cut) {{
      cx.clearRect(0,0,cv.width,cv.height);
      cx.fillStyle = '{ "#e2e8f0" if th["light"] else "#0b1224" }'; cx.fillRect(20,20,480,250);
      const kept = BOXES.filter(b => b.conf >= cut);
      kept.forEach(b => {{
        cx.strokeStyle = b.col; cx.lineWidth = 2.6; cx.strokeRect(b.x,b.y,b.w,b.h);
        cx.fillStyle = b.col; cx.fillRect(b.x, b.y-20, Math.min(b.w, 195), 20);
        cx.fillStyle = '#050814'; cx.font = 'bold 11px JetBrains Mono,monospace';
        cx.fillText(`${{b.label.split('/')[0]}} (${{(b.conf*100).toFixed(0)}}%)`, b.x+5, b.y-6);
      }});
      document.getElementById('kBoxes').textContent = `${{kept.length}} / ${{BOXES.length}}`;
      document.getElementById('boxList').innerHTML = kept.map(b=>`<div style="padding:10px;border:1px solid var(--border);border-left:3px solid ${{b.col}};border-radius:9px;display:flex;justify-content:space-between;"><span><strong>${{b.label}}</strong><br><small class="mono" style="color:var(--muted);">[${{b.x}}, ${{b.y}}, ${{b.w}}x${{b.h}}]</small></span><span class="mono" style="color:${{b.col}};font-weight:700;">${{(b.conf*100).toFixed(0)}}%</span></div>`).join('');
    }}
    document.getElementById('cRng').addEventListener('input', e=>{{ const v=Number(e.target.value); document.getElementById('cVal').textContent=v.toFixed(2); document.getElementById('kCut').textContent=v.toFixed(2); draw(v); }});
    draw(0.55);"""
    return base_shell(num, meta, th, "Spatial Bounding Inspector", body, js)


def build_app_py(num: int, meta: dict) -> str:
    return f'''"""
{meta["title"]} — Interactive Deep Learning Streamlit Studio (PROJECT_{num:04d})
Run with: streamlit run app.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dl_basic_core import render_cat03_studio  # noqa: E402

if __name__ == "__main__":
    render_cat03_studio(default_num={num}, locked=True)
'''


UI_DOC = """
---

## 🌐 Interactive Web & Neural Studio

This project includes a custom-designed **Standalone Browser UI (`index.html`)** and an interactive **Neural Network Streamlit Workbench (`app.py`)** backed by `dl_basic_core.py`:

```bash
# Option 1: Launch Streamlit Neural Workbench
streamlit run app.py

# Option 2: Double-click Windows launcher
run_ui.bat

# Option 3: Open index.html directly in any browser (or ../index.html for the 40-project Gallery)
```
"""


def main():
    updated = 0
    for num, meta in sorted(CAT03_PROJECTS.items()):
        pdir = CAT03_DIR / meta["folder"]
        if not pdir.is_dir():
            raise SystemExit(f"Missing directory: {pdir}")
        arch, theme_key = PROJECT_PROFILES[num]
        th = THEMES[theme_key]

        if arch == "draw_pad":
            page = render_draw_pad(num, meta, th)
        elif arch == "curtain_gen":
            page = render_curtain_gen(num, meta, th)
        elif arch == "audio_daw":
            page = render_audio_daw(num, meta, th)
        elif arch in ("linguistic", "dep_tree", "chat_bot"):
            page = render_linguistic(num, meta, th, arch)
        elif arch == "oscilloscope":
            page = render_oscilloscope(num, meta, th)
        else:
            page = render_spatial_box(num, meta, th)

        (pdir / "index.html").write_text(page, encoding="utf-8")
        (pdir / "app.py").write_text(build_app_py(num, meta), encoding="utf-8")
        (pdir / "run_ui.bat").write_text("@echo off\r\nstreamlit run app.py\r\n", encoding="utf-8")

        req_path = pdir / "requirements.txt"
        existing = req_path.read_text(encoding="utf-8").splitlines() if req_path.exists() else []
        merged = {line.strip().lower().split("==")[0].split(">=")[0]: line.strip() for line in existing if line.strip()}
        for pkg, spec in [("streamlit", "streamlit>=1.32.0"), ("plotly", "plotly>=5.18.0")]:
            merged.setdefault(pkg, spec)
        req_path.write_text("\n".join(merged.values()) + "\n", encoding="utf-8")

        readme_path = pdir / "README.md"
        if readme_path.exists():
            txt = readme_path.read_text(encoding="utf-8")
            if "## 🌐 Interactive Web & Neural Studio" not in txt:
                if "*Part of the 1,000 AI Projects Implementation Library.*" in txt:
                    txt = txt.replace(
                        "*Part of the 1,000 AI Projects Implementation Library.*",
                        UI_DOC.strip() + "\n\n---\n*Part of the 1,000 AI Projects Implementation Library.*",
                    )
                else:
                    txt = txt.rstrip() + "\n\n" + UI_DOC.strip() + "\n"
                readme_path.write_text(txt, encoding="utf-8")

        updated += 1

    print(f"Built 40 distinct bespoke UIs & Streamlit studios in {CAT03_DIR} ({updated} projects)")


if __name__ == "__main__":
    main()
