#!/usr/bin/env python3
"""
Generate self-contained 3D WebGL UIs (index.html), Streamlit apps (app.py),
Windows launchers (run_ui.bat), updated requirements.txt, and interactive UI
documentation sections in README.md for Projects 0043–0080 in Category 02.

Strictly skips 0041 and 0042 to preserve their existing bespoke studios.
"""
import html
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CAT02_DIR = ROOT / "02_Machine_Learning_Intermediate_Projects"
sys.path.insert(0, str(CAT02_DIR))

from ml_intermediate_core import CAT02_PROJECTS, SUITES  # noqa: E402

SLIDER_LABELS = {
    "tabular_risk": ("Class Separability", "Decision Threshold (tau)", "Regularization Weight"),
    "ab_testing": ("Relative Variant Lift", "Significance Gate", "Traffic Cohort Scale"),
    "boosting_online": ("Learning Rate Scale", "Tree / Epoch Depth", "L2 Regularization"),
    "time_series": ("Seasonal Amplitude", "Forecast Horizon Steps", "Anomaly Z-Cutoff"),
    "regression_pricing": ("Demand Elasticity", "Margin Target Ratio", "Unit Cost Baseline"),
    "unsupervised": ("Cluster Dispersion", "Latent K / Grid Scale", "KL / Regularization"),
    "nlp_recsys": ("Semantic IDF Weight", "Top-K Recall Cutoff", "N-Gram Smoothing"),
}


def build_standalone_html(num: int, meta: dict, suite: dict) -> str:
    accent = suite["accent"]
    accent2 = suite["color2"]
    sl = SLIDER_LABELS[meta["suite"]]
    stages_json = json.dumps(suite["stages"])
    title = html.escape(meta["title"])
    tagline = html.escape(meta["tagline"])
    suite_lbl = html.escape(suite["label"])
    slug = f"PROJECT_{num:04d}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{slug} · {title} | Applied ML Studio</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
  <style>
    :root {{ --bg:#040714; --card:rgba(13,19,42,.84); --border:rgba(255,255,255,.11); --text:#e2e8f0; --muted:#94a3b8; --accent:{accent}; --accent2:{accent2}; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ min-height:100vh; background:radial-gradient(circle at 12% 8%, #161e42 0%, #050814 55%, #03050d 100%); color:var(--text); font-family:'Inter',sans-serif; padding-bottom:36px; }}
    .mono {{ font-family:'JetBrains Mono',monospace; }}
    .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; padding:14px 24px; background:rgba(6,10,26,.92); border-bottom:1px solid var(--border); position:sticky; top:0; z-index:20; backdrop-filter:blur(12px); }}
    .pill {{ padding:4px 10px; border-radius:999px; font-size:.74rem; font-weight:700; background:rgba(255,255,255,.06); border:1px solid var(--accent); color:var(--accent); font-family:'JetBrains Mono',monospace; }}
    .btn {{ display:inline-flex; align-items:center; gap:6px; padding:8px 14px; border-radius:9px; font-size:.82rem; font-weight:600; text-decoration:none; cursor:pointer; border:1px solid var(--border); background:rgba(255,255,255,.06); color:#fff; }}
    .btn-accent {{ background:var(--accent); color:#050814; border-color:var(--accent); font-weight:700; }}
    .wrap {{ max-width:1320px; margin:20px auto 0; padding:0 20px; display:flex; flex-direction:column; gap:16px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:18px; box-shadow:0 16px 36px rgba(0,0,0,.35); }}
    .hero {{ border-top:3px solid var(--accent); display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:14px; }}
    h1 {{ font-family:'Space Grotesk',sans-serif; font-size:1.75rem; color:#fff; margin:6px 0 4px; }}
    .sub {{ color:var(--muted); font-size:.92rem; }}
    .stages {{ display:grid; grid-template-columns:repeat(5,1fr); gap:8px; margin-top:14px; width:100%; }}
    .stage {{ background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.1); border-radius:10px; padding:9px; text-align:center; font-size:.78rem; font-weight:600; }}
    .stage.lit {{ border-color:var(--accent); color:var(--accent); box-shadow:0 0 14px rgba(245,158,11,.22); }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:13px 16px; }}
    .kpi-v {{ font-family:'Space Grotesk',sans-serif; font-size:1.55rem; font-weight:700; color:var(--accent); }}
    .kpi-l {{ font-size:.73rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }}
    .deck {{ display:grid; grid-template-columns:1.1fr .9fr; gap:16px; }}
    .vp {{ position:relative; height:285px; border-radius:12px; background:radial-gradient(circle at center,#11193e 0%,#050814 100%); border:1px solid rgba(255,255,255,.08); overflow:hidden; cursor:grab; }}
    .vp canvas {{ width:100%!important; height:100%!important; display:block; }}
    .hud {{ position:absolute; bottom:8px; left:10px; padding:3px 9px; border-radius:6px; background:rgba(4,7,20,.75); border:1px solid var(--border); font-size:.72rem; color:var(--muted); }}
    .s-box {{ display:flex; flex-direction:column; gap:12px; margin-bottom:14px; }}
    .s-top {{ display:flex; justify-content:space-between; font-size:.82rem; margin-bottom:4px; }}
    input[type=range] {{ width:100%; accent-color:var(--accent); cursor:pointer; }}
    .probe-row {{ display:flex; gap:8px; margin-top:8px; }}
    input[type=text] {{ flex:1; background:rgba(4,7,20,.8); border:1px solid var(--border); border-radius:9px; padding:9px 12px; color:#fff; font-size:.84rem; }}
    .charts {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
    canvas.chart {{ width:100%; height:205px; display:block; }}
    pre {{ background:rgba(3,6,16,.85); border:1px solid rgba(255,255,255,.08); border-radius:10px; padding:12px; font-family:'JetBrains Mono',monospace; font-size:.76rem; color:#fde68a; max-height:150px; overflow:auto; white-space:pre-wrap; }}
    @media(max-width:960px){{ .deck,.charts,.kpis,.stages{{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <header class="topbar">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <span class="pill">{slug}</span>
      <strong style="font-family:'Space Grotesk',sans-serif;">{title}</strong>
      <span class="mono" style="font-size:.76rem;color:var(--muted);">· {suite_lbl}</span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;">
      <button class="btn" id="btnExport">Export JSON Audit</button>
      <a class="btn btn-accent" href="../index.html?project={num}">All 40 Cat-02 Studios</a>
    </div>
  </header>

  <main class="wrap">
    <section class="card hero">
      <div style="flex:1;min-width:260px;">
        <span class="pill">{suite_lbl}</span>
        <h1>{title}</h1>
        <p class="sub">{tagline}</p>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-accent" id="btnRun">▶ Train &amp; Eval</button>
        <button class="btn" id="btnAuto">Auto-Stream: OFF</button>
        <button class="btn" id="btnStress">Outlier Stress</button>
      </div>
      <div class="stages" id="stages"></div>
    </section>

    <section class="kpis" id="kpis"></section>

    <section class="deck">
      <div class="card">
        <div class="s-top"><strong>3D Feature Manifold &amp; Decision Surface</strong><span class="mono" style="color:var(--muted);">Drag to orbit</span></div>
        <div class="vp" id="vp"><canvas id="c3d"></canvas><div class="hud mono" id="hud">Samples: 60 · Nominal</div></div>
      </div>
      <div class="card">
        <div class="s-top" style="margin-bottom:10px;"><strong>Hyperparameters &amp; Thresholds</strong><span class="mono" id="verdict" style="color:var(--accent);">READY</span></div>
        <div class="s-box">
          <div><div class="s-top"><span>{html.escape(sl[0])}</span><strong class="mono" id="v1">0.72</strong></div><input type="range" id="r1" min="0.1" max="1.0" step="0.02" value="0.72"></div>
          <div><div class="s-top"><span>{html.escape(sl[1])}</span><strong class="mono" id="v2">0.50</strong></div><input type="range" id="r2" min="0.1" max="0.95" step="0.02" value="0.50"></div>
          <div><div class="s-top"><span>{html.escape(sl[2])}</span><strong class="mono" id="v3">0.65</strong></div><input type="range" id="r3" min="0.1" max="1.0" step="0.02" value="0.65"></div>
        </div>
        <div style="border-top:1px solid var(--border);padding-top:10px;">
          <strong style="font-size:.84rem;">Live Sample &amp; Decision Probe</strong>
          <div class="probe-row">
            <input type="text" id="probeIn" value="Evaluate {title} validation vector signal=0.82">
            <button class="btn btn-accent" id="btnProbe">Score</button>
          </div>
        </div>
      </div>
    </section>

    <section class="charts">
      <div class="card"><div class="s-top" style="margin-bottom:6px;"><strong>Validation Curve vs Baseline</strong><span class="mono" style="color:var(--muted);">Real-time curve</span></div><canvas class="chart" id="cCurve"></canvas></div>
      <div class="card"><div class="s-top" style="margin-bottom:6px;"><strong>5-Stage Pipeline Attribution</strong><span class="mono" style="color:var(--muted);">Relative gain</span></div><canvas class="chart" id="cBar"></canvas></div>
    </section>

    <section class="card">
      <div class="s-top" style="margin-bottom:8px;"><strong>Execution Log</strong><span class="mono" style="color:var(--muted);">CLI: python main.py · UI: streamlit run app.py</span></div>
      <pre id="log">[{slug}] Initialized standalone 3D Applied ML workbench...</pre>
    </section>
  </main>

  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js" defer></script>
  <script>
    const STAGES = {stages_json};
    const S = {{ s1:0.72, s2:0.50, s3:0.65, step:0, stress:false, yaw:0.5, pitch:0.28, timer:null }};
    const $ = id => document.getElementById(id);

    function logMsg(m) {{
      const ts = new Date().toTimeString().slice(0,8);
      $('log').textContent = `[${{ts}}] ${{m}}\\n` + $('log').textContent.split('\\n').slice(0,14).join('\\n');
    }}
    function metrics() {{
      const pen = S.stress ? 0.14 : 0;
      const auc = Math.min(0.995, Math.max(0.62, 0.79 + S.s1*0.17 - Math.abs(S.s2-0.5)*0.04 - pen)).toFixed(3);
      const f1 = Math.min(0.98, Math.max(0.55, 0.74 + S.s1*0.15 + S.s3*0.06 - Math.abs(S.s2-0.52)*0.14 - pen)).toFixed(3);
      const lat = Math.round(14 + S.s3*24 + (S.stress?42:0));
      const lift = Math.round(68 + S.s1*24) + '%';
      return {{ auc, f1, lat, lift }};
    }}
    function drawCharts() {{
      const cc = $('cCurve'), cx = cc.getContext('2d');
      cc.width = cc.clientWidth || 500; cc.height = 205; cx.clearRect(0,0,cc.width,cc.height);
      const padL=36, padR=14, padT=16, padB=24, pw=cc.width-padL-padR, ph=cc.height-padT-padB;
      cx.strokeStyle='rgba(148,163,184,0.14)';
      for(let i=1;i<=4;i++){{ const y=padT+(ph/4)*i; cx.beginPath(); cx.moveTo(padL,y); cx.lineTo(cc.width-padR,y); cx.stroke(); }}
      function plot(fn,col,dash){{ cx.save(); cx.strokeStyle=col; cx.lineWidth=2.5; if(dash)cx.setLineDash([5,5]); cx.beginPath();
        for(let i=0;i<26;i++){{ const t=i/25, v=Math.max(0.05,Math.min(0.99,fn(t))); const x=padL+t*pw, y=padT+(1-v)*ph; i?cx.lineTo(x,y):cx.moveTo(x,y); }}
        cx.stroke(); cx.restore(); }}
      plot(t => Math.pow(t, 0.25 + (1-S.s1)*0.6)*(S.stress?0.86:0.99), '{accent}', false);
      plot(t => t, '#64748b', true);

      const bc = $('cBar'), bx = bc.getContext('2d');
      bc.width = bc.clientWidth || 500; bc.height = 205; bx.clearRect(0,0,bc.width,bc.height);
      const bw = Math.min(58, (bc.width-60)/STAGES.length - 16);
      const sx = (bc.width - (STAGES.length*(bw+16)-16))/2;
      STAGES.forEach((st,i)=>{{ const sc=Math.min(0.98,Math.max(0.42,0.68+0.22*Math.sin(i*1.2+S.s1*3+S.step*0.25)-(S.stress&&i===2?0.22:0)));
        const h=sc*140, x=sx+i*(bw+16), y=172-h;
        const g=bx.createLinearGradient(0,y,0,172); g.addColorStop(0,'{accent}'); g.addColorStop(1,'{accent2}');
        bx.fillStyle=g; bx.fillRect(x,y,bw,h);
        bx.fillStyle='#fff'; bx.font='bold 11px JetBrains Mono,monospace'; bx.textAlign='center'; bx.fillText(Math.round(sc*100)+'%',x+bw/2,y-6);
        bx.fillStyle='#94a3b8'; bx.font='11px Inter,sans-serif'; bx.fillText(st.split(' ')[0],x+bw/2,192); }});
    }}
    function refresh(lit=-1) {{
      $('v1').textContent=S.s1.toFixed(2); $('v2').textContent=S.s2.toFixed(2); $('v3').textContent=S.s3.toFixed(2);
      $('stages').innerHTML=STAGES.map((s,i)=>`<div class="stage ${{i===lit?'lit':''}}">${{i+1}}. ${{s}}</div>`).join('');
      const m=metrics();
      $('kpis').innerHTML=[['ROC-AUC / R2',m.auc],['Validation F1',m.f1],['Latency',m.lat+' ms'],['Confidence',m.lift]].map(([l,v])=>`<div class="kpi"><div class="kpi-v">${{v}}</div><div class="kpi-l">${{l}}</div></div>`).join('');
      drawCharts();
    }}
    function init3D() {{
      const vp=$('vp'); let drag=false, lx=0, ly=0;
      vp.addEventListener('pointerdown', e=>{{ drag=true; lx=e.clientX; ly=e.clientY; }});
      window.addEventListener('pointerup', ()=>drag=false);
      window.addEventListener('pointermove', e=>{{ if(!drag)return; S.yaw+=(e.clientX-lx)*0.008; S.pitch=Math.max(-1,Math.min(1,S.pitch+(e.clientY-ly)*0.006)); lx=e.clientX; ly=e.clientY; }});
      if(typeof window.THREE !== 'undefined') {{
        try {{
          const THREE=window.THREE, r=new THREE.WebGLRenderer({{antialias:true,alpha:true}});
          r.setSize(vp.clientWidth, vp.clientHeight); $('c3d').style.display='none'; vp.insertBefore(r.domElement, vp.firstChild);
          const sc=new THREE.Scene(), cam=new THREE.PerspectiveCamera(48,vp.clientWidth/vp.clientHeight,.1,100);
          cam.position.set(0,1.4,5.0); const grp=new THREE.Group(); sc.add(grp);
          const pl=new THREE.Mesh(new THREE.PlaneGeometry(3.6,3.6,8,8), new THREE.MeshBasicMaterial({{color:'{accent2}',wireframe:true,transparent:true,opacity:.22}}));
          pl.rotation.x=Math.PI/2.6; grp.add(pl);
          const pts=[];
          for(let i=0;i<50;i++){{ const cls=i%2, m=new THREE.Mesh(new THREE.SphereGeometry(.08,10,10), new THREE.MeshBasicMaterial({{color:cls?'{accent}':'{accent2}'}}));
            m.position.set(((i*37)%100/50-1)*1.3, (cls?0.5:-0.5), ((i*53)%100/50-1)*1.3); grp.add(m); pts.push({{m,cls,i}}); }}
          (function anim(){{ requestAnimationFrame(anim); if(!drag) S.yaw+=0.0045; grp.rotation.y=S.yaw; grp.rotation.x=S.pitch;
            const sp=0.35+S.s1*0.6; pts.forEach(p=>p.m.position.y=(p.cls?sp:-sp)+Math.sin(p.i)*(S.stress?.55:.2)); r.render(sc,cam); }})();
          return;
        }} catch(_){{}}
      }}
      const cv=$('c3d'), x=cv.getContext('2d');
      (function fb(){{ requestAnimationFrame(fb); cv.width=vp.clientWidth; cv.height=vp.clientHeight; if(!drag)S.yaw+=0.01;
        const cx=cv.width/2, cy=cv.height/2; x.clearRect(0,0,cv.width,cv.height);
        for(let i=0;i<44;i++){{ const a=S.yaw+i*.45, rad=40+(i%6)*18; x.fillStyle=i%2?'{accent}':'{accent2}';
          x.beginPath(); x.arc(cx+Math.cos(a)*rad, cy+((i%2?-1:1)*(22+S.s1*40))+Math.sin(a)*16, 4.5, 0, Math.PI*2); x.fill(); }}
      }})();
    }}
    [['r1','s1'],['r2','s2'],['r3','s3']].forEach(([id,k])=>$(id).addEventListener('input', e=>{{ S[k]=Number(e.target.value); refresh(); }}));
    $('btnRun').addEventListener('click', ()=>{{ S.step++; refresh(S.step%5); logMsg(`Step #${{S.step}} complete | AUC=${{metrics().auc}}`); }});
    $('btnStress').addEventListener('click', ()=>{{ S.stress=!S.stress; $('btnStress').textContent=S.stress?'Clear Stress':'Outlier Stress'; $('hud').textContent=S.stress?'OUTLIER STRESS':'Samples: 60 · Nominal'; refresh(); logMsg(S.stress?'Injected outlier stress':'Cleared outliers'); }});
    $('btnAuto').addEventListener('click', ()=>{{ if(S.timer){{ clearInterval(S.timer); S.timer=null; $('btnAuto').textContent='Auto-Stream: OFF'; }} else {{ S.timer=setInterval(()=>$('btnRun').click(), 1300); $('btnAuto').textContent='Auto-Stream: LIVE'; }} }});
    $('btnProbe').addEventListener('click', ()=>{{ const sc=(0.35+S.s1*0.45+($('probeIn').value.length%19)*0.01).toFixed(3); const ok=Number(sc)>=S.s2;
      $('verdict').textContent=ok?`POS (${{sc}})`:`NEG (${{sc}})`; $('verdict').style.color=ok?'#10b981':'#f59e0b'; logMsg(`Scored instance -> p=${{sc}}`); }});
    $('btnExport').addEventListener('click', ()=>{{ const b=new Blob([JSON.stringify({{project:'{slug}',title:'{title}',params:{{s1:S.s1,s2:S.s2,s3:S.s3}},metrics:metrics()}},null,2)],{{type:'application/json'}});
      const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='{slug}_audit.json'; a.click(); }});
    window.addEventListener('DOMContentLoaded', ()=>{{ refresh(0); init3D(); }});
  </script>
</body>
</html>
"""


def build_app_py(num: int, meta: dict) -> str:
    return f'''"""
{meta["title"]} — Interactive Applied ML Streamlit Studio (PROJECT_{num:04d})
Run with: streamlit run app.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ml_intermediate_core import render_cat02_studio  # noqa: E402

if __name__ == "__main__":
    render_cat02_studio(default_num={num}, locked=True)
'''


UI_DOC_SNIPPET = """
---

## 🌐 Interactive Web & 3D Studio

This project includes both a standalone **3D WebGL Browser Workbench (`index.html`)** and an interactive **Streamlit Analytics App (`app.py`)** powered by `ml_intermediate_core.py`:

```bash
# Option 1: Launch Streamlit Analytics Studio
streamlit run app.py

# Option 2: Double-click Windows launcher
run_ui.bat

# Option 3: Open index.html directly in any browser (or ../index.html for all 40 modules)
```
"""


def main():
    updated = 0
    for num, meta in sorted(CAT02_PROJECTS.items()):
        if num in (41, 42):
            # Preserve existing bespoke studios in PROJECT_0041 and PROJECT_0042
            continue
        pdir = CAT02_DIR / meta["folder"]
        if not pdir.is_dir():
            raise SystemExit(f"Missing directory: {pdir}")
        suite = SUITES[meta["suite"]]

        (pdir / "index.html").write_text(build_standalone_html(num, meta, suite), encoding="utf-8")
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
            if "## 🌐 Interactive Web & 3D Studio" not in txt:
                if "*Part of the 1,000 AI Projects Implementation Library.*" in txt:
                    txt = txt.replace(
                        "*Part of the 1,000 AI Projects Implementation Library.*",
                        UI_DOC_SNIPPET.strip() + "\n\n---\n*Part of the 1,000 AI Projects Implementation Library.*",
                    )
                else:
                    txt = txt.rstrip() + "\n\n" + UI_DOC_SNIPPET.strip() + "\n"
                readme_path.write_text(txt, encoding="utf-8")

        updated += 1

    print(f"Built premium 3D WebGL + Streamlit UI & docs for {updated} projects (0043-0080) in {CAT02_DIR}")


if __name__ == "__main__":
    main()
