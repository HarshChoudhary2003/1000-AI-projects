"""Generate rich, dark-themed SMIL-animated SVG panels for the 1,000 AI Projects README.

Draws hero banner, architecture schematic, 3D 25-domain isometric city skyline,
1,000-project AI reef fish tank, flagship telemetry studio cards, learning pipeline,
quickstart terminal, section headers, and animated footer wave using verified
repository data from showcase/projects.json.

Usage:
    python scripts/build_readme_assets.py
"""
import base64
import html
import json
import math
import pathlib
import random
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
PROJECTS_JSON = ROOT / "showcase" / "projects.json"

FONT_CANDIDATE_DIRS = [
    ROOT.parent / ".agents" / "skills" / "github-profile-alive" / "fonts",
    pathlib.Path.home() / ".gemini" / "skills" / "github-profile-alive" / "fonts",
]

ACCENT = "#d7ff3c"
CYAN = "#3de0ff"
VIOLET = "#8b6cff"
ORANGE = "#ff7a45"
EMERALD = "#3ddc84"
PINK = "#ff5c8a"

MONO = 'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" font-weight="600"'
BG = (
    '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#161c4e"/>'
    '<stop offset=".55" stop-color="#0b1030"/>'
    '<stop offset="1" stop-color="#060a16"/>'
    "</linearGradient>"
)
BLUR = '<filter id="blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="60"/></filter>'


def esc(value):
    return html.escape(str(value), quote=True)


def fit(text, size, max_w, em=0.56):
    return round(min(size, max_w / max(1, len(str(text)) * em)), 1)


def load_fonts_style():
    font_dir = next((d for d in FONT_CANDIDATE_DIRS if d.exists()), None)
    if not font_dir:
        return (
            "<style>"
            ".sg{font-family:'Space Grotesk','Segoe UI',sans-serif;font-weight:700}"
            ".sg5{font-family:'Space Grotesk','Segoe UI',sans-serif;font-weight:500}"
            ".in{font-family:'Inter','Segoe UI',sans-serif;font-weight:500}"
            "</style>"
        )

    def b64(filename):
        return base64.b64encode((font_dir / filename).read_bytes()).decode("ascii")

    return (
        "<style>"
        f"@font-face{{font-family:SG;font-weight:700;src:url(data:font/woff2;base64,{b64('space-grotesk-latin-700-normal.woff2')}) format('woff2')}}"
        f"@font-face{{font-family:SG;font-weight:500;src:url(data:font/woff2;base64,{b64('space-grotesk-latin-500-normal.woff2')}) format('woff2')}}"
        f"@font-face{{font-family:IN;font-weight:500;src:url(data:font/woff2;base64,{b64('inter-latin-500-normal.woff2')}) format('woff2')}}"
        ".sg{font-family:SG,'Segoe UI',sans-serif;font-weight:700}"
        ".sg5{font-family:SG,'Segoe UI',sans-serif;font-weight:500}"
        ".in{font-family:IN,'Segoe UI',sans-serif;font-weight:500}"
        "</style>"
    )


FONTS = load_fonts_style()


def blob(cx, cy, r, color, dx, dy, dur):
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color}" opacity=".50" filter="url(#blur)">'
        f'<animateTransform attributeName="transform" type="translate" '
        f'values="0 0;{dx} {dy};0 0" dur="{dur}s" repeatCount="indefinite" '
        f'calcMode="spline" keySplines=".45 0 .55 1;.45 0 .55 1"/></circle>'
    )


def panel(W, H, title, body, label, accent=ACCENT, extra_defs="", rx=18):
    head = f'<text x="34" y="42" {MONO} font-size="15" fill="{accent}">{esc(title)}</text>' if title else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(label)}">'
        f"{FONTS}<defs>{BG}{BLUR}<clipPath id=\"pc\"><rect width=\"{W}\" height=\"{H}\" rx=\"{rx}\"/></clipPath>"
        f'<pattern id="pd" width="22" height="22" patternUnits="userSpaceOnUse">'
        f'<circle cx="2" cy="2" r="1" fill="#ffffff" fill-opacity=".06"/></pattern>'
        f'<linearGradient id="glassShine" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="#ffffff" stop-opacity=".18"/>'
        f'<stop offset=".5" stop-color="#ffffff" stop-opacity=".04"/>'
        f'<stop offset="1" stop-color="{accent}" stop-opacity=".22"/></linearGradient>{extra_defs}</defs>'
        f'<g clip-path="url(#pc)"><rect width="{W}" height="{H}" fill="url(#bg)"/>'
        f'<rect width="{W}" height="{H}" fill="url(#pd)"/>{head}{body}</g>'
        f'<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="{rx}" fill="none" stroke="url(#glassShine)" stroke-width="1.5"/></svg>'
    )


def build_hero(meta):
    W, H = 1200, 430
    title = "1,000 AI Projects"
    ns = fit(title, 86, 730, 0.56)
    roles = ["ML Basics", "Deep Learning", "Vision", "NLP", "RL", "GenAI", "Agents"]
    role_svg = f' <tspan fill="{ACCENT}">/</tspan> '.join(esc(r) for r in roles)
    rs = fit(" / ".join(roles), 26, 760, 0.50)

    # Orbital neural reactor with glowing satellite dots and hexagonal ring accents
    rings = ""
    for i, (r, dur, col) in enumerate([(62, 13, ACCENT), (100, 21, CYAN), (138, 29, VIOLET), (176, 38, ORANGE)]):
        dash = ' stroke-dasharray="4 9"' if i % 2 else ' stroke-dasharray="14 6"'
        rot_end = i * 75 + (360 if i % 2 == 0 else -360)
        rings += (
            f"<g><circle r=\"{r}\" fill=\"none\" stroke=\"{col}\" stroke-opacity=\".22\" stroke-width=\"1.4\"{dash}/>"
            f'<circle cx="{r}" cy="0" r="{7 - i}" fill="{col}">'
            f'<animate attributeName="opacity" values="1;.4;1" dur="2.2s" repeatCount="indefinite" begin="{i * .4:.1f}s"/></circle>'
            f'<circle cx="{-r}" cy="0" r="3.2" fill="#ffffff" opacity=".6"/>'
            f'<animateTransform attributeName="transform" type="rotate" from="{i * 75} 0 0" to="{rot_end} 0 0" dur="{dur}s" repeatCount="indefinite"/></g>'
        )

    # Floating holographic micro-telemetry pills around the reactor
    orbit_pills = [
        (825, 118, "25 DOMAINS", CYAN, 0),
        (1062, 102, "3D WEBGL", VIOLET, 0.7),
        (1070, 344, "1,000 NB", ORANGE, 1.3),
    ]
    orbit_svg = ""
    for px, py, txt, col, beg in orbit_pills:
        pw = len(txt) * 8.4 + 26
        orbit_svg += (
            f'<g><rect x="{px}" y="{py}" width="{pw:.1f}" height="28" rx="14" fill="#0b1030" fill-opacity=".86" stroke="{col}" stroke-opacity=".55"/>'
            f'<circle cx="{px + 13}" cy="{py + 14}" r="3.5" fill="{col}"/>'
            f'<text x="{px + 23}" y="{py + 18.5}" {MONO} font-size="11.5" fill="#ffffff">{esc(txt)}</text>'
            f'<animateTransform attributeName="transform" type="translate" values="0 0;0 -6;0 0" dur="3.6s" begin="{beg}s" repeatCount="indefinite"/></g>'
        )

    chips_data = [
        f'{meta["total_projects"]:,} Standalone Projects',
        f'{meta["total_streamlit_apps"]} Streamlit Labs • {meta["total_web_uis"]} Browser/3D UIs',
    ]
    chips, x = "", 64
    for k, chip in enumerate(chips_data):
        w = round(len(chip) * 10.4 + (44 if k == 0 else 68))
        if k == 0:
            chips += (
                f'<rect x="{x}" y="334" width="{w}" height="44" rx="22" fill="{ACCENT}"/>'
                f'<text x="{x + w / 2}" y="362" text-anchor="middle" fill="#111" font-weight="700">{esc(chip)}</text>'
            )
        else:
            chips += (
                f'<rect x="{x}" y="334" width="{w}" height="44" rx="22" fill="#ffffff" fill-opacity=".06" stroke="#ffffff" stroke-opacity=".28"/>'
                f'<circle cx="{x + 24}" cy="356" r="6" fill="{EMERALD}">'
                f'<animate attributeName="r" values="5.5;8.5;5.5" dur="1.6s" repeatCount="indefinite"/></circle>'
                f'<text x="{x + 40}" y="362" fill="#e8e8ef">{esc(chip)}</text>'
            )
        x += w + 14

    cmd = "explore 1000-ai-projects --live"
    cw = round(len(cmd) * 14.5, 1)
    chrome = (
        '<rect width="1200" height="44" fill="#ffffff" fill-opacity=".04"/>'
        '<line x1="0" y1="44" x2="1200" y2="44" stroke="#ffffff" stroke-opacity=".1"/>'
        '<circle cx="32" cy="22" r="5.5" fill="#ff5f56"/><circle cx="52" cy="22" r="5.5" fill="#ffbd2e"/><circle cx="72" cy="22" r="5.5" fill="#27c93f"/>'
        f'<text x="96" y="27" {MONO} font-size="13" fill="#8f96ba">zsh — harsh@1000-ai-projects</text>'
        f'<rect x="1032" y="10" width="138" height="24" rx="12" fill="{ACCENT}" fill-opacity=".14" stroke="{ACCENT}" stroke-opacity=".45"/>'
        f'<text x="1101" y="26" text-anchor="middle" {MONO} font-size="11.5" fill="{ACCENT}">MIT OPEN SOURCE</text>'
    )
    scan = (
        '<rect x="0" width="1200" height="2" fill="url(#scanG)" opacity=".35">'
        '<animate attributeName="y" values="46;430;46" dur="8s" repeatCount="indefinite"/></rect>'
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title)}: {meta['total_projects']} standalone AI and ML projects across {meta['total_categories']} domains.">
{FONTS}<defs>{BG}{BLUR}<clipPath id="card"><rect width="{W}" height="{H}" rx="22"/></clipPath>
<pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.1" fill="#ffffff" fill-opacity=".09"/></pattern>
<linearGradient id="scanG" x1="0" x2="1"><stop offset="0" stop-color="{CYAN}" stop-opacity="0"/><stop offset=".5" stop-color="{ACCENT}" stop-opacity="1"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></linearGradient>
<linearGradient id="name" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="#ffffff"/><stop offset=".45" stop-color="#ffffff"/>
<stop offset=".55" stop-color="{ACCENT}"><animate attributeName="offset" values="-.2;1.2" dur="4.5s" repeatCount="indefinite"/></stop>
<stop offset=".65" stop-color="#ffffff"><animate attributeName="offset" values="-.1;1.3" dur="4.5s" repeatCount="indefinite"/></stop><stop offset="1" stop-color="#ffffff"/></linearGradient>
<clipPath id="typed"><rect x="122" y="96" height="40" width="0"><animate attributeName="width" values="0;0;{cw};{cw};0" keyTimes="0;.07;.32;.92;1" dur="7.5s" repeatCount="indefinite"/></rect></clipPath></defs>
<g clip-path="url(#card)"><rect width="{W}" height="{H}" fill="url(#bg)"/>
{blob(180, 75, 180, VIOLET, 60, 40, 11)}{blob(980, 340, 195, "#1aa6c4", -70, -30, 13)}{blob(620, 420, 155, ACCENT, 50, -50, 9)}
<rect width="{W}" height="{H}" fill="url(#dots)"/>{chrome}{scan}
<g {MONO} font-size="24"><text x="64" y="124" fill="{ACCENT}">~ $</text><text x="124" y="124" fill="#e8e8ef" clip-path="url(#typed)">{esc(cmd)}</text>
<rect x="124" y="102" width="13" height="28" fill="{ACCENT}"><animate attributeName="x" values="124;124;{126 + cw};{126 + cw};124" keyTimes="0;.07;.32;.92;1" dur="7.5s" repeatCount="indefinite"/>
<animate attributeName="opacity" values="1;0;1" dur="1s" repeatCount="indefinite"/></rect></g>
<text x="60" y="232" class="sg" font-size="{ns}" letter-spacing="-2" fill="url(#name)">{esc(title)}</text>
<text x="64" y="286" class="sg5" font-size="{rs}" fill="#c9c9d3">{role_svg}</text>
<g class="in" font-size="18.5">{chips}</g>
<g transform="translate(982 234)">{rings}<circle r="29" fill="{ACCENT}"/><text y="7" text-anchor="middle" {MONO} font-size="18" fill="#111">&lt;AI/&gt;</text></g>{orbit_svg}</g>
<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="22" fill="none" stroke="#ffffff" stroke-opacity=".14" stroke-width="1.5"/></svg>"""


def build_about(meta):
    W, H = 1200, 290
    heads = [
        "From Linear Regression to Multi-Agent AI Swarms.",
        f"{meta['total_categories']} Symmetric Domains x 40 Production Blueprints.",
        f"{meta['total_streamlit_apps']} Live Streamlit Labs & {meta['total_web_uis']} Browser / 3D UIs.",
        "1,000 Runnable Scripts, Colab Notebooks & Upgrade Paths.",
    ]
    step = 3.4
    T = step * len(heads)
    rot = ""
    for i, line in enumerate(heads):
        a, b = i * step / T, (i + 1) * step / T
        kt = f"0;{a:.4f};{a + .03:.4f};{max(b - .03, a + .04):.4f};{b:.4f};1"
        rot += (
            f'<text x="34" y="100" class="sg" font-size="{fit(line, 34, 1120, .55)}" fill="#ffffff" opacity="0">{esc(line)}'
            f'<animate attributeName="opacity" values="0;0;1;1;0;0" keyTimes="{kt}" dur="{T}s" repeatCount="indefinite"/>'
            f'<animateTransform attributeName="transform" type="translate" values="0 16;0 16;0 0;0 0;0 -14;0 -14" keyTimes="{kt}" dur="{T}s" repeatCount="indefinite"/>'
            f"</text>"
        )
    bar = (
        f'<rect x="34" y="122" width="64" height="4" rx="2" fill="{ACCENT}">'
        f'<animate attributeName="width" values="64;220;64" dur="{step}s" repeatCount="indefinite"/></rect>'
    )
    lines = [
        "Every project folder ships as an isolated, reproducible engineering module with main.py,",
        "notebook.ipynb, architectural README.md, and zero hidden bloat.",
    ]
    text = "".join(
        f'<text x="34" y="{168 + i * 30}" class="in" font-size="20" fill="#c9cde6">{esc(t)}</text>'
        for i, t in enumerate(lines)
    )
    now = (
        f'<rect x="34" y="{H - 46}" width="12" height="12" rx="6" fill="{EMERALD}">'
        f'<animate attributeName="opacity" values="1;.35;1" dur="1.6s" repeatCount="indefinite"/></rect>'
        f'<text x="56" y="{H - 35}" class="in" font-size="18.5" fill="#ffffff">'
        f'<tspan font-weight="700">Live Showcase Hub:</tspan> https://1000-ai-projects-showcase.vercel.app/</text>'
    )
    body = (
        blob(1060, 40, 160, VIOLET, -40, 30, 12)
        + blob(1150, H, 140, "#1aa6c4", -30, -20, 10)
        + f'<text x="{W - 34}" y="42" {MONO} font-size="13" fill="#7d84ab" text-anchor="end">zero bloat · offline-friendly · mit</text>'
        + rot
        + bar
        + text
        + now
    )
    return panel(W, H, "~/repository-architecture", body, "Repository architecture and live showcase", ACCENT)


def nav_icon(kind, col):
    if kind == "showcase":
        return f'<circle r="13" fill="none" stroke="{col}" stroke-width="2.4"/><ellipse rx="6" ry="13" fill="none" stroke="{col}" stroke-width="2"/><path d="M-13 0 H13" stroke="{col}" stroke-width="2"/>'
    if kind == "studios":
        return f'<polygon points="-3,-13 -11,2 -1,2 -4,13 11,-2 1,-2" fill="{col}"/>'
    if kind == "curriculum":
        return f'<rect x="-12" y="-12" width="10" height="10" rx="2.5" fill="{col}"/><rect x="2" y="-12" width="10" height="10" rx="2.5" fill="{col}" fill-opacity=".65"/><rect x="-12" y="2" width="10" height="10" rx="2.5" fill="{col}" fill-opacity=".65"/><rect x="2" y="2" width="10" height="10" rx="2.5" fill="{col}"/>'
    return f'<path d="M-10 -8 L-2 0 L-10 8 M1 8 H11" fill="none" stroke="{col}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'


def build_link_button(kind, label, handle, color):
    W, H = 390, 90
    body = (
        f'<rect y="{H - 3}" width="120" height="3" fill="{color}" opacity=".65">'
        f'<animate attributeName="x" values="-120;{W}" dur="4.2s" repeatCount="indefinite"/></rect>'
        f'<circle cx="52" cy="{H / 2}" r="27" fill="{color}" fill-opacity=".14">'
        f'<animate attributeName="r" values="24;29;24" dur="2.4s" repeatCount="indefinite"/></circle>'
        f'<g transform="translate(52 {H / 2})">{nav_icon(kind, color)}</g>'
        f'<text x="94" y="38" class="in" font-size="14.5" fill="#9aa0c4">{esc(label)}</text>'
        f'<text x="94" y="65" class="sg" font-size="{fit(handle, 21.5, 236, .56)}" fill="#ffffff">{esc(handle)}</text>'
        f'<text x="{W - 24}" y="{H / 2 + 7}" {MONO} font-size="19" fill="{color}" text-anchor="end">-&gt;</text>'
    )
    return panel(W, H, "", body, f"{label}: {handle}", color)


def build_header(title, sub, badge_txt, accent=ACCENT):
    W, H = 1200, 68
    bw = len(badge_txt) * 8.2 + 26
    body = (
        f'<circle cx="32" cy="34" r="5" fill="{accent}"><animate attributeName="opacity" values="1;.35;1" dur="2s" repeatCount="indefinite"/></circle>'
        f'<text x="48" y="40" {MONO} font-size="17" fill="{accent}">{esc(title)}</text>'
        f'<text x="275" y="40" class="in" font-size="15" fill="#9aa0c4">{esc(sub)}</text>'
        f'<rect x="{W - 30 - bw:.1f}" y="20" width="{bw:.1f}" height="26" rx="13" fill="{accent}" fill-opacity=".12" stroke="{accent}" stroke-opacity=".4"/>'
        f'<text x="{W - 30 - bw / 2:.1f}" y="37" text-anchor="middle" {MONO} font-size="11.5" fill="{accent}">{esc(badge_txt)}</text>'
        f'<rect y="{H - 3}" width="260" height="3" fill="{accent}" opacity=".8">'
        f'<animate attributeName="x" values="-260;{W}" dur="4.6s" repeatCount="indefinite"/></rect>'
    )
    return panel(W, H, "", body, f"{title} — {sub}", accent)


def build_architecture_blueprint():
    W, H = 1200, 265
    modules = [
        ("main.py", "CLI Pipeline", "Runnable offline script", ACCENT),
        ("notebook.ipynb", "Interactive Lab", "Colab & Jupyter plots", CYAN),
        ("README.md", "Blueprint Spec", "Metrics + 4 upgrades", VIOLET),
        ("app.py / html", "Live Studio UI", "Streamlit + 3D WebGL", EMERALD),
        ("requirements.txt", "Pinned Runtime", "Zero hidden bloat", ORANGE),
    ]
    parts = [
        blob(180, 140, 150, CYAN, 50, -30, 12),
        blob(1040, 70, 160, VIOLET, -40, 30, 10),
        f'<text x="{W - 34}" y="42" class="in" font-size="14.5" fill="#9aa0c4" text-anchor="end">anatomical guarantee across all 1,000 folders</text>',
        # Central hub node on top-center
        '<rect x="440" y="54" width="320" height="44" rx="14" fill="#ffffff" fill-opacity=".07" stroke="#d7ff3c" stroke-opacity=".55"/>',
        f'<text x="600" y="81" text-anchor="middle" {MONO} font-size="15" fill="#ffffff">PROJECT_XXXX_module/</text>',
    ]
    xs = [34, 266, 498, 730, 962]
    cw, ch, cy = 204, 106, 134
    for idx, (fname, role, desc, col) in enumerate(modules):
        mx = xs[idx] + cw / 2
        # Curved trace from central hub (600, 98) to card top (mx, 134)
        d = f"M 600 98 C 600 118, {mx:.1f} 114, {mx:.1f} {cy}"
        parts.append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-opacity=".35" stroke-width="1.8"/>'
            f'<circle r="3.5" fill="{col}"><animateMotion path="{d}" dur="2.2s" begin="{idx * .35:.2f}s" repeatCount="indefinite"/></circle>'
            f'<rect x="{xs[idx]}" y="{cy}" width="{cw}" height="{ch}" rx="14" fill="#ffffff" fill-opacity=".05" stroke="{col}" stroke-opacity=".42"/>'
            f'<rect x="{xs[idx]}" y="{cy}" width="{cw}" height="3.5" rx="2" fill="{col}" fill-opacity=".85"/>'
            f'<text x="{xs[idx] + 16}" y="{cy + 30}" {MONO} font-size="14" fill="{col}">{esc(fname)}</text>'
            f'<text x="{xs[idx] + 16}" y="{cy + 58}" class="sg" font-size="17" fill="#ffffff">{esc(role)}</text>'
            f'<text x="{xs[idx] + 16}" y="{cy + 84}" class="in" font-size="13.5" fill="#aeb3d0">{esc(desc)}</text>'
        )
    return panel(W, H, "~/folder-anatomy", "".join(parts), "Standardized internal structure inside every project folder", ACCENT)


def build_domain_city_3d(data):
    W, H = 1200, 540
    meta = data["metadata"]
    cats = data["categories"]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Isometric 3D skyline of all {meta["total_categories"]} AI domains and {meta["total_projects"]} projects.">',
        FONTS,
        "<defs>",
        '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1030"/><stop offset=".6" stop-color="#11163b"/><stop offset="1" stop-color="#060a16"/></linearGradient>',
        '<linearGradient id="topfade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1030" stop-opacity=".86"/><stop offset="1" stop-color="#0b1030" stop-opacity="0"/></linearGradient>',
        '<clipPath id="fc"><rect width="1200" height="540" rx="18"/></clipPath>',
        "</defs>",
        '<g clip-path="url(#fc)">',
        '<rect width="1200" height="540" fill="url(#sky)"/>',
    ]

    rng = random.Random(1000)
    for _ in range(75):
        sx = rng.uniform(10, 1190)
        sy = rng.uniform(10, 220)
        sr = rng.uniform(0.7, 1.8)
        sdur = rng.uniform(2.0, 5.2)
        sbeg = rng.uniform(0, 4.0)
        out.append(
            f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{sr:.1f}" fill="#ffffff" opacity=".45">'
            f'<animate attributeName="opacity" values=".15;.9;.15" dur="{sdur:.1f}s" begin="{sbeg:.1f}s" repeatCount="indefinite"/></circle>'
        )

    out.append(
        '<g opacity="0">'
        '<line x1="210" y1="54" x2="360" y2="96" stroke="#ffffff" stroke-width="1.8" stroke-linecap="round">'
        '<animate attributeName="x1" values="210;520" dur="1.1s" begin="2s;shoot.end+8s" id="shoot"/>'
        '<animate attributeName="x2" values="260;585" dur="1.1s" begin="2s;shoot.end+8s"/>'
        '<animate attributeName="y1" values="54;138" dur="1.1s" begin="2s;shoot.end+8s"/>'
        '<animate attributeName="y2" values="68;156" dur="1.1s" begin="2s;shoot.end+8s"/></line>'
        '<animate attributeName="opacity" values="0;1;0" dur="1.1s" begin="2s;shoot.end+8s"/></g>'
    )

    ox, oy = 408, 214
    wx, wy = 45.0, 22.5
    dx, dy = -45.0, 22.5

    def proj(c, r, h=0.0):
        return (ox + c * wx + r * dx, oy + c * wy + r * dy - h)

    def pts_str(ps):
        return " ".join(f"{round(px, 1)},{round(py, 1)}" for px, py in ps)

    # Isometric ground circuit baseplate
    g_pts = pts_str([proj(-0.2, -0.2), proj(5.2, -0.2), proj(5.2, 5.2), proj(-0.2, 5.2)])
    out.append(f'<polygon points="{g_pts}" fill="#ffffff" fill-opacity=".025" stroke="#3de0ff" stroke-opacity=".18" stroke-width="1.2"/>')
    for gi in range(6):
        l1 = proj(gi, -0.2)
        l2 = proj(gi, 5.2)
        out.append(f'<line x1="{l1[0]:.1f}" y1="{l1[1]:.1f}" x2="{l2[0]:.1f}" y2="{l2[1]:.1f}" stroke="#ffffff" stroke-opacity=".06" stroke-width="1"/>')
        r1 = proj(-0.2, gi)
        r2 = proj(5.2, gi)
        out.append(f'<line x1="{r1[0]:.1f}" y1="{r1[1]:.1f}" x2="{r2[0]:.1f}" y2="{r2[1]:.1f}" stroke="#ffffff" stroke-opacity=".06" stroke-width="1"/>')

    ordered = []
    for idx, cat in enumerate(cats[:25]):
        r, c = divmod(idx, 5)
        ordered.append((r + c, c, r, cat))
    ordered.sort(key=lambda item: (item[0], item[2], item[1]))

    for _, c, r, cat in ordered:
        cid = cat["id"]
        apps = cat.get("apps_count", 0)
        base_h = 34 + (cid % 5) * 8 + min(apps * 4.5, 96)
        lift = 18 if apps > 0 else 10
        hue = (105 + cid * 10.5) % 360
        lt = 48 if apps > 0 else 36

        def faces(hh):
            A = proj(c + 0.14, r + 0.14, hh)
            B = proj(c + 0.86, r + 0.14, hh)
            C = proj(c + 0.86, r + 0.86, hh)
            D = proj(c + 0.14, r + 0.86, hh)
            b = proj(c + 0.86, r + 0.14, 0)
            cc_ = proj(c + 0.86, r + 0.86, 0)
            dd = proj(c + 0.14, r + 0.86, 0)
            return [pts_str([A, B, C, D]), pts_str([B, C, cc_, b]), pts_str([D, C, cc_, dd])]

        flat, full, up = faces(4), faces(base_h), faces(base_h + lift)
        begin = 0.25 + (r + c) * 0.08
        phase = 0.04 + (cid - 1) / 25 * 0.82
        kt = f"0;{phase:.3f};{phase + .06:.3f};{phase + .14:.3f};1"

        for fi, (shift, f0, f1, f2) in enumerate(zip((12, -8, -18), flat, full, up)):
            col = f"hsl({hue:.0f},78%,{max(lt + shift, 8)}%)"
            flash = ""
            if fi == 0:
                hi = f"hsl({hue:.0f},100%,{min(lt + 32, 92)}%)"
                flash = f'<animate attributeName="fill" values="{col};{col};{hi};{col};{col}" keyTimes="{kt}" dur="5.2s" begin="2.4s" repeatCount="indefinite"/>'
            out.append(
                f'<polygon points="{f0}" fill="{col}" stroke="#060a16" stroke-opacity=".35" stroke-width=".8">'
                f'<animate attributeName="points" from="{f0}" to="{f1}" begin="{begin:.2f}s" dur=".7s" fill="freeze"/>'
                f'<animate attributeName="points" values="{f1};{f1};{f2};{f1};{f1}" keyTimes="{kt}" dur="5.2s" begin="2.4s" repeatCount="indefinite"/>'
                f"{flash}</polygon>"
            )

        if apps > 0:
            tx, ty = proj(c + 0.5, r + 0.5, base_h + 7)
            out.append(
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="9" fill="{ACCENT}" fill-opacity=".18">'
                f'<animate attributeName="r" values="7;13;7" dur="2s" begin="{begin + .8:.2f}s" repeatCount="indefinite"/></circle>'
                f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="3.6" fill="{ACCENT}"/>'
            )

    # Floating callout pill pointing to Domain 01 flagship tower
    p1x, p1y = proj(0.5, 0.5, 134)
    out.append(
        f'<g><line x1="{p1x:.1f}" y1="{p1y:.1f}" x2="96" y2="168" stroke="{ACCENT}" stroke-dasharray="3 3" stroke-width="1.3"/>'
        f'<rect x="38" y="148" width="168" height="42" rx="10" fill="#0b1030" stroke="{ACCENT}" stroke-opacity=".65"/>'
        f'<text x="50" y="166" {MONO} font-size="11" fill="{ACCENT}">DOMAIN 01 · HUB</text>'
        f'<text x="50" y="182" class="sg" font-size="13.5" fill="#ffffff">23 Interactive Apps</text></g>'
    )

    out.append('<rect width="1200" height="140" fill="url(#topfade)"/>')
    out.append(f'<text x="38" y="44" {MONO} font-size="15" fill="{ACCENT}">~/domain-skyline-3d · HarshChoudhary2003/1000-AI-projects</text>')
    out.append(f'<text x="38" y="88" class="sg" font-size="37" fill="#ffffff">{meta["total_categories"]} AI Domains x {meta["total_projects"]:,} Projects</text>')
    out.append('<text x="38" y="116" class="in" font-size="15.5" fill="#a9adc6">5x5 isometric matrix — 40 projects per domain · beacons highlight live studio hubs</text>')

    tiles = [
        ("total projects", f"{meta['total_projects']:,}", "standalone folders", ACCENT),
        ("ai domains", f"{meta['total_categories']}", "40 projects each", CYAN),
        ("streamlit apps", f"{meta['total_streamlit_apps']}", "interactive app.py", "#ffffff"),
        ("browser / 3d uis", f"{meta['total_web_uis']}", "zero-backend html", "#ffffff"),
        ("notebooks", f"{meta['total_projects']:,}", "colab & jupyter", "#ffffff"),
        ("mit license", "100%", "open source", EMERALD),
    ]
    x0, y0, tw, th, gap = 850, 74, 152, 84, 12
    for i, (lbl, val, sub, col) in enumerate(tiles):
        tx = x0 + (i % 2) * (tw + gap)
        ty = y0 + (i // 2) * (th + gap)
        out.append(
            f'<rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="14" fill="#ffffff" fill-opacity=".06" stroke="#ffffff" stroke-opacity=".12"/>'
            f'<text x="{tx + 14}" y="{ty + 22}" class="in" font-size="12.5" fill="#a9adc6">{esc(lbl)}</text>'
            f'<text x="{tx + 14}" y="{ty + 55}" class="sg" font-size="27" fill="{col}">{esc(val)}</text>'
            f'<text x="{tx + 14}" y="{ty + 73}" {MONO} font-size="10" fill="#7d82a3">{esc(sub)}</text>'
        )

    cx, cy, R = 908, 446, 46
    circ = 2 * math.pi * R
    slices = [
        ("Applied & Meta AI", 720, ORANGE),
        ("Deep Learning/CV/NLP", 160, CYAN),
        ("Foundation ML", 80, ACCENT),
        ("Reinforcement Learning", 40, VIOLET),
    ]
    out.append('<text x="850" y="378" class="sg" font-size="14.5" fill="#ffffff">Curriculum Coverage</text>')
    out.append(f'<text x="1166" y="378" {MONO} font-size="10.5" fill="#7d82a3" text-anchor="end">1,000 projects</text>')
    acc = 0.0
    for idx, (nm, cnt, col) in enumerate(slices):
        ln = cnt / 1000.0 * circ
        out.append(
            f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{col}" stroke-width="15" '
            f'stroke-dasharray="0 {circ:.1f}" stroke-dashoffset="{-acc:.1f}" transform="rotate(-90 {cx} {cy})">'
            f'<animate attributeName="stroke-dasharray" from="0 {circ:.1f}" to="{max(ln - 2, .5):.1f} {circ:.1f}" begin="{0.4 + idx * .2:.2f}s" dur=".7s" fill="freeze"/></circle>'
        )
        acc += ln
        ly = 410 + idx * 24
        out.append(
            f'<circle cx="976" cy="{ly - 4}" r="4.5" fill="{col}"/>'
            f'<text x="988" y="{ly}" class="in" font-size="12.5" fill="#e8e8ef">{esc(nm)}</text>'
            f'<text x="1166" y="{ly}" {MONO} font-size="11.5" fill="#a9adc6" text-anchor="end">{cnt}</text>'
        )

    out.append("</g>")
    out.append(f'<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="18" fill="none" stroke="#ffffff" stroke-opacity=".14" stroke-width="1.5"/></svg>')
    return "\n".join(out)


def build_ai_aquarium(data):
    """Animated underwater 1,000-project reef matrix inspired by github-profile-alive fish.py.

    Left: 40 columns x 25 rows = 1,000 real project tiles (lime = Streamlit app, cyan = WebGL UI).
    An animated AI koi fish patrols smoothly across a coral channel while food pellets glow and respawn.
    """
    W, H = 1200, 395
    meta = data["metadata"]
    projects = sorted(data["projects"], key=lambda pr: pr["num"])

    GX, GY = 38, 66
    PX, PY = 15, 11
    SW, SH = 11.5, 8.2

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="AI Reef Tank: all 1,000 projects rendered as a 25x40 reef with an animated AI fish patrolling.">',
        FONTS,
        "<defs>",
        '<linearGradient id="tank" x1="0" y1="0" x2=".35" y2="1"><stop offset="0" stop-color="#121a46"/><stop offset=".6" stop-color="#0a1230"/><stop offset="1" stop-color="#05141c"/></linearGradient>',
        '<linearGradient id="ray" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#9fe8ff" stop-opacity=".09"/><stop offset="1" stop-color="#9fe8ff" stop-opacity="0"/></linearGradient>',
        '<linearGradient id="fb" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffb347"/><stop offset="1" stop-color="#ff6a3d"/></linearGradient>',
        '<clipPath id="panel"><rect width="1200" height="395" rx="18"/></clipPath>',
        "</defs>",
        '<g clip-path="url(#panel)"><rect width="1200" height="395" fill="url(#tank)"/>',
    ]

    # Swaying underwater sun rays + rising bubbles
    for i, lx in enumerate((130, 440, 790)):
        out.append(
            f'<polygon points="{lx},0 {lx + 80},0 {lx + 170},{H} {lx + 30},{H}" fill="url(#ray)">'
            f'<animateTransform attributeName="transform" type="translate" values="0 0;{20 - i * 8} 0;0 0" dur="{9 + i * 2}s" repeatCount="indefinite"/></polygon>'
        )
    for i in range(11):
        bx = 50 + (i * 107) % (W - 100)
        out.append(
            f'<circle cx="{bx}" cy="{H + 12}" r="{1.6 + i % 3}" fill="none" stroke="#bfefff" stroke-opacity=".35">'
            f'<animate attributeName="cy" values="{H + 12};-12" dur="{6.5 + (i % 4) * 1.4:.1f}s" begin="{i * .8:.1f}s" repeatCount="indefinite"/></circle>'
        )

    # Render exact 1,000 tiles: 25 domain rows x 40 columns
    for idx, pr in enumerate(projects[:1000]):
        r = pr["cat_id"] - 1
        c = idx % 40
        x = GX + c * PX
        y = GY + r * PY
        if pr.get("has_web_ui"):
            fill, op = CYAN, ".95"
        elif pr.get("has_app"):
            fill, op = ACCENT, ".90"
        else:
            fill, op = "#8ea0db", ".18"
        out.append(f'<rect x="{x}" y="{y}" width="{SW}" height="{SH}" rx="2" fill="{fill}" fill-opacity="{op}"/>')

    # Swimming fish patrol path gliding over the coral matrix & right lagoon
    swim_path = (
        "M -60 220 C 120 120, 260 320, 420 205 "
        "C 560 95, 700 280, 620 330 "
        "C 500 365, 290 250, 140 290 "
        "C 30 320, -40 270, -60 220"
    )
    T = 18.0
    motion = f'path="{swim_path}" rotate="auto" calcMode="linear" dur="{T}s" repeatCount="indefinite"'

    # Glowing food pellets along the reef lane that shimmer as the fish patrols
    pellet_pts = [(140, 180), (260, 260), (420, 205), (560, 165), (510, 325), (300, 295)]
    for pi, (fx, fy) in enumerate(pellet_pts):
        beg = pi * 2.2
        out.append(
            f'<circle cx="{fx}" cy="{fy}" r="3.2" fill="#9fe8ff">'
            f'<animate attributeName="opacity" values="1;.15;1" dur="4.5s" begin="{beg:.1f}s" repeatCount="indefinite"/>'
            f'<animate attributeName="r" values="2.6;4.2;2.6" dur="4.5s" begin="{beg:.1f}s" repeatCount="indefinite"/></circle>'
        )

    # Bubble trail behind fish + articulated fish shape from fish.py
    for i in range(1, 4):
        out.append(
            f'<circle cx="{-42 - i * 9}" cy="{(-1) ** i * 3}" r="{3.2 - i * .6}" fill="none" stroke="#ffffff" stroke-opacity="{.55 - i * .12:.2f}" stroke-width="1.2">'
            f'<animateMotion {motion}/></circle>'
        )
    fish_svg = (
        '<g><polygon points="-21,0 -32,-10 -28,0 -32,10" fill="#ff8a3d">'
        '<animateTransform attributeName="transform" type="rotate" values="-14 -21 0;14 -21 0;-14 -21 0" dur=".65s" repeatCount="indefinite"/></polygon></g>'
        '<path d="M-15 -6 Q-10 -15 -3 -6 Z M-15 6 Q-10 15 -3 6 Z" fill="#ff8a3d"/>'
        '<ellipse cx="-10" cy="0" rx="12" ry="8" fill="url(#fb)"/>'
        '<path d="M-15 -6 Q-12 0 -15 6" stroke="#ffffff" stroke-opacity=".45" stroke-width="1.4" fill="none"/>'
        '<circle cx="-5" cy="0" r="2.6" fill="#ffffff"/><circle cx="-4.4" cy="0" r="1.3" fill="#0d1117"/>'
        '<polygon points="-2,0 2.5,-1 2.5,1" fill="#0b1630">'
        '<animate attributeName="points" values="-2,0 2.5,-1 2.5,1;-3,0 2.5,-4.5 2.5,4.5;-2,0 2.5,-1 2.5,1" dur=".45s" repeatCount="indefinite"/></polygon>'
    )
    out.append(f'<g><g transform="scale(1.32)">{fish_svg}</g><animateMotion {motion}/></g>')

    # Right-side Reef Legend & Live Breakdown Card
    rx = 678
    out.append(f'<rect x="{rx}" y="66" width="484" height="275" rx="16" fill="#070d24" fill-opacity=".75" stroke="#ffffff" stroke-opacity=".12"/>')
    out.append(f'<text x="{rx + 24}" y="102" class="sg" font-size="22" fill="#ffffff">1,000-Project Ocean Matrix</text>')
    out.append(f'<text x="{rx + 24}" y="128" class="in" font-size="14.5" fill="#9aa4ce">Every tile maps 1:1 to a folder (25 rows x 40 projects)</text>')
    legend = [
        (CYAN, ".95", f'{meta["total_web_uis"]} Browser & 3D WebGL UIs', "Zero-backend Three.js / Canvas studios"),
        (ACCENT, ".90", f'{meta["total_streamlit_apps"] - meta["total_web_uis"]} Streamlit-Only Studios', "Interactive Python analytics labs"),
        ("#8ea0db", ".32", f'{meta["total_projects"] - meta["total_streamlit_apps"]} Script + Colab Modules', "Ready-to-run main.py + notebook.ipynb"),
    ]
    for li, (col, op, ttl, sub) in enumerate(legend):
        ly = 166 + li * 54
        out.append(
            f'<rect x="{rx + 24}" y="{ly}" width="18" height="14" rx="3" fill="{col}" fill-opacity="{op}"/>'
            f'<text x="{rx + 54}" y="{ly + 11}" class="sg" font-size="15.5" fill="#ffffff">{esc(ttl)}</text>'
            f'<text x="{rx + 54}" y="{ly + 30}" class="in" font-size="13" fill="#8f9bc4">{esc(sub)}</text>'
        )

    out.append(f'<text x="{GX}" y="42" {MONO} font-size="15" fill="{ACCENT}">~/ai-aquarium</text>')
    out.append(f'<text x="{W - GX}" y="42" {MONO} font-size="13" fill="#8f9bc4" text-anchor="end">every tile is a real project · studios glow brightest</text>')
    out.append(f'<text x="{GX}" y="{H - 18}" {MONO} font-size="12.5" fill="#8f9bc4">{meta["total_projects"]:,} modules indexed · {meta["total_streamlit_apps"]} live streamlit · {meta["total_web_uis"]} browser/3d UIs</text>')
    out.append(f'<text x="{W - GX}" y="{H - 18}" {MONO} font-size="12.5" fill="{EMERALD}" text-anchor="end">live status: active reef</text>')
    out.append(f'</g><rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="18" fill="none" stroke="#ffffff" stroke-opacity=".14" stroke-width="1.5"/></svg>')
    return "\n".join(out)


def studio_preview_widget(kind, acc):
    """Mini animated telemetry chart inside each studio card (right corner)."""
    if kind == "3d_cv":
        return (
            '<g transform="translate(462 72)" opacity=".88">'
            '<polygon points="0,-24 28,-10 0,4 -28,-10" fill="none" stroke="#d7ff3c" stroke-width="1.8"/>'
            '<polygon points="-28,-10 0,4 0,34 -28,20" fill="#d7ff3c" fill-opacity=".15" stroke="#3de0ff" stroke-width="1.5"/>'
            '<polygon points="28,-10 0,4 0,34 28,20" fill="#3de0ff" fill-opacity=".15" stroke="#d7ff3c" stroke-width="1.5"/>'
            '<animateTransform attributeName="transform" type="translate" values="462 72;462 66;462 72" dur="2.8s" repeatCount="indefinite"/></g>'
        )
    if kind == "gp":
        return (
            '<g transform="translate(415 36)" opacity=".9">'
            '<path d="M0 54 Q30 12 60 44 T120 20" fill="none" stroke="#3de0ff" stroke-opacity=".28" stroke-width="12"/>'
            '<path d="M0 54 Q30 12 60 44 T120 20" fill="none" stroke="#3de0ff" stroke-width="2.2"/>'
            '<circle cx="98" cy="24" r="4.5" fill="#d7ff3c"><animate attributeName="r" values="3.5;6.5;3.5" dur="1.8s" repeatCount="indefinite"/></circle></g>'
        )
    if kind == "roc":
        return (
            '<g transform="translate(425 36)" opacity=".9">'
            '<line x1="0" y1="64" x2="105" y2="0" stroke="#ffffff" stroke-opacity=".2" stroke-dasharray="3 3"/>'
            '<path d="M0 64 Q12 8 105 0" fill="none" stroke="#3ddc84" stroke-width="2.4" stroke-dasharray="150" stroke-dashoffset="0">'
            '<animate attributeName="stroke-dashoffset" values="150;0;0" dur="3.2s" repeatCount="indefinite"/></path>'
            '<circle cx="24" cy="14" r="4" fill="#d7ff3c"/></g>'
        )
    if kind == "scaling":
        bars = [(0, 26, "#8b6cff"), (24, 54, "#3de0ff"), (48, 38, "#d7ff3c"), (72, 48, "#ff7a45")]
        s = '<g transform="translate(432 34)" opacity=".9">'
        for bx, bh, bc in bars:
            s += f'<rect x="{bx}" y="{64 - bh}" width="14" height="{bh}" rx="4" fill="{bc}" fill-opacity=".8"><animate attributeName="height" values="{bh};{max(14, bh - 14)};{bh}" dur="2.4s" repeatCount="indefinite"/></rect>'
        return s + "</g>"
    if kind == "digit":
        s = '<g transform="translate(436 32)" opacity=".88">'
        pattern = [1,1,1,0, 1,0,1,0, 1,1,1,0, 0,0,1,0]
        for idx, on in enumerate(pattern):
            r, c = divmod(idx, 4)
            col = "#8b6cff" if on else "#ffffff"
            op = ".95" if on else ".12"
            s += f'<rect x="{c * 17}" y="{r * 17}" width="13" height="13" rx="3" fill="{col}" fill-opacity="{op}"/>'
        return s + "</g>"
    return (
        '<g transform="translate(415 36)" opacity=".9">'
        '<rect x="0" y="10" width="96" height="11" rx="5.5" fill="#3ddc84" fill-opacity=".85"/>'
        '<rect x="28" y="30" width="84" height="11" rx="5.5" fill="#ff7a45" fill-opacity=".85"/>'
        '<rect x="12" y="50" width="102" height="11" rx="5.5" fill="#d7ff3c" fill-opacity=".85"/>'
        '</g>'
    )


def build_studio_card(title, desc, badge, badge_color, cta, accent, widget_kind):
    W, H = 580, 198
    lines = textwrap.wrap(desc, 41)[:2]
    desc_svg = "".join(
        f'<text x="30" y="{102 + i * 26}" class="in" font-size="16.5" fill="#b4b9d6">{esc(t)}</text>'
        for i, t in enumerate(lines)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title)}: {esc(desc)}">'
        f"{FONTS}<defs>{BG}<clipPath id=\"c\"><rect width=\"{W}\" height=\"{H}\" rx=\"18\"/></clipPath>"
        f'<linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="{accent}" stop-opacity="0"/>'
        f'<stop offset=".5" stop-color="{accent}" stop-opacity=".9"/><stop offset="1" stop-color="{accent}" stop-opacity="0"/></linearGradient></defs>'
        f'<g clip-path="url(#c)"><rect width="{W}" height="{H}" fill="url(#bg)"/>'
        f'<circle cx="{W - 40}" cy="-10" r="125" fill="{accent}" opacity=".14"/>'
        f'<rect y="0" width="220" height="3" fill="url(#g)"><animate attributeName="x" values="-220;{W}" dur="3.2s" repeatCount="indefinite"/></rect>'
        f"{studio_preview_widget(widget_kind, accent)}"
        f'<text x="30" y="58" class="sg" font-size="{fit(title, 26, 360, .56)}" letter-spacing="-.5" fill="#ffffff">{esc(title)}</text>'
        f"{desc_svg}"
        f'<circle cx="38" cy="166" r="6.5" fill="{badge_color}"><animate attributeName="opacity" values="1;.4;1" dur="2s" repeatCount="indefinite"/></circle>'
        f'<text x="54" y="171" class="in" font-size="15" fill="#d0d4ea">{esc(badge)}</text>'
        f'<text x="{W - 30}" y="171" text-anchor="end" {MONO} font-size="15" fill="{accent}">{esc(cta)} -&gt;</text></g>'
        f'<rect x=".75" y=".75" width="{W - 1.5}" height="{H - 1.5}" rx="18" fill="none" stroke="#ffffff" stroke-opacity=".14" stroke-width="1.5"/></svg>'
    )


def build_learning_tracks():
    W, H = 1200, 300
    tracks = [
        ("TRACK 01", "0001 - 0080", "Foundation ML", ["Linear & Logistic", "Decision Trees, SVM", "XGBoost & Tuning"], ACCENT),
        ("TRACK 02", "0081 - 0240", "Deep Learning & Vision", ["PyTorch & CNNs", "YOLO & Segmentation", "Transformers & NLP"], CYAN),
        ("TRACK 03", "0241 - 0280", "Reinforcement Learning", ["Q-Learning & MCTS", "DQN & Policy Grad", "PPO & Multi-Agent"], VIOLET),
        ("TRACK 04", "0281 - 1000", "GenAI, Ops & Hybrid", ["Diffusion & VAEs", "GNNs, RAG & Audio", "LLM Agents & MLOps"], ORANGE),
    ]
    parts = [
        blob(180, 60, 140, ACCENT, 40, 20, 12),
        blob(1020, 250, 160, VIOLET, -50, -30, 11),
        f'<text x="{W - 34}" y="42" class="in" font-size="14.5" fill="#9aa0c4" text-anchor="end">progressive engineering mastery pipeline</text>',
    ]
    xs = [34, 326, 618, 910]
    card_w, card_h, cy = 256, 198, 72

    for idx in range(3):
        x1 = xs[idx] + card_w
        x2 = xs[idx + 1]
        mid_y = cy + card_h / 2
        c1 = tracks[idx][4]
        parts.append(
            f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" stroke="#ffffff" stroke-opacity=".22" stroke-width="2" stroke-dasharray="4 4"/>'
            f'<circle cy="{mid_y}" r="4.5" fill="{c1}">'
            f'<animate attributeName="cx" values="{x1};{x2}" dur="1.4s" begin="{idx * .35:.2f}s" repeatCount="indefinite"/></circle>'
        )

    for idx, (tag, rng, title, bullets, col) in enumerate(tracks):
        x = xs[idx]
        parts.append(
            f'<rect x="{x}" y="{cy}" width="{card_w}" height="{card_h}" rx="16" fill="#ffffff" fill-opacity=".05" stroke="{col}" stroke-opacity=".45"/>'
            f'<rect x="{x}" y="{cy}" width="{card_w}" height="4" rx="2" fill="{col}" fill-opacity=".9"/>'
            f'<text x="{x + 18}" y="{cy + 32}" {MONO} font-size="12.5" fill="{col}">{esc(tag)} · {esc(rng)}</text>'
            f'<text x="{x + 18}" y="{cy + 62}" class="sg" font-size="{fit(title, 20, 220, .56)}" fill="#ffffff">{esc(title)}</text>'
            f'<line x1="{x + 18}" y1="{cy + 78}" x2="{x + card_w - 18}" y2="{cy + 78}" stroke="#ffffff" stroke-opacity=".1"/>'
        )
        for bi, btxt in enumerate(bullets):
            by = cy + 108 + bi * 30
            parts.append(
                f'<circle cx="{x + 24}" cy="{by - 5}" r="3.2" fill="{col}" fill-opacity=".85"/>'
                f'<text x="{x + 36}" y="{by}" class="in" font-size="15" fill="#c9cde6">{esc(btxt)}</text>'
            )

    return panel(W, H, "~/learning-tracks", "".join(parts), "Four structured AI and machine learning learning tracks from 0001 to 1000", ACCENT)


def build_quickstart_terminal():
    W, H = 1200, 250
    cmds = [
        ("1", "git clone https://github.com/HarshChoudhary2003/1000-AI-projects.git", "clone repository", CYAN),
        ("2", "python -m venv venv && .\\venv\\Scripts\\activate", "isolate python runtime", VIOLET),
        ("3", "pip install -r requirements.txt && python main.py", "run any of 1,000 modules", ORANGE),
        ("4", "streamlit run app.py", "launch live interactive UI studio", ACCENT),
    ]
    parts = [
        blob(980, 120, 150, ACCENT, -40, 20, 11),
        '<rect width="1200" height="44" fill="#ffffff" fill-opacity=".04"/>',
        '<line x1="0" y1="44" x2="1200" y2="44" stroke="#ffffff" stroke-opacity=".1"/>',
        '<circle cx="32" cy="22" r="5.5" fill="#ff5f56"/><circle cx="52" cy="22" r="5.5" fill="#ffbd2e"/><circle cx="72" cy="22" r="5.5" fill="#27c93f"/>',
        f'<text x="96" y="27" {MONO} font-size="13.5" fill="#9aa0c4">~/quickstart — run in under 60 seconds</text>',
        f'<rect x="1034" y="10" width="136" height="24" rx="12" fill="{EMERALD}" fill-opacity=".15" stroke="{EMERALD}" stroke-opacity=".5"/>',
        f'<text x="1102" y="26" text-anchor="middle" {MONO} font-size="11.5" fill="{EMERALD}">READY TO LAUNCH</text>',
    ]
    for idx, (step, cmd, comment, col) in enumerate(cmds):
        y = 84 + idx * 42
        parts.append(
            f'<rect x="34" y="{y - 19}" width="26" height="24" rx="6" fill="{col}" fill-opacity=".16" stroke="{col}" stroke-opacity=".5"/>'
            f'<text x="47" y="{y - 2}" text-anchor="middle" {MONO} font-size="12.5" fill="{col}">{step}</text>'
            f'<text x="74" y="{y}" {MONO} font-size="16" fill="{ACCENT}">$</text>'
            f'<text x="94" y="{y}" {MONO} font-size="15.5" fill="#ffffff">{esc(cmd)}</text>'
            f'<text x="1162" y="{y}" text-anchor="end" {MONO} font-size="13" fill="#7d84ab"># {esc(comment)}</text>'
        )
    # Blinking cursor after last command
    parts.append(
        f'<rect x="312" y="194" width="10" height="20" fill="{ACCENT}">'
        f'<animate attributeName="opacity" values="1;0;1" dur="1s" repeatCount="indefinite"/></rect>'
    )
    return panel(W, H, "", "".join(parts), "Quickstart terminal workflow for cloning and launching projects", ACCENT)


def build_tech_stack():
    W, H = 1200, 152
    pills = [
        ("Python 3.10+", "#3776ab"),
        ("Scikit-Learn", "#f7931e"),
        ("PyTorch", "#ee4c2c"),
        ("NumPy & Pandas", "#4dabcf"),
        ("Jupyter & Colab", "#f37626"),
        ("Streamlit", "#ff4b4b"),
        ("Three.js WebGL", "#ffffff"),
        ("Plotly", "#636efa"),
        ("OpenCV", "#5c3ee8"),
        ("LangChain & Agents", EMERALD),
        ("Vercel Showcase", ACCENT),
    ]
    body = [f'<text x="{W - 34}" y="42" class="in" font-size="14.5" fill="#9aa0c4" text-anchor="end">core runtime &amp; visualization stack</text>']
    rows = [pills[:6], pills[6:]]
    for r_idx, row in enumerate(rows):
        total_w = sum(round(len(n) * 9.2 + 44) for n, _ in row) + (len(row) - 1) * 14
        rx = (W - total_w) / 2
        ry = 64 + r_idx * 40
        for c_idx, (name, col) in enumerate(row):
            pw = round(len(name) * 9.2 + 44)
            body.append(
                f'<rect x="{rx:.1f}" y="{ry}" width="{pw}" height="31" rx="15.5" fill="#ffffff" fill-opacity=".06" stroke="#ffffff" stroke-opacity=".15"/>'
                f'<circle cx="{rx + 18:.1f}" cy="{ry + 15.5}" r="4.5" fill="{col}">'
                f'<animate attributeName="opacity" values=".5;1;.5" dur="2.6s" begin="{(r_idx * 6 + c_idx) * .2:.1f}s" repeatCount="indefinite"/></circle>'
                f'<text x="{rx + 30:.1f}" y="{ry + 20.5}" class="in" font-size="14" fill="#e8eaf6">{esc(name)}</text>'
            )
            rx += pw + 14

    return panel(W, H, "~/core-ecosystem", "".join(body), "Core Python, ML, WebGL, and Deployment Tech Stack", ACCENT)


def build_footer_wave():
    W, H = 1200, 165
    body = [
        blob(300, 130, 150, CYAN, 60, -20, 11),
        blob(920, 120, 150, VIOLET, -50, 20, 12),
        # Animated horizon sine wave paths
        '<path d="M 0 112 Q 300 72 600 112 T 1200 112 L 1200 165 L 0 165 Z" fill="#3de0ff" fill-opacity=".09">'
        '<animate attributeName="d" values="M 0 112 Q 300 72 600 112 T 1200 112 L 1200 165 L 0 165 Z;M 0 105 Q 300 142 600 105 T 1200 105 L 1200 165 L 0 165 Z;M 0 112 Q 300 72 600 112 T 1200 112 L 1200 165 L 0 165 Z" dur="6s" repeatCount="indefinite"/></path>',
        '<path d="M 0 124 Q 300 156 600 124 T 1200 124 L 1200 165 L 0 165 Z" fill="#d7ff3c" fill-opacity=".10">'
        '<animate attributeName="d" values="M 0 124 Q 300 156 600 124 T 1200 124 L 1200 165 L 0 165 Z;M 0 130 Q 300 92 600 130 T 1200 130 L 1200 165 L 0 165 Z;M 0 124 Q 300 156 600 124 T 1200 124 L 1200 165 L 0 165 Z" dur="5s" repeatCount="indefinite"/></path>',
        '<text x="600" y="64" text-anchor="middle" class="sg" font-size="28" fill="#ffffff">Crafted by Harsh Choudhary · 1,000 AI Projects</text>',
        f'<text x="600" y="96" text-anchor="middle" {MONO} font-size="14" fill="{ACCENT}">MIT LICENSE · OPEN SOURCE · STAR THIS REPO IF IT ACCELERATES YOUR AI JOURNEY</text>',
    ]
    return panel(W, H, "", "".join(body), "Crafted by Harsh Choudhary, 1,000 AI Projects MIT Open Source", ACCENT)


def build_showcase_banner(meta):
    W, H = 1200, 154
    body = [
        blob(950, 75, 160, CYAN, -40, 20, 10),
        f'<circle cx="48" cy="42" r="6" fill="{EMERALD}"><animate attributeName="r" values="5;8;5" dur="1.6s" repeatCount="indefinite"/></circle>',
        f'<text x="64" y="47" {MONO} font-size="14.5" fill="{EMERALD}">PRODUCTION VERCEL SHOWCASE · ONLINE</text>',
        '<text x="34" y="88" class="sg" font-size="31" fill="#ffffff">Explore All 1,000 Projects in Zero Latency</text>',
        f'<text x="34" y="118" class="in" font-size="16" fill="#aeb5d6">Instant search, {meta["total_categories"]}-domain filter matrix, and 1-click Colab, Streamlit &amp; Three.js launchers.</text>',
        f'<rect x="896" y="49" width="268" height="56" rx="28" fill="{CYAN}"/>',
        '<text x="1030" y="83" text-anchor="middle" class="sg" font-size="18" fill="#060a16">Launch Live Showcase -&gt;</text>',
        f'<rect y="{H - 3}" width="320" height="3" fill="{CYAN}" opacity=".85"><animate attributeName="x" values="-320;{W}" dur="4.2s" repeatCount="indefinite"/></rect>',
    ]
    return panel(W, H, "", "".join(body), "Launch 1000 AI Projects Live Showcase on Vercel", CYAN)


def build_repo_comparison():
    W, H = 1200, 195
    cards = [
        ("01 // EXECUTION READY", "Zero Fragmentation", "Every folder ships isolated main.py, requirements.txt & synthetic or public data fallback.", ACCENT),
        ("02 // LIVE TELEMETRY", "Web & 3D Studios", "26 Streamlit dashboards and 12 standalone Three.js / WebGL interfaces for parameter intuition.", CYAN),
        ("03 // PRODUCTION PATH", "4 Upgrade Tiers", "Every README defines baseline benchmarks, metrics, and 4 architectural production upgrades.", VIOLET),
    ]
    parts = [
        blob(600, 95, 170, VIOLET, 40, -25, 12),
        f'<text x="{W - 34}" y="42" class="in" font-size="14.5" fill="#9aa0c4" text-anchor="end">structured engineering standards</text>',
    ]
    xs = [34, 420, 806]
    cw, ch, cy = 360, 114, 58
    for idx, (tag, title, desc, col) in enumerate(cards):
        x = xs[idx]
        lines = textwrap.wrap(desc, 41)[:2]
        desc_svg = "".join(
            f'<text x="{x + 18}" y="{cy + 74 + li * 20}" class="in" font-size="13.5" fill="#aeb4d2">{esc(t)}</text>'
            for li, t in enumerate(lines)
        )
        parts.append(
            f'<rect x="{x}" y="{cy}" width="{cw}" height="{ch}" rx="14" fill="#ffffff" fill-opacity=".05" stroke="{col}" stroke-opacity=".42"/>'
            f'<rect x="{x}" y="{cy}" width="{cw}" height="3.5" rx="2" fill="{col}" fill-opacity=".85"/>'
            f'<text x="{x + 18}" y="{cy + 26}" {MONO} font-size="12" fill="{col}">{esc(tag)}</text>'
            f'<text x="{x + 18}" y="{cy + 52}" class="sg" font-size="18.5" fill="#ffffff">{esc(title)}</text>'
            f"{desc_svg}"
        )
    return panel(W, H, "~/engineering-standards", "".join(parts), "Engineering standards: execution ready, live telemetry, production paths", VIOLET)


def main():
    if not PROJECTS_JSON.exists():
        raise SystemExit(f"Missing {PROJECTS_JSON}")
    data = json.loads(PROJECTS_JSON.read_text(encoding="utf-8"))
    meta = data["metadata"]

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "hero.svg": build_hero(meta),
        "about-hub.svg": build_about(meta),
        "link-showcase.svg": build_link_button("showcase", "Live Web Hub", "Vercel Showcase", CYAN),
        "link-studios.svg": build_link_button("studios", "Interactive Labs", f"{meta['total_streamlit_apps']} Live Studios", ACCENT),
        "link-curriculum.svg": build_link_button("curriculum", "Full Catalog", f"{meta['total_categories']} AI Domains", VIOLET),
        "link-quickstart.svg": build_link_button("quickstart", "Run Locally", "Clone & Setup", ORANGE),
        "header-atlas.svg": build_header("~/ecosystem-atlas", "interactive 3D domain skyline, 1,000-tile reef & runtime stack", "VISUAL ATLAS", CYAN),
        "showcase-banner.svg": build_showcase_banner(meta),
        "domain-city-3d.svg": build_domain_city_3d(data),
        "ai-aquarium.svg": build_ai_aquarium(data),
        "tech-stack.svg": build_tech_stack(),
        "header-architecture.svg": build_header("~/engineering-architecture", "production-minded modular design across 1,000 standalone folders", "5 CORE FILES", VIOLET),
        "architecture-blueprint.svg": build_architecture_blueprint(),
        "repo-comparison.svg": build_repo_comparison(),
        "header-curriculum.svg": build_header("~/curriculum-matrix", "25 symmetric domains partitioned into 4 structured mastery tracks", "25 DOMAINS", ORANGE),
        "header-quickstart.svg": build_header("~/quickstart", "clone repository, isolate python venv & run scripts or studios", "60S SETUP", EMERALD),
        "header-studios.svg": build_header("~/flagship-studios", "hardware-accelerated Three.js WebGL & Streamlit telemetry labs", f"{meta['total_streamlit_apps']} LIVE LABS", ACCENT),
        "studio-1.svg": build_studio_card(
            "0015 // 3D Cross-Validation",
            "Three.js WebGL fold slices, PCA feature clouds, and Stratified K-Fold accuracy podiums.",
            "Three.js + Streamlit",
            CYAN,
            "open studio",
            ACCENT,
            "3d_cv",
        ),
        "studio-2.svg": build_studio_card(
            "0017 // Bayesian GP Tuning",
            "Matern v=2.5 Gaussian Process surrogate with +-1.96 sigma uncertainty bands and EI/UCB curves.",
            "Gaussian Process + Plotly",
            ACCENT,
            "open studio",
            CYAN,
            "gp",
        ),
        "studio-3.svg": build_studio_card(
            "0020 // ROC Curve & 3D Manifold",
            "Multi-model AUC-ROC comparison, Youden J optimal thresholds, and 3D ROC-threshold manifolds.",
            "ROC-AUC + 3D Surface",
            EMERALD,
            "open studio",
            EMERALD,
            "roc",
        ),
        "studio-4.svg": build_studio_card(
            "0023 // Scaling & Outlier Lab",
            "Live Standard, MinMax, Robust, Power, and Quantile scalers under extreme outlier stress.",
            "6 Scalers + Wine Bench",
            ORANGE,
            "open lab",
            ORANGE,
            "scaling",
        ),
        "studio-5.svg": build_studio_card(
            "0041 // Digit Vision Canvas",
            "Interactive HTML5 draw pad with live 8x8 pixel Gini saliency maps and noise robustness tests.",
            "Scikit-Learn + HTML5",
            VIOLET,
            "open canvas",
            VIOLET,
            "digit",
        ),
        "studio-6.svg": build_studio_card(
            "0042 // Movie Sentiment XAI",
            "Explainable AI inline token attribution heatmap, N-gram waterfall, and multi-model NLP bench.",
            "NLP + XAI Attribution",
            PINK,
            "open studio",
            PINK,
            "nlp",
        ),
        "header-tracks.svg": build_header("~/learning-tracks", "progressive pathway from foundation ML to autonomous agents", "4 TRACKS", CYAN),
        "learning-tracks.svg": build_learning_tracks(),
        "quickstart-terminal.svg": build_quickstart_terminal(),
        "header-directory.svg": build_header("~/complete-directory", f"{meta['total_projects']:,} standalone projects indexed across {meta['total_categories']} domains", "1,000 INDEXED", VIOLET),
        "footer-wave.svg": build_footer_wave(),
    }

    for fname, content in outputs.items():
        (ASSETS_DIR / fname).write_text(content, encoding="utf-8")

    print(f"Generated {len(outputs)} SVG panels in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
