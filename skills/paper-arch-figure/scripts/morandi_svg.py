#!/usr/bin/env python3
r"""
morandi_svg.py — Reusable 3-Tier Borderless Morandi SVG & Chrome-PDF Export Toolkit.

Implements the publication-grade research figure design system:
  - 100% borderless cards (`stroke="none"`) separated strictly by 3-tier luminance
    contrast and gentle `feDropShadow` elevation (`sh-zone`, `sh-card`, `sh-leaf`, `sh-slice`).
  - Curated Morandi Palette (Tier-1 Macro Zones, Tier-2 Pure White Cards, Tier-3 Leaf Blocks).
  - Strictly orthogonal (`0° / 90° / 180° / 270°`) Manhattan routing with 3 semantic wire types:
      * forward  : solid charcoal `#3D444E`, stroke-width 1.55
      * stopgrad : dashed slate `#58606A`, stroke-dasharray `4.5 3` (for `sg[·]`)
      * loss     : dashed muted crimson `#9A525C`, stroke-dasharray `4.5 3`
  - Vector `<path>` circumflex hat (`\hat{X}`) rendering so math hats never drift across OS fonts.
  - Borderless skewed 3D stacked feature-map / tensor slices (`clipPath` rx=3.2 + `skewY(-13) scale(0.68,1.0)`).
  - Base64 real-data thumbnail embedding helper (for real tensor / depth / gradient / heatmap inputs).
  - Deterministic export pipeline:
      SVG -> Fixed `@page` HTML -> Headless Chrome True-Vector PDF -> `pdftoppm -r 220` PNG preview.
"""

from __future__ import annotations

import base64
import html
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ==============================================================================
# 1. Curated 3-Tier Morandi Palette (Exact Hex Specification)
# ==============================================================================

# Tier 1: Outer Macro Zones (Low-saturation pale Morandi backgrounds, NO borders)
TIER1_ZONES: Dict[str, Dict[str, str]] = {
    "warm_gray":  {"fill": "#ECEBE8", "title": "#262B31"},
    "mist_blue":  {"fill": "#E6ECF1", "title": "#2F4A62"},
    "sage":       {"fill": "#E8EFEA", "title": "#2D4D3B"},
    "oatmeal":    {"fill": "#F3ECE3", "title": "#5C3C28"},
    "lilac":      {"fill": "#EDE9F1", "title": "#49375C"},
    "dusty_rose": {"fill": "#F2E9EB", "title": "#9A525C"},
}

# Tier 2: Mid-level Sub-module Cards (Pure White inside Tier-1 zones for crisp figure-ground contrast)
TIER2_CARD_FILL = "#FFFFFF"

# Tier 3: Innermost Functional Leaf Nodes (Readable Morandi fills, NO borders, harmonized deep titles)
TIER3_LEAVES: Dict[str, Dict[str, str]] = {
    "mist_blue":      {"fill": "#C3D2DF", "title": "#2F4A62", "sub": "#424A54"},
    "mist_blue_soft": {"fill": "#D2DEE8", "title": "#2F4A62", "sub": "#424A54"},
    "slate_teal":     {"fill": "#BAD1CC", "title": "#2D4D3B", "sub": "#424A54"},
    "terracotta":     {"fill": "#E6CCB7", "title": "#5C3C28", "sub": "#424A54"},
    "butter_cream":   {"fill": "#E8DAB6", "title": "#5C3C28", "sub": "#424A54"},
    "sage_leaf":      {"fill": "#C2D5C6", "title": "#2D4D3B", "sub": "#424A54"},
    "muted_lilac":    {"fill": "#D3C7DC", "title": "#49375C", "sub": "#424A54"},
    "deep_lilac":     {"fill": "#C5B7D2", "title": "#49375C", "sub": "#424A54"},
    "dusty_pink":     {"fill": "#E4C4C9", "title": "#9A525C", "sub": "#424A54"},
    "warm_stone":     {"fill": "#DCD9D2", "title": "#262B31", "sub": "#424A54"},
    "white_op":       {"fill": "#FFFFFF", "title": "#262B31", "sub": "#58606A"},
}

# Semantic Role -> Tier-3 Morandi Swatch Mapping
ROLE_TO_SWATCH: Dict[str, str] = {
    "io":         "warm_stone",
    "embed":      "mist_blue_soft",
    "backbone":   "mist_blue",
    "linear":     "mist_blue_soft",
    "norm":       "butter_cream",
    "attention":  "muted_lilac",
    "ssm":        "slate_teal",
    "conv":       "terracotta",
    "activation": "dusty_pink",
    "memory":     "sage_leaf",
    "loss":       "dusty_pink",
    "op":         "white_op",
    "neutral":    "warm_stone",
}

TEXT_PRIMARY = "#262B31"
TEXT_SECONDARY = "#424A54"
TEXT_MUTED = "#58606A"

WIRE_STYLES: Dict[str, Dict[str, str]] = {
    "forward":  {"stroke": "#3D444E", "width": "1.55", "dash": "",       "marker": "arrow-fwd"},
    "solid":    {"stroke": "#3D444E", "width": "1.55", "dash": "",       "marker": "arrow-fwd"},
    "stopgrad": {"stroke": "#58606A", "width": "1.40", "dash": "4.5 3",  "marker": "arrow-sg"},
    "dashed":   {"stroke": "#58606A", "width": "1.40", "dash": "4.5 3",  "marker": "arrow-sg"},
    "loss":     {"stroke": "#9A525C", "width": "1.45", "dash": "4.5 3",  "marker": "arrow-loss"},
}

FONT_SERIF = "'Liberation Serif', Georgia, 'Times New Roman', serif"
FONT_SANS = "'Liberation Sans', Arial, 'Helvetica Neue', sans-serif"

# ==============================================================================
# 2. Shared SVG Defs (Soft Elevation Shadows & Crisp Semantic Arrowheads)
# ==============================================================================

def build_svg_defs() -> str:
    return """  <defs>
    <!-- Tier-1 Macro Zone soft shadow -->
    <filter id="sh-zone" x="-4%" y="-4%" width="108%" height="110%">
      <feDropShadow dx="0" dy="2.2" stdDeviation="3.4" flood-color="#262B31" flood-opacity="0.065"/>
    </filter>
    <!-- Tier-2 Pure White Sub-module Card light shadow -->
    <filter id="sh-card" x="-6%" y="-6%" width="112%" height="116%">
      <feDropShadow dx="0" dy="1.4" stdDeviation="2.4" flood-color="#262B31" flood-opacity="0.075"/>
    </filter>
    <!-- Tier-3 Leaf Node subtle lift -->
    <filter id="sh-leaf" x="-6%" y="-6%" width="112%" height="118%">
      <feDropShadow dx="0" dy="0.9" stdDeviation="1.4" flood-color="#262B31" flood-opacity="0.06"/>
    </filter>
    <!-- 3D Feature-map Slice bare drop shadow (NO white border!) -->
    <filter id="sh-slice" x="-14%" y="-14%" width="132%" height="132%">
      <feDropShadow dx="1.2" dy="1.6" stdDeviation="1.8" flood-color="#262B31" flood-opacity="0.16"/>
    </filter>

    <!-- Semantic Arrowheads -->
    <marker id="arrow-fwd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M 1.2 1.8 L 8.8 5 L 1.2 8.2 z" fill="#3D444E"/>
    </marker>
    <marker id="arrow-sg" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">
      <path d="M 1.2 1.8 L 8.8 5 L 1.2 8.2 z" fill="#58606A"/>
    </marker>
    <marker id="arrow-loss" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">
      <path d="M 1.2 1.8 L 8.8 5 L 1.2 8.2 z" fill="#9A525C"/>
    </marker>
  </defs>"""


# ==============================================================================
# 3. Rich Math Typography & Vector Circumflex Hat Rendering
# ==============================================================================

MATHCAL_MAP = {
    "A": "𝒜", "B": "ℬ", "C": "𝒞", "D": "𝒟", "E": "ℰ", "F": "ℱ", "G": "𝒢",
    "H": "ℋ", "I": "ℐ", "L": "ℒ", "M": "ℳ", "N": "𝒩", "O": "𝒪", "P": "𝒫",
    "R": "ℛ", "S": "𝒮", "T": "𝒯", "U": "𝒰", "V": "𝒱", "W": "𝒲", "X": "𝒳",
    "Y": "𝒴", "Z": "𝒵",
}

LATEX_SYMBOLS = {
    r"\mathbb{R}": "ℝ", r"\mathbb{Z}": "ℤ", r"\mathbb{N}": "ℕ", r"\mathbb{C}": "ℂ",
    r"\implies": "⇒", r"\iff": "⇔", r"\in": "∈", r"\notin": "∉",
    r"\times": "×", r"\cdot": "·", r"\cdots": "⋯", r"\dots": "…", r"\ldots": "…",
    r"\odot": "⊙", r"\oplus": "⊕", r"\otimes": "⊗", r"\ominus": "⊖",
    r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←", r"\mapsto": "↦",
    r"\Rightarrow": "⇒", r"\approx": "≈", r"\equiv": "≡", r"\neq": "≠",
    r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥",
    r"\pm": "±", r"\infty": "∞", r"\sum": "∑", r"\prod": "∏",
    r"\sqrt": "√", r"\partial": "∂", r"\nabla": "∇", r"\ell": "ℓ",
    r"\cos": "cos", r"\sin": "sin", r"\exp": "exp", r"\log": "log",
    r"\max": "max", r"\min": "min", r"\top": "⊤",
    r"\;": " ", r"\,": " ", r"\:": " ", r"\!": "", r"\quad": "  ",
    r"\Delta": "Δ", r"\Lambda": "Λ", r"\Theta": "Θ", r"\Sigma": "Σ",
    r"\Phi": "Φ", r"\Psi": "Ψ", r"\Omega": "Ω", r"\Gamma": "Γ",
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\epsilon": "ε", r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η",
    r"\theta": "θ", r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ",
    r"\nu": "ν", r"\xi": "ξ", r"\pi": "π", r"\rho": "ρ",
    r"\sigma": "σ", r"\tau": "τ", r"\phi": "φ", r"\varphi": "φ",
    r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
}


def _find_matching_brace(s: str, open_pos: int) -> int:
    depth = 0
    for idx in range(open_pos, len(s)):
        if s[idx] == "{":
            depth += 1
        elif s[idx] == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _preprocess_latex(raw: str) -> str:
    s = raw.strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1]
    s = s.replace("$", "")
    s = re.sub(r"\\mathcal\{([A-Z])\}", lambda m: MATHCAL_MAP.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\(?:overline|bar)\{([^{}]+)\}", lambda m: "".join(ch + "\u0305" for ch in m.group(1)), s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", lambda m: m.group(1) + "\u0303", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", lambda m: "√(" + m.group(1) + ")" if len(m.group(1)) > 2 else "√" + m.group(1), s)
    s = re.sub(r"\\(?:text|mathrm|mathsf|operatorname)\{([^{}]+)\}", lambda m: m.group(1), s)
    for macro in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
        s = s.replace(macro, LATEX_SYMBOLS[macro])
    return s


def parse_rich_segments(raw: str) -> List[Tuple[str, str]]:
    """
    Tokenize math/text into (mode, content) where mode in {'normal', 'bold', 'sub', 'sup', 'hat'}.
    `hat` tokens are rendered with crisp hand-drawn SVG `<path>` chevron accents (no OS font drift).
    """
    s = _preprocess_latex(raw)
    segments: List[Tuple[str, str]] = []
    i = 0
    n = len(s)
    buf: List[str] = []

    def flush_buf():
        if buf:
            segments.append(("normal", "".join(buf)))
            buf.clear()

    while i < n:
        if s.startswith(r"\hat{", i):
            b_open = s.find("{", i)
            b_close = _find_matching_brace(s, b_open)
            if b_close != -1:
                flush_buf()
                segments.append(("hat", s[b_open + 1 : b_close]))
                i = b_close + 1
                continue
        if s.startswith(r"\mathbf{", i) or s.startswith(r"\boldsymbol{", i):
            b_open = s.find("{", i)
            b_close = _find_matching_brace(s, b_open) if b_open != -1 else -1
            if b_close != -1:
                flush_buf()
                for sub_mode, sub_txt in parse_rich_segments(s[b_open + 1 : b_close]):
                    segments.append(("bold" if sub_mode == "normal" else sub_mode, sub_txt))
                i = b_close + 1
                continue
        if s[i] in ("_", "^") and i + 1 < n:
            op = "sub" if s[i] == "_" else "sup"
            if s[i + 1] == "{":
                close = _find_matching_brace(s, i + 1)
                if close != -1:
                    flush_buf()
                    segments.append((op, s[i + 2 : close]))
                    i = close + 1
                    continue
            elif (s[i + 1].isalnum() or s[i + 1] in ("+", "-", "*", "ℓ")) and (
                i + 2 >= n or not (s[i + 2].isalnum() or s[i + 2] == "_")
            ):
                flush_buf()
                segments.append((op, s[i + 1]))
                i += 2
                continue
        buf.append(s[i])
        i += 1

    flush_buf()
    return segments


def _segment_width(mode: str, content: str, font_size: float) -> float:
    scale = 0.74 if mode in ("sub", "sup") else (1.05 if mode == "bold" else 1.0)
    total = 0.0
    for ch in content:
        cp = ord(ch)
        if 0x0300 <= cp <= 0x036F:
            continue
        if cp > 0x2E80:
            w = 1.02 * font_size
        elif ch.isupper():
            w = 0.67 * font_size
        elif ch in "mwMWℝℤ⊕⊗⊙⇒⇔ΦΨΩ":
            w = 0.79 * font_size
        elif ch in "il.,:;|!()[]{} ":
            w = 0.34 * font_size
        else:
            w = 0.55 * font_size
        total += w * scale
    return total


def estimate_text_width(raw: str, font_size: float) -> float:
    return sum(_segment_width(m, c, font_size) for m, c in parse_rich_segments(raw))


def render_rich_text(
    raw: str,
    x: float,
    y: float,
    font_size: float,
    fill: str,
    font_weight: str = "700",
    font_family: str = "sans",
    anchor: str = "middle",
    font_style: str = "normal",
) -> str:
    r"""
    Render text with exact `<tspan>` sub/sup baselines AND vector SVG `<path>` circumflex
    hats (`\hat{H}`, `\hat{\Phi}`) that stay pixel-accurate across Linux/macOS/Windows Chrome.
    """
    segments = parse_rich_segments(raw)
    fam = FONT_SERIF if font_family == "serif" else FONT_SANS
    style_attr = f' font-style="{font_style}"' if font_style != "normal" else ""

    total_w = sum(_segment_width(m, c, font_size) for m, c in segments)
    start_x = x if anchor == "start" else (x - total_w if anchor == "end" else x - total_w / 2.0)

    tspans: List[str] = []
    hat_paths: List[str] = []
    current_dy = 0.0
    cursor_x = start_x

    for mode, content in segments:
        seg_w = _segment_width(mode, content, font_size)
        esc = html.escape(content)
        if mode in ("sub", "sup"):
            target_shift = round(0.28 * font_size, 2) if mode == "sub" else round(-0.34 * font_size, 2)
            delta = round(target_shift - current_dy, 2)
            current_dy = target_shift
            sub_fs = round(font_size * 0.74, 2)
            dy_attr = f' dy="{delta}"' if abs(delta) > 0.01 else ""
            tspans.append(f'<tspan font-size="{sub_fs}" font-style="normal"{dy_attr}>{esc}</tspan>')
        elif mode == "bold":
            delta = round(0.0 - current_dy, 2)
            current_dy = 0.0
            dy_attr = f' dy="{delta}"' if abs(delta) > 0.01 else ""
            tspans.append(f'<tspan font-weight="700" font-style="normal"{dy_attr}>{esc}</tspan>')
        elif mode == "hat":
            delta = round(0.0 - current_dy, 2)
            current_dy = 0.0
            dy_attr = f' dy="{delta}"' if abs(delta) > 0.01 else ""
            tspans.append(f"<tspan{dy_attr}>{esc}</tspan>")
            # Hand-drawn SVG vector chevron hat directly centered above this symbol
            hx = cursor_x + seg_w * 0.5
            hy = y - font_size * 0.56
            hw = max(3.2, min(5.4, seg_w * 0.44))
            hh = max(2.2, font_size * 0.22)
            hat_paths.append(
                f'<path d="M {hx - hw:.1f} {hy + hh:.1f} L {hx:.1f} {hy:.1f} L {hx + hw:.1f} {hy + hh:.1f}" '
                f'fill="none" stroke="{fill}" stroke-width="{max(0.95, font_size * 0.095):.2f}" '
                f'stroke-linecap="round" stroke-linejoin="round"/>'
            )
        else:
            delta = round(0.0 - current_dy, 2)
            current_dy = 0.0
            dy_attr = f' dy="{delta}"' if abs(delta) > 0.01 else ""
            tspans.append(f"<tspan{dy_attr}>{esc}</tspan>")
        cursor_x += seg_w

    text_el = (
        f'<text xml:space="preserve" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" dominant-baseline="central" '
        f'fill="{fill}" font-size="{font_size}" font-weight="{font_weight}" '
        f'font-family="{fam}"{style_attr}>{"".join(tspans)}</text>'
    )
    if hat_paths:
        return f"<g>{text_el}{''.join(hat_paths)}</g>"
    return text_el


# ==============================================================================
# 4. Borderless 3D Stacked Tensor / Feature-Map Slices & Base64 Image Helpers
# ==============================================================================

def render_tensor_slices(
    cx: float,
    cy: float,
    count: int = 4,
    slice_w: float = 34.0,
    slice_h: float = 34.0,
    colors: Optional[Sequence[str]] = None,
    clip_prefix: str = "sl",
    image_href: Optional[str] = None,
) -> str:
    """
    Draw bare 3D stacked feature-map / tensor slices with:
      - `<clipPath>` rounded corners (`rx="3.2"`)
      - `skewY(-13) scale(0.68, 1.0)` isometric tilt
      - Soft bare drop shadow `url(#sh-slice)`
      - ZERO white rectangular frame borders!
    """
    default_cols = ["#D2DEE8", "#C3D2DF", "#BAD1CC", "#C2D5C6", "#D3C7DC"]
    cols = list(colors) if colors else default_cols
    step_x = 7.5
    step_y = -2.2
    total_span_x = (count - 1) * step_x + slice_w * 0.68
    origin_x = cx - total_span_x / 2.0
    origin_y = cy - slice_h / 2.0 + 3.0

    parts: List[str] = ["<g>"]
    for i in range(count):
        sx = origin_x + i * step_x
        sy = origin_y + i * step_y
        cid = f"{clip_prefix}_{i}"
        fill = cols[i % len(cols)]
        parts.append(
            f'  <clipPath id="{cid}"><rect x="0" y="0" width="{slice_w:.1f}" height="{slice_h:.1f}" rx="3.2"/></clipPath>'
        )
        parts.append(
            f'  <g transform="translate({sx:.1f}, {sy:.1f}) skewY(-13) scale(0.68, 1.0)" filter="url(#sh-slice)">'
        )
        if image_href:
            parts.append(
                f'    <image href="{image_href}" x="0" y="0" width="{slice_w:.1f}" height="{slice_h:.1f}" '
                f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>'
            )
        else:
            # Soft internal heatmap/grid texture with NO white frame border
            parts.append(
                f'    <rect x="0" y="0" width="{slice_w:.1f}" height="{slice_h:.1f}" rx="3.2" fill="{fill}" stroke="none"/>'
            )
            # Subtle translucent feature activations inside the bare slice
            parts.append(
                f'    <rect x="4" y="5" width="{slice_w * 0.36:.1f}" height="{slice_h * 0.34:.1f}" rx="1.6" '
                f'fill="#FFFFFF" fill-opacity="0.24" clip-path="url(#{cid})"/>'
            )
            parts.append(
                f'    <rect x="{slice_w * 0.48:.1f}" y="{slice_h * 0.48:.1f}" width="{slice_w * 0.38:.1f}" height="{slice_h * 0.36:.1f}" rx="1.6" '
                f'fill="#262B31" fill-opacity="0.09" clip-path="url(#{cid})"/>'
            )
        parts.append("  </g>")
    parts.append("</g>")
    return "\n".join(parts)


def encode_image_base64(img_path: Path) -> str:
    """Encode a real computed PNG/JPEG thumbnail as an inline SVG data URI."""
    suffix = img_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


# ==============================================================================
# 5. Strictly Orthogonal Polyline Fillet Helper
# ==============================================================================

def fillet_orthogonal_path(points: List[Tuple[float, float]], radius: float = 6.0) -> str:
    """Convert strictly orthogonal waypoints into a crisp SVG path with small rounded corners."""
    pts: List[Tuple[float, float]] = []
    for p in points:
        if not pts or math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) > 0.5:
            pts.append(p)
    if len(pts) < 2:
        return ""
    if len(pts) == 2:
        return f"M {pts[0][0]:.1f} {pts[0][1]:.1f} L {pts[1][0]:.1f} {pts[1][1]:.1f}"

    cmds = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
        if abs(dx1 * dy2 - dy1 * dx2) < 1e-3 or l1 < 2.0 or l2 < 2.0:
            cmds.append(f"L {p1[0]:.1f} {p1[1]:.1f}")
            continue
        r = min(radius, l1 * 0.42, l2 * 0.42)
        c1 = (p1[0] - (dx1 / l1) * r, p1[1] - (dy1 / l1) * r)
        c2 = (p1[0] + (dx2 / l2) * r, p1[1] + (dy2 / l2) * r)
        cmds.append(f"L {c1[0]:.1f} {c1[1]:.1f}")
        cmds.append(f"Q {p1[0]:.1f} {p1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f}")
    cmds.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")
    return " ".join(cmds)


# ==============================================================================
# 6. Compact Semantic Legend Strip (Top-Left Header)
# ==============================================================================

def render_compact_legend(x: float, y: float, items: Sequence[Dict[str, str]]) -> Tuple[str, float]:
    """
    Render a clean, borderless compact legend pill strip in the top-left corner.
    Supported item types: 'op', 'state', 'wire'.
    Returns (svg_snippet, total_width).
    """
    if not items:
        return "", 0.0

    cursor_x = x + 10.0
    cy = y + 13.0
    inner_parts: List[str] = []

    for idx, it in enumerate(items):
        if idx > 0:
            inner_parts.append(
                f'  <line x1="{cursor_x - 6.0:.1f}" y1="{cy - 6.0:.1f}" x2="{cursor_x - 6.0:.1f}" y2="{cy + 6.0:.1f}" '
                f'stroke="#DCD9D2" stroke-width="1.0"/>'
            )
        kind = it.get("type", "op")
        sym = it.get("symbol", "")
        text = it.get("label", "")

        if kind == "op":
            inner_parts.append(
                f'  <circle cx="{cursor_x + 7.5:.1f}" cy="{cy:.1f}" r="7.5" fill="#FFFFFF" stroke="none" filter="url(#sh-leaf)"/>'
            )
            inner_parts.append("  " + render_rich_text(sym, cursor_x + 7.5, cy, 10.0, TEXT_PRIMARY, font_weight="700"))
            cursor_x += 19.5
        elif kind == "state":
            # Crisp vector snowflake (frozen) or flame (trainable) icon
            if sym == "frozen":
                # Clean muted blue-gray vector snowflake
                cx0 = cursor_x + 7.0
                inner_parts.append(
                    f'  <g stroke="#2F4A62" stroke-width="1.25" stroke-linecap="round">'
                    f'<line x1="{cx0:.1f}" y1="{cy - 5.5:.1f}" x2="{cx0:.1f}" y2="{cy + 5.5:.1f}"/>'
                    f'<line x1="{cx0 - 4.8:.1f}" y1="{cy - 2.8:.1f}" x2="{cx0 + 4.8:.1f}" y2="{cy + 2.8:.1f}"/>'
                    f'<line x1="{cx0 - 4.8:.1f}" y1="{cy + 2.8:.1f}" x2="{cx0 + 4.8:.1f}" y2="{cy - 2.8:.1f}"/>'
                    f'</g>'
                )
            elif sym == "trainable":
                # Clean muted terracotta-crimson vector flame
                cx0 = cursor_x + 7.0
                inner_parts.append(
                    f'  <path d="M {cx0:.1f} {cy - 6.0:.1f} C {cx0 + 4.2:.1f} {cy - 1.2:.1f}, {cx0 + 4.4:.1f} {cy + 4.8:.1f}, {cx0:.1f} {cy + 5.6:.1f} '
                    f'C {cx0 - 4.4:.1f} {cy + 4.8:.1f}, {cx0 - 4.2:.1f} {cy - 1.2:.1f}, {cx0:.1f} {cy - 6.0:.1f} Z" '
                    f'fill="#E6CCB7" stroke="#9A525C" stroke-width="1.1"/>'
                )
            else:
                inner_parts.append("  " + render_rich_text(sym, cursor_x + 7.0, cy, 10.5, TEXT_PRIMARY, font_weight="700"))
            cursor_x += 18.0
        elif kind == "wire":
            ws = WIRE_STYLES.get(sym, WIRE_STYLES["forward"])
            dash_attr = f' stroke-dasharray="{ws["dash"]}"' if ws["dash"] else ""
            inner_parts.append(
                f'  <line x1="{cursor_x:.1f}" y1="{cy:.1f}" x2="{cursor_x + 22.0:.1f}" y2="{cy:.1f}" '
                f'stroke="{ws["stroke"]}" stroke-width="{ws["width"]}"{dash_attr} marker-end="url(#{ws["marker"]})"/>'
            )
            cursor_x += 27.0

        tw = estimate_text_width(text, 9.8)
        inner_parts.append("  " + render_rich_text(text, cursor_x, cy, 9.8, TEXT_SECONDARY, font_weight="600", anchor="start"))
        cursor_x += tw + 16.0

    total_w = (cursor_x - x) - 6.0
    bg = (
        f'<g>\n'
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{total_w:.1f}" height="26.0" rx="8" '
        f'fill="#ECEBE8" stroke="none" filter="url(#sh-leaf)"/>\n'
        + "\n".join(inner_parts)
        + "\n</g>"
    )
    return bg, total_w


# ==============================================================================
# 7. Gold-Standard Export Pipeline: SVG -> Fixed-@page HTML -> Chrome PDF -> pdftoppm PNG
# ==============================================================================

def wrap_svg_in_print_html(svg_content: str, width_px: float, height_px: float) -> str:
    """Wrap SVG in an exact-size print HTML document (`@page { size: W_in H_in; margin: 0; }`)."""
    w_in = width_px / 96.0
    h_in = height_px / 96.0
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    @page {{
      size: {w_in:.4f}in {h_in:.4f}in;
      margin: 0;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      width: {width_px:.1f}px;
      height: {height_px:.1f}px;
      overflow: hidden;
      background: #FFFFFF;
    }}
    svg {{
      display: block;
      width: {width_px:.1f}px;
      height: {height_px:.1f}px;
    }}
  </style>
</head>
<body>
{svg_content}
</body>
</html>
"""


def export_publication_artifacts(
    svg_content: str,
    width_px: float,
    height_px: float,
    svg_path: Path,
    pdf_path: Optional[Path] = None,
    png_path: Optional[Path] = None,
    dpi: int = 220,
    keep_html: bool = False,
) -> List[str]:
    """
    Gold-standard export pipeline:
      1. Save `.svg`
      2. Wrap in exact `@page` HTML -> Headless Chrome `--print-to-pdf-no-header` -> True Vector `.pdf`
      3. `pdftoppm -png -r <dpi> -singlefile` -> Crisp preview `.png` for visual self-check
    Falls back cleanly to `rsvg-convert` only if Chrome or `pdftoppm` is absent.
    """
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_content, encoding="utf-8")
    exported = [str(svg_path)]

    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    pdftoppm_bin = shutil.which("pdftoppm")
    rsvg_bin = shutil.which("rsvg-convert")

    if (pdf_path or png_path) and chrome_bin:
        html_doc = wrap_svg_in_print_html(svg_content, width_px, height_px)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_file = (svg_path.with_suffix(".html") if keep_html else Path(tmpdir) / "figure.html")
            html_file.write_text(html_doc, encoding="utf-8")

            actual_pdf = pdf_path if pdf_path else Path(tmpdir) / "figure.pdf"
            actual_pdf.parent.mkdir(parents=True, exist_ok=True)

            cmd = [
                chrome_bin,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--print-to-pdf-no-header",
                f"--print-to-pdf={actual_pdf.resolve()}",
                f"file://{html_file.resolve()}",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if pdf_path:
                exported.append(str(pdf_path))

            if png_path:
                png_path.parent.mkdir(parents=True, exist_ok=True)
                if pdftoppm_bin:
                    stem = png_path.with_suffix("")
                    subprocess.run(
                        [pdftoppm_bin, "-png", "-r", str(dpi), "-singlefile", str(actual_pdf), str(stem)],
                        check=True,
                    )
                    exported.append(str(png_path))
                elif rsvg_bin:
                    scale_z = max(1.0, dpi / 96.0)
                    subprocess.run(
                        [rsvg_bin, "-f", "png", "-z", f"{scale_z:.2f}", "-o", str(png_path), str(svg_path)],
                        check=True,
                    )
                    exported.append(str(png_path))
        return exported

    # Fallback when Chrome is unavailable
    if pdf_path and rsvg_bin:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([rsvg_bin, "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
        exported.append(str(pdf_path))
    if png_path and rsvg_bin:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        scale_z = max(1.0, dpi / 96.0)
        subprocess.run(
            [rsvg_bin, "-f", "png", "-z", f"{scale_z:.2f}", "-o", str(png_path), str(svg_path)],
            check=True,
        )
        exported.append(str(png_path))
    return exported
