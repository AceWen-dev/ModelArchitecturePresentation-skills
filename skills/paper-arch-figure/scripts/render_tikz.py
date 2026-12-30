#!/usr/bin/env python3
"""
render_tikz.py — Compile an ArchIR JSON specification into clean, modular LaTeX TikZ (.tex).

Produces a standalone `tikz` document using `arrows.meta`, `fit`, `backgrounds`, and `calc`
with semantic academic styles matching the SVG renderer, ready for Overleaf or `pdflatex`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def _tex_escape_text(s: str) -> str:
    """Preserve math segments ($...$ or backslash macros) while escaping plain special chars."""
    if not s:
        return ""
    s = s.strip()
    # Replace Unicode math symbols back to LaTeX math if present
    repl = {
        "⊕": r"$\oplus$",
        "⊗": r"$\otimes$",
        "⊙": r"$\odot$",
        "×": r"$\times$",
        "∈": r"$\in$",
        "ℝ": r"$\mathbb{R}$",
        "ℤ": r"$\mathbb{Z}$",
        "→": r"$\to$",
        "Δ": r"$\Delta$",
        "σ": r"$\sigma$",
        "❄️": r"[Frozen]",
    }
    if "\\" in s or "_" in s or "^" in s:
        # Wrap as math if not already wrapped and contains LaTeX math syntax
        if "$" not in s:
            # Split text prefix vs math expression if obvious, else wrap math tokens
            if any(tok in s for tok in (r"\in", r"\mathbb", r"\overline", r"\mathbf", r"\odot", r"\oplus", "_{", "^{")):
                return f"${s}$"
    for k, v in repl.items():
        s = s.replace(k, v)
    if "$" not in s:
        s = s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")
    return s


def _safe_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "_", raw)


def render_tikz(ir: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(r"% Auto-generated from ArchIR by paper-arch-figure/scripts/render_tikz.py")
    lines.append(r"\documentclass[tikz,border=10pt]{standalone}")
    lines.append(r"\usepackage{amsmath,amssymb}")
    lines.append(r"\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc,shapes.misc}")
    lines.append(r"\definecolor{ioFill}{HTML}{F8FAFC}\definecolor{ioDraw}{HTML}{475569}")
    lines.append(r"\definecolor{embedFill}{HTML}{EEF2FF}\definecolor{embedDraw}{HTML}{4F46E5}")
    lines.append(r"\definecolor{backboneFill}{HTML}{DBEAFE}\definecolor{backboneDraw}{HTML}{1D4ED8}")
    lines.append(r"\definecolor{linearFill}{HTML}{E0F2FE}\definecolor{linearDraw}{HTML}{0284C7}")
    lines.append(r"\definecolor{normFill}{HTML}{FEF3C7}\definecolor{normDraw}{HTML}{D97706}")
    lines.append(r"\definecolor{attentionFill}{HTML}{F3E8FF}\definecolor{attentionDraw}{HTML}{7E22CE}")
    lines.append(r"\definecolor{ssmFill}{HTML}{CCFBF1}\definecolor{ssmDraw}{HTML}{0F766E}")
    lines.append(r"\definecolor{convFill}{HTML}{FFEDD5}\definecolor{convDraw}{HTML}{EA580C}")
    lines.append(r"\definecolor{activationFill}{HTML}{FCE7F3}\definecolor{activationDraw}{HTML}{DB2777}")
    lines.append(r"\definecolor{neutralFill}{HTML}{F1F5F9}\definecolor{neutralDraw}{HTML}{64748B}")
    lines.append(r"""
\tikzset{
  archblock/.style={rectangle, rounded corners=4pt, minimum width=3.0cm, minimum height=0.85cm, align=center, font=\sffamily\footnotesize, line width=0.85pt},
  archpill/.style={rounded rectangle, minimum width=2.1cm, minimum height=0.65cm, align=center, font=\sffamily\scriptsize, line width=0.8pt},
  archio/.style={rectangle, rounded corners=3pt, dashed, minimum width=2.9cm, minimum height=0.78cm, align=center, font=\sffamily\footnotesize, fill=ioFill, draw=ioDraw, line width=0.8pt},
  archop/.style={circle, minimum size=0.66cm, inner sep=0pt, align=center, font=\bfseries\small, fill=white, draw=ioDraw, line width=0.9pt},
  archjunc/.style={circle, fill=ioDraw, minimum size=3.5pt, inner sep=0pt},
  archenge/.style={-{Latex[length=2.3mm,width=1.7mm]}, line width=0.85pt, draw=ioDraw, rounded corners=3pt},
  role_io/.style={fill=ioFill, draw=ioDraw},
  role_embed/.style={fill=embedFill, draw=embedDraw},
  role_backbone/.style={fill=backboneFill, draw=backboneDraw},
  role_linear/.style={fill=linearFill, draw=linearDraw},
  role_norm/.style={fill=normFill, draw=normDraw},
  role_attention/.style={fill=attentionFill, draw=attentionDraw},
  role_ssm/.style={fill=ssmFill, draw=ssmDraw},
  role_conv/.style={fill=convFill, draw=convDraw},
  role_activation/.style={fill=activationFill, draw=activationDraw},
  role_memory/.style={fill=ssmFill, draw=ssmDraw},
  role_loss/.style={fill=activationFill, draw=activationDraw},
  role_op/.style={fill=white, draw=ioDraw},
  role_neutral/.style={fill=neutralFill, draw=neutralDraw}
}
\begin{document}
\begin{tikzpicture}""")

    panel_x_offset_cm = 0.0
    for panel in ir.get("panels", []):
        pid = _safe_id(panel["id"])
        direction = panel.get("direction", "TB")
        nodes = panel.get("nodes", [])
        rows = [float(n["row"]) for n in nodes]
        lanes = [float(n["lane"]) for n in nodes]
        min_r, max_r = min(rows), max(rows)
        min_l, max_l = min(lanes), max(lanes)

        row_cm = float(panel.get("row_gap", 84.0)) / 48.0
        lane_cm = float(panel.get("lane_gap", 188.0)) / 45.0

        lines.append(f"\n  % --- Panel: {panel.get('title', panel['id'])} ---")
        panel_node_ids: List[str] = []

        for n in nodes:
            nid = _safe_id(n["id"])
            panel_node_ids.append(f"({nid})")
            r_val = float(n["row"])
            l_val = float(n["lane"])
            x_cm = panel_x_offset_cm + (l_val - min_l) * lane_cm
            y_cm = -((r_val - min_r) if direction == "TB" else (max_r - r_val)) * row_cm

            kind = n.get("kind", "block")
            role = n.get("role", "neutral")
            if role not in ("io", "embed", "backbone", "linear", "norm", "attention", "ssm", "conv", "activation", "memory", "loss", "op", "neutral"):
                role = "neutral"

            lbl = _tex_escape_text(str(n.get("label", "")))
            sub = _tex_escape_text(str(n.get("sublabel", "")))
            text_body = f"\\textbf{{{lbl}}}\\\\[-1pt]{{\\scriptsize {sub}}}" if sub else f"\\textbf{{{lbl}}}"

            if kind == "junction":
                lines.append(f"  \\node[archjunc] ({nid}) at ({x_cm:.2f}, {y_cm:.2f}) {{}};")
            elif kind == "op":
                lines.append(f"  \\node[archop] ({nid}) at ({x_cm:.2f}, {y_cm:.2f}) {{{lbl}}};")
            elif kind == "pill":
                lines.append(f"  \\node[archpill, role_{role}] ({nid}) at ({x_cm:.2f}, {y_cm:.2f}) {{{text_body}}};")
            elif kind == "io":
                lines.append(f"  \\node[archio] ({nid}) at ({x_cm:.2f}, {y_cm:.2f}) {{{text_body}}};")
            else:
                lines.append(f"  \\node[archblock, role_{role}] ({nid}) at ({x_cm:.2f}, {y_cm:.2f}) {{{text_body}}};")

        # Background groups
        if panel.get("groups"):
            lines.append(r"  \begin{scope}[on background layer]")
            for g_idx, grp in enumerate(panel.get("groups", [])):
                gid = _safe_id(grp.get("id", f"{pid}_g{g_idx}"))
                fit_targets = " ".join(f"({_safe_id(m)})" for m in grp.get("nodes", []))
                glbl = _tex_escape_text(str(grp.get("label", "")))
                grep = _tex_escape_text(str(grp.get("repeat", "")))
                title_note = f"{glbl} {grep}".strip()
                lbl_opt = f", label={{[font=\\sffamily\\scriptsize\\bfseries, anchor=north west]north west:{title_note}}}" if title_note else ""
                lines.append(
                    f"    \\node[draw=neutralDraw, dashed, rounded corners=6pt, fill=neutralFill!45, inner sep=9pt, fit={fit_targets}{lbl_opt}] ({gid}) {{}};"
                )
            lines.append(r"  \end{scope}")

        # Edges
        node_by_id = {n["id"]: n for n in nodes}
        for edge in panel.get("edges", []):
            u = _safe_id(edge["from"])
            v = _safe_id(edge["to"])
            u_node = node_by_id.get(edge["from"], {})
            v_node = node_by_id.get(edge["to"], {})
            arrow_style = "archenge" if v_node.get("kind") != "junction" else "archenge, -"
            if edge.get("style") == "dashed":
                arrow_style += ", dashed"
            elbl = _tex_escape_text(str(edge.get("label", "")))
            lbl_node = f" node[midway, fill=white, inner sep=1.5pt, font=\\scriptsize] {{{elbl}}}" if elbl else ""

            if edge.get("via_lane") is not None:
                via_x = panel_x_offset_cm + (float(edge["via_lane"]) - min_l) * lane_cm
                lines.append(f"  \\draw[{arrow_style}] ({u}) -- ({via_x:.2f}, 0 |- {u}) -- ({via_x:.2f}, 0 |- {v}){lbl_node} -- ({v});")
            elif abs(float(u_node.get("lane", 0)) - float(v_node.get("lane", 0))) < 0.05:
                lines.append(f"  \\draw[{arrow_style}] ({u}) --{lbl_node} ({v});")
            elif u_node.get("kind") == "junction":
                lines.append(f"  \\draw[{arrow_style}] ({u}) -|{lbl_node} ({v});")
            else:
                lines.append(f"  \\draw[{arrow_style}] ({u}) |-{lbl_node} ({v});")

        # Panel bounding frame & title
        fit_all = " ".join(panel_node_ids)
        ptitle = _tex_escape_text(str(panel.get("title", panel["id"])))
        lines.append(r"  \begin{scope}[on background layer]")
        lines.append(
            f"    \\node[draw=ioDraw!45, rounded corners=8pt, inner sep=14pt, fit={fit_all}, "
            f"label={{[font=\\sffamily\\small\\bfseries]above:{ptitle}}}] (panel_{pid}) {{}};"
        )
        lines.append(r"  \end{scope}")

        panel_width_cm = max(4.2, (max_l - min_l) * lane_cm + 4.8)
        panel_x_offset_cm += panel_width_cm + 2.2

    lines.append(r"\end{tikzpicture}")
    lines.append(r"\end{document}" + "\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile ArchIR JSON to standalone LaTeX TikZ (.tex)")
    parser.add_argument("arch_ir", type=Path, help="Input ArchIR .json file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .tex file path")
    args = parser.parse_args()

    ir = json.loads(args.arch_ir.read_text(encoding="utf-8"))
    tex_out = render_tikz(ir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tex_out, encoding="utf-8")
    print(f"Generated LaTeX TikZ source: {args.output}")


if __name__ == "__main__":
    main()
