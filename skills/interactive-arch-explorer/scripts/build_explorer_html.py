#!/usr/bin/env python3
"""
build_explorer_html.py — Interactive Neural Architecture & Math Explorer Builder.

Takes one or more ArchIR JSON files (and optional PyTorch source files) and compiles a
self-contained, responsive HTML explorer where readers can:
  1. Switch between models or architecture hierarchy panels
  2. Click any module node in the rendered publication SVG to inspect:
     - Formal mathematical equation (`math_expr`)
     - Exact input & output tensor shapes (`in_shape` -> `out_shape`)
     - Semantic role, trainable/frozen status, and parameter formula
     - Corresponding PyTorch source lines (`code_snippet` / `source_lines`)
  3. View the complete Symbol & Dimension Notation Table and Formal Algorithm walkthrough.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Import the SVG renderer from paper-arch-figure
RENDER_DIR = Path(__file__).resolve().parents[2] / "paper-arch-figure" / "scripts"
sys.path.insert(0, str(RENDER_DIR))
import render_paper_figure as rpf  # type: ignore


def render_interactive_svg(ir: Dict[str, Any], model_key: str, base_dir: Optional[Path] = None) -> str:
    """Render Morandi 3-tier borderless SVG and attach exact clickable hit-target overlays."""
    base_svg, _, _, layout_meta = rpf.compute_layout_and_svg(ir, base_dir=base_dir)

    overlays: List[str] = ['  <g class="interactive-hit-layer">']
    for nid, box in layout_meta["nodes"].items():
        if box["kind"] == "junction":
            continue
        cx, cy, w, h = box["cx"], box["cy"], box["w"], box["h"]
        rx = w / 2.0 if box["kind"] == "op" else (h / 2.0 if box["kind"] == "pill" else 8.0)
        esc_id = html.escape(nid)
        esc_mk = html.escape(model_key)
        overlays.append(
            f'    <rect class="arch-hit-node" data-model="{esc_mk}" data-node="{esc_id}" '
            f'x="{cx - w / 2.0 - 2:.1f}" y="{cy - h / 2.0 - 2:.1f}" '
            f'width="{w + 4:.1f}" height="{h + 4:.1f}" rx="{rx + 2:.1f}" '
            f'fill="transparent" stroke="transparent" stroke-width="2.2" style="cursor:pointer;"/>'
        )
    overlays.append("  </g>\n</svg>")
    return base_svg.replace("</svg>", "\n".join(overlays))


def build_html(specs: List[Dict[str, Any]]) -> str:
    """
    specs: list of dicts with keys:
      - key: str
      - ir: ArchIR dict
      - svg: interactive SVG string
      - source_code: optional PyTorch code string
    """
    client_data: Dict[str, Any] = {}
    for item in specs:
        key = item["key"]
        ir = item["ir"]
        nodes_meta: Dict[str, Any] = {}
        first_node_id = None
        for panel in ir.get("panels", []):
            for n in panel.get("nodes", []):
                if n.get("kind") == "junction":
                    continue
                if first_node_id is None:
                    first_node_id = n["id"]
                nodes_meta[n["id"]] = {
                    "id": n["id"],
                    "panel_title": panel.get("title", panel["id"]),
                    "label": n.get("label", n["id"]),
                    "sublabel": n.get("sublabel", ""),
                    "role": n.get("role", "neutral"),
                    "in_shape": n.get("in_shape", "—"),
                    "out_shape": n.get("out_shape", "—"),
                    "math_expr": n.get("math_expr", n.get("sublabel", "Identity / Structural Routing")),
                    "description": n.get("description", ""),
                    "code_snippet": n.get("code_snippet", ""),
                    "params_expr": n.get("params_expr", "0 (parameter-free)"),
                }
        client_data[key] = {
            "title": ir.get("title", key),
            "subtitle": ir.get("subtitle", ""),
            "composite_equation": ir.get("composite_equation", ""),
            "symbols": ir.get("symbols", {}),
            "algorithm_steps": ir.get("algorithm_steps", []),
            "nodes": nodes_meta,
            "default_node": first_node_id,
            "source_code": item.get("source_code", ""),
        }

    tabs_html = []
    svg_containers_html = []
    for idx, item in enumerate(specs):
        k = html.escape(item["key"])
        t = html.escape(item["ir"].get("short_name", item["ir"].get("title", item["key"])))
        active_cls = (
            "bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold"
            if idx == 0
            else "bg-[var(--card)] text-[var(--muted-foreground)] hover:text-[var(--foreground)] border border-[var(--border)]"
        )
        tabs_html.append(
            f'<button data-model-tab="{k}" onclick="selectModel(\'{k}\')" '
            f'class="px-3.5 py-1.5 rounded-md text-xs transition whitespace-nowrap {active_cls}">{t}</button>'
        )
        hidden_cls = "" if idx == 0 else "hidden"
        svg_containers_html.append(
            f'<div id="svg-wrap-{k}" class="arch-svg-pane {hidden_cls} w-full overflow-x-auto rounded-lg bg-white p-2 border border-[var(--border)]">'
            f'{item["svg"]}</div>'
        )

    data_json = json.dumps(client_data, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Neural Architecture Formal Math &amp; Dataflow Explorer</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .arch-hit-node:hover {{
      stroke: #4F46E5 !important;
      fill: rgba(99, 102, 241, 0.08) !important;
    }}
    .arch-hit-node.selected-node {{
      stroke: #4F46E5 !important;
      stroke-width: 3px !important;
      fill: rgba(99, 102, 241, 0.13) !important;
    }}
    .arch-svg-pane svg {{
      max-width: 100%;
      height: auto;
      display: block;
      margin: 0 auto;
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 sm:p-6">
  <div class="max-w-7xl mx-auto space-y-5">
    <!-- Top Header & Model Switcher -->
    <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-3 border-b border-[var(--border)]">
      <div>
        <h1 class="text-lg font-bold tracking-tight">深度学习模型架构 · 复合函数公式与分层数据流交互视图</h1>
        <p class="text-xs text-[var(--muted-foreground)] mt-0.5">点击架构图中的任意模块节点，即可查看其精确的张量空间变换公式、输入输出维度与对应 PyTorch 实现</p>
      </div>
      <div class="flex items-center gap-2 overflow-x-auto pb-1 sm:pb-0">
        {"".join(tabs_html)}
      </div>
    </div>

    <!-- Composite Function Overview Banner -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span id="hdr-title" class="text-sm font-bold"></span>
        <span class="text-xs px-2.5 py-0.5 rounded-full border border-[var(--border)] text-[var(--muted-foreground)]">复合函数形式化规约 (Formal Composite Specification)</span>
      </div>
      <div id="hdr-equation" class="font-mono text-xs sm:text-sm p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)] overflow-x-auto whitespace-nowrap"></div>
      <div id="hdr-symbols" class="flex flex-wrap gap-2 pt-1 text-xs"></div>
    </div>

    <!-- Main Grid: Diagram Canvas (Left/Top) + Node Math & Code Inspector (Right/Bottom) -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      <div class="lg:col-span-8 space-y-3 min-w-0">
        {"".join(svg_containers_html)}
      </div>

      <!-- Inspector Card -->
      <div class="lg:col-span-4 bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3.5 sticky top-4">
        <div class="flex items-start justify-between gap-2 border-b border-[var(--border)] pb-2.5">
          <div>
            <div id="insp-panel" class="text-xs text-[var(--muted-foreground)]"></div>
            <h2 id="insp-label" class="text-base font-bold mt-0.5">选择图中节点</h2>
          </div>
          <span id="insp-role" class="text-xs font-mono px-2 py-0.5 rounded border border-[var(--border)]"></span>
        </div>

        <div class="space-y-1">
          <div class="text-xs font-semibold text-[var(--muted-foreground)]">张量形状变换 (Tensor Shape Mapping)</div>
          <div class="grid grid-cols-2 gap-2 text-xs font-mono">
            <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">
              <div class="text-[var(--muted-foreground)] text-xs mb-0.5">Input</div>
              <div id="insp-in" class="font-semibold break-all"></div>
            </div>
            <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">
              <div class="text-[var(--muted-foreground)] text-xs mb-0.5">Output</div>
              <div id="insp-out" class="font-semibold break-all"></div>
            </div>
          </div>
        </div>

        <div class="space-y-1">
          <div class="text-xs font-semibold text-[var(--muted-foreground)]">数学映射算子 (Formal Operator Equation)</div>
          <div id="insp-math" class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)] font-mono text-xs leading-relaxed overflow-x-auto"></div>
        </div>

        <div class="space-y-1">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold text-[var(--muted-foreground)]">可学习参数量 (Parameters)</span>
            <span id="insp-params" class="font-mono"></span>
          </div>
        </div>

        <div id="insp-desc-wrap" class="space-y-1">
          <div class="text-xs font-semibold text-[var(--muted-foreground)]">计算机制与数据流说明</div>
          <p id="insp-desc" class="text-xs leading-relaxed text-[var(--foreground)]"></p>
        </div>

        <div id="insp-code-wrap" class="space-y-1">
          <div class="text-xs font-semibold text-[var(--muted-foreground)]">对应 PyTorch 代码实现</div>
          <pre id="insp-code" class="p-2.5 rounded-lg bg-[var(--background)] border border-[var(--border)] font-mono text-xs overflow-x-auto leading-relaxed"></pre>
        </div>
      </div>
    </div>

    <!-- Step-by-Step Formal Algorithm & Full Source Code Collapsible / Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2.5">
        <h3 class="text-sm font-bold">形式化算法步骤拆解 (Step-by-Step Tensor Equations)</h3>
        <ol id="algo-steps" class="space-y-2 text-xs list-decimal list-inside leading-relaxed"></ol>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-2.5">
        <h3 class="text-sm font-bold">完整 PyTorch 参考源码 (`nn.Module`)</h3>
        <pre id="full-source" class="p-3 rounded-lg bg-[var(--background)] border border-[var(--border)] font-mono text-xs overflow-x-auto max-h-96 overflow-y-auto leading-relaxed"></pre>
      </div>
    </div>
  </div>

  <script>
    const ARCH_DATA = {data_json};
    let currentModel = Object.keys(ARCH_DATA)[0];

    function selectNode(modelKey, nodeId) {{
      const m = ARCH_DATA[modelKey];
      if (!m || !m.nodes[nodeId]) return;
      const n = m.nodes[nodeId];

      document.querySelectorAll(`.arch-hit-node[data-model="${{modelKey}}"]`).forEach(el => {{
        el.classList.toggle('selected-node', el.getAttribute('data-node') === nodeId);
      }});

      document.getElementById('insp-panel').textContent = n.panel_title;
      document.getElementById('insp-label').textContent = n.label;
      document.getElementById('insp-role').textContent = n.role;
      document.getElementById('insp-in').textContent = n.in_shape || '—';
      document.getElementById('insp-out').textContent = n.out_shape || '—';
      document.getElementById('insp-math').textContent = n.math_expr || '—';
      document.getElementById('insp-params').textContent = n.params_expr || '—';

      const descWrap = document.getElementById('insp-desc-wrap');
      if (n.description) {{
        descWrap.classList.remove('hidden');
        document.getElementById('insp-desc').textContent = n.description;
      }} else {{
        descWrap.classList.add('hidden');
      }}

      const codeWrap = document.getElementById('insp-code-wrap');
      if (n.code_snippet) {{
        codeWrap.classList.remove('hidden');
        document.getElementById('insp-code').textContent = n.code_snippet;
      }} else {{
        codeWrap.classList.add('hidden');
      }}
    }}

    function selectModel(modelKey) {{
      currentModel = modelKey;
      const m = ARCH_DATA[modelKey];
      if (!m) return;

      document.querySelectorAll('[data-model-tab]').forEach(btn => {{
        const active = btn.getAttribute('data-model-tab') === modelKey;
        btn.className = 'px-3.5 py-1.5 rounded-md text-xs transition whitespace-nowrap ' + (
          active
            ? 'bg-[var(--primary)] text-[var(--primary-foreground)] font-semibold'
            : 'bg-[var(--card)] text-[var(--muted-foreground)] hover:text-[var(--foreground)] border border-[var(--border)]'
        );
      }});

      document.querySelectorAll('.arch-svg-pane').forEach(pane => {{
        pane.classList.toggle('hidden', pane.id !== `svg-wrap-${{modelKey}}`);
      }});

      document.getElementById('hdr-title').textContent = m.title + (m.subtitle ? ` — ${{m.subtitle}}` : '');
      document.getElementById('hdr-equation').textContent = m.composite_equation || m.title;

      const symWrap = document.getElementById('hdr-symbols');
      symWrap.innerHTML = '';
      Object.entries(m.symbols || {{}}).forEach(([k, v]) => {{
        const pill = document.createElement('span');
        pill.className = 'px-2 py-0.5 rounded bg-[var(--background)] border border-[var(--border)] font-mono';
        pill.textContent = `${{k}}: ${{v}}`;
        symWrap.appendChild(pill);
      }});

      const stepsEl = document.getElementById('algo-steps');
      stepsEl.innerHTML = '';
      (m.algorithm_steps || []).forEach(st => {{
        const li = document.createElement('li');
        li.className = 'p-2 rounded bg-[var(--background)] border border-[var(--border)] font-mono text-xs';
        li.textContent = st;
        stepsEl.appendChild(li);
      }});

      document.getElementById('full-source').textContent = m.source_code || '# No PyTorch source attached';

      if (m.default_node) {{
        selectNode(modelKey, m.default_node);
      }}
    }}

    document.querySelectorAll('.arch-hit-node').forEach(rect => {{
      rect.addEventListener('click', () => {{
        selectNode(rect.getAttribute('data-model'), rect.getAttribute('data-node'));
      }});
    }});

    selectModel(currentModel);
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive HTML explorer from ArchIR JSON file(s)")
    parser.add_argument("arch_irs", nargs="+", type=Path, help="One or more ArchIR .json files")
    parser.add_argument("--sources", nargs="*", type=Path, default=[], help="Optional matching PyTorch .py files")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .html file path")
    args = parser.parse_args()

    specs = []
    for idx, ir_path in enumerate(args.arch_irs):
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        key = ir_path.stem
        svg = render_interactive_svg(ir, model_key=key, base_dir=ir_path.parent)
        src_text = ""
        if idx < len(args.sources) and args.sources[idx].exists():
            src_text = args.sources[idx].read_text(encoding="utf-8")
        specs.append({
            "key": key,
            "ir": ir,
            "svg": svg,
            "source_code": src_text,
        })

    html_out = build_html(specs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html_out, encoding="utf-8")
    print(f"Generated interactive HTML explorer: {args.output}")


if __name__ == "__main__":
    main()
