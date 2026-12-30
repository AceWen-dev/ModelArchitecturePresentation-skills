#!/usr/bin/env python3
r"""
render_paper_figure.py — 3-Tier Borderless Morandi Publication Architecture Renderer.

Compiles an ArchIR JSON file into a top-venue publication architecture figure via:
  Python SVG -> Fixed `@page` HTML -> Headless Chrome True Vector PDF -> `pdftoppm` 220 DPI PNG.

Design Iron Laws Enforced:
  1. 100% Borderless Cards (`stroke="none"`) + Soft Drop Shadows (`sh-zone`, `sh-card`, `sh-leaf`, `sh-slice`)
  2. Strict 3-Tier Figure-Ground Contrast:
       - Tier 1: Pale Morandi Macro Zone (`#ECEBE8`, `#E6ECF1`, `#E8EFEA`, `#F3ECE3`, `#EDE9F1`, `#F2E9EB`)
       - Tier 2: Pure White Sub-module Cards (`#FFFFFF`, `sh-card`)
       - Tier 3: High-Readability Morandi Leaf Nodes (`#C3D2DF`, `#BAD1CC`, `#E6CCB7`, `#E8DAB6`,
                 `#C2D5C6`, `#D3C7DC`, `#E4C4C9`, `#DCD9D2`, etc.)
  3. Zero Diagonal Lines & Zero Crossings:
       - Strictly orthogonal (`0° / 90° / 180° / 270°`) Manhattan routing inside & across panels
       - 3 Semantic Wire Styles: Forward (`#3D444E`, solid 1.55), Stop-Grad `sg[·]` (`#58606A`, dashed `4.5 3`),
         Loss/Supervision (`#9A525C`, dashed `4.5 3`)
  4. Typography:
       - Macro Zone Title: Liberation Serif Bold Italic 14px
       - Functional Node Title: Liberation Sans Bold 11.2px; Description/Math: 9.8-10.4px
       - Vector SVG `<path>` circumflex hats for `\hat{...}`
  5. Compact Top-Left Legend Strip auto-populated for all operators (`+`, `⊙`, `×`, `Concat`),
     states (Frozen / Trainable), and dashed wire semantics used in the diagram.
  6. Minimalist Canvas: keywords, math symbols, and clean dataflow only (no PPT prose clutter).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import morandi_svg as ms  # type: ignore

DEFAULT_ZONE_SEQUENCE = ["warm_gray", "mist_blue", "lilac", "sage", "oatmeal", "dusty_rose"]


def _measure_node(node: Dict[str, Any]) -> Tuple[float, float]:
    kind = node.get("kind", "block")
    if kind == "junction":
        return (6.0, 6.0)
    if kind == "op":
        r = float(node.get("radius", 13.5))
        return (2.0 * r, 2.0 * r)
    if kind == "slices":
        w = float(node.get("width", 116.0))
        h = float(node.get("height", 58.0))
        return (w, h)
    if kind == "image":
        w = float(node.get("width", 96.0))
        h = float(node.get("height", 64.0))
        return (w, h)

    label = str(node.get("label", ""))
    sublabel = str(node.get("sublabel", ""))
    has_state = bool(node.get("frozen", False) or node.get("trainable", False))

    if kind == "pill":
        w_lbl = ms.estimate_text_width(label, 10.8) + (18.0 if has_state else 0.0)
        w_sub = ms.estimate_text_width(sublabel, 9.8) if sublabel else 0.0
        w = max(92.0, max(w_lbl, w_sub) + 26.0)
        h = 38.0 if sublabel else 27.0
    elif kind == "io":
        w_lbl = ms.estimate_text_width(label, 11.2)
        w_sub = ms.estimate_text_width(sublabel, 9.8) if sublabel else 0.0
        w = max(126.0, max(w_lbl, w_sub) + 28.0)
        h = 42.0 if sublabel else 30.0
    else:  # block
        w_lbl = ms.estimate_text_width(label, 11.2) + (18.0 if has_state else 0.0)
        w_sub = ms.estimate_text_width(sublabel, 9.8) if sublabel else 0.0
        w = max(130.0, max(w_lbl, w_sub) + 30.0)
        h = 46.0 if sublabel else 34.0

    if "width" in node:
        w = float(node["width"])
    if "height" in node:
        h = float(node["height"])
    return (w, h)


def _port_point(box: Dict[str, Any], port: str) -> Tuple[float, float]:
    cx, cy, w, h = box["cx"], box["cy"], box["w"], box["h"]
    if box["kind"] == "junction":
        return (cx, cy)
    if box["kind"] == "op":
        r = w / 2.0
        return {
            "top": (cx, cy - r),
            "bottom": (cx, cy + r),
            "left": (cx - r, cy),
            "right": (cx + r, cy),
        }.get(port, (cx, cy))
    return {
        "top": (cx, cy - h / 2.0),
        "bottom": (cx, cy + h / 2.0),
        "left": (cx - w / 2.0, cy),
        "right": (cx + w / 2.0, cy),
    }.get(port, (cx, cy))


def _choose_auto_ports(
    u_box: Dict[str, Any],
    v_box: Dict[str, Any],
    direction: str,
    via_lane: Optional[float],
    from_port: str,
    to_port: str,
) -> Tuple[str, str]:
    dx = v_box["cx"] - u_box["cx"]
    dy = v_box["cy"] - u_box["cy"]
    fwd_out = "bottom" if direction == "TB" else "top"
    fwd_in = "top" if direction == "TB" else "bottom"

    fp, tp = from_port, to_port

    if via_lane is not None:
        if fp == "auto":
            fp = "left" if via_lane < u_box["lane"] else "right"
        if tp == "auto":
            tp = "left" if via_lane < v_box["lane"] else "right"
        return fp, tp

    if abs(dy) < 10.0 and abs(dx) > 10.0:
        if fp == "auto":
            fp = "right" if dx > 0 else "left"
        if tp == "auto":
            tp = "left" if dx > 0 else "right"
        return fp, tp

    if u_box["kind"] == "junction" and abs(dx) > 16.0 and fp == "auto":
        fp = "right" if dx > 0 else "left"
        if tp == "auto":
            tp = fwd_in
        return fp, tp

    if v_box["kind"] in ("op", "junction") and abs(dx) > 16.0 and tp == "auto":
        if fp == "auto":
            fp = fwd_out
        tp = "left" if dx > 0 else "right"
        return fp, tp

    if fp == "auto":
        fp = fwd_out if (dy >= 0 if direction == "TB" else dy <= 0) else fwd_in
    if tp == "auto":
        tp = fwd_in if (dy >= 0 if direction == "TB" else dy <= 0) else fwd_out
    return fp, tp


def _route_strict_orthogonal(
    u_box: Dict[str, Any],
    v_box: Dict[str, Any],
    fp: str,
    tp: str,
    via_x: Optional[float],
    bend_ratio: float = 0.5,
) -> List[Tuple[float, float]]:
    """Produce strictly 0°/90°/180°/270° waypoints (ZERO diagonal segments)."""
    p1 = _port_point(u_box, fp)
    p2 = _port_point(v_box, tp)
    x1, y1 = p1
    x2, y2 = p2

    if via_x is not None:
        pts: List[Tuple[float, float]] = [p1]
        if fp in ("top", "bottom"):
            y_lead = y1 + (14.0 if fp == "bottom" else -14.0)
            pts.append((x1, y_lead))
            pts.append((via_x, y_lead))
        else:
            pts.append((via_x, y1))

        if tp in ("top", "bottom"):
            y_arr = y2 + (-16.0 if tp == "top" else 16.0)
            pts.append((via_x, y_arr))
            pts.append((x2, y_arr))
        else:
            pts.append((via_x, y2))
        pts.append(p2)
        return pts

    if abs(x1 - x2) < 1.2 or abs(y1 - y2) < 1.2:
        # Snap near-aligned endpoints cleanly to exact vertical/horizontal axis
        if abs(x1 - x2) < 1.2:
            return [(x1, y1), (x1, y2)]
        return [(x1, y1), (x2, y1)]

    if fp in ("left", "right") and tp in ("top", "bottom"):
        return [p1, (x2, y1), p2]
    if fp in ("top", "bottom") and tp in ("left", "right"):
        return [p1, (x1, y2), p2]
    if fp in ("top", "bottom") and tp in ("top", "bottom"):
        ym = y1 + (y2 - y1) * bend_ratio
        return [p1, (x1, ym), (x2, ym), p2]

    xm = x1 + (x2 - x1) * bend_ratio
    return [p1, (xm, y1), (xm, y2), p2]


def _pick_label_position(
    pts: List[Tuple[float, float]],
    label_t: float = 0.5,
    prefer_segment: Optional[int] = None,
) -> Tuple[float, float]:
    if len(pts) < 2:
        return pts[0] if pts else (0.0, 0.0)
    if prefer_segment is not None and 0 <= prefer_segment < len(pts) - 1:
        a, b = pts[prefer_segment], pts[prefer_segment + 1]
        return (a[0] + (b[0] - a[0]) * label_t, a[1] + (b[1] - a[1]) * label_t)

    best_idx = 0
    best_len = -1.0
    for i in range(len(pts) - 1):
        seg_len = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        if seg_len > best_len:
            best_len = seg_len
            best_idx = i
    a, b = pts[best_idx], pts[best_idx + 1]
    return (a[0] + (b[0] - a[0]) * label_t, a[1] + (b[1] - a[1]) * label_t)


def _auto_collect_legend(ir: Dict[str, Any]) -> List[Dict[str, str]]:
    """Auto-build compact top-left Legend from operators, states, and wire semantics present in IR."""
    if "legend" in ir and isinstance(ir["legend"], list):
        return ir["legend"]

    items: List[Dict[str, str]] = []
    seen_ops = set()
    has_frozen = False
    has_trainable = False
    has_sg = False
    has_loss = False

    op_labels = {
        "+": "Element-wise Add",
        "⊕": "Residual Add",
        "⊙": "Element-wise Mul",
        "×": "Element-wise Mul",
        "⊗": "MatMul",
        "C": "Concat",
    }

    for panel in ir.get("panels", []):
        for n in panel.get("nodes", []):
            if n.get("kind") == "op":
                lbl = str(n.get("label", "")).strip()
                if lbl and lbl not in seen_ops:
                    seen_ops.add(lbl)
                    items.append({"type": "op", "symbol": lbl, "label": op_labels.get(lbl, lbl)})
            if n.get("frozen"):
                has_frozen = True
            if n.get("trainable"):
                has_trainable = True
        for e in panel.get("edges", []):
            st = e.get("style", "forward")
            if st in ("stopgrad", "dashed"):
                has_sg = True
            elif st == "loss":
                has_loss = True

    if has_frozen:
        items.append({"type": "state", "symbol": "frozen", "label": "Frozen"})
    if has_trainable:
        items.append({"type": "state", "symbol": "trainable", "label": "Trainable"})
    items.append({"type": "wire", "symbol": "forward", "label": "Forward Flow"})
    if has_sg:
        items.append({"type": "wire", "symbol": "stopgrad", "label": "Control / sg[·]"})
    if has_loss:
        items.append({"type": "wire", "symbol": "loss", "label": "Supervision / Loss"})
    return items


def _render_state_icon(cx: float, cy: float, state: str) -> str:
    """Draw a clean vector Frozen (snowflake) or Trainable (flame) micro-icon without boxy borders."""
    if state == "frozen":
        return (
            f'  <g stroke="#2F4A62" stroke-width="1.2" stroke-linecap="round">'
            f'<line x1="{cx:.1f}" y1="{cy - 4.8:.1f}" x2="{cx:.1f}" y2="{cy + 4.8:.1f}"/>'
            f'<line x1="{cx - 4.2:.1f}" y1="{cy - 2.4:.1f}" x2="{cx + 4.2:.1f}" y2="{cy + 2.4:.1f}"/>'
            f'<line x1="{cx - 4.2:.1f}" y1="{cy + 2.4:.1f}" x2="{cx + 4.2:.1f}" y2="{cy - 2.4:.1f}"/>'
            f'</g>'
        )
    if state == "trainable":
        return (
            f'  <path d="M {cx:.1f} {cy - 5.2:.1f} C {cx + 3.6:.1f} {cy - 1.0:.1f}, {cx + 3.8:.1f} {cy + 4.2:.1f}, {cx:.1f} {cy + 4.8:.1f} '
            f'C {cx - 3.8:.1f} {cy + 4.2:.1f}, {cx - 3.6:.1f} {cy - 1.0:.1f}, {cx:.1f} {cy - 5.2:.1f} Z" '
            f'fill="#E6CCB7" stroke="#9A525C" stroke-width="1.05"/>'
        )
    return ""


def compute_layout_and_svg(ir: Dict[str, Any], base_dir: Optional[Path] = None) -> Tuple[str, float, float, Dict[str, Any]]:
    """
    Compute complete 3-tier Morandi geometry and return `(svg_string, width_px, height_px, layout_meta)`.
    `layout_meta` includes exact global bounding boxes for interactive hit-target overlays.
    """
    panels = ir.get("panels", [])
    outer_pad_x = 24.0
    outer_pad_y = 18.0
    panel_gap = 46.0

    legend_items = _auto_collect_legend(ir)
    legend_svg, legend_w = ms.render_compact_legend(outer_pad_x, outer_pad_y, legend_items)
    top_bar_h = 40.0 if legend_items else 8.0

    panel_layouts: List[Dict[str, Any]] = []
    global_node_boxes: Dict[str, Dict[str, Any]] = {}
    global_group_boxes: Dict[str, Dict[str, Any]] = {}

    # Step 1: Local Geometry for Each Tier-1 Macro Zone Panel
    for p_idx, panel in enumerate(panels):
        pid = panel["id"]
        direction = panel.get("direction", "TB")
        row_step = float(panel.get("row_gap", 74.0))
        lane_step = float(panel.get("lane_gap", 174.0))
        zone_key = panel.get("zone_theme", DEFAULT_ZONE_SEQUENCE[p_idx % len(DEFAULT_ZONE_SEQUENCE)])
        zone_palette = ms.TIER1_ZONES.get(zone_key, ms.TIER1_ZONES["warm_gray"])

        nodes = panel.get("nodes", [])
        edges = panel.get("edges", [])
        groups = panel.get("groups", [])

        rows = [float(n["row"]) for n in nodes]
        lanes = [float(n["lane"]) for n in nodes]
        via_lanes = [float(e["via_lane"]) for e in edges if e.get("via_lane") is not None]
        all_lanes = lanes + via_lanes
        min_r, max_r = min(rows), max(rows)
        min_l = min(all_lanes)

        raw_boxes: Dict[str, Dict[str, Any]] = {}
        for n in nodes:
            w, h = _measure_node(n)
            r_val = float(n["row"])
            l_val = float(n["lane"])
            norm_r = (r_val - min_r) if direction == "TB" else (max_r - r_val)
            raw_boxes[n["id"]] = {
                "node": n,
                "kind": n.get("kind", "block"),
                "lane": l_val,
                "row": r_val,
                "lx": (l_val - min_l) * lane_step,
                "ly": norm_r * row_step,
                "w": w,
                "h": h,
            }

        min_x = min(b["lx"] - b["w"] / 2.0 for b in raw_boxes.values())
        max_x = max(b["lx"] + b["w"] / 2.0 for b in raw_boxes.values())
        min_y = min(b["ly"] - b["h"] / 2.0 for b in raw_boxes.values())
        max_y = max(b["ly"] + b["h"] / 2.0 for b in raw_boxes.values())

        for vl in via_lanes:
            vx = (vl - min_l) * lane_step
            min_x = min(min_x, vx - 30.0)
            max_x = max(max_x, vx + 30.0)

        for grp in groups:
            pad = float(grp.get("padding", 16.0))
            top_extra = 20.0 if grp.get("label") else 0.0
            m_ids = [m for m in grp.get("nodes", []) if m in raw_boxes]
            if m_ids:
                min_x = min(min_x, min(raw_boxes[m]["lx"] - raw_boxes[m]["w"] / 2.0 for m in m_ids) - pad)
                max_x = max(max_x, max(raw_boxes[m]["lx"] + raw_boxes[m]["w"] / 2.0 for m in m_ids) + pad)
                min_y = min(min_y, min(raw_boxes[m]["ly"] - raw_boxes[m]["h"] / 2.0 for m in m_ids) - pad - top_extra)
                max_y = max(max_y, max(raw_boxes[m]["ly"] + raw_boxes[m]["h"] / 2.0 for m in m_ids) + pad)

        # Tier-1 zone margin + Tier-2 white inner card margin
        zone_pad_x = 14.0
        zone_pad_bottom = 14.0
        zone_header_h = 34.0
        card_pad_x = 22.0
        card_pad_y = 20.0

        inner_card_w = (max_x - min_x) + 2.0 * card_pad_x
        p_title_w = ms.estimate_text_width(str(panel.get("title", "")), 14.0)
        p_tag_w = (ms.estimate_text_width(str(panel.get("tag", "")), 9.8) + 22.0) if panel.get("tag") else 0.0
        header_min_w = p_title_w + p_tag_w + 54.0
        zone_w = max(inner_card_w + 2.0 * zone_pad_x, header_min_w, 232.0)
        inner_card_w = zone_w - 2.0 * zone_pad_x
        extra_x_center = (inner_card_w - ((max_x - min_x) + 2.0 * card_pad_x)) / 2.0
        inner_card_h = (max_y - min_y) + 2.0 * card_pad_y
        zone_h = zone_header_h + inner_card_h + zone_pad_bottom

        panel_layouts.append({
            "panel": panel,
            "pid": pid,
            "direction": direction,
            "lane_step": lane_step,
            "min_l": min_l,
            "min_x": min_x,
            "min_y": min_y,
            "zone_palette": zone_palette,
            "zone_pad_x": zone_pad_x,
            "zone_header_h": zone_header_h,
            "card_pad_x": card_pad_x + extra_x_center,
            "card_pad_y": card_pad_y,
            "inner_card_w": inner_card_w,
            "inner_card_h": inner_card_h,
            "w": zone_w,
            "h": zone_h,
            "raw_boxes": raw_boxes,
            "has_explicit_groups": bool(groups),
        })

    # Step 2: Place Tier-1 Macro Zones Side-by-Side (Aligned cleanly along shared vertical center)
    max_panel_h = max(pl["h"] for pl in panel_layouts)
    cur_x = outer_pad_x
    panels_top_y = outer_pad_y + top_bar_h

    for pl in panel_layouts:
        px = cur_x
        py = panels_top_y + (max_panel_h - pl["h"]) / 2.0
        pl["px"] = px
        pl["py"] = py
        cur_x += pl["w"] + panel_gap

        boxes: Dict[str, Dict[str, Any]] = {}
        card_x0 = px + pl["zone_pad_x"]
        card_y0 = py + pl["zone_header_h"]
        for nid, rb in pl["raw_boxes"].items():
            cx = card_x0 + pl["card_pad_x"] + (rb["lx"] - pl["min_x"])
            cy = card_y0 + pl["card_pad_y"] + (rb["ly"] - pl["min_y"])
            box = {**rb, "cx": cx, "cy": cy, "panel_id": pl["pid"]}
            boxes[nid] = box
            global_node_boxes[nid] = box
        pl["boxes"] = boxes

        grp_rects: List[Dict[str, Any]] = []
        for g_idx, grp in enumerate(pl["panel"].get("groups", [])):
            gid = grp.get("id", f"{pl['pid']}_grp_{g_idx}")
            m_ids = [m for m in grp.get("nodes", []) if m in boxes]
            if not m_ids:
                continue
            pad = float(grp.get("padding", 16.0))
            top_extra = 20.0 if grp.get("label") else 0.0
            gx0 = min(boxes[m]["cx"] - boxes[m]["w"] / 2.0 for m in m_ids) - pad
            gx1 = max(boxes[m]["cx"] + boxes[m]["w"] / 2.0 for m in m_ids) + pad
            gy0 = min(boxes[m]["cy"] - boxes[m]["h"] / 2.0 for m in m_ids) - pad - top_extra
            gy1 = max(boxes[m]["cy"] + boxes[m]["h"] / 2.0 for m in m_ids) + pad
            gr = {"id": gid, "grp": grp, "x": gx0, "y": gy0, "w": gx1 - gx0, "h": gy1 - gy0}
            grp_rects.append(gr)
            global_group_boxes[gid] = gr
        pl["group_rects"] = grp_rects

    svg_w = max(cur_x - panel_gap + outer_pad_x, legend_w + 2.0 * outer_pad_x)
    svg_h = panels_top_y + max_panel_h + outer_pad_y

    # Step 3: Assemble 100% Borderless 3-Tier Morandi SVG
    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {svg_w:.1f} {svg_h:.1f}" '
        f'width="{svg_w:.0f}" height="{svg_h:.0f}">',
        ms.build_svg_defs(),
        f'  <rect x="0" y="0" width="{svg_w:.1f}" height="{svg_h:.1f}" fill="#FFFFFF" stroke="none"/>',
    ]

    # Top-left Compact Legend Strip (and optional subtle top-right model tag if provided)
    if legend_svg:
        svg.append("  " + legend_svg)
    short_tag = str(ir.get("short_tag", ""))
    if short_tag:
        svg.append("  " + ms.render_rich_text(
            short_tag, svg_w - outer_pad_x, outer_pad_y + 13.0, 12.0, ms.TEXT_MUTED,
            font_weight="700", font_family="serif", anchor="end", font_style="italic"
        ))

    panel_by_id = {pl["pid"]: pl for pl in panel_layouts}

    # Step 4: Render Tier-1 Pale Morandi Zones + Tier-2 Pure White Cards
    for pl in panel_layouts:
        px, py, pw, ph = pl["px"], pl["py"], pl["w"], pl["h"]
        zp = pl["zone_palette"]
        # Tier 1: Pale Morandi outer zone (100% borderless + sh-zone)
        svg.append(
            f'  <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="12" '
            f'fill="{zp["fill"]}" stroke="none" filter="url(#sh-zone)"/>'
        )
        # Tier 1 Zone Title: Liberation Serif Bold Italic 14px
        ptitle = str(pl["panel"].get("title", pl["pid"]))
        svg.append("  " + ms.render_rich_text(
            ptitle, px + 16.0, py + 18.0, 14.0, zp["title"],
            font_weight="700", font_family="serif", anchor="start", font_style="italic"
        ))
        # Optional compact right-aligned zone tag (e.g., "× N" or tensor mapping)
        ztag = str(pl["panel"].get("tag", ""))
        if ztag:
            tw = ms.estimate_text_width(ztag, 9.8) + 14.0
            tx0 = px + pw - tw - 14.0
            ty0 = py + 8.5
            svg.append(
                f'  <rect x="{tx0:.1f}" y="{ty0:.1f}" width="{tw:.1f}" height="19.0" rx="9.5" '
                f'fill="#FFFFFF" stroke="none" filter="url(#sh-leaf)"/>'
            )
            svg.append("  " + ms.render_rich_text(
                ztag, tx0 + tw / 2.0, ty0 + 9.5, 9.8, zp["title"], font_weight="700"
            ))

        # Tier 2: Pure White inner card (`#FFFFFF`, `stroke="none"`, `sh-card`)
        # If the panel defines explicit groups, render Tier-2 white cards per group (or soft inner card + distinct white subcards)
        cx0 = px + pl["zone_pad_x"]
        cy0 = py + pl["zone_header_h"]
        cw = pl["inner_card_w"]
        ch = pl["inner_card_h"]

        if not pl["has_explicit_groups"] or pl["panel"].get("wrap_white_card", True):
            svg.append(
                f'  <rect x="{cx0:.1f}" y="{cy0:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="9" '
                f'fill="{ms.TIER2_CARD_FILL}" stroke="none" filter="url(#sh-card)"/>'
            )

        # Render sub-module groups inside the panel (alternating subtle Tier-1 pale tint if inside white card,
        # or Tier-2 pure white card if `wrap_white_card` is False -> strictly NO same-color-on-same-color!)
        for gr in pl["group_rects"]:
            grp = gr["grp"]
            gx, gy, gw, gh = gr["x"], gr["y"], gr["w"], gr["h"]
            if pl["panel"].get("wrap_white_card", True):
                g_theme = grp.get("zone_theme", "warm_gray")
                g_pal = ms.TIER1_ZONES.get(g_theme, ms.TIER1_ZONES["warm_gray"])
                g_fill = g_pal["fill"]
                g_title_col = g_pal["title"]
                g_filter = "url(#sh-leaf)"
            else:
                g_fill = ms.TIER2_CARD_FILL
                g_title_col = zp["title"]
                g_filter = "url(#sh-card)"

            svg.append(
                f'  <rect x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gh:.1f}" rx="8.5" '
                f'fill="{g_fill}" stroke="none" filter="{g_filter}"/>'
            )
            g_label = str(grp.get("label", ""))
            if g_label:
                svg.append("  " + ms.render_rich_text(
                    g_label, gx + 10.0, gy + 12.0, 10.4, g_title_col,
                    font_weight="700", font_family="serif", anchor="start", font_style="italic"
                ))
            g_repeat = str(grp.get("repeat", ""))
            if g_repeat:
                rw = max(28.0, ms.estimate_text_width(g_repeat, 9.8) + 12.0)
                rx_b = gx + gw - rw - 8.0
                ry_b = gy + 4.5
                svg.append(
                    f'  <rect x="{rx_b:.1f}" y="{ry_b:.1f}" width="{rw:.1f}" height="17.0" rx="8.5" '
                    f'fill="#FFFFFF" stroke="none" filter="url(#sh-leaf)"/>'
                )
                svg.append("  " + ms.render_rich_text(
                    g_repeat, rx_b + rw / 2.0, ry_b + 8.5, 9.6, ms.TEXT_PRIMARY, font_weight="700"
                ))

    # Step 5: Strictly Orthogonal Cross-Panel Zoom Connectors (ZERO diagonal lines!)
    for callout in ir.get("callouts", []):
        tgt_pl = panel_by_id.get(callout.get("to_panel", ""))
        if not tgt_pl:
            continue
        src_pt = None
        if callout.get("from_group") in global_group_boxes:
            g = global_group_boxes[callout["from_group"]]
            src_pt = (g["x"] + g["w"], g["y"] + g["h"] / 2.0)
        elif callout.get("from_node") in global_node_boxes:
            b = global_node_boxes[callout["from_node"]]
            src_pt = (b["cx"] + b["w"] / 2.0, b["cy"])
        if not src_pt:
            continue

        sx, sy = src_pt
        tx = tgt_pl["px"]
        ty = tgt_pl["py"] + tgt_pl["h"] / 2.0
        # Route strictly horizontally into the inter-panel gutter, vertically to target panel mid, then horizontally in!
        src_pl = None
        if callout.get("from_node") in global_node_boxes:
            src_pl = panel_by_id.get(global_node_boxes[callout["from_node"]]["panel_id"])
        else:
            for pl in panel_layouts:
                if any(gr["id"] == callout.get("from_group") for gr in pl["group_rects"]):
                    src_pl = pl
                    break
        gutter_x = ((src_pl["px"] + src_pl["w"]) + tx) / 2.0 if src_pl else (sx + tx) / 2.0
        pts = [(sx, sy), (gutter_x, sy), (gutter_x, ty), (tx - 1.5, ty)]
        path_d = ms.fillet_orthogonal_path(pts, radius=6.0)
        svg.append(
            f'  <path d="{path_d}" fill="none" stroke="#58606A" stroke-width="1.35" '
            f'stroke-dasharray="4.5 3" stroke-linecap="round" marker-end="url(#arrow-sg)"/>'
        )
        # Small subtle anchor dot on source right edge
        svg.append(f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.8" fill="#58606A"/>')

    # Step 6: Render Edges, Tier-3 Borderless Leaf Nodes & Edge Labels Inside Each Panel
    for pl in panel_layouts:
        panel = pl["panel"]
        boxes = pl["boxes"]
        card_x0 = pl["px"] + pl["zone_pad_x"]

        edge_labels_queue: List[Tuple[float, float, str, str]] = []
        for edge in panel.get("edges", []):
            u_id, v_id = edge["from"], edge["to"]
            if u_id not in boxes or v_id not in boxes:
                continue
            u_box, v_box = boxes[u_id], boxes[v_id]
            via_lane = float(edge["via_lane"]) if edge.get("via_lane") is not None else None
            via_x = None
            if via_lane is not None:
                via_x = card_x0 + pl["card_pad_x"] + ((via_lane - pl["min_l"]) * pl["lane_step"] - pl["min_x"])

            fp, tp = _choose_auto_ports(
                u_box, v_box, pl["direction"], via_lane,
                edge.get("from_port", "auto"), edge.get("to_port", "auto")
            )
            pts = _route_strict_orthogonal(
                u_box, v_box, fp, tp, via_x, bend_ratio=float(edge.get("bend_ratio", 0.5))
            )
            path_d = ms.fillet_orthogonal_path(pts, radius=5.5)
            if not path_d:
                continue

            style_key = edge.get("style", "forward")
            ws = ms.WIRE_STYLES.get(style_key, ms.WIRE_STYLES["forward"])
            dash_attr = f' stroke-dasharray="{ws["dash"]}"' if ws["dash"] else ""
            marker_attr = "" if v_box["kind"] == "junction" else f' marker-end="url(#{ws["marker"]})"'
            svg.append(
                f'  <path d="{path_d}" fill="none" stroke="{ws["stroke"]}" '
                f'stroke-width="{ws["width"]}" stroke-linecap="round"{dash_attr}{marker_attr}/>'
            )

            lbl = str(edge.get("label", ""))
            if lbl:
                lt = float(edge.get("label_pos", 0.5))
                pref_seg = edge.get("label_segment")
                lx, ly = _pick_label_position(
                    pts, label_t=lt, prefer_segment=int(pref_seg) if pref_seg is not None else None
                )
                lx += float(edge.get("label_dx", 0.0))
                ly += float(edge.get("label_dy", 0.0))
                edge_labels_queue.append((lx, ly, lbl, ws["stroke"]))

        # Render Tier-3 Leaf Nodes (100% borderless `stroke="none"`)
        for nid, box in boxes.items():
            node = box["node"]
            kind = box["kind"]
            role = node.get("role", "neutral")
            swatch_name = node.get("swatch", ms.ROLE_TO_SWATCH.get(role, "warm_stone"))
            sw = ms.TIER3_LEAVES.get(swatch_name, ms.TIER3_LEAVES["warm_stone"])
            cx, cy, w, h = box["cx"], box["cy"], box["w"], box["h"]

            if kind == "junction":
                svg.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.9" fill="#3D444E"/>')
                continue

            if kind == "op":
                r = w / 2.0
                svg.append(
                    f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
                    f'fill="#FFFFFF" stroke="none" filter="url(#sh-card)"/>'
                )
                svg.append("  " + ms.render_rich_text(
                    str(node.get("label", "+")), cx, cy, 13.5, ms.TEXT_PRIMARY, font_weight="700"
                ))
                continue

            if kind == "slices":
                # Bare 3D stacked feature-map slices (ZERO white rectangular frame!)
                img_href = None
                if node.get("image_path") and base_dir:
                    ip = (base_dir / node["image_path"]).resolve()
                    if ip.exists():
                        img_href = ms.encode_image_base64(ip)
                svg.append("  " + ms.render_tensor_slices(
                    cx, cy - 5.0,
                    count=int(node.get("slice_count", 4)),
                    slice_w=float(node.get("slice_w", 32.0)),
                    slice_h=float(node.get("slice_h", 30.0)),
                    colors=node.get("slice_colors"),
                    clip_prefix=f"sl_{nid}",
                    image_href=img_href,
                ))
                lbl = str(node.get("label", ""))
                if lbl:
                    svg.append("  " + ms.render_rich_text(
                        lbl, cx, cy + h / 2.0 - 5.0, 9.8, ms.TEXT_SECONDARY, font_weight="600"
                    ))
                continue

            if kind == "image":
                x0, y0 = cx - w / 2.0, cy - h / 2.0
                img_href = node.get("image_data_uri", "")
                if not img_href and node.get("image_path") and base_dir:
                    ip = (base_dir / node["image_path"]).resolve()
                    if ip.exists():
                        img_href = ms.encode_image_base64(ip)
                cid = f"imgclip_{nid}"
                svg.append(f'  <clipPath id="{cid}"><rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h - 14.0:.1f}" rx="4"/></clipPath>')
                if img_href:
                    svg.append(
                        f'  <image href="{img_href}" x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h - 14.0:.1f}" '
                        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})" filter="url(#sh-slice)"/>'
                    )
                lbl = str(node.get("label", ""))
                if lbl:
                    svg.append("  " + ms.render_rich_text(
                        lbl, cx, y0 + h - 5.0, 9.8, ms.TEXT_SECONDARY, font_weight="600"
                    ))
                continue

            # Standard Tier-3 Borderless Morandi Block / Pill / IO
            rx = h / 2.0 if kind == "pill" else (6.0 if kind == "io" else 7.5)
            x0, y0 = cx - w / 2.0, cy - h / 2.0
            svg.append(
                f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
                f'fill="{sw["fill"]}" stroke="none" filter="url(#sh-leaf)"/>'
            )

            label = str(node.get("label", ""))
            sublabel = str(node.get("sublabel", ""))
            lbl_fs = 10.8 if kind == "pill" else 11.2
            text_cx = cx - 5.0 if (node.get("frozen") or node.get("trainable")) else cx

            if sublabel:
                svg.append("  " + ms.render_rich_text(
                    label, text_cx, cy - 7.5, lbl_fs, sw["title"], font_weight="700"
                ))
                svg.append("  " + ms.render_rich_text(
                    sublabel, text_cx, cy + 8.5, 9.8, sw["sub"], font_weight="500"
                ))
            else:
                svg.append("  " + ms.render_rich_text(
                    label, text_cx, cy, lbl_fs, sw["title"], font_weight="700"
                ))

            # Clean vector state indicator (Frozen snowflake / Trainable flame)
            if node.get("frozen"):
                svg.append(_render_state_icon(x0 + w - 12.0, cy, "frozen"))
            elif node.get("trainable"):
                svg.append(_render_state_icon(x0 + w - 12.0, cy, "trainable"))

        # Render Borderless Edge Label Pills above wires
        for lx, ly, lbl, col in edge_labels_queue:
            lw = ms.estimate_text_width(lbl, 9.6) + 10.0
            lh = 16.0
            svg.append(
                f'  <rect x="{lx - lw / 2.0:.1f}" y="{ly - lh / 2.0:.1f}" width="{lw:.1f}" height="{lh:.1f}" '
                f'rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="none"/>'
            )
            svg.append("  " + ms.render_rich_text(
                lbl, lx, ly, 9.6, col, font_weight="600"
            ))

    svg.append("</svg>\n")
    layout_meta = {
        "width": svg_w,
        "height": svg_h,
        "nodes": global_node_boxes,
    }
    return "\n".join(svg), svg_w, svg_h, layout_meta


def render_arch_svg(ir: Dict[str, Any], base_dir: Optional[Path] = None) -> str:
    svg_str, _, _, _ = compute_layout_and_svg(ir, base_dir=base_dir)
    return svg_str


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render ArchIR JSON to 3-Tier Borderless Morandi SVG -> Chrome PDF -> pdftoppm PNG"
    )
    parser.add_argument("arch_ir", type=Path, help="Input ArchIR .json file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .svg path (or stem)")
    parser.add_argument("--pdf", action="store_true", help="Export true-vector .pdf via Headless Chrome")
    parser.add_argument("--png", action="store_true", help="Export preview .png via pdftoppm")
    parser.add_argument("--dpi", type=int, default=220, help="Preview PNG DPI (default: 220)")
    parser.add_argument("--keep-html", action="store_true", help="Keep intermediate @page HTML wrapper")
    args = parser.parse_args()

    ir = json.loads(args.arch_ir.read_text(encoding="utf-8"))
    svg_path = args.output if args.output.suffix.lower() == ".svg" else args.output.with_suffix(".svg")

    svg_str, w_px, h_px, _ = compute_layout_and_svg(ir, base_dir=args.arch_ir.parent)
    pdf_path = svg_path.with_suffix(".pdf") if args.pdf else None
    png_path = svg_path.with_suffix(".png") if args.png else None

    outputs = ms.export_publication_artifacts(
        svg_content=svg_str,
        width_px=w_px,
        height_px=h_px,
        svg_path=svg_path,
        pdf_path=pdf_path,
        png_path=png_path,
        dpi=args.dpi,
        keep_html=args.keep_html,
    )
    print("Generated publication figure(s): " + ", ".join(outputs))


if __name__ == "__main__":
    main()
