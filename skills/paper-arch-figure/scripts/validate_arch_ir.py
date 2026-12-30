#!/usr/bin/env python3
"""
validate_arch_ir.py — Structural, Aesthetic & Content-Boundary Validator for ArchIR JSON.

Enforces the Morandi 3-tier publication diagram standards:
1. Unique panel IDs, node IDs, and valid `(row, lane)` grid coordinates (zero collisions).
2. Strict 3-tier figure-ground contrast check (no same-color-on-same-color stacking).
3. Valid semantic edge styles (`forward`, `stopgrad`, `loss`) and orthogonal port checks.
4. Academic content-boundary hygiene: warns on colloquialisms (e.g., `Pred vs GT`),
   oversized PPT prose inside node labels, or cohort footnotes baked into the figure.
5. Valid group memberships and cross-panel orthogonal callout anchors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

VALID_KINDS = {"block", "pill", "op", "io", "junction", "slices", "image"}
VALID_ROLES = {
    "io", "backbone", "linear", "norm", "attention", "ssm",
    "activation", "conv", "op", "embed", "loss", "memory", "neutral",
}
VALID_ZONES = {"warm_gray", "mist_blue", "sage", "oatmeal", "lilac", "dusty_rose"}
VALID_WIRE_STYLES = {"forward", "solid", "stopgrad", "dashed", "loss"}
VALID_PORTS = {"auto", "top", "bottom", "left", "right"}

COLLOQUIAL_PATTERNS = [
    (r"\bpred\s+vs\.?\s+gt\b", "Use formal academic wording 'Prediction–Truth' instead of colloquial 'Pred vs GT'."),
    (r"\bn\s*=\s*\d+", "Avoid embedding cohort sample-size footnotes (e.g., 'n=207') inside figure canvas; move to paper Caption."),
    (r"\bsec(?:tion)?\.?\s*\d+", "Avoid embedding paper section numbers inside figure canvas; move to paper Caption."),
]


def validate_ir(ir: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(ir, dict):
        return ["Root of ArchIR must be a JSON object."], []

    if not ir.get("title"):
        errors.append("Missing required top-level string field: 'title'.")

    panels = ir.get("panels")
    if not isinstance(panels, list) or not panels:
        errors.append("Top-level 'panels' must be a non-empty list of panel objects.")
        return errors, warnings

    panel_ids: Set[str] = set()
    all_nodes: Dict[str, str] = {}
    all_groups: Dict[str, str] = {}

    for p_idx, panel in enumerate(panels):
        pid = panel.get("id")
        if not pid or not isinstance(pid, str):
            errors.append(f"Panel #{p_idx} is missing a string 'id'.")
            continue
        if pid in panel_ids:
            errors.append(f"Duplicate panel id: '{pid}'.")
        panel_ids.add(pid)

        z_theme = panel.get("zone_theme")
        if z_theme and z_theme not in VALID_ZONES:
            warnings.append(f"Panel '{pid}': unknown zone_theme '{z_theme}'. Allowed: {sorted(VALID_ZONES)}.")

        direction = panel.get("direction", "TB")
        if direction not in ("TB", "BT"):
            errors.append(f"Panel '{pid}': invalid direction '{direction}' (must be 'TB' or 'BT').")

        nodes = panel.get("nodes", [])
        if not isinstance(nodes, list) or not nodes:
            errors.append(f"Panel '{pid}' must contain a non-empty 'nodes' list.")
            continue

        coords_seen: Dict[Tuple[float, float], str] = {}
        row_lanes: Dict[float, List[Tuple[float, str]]] = {}
        panel_node_ids: Set[str] = set()

        for n_idx, node in enumerate(nodes):
            nid = node.get("id")
            if not nid or not isinstance(nid, str):
                errors.append(f"Panel '{pid}' node #{n_idx} missing string 'id'.")
                continue
            if nid in all_nodes:
                errors.append(f"Duplicate node id '{nid}' (in '{pid}' and '{all_nodes[nid]}').")
            all_nodes[nid] = pid
            panel_node_ids.add(nid)

            kind = node.get("kind", "block")
            if kind not in VALID_KINDS:
                errors.append(f"Node '{nid}': invalid kind '{kind}'. Allowed: {sorted(VALID_KINDS)}.")

            role = node.get("role", "neutral")
            if role not in VALID_ROLES:
                warnings.append(f"Node '{nid}': unrecognized role '{role}'.")

            # Content boundary & minimalist prose check
            for field in ("label", "sublabel"):
                txt = str(node.get(field, ""))
                for pat, msg in COLLOQUIAL_PATTERNS:
                    if re.search(pat, txt, flags=re.IGNORECASE):
                        warnings.append(f"Node '{nid}' {field}: {msg}")
                if field == "label" and len(txt) > 34:
                    warnings.append(f"Node '{nid}' label is long ({len(txt)} chars); keep figure labels crisp and concise.")

            if "row" not in node or "lane" not in node:
                errors.append(f"Node '{nid}' in panel '{pid}' must specify numeric 'row' and 'lane'.")
                continue

            try:
                r = float(node["row"])
                l = float(node["lane"])
            except (TypeError, ValueError):
                errors.append(f"Node '{nid}': 'row' and 'lane' must be numeric.")
                continue

            key = (round(r, 3), round(l, 3))
            if key in coords_seen:
                errors.append(
                    f"Coordinate collision in panel '{pid}' at (row={r}, lane={l}) "
                    f"between '{coords_seen[key]}' and '{nid}'."
                )
            else:
                coords_seen[key] = nid

            row_lanes.setdefault(round(r, 2), []).append((l, nid))

        for r_val, items in row_lanes.items():
            items_sorted = sorted(items, key=lambda x: x[0])
            for i in range(len(items_sorted) - 1):
                l1, n1 = items_sorted[i]
                l2, n2 = items_sorted[i + 1]
                if abs(l2 - l1) < 0.72:
                    warnings.append(
                        f"Panel '{pid}' row={r_val}: '{n1}' (lane={l1}) and '{n2}' (lane={l2}) "
                        f"are close horizontally (< 0.72 lanes) and risk touching."
                    )

        for g_idx, grp in enumerate(panel.get("groups", [])):
            gid = grp.get("id", f"{pid}_grp_{g_idx}")
            all_groups[gid] = pid
            members = grp.get("nodes", [])
            if not members:
                warnings.append(f"Group '{gid}' in panel '{pid}' has empty 'nodes'.")
            for m in members:
                if m not in panel_node_ids:
                    errors.append(f"Group '{gid}' references unknown node '{m}' in panel '{pid}'.")
            # Check strict 3-tier contrast: don't nest same Morandi tint on same tint
            if not panel.get("wrap_white_card", True) and grp.get("zone_theme") == z_theme and z_theme:
                warnings.append(
                    f"Group '{gid}' uses the same zone_theme '{z_theme}' as parent panel '{pid}' without a white Tier-2 card separator."
                )

        for e_idx, edge in enumerate(panel.get("edges", [])):
            u, v = edge.get("from"), edge.get("to")
            if u not in panel_node_ids:
                errors.append(f"Panel '{pid}' edge #{e_idx}: unknown 'from' node '{u}'.")
            if v not in panel_node_ids:
                errors.append(f"Panel '{pid}' edge #{e_idx}: unknown 'to' node '{v}'.")
            st = edge.get("style", "forward")
            if st not in VALID_WIRE_STYLES:
                warnings.append(f"Panel '{pid}' edge #{e_idx}: unrecognized wire style '{st}'.")
            for pf in ("from_port", "to_port"):
                if edge.get(pf, "auto") not in VALID_PORTS:
                    errors.append(f"Panel '{pid}' edge #{e_idx}: invalid {pf}.")

    for c_idx, callout in enumerate(ir.get("callouts", [])):
        sn, sg, tp = callout.get("from_node"), callout.get("from_group"), callout.get("to_panel")
        if not sn and not sg:
            errors.append(f"Callout #{c_idx} must specify 'from_node' or 'from_group'.")
        if sn and sn not in all_nodes:
            errors.append(f"Callout #{c_idx}: unknown 'from_node' '{sn}'.")
        if sg and sg not in all_groups:
            errors.append(f"Callout #{c_idx}: unknown 'from_group' '{sg}'.")
        if tp not in panel_ids:
            errors.append(f"Callout #{c_idx}: unknown 'to_panel' '{tp}'.")

    return errors, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an ArchIR JSON specification")
    parser.add_argument("arch_ir", type=Path, help="Path to ArchIR .json file")
    args = parser.parse_args()

    if not args.arch_ir.exists():
        sys.stderr.write(f"Error: File not found: {args.arch_ir}\n")
        sys.exit(1)

    try:
        ir = json.loads(args.arch_ir.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"Invalid JSON in {args.arch_ir}: {exc}\n")
        sys.exit(1)

    errors, warnings = validate_ir(ir)
    for w in warnings:
        print(f"[WARN]  {w}")
    for e in errors:
        print(f"[ERROR] {e}")

    if errors:
        print(f"\nValidation FAILED with {len(errors)} error(s) and {len(warnings)} warning(s).")
        sys.exit(1)

    total_nodes = sum(len(p.get("nodes", [])) for p in ir.get("panels", []))
    total_edges = sum(len(p.get("edges", [])) for p in ir.get("panels", []))
    print(
        f"Validation PASSED: {len(ir.get('panels', []))} panel(s), "
        f"{total_nodes} node(s), {total_edges} edge(s), {len(warnings)} warning(s)."
    )


if __name__ == "__main__":
    main()
