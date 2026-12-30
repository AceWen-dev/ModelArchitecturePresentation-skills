# ArchIR v2.0 JSON Schema (Morandi 3-Tier Borderless Specification)

`ArchIR` (`*.arch.json`) connects PyTorch mathematical extraction (`pytorch-to-math`) with the 3-tier borderless Morandi renderer (`render_paper_figure.py`) and interactive explorer (`interactive-arch-explorer`).

## Top-Level Fields

| Field | Type | Description |
| :--- | :--- | :--- |
| `title` | `string` | Document/metadata title (used by explorer & validator; kept out of canvas clutter). |
| `short_tag` | `string` | Optional concise top-right serif-italic tag (e.g., `"Decoder Transformer"`). Leave empty for pure minimalist canvas. |
| `legend` | `array` | Optional explicit top-left legend entries (`{"type": "op"|"state"|"wire", "symbol": "...", "label": "..."}`). If omitted, auto-populated from operators, frozen/trainable flags, and wire styles used in the figure. |
| `panels` | `array` | 1–3 side-by-side Tier-1 Morandi macro zones (`Macro`, `Meso`, `Micro`). |
| `callouts` | `array` | Strictly orthogonal (`0°/90°`) dashed inter-panel zoom connectors (`{"from_node"|"from_group": "...", "to_panel": "..."}`). Zero diagonal lines! |
| `composite_equation`, `symbols`, `algorithm_steps` | metadata | Used by `interactive-arch-explorer` (NOT dumped as clutter onto the publication figure canvas). |

## Panel Object (`panels[*]`)

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `id` | `string` | required | Unique panel ID. |
| `title` | `string` | required | Rendered in **Liberation Serif Bold Italic 14px** in the harmonized Tier-1 deep title color. |
| `tag` | `string` | `""` | Optional compact white pill tag on the top-right of the zone header (e.g., `"× N"` or `"ℤ^{B×L} → ℝ^{B×L×V}"`). |
| `zone_theme` | `string` | auto-cycled | Tier-1 Morandi fill: `"warm_gray"`, `"mist_blue"`, `"sage"`, `"oatmeal"`, `"lilac"`, `"dusty_rose"`. |
| `wrap_white_card` | `boolean` | `true` | Nests a Tier-2 pure white `#FFFFFF` (`sh-card`) container inside the Tier-1 Morandi zone for crisp 3-tier contrast. |
| `direction` | `"TB"` \| `"BT"` | `"TB"` | Vertical flow direction. |
| `row_gap` / `lane_gap` | `number` | `74` / `174` | Pixel spacing per row / lane unit. |

## Node Object (`panels[*].nodes[*]`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Globally unique node ID. |
| `kind` | `string` | `"block"`, `"pill"`, `"op"` (white circle `+`/`⊕`/`⊙`/`⊗`), `"io"`, `"junction"`, `"slices"` (bare 3D skewed feature-map slices, ZERO white frames), or `"image"` (Base64 real-data thumbnail). |
| `role` | `string` | Semantic role mapping automatically to a Tier-3 Morandi swatch (`"io"`, `"embed"`, `"backbone"`, `"linear"`, `"norm"`, `"attention"`, `"ssm"`, `"conv"`, `"activation"`, `"memory"`, `"loss"`, `"op"`, `"neutral"`). |
| `swatch` | `string` | Optional explicit Tier-3 Morandi swatch override (`"mist_blue"`, `"mist_blue_soft"`, `"slate_teal"`, `"terracotta"`, `"butter_cream"`, `"sage_leaf"`, `"muted_lilac"`, `"deep_lilac"`, `"dusty_pink"`, `"warm_stone"`). |
| `row` / `lane` | `number` | Grid coordinates (keep siblings on the same row `>= 0.85` lanes apart). |
| `label` / `sublabel` | `string` | Concise keyword + math formula (`11.2px` Bold / `9.8px`). Supports `\hat{...}` vector chevrons. |
| `frozen` / `trainable` | `boolean` | Displays a crisp vector snowflake or flame icon inside the node and adds it to the top-left legend. |

## Edge Object (`panels[*].edges[*]`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `from` / `to` | `string` | Source and target node IDs within the same panel. |
| `style` | `string` | `"forward"` (solid `#3D444E`, width `1.55`), `"stopgrad"` (dashed `#58606A`, `4.5 3`), or `"loss"` (dashed `#9A525C`, `4.5 3`). |
| `via_lane` | `number` | Orthogonal bypass lane for residual/skip wires so wires NEVER cross boxes. |
| `label` / `label_pos` | `string` / `number` | Concise tensor shape or symbol tag along the wire. |
