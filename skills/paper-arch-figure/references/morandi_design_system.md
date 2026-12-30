# 3-Tier Borderless Morandi Design System & 6 Anti-AI-Stiffness Iron Laws

## 1. Exact 3-Tier Borderless Morandi Palette (`stroke="none"`)

Never put harsh black or saturated borders around cards. Separate visual hierarchy strictly through **luminance contrast across 3 tiers** plus soft `feDropShadow` filters (`sh-zone`, `sh-card`, `sh-leaf`, `sh-slice`):

### Tier 1 · Outer Macro Zones (`stroke="none"`, `filter="url(#sh-zone)"`)
Low-saturation pale Morandi washes that group macroscopic stages:

| Zone Name (`zone_theme`) | Background Hex | Harmonized Title Hex | Typical Use |
| :--- | :---: | :---: | :--- |
| `warm_gray` | `#ECEBE8` | `#262B31` | Neutral Macro Backbone / Input Preparation |
| `mist_blue` | `#E6ECF1` | `#2F4A62` | Core Encoder / Decoder / Linear Projections |
| `sage` | `#E8EFEA` | `#2D4D3B` | State-Space / Memory / Geometric Priors |
| `oatmeal` | `#F3ECE3` | `#5C3C28` | Convolutional / Normalization / Preprocessing |
| `lilac` | `#EDE9F1` | `#49375C` | Attention / Cross-Modal Fusion |
| `dusty_rose` | `#F2E9EB` | `#9A525C` | Supervision / Loss / Gating Objectives |

### Tier 2 · Mid-Level Sub-Module Cards (`#FFFFFF`, `stroke="none"`, `filter="url(#sh-card)"`)
Pure white `#FFFFFF` cards nested inside pale Tier-1 zones to establish crisp figure-ground contrast and visual breathing room. **NEVER nest the same color tint directly on the same tint.**

### Tier 3 · Innermost Functional Leaf Nodes (`stroke="none"`, `filter="url(#sh-leaf)"`)
High-readability Morandi fills with harmonized deep text colors (**strictly ban pure red, pure blue, neon green**):

| Swatch Key (`swatch`) | Fill Hex | Title Hex | Description Hex | Semantic Roles |
| :--- | :---: | :---: | :---: | :--- |
| `mist_blue` / `mist_blue_soft` | `#C3D2DF` / `#D2DEE8` | `#2F4A62` | `#424A54` | Backbone / Linear / Embedding |
| `slate_teal` | `#BAD1CC` | `#2D4D3B` | `#424A54` | Selective SSM / State Scan |
| `terracotta` | `#E6CCB7` | `#5C3C28` | `#424A54` | Conv1D / Conv2D / Spatial Mixing |
| `butter_cream` | `#E8DAB6` | `#5C3C28` | `#424A54` | RMSNorm / LayerNorm |
| `sage_leaf` | `#C2D5C6` | `#2D4D3B` | `#424A54` | Memory / HiPPO $A$ / KV Cache |
| `muted_lilac` / `deep_lilac` | `#D3C7DC` / `#C5B7D2` | `#49375C` | `#424A54` | Attention / RoPE / Routing |
| `dusty_pink` | `#E4C4C9` | `#9A525C` | `#424A54` | SiLU / Softplus Gate / Loss |
| `warm_stone` | `#DCD9D2` | `#262B31` | `#424A54` | I/O Tensor Nodes / Neutral Ops |

- **Body & Secondary Typography**: Charcoal `#262B31`, secondary `#424A54` / `#58606A`.

---

## 2. The 6 Iron Laws Against "Stiff AI-Template Figures"

1. **Zero Crossings + Zero Diagonals**:
   - Every connector MUST be strictly orthogonal (`0° / 90° / 180° / 270°`). Re-order rows or lanes rather than drawing diagonal lines or crossing arrows!
   - Three semantic wire styles:
     - **Forward dataflow**: solid charcoal `#3D444E`, width `1.55`
     - **Stop-gradient `sg[·]` / control parameters**: dashed slate `#58606A`, `stroke-dasharray="4.5 3"`
     - **Loss / supervision flow**: dashed muted crimson `#9A525C`, `stroke-dasharray="4.5 3"`
2. **Bare 3D Stacked Feature Maps (NO White Frames)**:
   - Use `<clipPath>` with `rx="3.2"`, transform `skewY(-13) scale(0.68, 1.0)`, and `filter="url(#sh-slice)"` staggered cleanly without enclosing each slice in a thick white rectangular frame.
3. **Compact Top-Left Legend Strip**:
   - Whenever `+`, `⊕`, `⊙`, `×`, `Concat`, Frozen (snowflake), Trainable (flame), or dashed lines appear, include a compact legend bar in the top-left corner so readers never guess symbols.
4. **Real Computed Thumbnails Over Empty Placeholder Boxes**:
   - For input images, depth maps, valid masks, Sobel spatial gradients, or radial distance fields, compute real thumbnails in Python and embed them as Base64 PNGs (`morandi_svg.encode_image_base64()`).
5. **Typography & Vector Math Hats**:
   - Macro zone title: `Liberation Serif` / Georgia **Bold Italic `14px`**
   - Functional leaf title: `Liberation Sans` / Arial **Bold `11.2px`**; secondary math/notes `9.6–10.6px`
   - Circumflex hats (e.g., $\hat{\Phi}$, $\hat{H}$): drawn with vector SVG `<path>` chevrons (`morandi_svg.render_rich_text`) to eliminate cross-OS font accent drift.
6. **Minimalist Canvas (Zero PPT Clutter)**:
   - Keep only **keywords, core math symbols, and clean dataflow** on the canvas. Never dump explanatory paragraphs, cohort counts (`Merged Cohort, n=207`), or section references (`Sec. 3.2`) into figure whitespace — those belong in the LaTeX Caption.
