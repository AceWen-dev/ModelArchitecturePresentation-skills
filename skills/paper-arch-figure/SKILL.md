---
name: paper-arch-figure
description: >-
  Generates publication-grade, top-journal/conference neural architecture and
  motivation figures using a 3-tier borderless Morandi SVG design system,
  strictly orthogonal routing, real-data Base64 embedding, Headless Chrome
  true-vector PDF export, and 220-DPI pdftoppm preview verification. Use this
  skill whenever the user asks to design, draw, refine, or export a research
  paper teaser figure (Fig.1), overall architecture diagram (Fig.2), or detailed
  module diagram (Fig.3–5) from PyTorch code, equations, or paper drafts.
---

# Publication-Grade Morandi Neural Architecture Figure Skill

## Technical Pipeline & Strict Bans

- **Gold-Standard Rendering Pipeline**:
  `Single reproducible Python script -> Exact-coordinate SVG (with optional Base64 real-data thumbnails)` → `Fixed-size @page HTML (@page { size: W_in H_in; margin: 0; })` → `Headless Chrome True-Vector PDF` → `pdftoppm -png -r 220 -singlefile` preview PNG.
  ```bash
  google-chrome --headless=new --disable-gpu --no-sandbox --disable-dev-shm-usage \
    --print-to-pdf-no-header --print-to-pdf=out.pdf file://in.html
  pdftoppm -png -r 220 -singlefile out.pdf out_preview
  ```
  Use the reusable helpers in [morandi_svg.py](./scripts/morandi_svg.py) for custom figures (e.g., Fig.1 Teasers, multi-modal diagrams) or compile declarative `*.arch.json` specifications with [render_paper_figure.py](./scripts/render_paper_figure.py).
- **Hard Bans**:
  - **NEVER** use Matplotlib `FancyBboxPatch` for complex architecture diagrams.
  - **NEVER** use text-to-image generative models for figures containing equations, arrows, or module topologies.
  - **NEVER** draw harsh dark outlines around cards or white rectangular frames around 3D stacked feature maps.

## Required Reference Reading

Before designing any figure, read:
- [morandi_design_system.md](./references/morandi_design_system.md) — Exact 3-tier borderless Morandi hex palette, soft shadow filters, 6 anti-AI-stiffness iron laws, typography, and vector math-hat conventions.
- [figure_content_boundaries.md](./references/figure_content_boundaries.md) — Strict scope boundaries for Fig.1 Motivation Teasers vs. Fig.2 Overall Architectures vs. Fig.3–5 Module Diagrams.
- [arch_ir_schema.md](./references/arch_ir_schema.md) — Declarative `ArchIR` JSON format (when using `render_paper_figure.py`).

---

## Mandatory 5-Step Closed-Loop SOP

Follow all 5 steps in strict order. Do **NOT** skip Step 1, Step 3, or Step 4.

### Step 1: Contract First (Do NOT Write Code Immediately)
Before writing any plotting code or `.arch.json`, state and verify:
1. **Single Purpose**: What is the ONE story of this figure? (`Motivation Teaser` / `Overall Architecture` / `Single Module Detail`). Enforce [figure_content_boundaries.md](./references/figure_content_boundaries.md).
2. **Symbol & Name Inventory**: List every module title, operator, and math symbol that will appear in the figure, verifying **100% 1-to-1 consistency** with the paper text and equations (zero undisclosed sub-modules, zero internal code variable nicknames, zero colloquialisms like `Pred vs GT` — use `Prediction–Truth`).
3. **3-Tier Visual Hierarchy Plan**: Assign Tier-1 Morandi zone fills, Tier-2 pure white `#FFFFFF` cards, and Tier-3 borderless leaf swatches with zero same-color-on-same-color stacking.

### Step 2: Code-Driven Generation (into `scratch/` First)
Write intermediate drafts to `scratch/` (never clutter the paper's `figures/` directory during iteration):
- **Option A (Declarative `ArchIR`)**:
  ```bash
  python3 <skill_dir>/scripts/validate_arch_ir.py scratch/model.arch.json
  python3 <skill_dir>/scripts/render_paper_figure.py scratch/model.arch.json \
    -o scratch/model_arch.svg --pdf --png --dpi 220
  ```
- **Option B (Custom Figure Script importing `morandi_svg.py`)**:
  Import `TIER1_ZONES`, `TIER3_LEAVES`, `build_svg_defs`, `render_rich_text`, `render_tensor_slices`, `encode_image_base64`, `render_compact_legend`, and `export_publication_artifacts` from [morandi_svg.py](./scripts/morandi_svg.py).

### Step 3: Mandatory Visual Self-Check (Agent MUST Inspect the Rendered PNG)
Immediately open the generated `*_preview.png` / `.png` using `view_file` and audit **all 6 Visual Redlines**:
1. **Text Integrity**: Any clipped text, box overflow, or overlap with wires/arrows?
2. **Zero Crossings & Zero Diagonals**: Are ALL wires strictly orthogonal (`0° / 90° / 180° / 270°`) with zero crossings and clean semantic line styles (`#3D444E` solid `1.55`, `#58606A` dashed `4.5 3` for `sg[·]`, `#9A525C` dashed for loss)?
3. **3-Tier Figure-Ground Contrast**: Are all cards `stroke="none"` with soft shadows (`sh-zone` / `sh-card` / `sh-leaf`) and ZERO same-color-on-same-color muddiness?
4. **Bare 3D Tensor Slices**: If 3D stacked feature maps appear, are they bare `<clipPath rx="3.2">` skewed slices (`skewY(-13) scale(0.68, 1.0)` + `sh-slice`) with ZERO clunky white outer frames?
5. **Compact Legend Completeness**: Does the top-left legend explain every operator (`+`, `⊕`, `⊙`, `×`, `Concat`), state icon (Frozen / Trainable), and dashed wire style used in the figure?
6. **Symbol & Content Purity**: Do all symbols match the paper 100%, with zero PPT prose walls, cohort sample-size footnotes (`n=207`), or section numbers baked into the canvas?

If ANY redline fails, fix the coordinates/spacing/styling and re-render until all 6 pass cleanly.

### Step 4: Preview & User Sign-Off Before Filing
Present the verified `.png` preview to the user for explicit review of **color harmony, layout rhythm, and content boundaries** before overwriting final manuscript assets.

### Step 5: Directory Hygiene & Final Filing
Only after user approval:
- Copy ONLY the final publication `.pdf`, `.png`, and reproducible Python source script (or `.arch.json`) into the target `figures/` directory (and recompile the LaTeX manuscript if applicable).
- Keep all intermediate experiments, abandoned drafts, and temporary HTML files strictly inside `scratch/`.
