# Research Figure Content Boundaries (Prevent Scope Creep & Rewrites)

Every paper figure has ONE distinct narrative responsibility. Mixing responsibilities makes figures look like bloated marketing slides.

## 1. Fig. 1 — Motivation / Problem Teaser
- **Goal**: Communicate ONLY the **core domain pain point / failure mode** that motivates the paper.
- **Strict Bans**:
  - Do **NOT** cram the proposed method architecture, equation walls, and quantitative bar charts into the same teaser figure.
- **Recommended Pattern**:
  - 2–3 horizontally aligned Tier-1 Morandi cards contrasting real failure cases (embedded Base64 computed samples) alongside a minimalist schematic principle diagram. High visual-to-text ratio.

## 2. Fig. 2 — Overall Architecture
- **Goal**: Show **macroscopic module sequencing**, **inter-module input/output tensors** (with exact symbolic shapes), and **training-time frozen vs. trainable states** (snowflake / flame indicators in top-left legend).
- **Strict Bans**:
  - Do **NOT** dump low-level kernel sizes, internal linear splits, or step-by-step discretization algebra into the macro view; defer those to Fig. 3–5.

## 3. Fig. 3–5 — Detailed Module Diagrams
- **Goal**: Unpack the internal tensor transformations, gating products, residual paths, and mathematical operators of a single core block or novel sub-module.
- **Strict Consistency Rules**:
  - Every variable ($\mathbf{H}^{(\ell)}, \mathbf{Q}, \mathbf{K}, \mathbf{V}, \boldsymbol{\Delta}_t, \overline{\mathbf{A}}_t, \hat{\Phi}$) and module abbreviation MUST match the paper prose and equations **100% 1-to-1**.
  - **NEVER** include undisclosed engineering helper modules, internal Python variable names that aren't in the paper, or colloquial labels (e.g., use `Prediction–Truth` rather than `Pred vs GT`).
  - Keep explanations concise inside the diagram; leave full definitions, dataset sample sizes (`n=...`), and section cross-references to the LaTeX `\caption{...}`.
