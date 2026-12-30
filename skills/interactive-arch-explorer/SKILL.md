---
name: interactive-arch-explorer
description: >-
  Builds a self-contained interactive HTML explorer combining multi-scale neural
  architecture diagrams, clickable module tensor-shape & formal equation
  inspectors, step-by-step composite function breakdowns, and mapped PyTorch
  source code. Use this skill when helping a user interactively read, compare,
  or present complex deep learning model architectures.
---

# Interactive Neural Architecture & Formal Math Explorer

Compile one or more `ArchIR` (`*.arch.json`) specifications and their PyTorch `.py` implementations into an interactive HTML workspace where clicking any block in the architecture diagram reveals its exact tensor shape mapping, mathematical equation, parameter count, and PyTorch code snippet.

## Workflow

1. **Ensure Rich Node Metadata in `*.arch.json`**:
   Populate `in_shape`, `out_shape`, `math_expr`, `params_expr`, `description`, and `code_snippet` on nodes in your `.arch.json` specification (see `paper-arch-figure/references/arch_ir_schema.md`), as well as top-level `composite_equation`, `symbols`, and `algorithm_steps`.

2. **Validate the `ArchIR` File(s)**:
   ```bash
   python3 <paper_arch_figure_dir>/scripts/validate_arch_ir.py model1.arch.json
   ```

3. **Build the Self-Contained Interactive HTML**:
   ```bash
   python3 <skill_dir>/scripts/build_explorer_html.py \
     model1.arch.json [model2.arch.json ...] \
     --sources model1.py [model2.py ...] \
     -o arch_explorer.html
   ```
   *(If presenting directly inside an Antigravity chat session as an artifact, copy or write the generated HTML to the conversation's artifact directory with `ArtifactMetadata` `UserFacing: true`.)*
