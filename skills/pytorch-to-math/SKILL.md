---
name: pytorch-to-math
description: >-
  Translates PyTorch deep learning model code (`nn.Module`) into rigorous,
  hierarchical mathematical specifications (composite function decomposition,
  dimension symbol tables, step-by-step tensor equations with exact shape
  tracking, and ArchIR JSON). Use this skill whenever the user wants to
  understand a deep learning model architecture from code, extract formal math
  equations or dataflow from PyTorch modules, or prepare a model specification
  for diagram rendering.
---

# PyTorch Architecture to Formal Mathematical Specification

Deep learning architectures are hierarchical composite functions over tensor spaces. Never summarize a model vaguely—extract its exact mathematical operators, tensor dimensions, axis permutations, and residual/gating topology.

## Workflow

### Step 1: Run Static AST & Dynamic Shape Tracing

Run [trace_pytorch.py](./scripts/trace_pytorch.py) on the target `.py` file.

1. **First pass (Static AST discovery — zero dependencies)**:
   ```bash
   python3 <skill_dir>/scripts/trace_pytorch.py path/to/model.py
   ```
   Inspect the discovered `nn.Module` classes, `__init__` constructor arguments, and `forward()` tensor operations.

2. **Second pass (Dynamic runtime shape verification — recommended whenever `torch` is available)**:
   Choose **distinct prime or non-colliding integer sizes** for dummy dimensions (e.g., `B=2, L=11, D=64, H=4, d_k=16, N=13`) so every axis maps back unambiguously to its symbol:
   ```bash
   python3 <skill_dir>/scripts/trace_pytorch.py path/to/model.py \
     --class-name MyModel \
     --init-kwargs '{"dim": 64, "n_layers": 2, "n_heads": 4}' \
     --inputs 'float:[2,11,64]' \
     --symbols '{"2":"B", "11":"L", "64":"D", "4":"H", "16":"d_k"}'
   ```
   *(For token ID inputs, pass `--inputs 'int:[2,11]:1000'`.)*

### Step 2: Formulate the Hierarchical Mathematical Specification

Read [formal_math_spec.md](./references/formal_math_spec.md) and produce the structured 5-part mathematical document:

1. **Composite Function Overview**: Write the end-to-end architecture as $f_\Theta = \mathcal{G}_{\text{head}} \circ \dots \circ \mathcal{E}_{\text{in}}$.
2. **Symbol & Dimension Notation Table**: Define every tensor axis ($B, L, D, H, d_k, E, N, V$) and hyperparameter.
3. **Multi-Scale Module Equations**:
   - **Level 0 (Macro Backbone)**: Input representation to final output/loss.
   - **Level 1 (Core Block $\mathcal{B}^{(\ell)}$)**: Explicit Pre-Norm/Post-Norm, residual additions (`+`), and gating products ($\odot$).
   - **Level 2 (Micro Operators)**: Attention/SSM/MoE internal projections, axis permutations, masks, or discretizations.
4. **Formal Algorithm Walkthrough**: Numbered equations annotated with exact tensor spaces ($\in \mathbb{R}^{B \times L \times D}$) and source line numbers.
5. **Implementation Nuances**: Document causal padding truncation, broadcasting rules, KV head repetition, or parameter stability tricks (`-exp(A_log)`).

### Step 3: Emit `ArchIR` JSON (When Diagrams or Interactive Views Are Requested)

When the user also wants architecture figures or interactive visualizations, serialize the extracted hierarchy into a `*.arch.json` file following `paper-arch-figure`'s schema and invoke `paper-arch-figure` or `interactive-arch-explorer`.
