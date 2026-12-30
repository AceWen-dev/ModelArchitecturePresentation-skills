# Formal Mathematical Notation Specification for Deep Learning Models

Use this convention when translating PyTorch `nn.Module` implementations into formal mathematical specifications (inspired by DeepMind's *Formal Algorithms for Transformers*).

## 1. Typography & Tensor Spaces

- **Scalars / Indices / Dimensions**: Italic lightface ($B, L, D, H, d_k, N, t, \ell, \epsilon$).
- **Vectors**: Bold lowercase ($\mathbf{x}, \mathbf{h}_t, \mathbf{z}$).
- **Matrices & Higher-Order Tensors**: Bold uppercase ($\mathbf{X}, \mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{W}_Q, \overline{\mathbf{A}}$).
- **Explicit Domain Declaration**: Every intermediate variable MUST declare its exact tensor space on first definition, e.g.:
  $$\mathbf{X} \in \mathbb{R}^{B \times L \times D}, \quad \mathbf{Q} \in \mathbb{R}^{B \times H \times L \times d_k}$$
  Never omit batch or head axes when reshaping or broadcasting occurs in `forward()`.

## 2. Standard Operator Notation

| PyTorch Operation | Formal Mathematical Expression | Notes |
| :--- | :--- | :--- |
| `nn.Linear(D_in, D_out, bias=False)` | $\mathbf{Y} = \mathbf{X}\mathbf{W}, \;\; \mathbf{W} \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$ | Note PyTorch stores `weight` transposed as `[D_out, D_in]` (`x @ W.T`); explicitly state convention once. |
| `x.view(B, L, H, d_k).transpose(1, 2)` | $\mathbf{Q} = \mathsf{SplitHeads}_H(\mathbf{X}\mathbf{W}_Q) \in \mathbb{R}^{B \times H \times L \times d_k}$ | Explicitly show axis permutation $(B, L, H \cdot d_k) \mapsto (B, H, L, d_k)$. |
| Element-wise Hadamard gate (`a * b`) | $\mathbf{a} \odot \mathbf{b}$ | Reserve $\odot$ for element-wise product and $\cdot$ or juxtaposition for matrix multiplication. |
| Residual connection (`x + sublayer(x)`) | $\mathbf{H}' = \mathbf{H} + \mathcal{F}(\mathsf{Norm}(\mathbf{H}))$ | Distinguish Pre-Norm vs Post-Norm explicitly. |
| Concatenation (`torch.cat([a, b], dim=-1)`) | $[\mathbf{a} \,\|\, \mathbf{b}] \in \mathbb{R}^{\dots \times (D_a + D_b)}$ | Specify concatenation axis. |
| Chunk / Split (`x.chunk(2, dim=-1)`) | $(\mathbf{u}, \mathbf{v}) = \mathsf{Split}_{-1}(\mathbf{Z}), \;\; \mathbf{u}, \mathbf{v} \in \mathbb{R}^{B \times L \times E}$ | Always write shapes of resulting branches. |
| Depthwise 1D Convolution (`groups=E`) | $\mathbf{U}' = \mathsf{DWConv1D}_{k}(\mathbf{U}) \in \mathbb{R}^{B \times L \times E}$ | Note causal padding (`padding=k-1` truncated to `:L`) when present! |
| RMSNorm | $\mathsf{RMSNorm}(\mathbf{x}; \boldsymbol{\gamma}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{D}\sum_{i=1}^D x_i^2 + \epsilon}} \odot \boldsymbol{\gamma}$ | Contrast with LayerNorm (no mean centering $\mu$). |

## 3. Mandatory Output Structure for `pytorch-to-math`

Every formal mathematical breakdown MUST contain these 5 sections in order:

1. **Composite Function Overview (复合函数总览)**:
   Write the full end-to-end model as a functional composition:
   $$f_\Theta = \mathcal{G}_{\text{head}} \circ \mathsf{Norm}_{\text{final}} \circ \left(\bigcirc_{\ell=1}^{N_{\text{layers}}} \mathcal{B}^{(\ell)}\right) \circ \mathcal{E}_{\text{embed}}$$
2. **Symbol & Hyperparameter Table (符号与维度定义表)**:
   Markdown table listing every symbol ($B, L, D, H, d_k, E, N, V$), its meaning, typical value, and code variable name.
3. **Hierarchical Module Equations (分层模块数学形式化)**:
   - **Level 0 (Macro Backbone)**
   - **Level 1 (Core Repeated Block $\mathcal{B}^{(\ell)}$)**
   - **Level 2 (Key Sub-Operators, e.g., RoPE + GQA, SwiGLU, Selective SSM Discretization & Scan)**
4. **Formal Algorithm Box (带维度追踪的算法伪代码)**:
   Numbered step-by-step equations with `[Shape]` and `(Code Line Ref)` aligned on every step.
5. **Hidden Engineering Details & Broadcasting Nuances (代码中的关键实现细节)**:
   Highlight subtle details easy to miss in papers: causal slicing `[:, :L]`, KV-head `repeat_interleave`, log-space parameterization `A = -exp(A_log)`, numerical stability `float32` upcasting, or weight tying.
