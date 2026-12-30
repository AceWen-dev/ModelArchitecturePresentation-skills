# Formal Mathematical Specification: Decoder-Only Transformer (`LlamaTransformer`)

> Generated from [`llama_transformer.py`](./llama_transformer.py) via **`pytorch-to-math`**.

## 1. Composite Function Overview (复合函数总览)

Given a batch of token index sequences $\mathbf{X}_{\text{tok}} \in \{0, \dots, V-1\}^{B \times L}$, the autoregressive Transformer defines a parameterized mapping $f_\Theta : \{0, \dots, V-1\}^{B \times L} \to \mathbb{R}^{B \times L \times V}$ composed of $N_{\text{layers}}$ homogeneous Pre-Norm residual blocks:

$$
f_\Theta(\mathbf{X}_{\text{tok}}) = \left(\mathcal{G}_{\text{head}} \circ \mathsf{RMSNorm}_{\text{final}} \circ \mathcal{B}^{(N_{\text{layers}})} \circ \dots \circ \mathcal{B}^{(1)} \circ \mathcal{E}_{\text{tok}}\right)(\mathbf{X}_{\text{tok}})
$$

where each block $\mathcal{B}^{(\ell)} : \mathbb{R}^{B \times L \times D} \to \mathbb{R}^{B \times L \times D}$ is the composition of two residual operators:

$$
\mathcal{B}^{(\ell)} = \left(\mathrm{Id} + \mathsf{SwiGLU}^{(\ell)} \circ \mathsf{RMSNorm}_{\text{ffn}}^{(\ell)}\right) \circ \left(\mathrm{Id} + \mathsf{GQA}_{\text{RoPE}}^{(\ell)} \circ \mathsf{RMSNorm}_{\text{attn}}^{(\ell)}\right)
$$

---

## 2. Symbol & Dimension Notation Table (符号与维度定义表)

| Symbol | Code Identifier | Domain / Typical Relation | Meaning |
| :---: | :--- | :--- | :--- |
| $B$ | `bsz` | $\mathbb{N}_+$ | Batch size |
| $L$ | `seq_len` | $\mathbb{N}_+$ | Sequence length (causal time axis) |
| $V$ | `vocab_size` | $\mathbb{N}_+$ | Vocabulary size |
| $D$ | `dim` | $H \cdot d_k$ | Model hidden stream dimension |
| $H$ | `n_heads` | $\mathbb{N}_+$ | Number of Query attention heads |
| $H_{kv}$ | `n_kv_heads` | $H \bmod H_{kv} = 0$ | Number of Key/Value heads ($G = H / H_{kv}$ queries per KV group) |
| $d_k$ | `head_dim` | $D / H$ | Per-head subspace dimension (must be even for RoPE) |
| $D_{\text{ffn}}$ | `ffn_dim` | $\approx \frac{8}{3} D$ | Intermediate SwiGLU expansion dimension |

---

## 3. Hierarchical Module Equations (分层模块数学形式化)

### Level 0: Macro Backbone (`LlamaTransformer.forward`, L127–135)
1. **Token Embedding Lookup**:
   $$\mathbf{H}^{(0)} = \mathbf{W}_E[\mathbf{X}_{\text{tok}}] \in \mathbb{R}^{B \times L \times D}, \quad \mathbf{W}_E \in \mathbb{R}^{V \times D}$$
2. **Layer-wise Residual Composition** ($\ell = 1, \dots, N_{\text{layers}}$):
   $$\mathbf{H}^{(\ell)} = \mathcal{B}^{(\ell)}\!\left(\mathbf{H}^{(\ell-1)}; \mathbf{C}_{\cos}, \mathbf{C}_{\sin}\right) \in \mathbb{R}^{B \times L \times D}$$
3. **Final Normalization & Vocabulary Projection**:
   $$\mathbf{Y} = \mathsf{RMSNorm}\!\left(\mathbf{H}^{(N_{\text{layers}})}; \boldsymbol{\gamma}_f\right) \mathbf{W}_{\text{head}} \in \mathbb{R}^{B \times L \times V}, \quad \mathbf{W}_{\text{head}} \in \mathbb{R}^{D \times V}$$

### Level 1: Pre-Norm Residual Block (`TransformerBlock.forward`, L98–101)
For layer input $\mathbf{H}^{(\ell-1)} \in \mathbb{R}^{B \times L \times D}$:

$$
\begin{aligned}
\mathbf{A}^{(\ell)} &= \mathbf{H}^{(\ell-1)} + \mathsf{GQA}^{(\ell)}\!\left(\mathsf{RMSNorm}\!\left(\mathbf{H}^{(\ell-1)}; \boldsymbol{\gamma}_1^{(\ell)}\right), \mathbf{C}_{\cos}, \mathbf{C}_{\sin}\right) \in \mathbb{R}^{B \times L \times D} \\
\mathbf{H}^{(\ell)} &= \mathbf{A}^{(\ell)} + \mathsf{SwiGLU}^{(\ell)}\!\left(\mathsf{RMSNorm}\!\left(\mathbf{A}^{(\ell)}; \boldsymbol{\gamma}_2^{(\ell)}\right)\right) \in \mathbb{R}^{B \times L \times D}
\end{aligned}
$$

where $\mathsf{RMSNorm}(\mathbf{x}; \boldsymbol{\gamma}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{D}\sum_{i=1}^D x_i^2 + \epsilon}} \odot \boldsymbol{\gamma}$ ($\epsilon = 10^{-6}$).

### Level 2: Micro Operators

#### (A) Grouped-Query Causal Self-Attention with RoPE (`GroupedQueryAttention.forward`, L61–80)
Given normalized input $\mathbf{U} \in \mathbb{R}^{B \times L \times D}$:
1. **Subspace Projections & Axis Permutation**:
   $$
   \begin{aligned}
   \mathbf{Q} &= \mathsf{Permute}_{1\leftrightarrow 2}\!\left(\mathsf{Reshape}(\mathbf{U}\mathbf{W}_Q)\right) \in \mathbb{R}^{B \times H \times L \times d_k}, \quad \mathbf{W}_Q \in \mathbb{R}^{D \times (H d_k)} \\
   \mathbf{K}_0 &= \mathsf{Permute}_{1\leftrightarrow 2}\!\left(\mathsf{Reshape}(\mathbf{U}\mathbf{W}_K)\right) \in \mathbb{R}^{B \times H_{kv} \times L \times d_k}, \quad \mathbf{W}_K \in \mathbb{R}^{D \times (H_{kv} d_k)} \\
   \mathbf{V}_0 &= \mathsf{Permute}_{1\leftrightarrow 2}\!\left(\mathsf{Reshape}(\mathbf{U}\mathbf{W}_V)\right) \in \mathbb{R}^{B \times H_{kv} \times L \times d_k}, \quad \mathbf{W}_V \in \mathbb{R}^{D \times (H_{kv} d_k)}
   \end{aligned}
   $$
2. **Rotary Position Embedding (`apply_rope`, L38–41)**:
   For position $t \in \{0,\dots,L-1\}$ and frequency index $j \in \{0,\dots,d_k/2 - 1\}$ with $\theta_j = 10000^{-2j/d_k}$:
   $$\tilde{\mathbf{Q}} = \mathbf{Q} \odot \cos\boldsymbol{\Theta} + \mathsf{RotHalf}(\mathbf{Q}) \odot \sin\boldsymbol{\Theta}, \quad \mathsf{RotHalf}([\mathbf{x}_1 \,\|\, \mathbf{x}_2]) = [-\mathbf{x}_2 \,\|\, \mathbf{x}_1]$$
   and similarly $\tilde{\mathbf{K}}_0 = \mathsf{RoPE}(\mathbf{K}_0) \in \mathbb{R}^{B \times H_{kv} \times L \times d_k}$.
3. **KV Head Group Broadcast (`repeat_interleave`, L69–71)**:
   $$\tilde{\mathbf{K}} = \mathsf{Repeat}_{G}(\tilde{\mathbf{K}}_0) \in \mathbb{R}^{B \times H \times L \times d_k}, \quad \tilde{\mathbf{V}} = \mathsf{Repeat}_{G}(\mathbf{V}_0) \in \mathbb{R}^{B \times H \times L \times d_k}, \quad G = \frac{H}{H_{kv}}$$
4. **Causal Scaled Dot-Product & Output Merge**:
   $$\mathbf{P} = \mathsf{Softmax}_{-1}\!\left(\frac{\tilde{\mathbf{Q}}\tilde{\mathbf{K}}^\top}{\sqrt{d_k}} + \mathbf{M}_{\text{causal}}\right) \in \mathbb{R}^{B \times H \times L \times L}, \quad (\mathbf{M}_{\text{causal}})_{t,s} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}$$
   $$\mathbf{O} = \mathsf{Reshape}\!\left(\mathsf{Permute}_{1\leftrightarrow 2}(\mathbf{P}\tilde{\mathbf{V}})\right)\mathbf{W}_O \in \mathbb{R}^{B \times L \times D}$$

#### (B) SwiGLU Feed-Forward Network (`SwiGLUFFN.forward`, L91–93)
For normalized input $\mathbf{M} \in \mathbb{R}^{B \times L \times D}$:
$$\mathsf{SwiGLU}(\mathbf{M}) = \Big(\mathsf{SiLU}(\mathbf{M}\mathbf{W}_{\text{gate}}) \odot (\mathbf{M}\mathbf{W}_{\text{up}})\Big)\mathbf{W}_{\text{down}} \in \mathbb{R}^{B \times L \times D}$$
where $\mathsf{SiLU}(z) = z \cdot (1 + e^{-z})^{-1}$ and $\mathbf{W}_{\text{gate}}, \mathbf{W}_{\text{up}} \in \mathbb{R}^{D \times D_{\text{ffn}}}$, $\mathbf{W}_{\text{down}} \in \mathbb{R}^{D_{\text{ffn}} \times D}$.

---

## 4. Implementation Nuances Verified by `trace_pytorch.py`

1. **Split-Half vs Interleaved RoPE**: [`rotate_half`](./llama_transformer.py#L32-L35) pairs coordinate $j$ with coordinate $j + d_k/2$ (HuggingFace LLaMA convention) rather than adjacent even/odd indices $(2j, 2j+1)$ (Meta original LLaMA C++ convention). Both are isomorphic up to a permutation of rows in $\mathbf{W}_Q, \mathbf{W}_K$.
2. **RoPE Broadcast Alignment**: `cos, sin` have shape `[1, 1, L, d_k]`, broadcasting cleanly across both `[B, H, L, d_k]` (for $\mathbf{Q}$) and `[B, H_kv, L, d_k]` (for $\mathbf{K}_0$ *before* `repeat_interleave`, saving $(G-1) H_{kv}$ redundant rotary multiplications!).
3. **Zero Bias Linear Layers**: All seven linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, and `lm_head`) set `bias=False`.
