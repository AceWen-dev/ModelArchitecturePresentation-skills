# Formal Mathematical Specification: Mamba (`MambaLM` / Selective SSM S6)

> Generated from [`mamba_ssm.py`](./mamba_ssm.py) via **`pytorch-to-math`**.

## 1. Composite Function Overview (复合函数总览)

Given token sequence $\mathbf{X}_{\text{tok}} \in \{0, \dots, V-1\}^{B \times L}$, Mamba replaces both Attention and MLP sublayers with a **single unified Gated Selective SSM Block** $\mathcal{M}^{(\ell)} : \mathbb{R}^{B \times L \times D} \to \mathbb{R}^{B \times L \times D}$ per residual layer:

$$
f_\Theta(\mathbf{X}_{\text{tok}}) = \left(\mathcal{G}_{\text{head}} \circ \mathsf{RMSNorm}_{\text{final}} \circ \mathcal{M}^{(N_{\text{layers}})} \circ \dots \circ \mathcal{M}^{(1)} \circ \mathcal{E}_{\text{tok}}\right)(\mathbf{X}_{\text{tok}})
$$

where each residual layer is:

$$
\mathcal{M}^{(\ell)}(\mathbf{H}) = \mathbf{H} + \mathsf{OutProj}^{(\ell)}\!\Big( \mathsf{S6Scan}^{(\ell)}\!\big(\mathsf{SiLU}(\mathsf{CausalDWConv1D}(\mathbf{U}))\big) \;\odot\; \mathsf{SiLU}(\mathbf{Z}) \Big), \quad [\mathbf{U} \,\|\, \mathbf{Z}] = \mathsf{RMSNorm}(\mathbf{H})\mathbf{W}_{\text{in}}^{(\ell)}
$$

---

## 2. Symbol & Dimension Notation Table (符号与维度定义表)

| Symbol | Code Identifier | Domain / Typical Value | Meaning |
| :---: | :--- | :--- | :--- |
| $B$ | `bsz` | $\mathbb{N}_+$ | Batch size |
| $L$ | `seq_len` | $\mathbb{N}_+$ | Sequence length |
| $D$ | `dim` | $\mathbb{N}_+$ | Residual stream hidden dimension |
| $E$ | `d_inner` | $\text{expand} \cdot D = 2D$ | Expanded internal channel dimension |
| $N$ | `d_state` | $16$ (or $13$ in trace) | Latent SSM state dimension per channel |
| $R$ | `dt_rank` | $\lceil D / 16 \rceil$ | Low-rank bottleneck dimension for step size $\boldsymbol{\Delta}$ |
| $k$ | `d_conv` | $4$ | Causal 1D depthwise convolution kernel width |
| $V$ | `vocab_size` | $\mathbb{N}_+$ | Vocabulary size |

---

## 3. Hierarchical Module Equations (分层模块数学形式化)

### Level 1: Dual-Branch Gated Mamba Block (`MambaBlock.forward`, L99–116)
Given Pre-Normalized input $\tilde{\mathbf{H}} = \mathsf{RMSNorm}(\mathbf{H}^{(\ell-1)}) \in \mathbb{R}^{B \times L \times D}$:

1. **Dual-Branch Linear Expansion & Split**:
   $$[\mathbf{U} \,\|\, \mathbf{Z}] = \tilde{\mathbf{H}} \mathbf{W}_{\text{in}} \in \mathbb{R}^{B \times L \times 2E}, \quad \mathbf{U}, \mathbf{Z} \in \mathbb{R}^{B \times L \times E}$$
2. **Local Causal Convolution Branch**:
   $$\mathbf{X} = \mathsf{SiLU}\!\left( \mathsf{DWConv1D}_{k}\!\left(\mathbf{U}^\top\right)_{:, :, :L}^\top \right) \in \mathbb{R}^{B \times L \times E}$$
3. **Selective SSM Sequence Transformation**:
   $$\mathbf{Y} = \mathsf{S6Scan}(\mathbf{X}) \in \mathbb{R}^{B \times L \times E}$$
4. **Multiplicative SiLU Gate & Down-Projection**:
   $$\mathbf{O} = \big(\mathbf{Y} \odot \mathsf{SiLU}(\mathbf{Z})\big)\mathbf{W}_{\text{out}} \in \mathbb{R}^{B \times L \times D}, \quad \mathbf{W}_{\text{out}} \in \mathbb{R}^{E \times D}$$

### Level 2: Selective State Space Mechanism S6 (`selective_scan`, L68–97)
Unlike Linear Time-Invariant (LTI) SSMs (S4) where $(\Delta, \mathbf{B}, \mathbf{C})$ are static parameters, Mamba projects them **dynamically from the input token representation $\mathbf{X} \in \mathbb{R}^{B \times L \times E}$**:

1. **Data-Dependent Parameter Selection (`x_proj`, `dt_proj`, L109–112)**:
   $$[\boldsymbol{\delta}_{\text{raw}} \,\|\, \mathbf{B} \,\|\, \mathbf{C}] = \mathbf{X}\mathbf{W}_x \in \mathbb{R}^{B \times L \times (R + 2N)}$$
   where $\boldsymbol{\delta}_{\text{raw}} \in \mathbb{R}^{B \times L \times R}$ and $\mathbf{B}, \mathbf{C} \in \mathbb{R}^{B \times L \times N}$. Step size $\boldsymbol{\Delta}$ is expanded back to $E$ channels via a low-rank projection with positive Softplus activation:
   $$\boldsymbol{\Delta} = \mathsf{Softplus}(\boldsymbol{\delta}_{\text{raw}}\mathbf{W}_\Delta + \mathbf{b}_\Delta) = \log\!\big(1 + \exp(\boldsymbol{\delta}_{\text{raw}}\mathbf{W}_\Delta + \mathbf{b}_\Delta)\big) \in \mathbb{R}_+^{B \times L \times E}$$
2. **Discretization of Continuous State System**:
   With diagonal state decay matrix $\mathbf{A} = -\exp(\mathbf{A}_{\log}) \in \mathbb{R}_{<0}^{E \times N}$:
   $$\overline{\mathbf{A}}_{b,t,e,n} = \exp\!\left(\Delta_{b,t,e} \cdot A_{e,n}\right) \in (0, 1)^{B \times L \times E \times N}$$
   $$(\overline{\mathbf{B}}\mathbf{X})_{b,t,e,n} = \Delta_{b,t,e} \cdot B_{b,t,n} \cdot X_{b,t,e} \in \mathbb{R}^{B \times L \times E \times N}$$
3. **Time-Varying Linear State Recurrence & Skip Readout**:
   Initializing $\mathbf{h}_0 = \mathbf{0} \in \mathbb{R}^{B \times E \times N}$, for $t = 1, \dots, L$:
   $$\mathbf{h}_t = \overline{\mathbf{A}}_t \odot \mathbf{h}_{t-1} + (\overline{\mathbf{B}}\mathbf{X})_t \in \mathbb{R}^{B \times E \times N}$$
   $$\mathbf{y}_t = \sum_{n=1}^{N} \mathbf{h}_{t,:,n} \, C_{t,n} + \mathbf{d}_{\text{skip}} \odot \mathbf{x}_t \in \mathbb{R}^{B \times E}$$

---

## 4. Implementation Nuances Verified by `trace_pytorch.py`

1. **Causal Convolution Padding & Truncation**: Dynamic tracing confirmed `conv1d` receives `[B, E, L]` and outputs `[B, E, L + k - 1]` (because PyTorch symmetric `padding = k - 1` pads both left and right). Slicing `[:, :, :seq_len]` discards the `k - 1` future-leaking right-hand outputs, making the convolution strictly causal.
2. **4D Latent State Expansion**: Inside `selective_scan`, each of the $E$ expanded channels maintains its own independent $N$-dimensional latent vector ($\mathbf{h}_t \in \mathbb{R}^{B \times E \times N}$), while $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^{B \times N}$ are shared across the $E$ channels at time $t$.
3. **Stability Guarantee via $-\exp(\mathbf{A}_{\log})$**: Since $A_{e,n} < 0$ and $\Delta_{b,t,e} > 0$ (via Softplus), every discretized decay factor satisfies $0 < \overline{A}_{b,t,e,n} < 1$, preventing exploding recurrent states over long sequences.
   - When $\Delta_{b,t,e} \to \infty$, $\overline{A}_{b,t,e,n} \to 0$ (resets memory and focuses on current token $\mathbf{x}_t$).
   - When $\Delta_{b,t,e} \to 0$, $\overline{A}_{b,t,e,n} \to 1$ (ignores current token and preserves historical state $\mathbf{h}_{t-1}$).
