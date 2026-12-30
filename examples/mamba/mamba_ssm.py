"""
Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023).
Reference pure-PyTorch implementation featuring dual-branch gating, causal 1D depthwise
convolution, input-dependent Selective SSM parameters (Δ, B, C), ZOH discretization,
and recurrent state scan.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaBlock(nn.Module):
    """Selective State Space Model (S6) Core Gated Block."""

    def __init__(
        self,
        dim: int,
        d_state: int = 13,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 5,
    ):
        super().__init__()
        self.dim = dim
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = dim * expand
        self.dt_rank = dt_rank

        # Dual-branch input projection: D -> 2 * E (splits into u and gate z)
        self.in_proj = nn.Linear(dim, self.d_inner * 2, bias=False)

        # Causal 1D depthwise convolution along sequence length L
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )

        # Input-dependent selective projection: E -> dt_rank + 2 * N
        self.x_proj = nn.Linear(self.d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, self.d_inner, bias=True)

        # Structured state matrix A initialized in log-space (HiPPO / S4D-Real)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)

    def selective_scan(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """
        Discretize continuous parameters (A, B) with step size Δ and run SSM scan:
          A_bar_t = exp(Δ_t ⊗ A)                  ∈ ℝ^{B × E × N}
          B_bar_t x_t = (Δ_t ⊗ B_t) ⊙ x_t        ∈ ℝ^{B × E × N}
          h_t = A_bar_t ⊙ h_{t-1} + B_bar_t x_t  ∈ ℝ^{B × E × N}
          y_t = (h_t · C_t) + D_skip ⊙ x_t       ∈ ℝ^{B × E}
        """
        bsz, seq_len, d_inner = x.shape
        d_state = A.shape[1]

        delta_A = torch.exp(torch.einsum("ble,en->blen", delta, A))
        delta_B_x = torch.einsum("ble,bln,ble->blen", delta, B, x)

        h = torch.zeros(bsz, d_inner, d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            h = delta_A[:, t] * h + delta_B_x[:, t]
            y_t = torch.einsum("ben,bn->be", h, C[:, t])
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # [B, L, E]
        return y + x * self.D_skip

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = hidden.shape
        xz = self.in_proj(hidden)  # [B, L, 2E]
        u, z = xz.chunk(2, dim=-1)  # each [B, L, E]

        # Causal depthwise Conv1d + SiLU
        u_conv = self.conv1d(u.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        x = F.silu(u_conv)  # [B, L, E]

        # Input-dependent SSM parameters (Selection Mechanism)
        x_dbl = self.x_proj(x)  # [B, L, R + 2N]
        dt_raw, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))  # [B, L, E]
        A = -torch.exp(self.A_log.float())  # [E, N]

        y = self.selective_scan(x, delta, A, B, C)  # [B, L, E]
        gated = y * F.silu(z)  # [B, L, E]
        return self.out_proj(gated)  # [B, L, D]


class ResidualMambaLayer(nn.Module):
    """Pre-Norm Residual Mamba Layer."""

    def __init__(self, dim: int, d_state: int = 13, d_conv: int = 4, expand: int = 2, dt_rank: int = 5):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mixer = MambaBlock(dim=dim, d_state=d_state, d_conv=d_conv, expand=expand, dt_rank=dt_rank)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.mixer(self.norm(h))


class MambaLM(nn.Module):
    """Full Mamba Language Model."""

    def __init__(
        self,
        vocab_size: int = 1000,
        dim: int = 64,
        n_layers: int = 2,
        d_state: int = 13,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int = 5,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            ResidualMambaLayer(dim=dim, d_state=d_state, d_conv=d_conv, expand=expand, dt_rank=dt_rank)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.embedding(tokens)
        for layer in self.layers:
            h = layer(h)
        h = self.norm_f(h)
        return self.lm_head(h)
