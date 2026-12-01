#!/usr/bin/env python3
"""
Week 3 — Custom Triton kernel: fused residual-add + RMSNorm.

This is THE most common fusible pair in transformer inference:
every decoder layer does  hidden = hidden + sublayer_out  followed by RMSNorm,
which as eager PyTorch is 3+ separate GPU kernels and 4+ memory round-trips.
Our fused kernel does it in ONE kernel launch and ONE pass over memory.

    y        = x + residual                      (residual add)
    out      = y / sqrt(mean(y^2) + eps) * w     (RMSNorm)

The kernel returns BOTH `out` (normalized) and `y` (the new residual stream),
because the transformer needs the un-normalized sum for the next residual add.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    X, RES, W, OUT, Y,
    N, eps,
    BLOCK_N: tl.constexpr,
):
    """One program handles one row (token) of shape [rows, N].

    Qwen3-8B hidden size is 4096, so a single BLOCK_N=4096 tile covers a row —
    no cross-block reduction needed, which keeps the kernel simple and fast.
    """
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES + row * N + cols, mask=mask, other=0.0).to(tl.float32)

    y = x + r                                    # fused: residual add
    ms = tl.sum(y * y, axis=0) / N               # mean of squares over the row
    inv = 1.0 / tl.sqrt(ms + eps)                # rsqrt(mean(y^2) + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    tl.store(Y + row * N + cols, y, mask=mask)                    # new residual stream
    tl.store(OUT + row * N + cols, y * inv * w, mask=mask)        # normalized output


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                      weight: torch.Tensor, eps: float = 1e-6):
    """Host-side wrapper. x, residual: [rows, N]; weight: [N].

    Returns (out, y): normalized output and the residual sum, both [rows, N].
    Accumulates in float32 for accuracy regardless of input dtype.
    """
    assert x.is_cuda and x.shape == residual.shape and x.is_contiguous()
    rows, N = x.shape
    BLOCK_N = triton.next_power_of_2(N)
    out = torch.empty_like(x)
    y = torch.empty_like(x)
    _fused_add_rmsnorm_kernel[(rows,)](x, residual, weight, out, y, N, eps,
                                       BLOCK_N=BLOCK_N)
    return out, y


def reference_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor,
                          weight: torch.Tensor, eps: float = 1e-6):
    """Eager PyTorch reference (the unfused, multi-kernel way).

    Used for: (a) correctness proof of the Triton kernel, (b) the baseline
    in our speed benchmark.
    """
    y = x.float() + residual.float()
    ms = (y * y).mean(dim=-1, keepdim=True)
    out = y * torch.rsqrt(ms + eps) * weight.float()
    return out, y
