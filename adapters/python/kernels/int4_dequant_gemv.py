"""Fused INT4 symmetric groupwise unpack + dequantize + GEMV kernel (Triton).

Why this kernel is faster than plain PyTorch during single-token LLM decode:
- Decoding 1 token is **memory-bandwidth bound**: the GPU spends most of its time
  reading weights from VRAM, not doing math.
- Unfused PyTorch unpacks INT4 weights into a full FP16 matrix in VRAM, then reads
  that giant FP16 matrix back just to multiply by one vector.
- This **fused Triton kernel** reads packed INT4 bytes ONCE, unpacks and scales them
  directly inside GPU registers, multiplies by `x`, and writes only the output vector `y`.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

KERNEL_SPEC: dict[str, Any] = {
    "name": "int4_dequant_gemv",
    "kind": "int4-gemv",
    "description": "Fused INT4 symmetric groupwise unpack + dequantize + GEMV (registers-only, zero FP16 weight writeback).",
    "tuning_knobs": ["BLOCK_N", "BLOCK_K", "num_warps"],
}


@triton.jit
def _int4_gemv_kernel(
    w_packed_ptr,  # [N, K // 8] int32 (8 signed INT4 values shifted +8 per word)
    scales_ptr,    # [N, K // group_size] fp16
    x_ptr,         # [K] fp16
    y_ptr,         # [N] fp16
    n: tl.constexpr,
    k: tl.constexpr,
    group_size: tl.constexpr,
    stride_wn,
    stride_sn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must be multiple of 8 and divide group_size evenly
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    packed_per_block: tl.constexpr = BLOCK_K // 8

    for k0 in range(0, k, BLOCK_K):
        # Load input activation slice x[k0 : k0 + BLOCK_K] once and share across BLOCK_N rows.
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k
        x_tile = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        # Load per-group scale for these rows at group index k0 // group_size.
        g_idx = k0 // group_size
        scale = tl.load(scales_ptr + offs_n * stride_sn + g_idx, mask=mask_n, other=0.0).to(tl.float32)

        # Load packed int32 words [BLOCK_N, BLOCK_K // 8] and unpack 8 nibbles in registers.
        p_cols = (k0 // 8) + tl.arange(0, packed_per_block)
        mask_p = mask_n[:, None] & (p_cols[None, :] < (k // 8))
        words = tl.load(w_packed_ptr + offs_n[:, None] * stride_wn + p_cols[None, :], mask=mask_p, other=0)

        # Reshape activations into [BLOCK_K // 8, 8] to match the 8 unpacked lanes per int32 word.
        x_lanes = tl.reshape(x_tile, (packed_per_block, 8))
        dot_tile = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for lane in tl.static_range(0, 8):
            q = ((words >> (lane * 4)) & 0xF).to(tl.float32) - 8.0
            x_col = tl.sum(tl.where(tl.arange(0, 8)[None, :] == lane, x_lanes, 0.0), axis=1)
            dot_tile += tl.sum(q * x_col[None, :], axis=1)

        acc += dot_tile * scale

    tl.store(y_ptr + offs_n, acc.to(tl.float16), mask=mask_n)


def prepare_inputs(n: int, k: int, group_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert k % 8 == 0 and k % group_size == 0, "k must be divisible by 8 and group_size"
    torch.manual_seed(0)
    w = torch.randn((n, k), device=device, dtype=torch.float32) * 0.05
    wg = w.view(n, k // group_size, group_size)
    max_abs = wg.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(max_abs == 0.0, torch.ones_like(max_abs), max_abs / 7.0)
    q = torch.clamp(torch.round(wg / scales), -8.0, 7.0).to(torch.int32)
    w_ref = (q.to(torch.float32) * scales).view(n, k).to(torch.float16)

    u = (q + 8).view(n, k // 8, 8)
    packed_w = torch.zeros((n, k // 8), device=device, dtype=torch.int32)
    for lane in range(8):
        packed_w |= (u[:, :, lane] & 0xF) << (lane * 4)

    x = torch.randn((k,), device=device, dtype=torch.float16)
    return packed_w.contiguous(), scales.squeeze(-1).to(torch.float16).contiguous(), x.contiguous(), w_ref.contiguous()


def run_kernel(packed_w: torch.Tensor, scales: torch.Tensor, x: torch.Tensor, group_size: int) -> torch.Tensor:
    n = packed_w.shape[0]
    k = x.shape[0]
    y = torch.empty((n,), device=x.device, dtype=torch.float16)
    block_n = 16
    block_k = min(group_size, 64)
    grid = (triton.cdiv(n, block_n),)
    _int4_gemv_kernel[grid](
        packed_w,
        scales,
        x,
        y,
        n=n,
        k=k,
        group_size=group_size,
        stride_wn=packed_w.stride(0),
        stride_sn=scales.stride(0),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return y


def run_baseline(packed_w: torch.Tensor, scales: torch.Tensor, x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Naive unfused PyTorch baseline: unpacks INT4 -> FP16 in VRAM before matvec."""
    n = packed_w.shape[0]
    k = x.shape[0]
    lanes = torch.stack([((packed_w >> (lane * 4)) & 0xF).to(torch.float16) - 8.0 for lane in range(8)], dim=-1)
    w_unpacked = lanes.view(n, k // group_size, group_size) * scales.unsqueeze(-1)
    return torch.mv(w_unpacked.view(n, k), x)


def run_reference(w_ref: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.mv(w_ref.float(), x.float())


def bytes_moved(packed_w: torch.Tensor, scales: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> int:
    return (
        packed_w.numel() * packed_w.element_size()
        + scales.numel() * scales.element_size()
        + x.numel() * x.element_size()
        + y.numel() * y.element_size()
    )
