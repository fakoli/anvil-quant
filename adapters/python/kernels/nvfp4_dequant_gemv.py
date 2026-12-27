"""Fused Blackwell NVFP4 (E2M1 + block-16 E4M3 scale + global scale) GEMV kernel (Triton).

Demonstrates register-only decoding of the 16-entry FP4 E2M1 codebook and UE4M3/E4M3
block scales inside the inner loop so no FP16 weight matrix is ever written to VRAM.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

KERNEL_SPEC: dict[str, Any] = {
    "name": "nvfp4_dequant_gemv",
    "kind": "nvfp4-gemv",
    "description": "Fused Blackwell NVFP4 (E2M1 + block-16 E4M3 scales) unpack + dequantize + GEMV in GPU registers.",
    "tuning_knobs": ["BLOCK_N", "BLOCK_K", "num_warps"],
}

_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@triton.jit
def _decode_e2m1(nibble):
    """Branchless register decode of 4-bit E2M1 float code (sign bit + 3-bit mag index)."""
    mag = nibble & 0x7
    sign = tl.where((nibble & 0x8) != 0, -1.0, 1.0)
    val = tl.where(
        mag == 0, 0.0,
        tl.where(
            mag == 1, 0.5,
            tl.where(
                mag == 2, 1.0,
                tl.where(
                    mag == 3, 1.5,
                    tl.where(
                        mag == 4, 2.0,
                        tl.where(
                            mag == 5, 3.0,
                            tl.where(mag == 6, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    return sign * val


@triton.jit
def _decode_e4m3_u8(byte_val):
    """Exact bit-level E4M3FN byte -> FP32 decode (avoids CUDA/Triton fp8 cast quirks)."""
    b = byte_val.to(tl.int32) & 0xFF
    sign = tl.where((b & 0x80) != 0, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    # Subnormal: exp == 0 -> (-1)^s * 2^(-6) * (mant / 8)
    sub = mant.to(tl.float32) * (1.0 / 512.0)
    # Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
    norm_mant = 1.0 + mant.to(tl.float32) * 0.125
    # Compute 2^(exp - 7) via IEEE-754 float32 exponent bit shift: ((exp - 7 + 127) << 23)
    pow2 = ((exp + 120) << 23).to(tl.float32, bitcast=True)
    return sign * tl.where(exp == 0, sub, norm_mant * pow2)


@triton.jit
def _nvfp4_gemv_kernel(
    packed_ptr,    # [N, K // 2] uint8 (2 E2M1 codes per byte)
    scale_ptr,     # [N, K // 16] uint8 (raw E4M3FN byte view)
    gscale_ptr,    # [1] fp32 global scale
    x_ptr,         # [K] fp16
    y_ptr,         # [N] fp16
    n: tl.constexpr,
    k: tl.constexpr,
    stride_pn,
    stride_sn,
    BLOCK_N: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,  # K bytes per tile (BLOCK_K = BLOCK_BYTES * 2; must be multiple of 8 => 16 vals)
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n
    gscale = tl.load(gscale_ptr)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    groups_per_tile: tl.constexpr = BLOCK_BYTES // 8  # 8 bytes = 16 FP4 elements = 1 block scale

    for b0 in range(0, k // 2, BLOCK_BYTES):
        offs_b = b0 + tl.arange(0, BLOCK_BYTES)
        mask_b = mask_n[:, None] & (offs_b[None, :] < (k // 2))
        packed = tl.load(packed_ptr + offs_n[:, None] * stride_pn + offs_b[None, :], mask=mask_b, other=0)

        w_lo = _decode_e2m1(packed & 0xF)
        w_hi = _decode_e2m1((packed >> 4) & 0xF)

        k0 = b0 * 2
        x_lo = tl.load(x_ptr + k0 + 2 * tl.arange(0, BLOCK_BYTES), mask=(k0 + 2 * tl.arange(0, BLOCK_BYTES)) < k, other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + k0 + 2 * tl.arange(0, BLOCK_BYTES) + 1, mask=(k0 + 2 * tl.arange(0, BLOCK_BYTES) + 1) < k, other=0.0).to(tl.float32)

        # Pairwise contribution per byte, then reduce per 8-byte (16-weight) scale group.
        prod_pair = w_lo * x_lo[None, :] + w_hi * x_hi[None, :]
        # Scale index for each byte is offs_b // 8
        sc_idx = offs_b // 8
        sc_bytes = tl.load(scale_ptr + offs_n[:, None] * stride_sn + sc_idx[None, :], mask=mask_b, other=0)
        sc_f32 = _decode_e4m3_u8(sc_bytes)
        acc += tl.sum(prod_pair * sc_f32, axis=1)

    tl.store(y_ptr + offs_n, (acc * gscale).to(tl.float16), mask=mask_n)


def prepare_inputs(n: int, k: int, group_size: int, device: str) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    del group_size  # NVFP4 uses fixed block size 16.
    assert k % 16 == 0, "k must be divisible by 16 for NVFP4"
    torch.manual_seed(0)
    w = torch.randn((n, k), device=device, dtype=torch.float32) * 0.05
    t_max = float(w.abs().max().item())
    gscale = torch.tensor([max(t_max / (6.0 * 448.0), 1e-12)], device=device, dtype=torch.float32)

    wg = w.view(n, k // 16, 16)
    blk_max = wg.abs().amax(dim=-1)
    blk_scale_fp8 = torch.clamp(blk_max / (6.0 * gscale.item()), 0.0, 448.0).to(torch.float8_e4m3fn)
    eff_scale = (blk_scale_fp8.to(torch.float32) * gscale.item()).unsqueeze(-1)
    safe_scale = torch.where(eff_scale == 0.0, torch.ones_like(eff_scale), eff_scale)
    norm = torch.clamp(wg / safe_scale, -6.0, 6.0)

    mag_table = torch.tensor(_E2M1_POS, device=device, dtype=torch.float32)
    mag_idx = (norm.abs().unsqueeze(-1) - mag_table).abs().argmin(dim=-1).to(torch.uint8)
    sign_bit = (norm < 0).to(torch.uint8) << 3
    codes = (sign_bit | mag_idx).view(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).contiguous()

    # Exact dequantized FP16 reference for accuracy check
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=device, dtype=torch.float32)
    w_ref = (lut[codes.long()].view(n, k // 16, 16) * eff_scale).view(n, k).to(torch.float16).contiguous()

    x = torch.randn((k,), device=device, dtype=torch.float16).contiguous()
    return (packed, blk_scale_fp8.contiguous(), gscale), gscale, x, w_ref


def run_kernel(packed_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor], _scales: torch.Tensor, x: torch.Tensor, _group_size: int) -> torch.Tensor:
    packed, blk_scale_fp8, gscale = packed_bundle
    n = packed.shape[0]
    k = x.shape[0]
    y = torch.empty((n,), device=x.device, dtype=torch.float16)
    block_n = 16
    block_bytes = 64  # 128 FP4 values per tile
    grid = (triton.cdiv(n, block_n),)
    _nvfp4_gemv_kernel[grid](
        packed,
        blk_scale_fp8.view(torch.uint8),
        gscale,
        x,
        y,
        n=n,
        k=k,
        stride_pn=packed.stride(0),
        stride_sn=blk_scale_fp8.stride(0),
        BLOCK_N=block_n,
        BLOCK_BYTES=block_bytes,
        num_warps=4,
    )
    return y


def run_baseline(packed_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor], _scales: torch.Tensor, x: torch.Tensor, _group_size: int) -> torch.Tensor:
    """Naive unfused PyTorch baseline: unpacks E2M1 -> FP16 in VRAM before matvec."""
    packed, blk_scale_fp8, gscale = packed_bundle
    n = packed.shape[0]
    k = x.shape[0]
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=x.device, dtype=torch.float16)
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    w_codes = torch.stack((lo, hi), dim=-1).view(n, k // 16, 16)
    w_fp16 = (w_codes * (blk_scale_fp8.to(torch.float32) * gscale).to(torch.float16).unsqueeze(-1)).view(n, k)
    return torch.mv(w_fp16, x)


def run_reference(w_ref: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.mv(w_ref.float(), x.float())


def bytes_moved(packed_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor], _scales: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> int:
    packed, blk_scale_fp8, gscale = packed_bundle
    return (
        packed.numel() * packed.element_size()
        + blk_scale_fp8.numel() * blk_scale_fp8.element_size()
        + gscale.numel() * gscale.element_size()
        + x.numel() * x.element_size()
        + y.numel() * y.element_size()
    )
