# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Torch reference and input helpers for ds41_kv_compressor (from the codegen golden suite helpers.py,
without the eval-framework parts): steps 1-6 of FUSED_COMPRESSOR_SPEC.md / ds41_kv_compressor.txt."""

from __future__ import annotations

import torch
import ttnn


D = 512  # values per compressed row
ROPE = 64  # RoPE on columns 448..511
RECORD = 320  # bytes per bfloat4_b row record
# RoPE frequencies of the test tables (the op takes cos / sin as inputs; this only shapes the data)
ROPE_THETA = 10000.0


def bf16(t: torch.Tensor) -> torch.Tensor:
    """fp32 -> bfloat16, round to nearest, ties to even; returned as fp32."""
    return t.float().to(torch.bfloat16).float()


def pytorch_pool(p: torch.Tensor, ratio: int) -> torch.Tensor:
    """Step 1. p [rows, 512 * ratio] fp32 -> pooled [rows / ratio, 512] fp32."""
    p = p.float()
    if ratio == 1:
        return p
    kv, gate = p[:, :D], p[:, D:]
    return (kv.reshape(-1, 2, D) * gate.reshape(-1, 2, D).softmax(dim=1)).sum(dim=1)


def pytorch_latent(p: torch.Tensor, norm_weight: torch.Tensor, *, ratio: int, eps: float) -> torch.Tensor:
    """Steps 1-3 -> latent [n, 512] (bf16 values as fp32): OUTPUT 1."""
    x = bf16(pytorch_pool(p, ratio))  # step 2
    y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)  # step 3, fp32
    return bf16(norm_weight.float().reshape(1, D) * y)


def pytorch_rope(latent: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Step 4 on bf16-valued latent [n, 512], cos / sin [n, 64] pair tables -> ckv [n, 512].

    Each product of two bf16 values is exact in fp32; the difference / sum rounds once
    in fp32 (to nearest even, separate torch ops: no fused multiply-add), then once to bf16.
    """
    latent, cos, sin = latent.float(), cos.float(), sin.float()
    a, b = latent[:, D - ROPE :: 2], latent[:, D - ROPE + 1 :: 2]
    c, s = cos[:, 0::2], sin[:, 0::2]
    ac, bs, as_, bc = a * c, b * s, a * s, b * c
    even = bf16(ac - bs)
    odd = bf16(as_ + bc)
    tail = torch.stack([even, odd], dim=-1).flatten(-2)
    return torch.cat([latent[:, : D - ROPE], tail], dim=-1)


def zero_rows(ckv: torch.Tensor, valid: int) -> torch.Tensor:
    """Step 5."""
    ckv = ckv.clone()
    ckv[valid:] = 0
    return ckv


# Step 6. Copied verbatim from ttnn/ttnn/bringup/ds41/bfp_pack/tests/reference.py (_codes,
# encode_rows) on tt-metal branch dnijemcevic/model_bringup @ 554541d6bae: tt-metal's host
# bfloat4_b rule (blockfloat_common.cpp convert_u32_to_bfp) per 16-value group, as a row record.
# Pure torch. Only the default arguments matter here (exp_twice=True, mbits=3 -> 320 bytes).


def _codes(x: torch.Tensor, mbits: int):
    """x [.., 16 k] -> (shared exponents [.., k], sign-magnitude codes [.., 16 k]) by the host rule."""
    shape = x.shape
    u = x.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp, sign = (u >> 23) & 0xFF, u >> 31
    man = (u & 0x7FFFFF) | (1 << 23)
    eg = exp.view(-1, 16)
    shared = eg.amax(-1, keepdim=True)
    m = man.view(-1, 16) >> (shared - eg).clamp(max=62)
    sh = 24 - mbits
    q, rv, half = m >> sh, m & ((1 << sh) - 1), 1 << (sh - 1)
    q = (q + ((rv > half) | ((rv == half) & ((q & 1) == 1))).long()).clamp(max=(1 << mbits) - 1)
    q = torch.where(eg == 0, torch.zeros_like(q), q)
    s = torch.where(q == 0, torch.zeros_like(q), sign.view(-1, 16))
    return shared.view(*shape[:-1], -1), ((s << mbits) | q).view(shape)


def encode_rows(x: torch.Tensor, exp_twice: bool = True, mbits: int = 3) -> torch.Tensor:
    """[n, 512] (any float) -> [n, 320] uint8 (the 32 exponents twice, then the nibbles); exp_twice=False: [n, 288]
    (tt/ckv_codec.py format B); mbits=7: bfloat8_b, [n, 576] (one byte a value)."""
    e, c = _codes(x.reshape(-1, 512), mbits)
    if mbits == 3:
        c = c.view(-1, 256, 2)
        c = c[..., 0] | (c[..., 1] << 4)
    parts = [e, e] if exp_twice else [e]
    return torch.cat(parts + [c], -1).to(torch.uint8)


def decode_rows(b: torch.Tensor) -> torch.Tensor:
    """[n, 320] uint8 -> [n, 512] fp32 (same source; used here only to report metrics on a mismatch)."""
    e = b[:, :32].long()
    nb = b[:, b.shape[1] - 256 :].long()
    c = torch.stack([nb & 15, nb >> 4], -1).view(-1, 32, 16)
    v = (c & 7).double() * torch.pow(2.0, (e - 129).double()).unsqueeze(-1)
    return torch.where((c >> 3) == 1, -v, v).view(-1, 512).float()


def expected_records(latent_dev: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, valid: int) -> torch.Tensor:
    """OUTPUT 2's reference: encode_rows(steps 4 + 5 applied to the op's own OUTPUT 1)."""
    return encode_rows(zero_rows(pytorch_rope(latent_dev, cos, sin), valid))


# --- inputs ----------------------------------------------------------------


def make_inputs(rows: int, ratio: int, *, kv_scale: float = 1.0, gate_scale: float = 1.0):
    """The feature_spec distribution: p fp32 [rows, 512 * ratio], norm_weight [512] bf16 values,
    cos / sin [n, 64] bf16 pair tables (each angle twice) at positions ratio * j."""
    n = rows // ratio
    kv = torch.randn(rows, D) * kv_scale
    p = torch.cat([kv, torch.randn(rows, D) * gate_scale], dim=-1) if ratio == 2 else kv
    norm_weight = bf16(1.0 + 0.1 * torch.randn(D))
    pos = torch.arange(n, dtype=torch.float64) * ratio
    freqs = ROPE_THETA ** (-torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE)
    ang = pos[:, None] * freqs[None, :]
    cos = bf16(torch.cos(ang).float().repeat_interleave(2, dim=-1))
    sin = bf16(torch.sin(ang).float().repeat_interleave(2, dim=-1))
    return p, norm_weight, cos, sin


def create_ttnn_input_tensor(tensor, device, *, dtype, layout, memory_config=None):
    """Single chokepoint for `torch.Tensor -> ttnn.Tensor`. Don't bypass this with
    `ttnn.from_torch(...)` in test code."""
    return ttnn.from_torch(
        tensor,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )


def to_device(
    p,
    norm_weight,
    cos,
    sin,
    device,
    *,
    dtype=ttnn.float32,
    layout=ttnn.TILE_LAYOUT,
    memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
    buffer_type=ttnn.BufferType.DRAM,
):
    """p per the cell's axes; norm_weight [1, 1, 1, 512] bf16 ROW_MAJOR, cos / sin [1, 1, n, 64] bf16 TILE
    (fixed by the prompt's Shapes table)."""
    mc = ttnn.MemoryConfig(memory_layout, buffer_type)
    four = lambda t: t.reshape(1, 1, -1, t.shape[-1])
    return (
        create_ttnn_input_tensor(four(p), device, dtype=dtype, layout=layout, memory_config=mc),
        create_ttnn_input_tensor(
            norm_weight.reshape(1, 1, 1, D), device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
        ),
        create_ttnn_input_tensor(four(cos), device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        create_ttnn_input_tensor(four(sin), device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
    )


def rows2d(t: ttnn.Tensor) -> torch.Tensor:
    x = ttnn.to_torch(t)
    return x.reshape(-1, x.shape[-1])


def bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """|a - b| in bf16 ulps for bf16-valued tensors (distance of their ordered integer codes)."""

    def ordinal(t):
        i = t.float().to(torch.bfloat16).view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (ordinal(a) - ordinal(b)).abs()
