# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent torch reference and input builders of the ds41_kv_compressor pre-migration suite, written from the
op's contract (golden/ds41_kv_compressor.txt "Math" steps 1-6): pool (ratio 2) -> bf16 RNE -> RMSNorm -> bf16
latent; RoPE on the last 64 values -> bf16; rows >= valid zeroed; 320-byte bfloat4_b row records."""

from __future__ import annotations

import torch
import ttnn

D = 512
ROPE = 64
RECORD = 320
DRAM = ttnn.DRAM_MEMORY_CONFIG


def bf16(t):
    return t.float().to(torch.bfloat16).float()


def ref_latent(p, w, ratio, eps):
    """Steps 1-3 on fp32 p [rows, 512 * ratio] -> latent [n, 512] (bf16 values in fp32)."""
    p = p.float()
    if ratio == 2:
        kv, gate = p[:, :D], p[:, D:]
        pooled = (kv.reshape(-1, 2, D) * gate.reshape(-1, 2, D).softmax(dim=1)).sum(dim=1)
    else:
        pooled = p
    x = bf16(pooled)
    y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return bf16(w.float().reshape(1, D) * y)


def ref_rope(latent, cos, sin):
    """Step 4 on the last 64 columns (interleaved pairs), one fp32 rounding then RNE to bf16."""
    latent, cos, sin = latent.float(), cos.float(), sin.float()
    a, b = latent[:, D - ROPE :: 2], latent[:, D - ROPE + 1 :: 2]
    c, s = cos[:, 0::2], sin[:, 0::2]
    ac, bs, as_, bc = a * c, b * s, a * s, b * c
    even, odd = bf16(ac - bs), bf16(as_ + bc)
    return torch.cat([latent[:, : D - ROPE], torch.stack([even, odd], -1).flatten(-2)], -1)


def encode_rows(x):
    """[n, 512] -> [n, 320] uint8: 32 shared exponents (twice), then 256 bytes of sign-magnitude 3-bit nibbles
    (tt-metal host bfloat4_b rule: shared exponent per 16 values, RNE on the shifted mantissa, |q| <= 7)."""
    u = x.float().contiguous().reshape(-1, D).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp, sign = (u >> 23) & 0xFF, u >> 31
    man = (u & 0x7FFFFF) | (1 << 23)
    eg = exp.view(-1, 16)
    shared = eg.amax(-1, keepdim=True)
    m = man.view(-1, 16) >> (shared - eg).clamp(max=62)
    q, rv, half = m >> 21, m & ((1 << 21) - 1), 1 << 20
    q = (q + ((rv > half) | ((rv == half) & ((q & 1) == 1))).long()).clamp(max=7)
    q = torch.where(eg == 0, torch.zeros_like(q), q)
    s = torch.where(q == 0, torch.zeros_like(q), sign.view(-1, 16))
    codes = ((s << 3) | q).view(-1, 256, 2)
    nib = codes[..., 0] | (codes[..., 1] << 4)
    e = shared.view(-1, 32)
    return torch.cat([e, e, nib], -1).to(torch.uint8)


def expected_records(latent_dev, cos, sin, valid):
    ckv = ref_rope(latent_dev, cos, sin)
    ckv[valid:] = 0
    return encode_rows(ckv)


def ulp_diff(a, b):
    def ordinal(t):
        i = t.float().to(torch.bfloat16).view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (ordinal(a) - ordinal(b)).abs()


def make_host(rows, ratio, seed, *, kv_scale=1.0, pos0=0):
    """p fp32 [rows, 512 * ratio], w bf16 [512], cos / sin bf16 [n, 64] pair tables at positions pos0 + ratio * j."""
    g = torch.Generator().manual_seed(seed)
    n = rows // ratio
    p = torch.randn(rows, D * ratio, generator=g) * kv_scale
    w = bf16(1.0 + 0.1 * torch.randn(D, generator=g))
    pos = pos0 + torch.arange(n, dtype=torch.float64) * ratio
    freqs = 10000.0 ** (-torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE)
    ang = pos[:, None] * freqs[None, :]
    cos = bf16(torch.cos(ang).float().repeat_interleave(2, dim=-1))
    sin = bf16(torch.sin(ang).float().repeat_interleave(2, dim=-1))
    return p, w, cos, sin


def p_to_device(p, device, *, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=DRAM):
    return ttnn.from_torch(
        p.reshape(1, 1, *p.shape), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )


def w_to_device(w, device, *, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM):
    return ttnn.from_torch(
        w.reshape(1, 1, 1, -1), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )


def table_to_device(t, device, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=DRAM):
    return ttnn.from_torch(
        t.reshape(1, 1, *t.shape), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )


def to_device(host, device):
    p, w, cos, sin = host
    return p_to_device(p, device), w_to_device(w, device), table_to_device(cos, device), table_to_device(sin, device)


def read_outputs(latent_t, records_t, n):
    latent = ttnn.to_torch(latent_t).reshape(n, D).float()
    records = ttnn.to_torch(records_t).reshape(n, RECORD).to(torch.uint8)
    return latent, records


def check_outputs(latent_t, records_t, host, ratio, valid, eps):
    """Metadata of both outputs, latent rows < valid against steps 1-3 (max 1 bf16 ulp, <= 1e-3 of the values
    differ: the golden suite's tolerance), records byte-exact against steps 4-6 on the op's own latent (rows >= valid:
    all-zero records). Returns (latent, records) on the host."""
    p, w, cos, sin = host
    n = p.shape[0] // ratio
    assert list(latent_t.shape) == [1, 1, n, D], latent_t.shape
    assert latent_t.dtype == ttnn.bfloat16 and latent_t.layout == ttnn.TILE_LAYOUT
    assert list(records_t.shape) == [1, 1, n, RECORD], records_t.shape
    assert records_t.dtype == ttnn.uint8 and records_t.layout == ttnn.ROW_MAJOR_LAYOUT
    for t in (latent_t, records_t):
        mc = t.memory_config()
        assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM
    latent, records = read_outputs(latent_t, records_t, n)
    if valid:
        ref = ref_latent(p, w, ratio, eps)
        d = ulp_diff(latent[:valid], ref[:valid])
        frac = (d > 0).float().mean().item()
        assert int(d.max()) <= 1, f"latent max ulp {int(d.max())} (eps={eps}, valid={valid})"
        assert frac <= 1e-3, f"latent diff fraction {frac:.3e}"
    expected = expected_records(latent, cos, sin, valid)
    bad = (records != expected).any(-1)
    assert not bad.any(), f"{int(bad.sum())} / {n} record rows differ; first row {int(bad.nonzero()[0])}"
    assert not records[valid:].any(), "records at or past valid must be all zero"
    return latent, records
