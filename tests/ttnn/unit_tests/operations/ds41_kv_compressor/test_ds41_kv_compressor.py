# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for ds41_kv_compressor (frozen after the design commit).

Reference: eval/prompts/ds41_kv_compressor.txt "Math" steps 1-6, in torch.
Checks (prompt "Precision"):
  * latent rows < valid vs torch steps 1-3 on the same fp32 p: no value more than 1 bf16 ulp off,
    at most 1e-3 of the values differ;
  * records == encode_rows(step 4 + 5 applied to the op's own latent), byte for byte, every row;
  * two calls give byte-identical records and latent rows < valid.
"""

import pytest
import torch
import ttnn

from ttnn.operations.ds41_kv_compressor import ds41_kv_compressor

D = 512
ROPE = 64
EPS = 1e-6


def bf16(t):
    return t.float().to(torch.bfloat16).float()


def ref_latent(p, w, ratio, eps):
    p = p.float()
    if ratio == 2:
        kv, g = p[:, :D], p[:, D:]
        pooled = (kv.reshape(-1, 2, D) * g.reshape(-1, 2, D).softmax(dim=1)).sum(dim=1)
    else:
        pooled = p
    x = bf16(pooled)
    y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    return bf16(w.float().reshape(1, D) * y)


def ref_rope(latent, cos, sin):
    a, b = latent[:, D - ROPE :: 2], latent[:, D - ROPE + 1 :: 2]
    c, s = cos[:, 0::2].float(), sin[:, 0::2].float()
    even = bf16(a * c - b * s)
    odd = bf16(a * s + b * c)
    return torch.cat([latent[:, : D - ROPE], torch.stack([even, odd], -1).flatten(-2)], -1)


def encode_rows(x):
    """Host bfloat4_b row rule (shared exponent per 16, RNE on the truncated mantissa, |q| <= 7)."""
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


def ulp_diff(a, b):
    def ordinal(t):
        i = t.float().to(torch.bfloat16).view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (ordinal(a) - ordinal(b)).abs()


def make_inputs(rows, ratio):
    n = rows // ratio
    p = torch.randn(rows, D * ratio)
    w = bf16(1.0 + 0.1 * torch.randn(D))
    pos = torch.arange(n, dtype=torch.float64) * ratio
    freqs = 10000.0 ** (-torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE)
    ang = pos[:, None] * freqs[None, :]
    cos = bf16(torch.cos(ang).float().repeat_interleave(2, dim=-1))
    sin = bf16(torch.sin(ang).float().repeat_interleave(2, dim=-1))
    return p, w, cos, sin


def to_dev(p, w, cos, sin, device):
    dram = ttnn.DRAM_MEMORY_CONFIG
    return (
        ttnn.from_torch(
            p.reshape(1, 1, *p.shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram
        ),
        ttnn.from_torch(
            w.reshape(1, 1, 1, D), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram
        ),
        ttnn.from_torch(
            cos.reshape(1, 1, *cos.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        ),
        ttnn.from_torch(
            sin.reshape(1, 1, *sin.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=dram,
        ),
    )


@pytest.mark.parametrize(
    "rows,ratio,valid_off",
    [
        pytest.param(256, 2, 0, id="r2_256_full"),
        pytest.param(256, 1, 0, id="r1_256_full"),
        pytest.param(640, 2, 17, id="r2_640_partial"),
        pytest.param(640, 1, 0, id="r1_640_full"),
        pytest.param(1024, 2, 0, id="r2_1024_full"),
        pytest.param(512, 1, 31, id="r1_512_partial"),
    ],
)
def test_ds41_kv_compressor(device, rows, ratio, valid_off):
    torch.manual_seed(42)
    n = rows // ratio
    valid = n - valid_off
    p, w, cos, sin = make_inputs(rows, ratio)
    tt = to_dev(p, w, cos, sin, device)

    latent_t, records_t = ds41_kv_compressor(*tt, valid=valid, eps=EPS)
    assert (
        list(latent_t.shape) == [1, 1, n, D] and latent_t.dtype == ttnn.bfloat16 and latent_t.layout == ttnn.TILE_LAYOUT
    )
    assert list(records_t.shape) == [1, 1, n, 320] and records_t.dtype == ttnn.uint8
    assert records_t.layout == ttnn.ROW_MAJOR_LAYOUT

    latent = ttnn.to_torch(latent_t).reshape(n, D).float()
    records = ttnn.to_torch(records_t).reshape(n, 320).to(torch.uint8)

    ref = ref_latent(p, w, ratio, EPS)
    d = ulp_diff(latent[:valid], ref[:valid])
    frac = (d > 0).float().mean().item() if valid else 0.0
    assert valid == 0 or int(d.max()) <= 1, f"latent max ulp {int(d.max())}"
    assert frac <= 1e-3, f"latent diff fraction {frac:.3e}"

    ckv = ref_rope(latent, cos, sin)
    ckv[valid:] = 0
    expected = encode_rows(ckv)
    bad = (records != expected).any(-1)
    assert not bad.any(), f"{int(bad.sum())} / {n} record rows differ; first row {int(bad.nonzero()[0])}"

    latent2_t, records2_t = ds41_kv_compressor(*tt, valid=valid, eps=EPS)
    assert torch.equal(ttnn.to_torch(records2_t).to(torch.uint8).reshape(n, 320), records)
    l1 = ttnn.to_torch(latent_t).reshape(n, D)[:valid].view(torch.int16)
    l2 = ttnn.to_torch(latent2_t).reshape(n, D)[:valid].view(torch.int16)
    assert torch.equal(l1, l2)
