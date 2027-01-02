# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The online-softmax running-max correction must use the same (fp32) scale as the chunk exp.

With a bf16-truncated correction scale (0.54 % low for 192^-0.5), keys processed before the running max
grows are over-weighted, so attention drifts away from the dominant keys. The drift is measured directly:
one V column holds each key's position, so the output's value in that column is the mean attended
position. Other rounding (matmul fidelity, the approximate exp) also moves it, by amounts that depend on
the architecture, so each case runs twice on the same inputs: with 192^-0.5 and with the nearby scale
0.072265625, which bf16 holds exactly and which the bug therefore cannot affect. The two drifts must match.
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import is_ttsim

pytestmark = pytest.mark.skipif(is_ttsim(), reason="32k-token contexts are too slow for the simulator lanes")

HEAD_DIM = 192
SCALE = HEAD_DIM**-0.5  # truncates to bf16 0.0717773 (-0.54 %)
SCALE_BF16_EXACT = 0.072265625  # 0x3D940000: no truncation error
# The two modes run different SFPU exp bodies, each with its own scale multiply.
EXP_APPROX_MODES = pytest.mark.parametrize("exp_approx_mode", [True, False])


def _ramp_v(b, nkv, s, d, gen):
    v = torch.randn(b, nkv, s, d, generator=gen)
    v[..., 0] = torch.arange(s, dtype=torch.float32) / s  # mean attended position / s
    return v


def _reference(q, k, v, scale, q_pos):
    # q [b, nh, n, d], k/v [b, nkv, s, d] (bf16) -> fp64 [b, nh, n, d]; causal at absolute positions q_pos
    b, nh, n, d = q.shape
    nkv, s = k.shape[1], k.shape[2]
    qd = q.double().reshape(b, nkv, nh // nkv, n, d)
    x = torch.einsum("bgrnd,bgkd->bgrnk", qd, k.double()) * scale
    x = x.masked_fill(torch.arange(s)[None, :] > torch.tensor(q_pos)[:, None], float("-inf"))
    return torch.einsum("bgrnk,bgkd->bgrnd", torch.softmax(x, -1), v.double()).reshape(b, nh, n, -1)


def _drift_tokens(out, ref, s):
    return (out[..., 0].double() - ref[..., 0]).mean().item() * s


def _fp32_acc_config():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=True, packer_l1_acc=False
    )


@EXP_APPROX_MODES
def test_sdpa_decode_correction_scale(device, exp_approx_mode):
    """Decode, strong key at position 0: the cores without it must not be over-weighted."""
    b, nh, nkv, s = 4, 16, 2, 32768
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(b, nh, 1, HEAD_DIM, generator=gen)
    k = torch.randn(b, nkv, s, HEAD_DIM, generator=gen)
    q[..., -1] = 2.0
    k[..., -1] = 0.0
    k[:, :, 0, -1] = 16.0 / (2.0 * SCALE)  # +16 nats on key 0
    v = _ramp_v(b, nkv, s, HEAD_DIM, gen)
    q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))

    tq = ttnn.from_torch(q.permute(2, 0, 1, 3), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tk = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tv = ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=0,
        k_chunk_size=0,
        exp_approx_mode=exp_approx_mode,
    )
    drift = {}
    for scale in (SCALE, SCALE_BF16_EXACT):
        to = ttnn.transformer.scaled_dot_product_attention_decode(
            tq,
            tk,
            tv,
            cur_pos=[s - 1] * b,
            is_causal=True,
            scale=scale,
            program_config=program_config,
            compute_kernel_config=_fp32_acc_config(),
        )
        out = ttnn.to_torch(to)[:, :, :nh, :HEAD_DIM].permute(1, 2, 0, 3)  # b, nh, 1, d
        drift[scale] = _drift_tokens(out, _reference(q, k, v, scale, [s - 1]), s)
    gap = drift[SCALE] - drift[SCALE_BF16_EXACT]
    # Blackhole / Wormhole: bf16-truncated correction scale +10.3 / +10.2 tokens; fp32 -0.3 / +0.1
    assert abs(gap) < 3.0, f"drift {drift[SCALE]:+.2f} vs {drift[SCALE_BF16_EXACT]:+.2f} tokens (bf16-exact scale)"


@EXP_APPROX_MODES
def test_sdpa_prefill_correction_scale(device, exp_approx_mode):
    """Causal prefill with local (RoPE-like) attention: earlier chunks must not be over-weighted."""
    nh, s, peak = 2, 32768, 12.0
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(1, nh, s, HEAD_DIM, generator=gen)
    k = torch.randn(1, nh, s, HEAD_DIM, generator=gen)
    half = HEAD_DIM // 2
    w = 10000.0 ** (-torch.arange(half, dtype=torch.float64) * 2.0 / HEAD_DIM)
    ang = torch.arange(s, dtype=torch.float64)[:, None] * w[None, :]
    feats = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).float()
    q = 0.5 * q + (2.0 * peak / (SCALE * HEAD_DIM)) * feats
    k = 0.5 * k + feats
    v = _ramp_v(1, nh, s, HEAD_DIM, gen)
    q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))

    tq, tk, tv = (ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (q, k, v))
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
        q_chunk_size=128,
        k_chunk_size=256,
        exp_approx_mode=exp_approx_mode,
    )
    rows = sorted(set(torch.linspace(s // 8, s - 1, 256).long().tolist()))
    drift = {}
    for scale in (SCALE, SCALE_BF16_EXACT):
        to = ttnn.transformer.scaled_dot_product_attention(
            tq,
            tk,
            tv,
            is_causal=True,
            scale=scale,
            program_config=program_config,
            compute_kernel_config=_fp32_acc_config(),
        )
        out = ttnn.to_torch(to)[:, :, rows, :HEAD_DIM]
        drift[scale] = _drift_tokens(out, _reference(q[:, :, rows], k, v, scale, rows), s)
    gap = drift[SCALE] - drift[SCALE_BF16_EXACT]
    # Blackhole / Wormhole: bf16-truncated correction scale -30.3 / -22.5 tokens; fp32 +0.6 / +2.6
    assert abs(gap) < 10.0, f"drift {drift[SCALE]:+.2f} vs {drift[SCALE_BF16_EXACT]:+.2f} tokens (bf16-exact scale)"
