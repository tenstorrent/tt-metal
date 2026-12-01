# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``ttnn.experimental.deepseek.mla.qkv_decode``: DeepSeek-V3-style MLA decode attention up to the attention
op (q_a / kv_a projections, both RMSNorms, q_b, RoPE, the kv-cache row write) in one program, at GLM-5.3 shapes.

    [q_a | c | k_rope] = x @ w_qkv_a
    q   = rope(rsqrt(mean(q_a^2) + eps) * (q_a @ w_q_b))      w_q_b = diag(q_a_layernorm.weight) @ q_b_proj^T
    kv_cache[pos] = [rsqrt(mean(c^2) + eps) * c * kv_gamma | rope(k_rope)]

Run::

    pytest tests/ttnn/unit_tests/operations/experimental/deepseek/test_mla_qkv_decode.py
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc

TILE = 32
# GLM-5.3 at TP4: 64 heads / 4 per chip.
GLM53 = dict(hidden=6144, q_lora=2048, kv_lora=512, rope=64, heads=16, qk_head_dim=256, eps=1e-5)


def _rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    """(x_2p, x_2p+1) -> (-x_2p+1, x_2p): the op's trans_mat."""
    out = torch.empty_like(x)
    out[..., 0::2] = -x[..., 1::2]
    out[..., 1::2] = x[..., 0::2]
    return out


def _rope_in_place(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE with each pair rotated in place. ``cos`` / ``sin`` hold each angle on both of its pair."""
    return x * cos + _rotate_pairs(x) * sin


def _trans_mat() -> torch.Tensor:
    r = torch.zeros(TILE, TILE)
    for p in range(TILE // 2):
        r[2 * p, 2 * p + 1] = 1.0
        r[2 * p + 1, 2 * p] = -1.0
    return r


def _row_tile(row: torch.Tensor) -> torch.Tensor:
    """``[n]`` -> ``[32, n]`` with the data in row 0."""
    t = torch.zeros(TILE, row.numel())
    t[0] = row
    return t


def _dev(t: torch.Tensor, device, dtype, layout) -> ttnn.Tensor:
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _quantized(w: torch.Tensor, dtype) -> torch.Tensor:
    """The values a ``dtype`` TILE tensor holds for ``w`` (bfloat8_b shares exponents within 16-wide blocks)."""
    return ttnn.to_torch(ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


def test_rope_in_place_matches_hf_dot_products() -> None:
    """In-place pair rotation and HF's de-interleaved apply_rotary_pos_emb_interleave give the same q . k."""
    torch.manual_seed(0)
    rope = 64
    q, k = torch.randn(rope), torch.randn(rope)
    ang_q, ang_k = torch.rand(rope // 2) * 6.0, torch.rand(rope // 2) * 6.0

    def hf(x, ang):  # modeling_glm_moe_dsa.apply_rotary_pos_emb_interleave
        x1, x2 = x[0::2], x[1::2]
        return torch.cat([x1 * ang.cos() - x2 * ang.sin(), x2 * ang.cos() + x1 * ang.sin()])

    def ours(x, ang):
        return _rope_in_place(x, ang.repeat_interleave(2).cos(), ang.repeat_interleave(2).sin())

    assert torch.allclose(hf(q, ang_q) @ hf(k, ang_k), ours(q, ang_q) @ ours(k, ang_k), atol=1e-4)


@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat8_b, ttnn.bfloat16], ids=["bf8", "bf16"])
def test_qkv_decode_matches_reference(device, weight_dtype) -> None:
    cfg = GLM53
    torch.manual_seed(0)
    hidden, ql, kvl, rope, heads, hd = (
        cfg["hidden"],
        cfg["q_lora"],
        cfg["kv_lora"],
        cfg["rope"],
        cfg["heads"],
        cfg["qk_head_dim"],
    )
    n_qkv = ql + kvl + rope
    seq = 256

    w_qkv_a = _quantized(torch.randn(hidden, n_qkv) * hidden**-0.5, weight_dtype)
    w_q_b = _quantized(torch.randn(ql, heads * hd) * ql**-0.5, weight_dtype)
    kv_gamma = (1.0 + 0.1 * torch.randn(kvl)).to(torch.bfloat16).float()
    cache0 = torch.randn(1, 1, seq, kvl + rope).to(torch.bfloat16)

    w_qkv_a_tt = _dev(w_qkv_a, device, weight_dtype, ttnn.TILE_LAYOUT)
    w_q_b_tt = _dev(w_q_b, device, weight_dtype, ttnn.TILE_LAYOUT)
    gamma_tt = _dev(_row_tile(kv_gamma), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    trans_tt = _dev(_trans_mat(), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    cache_tt = _dev(cache0, device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    expected_cache = cache0.float().clone()

    # Two steps: the second reuses the cached program at another position and another token.
    for step, pos in enumerate([5, 131]):
        x = torch.randn(hidden).to(torch.bfloat16).float()
        ang = (torch.rand(rope // 2) * 6.0).repeat_interleave(2)
        cos, sin = ang.cos().to(torch.bfloat16).float(), ang.sin().to(torch.bfloat16).float()

        q_tt, q_a_tt = ttnn.experimental.deepseek.mla.qkv_decode(
            _dev(x.reshape(1, 1, 1, hidden), device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            w_qkv_a_tt,
            w_q_b_tt,
            gamma_tt,
            _dev(_row_tile(cos), device, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            _dev(_row_tile(sin), device, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            trans_tt,
            cache_tt,
            _dev(torch.tensor([pos], dtype=torch.int32), device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            q_lora_rank=ql,
            kv_lora_rank=kvl,
            rope_dim=rope,
            num_heads=heads,
            qk_head_dim=hd,
            epsilon=cfg["eps"],
        )

        proj = x @ w_qkv_a
        q_a, c, k_rope = proj[:ql], proj[ql : ql + kvl], proj[ql + kvl :]
        s_q = torch.rsqrt(q_a.pow(2).mean() + cfg["eps"])
        q = (s_q * (q_a @ w_q_b)).reshape(heads, hd)
        q[:, hd - rope :] = _rope_in_place(q[:, hd - rope :], cos, sin)
        s_kv = torch.rsqrt(c.pow(2).mean() + cfg["eps"])
        expected_cache[0, 0, pos] = torch.cat([s_kv * c * kv_gamma, _rope_in_place(k_rope, cos, sin)])

        got_q = ttnn.to_torch(q_tt).float().reshape(heads, hd)
        got_qa = ttnn.to_torch(q_a_tt).float().reshape(-1)
        got_cache = ttnn.to_torch(cache_tt).float()

        for name, exp, got in [
            ("q", q, got_q),
            ("q rope part", q[:, hd - rope :], got_q[:, hd - rope :]),
            ("q_a", q_a, got_qa),
            ("kv latent", expected_cache[0, 0, pos, :kvl], got_cache[0, 0, pos, :kvl]),
            ("kv rope", expected_cache[0, 0, pos, kvl:], got_cache[0, 0, pos, kvl:]),
        ]:
            passing, msg = comp_pcc(exp, got, pcc=0.999)
            rel = ((exp - got).norm() / exp.norm()).item()
            logger.info(f"step {step} pos {pos} {name}: pcc {msg}, rel err {rel:.2e}")
            assert passing, f"step {step}: {name} diverges from the reference: {msg}"
            # Scale, not just shape: a missing RMSNorm scale would still pass PCC.
            assert rel < 2e-2, f"step {step}: {name} relative error {rel:.3e}"

        others = torch.ones(seq, dtype=torch.bool)
        others[[5, 131][: step + 1]] = False
        assert torch.equal(got_cache[0, 0, others], expected_cache[0, 0, others]), "rows other than pos changed"
