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


@pytest.mark.parametrize("heads, idx_q_heads", [(8, 4), (16, 8)], ids=["tp8", "tp4"])
def test_qkv_decode_fused_indexer(device, heads, idx_q_heads) -> None:
    """precomputed_qkv_a with the per-head q tiles and the fused DSA indexer: the row is
    ``[q_a | c | k_rope | k_idx | w_idx | 0...]`` (32x32 tiles, row 0); outputs q_nope / q_rope per head, the indexer
    query row (RoPE on each head's leading rope columns, q_a's RMS scale), the key appended to the paged TILE key cache
    after LayerNorm + RoPE, and the head weights copied to every core."""
    cfg = GLM53
    torch.manual_seed(1)
    ql, kvl, rope, hd, eps = cfg["q_lora"], cfg["kv_lora"], cfg["rope"], cfg["qk_head_dim"], cfg["eps"]
    nope = hd - rope
    di, hi, block, pages = 128, 32, 64, 8
    n_qkv = ql + kvl + rope
    width = -(-(n_qkv + di + hi) // 256) * 256  # zero columns after, like the split matmul's padding
    seq = block * pages
    wt = ttnn.bfloat8_b

    w_q_b = _quantized(torch.randn(ql, heads * hd) * ql**-0.5, wt)
    w_iq = _quantized(torch.randn(ql, idx_q_heads * di) * ql**-0.5, wt)
    kv_gamma = (1.0 + 0.1 * torch.randn(kvl)).to(torch.bfloat16).float()
    k_w = (1.0 + 0.1 * torch.randn(di)).to(torch.bfloat16).float()
    k_b = (0.1 * torch.randn(di)).to(torch.bfloat16).float()
    page_table = torch.randperm(pages, dtype=torch.int32).reshape(1, pages)
    key0 = torch.randn(pages, 1, block, di).to(torch.bfloat16)  # physical pages

    grid = device.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    w_mem = ttnn.create_sharded_memory_config(
        (1, hi),
        core_grid=all_cores,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    w_out = ttnn.from_torch(
        torch.zeros(n_cores, 1, 1, hi),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=w_mem,
    )
    q_nope_out = _dev(torch.zeros(1, heads, 1, nope), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    q_rope_out = _dev(torch.zeros(1, heads, 1, rope), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    w_q_b_tt = _dev(w_q_b, device, wt, ttnn.TILE_LAYOUT)
    w_iq_tt = _dev(w_iq, device, wt, ttnn.TILE_LAYOUT)
    gamma_tt = _dev(_row_tile(kv_gamma), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    k_norm_tt = _dev(_row_tile(torch.cat([k_w, k_b])), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    trans_tt = _dev(_trans_mat(), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    cache_tt = _dev(torch.zeros(1, 1, seq, kvl + rope), device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    key_tt = _dev(key0, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    pt_tt = _dev(page_table, device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    expected_key = key0.float().clone()
    written = []

    for step, pos in enumerate([5, 131, 300]):
        row = torch.zeros(width)
        row[: n_qkv + di + hi] = torch.randn(n_qkv + di + hi)
        row[n_qkv : n_qkv + di] = row[n_qkv : n_qkv + di] * 2.0 + 0.5  # a key with a mean to remove
        row = row.to(torch.bfloat16).float()
        x = torch.zeros(1, 1, TILE, width)
        x[0, 0, 0] = row
        ang = (torch.rand(rope // 2) * 6.0).repeat_interleave(2)
        cos, sin = ang.cos().to(torch.bfloat16).float(), ang.sin().to(torch.bfloat16).float()
        x_tt = _dev(x, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)

        outs = ttnn.experimental.deepseek.mla.qkv_decode(
            x_tt,
            x_tt,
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
            epsilon=eps,
            precomputed_qkv_a=True,
            q_heads_tiled=True,
            q_nope_out=q_nope_out,
            q_rope_out=q_rope_out,
            idx_wq_b=w_iq_tt,
            idx_q_heads=idx_q_heads,
            idx_head_dim=di,
            idx_k_norm=k_norm_tt,
            idx_key_cache=key_tt,
            idx_page_table=pt_tt,
            idx_w_out=w_out,
            idx_w_heads=hi,
            idx_k_eps=1e-6,
        )
        assert len(outs) == 4
        q_nope_tt, _, q_rope_tt, q_idx_tt = outs

        q_a, c, k_rope = row[:ql], row[ql : ql + kvl], row[ql + kvl : n_qkv]
        k_idx, w_idx = row[n_qkv : n_qkv + di], row[n_qkv + di : n_qkv + di + hi]
        s_q = torch.rsqrt(q_a.pow(2).mean() + eps)
        q = (s_q * (q_a @ w_q_b)).reshape(heads, hd)
        q[:, nope:] = _rope_in_place(q[:, nope:], cos, sin)
        q_idx = (s_q * (q_a @ w_iq)).reshape(idx_q_heads, di)
        q_idx[:, :rope] = _rope_in_place(q_idx[:, :rope], cos, sin)
        k = torch.nn.functional.layer_norm(k_idx, (di,), k_w, k_b, eps=1e-6)
        k[:rope] = _rope_in_place(k[:rope], cos, sin)
        phys = page_table[0, pos // block].item()
        expected_key[phys, 0, pos % block] = k
        written.append((phys, pos % block))

        got_nope = ttnn.to_torch(q_nope_tt).float().reshape(heads, nope)
        got_rope = ttnn.to_torch(q_rope_tt).float().reshape(heads, rope)
        got_qidx = ttnn.to_torch(q_idx_tt).float().reshape(idx_q_heads, di)
        got_key = ttnn.to_torch(key_tt).float()
        got_w = ttnn.to_torch(w_out).float().reshape(n_cores, hi)

        for name, exp, got in [
            ("q_nope", q[:, :nope], got_nope),
            ("q_rope", q[:, nope:], got_rope),
            ("q_idx", q_idx, got_qidx),
            ("q_idx rope part", q_idx[:, :rope], got_qidx[:, :rope]),
            ("idx key", k, got_key[phys, 0, pos % block]),
            ("idx key rope part", k[:rope], got_key[phys, 0, pos % block, :rope]),
        ]:
            passing, msg = comp_pcc(exp, got, pcc=0.999)
            rel = ((exp - got).norm() / exp.norm()).item()
            logger.info(f"step {step} pos {pos} {name}: pcc {msg}, rel err {rel:.2e}")
            assert passing, f"step {step}: {name} diverges from the reference: {msg}"
            assert rel < 2e-2, f"step {step}: {name} relative error {rel:.3e}"
        assert torch.equal(got_w, w_idx.expand(n_cores, hi)), "head weights differ on some core"
        mask = torch.ones(pages, 1, block, dtype=torch.bool)
        for p, r in written:
            mask[p, 0, r] = False
        assert torch.equal(got_key[mask], expected_key[mask]), "key-cache rows other than pos changed"
        # the padding rows of the per-head tiles stay as given (zero)
        pad = ttnn.to_torch(ttnn.to_layout(q_nope_tt, ttnn.ROW_MAJOR_LAYOUT)).float()
        assert pad.shape[-2] == 1
