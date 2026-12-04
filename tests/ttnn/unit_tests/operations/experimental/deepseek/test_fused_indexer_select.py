# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``fused_lightning_select_kv`` with the fused DSA indexer (the ``indexer_*`` arguments, Wormhole): the op computes
this step's indexer query (all heads), head weights and key from the projection row, writes them into the query /
head-weight replicas and the key cache, then scores and selects as usual, at GLM-5.3 shapes.

    q_a, k_raw, w = row[:q_lora], row[key_col : key_col + D], row[key_col + D : key_col + D + Hi]
    query   = RoPE(rsqrt(mean(q_a^2) + eps) * (q_a @ wq_b))     RoPE on each head's leading rope columns
    key     = RoPE(LayerNorm(k_raw) * weight + bias)            appended at cur_pos
    scores  = sum_h ReLU(query_h . key_t) * w_h,  out = kv rows of the top-k keys

Run::

    pytest tests/ttnn/unit_tests/operations/experimental/deepseek/test_fused_indexer_select.py
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc

TILE = 32
QL, HI, DI, ROPE, KVD, BLOCK, EPS = 2048, 32, 128, 64, 576, 64, 1e-5
N_QKV = QL + 512 + ROPE  # [q_a | c | k_rope], then [k | w]


def _rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    out[..., 0::2] = -x[..., 1::2]
    out[..., 1::2] = x[..., 0::2]
    return out


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_pairs(x) * sin


def _trans_mat() -> torch.Tensor:
    r = torch.zeros(TILE, TILE)
    for p in range(TILE // 2):
        r[2 * p, 2 * p + 1] = 1.0
        r[2 * p + 1, 2 * p] = -1.0
    return r


def _row_tile(row: torch.Tensor) -> torch.Tensor:
    t = torch.zeros(TILE, row.numel())
    t[0] = row
    return t


def _dev(t, device, dtype, layout, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mem)


def _quantized(w: torch.Tensor, dtype) -> torch.Tensor:
    return ttnn.to_torch(ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


def _replica_mem(device, shape):
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return ttnn.create_sharded_memory_config(
        shape,
        core_grid=cores,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


@pytest.mark.parametrize("row_layout", ["tile", "row_major"])
@pytest.mark.parametrize(
    "seq, topk, positions",
    [(1024, 256, [300, 777, 1023]), (4096, 2048, [2047, 4095])],
    ids=["1k_k256", "4k_k2048"],
)
def test_fused_indexer_select(device, row_layout, seq, topk, positions) -> None:
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    n_cores = grid.x * grid.y
    pages = seq // BLOCK
    width = -(-(N_QKV + DI + HI) // 256) * 256
    wt = ttnn.bfloat8_b

    wq_b = _quantized(torch.randn(QL, HI * DI) * QL**-0.5, wt)
    k_w = (1.0 + 0.1 * torch.randn(DI)).to(torch.bfloat16).float()
    k_b = (0.1 * torch.randn(DI)).to(torch.bfloat16).float()
    page_table = torch.randperm(pages, dtype=torch.int32).reshape(1, pages)
    key0 = torch.randn(pages, 1, BLOCK, DI).to(torch.bfloat16)  # physical pages
    # every kv row names its logical key exactly (two bf16 integers < 256), the rest random
    kv0 = torch.randn(pages, 1, BLOCK, KVD)
    for logical in range(seq):
        phys = page_table[0, logical // BLOCK].item()
        kv0[phys, 0, logical % BLOCK, 0] = logical // 256
        kv0[phys, 0, logical % BLOCK, 1] = logical % 256
    kv0 = kv0.to(torch.bfloat16)

    query_tt = ttnn.from_torch(
        torch.zeros(n_cores, HI, 1, DI),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_replica_mem(device, (HI, DI)),
    )
    w_tt = ttnn.from_torch(
        torch.zeros(n_cores, 1, 1, HI),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_replica_mem(device, (1, HI)),
    )
    wq_tt = _dev(wq_b, device, wt, ttnn.TILE_LAYOUT)
    k_norm_tt = _dev(_row_tile(torch.cat([k_w, k_b])), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    trans_tt = _dev(_trans_mat(), device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    key_tt = _dev(key0, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    kv_tt = _dev(kv0, device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    pt_tt = _dev(page_table, device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    expected_key = key0.float().clone()

    for step, pos in enumerate(positions):
        row = torch.zeros(width)
        row[: N_QKV + DI + HI] = torch.randn(N_QKV + DI + HI)
        row[N_QKV : N_QKV + DI] = row[N_QKV : N_QKV + DI] * 2.0 + 0.5  # a key with a mean to remove
        row[N_QKV + DI : N_QKV + DI + HI] = row[N_QKV + DI : N_QKV + DI + HI].abs() * 0.1  # head weights
        row = row.to(torch.bfloat16).float()
        if row_layout == "tile":
            x = torch.zeros(1, 1, TILE, width)
            x[0, 0, 0] = row
            row_tt = _dev(x, device, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        else:
            row_tt = _dev(row.reshape(1, 1, 1, width), device, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        ang = (torch.rand(ROPE // 2) * 6.0).repeat_interleave(2)
        cos, sin = ang.cos().to(torch.bfloat16).float(), ang.sin().to(torch.bfloat16).float()
        i32 = lambda v: _dev(torch.tensor([v], dtype=torch.int32), device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)

        kv_out_tt = ttnn.experimental.deepseek.fused_lightning_select_kv(
            query_tt,
            key_tt,
            w_tt,
            kv_tt,
            pt_tt,
            i32(pos),
            topk,
            valid_length_tensor=_dev(
                torch.tensor([pos + 1], dtype=torch.int32), device, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
            ),
            num_keys_tensor=i32(pos + 1),
            indexer_qkv_row=row_tt,
            indexer_wq_b=wq_tt,
            indexer_k_norm=k_norm_tt,
            indexer_cos=_dev(_row_tile(cos), device, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            indexer_sin=_dev(_row_tile(sin), device, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            indexer_trans=trans_tt,
            indexer_q_lora_rank=QL,
            indexer_key_col=N_QKV,
            indexer_rope_dim=ROPE,
            indexer_q_eps=EPS,
            indexer_k_eps=1e-6,
        )[0]

        # ---- the prologue against the host reference ----
        q_a, k_raw, w = row[:QL], row[N_QKV : N_QKV + DI], row[N_QKV + DI : N_QKV + DI + HI]
        s_q = torch.rsqrt(q_a.pow(2).mean() + EPS)
        q = (s_q * (q_a @ wq_b)).reshape(HI, DI)
        q[:, :ROPE] = _rope(q[:, :ROPE], cos, sin)
        k = torch.nn.functional.layer_norm(k_raw, (DI,), k_w, k_b, eps=1e-6)
        k[:ROPE] = _rope(k[:ROPE], cos, sin)
        phys = page_table[0, pos // BLOCK].item()
        expected_key[phys, 0, pos % BLOCK] = k

        got_q = ttnn.to_torch(query_tt).float().reshape(n_cores, HI, DI)
        got_w = ttnn.to_torch(w_tt).float().reshape(n_cores, HI)
        got_key = ttnn.to_torch(key_tt).float()
        assert torch.equal(got_q, got_q[0].expand(n_cores, HI, DI)), "query replicas differ between cores"
        assert torch.equal(got_w, w.expand(n_cores, HI)), "head weights differ from the row on some core"
        for name, exp, got in [
            ("query", q, got_q[0]),
            ("query rope part", q[:, :ROPE], got_q[0, :, :ROPE]),
            ("key", k, got_key[phys, 0, pos % BLOCK]),
        ]:
            passing, msg = comp_pcc(exp, got, pcc=0.999)
            rel = ((exp - got).norm() / exp.norm()).item()
            logger.info(f"step {step} pos {pos} {name}: pcc {msg}, rel err {rel:.2e}")
            assert passing, f"step {step}: {name} diverges from the reference: {msg}"
            assert rel < 2e-2, f"step {step}: {name} relative error {rel:.3e}"
        others = torch.ones(pages, 1, BLOCK, dtype=torch.bool)
        others[phys, 0, pos % BLOCK] = False
        assert torch.equal(got_key[others], expected_key[others]), "key-cache rows other than pos changed"
        expected_key[phys, 0, pos % BLOCK] = got_key[phys, 0, pos % BLOCK]  # later steps compare exactly

        # ---- the selection against a top-k of the device's own query / weights / keys ----
        logical_keys = torch.stack(
            [got_key[page_table[0, t // BLOCK].item(), 0, t % BLOCK] for t in range(pos + 1)]
        )  # [pos + 1, D]
        scores = (torch.relu(got_q[0] @ logical_keys.T) * got_w[0][:, None]).sum(0)
        n_sel = min(topk, pos + 1)
        ref = set(torch.topk(scores, n_sel).indices.tolist())
        got_rows = ttnn.to_torch(kv_out_tt).float().reshape(-1, KVD)[:n_sel]
        got = set((got_rows[:, 0] * 256 + got_rows[:, 1]).long().tolist())
        overlap = len(ref & got) / n_sel
        logger.info(f"step {step} pos {pos}: {len(got)} distinct rows, top-k overlap {overlap:.4f}")
        assert len(got) == n_sel, "duplicate or missing selected rows"
        assert max(got) <= pos, "selected a key past cur_pos"
        assert overlap >= 0.995, f"step {step}: only {overlap:.4f} of the top-k selected"
