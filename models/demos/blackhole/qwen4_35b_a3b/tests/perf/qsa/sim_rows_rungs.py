# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P4 rows path, single-chip functional rungs for the ttsim simulator (kernels EXECUTE; also runnable on a chip through chips.sh): the stock ops of the rows path on real kernels, through the REAL ``QsaPrefill`` methods.

  R1  static  ``_rows_tables`` + ``_rows_body`` + concat with the tail table == ``qsa_rows.rows_reference`` (static slab, user 1, 64 rows at p0 2304, 512 random block ids per row below the row's complete blocks), bit-exact u32
  R2  paged   the same through the page-table gather + typecast on a SHUFFLED pair pool (``PagedRows``): == ``rows_reference`` with ``paged_phys_block`` / ``paged_row_of``, bit-exact
  R3  sdpa    ``_rows_query`` + ``ttnn.transformer.sparse_sdpa`` over the index rows (dense sub-block at p0 0, sparse sub-block at p0 2304; n = 32 and 64 rows) vs the float64 ``ksplit.sdpa_ref`` (no sink), the 8 live heads
              (PCC >= 0.999, finite; the 24 zero-query heads finite).  n = 64 is the first S > 32 call of the op (decode runs S = 32).
Not covered here (stock ops that the shipped prefill already runs): ``indexer_score_dsa`` and ``topk_large_indices`` (window W1 compares them through the composite).

Run (sim, the built tree's runtime as in sim_paged_rungs.py): bin/sim.sh run p4rungs -t 3000 -- bash -c 'SIM=$TT_METAL_SIMULATOR; . b5-model/p0/p0_tree_env_v1.sh <p4 tree> <built tree>; export TT_METAL_SIMULATOR=$SIM; cd <p4 tree> && python <this file> [R1 R2 R3]'
Exit code 0 = every selected rung passed.
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import PrepStore, QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

CTX, HD, QH, IH, IDM, USERS, USER = 2560, 256, 8, 4, 128, 2, 1
KVC = 2 * HD
DRAM, RM, TL = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT


def up(dev, x, dtype, layout):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev, memory_config=DRAM)


def layer(dev, paged, sub):
    block_rows = CTX // 4 + 32
    q = object.__new__(QsaPrefill)
    q.s = SimpleNamespace(
        ctx=CTX, ratio=4, topk=512, block_rows=block_rows, idx_heads=IH, idx_dim=IDM, q_heads=QH, head_dim=HD,
        rope=64, hidden=2048, proj_width=0, rm=SimpleNamespace(paged=paged),
    )  # fmt: skip
    if paged:
        pool = PairPool(reserved_pages(USERS) + USERS * (CTX // PAGE) + 9, USERS, CTX // PAGE, reserved_pages(USERS))
        np.random.default_rng(1).shuffle(pool.free)
        for lane in range(USERS):
            pool.reserve(lane, CTX)
        q.rm, rows = PagedRows(pool, CTX), pool.n_pages * PAGE
    else:
        q.rm, rows = None, USERS * CTX
    pool_t = torch.randn(rows, KVC, generator=torch.Generator().manual_seed(7)).bfloat16()
    ckc = lambda **kw: ttnn.init_device_compute_kernel_config(dev.arch(), packer_l1_acc=False, **kw)  # noqa: E731
    q.chain = SimpleNamespace(
        kv_flat=up(dev, pool_t.reshape(1, 1, rows, KVC), ttnn.bfloat16, RM),
        ckc_sdpa=ckc(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True),
    )
    q.dev, q.rows, q.sub_rows, q.kv_cols = dev, True, sub, KVC
    q._store = PrepStore()
    q.tap, q.dbg = (), {}
    return q, pool_t


def random_ids(p0, n, seed):
    """[n, 512] distinct block ids per row, each below the row's complete blocks (p + 1) // 4."""
    g = np.random.default_rng(seed)
    return np.stack([g.permutation((p0 + i + 1) // 4)[: rw.TOPK] for i in range(n)]).astype(np.int64)


def index_rows(q, p0, n, ids):
    """The device index rows [n, 2112] of one sparse sub-block built from ``ids`` (the same ops as ``_rows_index`` after the top-k)."""
    rp = q._rows_tables(p0, n, USER, n)
    (blk,) = rp["plan"]
    assert not blk.dense
    ids_d = q._up_u32(ids)
    body = q._rows_body(ids_d, n, rp)
    idx = ttnn.concat([body, rp["tail", 0]], dim=3, memory_config=DRAM)
    return ttnn.to_torch(idx).reshape(n, rw.ROW_W).to(torch.int64).numpy() & 0xFFFFFFFF, idx, rp


def refs(q, p0, n, ids):
    pos = p0 + np.arange(n)
    if q.rm is None:
        return rw.rows_reference(ids, pos, rw.static_phys_block(USER, CTX), rw.static_row_of(USER, CTX))
    width = CTX // 4 + 32
    return rw.rows_reference(ids, pos, rw.paged_phys_block(q.rm.pool, USER, width), rw.paged_row_of(q.rm, USER))


def rung_rows(paged):
    def run(dev):
        q, _ = layer(dev, paged, 64)
        ids = random_ids(2304, 64, 3)
        got, _, _ = index_rows(q, 2304, 64, ids)
        ref = refs(q, 2304, 64, ids).astype(np.int64)
        bad = np.argwhere(got != ref)
        print(
            f"{'paged' if paged else 'static'}: {len(bad)} / {ref.size} mismatching index entries; first {bad[:3].tolist()}",
            flush=True,
        )
        return len(bad) == 0

    return run


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def r3(dev):
    q, pool_t = layer(dev, False, 64)
    scale = HD**-0.5
    ok = True
    for p0, n in [(0, 32), (0, 64), (2304, 32), (2304, 64)]:
        g = torch.Generator().manual_seed(11 + n)
        qb = torch.randn(1, QH, n, HD, generator=g).bfloat16()
        if p0 < rw.DENSE_ROWS:
            q._store.rows.clear()
            rp = q._rows_tables(p0, n, USER, n)
            idx = rp["dense", 0]
            sel = ttnn.to_torch(idx).reshape(n, rw.ROW_W).to(torch.int64) & 0xFFFFFFFF
        else:
            ids = random_ids(p0, n, 5)
            q._store.rows.clear()
            _, idx, rp = index_rows(q, p0, n, ids)
            sel = torch.from_numpy(refs(q, p0, n, ids).astype(np.int64))
        sq = q._rows_query(up(dev, qb, ttnn.bfloat16, TL), rp["q_zero", n])
        att = ttnn.transformer.sparse_sdpa(
            sq, q.chain.kv_flat, idx, HD, kv_format=ttnn.transformer.SparseKVFormat.BF16, scale=scale,
            k_chunk_size=rw.k_chunk(), compute_kernel_config=q.chain.ckc_sdpa,
        )  # fmt: skip
        out = ttnn.to_torch(att).reshape(32, n, HD).float()
        qfull = torch.cat([torch.zeros(QH, n, KVC - HD), qb.reshape(QH, n, HD).float()], dim=2)
        ref = ksp.sdpa_ref(qfull, pool_t.float(), sel, HD, scale)
        c = pcc(out[:QH], ref)
        fin = bool(torch.isfinite(out).all())
        print(
            f"R3 p0={p0} n={n}: pcc {c:.6f} max_abs {float((out[:QH].double() - ref).abs().max()):.4f} finite={fin}",
            flush=True,
        )
        ok &= c >= 0.999 and fin
    return ok


if __name__ == "__main__":
    sel = sys.argv[1:] or ["R1", "R2", "R3"]
    dev = ttnn.open_device(device_id=0)
    res = {}
    try:
        for name, fn in (("R1", rung_rows(False)), ("R2", rung_rows(True)), ("R3", r3)):
            if name in sel:
                res[name] = bool(fn(dev))
                print(f"RUNG {name}: {'PASS' if res[name] else 'FAIL'}", flush=True)
    finally:
        ttnn.close_device(dev)
    sys.exit(0 if res and all(res.values()) else 1)
