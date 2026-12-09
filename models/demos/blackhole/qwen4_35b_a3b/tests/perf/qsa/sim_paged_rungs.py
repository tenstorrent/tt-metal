# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P1 paged KV, single-chip functional rungs for the ttsim simulator (and, later, one chip): the stock ops the paging adds, on real kernels.

  R1  ``BlockMapTable.remap`` (``ttnn.gather`` on a FLOAT32 RM table + UINT32 RM ids, typecast to UINT32) == ``PagedRows.remap_ids`` for a shuffled pool, ids over the whole row width (window tile included), dead rows
  R2  the paged history read (``ttnn.embedding``, UINT32 ids over the flat bf16 pool) == the lane's logical rows, zero row past the mapped pages
  R3  ``QsaPrefill._write_kv`` paged (one blend read-back gather + ``slice_write`` per page piece, begin rows arbitrary, 44-row mid-page start, last partial page) == the expected pool, nothing else touched; with the owner-flag
      blend, own = 1 writes and own = 0 leaves the pool
(The window's version of these rungs, plus the 16000 / 1M-tier remaps and the program-cache rung, is ``b5-model/p1/g0/g0_rungs_v1.py``.)

Run (sim): cd /home/ttuser/ssinghal/main/tt-metal && PYTHONPATH=<paged tree> ~/ssinghal/qwen4_program/bin/sim.sh run paged -t 1500 -- python_env/bin/python <this file> [R1 R2 R3]
(The main checkout's python_env no longer JITs ``ttnn.gather`` on the simulator (its headers do not match its build): use the built tree's runtime, ``bin/sim.sh run paged -t 1500 -- bash -c 'SIM=$TT_METAL_SIMULATOR; . b5-model/p0/p0_tree_env_v1.sh <paged tree> <built tree>; export TT_METAL_SIMULATOR=$SIM; cd <paged tree> && python <this file>'``; the env script unsets the simulator variable, so it must be re-exported.)
(cwd = the tree whose build is in use: stock-op kernels JIT from cwd; the paged tree is python-only and only supplies ``models.*``.)  Exit code 0 = every selected rung passed bit-exact.
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qpf
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable, PagedKV
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

CTX, LANES, RPU, WD = 4224, 4, 2, 512
WIDTH = CTX // 4 + 32
DRAM, RM = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT


def make_pool(seed, tokens):
    pool = PairPool(reserved_pages(LANES) + LANES * (CTX // PAGE) + 6, LANES, CTX // PAGE, reserved_pages(LANES))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(LANES):
        pool.reserve(lane, tokens[lane])
    return pool


def up(dev, t, dt):
    return ttnn.from_torch(t, dtype=dt, layout=RM, device=dev, memory_config=DRAM)


def r1(dev):
    paged = PagedKV(h=LANES, pool_users=LANES, ctx=CTX, shuffle_seeds=(1, 2))
    for lane, n in enumerate([4000, 900, 130, 0]):
        paged.reserve(lane, n)
    bm = BlockMapTable(dev, paged, 0, RPU, WIDTH)  # one chip: pair 0's table
    ids = torch.randint(0, WIDTH, (1, 1, 32, 512), generator=torch.Generator().manual_seed(2))
    out = ttnn.to_torch(bm.remap(up(dev, ids, ttnn.uint32))).to(torch.int64).reshape(32, 512)
    users = [r // RPU if r < LANES * RPU else -1 for r in range(32)]
    rm = paged.rowmaps[0]
    ref = rm.remap_ids(ids.reshape(32, 512).numpy(), users, WIDTH)
    ok = (out.numpy() == ref).all()
    bad = np.argwhere(out.numpy() != ref)
    print(
        f"R1 first table: {len(bad)} / {ref.size} mismatches; first {bad[:4].tolist()}; out {out.numpy()[tuple(bad[0])] if len(bad) else None} ref {ref[tuple(bad[0])] if len(bad) else None}",
        flush=True,
    )
    paged.release(3)  # a page change: refresh rewrites the table in place, remap sees it
    assert bm.refresh()
    out2 = ttnn.to_torch(bm.remap(up(dev, ids, ttnn.uint32))).to(torch.int64).reshape(32, 512)
    ref2 = rm.remap_ids(ids.reshape(32, 512).numpy(), users, WIDTH)
    print(
        f"R1 after refresh: {(out2.numpy() != ref2).sum()} mismatches; tables differ: {not (ref == ref2).all()}",
        flush=True,
    )
    return bool(ok and (out2.numpy() == ref2).all() and not (ref == ref2).all())


def r2(dev):
    pool = make_pool(3, [700, 700, 700, 700])
    rm = PagedRows(pool, CTX)
    kv = torch.zeros(1, 1, pool.n_pages * PAGE, WD, dtype=torch.bfloat16)
    rows = torch.randn(700, WD, generator=torch.Generator().manual_seed(4)).bfloat16()
    kv[0, 0, torch.from_numpy(rm.rows(2, np.arange(700)))] = rows
    pool_t = up(dev, kv, ttnn.bfloat16)
    qp = object.__new__(qpf.QsaPrefill)
    qp.rm, qp.dev, qp.kv_cols = rm, dev, WD
    qp.s = SimpleNamespace(rm=rm)  # the C1 guard (_check_rm) compares qp.rm with the chain's pool layout
    h = ttnn.to_torch(qp._read_history(SimpleNamespace(kv=pool_t), 2, 1024)).reshape(1024, WD)
    return bool(torch.equal(h[:700], rows) and not h[700:].any())


def r3(dev):
    pool = make_pool(5, [1100] * LANES)
    rm = PagedRows(pool, CTX)
    kv0 = torch.zeros(1, 1, pool.n_pages * PAGE, WD, dtype=torch.bfloat16)
    kv0[0, 0, rm.rows(1, np.arange(1100))[::7].tolist()] = 7.0  # stale rows of the lane itself (rewritten) ...
    kv0[0, 0, rm.rows(0, np.arange(100))] = 3.0  # ... and another lane's rows (must survive)
    pool_t = up(dev, kv0, ttnn.bfloat16)
    qp = object.__new__(qpf.QsaPrefill)
    qp.rm, qp.write_mask, qp.dev, qp.kv_cols = rm, None, dev, WD
    qp.s = SimpleNamespace(rm=rm)
    exp = kv0.clone()
    for p0, t, sd in (
        (0, 512, 1),
        (512, 300, 2),
        (812, 288, 3),
    ):  # a 1100-token prompt; the last chunk starts 44 rows into a page and ends mid-page
        r = torch.randn(1, 1, t, WD, generator=torch.Generator().manual_seed(sd)).bfloat16()
        ttnn.deallocate(qp._write_kv(up(dev, r, ttnn.bfloat16), SimpleNamespace(kv=pool_t), 1, p0, t, WD))
        exp[0, 0, torch.from_numpy(rm.rows(1, np.arange(p0, p0 + t)))] = r[0, 0]
    ok = torch.equal(ttnn.to_torch(pool_t).reshape(exp.shape), exp)
    own0 = ttnn.from_torch(
        torch.zeros(1, 1, 1, WD).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=DRAM,
    )
    keep1 = ttnn.from_torch(
        torch.ones(1, 1, 1, WD).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM
    )
    qp.write_mask = {WD: (own0, keep1)}  # a non-owner pair's chips: the same writes must leave the pool as it is
    before = ttnn.to_torch(pool_t).reshape(exp.shape).clone()
    r = torch.randn(1, 1, 200, WD, generator=torch.Generator().manual_seed(9)).bfloat16()
    ttnn.deallocate(qp._write_kv(up(dev, r, ttnn.bfloat16), SimpleNamespace(kv=pool_t), 2, 100, 200, WD))
    ok = ok and torch.equal(ttnn.to_torch(pool_t).reshape(exp.shape), before)
    own1 = ttnn.from_torch(
        torch.ones(1, 1, 1, WD).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM
    )
    keep0 = ttnn.from_torch(
        torch.zeros(1, 1, 1, WD).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=DRAM,
    )
    qp.write_mask = {WD: (own1, keep0)}  # the owner pair: the blend (one gather read-back) writes the rows
    ttnn.deallocate(qp._write_kv(up(dev, r, ttnn.bfloat16), SimpleNamespace(kv=pool_t), 2, 100, 200, WD))
    before[0, 0, torch.from_numpy(rm.rows(2, np.arange(100, 300)))] = r[0, 0]
    return bool(ok and torch.equal(ttnn.to_torch(pool_t).reshape(exp.shape), before))


if __name__ == "__main__":
    sel = sys.argv[1:] or ["R1", "R2", "R3"]
    dev = ttnn.open_device(device_id=0)
    res = {}
    try:
        for name, fn in (("R1", r1), ("R2", r2), ("R3", r3)):
            if name in sel:
                res[name] = fn(dev)
                print(f"RUNG {name}: {'PASS' if res[name] else 'FAIL'}", flush=True)
    finally:
        ttnn.close_device(dev)
    sys.exit(0 if res and all(res.values()) else 1)
