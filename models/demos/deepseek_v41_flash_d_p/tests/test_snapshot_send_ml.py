# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""rf-pstep2: tt/snapshot_send_ml.SnapshotSendML (one program, many layers' owner-only snapshot sends) against the definition and against
SnapshotSend (one call a layer), byte for byte on every chip; then a traced stress loop with an on-device compare.

Rings: NL layers' [1, 1, 192, 512] bf16 ROW_MAJOR rings, different random rows on every chip (a block's owner copy is the only right one).
Patterns: every block local, the steady pattern (one owner, 4 blocks), 4 different owners, zero blocks mixed in, random ring rows; page0s
a random set of the slab's batches (the others must keep their poison). Expected rows of layer j, block b on chip (r, c): zeros (zero),
chip (r, c)'s own ring rows rr_b.. (local), the owner's ring rows (owned).

Stress (SSML_STRESS = calls, default 0): two tables (two ring sets / patterns, A and B) into the SAME slab pages, in one trace: [send A,
compare with A's expected rows, send B, compare with B's] replayed; each compare = page copy of the slab batches into an interleaved
tensor, tilize, ne, sum, added into a counter. A stale or wrong block of either call leaves the other call's rows and counts.

    SSML_STRESS=500000 scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_snapshot_send_ml.py -s
"""

from __future__ import annotations

import os
import random
import time

import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

WIDTH, RING, WINDOW = 512, 192, 128
NL = int(os.environ.get("SSML_NL", "40"))
STRESS = int(os.environ.get("SSML_STRESS", "0"))


def _rings(mesh, n, g):
    R, C = tuple(mesh.shape)
    out, host = [], []
    for _ in range(n):
        h = torch.randn(R, C, RING, WIDTH, generator=g).to(torch.bfloat16)
        host.append(h)
        out.append(
            ttnn.from_torch(
                h,
                device=mesh,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=(R, C)),
            )
        )
    return out, host


def _expected(host, blocks, R, C):
    """{(r, c): [128, 512]} of one layer"""
    out = {}
    for r in range(R):
        for c in range(C):
            rows = []
            for kind, rr in blocks:
                if kind == "zero":
                    rows.append(torch.zeros(32, WIDTH, dtype=torch.bfloat16))
                elif kind == "local":
                    rows.append(host[r, c, rr : rr + 32])
                else:
                    o = int(kind)
                    rows.append(host[o // C, o % C, rr : rr + 32])
            out[(r, c)] = torch.cat(rows)
    return out


def _slab_host(slab, R, C):
    ts = ttnn.get_device_tensors(slab)
    return {(i // C, i % C): ttnn.to_torch(t).reshape(-1, WINDOW, WIDTH) for i, t in enumerate(ts)}


def _patterns(n_chips, rnd):
    rr = lambda: [32 * rnd.randrange(6) for _ in range(4)]  # noqa: E731
    o = rnd.randrange(n_chips)
    pats = [
        ("local", list(zip(["local"] * 4, rr()))),
        ("steady", list(zip([o] * 4, rr()))),
        ("four", list(zip(rnd.sample(range(n_chips), 4), rr()))),
        ("mixed", list(zip(["zero", rnd.randrange(n_chips), "local", rnd.randrange(n_chips)], rr()))),
        ("zero2", list(zip(["zero", "zero", o, o], rr()))),
    ]
    for k in range(4):
        kinds = [rnd.choice(["zero", "local", rnd.randrange(n_chips), rnd.randrange(n_chips)]) for _ in range(4)]
        pats.append((f"rand{k}", list(zip(kinds, rr()))))
    return pats


@mesh_parametrize(timeout_s=7200)
def test_snapshot_send_ml(mesh_device):
    from models.demos.deepseek_v41_flash_d_p.tt.served import alloc_served
    from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send import SnapshotSend
    from models.demos.deepseek_v41_flash_d_p.tt.snapshot_send_ml import SnapshotSendML

    mesh = mesh_device
    R, C = tuple(mesh.shape)
    n = R * C
    g = torch.Generator().manual_seed(1234)
    rnd = random.Random(99)
    rings, host = _rings(mesh, NL, g)
    batches = NL + 4
    slab = alloc_served(mesh, WIDTH, WINDOW, 32, batches, dedup=False)
    ref_slab = alloc_served(mesh, WIDTH, WINDOW, 32, batches, dedup=False)
    ml = SnapshotSendML(mesh, NL)
    one = SnapshotSend(mesh)
    poison = torch.randn(batches, 1, WINDOW, WIDTH, generator=g).to(torch.bfloat16)

    def poison_slab(t):
        hp = ttnn.from_torch(
            poison, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        ttnn.copy_host_to_device_tensor(hp, t)

    fails = 0
    for nl in sorted({2, 7, NL}):
        for name, blocks in _patterns(n, rnd):
            pages = rnd.sample(range(batches), nl)
            idx = rnd.sample(range(NL), nl)
            poison_slab(slab)
            poison_slab(ref_slab)
            ml([rings[i] for i in idx], slab, [p * WINDOW for p in pages], blocks)
            for i, p in zip(idx, pages):
                one(rings[i], ref_slab, p * WINDOW, blocks)
            ttnn.synchronize_device(mesh)
            got, ref = _slab_host(slab, R, C), _slab_host(ref_slab, R, C)
            bad = []
            for (r, c), t in got.items():
                if not torch.equal(t.view(torch.int16), ref[(r, c)].view(torch.int16)):
                    bad.append(("vs-one", r, c))
                for i, p in zip(idx, pages):
                    e = _expected(host[i], blocks, R, C)[(r, c)]
                    if not torch.equal(t[p].view(torch.int16), e.view(torch.int16)):
                        bad.append(("def", r, c, i, p))
                for p in set(range(batches)) - set(pages):
                    if not torch.equal(t[p].view(torch.int16), poison[p, 0].view(torch.int16)):
                        bad.append(("guard", r, c, p))
            print(f"SSML nl {nl} pattern {name} {blocks}: {'OK' if not bad else 'FAIL ' + str(bad[:6])}", flush=True)
            fails += bool(bad)
    assert fails == 0, f"{fails} pattern cases differ"

    # timing: the 40-layer call vs 40 single calls (wall of 20 calls each side, synced)
    blocks = _patterns(n, rnd)[1][1]
    pages = list(range(NL))
    for side in ("ml", "one", "ml", "one"):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(20):
            if side == "ml":
                ml(rings, slab, [p * WINDOW for p in pages], blocks)
            else:
                for i in range(NL):
                    one(rings[i], slab, i * WINDOW, blocks)
        ttnn.synchronize_device(mesh)
        print(
            f"SSML timing {side}: {1e6 * (time.perf_counter() - t0) / 20:.1f} us a {NL}-layer send (wall, synced)",
            flush=True,
        )

    if STRESS <= 0:
        return
    # stress: A and B into the same pages, on-device compare, traced
    pats = _patterns(n, rnd)
    pa, pb = pats[3][1], pats[2][1]
    ringsb, hostb = _rings(mesh, NL, g)
    tabs = (ml.new_table(), ml.new_table())
    ml.write_table(rings, [p * WINDOW for p in pages], pa, tabs[0])
    ml.write_table(ringsb, [p * WINDOW for p in pages], pb, tabs[1])

    def golden(hs, blocks):
        per = {}
        for r, c in [(r, c) for r in range(R) for c in range(C)]:
            per[(r, c)] = torch.cat([_expected(hs[i], blocks, R, C)[(r, c)] for i in range(NL)]).reshape(
                1, 1, NL * WINDOW, WIDTH
            )
        stacked = torch.cat([per[(r, c)] for r in range(R) for c in range(C)]).reshape(R, C, NL * WINDOW, WIDTH)
        return ttnn.from_torch(
            stacked,
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=(R, C)),
        )

    ga, gb = golden(host, pa), golden(hostb, pb)
    from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

    flat = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, NL * WINDOW, WIDTH]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    acc = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32),
        device=mesh,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    # (SSML_BARRIER=1, default: a mesh-wide CCL after each compare, as in serving, where every two sends of this instance are separated by a
    #  P chunk's all-gathers: an owner never waits for its receivers, so back-to-back calls with no barrier race by design (ml_u2 [M]))
    bar = os.environ.get("SSML_BARRIER", "1") == "1"
    bt = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32),
        device=mesh,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def barrier():
        a = ttnn.all_gather(bt, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b = ttnn.all_gather(a, dim=2, cluster_axis=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(a)
        ttnn.deallocate(b)

    def step():
        for tab, rs, gold, blk in ((tabs[0], rings, ga, pa), (tabs[1], ringsb, gb, pb)):
            if bar:
                barrier()
            ml(rs, slab, [p * WINDOW for p in pages], blk, table=tab, write=False)
            page_copy(slab, flat, 0, 0, NL * WINDOW)
            ft = ttnn.to_layout(flat, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ne = ttnn.ne(ft, gold, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            s = ttnn.sum(ne, dim=[2, 3], keepdim=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [1, 1, 1, 1] fp32
            ttnn.add(acc, s, output_tensor=acc)
            for t in (ft, ne, s):
                if t.is_allocated():
                    ttnn.deallocate(t)

    step()  # (compile)
    ttnn.synchronize_device(mesh)
    base = [float(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(acc)]
    assert all(b == 0 for b in base), f"stress: the eager pass already differs: {base}"
    REP = 50
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(REP):
        step()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    replays = max(1, STRESS // (2 * REP))
    t0 = time.perf_counter()
    for k in range(replays):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        if k % 200 == 199:
            ttnn.synchronize_device(mesh)
            v = max(float(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(acc))
            print(
                f"SSML stress {2 * REP * (k + 1)} calls, mismatching elements so far {v:.0f}, {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
    ttnn.synchronize_device(mesh)
    ttnn.release_trace(mesh, tid)
    vals = [float(ttnn.to_torch(t).reshape(-1)[0]) for t in ttnn.get_device_tensors(acc)]
    calls = 2 * REP * replays
    hand = calls * NL * 4
    print(
        f"SSML stress done (barrier {bar}): {calls} ML calls ({hand} layer-block sends), mismatching elements per chip max {max(vals):.0f}",
        flush=True,
    )
    assert max(vals) == 0, f"stress: mismatches {vals}"
