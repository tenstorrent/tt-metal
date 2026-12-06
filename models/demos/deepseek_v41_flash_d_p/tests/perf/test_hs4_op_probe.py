# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.4 op probe (mesh only, no model): the serving chunk's ids issue and host setup before layer 0, HOST_SETUP_CPP
off vs on, at the model's shapes (8192-token chunk, engine input uint32 [SP, 1, chunk / SP + 4 header words]).
- issue: tt/ids_read.PendingIds' constructor, off (get_device_tensors + SP non-blocking from_device + event, the map
  given) vs on (Tensor.cpu_shards of column 0 in one call + event, no map); the read bytes of both checked equal to the
  engine's rows.
- setup: issue + the map + every segment's tails + the chain start (off: PendingIds(src) + note_tail / take_engram_tail
  + TtDS41Model._chain_plan; on: PendingIds(None) + TtDS41Model._setup_plan), with synthetic slot states and the
  engram layers' hasher (no first-layer job: that part is the same C++ in both), single (window) / 4 / 8 segments;
  the natural-order ids, tails and history of both checked equal.
Both sides in one process, seeded random order a round, HS4O_N rounds (median, ms a chunk). Prints one line a case.

    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_hs4_op_probe.py
"""

from __future__ import annotations

import os
import random
import statistics
import time

import pytest
import torch

import ttnn

BATCH_SHARED = True
CHUNK = 8192
PAD = 0xFFFFFFFF


def _med(xs):
    return round(statistics.median(xs), 4)


@pytest.mark.timeout(1800)
def test_hs4_op_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_hs4_setup_cpp as T
    from models.demos.deepseek_v41_flash_d_p.tests.test_engram_host_cpp import synthetic_hasher
    from models.demos.deepseek_v41_flash_d_p.tt.ids_read import PendingIds

    n = int(os.environ.get("HS4O_N", "60"))
    sp, tp = (int(x) for x in tuple(mesh_device.shape))
    w = CHUNK // sp
    g = torch.Generator().manual_seed(0)
    flat = torch.randint(0, 129_280, (CHUNK,), generator=g)
    rows = torch.cat([flat.view(sp, 1, w), torch.full((sp, 1, 4), 7, dtype=torch.int64)], dim=-1)
    inp = ttnn.from_torch(
        rows.to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.create_mesh_mapper(
            mesh_device, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(0), ttnn.PlacementReplicate()])
        ),
    )
    ident = torch.arange(CHUNK, dtype=torch.int64)

    def check_bytes(p):
        ttnn.event_synchronize(p._ev)
        got = torch.cat([b.view(torch.int32).reshape(-1)[:w].to(torch.int64) & 0xFFFFFFFF for b in p._bufs])
        assert torch.equal(got, flat), "read bytes"

    # (the issue alone)
    res = {}

    def rec(k, v):
        res.setdefault(k, []).append(v * 1e3)

    for _ in range(3):
        for src in (ident.clone(), None):
            p = PendingIds(mesh_device, inp, src, PAD, w, chunk=CHUNK)
            check_bytes(p)
            p.src_ready = True
    rng = random.Random(1)
    for _ in range(n):
        for side in rng.sample(["off", "on"], 2):
            ttnn.synchronize_device(mesh_device)
            src = ident.clone() if side == "off" else None
            t0 = time.perf_counter()
            p = PendingIds(mesh_device, inp, src, PAD, w, chunk=CHUNK)
            rec(f"issue {side}", time.perf_counter() - t0)
            check_bytes(p)
            p.src_ready = True  # (never started: __del__ waits for the read only)
    # (issue + the setup, synthetic slots; the model's engram hasher shape, two engram layers)
    hs = synthetic_hasher(8)
    m_off, m_on = T._model(hs, None, None), T._model(hs, None, None)
    for mm in (m_off, m_on):
        mm._engram_full = {}  # (no first-layer job: the same C++ either way)

    def cases():
        yield "single", [(131072, CHUNK, CHUNK)]
        yield "4x2k", [(131072 + 4096 * k, 2048, 2048) for k in range(4)]
        yield "8x1k", [(131072 + 4096 * k, 1024, 1024) for k in range(8)]

    for name, segs in cases():
        sts = {s: [T._state(mm, 300 + k) for k in range(len(segs))] for s, mm in (("off", m_off), ("on", m_on))}
        single = name == "single"

        def run(side):
            mm = m_off if side == "off" else m_on
            st = sts[side]
            if side == "off":
                p = PendingIds(mesh_device, inp, ident.clone(), PAD, w, chunk=CHUNK)
                if single:
                    start = segs[0][0]
                    prev = [int(st[0].history[q]) for q in range(start - 3, start)]
                    st[0].take_engram_tail(prev)
                    mm._chain_plan(p, [(0, 0, None, st[0], start)], (), single=True)
                else:
                    items, hist, off = [], [], 0
                    for k, (start, n_, v) in enumerate(segs):
                        st[k].note_tail(start)
                        hist.append((st[k], off, v, start))
                        items.append((k, off, v, st[k], start))
                        off += n_
                    mm._chain_plan(p, items, hist, single=False)
            else:
                p = PendingIds(mesh_device, inp, None, PAD, w, chunk=CHUNK)
                if single:
                    start = segs[0][0]
                    prev = [int(st[0].history[q]) for q in range(start - 3, start)]
                    mm._setup_plan(
                        p, [(0, 0, CHUNK, -1, "window", st[0], start, prev, 0, 0)], single=True, src_geo=(0, 0, CHUNK)
                    )
                else:
                    items, off = [], 0
                    for k, (start, n_, v) in enumerate(segs):
                        items.append((k, off, v, v, "history", st[k], start, None, 1, off))
                        off += n_
                    mm._setup_plan(p, items, single=False, src_geo=(1, 0, 0))
            return p

        out = {}
        for _ in range(3):
            for side in ("off", "on"):
                out[side] = run(side)
                out[side].wait()
        for _ in range(n):
            for side in rng.sample(["off", "on"], 2):
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                p = run(side)
                rec(f"setup {name} {side}", time.perf_counter() - t0)
                p.wait()
                out[side] = p
        # (the same ids, history and tails; the single side's map: the server order of start 0, the identity)
        assert torch.equal(out["off"].nat, out["on"].nat), name
        for a, b in zip(sts["off"], sts["on"]):
            assert torch.equal(a.history, b.history), name
            for i in a.tail:
                assert torch.equal(a.tail[i], b.tail[i]), (name, i)
    for k in sorted(res):
        v = res[k]
        print(f"HS4O {k}: median {_med(v)} ms (min {min(v):.4f}, max {max(v):.4f}, n {len(v)})", flush=True)
    for k in ("issue", "setup single", "setup 4x2k", "setup 8x1k"):
        a, b = _med(res[f"{k} off"]), _med(res[f"{k} on"])
        print(f"HS4O {k}: off {a} on {b} saved {round(a - b, 4)} ms", flush=True)
    ttnn.deallocate(inp)
