# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""IX.2: the selective history fetch (tt/selective_fetch.Select, ttnn.bringup.gather_engine kind SELECT) on the
model's mesh, mesh only (no model), smallest shape first.

Every chip owns random 320 B records of every segment (rows < h in buffer A, the rest in B, as the engine's history
and tails packs), every chip's queries pick top-k rows (history-buffer rows q R + l, clustered, a sentinel tail of
random length) of its segment's valid rows. One SELECT launch a "chunk"; checked on every chip against the host:

  * the top-k rows are remapped to q R + (the selected rows of owner q below l) (sentinels kept),
  * the history buffer holds, at every remapped row, the owner's record of that row (A or B), and every other row
    keeps its fill (owner q's rows past its selected count),

for several chunks in a row (the counters taken back, the generation), at IX2_ROWS slab sizes; then host-timed
(median of IX2_REPS, synchronized around) at IX2_TIME_ROWS with the selection fraction IX2_FRAC vs the gather
engine's drain of the whole history (the path it replaces). No program after the first launch of a shape.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/packed/test_selective_fetch_op.py"
"""

import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"
ROWS = [int(v) for v in os.environ.get("IX2_ROWS", "64,2176").split(",") if v]
TIME_ROWS = [int(v) for v in os.environ.get("IX2_TIME_ROWS", "8192,16384").split(",") if v]
FRAC = float(os.environ.get("IX2_FRAC", "0.075"))
REPS = int(os.environ.get("IX2_REPS", "5"))
DIAG = [int(v) for v in os.environ.get("IX2_DIAG", "0").split(",") if v]  # (kernel phase skips, timing only)
QR, KW = 256, 512
PAGE = 320
FILL = 0xA5
SENT = 0xFFFFFFFF


def _dest(n: int, segs: int) -> list:
    per = n // segs
    return [min(d // per, segs - 1) for d in range(n)]


def _topk(g, n: int, R: int, lr: int, frac: float) -> torch.Tensor:
    """[QR, KW] int64 history-buffer rows of one chip: each query row picks KW of a chip-wide pool of ~frac of the
    valid rows (clustered like the indexer's), ascending-free order, a sentinel tail of random length."""
    pool_n = max(KW, int(frac * n * lr))
    owners = torch.randint(0, n, (pool_n,), generator=g)
    rows = torch.randint(0, lr, (pool_n,), generator=g)
    pool = torch.unique(owners * R + rows)
    out = pool[torch.randint(0, int(pool.numel()), (QR, KW), generator=g)]
    k = torch.randint(KW // 2, KW + 1, (QR, 1), generator=g)
    return torch.where(torch.arange(KW).unsqueeze(0) < k, out, torch.full_like(out, SENT))


def _expect(pos: torch.Tensor, R: int, n: int):
    """(remapped rows, per owner its sorted selected local rows) of one chip's top-k rows."""
    valid = pos != SENT
    v = pos[valid]
    sel = torch.unique(v)  # ascending: owner-major, then local row
    rank = torch.empty_like(sel)
    owner = sel // R
    for q in range(n):
        m = owner == q
        rank[m] = q * R + torch.arange(int(m.sum()))
    idx = torch.searchsorted(sel, v)
    out = pos.clone()
    out[valid] = rank[idx]
    return out, sel


@mesh_parametrize(timeout_s=1800)
def test_selective_fetch_op(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine as GE
    from models.demos.deepseek_v41_flash_d_p.tt.selective_fetch import select

    mesh = mesh_device
    cores.init_caps(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    segs = 4 if n >= 8 else 2
    dest = _dest(n, segs)
    g = torch.Generator().manual_seed(42)

    def up(t, dtype, mapper):
        return ttnn.from_torch(
            t,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    def per_chip(t):
        return [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]

    fails = []
    for R in ROWS + TIME_ROWS:
        timing = R in TIME_ROWS and R not in ROWS
        lr = [R - 8 * k for k in range(segs)]
        h = [max(0, 3 * R // 4 - 8 * k) for k in range(segs)]
        A = [torch.randint(0, 256, (1, 1, n * R, PAGE), dtype=torch.uint8, generator=g) for _ in range(segs)]
        B = [torch.randint(0, 256, (1, 1, n * R, PAGE), dtype=torch.uint8, generator=g) for _ in range(segs)]
        Ad = [up(t, ttnn.uint8, ttnn.ShardTensorToMesh(mesh, dim=2)) for t in A]
        Bd = [up(t, ttnn.uint8, ttnn.ShardTensorToMesh(mesh, dim=2)) for t in B]
        ents = [(Ad[k], Bd[k], h[k]) for k in range(segs)]
        sel = select(mesh, QR, KW, R, GE.NS)
        fill = torch.full((1, 1, n * R, PAGE), FILL, dtype=torch.uint8)
        out = up(fill, ttnn.uint8, ttnn.ReplicateTensorToMesh(mesh))
        fill_host = ttnn.from_torch(
            fill, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        chunks = 1 if timing else 3
        for ck in range(chunks):
            tops = [_topk(g, n, R, lr[dest[d]], FRAC) for d in range(n)]
            host_pos = torch.cat([t.view(1, 1, QR, KW) for t in tops], dim=2).to(torch.int64)
            pos = up(host_pos.to(torch.int32), ttnn.uint32, ttnn.ShardTensorToMesh(mesh, dim=2))
            ttnn.copy_host_to_device_tensor(fill_host, out)
            t0 = time.perf_counter()
            sel(pos, out, ents, dest, R)
            ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t0) * 1e3
            got_pos = per_chip(pos)
            got_out = per_chip(out)
            bad = []
            for d in range(n):
                want_pos, chosen = _expect(tops[d], R, n)
                gp = got_pos[d].view(QR, KW).to(torch.int64) & 0xFFFFFFFF
                if not torch.equal(gp, want_pos):
                    bad.append((d, "pos", int((gp != want_pos).sum())))
                    continue
                e = dest[d]
                want = torch.full((n * R, PAGE), FILL, dtype=torch.uint8)
                q, l = chosen // R, chosen % R
                rank = torch.empty_like(chosen)
                for o in range(n):
                    m = q == o
                    rank[m] = o * R + torch.arange(int(m.sum()))
                src = torch.where(
                    (l < h[e]).unsqueeze(-1),
                    A[e].view(n * R, PAGE)[q * R + l],
                    B[e].view(n * R, PAGE)[q * R + l],
                )
                want[rank] = src
                go = got_out[d].view(n * R, PAGE)
                if not torch.equal(go, want):
                    rows = (go != want).any(-1).nonzero().flatten()
                    bad.append((d, "out", int(rows.numel()), rows[:3].tolist()))
            sizes = [int(_expect(tops[d], R, n)[1].numel()) for d in range(3)]
            print(
                f"[IX.2] R {R} chunk {ck}: {dt:.2f} ms (synced, first may compile), selected rows chips 0-2 {sizes} "
                f"of {n * lr[0]}, chips wrong {len(bad)} {bad[:4]}",
                flush=True,
            )
            fails += bad
            ttnn.deallocate(pos)
        if R in TIME_ROWS:
            tops = [_topk(g, n, R, lr[dest[d]], FRAC) for d in range(n)]
            host_pos = torch.cat([t.view(1, 1, QR, KW) for t in tops], dim=2).to(torch.int32)
            hp = ttnn.from_torch(
                host_pos,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
            )
            pos = up(host_pos, ttnn.uint32, ttnn.ShardTensorToMesh(mesh, dim=2))
            ts = []
            for _ in range(REPS):
                ttnn.copy_host_to_device_tensor(hp, pos)
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                sel(pos, out, ents, dest, R)
                ttnn.synchronize_device(mesh)
                ts.append((time.perf_counter() - t0) * 1e3)
            # back to back (one sync after BB calls; the same ids again: ids already remapped are compact rows, the
            # same request sizes): the device time a call when the host runs ahead
            BB = 5
            for dg in DIAG:  # (diagnostic phase skips: timing only, the outputs are not checked)
                sel.diag = dg
                tb = []
                for _ in range(3):
                    ttnn.copy_host_to_device_tensor(hp, pos)
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    for _ in range(BB):
                        sel(pos, out, ents, dest, R)
                    t1 = time.perf_counter()
                    ttnn.synchronize_device(mesh)
                    tb.append(((time.perf_counter() - t0) * 1e3 / BB, (t1 - t0) * 1e3 / BB))
                print(
                    f"[IX.2] TIME R {R} diag {dg}: back to back {statistics.median(x[0] for x in tb):.3f} ms a call "
                    f"(host enqueue {statistics.median(x[1] for x in tb):.3f} ms a call)",
                    flush=True,
                )
            sel.diag = 0
            # the path it replaces: the engine's drain of every segment's whole history (rows [0, lr))
            eng = GE.engine(mesh)
            hents = [(Ad[k], 0, lr[k]) for k in range(segs)]
            te = []
            for _ in range(REPS):
                eng.write_table([eng.piece(out, R, 0, PAGE, hents, dest, ready=0, slot=0, quantum_us=60.0)])
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                eng.drain(1, 1)
                ttnn.synchronize_device(mesh)
                te.append((time.perf_counter() - t0) * 1e3)
            sizes = [int(_expect(tops[d], R, n)[1].numel()) for d in range(n)]
            print(
                f"[IX.2] TIME R {R} frac {FRAC}: select {statistics.median(ts):.3f} ms (min {min(ts):.3f}), "
                f"engine whole-history drain {statistics.median(te):.3f} ms (min {min(te):.3f}); rows a chip "
                f"selected median {statistics.median(sizes)} of {n * lr[0]}",
                flush=True,
            )
            ttnn.deallocate(pos)
        for t in Ad + Bd + [out]:
            ttnn.deallocate(t)
    assert not fails, fails[:8]
