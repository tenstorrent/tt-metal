# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GS.1: the gather engine's single-request piece on the model's mesh, mesh only (no model), smallest shape first.

A single request's history piece (tt/single_gather.py): 320 B record pages, the whole mesh the group (owner = chip),
ONE entry (every chip's own records rows [0, h)), every chip a destination of it. Sent by unicasts (GE.1's port kernel)
or, F_MCAST (GS.1), as each port's branch of a 2D multicast. Per row count (GS_OP_ROWS, default 64, 2176) and mode
(unicast, mcast), three "chunks" in a row (new records each, a new table each: the arrival counters must come back to 0
or a later drain returns early), each: regions (the sub-device split, the engine beside a compute chain, STOP), then the
drain; checked on every chip against the host (owner o's rows [0, h) at o R = chip o's records; every other row keeps
its fill). No program after the first chunk (values only). Then host-timed (median of 5) at GS_OP_TIME_ROWS (16000: a
1M single request's records an owner) the drain alone, unicast vs mcast, vs the serial high_bw_all_gather of the same
records (history_gather._gather_full's call) it replaces.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_single_gather_op.py"
"""

import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"
ROWS = [int(v) for v in os.environ.get("GS_OP_ROWS", "64,2176").split(",")]
TIME_ROWS = int(os.environ.get("GS_OP_TIME_ROWS", "16000"))
FILL = 0xA5
HP = 320


def place_split(mesh, eng):
    """A sub-device manager: sub-device 1 = the engine's column (col11: columns x.. of the grid), sub-device 0 = the
    rest (the batching branch's tests/packed/test_gather_engine_op.place_split, col11 only)."""
    import ttnn

    g = mesh.compute_with_storage_grid_size()
    x = min(int(c.x) for c in eng.cores)
    gat = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    comp = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, g.y - 1))})
    mgr = mesh.create_sub_device_manager([ttnn.SubDevice([comp]), ttnn.SubDevice([gat])], 0)
    return mgr, comp


@mesh_parametrize(timeout_s=1800)
def test_single_gather_op(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import ccl, cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_engine import ST_STOP, Engine, links

    mesh = mesh_device
    cores.init_caps(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    g = torch.Generator().manual_seed(141)
    eng = Engine(mesh, links(), "col11")
    mgr, comp = place_split(mesh, eng)
    dest = [0] * n
    modes = ["unicast"] + (["mcast"] if eng.mcast_ok(0, dest) else [])
    print(f"\n[GS.1] mesh {sp}x{tp}, torus {eng.torus}, links {eng.L}, modes {modes}", flush=True)

    def upload(t, mapper):
        return ttnn.from_torch(
            t,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    def host(t):
        return ttnn.from_torch(
            t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )

    def check(out, src, R, h, tag):
        per = src.reshape(n, R, HP)
        want = torch.full((n, R, HP), FILL, dtype=torch.uint8)
        want[:, :h] = per[:, :h]
        bad = []
        for d, t in enumerate(ttnn.get_device_tensors(out)):
            got = ttnn.to_torch(t).reshape(n, R, HP)
            if not torch.equal(got, want):
                rows = (got != want).any(-1).nonzero()
                bad.append((d, int(rows.shape[0]), rows[:2].tolist()))
        print(f"[GS.1] {tag}: chips wrong {len(bad)} {bad[:4]}", flush=True)
        return bad

    xa = ttnn.from_torch(
        torch.randn(1, 1, 2048, 4096, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def compute(k: int):
        y = xa
        for _ in range(k):
            z = ttnn.multiply(y, 1.0009765625, memory_config=ttnn.DRAM_MEMORY_CONFIG, sub_core_grids=comp)
            if y is not xa:
                ttnn.deallocate(y)
            y = z
        if y is not xa:
            ttnn.deallocate(y)

    def region(k: int):
        mesh.load_sub_device_manager(mgr)
        try:
            eng.region(0b11)
            compute(k)
            eng.signal(ST_STOP)
        finally:
            mesh.clear_loaded_sub_device_manager()

    fails = []
    n0 = None
    for R in ROWS:
        h = R - 32 if R > 64 else R
        fill = torch.full((1, 1, n * R, HP), FILL, dtype=torch.uint8)
        out = upload(fill, ttnn.ReplicateTensorToMesh(mesh))
        fh = host(fill)
        for mode in modes:
            for c in range(3):
                src = torch.randint(0, 256, (1, 1, n * R, HP), dtype=torch.uint8, generator=g)
                loc = upload(src, ttnn.ShardTensorToMesh(mesh, dim=2))
                ttnn.copy_host_to_device_tensor(fh, out)
                eng.write_table([eng.piece(out, R, 0, HP, [(loc, 0, h)], dest, 1, 0, 20.0, mcast=mode == "mcast")])
                if c == 1:
                    region(2)
                elif c == 2:
                    region(0)
                    region(3)
                eng.drain(1, 0b1)
                ttnn.synchronize_device(mesh)
                fails += [(R, mode, c, b) for b in check(out, src, R, h, f"R {R} {mode} chunk {c}")]
                ttnn.deallocate(loc)
        ttnn.deallocate(out)
        if n0 is None:  # (after the first row count: every scenario's programs built once)
            n0 = mesh.num_program_cache_entries()
    builds = mesh.num_program_cache_entries() - n0
    print(f"[GS.1] program-cache entries after the first row count: +{builds}", flush=True)
    assert not fails, fails[:8]
    assert len(ROWS) < 2 or builds == 0, f"{builds} programs built after the first row count (values only)"

    # host-timed at a 1M single request: the drain alone, unicast vs mcast, vs the serial high_bw_all_gather
    R = TIME_ROWS
    src = torch.randint(0, 256, (1, 1, n * R, HP), dtype=torch.uint8, generator=g)
    loc = upload(src, ttnn.ShardTensorToMesh(mesh, dim=2))
    outs = {
        k: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n * R, HP]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for k in modes + ["hbag"]
    }
    s0, s1 = ccl._sems(mesh, None)

    def run(mode):
        if mode == "hbag":
            ttnn.experimental.high_bw_all_gather(
                loc,
                2,
                outs["hbag"],
                cluster_axis=None,
                num_links=ccl.AG_LINKS,
                gathered_dim_size=n * R,
                ready_semaphore=s0,
                data_valid_semaphore=s1,
            )
            return
        eng.write_table([eng.piece(outs[mode], R, 0, HP, [(loc, 0, R)], dest, 1, 0, 60.0, mcast=mode == "mcast")])
        eng.drain(1, 0b1)

    res = {}
    for mode in modes + ["hbag"]:
        run(mode)
        ttnn.synchronize_device(mesh)
        ts = []
        for _ in range(5):
            t0 = time.time()
            run(mode)
            ttnn.synchronize_device(mesh)
            ts.append((time.time() - t0) * 1e3)
        res[mode] = statistics.median(ts)
    mb = (n - 1) * R * HP / 1e6  # (MB a chip receives)
    print(
        "[GS.1] R " + str(R) + ": " + ", ".join(f"{k} {v:.3f} ms ({mb / v:.1f} MB/ms a chip)" for k, v in res.items()),
        flush=True,
    )
    for k, v in res.items():
        metrics.record(f"gs_op_{k}_ms_r{R}", round(v, 3))
    ref = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(outs["hbag"])]
    for mode in modes:
        same = all(torch.equal(a, ttnn.to_torch(b)) for a, b in zip(ref, ttnn.get_device_tensors(outs[mode])))
        print(f"[GS.1] {mode} output == high_bw_all_gather output on every chip: {same}", flush=True)
        assert same, mode
    for t in [loc] + list(outs.values()):
        ttnn.deallocate(t)
    mesh.remove_sub_device_manager(mgr)
    ttnn.deallocate(xa)
