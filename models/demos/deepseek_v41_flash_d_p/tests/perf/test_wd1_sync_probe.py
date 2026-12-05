# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WD.1 (mesh-only, no model load): the fixed cost at a chunk's ends on this mesh, which test_wd1_chunk_time's
stamped timeline counts as "end" (end stamp -> the host's sync return) and as the begin stamp's launch latency.

On the idle mesh (after a sync), SYNC_N times each, host perf_counter ms:
- sync: ttnn.synchronize_device on an idle mesh (the end of a chunk when the device is already done);
- stamp+sync: one gather_hide stamp (a one-core program on every chip) then the sync: the launch latency of a program
  onto an idle mesh plus the completion round trip;
- stamp x2: two stamps back to back, then the sync: the device-clock gap between them on each chip against the host
  gap between their enqueues (the launch of the second while the first runs);
- each chip's stamp clock rate (two stamps 0.2 s apart against the host clock), written to SYNC_OUT (json): the chips'
  clocks run at different rates, so test_wd1_chunk_time's stamps are converted per chip (wd1_tables);
- under load: LOAD_N back-to-back bf16 matmuls (2048 x 4096 x 4096, the matmul grid 11 x 10 = MAX_WORKER_CORES)
  between two stamps: the stamp clock's ticks against the host interval (less the idle stamp+sync): whether the chips'
  clock (AICLK) drops under load.
Prints the medians. BATCH_SHARED: the resident runner's mesh."""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_ITEM_VARS = ("SYNC_N", "SYNC_OUT", "LOAD_N")


@mesh_parametrize(timeout_s=600)
def test_wd1_sync_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide

    n = int(os.environ.get("SYNC_N", "30") or 30)
    st = gather_hide.stamps(mesh_device)
    assert st is not None
    gather_hide.warm_stamps(mesh_device)
    sync, stamp_sync, gap_host, gap_dev = [], [], [], []
    for _ in range(n):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        sync.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        st("compute")
        ttnn.synchronize_device(mesh_device)
        stamp_sync.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        a = st("compute")
        t1 = time.perf_counter()
        b = st("compute")
        ttnn.synchronize_device(mesh_device)
        gap_host.append((t1 - t0) * 1e3)
        clocks = st.read()
        gap_dev.append([int(c[b]) - int(c[a]) for c in clocks])
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    a = st("compute")
    ttnn.synchronize_device(mesh_device)
    time.sleep(0.2)
    t1 = time.perf_counter()
    b = st("compute")
    ttnn.synchronize_device(mesh_device)
    clk = st.read()
    ghz_chip = [float(int(c[b]) - int(c[a])) / ((t1 - t0) * 1e9) for c in clk]  # (each chip's stamp clock rate)
    ghz = ghz_chip[0]
    out = os.environ.get("SYNC_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/wd1/clock_ghz.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"ghz_chip": ghz_chip, "device_ids": [int(d) for d in mesh_device.get_device_ids()]}, f)
    print(f"WD1 SYNC PROBE: stamp clock GHz per chip {[round(x, 4) for x in ghz_chip]} -> {out}", flush=True)
    med = statistics.median
    # under load: LOAD_N back-to-back matmuls on the matmul grid (MAX_WORKER_CORES: 11 x 10), stamped before / after,
    # the host interval from the first stamp's enqueue to the sync's return; ticks / (host ns - the idle stamp+sync)
    # = the chips' stamp clock under load (== ghz_chip if the clock does not move with load)
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    n_load = int(os.environ.get("LOAD_N", "200") or 200)
    cap = int(settings.get("MAX_WORKER_CORES") or 110)
    g = mesh_device.compute_with_storage_grid_size()
    gx = min(int(g.x), 11)
    gy = max(1, min(int(g.y), cap // gx))
    import torch

    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    x = ttnn.from_torch(
        torch.randn(2048, 4096), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep
    )
    w = ttnn.from_torch(
        torch.randn(4096, 4096), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep
    )
    load = []
    for _ in range(3):
        ttnn.deallocate(ttnn.matmul(x, w, core_grid=ttnn.CoreGrid(y=gy, x=gx)))
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        a = st("compute")
        for _ in range(n_load):
            ttnn.deallocate(ttnn.matmul(x, w, core_grid=ttnn.CoreGrid(y=gy, x=gx)))
        b = st("compute")
        ttnn.synchronize_device(mesh_device)
        host_ms = (time.perf_counter() - t0) * 1e3 - med(stamp_sync)
        clk = st.read()
        load.append((host_ms, [(int(c[b]) - int(c[a])) / (host_ms * 1e6) for c in clk]))
    for host_ms, rates in load:
        print(
            f"WD1 SYNC PROBE: load {n_load} matmuls 2048x4096x4096 on {gx}x{gy}: host {host_ms:.1f} ms; stamp clock "
            f"GHz under load: median {med(rates):.4f} min {min(rates):.4f} (chip {rates.index(min(rates))}) max "
            f"{max(rates):.4f}; idle {med(ghz_chip):.4f}",
            flush=True,
        )
    ttnn.deallocate(x)
    ttnn.deallocate(w)
    dev_ms = [med(g[c] for g in gap_dev) / ghz / 1e6 for c in range(len(gap_dev[0]))]
    print(
        f"WD1 SYNC PROBE: idle sync {med(sync):.3f} ms (min {min(sync):.3f}, max {max(sync):.3f}); stamp+sync "
        f"{med(stamp_sync):.3f} ms (min {min(stamp_sync):.3f}); two stamps: host enqueue gap {med(gap_host):.3f} ms, "
        f"device gap per chip median {med(dev_ms):.3f} min {min(dev_ms):.3f} max {max(dev_ms):.3f} ms",
        flush=True,
    )
