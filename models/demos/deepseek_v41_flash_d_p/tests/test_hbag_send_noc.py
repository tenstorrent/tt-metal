# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""NB.1: ttnn.bringup.ds41.high_bw_all_gather's send_noc (HBAG_SEND_NOC) on the model's mesh, mesh only (no model).

Every gather the gather-hide regions make (tt/gather_hide.Split's sub-device 1: column 11 on the Galaxy) at the model's
kinds: the history records over the whole mesh (cluster_axis None, 320 B uint8 rows), a prefix of them
(gathered_dim_size), and a bf16 tail over the SP axis; each with send_noc 1 (the stock op) and 0, on the gather
sub-device and on the whole grid. Checked byte for byte against the host on every chip (a NoC flip moves the same
bytes on another route), then host-timed back to back on the gather sub-device (median of 5 runs of 4 calls,
synchronized around: the op alone, its device time plus a dispatch) for both NoCs.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \\
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_hbag_send_noc.py"
"""

import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"
ROWS = [int(v) for v in os.environ.get("NB1_ROWS", "128,2176,8192").split(",")]  # an owner's records


def _sync(mesh):
    import ttnn

    ttnn.synchronize_device(mesh)


@mesh_parametrize(timeout_s=900)
def test_hbag_send_noc(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import ccl, cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_hide import Split

    mesh = mesh_device
    cores.init_caps(mesh)
    split = Split.of(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    print(f"\n[NB.1] mesh {sp}x{tp}; gather sub-device {None if split is None else split.gather}")
    g = torch.Generator().manual_seed(41)
    DRAM = ttnn.DRAM_MEMORY_CONFIG

    def run(x, out, axis, noc, on_sub, **kw):
        s0, s1 = ccl._sems(mesh, axis)
        sub = split.sub if on_sub else {}
        ttnn.bringup.ds41.high_bw_all_gather(
            x,
            2,
            out,
            cluster_axis=axis,
            num_links=ccl.AG_LINKS,
            ready_semaphore=s0,
            data_valid_semaphore=s1,
            send_noc=noc,
            **sub,
            **kw,
        )

    def on(on_sub, fn):
        if not on_sub:
            return fn()
        mesh.load_sub_device_manager(split.mgr)
        try:
            return fn()
        finally:
            mesh.clear_loaded_sub_device_manager()

    places = [False] + ([True] if split is not None else [])
    bad, times = [], {}
    for R in ROWS:
        # kinds: (name, axis, source rows a chip, dtype, width, gathered_dim_size)
        kinds = [("records", None, R, ttnn.uint8, 320, None), ("prefix", None, R, ttnn.uint8, 320, n * (R // 2))]
        kinds.append(("tail_sp", 0, R, ttnn.bfloat16, 512, None))
        for name, axis, rows, dt, w, gsize in kinds:
            owners = n if axis is None else sp
            if dt == ttnn.uint8:
                src = torch.randint(0, 256, (1, 1, owners * rows, w), dtype=torch.uint8, generator=g)
            else:
                src = torch.randn(1, 1, owners * rows, w, generator=g).to(torch.bfloat16)
            if axis is None:
                x = ttnn.from_torch(
                    src,
                    dtype=dt,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=DRAM,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
                )
            else:  # (the SP axis: chip (r, c) holds rows block r, replicated over the columns)
                x = ttnn.from_torch(
                    src,
                    dtype=dt,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=DRAM,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(2, None)),
                )
            want = src.reshape(owners * rows, w)
            kw = {} if gsize is None else dict(gathered_dim_size=gsize if axis is None else sp * (R // 2))
            keep = rows if gsize is None else R // 2
            for on_sub in places:
                for noc in (1, 0):
                    out = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([1, 1, owners * rows, w]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
                    )
                    on(on_sub, lambda: run(x, out, axis, noc, on_sub, **kw))
                    _sync(mesh)
                    for q, d in enumerate(ttnn.get_device_tensors(out)):
                        got = ttnn.to_torch(d).reshape(owners, rows, w)[:, :keep]
                        if not torch.equal(got, want.reshape(owners, rows, w)[:, :keep]):
                            bad.append((name, R, on_sub, noc, q))
                    ttnn.deallocate(out)
            if split is not None:  # timing on the gather sub-device, both NoCs on one output
                out = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, owners * rows, w]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM
                )
                for noc in (1, 0):
                    ts = []
                    for k in range(2 + 5):
                        _sync(mesh)
                        t0 = time.perf_counter()
                        on(True, lambda: [run(x, out, axis, noc, True, **kw) for _ in range(4)])
                        _sync(mesh)
                        if k >= 2:
                            ts.append((time.perf_counter() - t0) * 1e3 / 4)
                    times[(name, R, noc)] = statistics.median(ts)
                ttnn.deallocate(out)
                mib = owners * keep * w * (1 if dt == ttnn.uint8 else 2) / 2**20
                t1, t0_ = times[(name, R, 1)], times[(name, R, 0)]
                print(
                    f"[NB.1] {name} R {R} ({mib:.1f} MiB into a chip) on the gather sub-device: ms a call noc1 {t1:.3f}, "
                    f"noc0 {t0_:.3f} ({(t0_ - t1) / t1 * 100:+.1f} %)"
                )
            ttnn.deallocate(x)
    print(f"[NB.1] outputs wrong (kind, R, on gather sub-device, send_noc, chip): {bad[:8]} ({len(bad)})")
    assert not bad
