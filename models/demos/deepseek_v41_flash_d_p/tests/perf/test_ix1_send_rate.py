# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IX.1 step 2 (OWNER 2026-12-01): the rate of an index-driven send on the gather column, mesh only (no model).

An index-driven send moves scattered compressed-KV rows (320 B records): each selected row is its own DRAM read and,
since its destination row is scattered too, its own fabric packet. The gather engine (ttnn.bringup.ds41.gather_engine,
column 11, GE.1) with ONE page a packet (the piece's K word = 1) does exactly that per row (a 320-B DRAM read, a
320-B fabric write to the row's place in the destination table, the arrival counted in pages); what an index list
adds (a 4-byte id a row from L1) is small next to a packet. So the per-row time of K = 1 is the index-driven send's
rate; K = max (today's contiguous runs, up to 19 rows a 6208-B packet) is the reference.

Measured (device clock stamps, worst chip, median of GE_REPS): one history-like piece (4 segments of 8 chips, the
whole mesh the group: every chip receives its segment's rows from the 31 others), R rows an owner:
- alone, K = max and K = 1, at R = IX1_ROWS (default 1152: ~35.7k rows a chip received, the per-chip union of layer
  2's top-k at 1M by the step-1 study; and 8192: the steady rate);
- K = 1 beside the GE.1 stand-ins on the 11 x 10 grid (the index top-k topk_large_indices; a 2D-mcast matmul, the
  compute-bound stand-in of the q path / sparse_sdpa): the compute's slowdown and the rows a ms sent beside it.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_ix1_send_rate.py"
"""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_ITEM_VARS = ("IX1_ROWS", "IX1_REPS", "IX1_RAW", "IX1_KS")
ROWS = [int(v) for v in os.environ.get("IX1_ROWS", "1152,8192").split(",") if v.strip()]
REPS = int(os.environ.get("IX1_REPS", "5"))
# rows a packet besides 1 and max: 2 / 4 bound a fabric scatter write (NOC_SCATTER_WRITE_MAX_CHUNKS = 4 chunks a packet)
KS = [int(v) for v in os.environ.get("IX1_KS", "2,4").split(",") if v.strip()]


@mesh_parametrize(timeout_s=1800)
def test_ix1_send_rate(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import torch

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests.packed.test_gather_engine_op import HP, _dest, place_split
    from models.demos.deepseek_v41_flash_d_p.tests.perf.test_gather_engine_ab import _Clock, _standins
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_engine import W_K, Engine
    from models.demos.deepseek_v41_flash_d_p.tt.owned_gather import links

    mesh = mesh_device
    cores.init_caps(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    g = torch.Generator().manual_seed(17)
    eng = Engine(mesh, links(), "col11")
    mgr, comp = place_split(mesh, eng)
    sc = eng.signal_core
    clk = _Clock(mesh)
    t0 = time.perf_counter()
    a = clk(sc)
    ttnn.synchronize_device(mesh)
    time.sleep(0.2)
    t1 = time.perf_counter()
    b = clk(sc)
    ttnn.synchronize_device(mesh)
    ghz = float(int(clk.read()[0][b]) - int(clk.read()[0][a])) / ((t1 - t0) * 1e9)

    def span(c, x, y):
        return max(0, int(c[y]) - int(c[x])) / ghz / 1e6

    dest = _dest(n, [n // 4] * 4)
    res = {"mesh": [sp, tp], "links": eng.L, "payload": eng.payload, "page": HP}
    standins = None
    for R in ROWS:
        srcs = [
            ttnn.from_torch(
                torch.randint(0, 256, (1, 1, n * R, HP), dtype=torch.uint8, generator=g),
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
            )
            for _ in range(4)
        ]
        kinds = [("kmax", None), ("k1", 1)] + [(f"k{k}", k) for k in KS]
        outs = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, n * R, HP]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in kinds
        ]
        rows_chip = (n - 1) * R  # (rows a chip receives: its segment's rows from the 31 other chips)
        mb_chip = rows_chip * HP / 1e6
        tabs = {}
        for (kname, kk), out in zip(kinds, outs):
            w = eng.piece(out, R, 0, HP, [(srcs[k], 0, R) for k in range(4)], dest, 0, 0, 60.0)
            if kk is not None:
                w[W_K] = kk  # (kk 320-B rows a packet; 1: the index-driven send's per-row cost)
            tabs[kname] = [w]

        def alone(tab):
            eng.write_table(tab)
            x = clk(sc)
            eng.drain(1, 1)
            y = clk(sc)
            ttnn.synchronize_device(mesh)
            return max(span(c, x, y) for c in clk.read())

        row = {"rows_chip": rows_chip, "mb_chip": mb_chip}
        for kname, tab in tabs.items():
            alone(tab)
            ms = statistics.median([alone(tab) for _ in range(REPS)])
            row[f"{kname}_alone_ms"] = ms
            row[f"{kname}_gbs"] = mb_chip / ms
            row[f"{kname}_krows_per_ms"] = rows_chip / ms / 1e3
            print(
                f"[IX.1 rate] R {R} ({rows_chip} rows, {mb_chip:.1f} MB a chip): {kname} alone {ms:.3f} ms "
                f"({mb_chip / ms:.1f} GB/s, {rows_chip / ms / 1e3:.1f} k rows/ms a chip)",
                flush=True,
            )
        same = all(
            torch.equal(ttnn.to_torch(x), ttnn.to_torch(y))
            for o in outs[1:]
            for x, y in zip(ttnn.get_device_tensors(outs[0]), ttnn.get_device_tensors(o))
        )
        row["k1_equals_kmax"] = bool(same)
        print(f"[IX.1 rate] R {R}: every K's output == K = max output on every chip: {same}", flush=True)
        assert same
        if R == max(ROWS):
            if standins is None:
                standins = _standins(mesh, comp, "col11")
            e_alone = row["k1_alone_ms"]
            for rtype, (desc, fn) in standins.items():
                if desc is None or rtype == "index-key decode":
                    continue

                def region(k: int, with_engine: bool):
                    if with_engine:
                        eng.write_table(tabs["k1"])
                    mesh.load_sub_device_manager(mgr)
                    try:
                        x = clk(sc)
                        if with_engine:
                            eng.region(1)
                        fn(k)
                        y = clk(sc)
                        if with_engine:
                            eng.signal(2)
                    finally:
                        mesh.clear_loaded_sub_device_manager()
                    d0 = d1 = None
                    if with_engine:
                        d0 = clk(sc)
                        eng.drain(1, 1)
                        d1 = clk(sc)
                    ttnn.synchronize_device(mesh)
                    cl = clk.read()
                    return max(span(c, x, y) for c in cl), (max(span(c, d0, d1) for c in cl) if with_engine else None)

                region(1, False)
                one = statistics.median([region(1, False)[0] for _ in range(REPS)])
                k = max(1, int(round(0.6 * e_alone / max(one, 1e-3))))
                region(k, True)
                c_alone = statistics.median([region(k, False)[0] for _ in range(REPS)])
                both = [region(k, True) for _ in range(REPS)]
                c_b = statistics.median([v[0] for v in both])
                d_b = statistics.median([v[1] for v in both])
                sent_rows = max(0.0, rows_chip - d_b * rows_chip / e_alone)
                row[f"k1_beside_{rtype}"] = dict(
                    standin=desc,
                    ops=k,
                    compute_alone_ms=c_alone,
                    compute_beside_ms=c_b,
                    slowdown_pct=100.0 * (c_b - c_alone) / c_alone if c_alone else 0.0,
                    krows_per_ms=sent_rows / c_b / 1e3 if c_b else 0.0,
                )
                print(
                    f"[IX.1 rate] K = 1 beside {rtype} ({desc}, {k} ops): compute {c_alone:.3f} -> {c_b:.3f} ms "
                    f"({row[f'k1_beside_{rtype}']['slowdown_pct']:+.1f} %); rows sent beside "
                    f"{row[f'k1_beside_{rtype}']['krows_per_ms']:.1f} k/ms a chip (alone {row['k1_krows_per_ms']:.1f})",
                    flush=True,
                )
        res[f"R{R}"] = row
        for t in srcs + outs:
            ttnn.deallocate(t)
    mesh.remove_sub_device_manager(mgr)
    path = os.environ.get("IX1_RAW", "").strip() or "/tmp/ix1_send_rate.json"
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"IX1 send rate raw -> {path}", flush=True)
