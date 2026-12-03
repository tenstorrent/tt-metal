# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""GE.1: the gather engine (tt/gather_engine.Engine, ttnn.bringup.ds41.gather_engine) on the model's mesh, mesh only (no
model), smallest shape first. Every chip holds its own random records of every segment. One table a "chunk":

    0  H  history-like piece: 320 B pages, the whole mesh the group (owner = chip), 4 segments, deadline slot 0
    1  T  a tails-like piece (out of band: sent whole by the launch that names it), rows past H's, slot 0
    2  K  key-like piece: 1088 B pages (a bfloat8_b tile), a mesh column the group (owner = row), slot 1

Scenarios (each checked on every chip against the host: the destination rows equal the owners' rows, every other row
keeps its fill): drains only; regions (sub-device split, the engine beside a compute chain) stopped at once / after
the chain, a back-off then run, a ready mask holding K back, then the drains; GZ.1's lookahead (H not ready: K walked
ahead of it across two regions, then H); a second chunk (the table write zeroes every core's progress page). No program after the first launches (every value a runtime arg). Then host-timed (median of 5,
synchronized around) at GE_TIME_ROWS (8192: a 1M slot's records) the drain of H alone vs the owned send it replaces,
on each placement (GE_PLACES, default col11,row0).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py"
"""

import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"
ROWS = [int(v) for v in os.environ.get("GE_ROWS", "64,2176").split(",")]
TIME_ROWS = int(os.environ.get("GE_TIME_ROWS", "8192"))
PLACES = [p for p in os.environ.get("GE_PLACES", "col11,row0").split(",") if p]
FILL = 0xA5
HP, KP = 320, 1088


def _dest(n: int, sizes: list) -> list:
    dest = []
    for k, m in enumerate(sizes):
        dest += [k] * m
    return dest + [0] * (n - len(dest))


def place_split(mesh, eng):
    """A sub-device manager: sub-device 1 = the engine's cores' rectangle, sub-device 0 = the rest of the grid (a
    rectangle: col11 -> columns 0-10, row0 -> rows 1-9)."""
    import ttnn

    g = mesh.compute_with_storage_grid_size()
    xs = [int(c.x) for c in eng.cores]
    ys = [int(c.y) for c in eng.cores]
    if eng.place == "row0":
        gat = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, 0))})
        comp = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    else:
        x = min(xs)
        gat = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        comp = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, g.y - 1))})
    assert max(ys) < g.y
    mgr = mesh.create_sub_device_manager([ttnn.SubDevice([comp]), ttnn.SubDevice([gat])], 0)
    return mgr, comp


@mesh_parametrize(timeout_s=1800)
def test_gather_engine_op(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt.gather_engine import ST_BACKOFF, ST_RUN, ST_STOP, Engine
    from models.demos.deepseek_v41_flash_d_p.tt.owned_gather import links, sender

    mesh = mesh_device
    cores.init_caps(mesh)
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    g = torch.Generator().manual_seed(41)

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

    def check(out, srcs, ents, dest, R, page, axis, tag):
        """Chip d: owner o's rows o R + [lo_k, hi_k) (k = dest[d], o over d's group) = chip s's src_k rows."""
        owners = n if axis == 0 else sp
        bad = []
        for d, t in enumerate(ttnn.get_device_tensors(out)):
            got = ttnn.to_torch(t).reshape(owners, R, page)
            want = torch.full((owners, R, page), FILL, dtype=torch.uint8)
            k = dest[d]
            if k is not None:
                for lo, hi, src in [(e[1], e[2], srcs[k]) for e in [ents[k]]]:
                    per = src.reshape(n, R, page)
                    for s in range(n):
                        if axis == 1 and s % tp != d % tp:
                            continue
                        o = s if axis == 0 else s // tp
                        want[o, lo:hi] = per[s, lo:hi]
            if not torch.equal(got, want):
                rows = (got != want).any(-1).nonzero()
                bad.append((d, int(rows.shape[0]), rows[:2].tolist()))
        print(f"[GE.1] {tag}: chips wrong {len(bad)} {bad[:4]}", flush=True)
        return bad

    fails = []
    xa = ttnn.from_torch(
        torch.randn(1, 1, 2048, 4096, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine as GE

    spin = os.environ.get("GE_SPIN", "").strip()  # (diagnostic: a short bound, a missed signal then ends fast)
    old_spin = GE.SPIN
    if spin:
        GE.SPIN = int(spin)
    for place in PLACES:
        eng = Engine(mesh, links(), place)
        GE.SPIN = old_spin
        mgr, comp = place_split(mesh, eng)
        print(
            f"\n[GE.1] {place}: mesh {sp}x{tp}, engine cores {[(c.x, c.y) for c in eng.cores]}, signal core "
            f"{eng.signal_core}, links {eng.L}, payload {eng.payload}",
            flush=True,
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

        def region(ready: int, steps: list, oob=None, look=False, dyn=False):
            """steps: ('c', k) a compute chain of k ops, ('s', state) a signal, ('r', bits) GZ.1's device ready word.
            ``look`` / ``dyn``: GZ.1's lookahead / device readiness."""
            mesh.load_sub_device_manager(mgr)
            try:
                eng.region(ready, oob, look=look, dyn=dyn)
                for kind, v in steps:
                    if kind == "c":
                        compute(v)
                    elif kind == "r":
                        eng.ready_bits(v)
                    else:
                        eng.signal(v)
            finally:
                mesh.clear_loaded_sub_device_manager()
                if os.environ.get("GE_PROGRESS") == "1":  # (diagnostic: each region's host-synced time)
                    t0 = time.perf_counter()
                    ttnn.synchronize_device(mesh)
                    print(
                        f"[GZ.1] region {ready:#05b} look {look} dyn {dyn}: synced +{(time.perf_counter() - t0) * 1e3:.1f} ms",
                        flush=True,
                    )

        n0 = None
        for R in ROWS:
            sizes = [n // 4] * 4
            dest = _dest(n, sizes)
            hsrc = [torch.randint(0, 256, (1, 1, n * R, HP), dtype=torch.uint8, generator=g) for _ in range(4)]
            ksrc = [torch.randint(0, 256, (1, 1, n * R, KP), dtype=torch.uint8, generator=g) for _ in range(4)]
            hloc = [upload(s, ttnn.ShardTensorToMesh(mesh, dim=2)) for s in hsrc]
            kloc = [upload(s, ttnn.ShardTensorToMesh(mesh, dim=2)) for s in ksrc]
            hfill = torch.full((1, 1, n * R, HP), FILL, dtype=torch.uint8)
            kfill = torch.full((1, 1, sp * R, KP), FILL, dtype=torch.uint8)
            hout, kout = upload(hfill, ttnn.ReplicateTensorToMesh(mesh)), upload(
                kfill, ttnn.ReplicateTensorToMesh(mesh)
            )
            hh, kh = host(hfill), host(kfill)
            hcut = [max(0, 3 * R // 4 - 8 * k) for k in range(4)]  # (H: rows [0, cut_k), T: [cut_k, R))
            Hents = [(hloc[k], 0, hcut[k]) for k in range(4)]
            Tents = [(hloc[k], hcut[k], R) for k in range(4)]
            Kents = [(kloc[k], 0, max(0, R - 8 * k)) for k in range(4)]
            q_us = float(os.environ.get("GE_QUANTUM_US", "20"))
            table = [
                eng.piece(hout, R, 0, HP, Hents, dest, ready=0, slot=0, quantum_us=q_us),
                eng.piece(hout, R, 0, HP, Tents, dest, ready=2, slot=0, quantum_us=q_us, oob=True),
                eng.piece(kout, R, 1, KP, Kents, dest, ready=1, slot=1, quantum_us=q_us),
            ]
            full_h = [(hloc[k], 0, R) for k in range(4)]

            def verify(tag):
                return [(place, R, tag, b) for b in check(hout, hsrc, full_h, dest, R, HP, 0, tag + " H+T")] + [
                    (place, R, tag, b) for b in check(kout, ksrc, Kents, dest, R, KP, 1, tag + " K")
                ]

            scenarios = {
                "drains": lambda: None,
                "stop_now": lambda: region(0b111, [("s", ST_STOP)]),
                "regions": lambda: (
                    region(0b001, [("c", 2), ("s", ST_STOP)]),
                    region(0b011, [("c", 4), ("s", ST_STOP)], oob=1),
                    region(0b111, [("s", ST_BACKOFF), ("c", 3), ("s", ST_RUN), ("c", 2), ("s", ST_STOP)]),
                ),
                "masked": lambda: region(0b000, [("c", 2), ("s", ST_STOP)]),
                # GZ.1 (OV-108): H not ready, K walked ahead of it (partly, then whole), then H; then the drains
                "lookahead": lambda: (
                    region(0b010, [("c", 1), ("s", ST_STOP)], look=True),
                    region(0b010, [("c", 3), ("s", ST_STOP)], look=True),
                    region(0b111, [("c", 3), ("s", ST_STOP)], oob=1, look=True),
                ),
                "lookahead_masked": lambda: region(0b000, [("c", 2), ("s", ST_STOP)], look=True),
                # GZ.1: H ready at the launch, K made ready mid-region by the device ready word (taken at the walk's
                # next choice, before the rest of H: table order); a later region with the launch mask, then the drains
                "ready_word": lambda: (
                    region(0b001, [("c", 1), ("r", 0b010), ("c", 3), ("s", ST_STOP)], 1, True, True),
                    region(0b111, [("c", 2), ("s", ST_STOP)], look=True, dyn=True),
                ),
            }
            only = [x for x in os.environ.get("GE_SCEN", "").split(",") if x]  # (diagnostic: these scenarios only)
            if only:
                scenarios = {k: v for k, v in scenarios.items() if k in only}
            n0 = mesh.num_program_cache_entries()  # (after the uploads: the engine's own programs only)
            for name, pre in scenarios.items():
                t_sc = time.perf_counter()
                ttnn.copy_host_to_device_tensor(hh, hout)
                ttnn.copy_host_to_device_tensor(kh, kout)
                eng.write_table(table)
                pre()
                if os.environ.get("GE_PROGRESS") == "1":  # (diagnostic: every core's progress page after the regions)
                    ttnn.synchronize_device(mesh)
                    pt = ttnn.to_torch(ttnn.get_device_tensors(eng.table)[0]).reshape(-1, 64)
                    print(f"[GZ.1] {name} chip 0 progress (core: quanta a piece) {pt[16:26, :4].tolist()}", flush=True)
                tails_sent = name in ("regions", "lookahead", "ready_word")
                t0 = time.perf_counter()
                eng.drain(2, 0b01, oob=None if tails_sent else 1)
                if os.environ.get("GE_PROGRESS") == "1":
                    ttnn.synchronize_device(mesh)
                    print(f"[GZ.1] drain 1: {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
                t0 = time.perf_counter()
                eng.drain(3, 0b10)
                ttnn.synchronize_device(mesh)
                if os.environ.get("GE_PROGRESS") == "1":
                    print(f"[GZ.1] drain 2: {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
                print(f"[GZ.1] {place} R {R} {name}: {(time.perf_counter() - t_sc) * 1e3:.1f} ms", flush=True)
                fails += verify(f"{place} R {R} {name}")
            builds = mesh.num_program_cache_entries() - n0
            print(f"[GE.1] {place} R {R}: program-cache entries during the chunks +{builds}", flush=True)
            if R != ROWS[0]:
                assert builds == 0, f"{place}: {builds} programs built after the first chunk (values only)"
            for t in hloc + kloc + [hout, kout]:
                ttnn.deallocate(t)
        assert not fails, fails[:8]

        # host-timed at a 1M slot: the drain of one history piece (4 segments) vs the owned send it replaces
        R = TIME_ROWS
        hsrc = [torch.randint(0, 256, (1, 1, n * R, HP), dtype=torch.uint8, generator=g) for _ in range(4)]
        hloc = [upload(s, ttnn.ShardTensorToMesh(mesh, dim=2)) for s in hsrc]
        outs = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, n * R, HP]), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(2)
        ]
        dest = _dest(n, [n // 4] * 4)
        ents = [(hloc[k], 0, R) for k in range(4)]
        tab = [eng.piece(outs[0], R, 0, HP, ents, dest, ready=0, slot=0, quantum_us=60.0)]

        def run_engine():
            eng.write_table(tab)
            eng.drain(1, 0b01)

        def run_owned():
            sender(mesh)(outs[1], R, 0, ents, dest)

        res = {}
        for name, fn in (("engine", run_engine), ("owned", run_owned)):
            fn()
            ttnn.synchronize_device(mesh)
            ts = []
            for _ in range(5):
                t0 = time.time()
                fn()
                ttnn.synchronize_device(mesh)
                ts.append((time.time() - t0) * 1e3)
            res[name] = statistics.median(ts)
        mb = 4 * (n // 4) * (n - 1) * R * HP / 1e6 / n  # (MB a chip receives: its segment's rows from n - 1 chips)
        print(
            f"[GE.1] {place} alone, R {R}: engine drain {res['engine']:.3f} ms ({mb / res['engine']:.1f} MB/ms a chip "
            f"received), owned send {res['owned']:.3f} ms",
            flush=True,
        )
        same = all(
            torch.equal(ttnn.to_torch(a), ttnn.to_torch(b))
            for a, b in zip(ttnn.get_device_tensors(outs[0]), ttnn.get_device_tensors(outs[1]))
        )
        print(f"[GE.1] {place}: engine output == owned send output on every chip: {same}", flush=True)
        assert same
        for t in hloc + outs:
            ttnn.deallocate(t)
        mesh.remove_sub_device_manager(mgr)
    ttnn.deallocate(xa)
