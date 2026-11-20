# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP layer program on the 8x4 mesh with the MoE piece's time options (fused/moe/program.py), each against the
program as it was: the half's own checks with the same thresholds, and the traced latency before and after in one
job. The expert matmuls run at fidelity "p02" throughout (the reference configuration).

    HY4_MOCK=1 run_in_ktree.sh mlpt_time_mock <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mlpt_<opt>_solo <this file> -x -k "rung and <opt> and solo"
    ... -k "rung and <opt> and first"          (32 chips; then the health pair)
    run_in_ktree.sh mlpt_<opt>_layers <this file> -x -k "layers and <opt>"
    run_in_ktree.sh mlpt_<opt>_latency <this file> -x -k "latency and (base or <opt>)"

OPTIONS: "base" nothing; "mask" row_mask (rows that do not decode pick nothing); "r4" the router's matmul through
hifi_mm (router_mm="hifi4_plain"); "mask_r4" both; "relay" the hub as the only multicaster of activation tiles
(fin_count="relay"); "router" the router's matmul through hifi_mm, its weights buffered before x, the rows finished
on the router cores by both of their data-movement RISCs (cut2); "all" the mask, the relay and the router without
cut2; "fast" the relay and the router with cut2, no mask. NONE of relay / router / all / fast has run in this program
on the board: the first rung of the earlier "all" (which had the mask AND cut2) timed out on the root alone, and the
ladder stopped there. ``form``: "sync" the half's default
build, "launch" stream addresses and the router's bias as runtime arguments of the launch (MlpLayer(layer_args)).

rung / layers   test_mlp_layer.py's check_step on golden rows (every row decoding): words at rest, x bit-equal and
                picks identical on every chip, picks against a host router on the device's x, partials, the reduce,
                F against exact arithmetic on the BFP4 weights and against the reference. With "mask" then the same
                rows with only MASK decoding: picks identical on every chip (the mask word is written to every
                chip's hub by one host write through the command queue that also carries the launch, so every chip
                has it before its program starts; a chip with another mask would show here as other picks), the
                decoding rows' picks and F rows as in the step before, the masked rows' picks ROW_IDLE and their F
                rows zero.
latency         checkpoint layer LAT_LAYER, golden rows LAT_ROWS (a union of 48 with every row decoding), the pre
                form (with real expert weights F is not zero, and the post + pre form would move the streams from
                replay to replay), traced: 8 calls per trace and 1, 20 replays back to back, one synchronize.
                Cases: every row decoding; 7, 4, 2 and 1 decoding rows, the others idle (zero streams; with
                "mask" also masked out). The stamped build (HY4_MLPT_STAMPS=1, its own parameter) gives the stages.
Log lines start with HY4_MLPT."""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_mlp.program import MlpLayer, is_mock
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_latency import stages
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import (
    FIRST_WAIT,
    RUNGS,
    Weights,
    check_step,
    galaxy,
    golden_layer,
)
from models.experimental.hy4_preview.fused.moe import audit
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import ROW_IDLE
from models.experimental.hy4_preview.tests.common import pcc

FIDELITY = "p02"
OPTIONS = {
    "base": {},
    "mask": dict(row_mask=True),
    "r4": dict(router_mm="hifi4_plain"),  # the router's matmul through hifi_mm, scores bit-equal to the standard one
    "mask_r4": dict(row_mask=True, router_mm="hifi4_plain"),
    "relay": dict(fin_count="relay"),  # the hub is the only multicaster of activation tiles
    "router": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True),
    # everything that may be combined: the mask, the relay and the router WITHOUT cut2 (row_mask with router_cut2
    # stalls a chip, cause not found: fused/moe/README.md; on one chip this set passed 80 launches, mlpt_scores_all)
    "all": dict(row_mask=True, fin_count="relay", router_mm="hifi4_plain", router_prefetch=144, router_rows=True),
    # no mask, with cut2: the fastest set that passes on one chip (mlpt_b2a)
    "fast": dict(fin_count="relay", router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True),
}
MASK = 0x5A
LAT_LAYER, LAT_ROWS = 2, slice(56, 64)
# (name, decoding rows): the other rows are idle (zero streams)
LAT_CASES = [("8 rows", 8), ("7 rows + 1 idle", 7), ("4 rows + 4 idle", 4), ("2 rows + 6 idle", 2), ("1 row + 7 idle", 1)]


def build(mesh_device, layer, opt, form="sync", **kw):
    w = Weights(layer)
    mlp = MlpLayer(
        mesh_device, wait_limit=FIRST_WAIT, moe_kwargs=dict(fidelity=FIDELITY, **OPTIONS[opt]), layer_args=form == "launch", **kw
    )
    mlp.set_layer(layer, [w.site], 0, w.gamma, w.router_w, w.router_b)
    return mlp, w


def run_checked(mlp, label):
    ttnn.synchronize_device(mlp.mesh)
    mlp.run()
    ttnn.synchronize_device(mlp.mesh)
    status = mlp.status()
    logger.info(f"HY4_MLPT {label}: status after the program: {status or 'all at rest'}")
    assert not status, f"{label}: words not at rest: {status}"


def read_picks(mlp):
    """(ids [8, 8], weights [8, 8], chips with the root's picks) after a run."""
    chips = {c: mlp.read_chip(c) for c in mlp.topo.chips}
    first = chips[mlp.topo.root]
    same = sum(torch.equal(v["ids"], first["ids"]) and torch.equal(v["weights"], first["weights"]) for v in chips.values())
    return first["ids"].long(), first["weights"], same, len(chips)


def masked_step(mlp, mask, label):
    """After a step with every row decoding (its picks and F still on the device): the same input with only ``mask``
    decoding."""
    ids0, w0, _, _ = read_picks(mlp)
    f0 = mlp.read_root()["f"]
    mlp.set_rows(mask)
    run_checked(mlp, f"{label} mask {mask:#04x}")
    ids, w, same, n = read_picks(mlp)
    f = mlp.read_root()["f"]
    active = [r for r in range(L.ROWS) if (mask >> r) & 1]
    idle = [r for r in range(L.ROWS) if not (mask >> r) & 1]
    failed = []
    if same != n:
        failed.append(f"picks identical on {same} of {n} chips")
    for r in active:
        if ids[r].tolist() != ids0[r].tolist() or not torch.equal(w[r], w0[r]):
            failed.append(f"decoding row {r}: picks {ids[r].tolist()}, with every row decoding {ids0[r].tolist()}")
    for r in idle:
        if ids[r].tolist() != [ROW_IDLE] * 8 or w[r].abs().max().item() != 0:
            failed.append(f"masked row {r}: picks {ids[r].tolist()}")
    union = len({int(e) for r in active for e in ids[r].tolist()})
    diff = (f[active] - f0[active]).abs().max().item() if active else 0.0
    idle_max = f[idle].abs().max().item() if idle else 0.0
    logger.info(
        f"HY4_MLPT {label} mask {mask:#04x}: picks identical on {same}/{n} chips; {len(active)} decoding rows with the picks "
        f"and weights of the step with every row decoding, union of {union} (was {len(set(ids0.flatten().tolist()))}); "
        f"their F rows against that step max_abs={diff:.3e} (rms {f0[active].pow(2).mean().sqrt().item():.3e}); masked "
        f"rows of F max_abs={idle_max:.1e}"
    )
    if idle_max != 0.0:
        failed.append(f"a masked row of F is not zero ({idle_max})")
    if active and pcc(f0[active], f[active]) < 0.99999:
        failed.append("the decoding rows of F moved")
    mlp.set_rows((1 << L.ROWS) - 1)
    assert not failed, f"{label} mask {mask:#04x}: " + "; ".join(failed)


@galaxy
@pytest.mark.parametrize("form", ["sync", "launch"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_mock(mesh_device, opt, form):
    """Compiles the 32 programs with the option set and runs the static checks of fused/moe/audit.py on the root's,
    a head's and another chip's program."""
    if not is_mock():
        pytest.skip("the mock's compile and static checks")
    g = torch.Generator().manual_seed(1)
    from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN

    mlp = MlpLayer(mesh_device, moe_kwargs=dict(fidelity=FIDELITY, **OPTIONS[opt]), layer_args=form == "launch")
    site = ((torch.randn(8, 4 * HIDDEN, generator=g) * 0.02), torch.randn(8, generator=g), torch.tensor([0.01, 0.005]))
    small = lambda: L.to_device_stream(mesh_device, torch.zeros(64, 256))
    mlp.set_layer(1, [site], 0, torch.ones(HIDDEN), torch.randn(E, HIDDEN, generator=g) * 0.01, torch.zeros(E), streams=(small(), small()))
    for post in (False, True):
        mlp.run(post=post)
    if mlp.row_mask:
        mlp.set_rows(MASK)
    total = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_per_bank
    for name, coord in (("root", (0, 0)), ("head", (1, 0)), ("other", (0, 1))):
        desc, _ = mlp._chip_program(coord, post=True)
        rows = audit.cb_audit(desc)
        op = mlp.op_root if name == "root" else mlp.op
        feeds = sum(
            len(audit.feed_audit(op, U, n_plain, released))
            for U in range(op.max_slots + 1)
            for n_plain in sorted({0, min(U, op.n_plain), U})
            for released in (True, False)
        ) + sum(len(audit.router_feed_audit(op, arrived)) for arrived in (True, False))
        per_core = {}
        for cb in desc.cbs:
            backed = cb.has_buffer() if callable(cb.has_buffer) else cb.has_buffer
            if backed:
                continue
            for c in ttnn.corerange_to_cores(cb.core_ranges):
                per_core[(c.x, c.y)] = per_core.get((c.x, c.y), 0) + cb.total_size
        worst = max(per_core, key=per_core.get)
        logger.info(
            f"HY4_MLPT mock {opt} {form} {name} chip: {len(desc.kernels)} kernels, {len(desc.cbs)} CBs; cb_audit {len(rows)} "
            f"(core, buffer) rows of the MoE kernels, one producer and one consumer each; {feeds} feed rows fed as consumed; "
            f"largest CB set {per_core[worst]} B on core {worst}; with the tensors {per_core[worst] + mlp.l1_bytes()} of {total} B"
        )


@galaxy
@pytest.mark.parametrize("rung", ["solo", "first"])
@pytest.mark.parametrize("form", ["sync", "launch"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_rung(mesh_device, opt, form, rung):
    """One step of layer 1 on the root alone, then on all 32 chips: the first runs of an option set."""
    if is_mock():
        pytest.skip("needs the board")
    layer = 1
    hf = golden_layer(layer)
    mlp, w = build(mesh_device, layer, opt, form, chips=RUNGS[rung])
    rows = slice(0, 8)
    label = f"{opt} {form} {rung} L{layer}"
    mlp.set_streams(hf["streams_mid"][rows].float())
    run_checked(mlp, label)
    if mlp.row_mask:  # (before the post program moves the streams)
        masked_step(mlp, MASK, label)
        run_checked(mlp, label + " again with every row")
    mlp.run_post()
    ttnn.synchronize_device(mesh_device)
    check_step(mlp, w, hf, rows, f"{label} rows 0..7", full=RUNGS[rung] is None)


@galaxy
@pytest.mark.parametrize("layer", range(1, 6), ids=lambda layer: f"layer{layer}")
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_layers(mesh_device, opt, layer):
    """Four steps (golden rows 0..7, 40..47, 80..87, 120..127) of a layer, as test_mlp_layer.py's test_layers."""
    if is_mock():
        pytest.skip("needs the board")
    hf = golden_layer(layer)
    mlp, w = build(mesh_device, layer, opt)
    results = []
    for start in (0, 40, 80, 120):
        rows = slice(start, start + 8)
        mlp.set_streams(hf["streams_mid"][rows].float())
        ttnn.synchronize_device(mesh_device)
        mlp.run()
        if mlp.row_mask and start == 40:
            ttnn.synchronize_device(mesh_device)
            masked_step(mlp, MASK, f"{opt} L{layer} rows {start}..")
            mlp.run()
        mlp.run_post()
        ttnn.synchronize_device(mesh_device)
        results.append(check_step(mlp, w, hf, rows, f"{opt} L{layer} rows {start}..{start + 7}", per_chip=start == 0))
    a, b = "reference on the device's picks", "exact arithmetic on the BFP4 weights"
    logger.info(
        f"HY4_MLPT summary {opt} L{layer}: unions {[r['union'] for r in results]}; rows with the host router's picks "
        f"{[r['picks']['rows_exact'] for r in results]} of 8 (worst pick below the cut "
        f"{max(r['picks']['below'] for r in results):.1e}, smallest margin {min(r['picks']['margin'] for r in results):.1e}, "
        f"device scores within {max(r['picks']['score_err'] for r in results):.1e}); F vs reference pcc "
        f"{[round(r[a][0], 4) for r in results]} gain {[round(r[a][1], 4) for r in results]}; F vs exact arithmetic on "
        f"BFP4 pcc {[round(r[b][0], 5) for r in results]} gain {[round(r[b][1], 4) for r in results]}; streams update "
        f"pcc {[round(r['streams'][1], 4) for r in results]} gain {[round(r['streams'][2], 4) for r in results]}"
    )


@galaxy
@pytest.mark.parametrize("timing", [False, True], ids=["plain", "stamps"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_latency(mesh_device, opt, timing):
    if is_mock():
        pytest.skip("needs the board")
    hf = golden_layer(LAT_LAYER)
    mlp, w = build(mesh_device, LAT_LAYER, opt, timing=timing)
    table = {}
    for name, decoding in LAT_CASES:
        streams = hf["streams_mid"][LAT_ROWS].float().clone()
        streams[decoding:] = 0.0
        mask = (1 << decoding) - 1
        mlp.set_streams(streams)
        if mlp.row_mask:
            mlp.set_rows(mask)
        label = f"latency {opt} L{LAT_LAYER} {name}"
        run_checked(mlp, label)
        run = lambda: mlp.run()

        def picks(where):
            ids, _, same, n = read_picks(mlp)
            x = mlp.read_root()["x"]
            _, r_ids, _ = L.route_golden(x, w.router_w, w.router_b)
            rows = [r for r in range(L.ROWS) if ids[r, 0] != ROW_IDLE]
            exact = sum(set(ids[r].tolist()) == set(r_ids[r].tolist()) for r in rows)
            union = len({int(e) for r in rows for e in ids[r].tolist()})
            assert same == n, f"{label} {where}: picks identical on {same} of {n} chips"
            assert len(rows) == (decoding if mlp.row_mask else L.ROWS)
            return union, exact, len(rows)

        union, exact, n_rows = picks("first run")
        one = tracing.traced_ms(mesh_device, run, calls=1)["replay_ms"] * 1e3
        eight = tracing.traced_ms(mesh_device, run, calls=8)["replay_ms"] * 1e3
        status = mlp.status()
        assert not status, f"{label} after the traces: words not at rest: {status}"
        assert picks("after the traces") == (union, exact, n_rows)
        table[name] = (eight, one, union)
        logger.info(
            f"HY4_MLPT {label} [{FIDELITY}] stamps={timing}: union of {union} (+ shared) from {n_rows} picking rows "
            f"({exact} with the host router's picks on the device's x), picks identical on every chip: {eight:.1f} us per "
            f"call with 8 calls per trace, {one:.1f} us as a trace of its own"
        )
        if timing:
            s = stages(mlp)
            eo = s["experts_others"]
            logger.info(
                f"HY4_MLPT stages {opt} L{LAT_LAYER} {name} (us, stamped build, last replay): root site {s['site']:.1f}; x on "
                f"the root's hub at {s['x_root']:.1f} (X1' send side {s['x_root'] - s['site']:.1f}); router phase root "
                f"{s['router_root']:.1f} max {s['router_max']:.1f} [MoE hub on the root: x sent {s['moe_hub_root'][0]:.1f}, "
                f"scores in {s['moe_hub_root'][1]:.1f}, released {s['moe_hub_root'][2]:.1f}]; experts root "
                f"{s['experts_root']:.1f}, other chips min {eo[0]:.1f} median {eo[len(eo) // 2]:.1f} max {eo[-1]:.1f}; "
                f"slowest chip {s['slowest'][0]} x-to-partial {s['slowest'][1]:.1f}; root reduce: stage 1 landed "
                f"{s['s1']:.1f}, stage 2 landed {s['s2']:.1f}, F written {s['f']:.1f}; X6 from the last partial to F "
                f"{s['x6']:.1f}; traced {eight:.1f} per call"
            )
    if mlp.row_mask:
        mlp.set_rows((1 << L.ROWS) - 1)
    logger.info(
        f"HY4_MLPT latency {opt} [{FIDELITY}] stamps={timing} summary, us per call (8 calls per trace / own trace; union): "
        + ", ".join(f"{name}: {v[0]:.1f} / {v[1]:.1f}; {v[2]}" for name, v in table.items())
    )


@galaxy
@pytest.mark.parametrize("opt", ["base", "all"])
def test_dump(mesh_device, opt):
    """Mock only: the root chip's program of the root-alone rung as it is built (kernels, their cores, arguments and
    defines, the circular buffers of one core per role, the router cores' constants), for reading."""
    if not is_mock():
        pytest.skip("the mock: a listing")
    from pathlib import Path

    from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN

    g = torch.Generator().manual_seed(1)
    mlp = MlpLayer(mesh_device, chips=[(0, 0)], moe_kwargs=dict(fidelity=FIDELITY, **OPTIONS[opt]))
    site = ((torch.randn(8, 4 * HIDDEN, generator=g) * 0.02), torch.randn(8, generator=g), torch.tensor([0.01, 0.005]))
    small = lambda: L.to_device_stream(mesh_device, torch.zeros(64, 256))
    mlp.set_layer(1, [site], 0, torch.ones(HIDDEN), torch.randn(E, HIDDEN, generator=g) * 0.01, torch.zeros(E), streams=(small(), small()))
    desc, _ = mlp._chip_program((0, 0), post=False)
    op = mlp.op_root
    n = op._noc(op.hub)
    logger.info(
        f"HY4_DUMP {opt} root: hub {(op.hub.x, op.hub.y)} noc {(n.x, n.y)}; finishers {[(c.x, c.y) for c in op.fin]}; router "
        f"{[(c.x, c.y) for c in op.r_cores]} noc {[(op._noc(c).x, op._noc(c).y) for c in op.r_cores]}; site {[(c.x, c.y) for c in mlp.site.cores]}"
    )
    for k in desc.kernels:
        cores = ttnn.corerange_to_cores(k.core_ranges)
        ct = [int(v) for v in k.compile_time_args]
        defs = [d for d in k.defines if d[0] != "ROWS"]
        logger.info(
            f"HY4_DUMP {opt} kernel {Path(str(k.kernel_source)).name}: {len(cores)} cores {(cores[0].x, cores[0].y)}..{(cores[-1].x, cores[-1].y)}; "
            f"ct[{len(ct)}] {ct[:44]}; defines {defs}"
        )
    per = {}
    for cb in desc.cbs:
        for c in ttnn.corerange_to_cores(cb.core_ranges):
            for f in cb.format_descriptors:
                per.setdefault((c.x, c.y), []).append((f.buffer_index, cb.total_size))
    for name, core in (("router", (11, 0)), ("finisher", (4, 0)), ("hub", (5, 9)), ("gate|up", (0, 0)), ("down", (2, 0)), ("site", (5, 0)), ("reduce", (4, 6)), ("sender", (6, 9))):
        logger.info(f"HY4_DUMP {opt} CBs of the {name} core {core}: {sorted(per.get(core, []))}")
    words = op._core_words(mlp.w_gate_up, mlp.w_down)
    gx = op.placement.grid[0]
    logger.info(
        f"HY4_DUMP {opt} sync words of the router cores: {[words[c.y * gx + c.x].tolist() for c in op.r_cores[:3]]}; sync at "
        f"{op.sync.buffer_address():#x}" + (f", row buffer at {op.rowbuf.buffer_address():#x}, mask word at {op.rows.buffer_address():#x}" if opt == "all" else "")
    )
