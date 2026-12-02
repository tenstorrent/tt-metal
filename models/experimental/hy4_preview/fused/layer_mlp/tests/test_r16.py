# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP half at 16 token rows in ONE program (MlpLayer(rows=16); expert layout "tp8g4", arena, expert matmuls at
"p02", the default time options), next to the 8-row program.

    HY4_MOCK=1 pytest <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=20 pytest <this file> -x -k "rung and solo"      (the root alone)
    ... -k "rung and first"                                                             (32 chips)
    pytest <this file> -x -k layers
    pytest <this file> -x -k latency

test_mock      compiles the 32 programs of the 16-row set (and of an 8-row set beside it that shares its small
               tensors), runs fused/moe/audit.py, logs the circular buffers per core kind and the core map.
test_rung      checkpoint layer 1, one step of 16 golden rows, the root alone / all 32 chips: test_mlp_layer's
               check_step (x on every chip, picks against a host router, the reduce against the host model of the
               two-stage sum, F against exact arithmetic on the BFP4 weights and against the golden), then the same
               rows with 9 and with 8 scattered rows decoding (masked_step).
test_layers    checkpoint layers 1 to 5, four steps of 16 rows each.
test_latency   traced replay (20 replays, one synchronize; 8 calls a trace) of the 16-row program on zero expert
               weights with a crafted router replaying given picks, at the unions of CASES and with 9 to 16 rows
               decoding (row mask), and the 8-row program at 8 rows in the same job.
Log lines start with HY4_R16."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN, ROWS16, MlpLayer, is_mock
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_g50 as g50
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_split as ts
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import (
    FIRST_WAIT,
    RUNGS,
    Weights,
    check_step,
    galaxy,
    golden_layer,
    site_params,
)
from models.experimental.hy4_preview.fused.moe import audit
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.tests import l1_dump

SPLIT = "tp8g4"
FIDELITY = "p02"
MASKS = [0x01FF, 0xA55A]  # 9 rows (the smallest pass that needs this program), 8 rows scattered over both blocks


def moe_kwargs():
    kw = dict(fidelity=FIDELITY)
    probes = tuple(filter(None, os.environ.get("HY4_G50_PROBES", "").split(",")))
    if probes:
        kw["probes"] = probes
    kw.update(g50.extra())
    return kw


def build(mesh_device, layer=None, rows=ROWS16, form="launch", role_buffers=None, **kw):
    """The half at ``rows`` rows: checkpoint layer ``layer``, or (None) zero expert weights and the crafted router
    (expert e reads hidden channel e). role_buffers (8 rows): fused/moe's large buffers per role."""
    mlp = MlpLayer(
        mesh_device,
        split=SPLIT,
        arena=True,
        wait_limit=FIRST_WAIT,
        moe_kwargs=dict(moe_kwargs(), **({} if role_buffers is None else {"role_buffers": role_buffers})),
        layer_args=form == "launch",
        rows=rows,
        **kw,
    )
    if "trail" in mlp.op.probes and not is_mock():
        t = mlp.t
        xy = lambda cores: [list(c) for c in cores]
        hub = [mlp.op.hub.x, mlp.op.hub.y]
        for name, op, coord in (("root", mlp.op_root, mlp.topo.root), ("chip", mlp.op, (1, 0))):
            cores = [hub, list(t.sender_core(coord))] + xy(t.reduce_cores(coord))
            l1_dump.leave(
                f"r16_layer_{rows}_{name}",
                op,
                t.grid,
                {"transport words (hub, sender, reduce cores)": [t.words_address, cores]},
            )
    if layer is not None:
        w = Weights(layer)
        mlp.set_layer(layer, [w.site], 0, w.gamma, w.router_w, w.router_b)
        return mlp, w
    streams = (
        tuple(L.to_device_stream(mesh_device, torch.zeros(64, 256)) for _ in range(2))
        if is_mock()
        else ts.zero_streams(mesh_device, SPLIT)
    )
    mlp.set_layer(1, [site_params(1)], 0, torch.ones(HIDDEN), torch.eye(E, HIDDEN), torch.zeros(E), streams=streams)
    return mlp, None


def core_map(mlp, name, coord):
    op = mlp.op_root if name == "root" else mlp.op
    gx, gy = mlp.t.grid
    mark = {}
    put = lambda cores, ch: mark.update({(c.x, c.y) if hasattr(c, "x") else tuple(c): ch for c in cores})
    g, d = mlp._kernel_cores(op, head=mlp.topo.is_head(coord))
    put(g, "g")
    put(op.all_g, "G")
    put(d, "d")
    put(op.all_d, "D")
    put(op.fin, "F")
    put(op.r_cores, "R")
    put([op.hub], "H")
    put([mlp.t.sender_core(coord)], "S")
    if mlp.topo.is_head(coord):
        put(mlp.t.reduce_cores(coord), "+")
    if name == "root":
        put(mlp.site.cores, "s")
        put(mlp.site2_cores, "t")
    rows = " / ".join("".join(mark.get((x, y), ".") for x in range(gx)) for y in range(gy))
    free = [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in mark]
    return rows, free


@galaxy
@pytest.mark.parametrize("form", ["sync", "launch"])
def test_mock(mesh_device, form):
    if not is_mock():
        pytest.skip("the mock's compile and static checks")
    mlp, _ = build(mesh_device, form=form, timing=bool(os.environ.get("HY4_MLP_TIMING")))
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    logger.info(
        f"HY4_R16 mock {form}: L1 tensors of the 16-row half alone {mlp.l1_bytes()} B of {view.total_bytes_per_bank} "
        f"(arena {mlp._arena_bytes}); out_split {mlp.out_split}"
    )
    for post in (False, True) if mlp.out_split else (False,):
        mlp.run(post=post)
    if mlp.out_split:
        mlp.run_post()
    mlp.set_rows(MASKS[0])
    total = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_per_bank
    held = mlp.l1_bytes()
    for name, coord in (("root", (0, 0)), ("head", (1, 0)), ("other", (0, 1)), ("other, shared group", (0, 3))):
        desc, _ = mlp._chip_program(coord, post=mlp.out_split)
        rows = audit.cb_audit(desc)
        op = mlp.op_root if name == "root" else mlp.op
        feeds = sum(
            len(audit.feed_audit(op, U, n_plain, released))
            for U in range(op.max_slots + 1)
            for n_plain in sorted({0, min(U, op.n_plain), U})
            for released in (True, False)
        ) + sum(len(audit.router_feed_audit(op, arrived)) for arrived in (True, False))
        per_core, _ = ts.cb_bytes(desc)
        worst = max(per_core, key=per_core.get)
        g, d = mlp._kernel_cores(op, head=mlp.topo.is_head(coord))
        kinds = {
            "gate|up": g,
            "down": d,
            "finisher": op.fin,
            "router": op.r_cores,
            "hub": [op.hub],
            "sender": [mlp.t.sender_core(coord)],
        }
        if mlp.topo.is_head(coord):
            kinds["reduce"] = mlp.t.reduce_cores(coord)
        if name == "root":
            kinds["site 1"], kinds["site 2"] = mlp.site.cores, mlp.site2_cores
        xy = lambda c: (c.x, c.y) if hasattr(c, "x") else tuple(c)
        sizes = {k: sorted({per_core.get(xy(c), 0) for c in cores}) for k, cores in kinds.items()}
        cores, free = core_map(mlp, name, coord)
        logger.info(
            f"HY4_R16 mock {form} {name} chip: {len(desc.kernels)} kernels, {len(desc.cbs)} CBs; cb_audit {len(rows)} "
            f"rows; {feeds} feed rows fed as consumed; circular buffers per core kind, B: {sizes}; largest "
            f"{per_core[worst]} B on core {worst}; with this object's tensors ({held} B) {per_core[worst] + held} of "
            f"{total} B; down rectangles {op.act_rects}"
        )
        logger.info(
            f"HY4_R16 mock cores {name} chip (rows y = 0.. of x = 0..; G gate|up, g idle gate|up, D down, d idle "
            f"down, F finisher, R router, H hub, S sender, + reduce, s site 1, t site 2): {cores}; free {free}"
        )
    # the 8-row set beside it on the same layout (shared_with), with the large buffers per role: with whole-grid
    # buffers its router core (826,752 B) is 11,904 B over beside these tensors
    before = mlp.l1_bytes()
    mlp8, _ = build(mesh_device, rows=L.ROWS, form=form, shared_with=mlp, role_buffers=True)
    for post in (False, True):
        mlp8.run(post=post)
    sizes = {}
    for name, coord in (("root", (0, 0)), ("head", (1, 0)), ("other", (0, 1))):
        per_core, _ = ts.cb_bytes(mlp8._chip_program(coord, post=True)[0])
        worst = max(per_core, key=per_core.get)
        sizes[name] = (per_core[worst], worst)
    logger.info(
        f"HY4_R16 mock {form}: the 8-row set beside the 16-row one (shared_with, role_buffers): L1 tensors {before} "
        f"-> {mlp.l1_bytes()} B; its largest circular buffer set per chip kind {sizes}; with the tensors "
        f"{max(v[0] for v in sizes.values()) + mlp.l1_bytes()} of {total} B"
    )


def step(mlp, w, hf, rows, label, masks=()):
    """One step of the 16-row program on golden rows, checked; with the split output also the post-mix of its F
    (each site's own, as the next program's leading pass does it)."""
    mlp.set_rows((1 << mlp.rows) - 1)
    mlp.set_streams(hf["streams_mid"][rows].float())
    g50.run_checked(mlp, label)
    for mask in masks:  # (a masked step is compared with the step before it, which has every row decoding)
        g50.masked_step(mlp, mask, label)
        g50.run_checked(mlp, label + " again with every row")
    if mlp.out_split:
        mlp.run_post()
        ttnn.synchronize_device(mlp.mesh)
    return check_step(mlp, w, hf, rows, label, post=mlp.out_split, full=mlp.topo.whole_mesh)


@galaxy
@pytest.mark.parametrize("rung", ["solo", "first"])
def test_rung(mesh_device, rung):
    if is_mock():
        pytest.skip("needs the board")
    layer = 1
    hf = golden_layer(layer)
    mlp, w = build(mesh_device, layer, chips=RUNGS[rung])
    step(mlp, w, hf, slice(0, 16), f"r16 {rung} L{layer} rows 0..15", MASKS)


@galaxy
@pytest.mark.parametrize("layer", range(1, 6), ids=lambda layer: f"layer{layer}")
def test_layers(mesh_device, layer):
    if is_mock():
        pytest.skip("needs the board")
    hf = golden_layer(layer)
    mlp, w = build(mesh_device, layer)
    results = []
    for start in (0, 32, 64, 96):
        rows = slice(start, start + 16)
        results.append(step(mlp, w, hf, rows, f"r16 L{layer} rows {start}..{start + 15}", MASKS if start == 32 else ()))
    a, b = "reference on the device's picks", "exact arithmetic on the BFP4 weights"
    logger.info(
        f"HY4_R16 summary L{layer}: unions {[r['union'] for r in results]}; rows with the host router's picks "
        f"{[r['picks']['rows_exact'] for r in results]} of 16 (worst pick below the cut "
        f"{max(r['picks']['below'] for r in results):.1e}, smallest margin "
        f"{min(r['picks']['margin'] for r in results):.1e}); F vs reference pcc "
        f"{[round(r[a][0], 4) for r in results]} gain {[round(r[a][1], 4) for r in results]}; F vs exact arithmetic on "
        f"BFP4 pcc {[round(r[b][0], 5) for r in results]} gain {[round(r[b][1], 4) for r in results]}"
    )


@galaxy
def test_shared(mesh_device):
    """The two program sets of a layer on one layout, in turn (what the serving loop does from pass to pass): the
    16-row set, and the 8-row set built on it (shared_with: its arena at its offsets, its site, its hub's small
    tensors, the chips' hand-over words and row buffers; the large buffers per role). Each step checked as in
    test_rung; nothing is written by the host between two steps but the streams and the mask word."""
    if is_mock():
        pytest.skip("needs the board")
    layer = 1
    hf = golden_layer(layer)
    mlp16, w = build(mesh_device, layer)
    mlp8, _ = build(mesh_device, layer, rows=L.ROWS, shared_with=mlp16, role_buffers=True)
    for turn, (start16, start8) in enumerate(((0, 16), (32, 48))):
        step(mlp16, w, hf, slice(start16, start16 + 16), f"shared turn {turn}: 16 rows {start16}..", MASKS[:1])
        rows = slice(start8, start8 + 8)
        mlp8.set_rows((1 << L.ROWS) - 1)
        mlp8.set_streams(hf["streams_mid"][rows].float())
        g50.run_checked(mlp8, f"shared turn {turn}: 8 rows {start8}..")
        mlp8.run_post()
        ttnn.synchronize_device(mesh_device)
        check_step(mlp8, w, hf, rows, f"shared turn {turn}: 8 rows {start8}..{start8 + 7}")


# ---------------------------------------------------------------------------------------------------------------
# latency against rows and union, on recorded picks laid out as verify blocks


def block_cases(samples=20000, seed=0):
    """{layout: (picks [rows][8], users, block, union, group counts, text)} for the block layouts of a 16-row pass
    (goal50/mtp/ACCEPTANCE.md section 4: 8 users x 2 rows read about 82 experts a layer, 4 users x 4 rows about 77):
    every user is a random position of one of the recorded texts and its block the next ``block`` positions, all at
    one random MoE layer; of ``samples`` such passes the one with the median union and, among those, the median
    busiest group. Rows are user-major (user 0's block first), so the first n rows are whole blocks. Kept in the dump
    directory (test_block_cases makes it on the host before a board job)."""
    cache = ts.DUMP / f"block_cases_{samples}_{seed}.pt"
    if cache.is_file():
        return torch.load(cache)
    if not ts.PICKS.is_file():
        pytest.skip(f"no recorded router picks at {ts.PICKS}")
    import random

    d = torch.load(ts.PICKS)
    names = list(d)
    P = {k: d[k]["picks"].long() for k in names}
    out = {}
    for layout, users, block in (("8x2", 8, 2), ("4x4", 4, 4)):
        rng = random.Random(seed)
        found = []
        for _ in range(samples):
            # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
            # bearer:disable python_lang_weak_random
            layer = rng.randrange(P[names[0]].shape[1])
            where = []
            while len(where) < users:
                # bearer:disable python_lang_weak_random
                text = names[rng.randrange(len(names))]
                # bearer:disable python_lang_weak_random
                start = rng.randrange(32, P[text].shape[0] - block)
                if all(t != text or abs(start - s0) >= 64 for t, s0 in where):
                    where.append((text, start))
            picks = [P[t][s0 + i, layer].tolist() for t, s0 in where for i in range(block)]
            found.append((len({e for row in picks for e in row}), max(ts.group_counts(picks)), picks, layer))
        unions = sorted(f[0] for f in found)
        union = unions[len(unions) // 2]
        same = [f for f in found if f[0] == union]
        busiest = sorted(f[1] for f in same)
        pick = next(f for f in same if f[1] == busiest[len(busiest) // 2])
        text = (
            f"{users} users x {block} rows: union median {union} of {samples} samples (mean "
            f"{sum(unions) / len(unions):.1f}, 10 % .. 90 % {unions[len(unions) // 10]} .. "
            f"{unions[9 * len(unions) // 10]}); busiest group of the {len(same)} with that union {busiest[0]} .. "
            f"{busiest[-1]}, median {busiest[len(busiest) // 2]}; MoE layer index {pick[3]}"
        )
        out[layout] = (pick[2], users, block, union, ts.group_counts(pick[2]), text)
    ts.DUMP.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def test_block_cases():
    """Host only: the search for the block layouts' cases, kept for the board job."""
    for layout, (picks, users, block, union, groups, text) in block_cases().items():
        logger.info(f"HY4_R16 case {layout}: {text}; groups {groups}")
        for n in (8, 9, 10, 12, 16):
            rows = picks[:n]
            logger.info(
                f"HY4_R16 case {layout}, first {n} rows: union {len({e for r in rows for e in r})} groups "
                f"{ts.group_counts(rows)}"
            )


def crafted_streams(picks, rows, seed=0):
    """streams [rows, 4, 6144] that make the crafted router (expert e reads hidden channel e) pick ``picks``; the
    rows beyond them zero (test_split.crafted_streams for any row count)."""
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(rows, HIDDEN, generator=g)
    s[:, :E] = -4.0
    for r, ids in enumerate(picks):
        assert len(set(ids)) == 8
        s[r, list(ids)] = 4.0
    s[len(picks) :] = 0.0
    return s[:, None, :].repeat(1, 4, 1).contiguous()


def latency_cases(prog):
    """[(name, picks of the decoding rows)] of a program: the 16-row program at the block layouts with 16 / 12 / 10 /
    9 / 8 rows decoding; an 8-row program at the half's case of record (the recorded union of 48) and at the first 8
    rows of the 8 x 2 layout (4 users x 2 rows: what the 16-row program runs with 8 rows decoding)."""
    blocks = block_cases()
    a, b = blocks["8x2"][0], blocks["4x4"][0]
    name = lambda label, rows: (
        f"{label}: {len(rows)} rows, union {len({e for r in rows for e in r})} groups {ts.group_counts(rows)}",
        rows,
    )
    if prog == "r16":
        return [
            name("8 users x 2", a),
            name("4 users x 4", b),
            name("6 users x 2", a[:12]),
            name("3 users x 4", b[:12]),
            name("5 users x 2", a[:10]),
            name("4 users x 2 + 1 row", a[:9]),
            name("4 users x 2", a[:8]),
        ]
    record = ts.recorded_cases()[g50.UNION][0]
    return [name("8 users x 1 (the case of record)", record), name("4 users x 2", a[:8])]


PROGRAMS = {"r16": dict(rows=ROWS16), "r8": dict(rows=L.ROWS), "r8role": dict(rows=L.ROWS, role_buffers=True)}


@galaxy
@pytest.mark.parametrize("timing", [False, True], ids=["plain", "stamps"])
@pytest.mark.parametrize("prog", list(PROGRAMS))
def test_latency(mesh_device, prog, timing):
    if is_mock():
        pytest.skip("needs the board")
    mlp, _ = build(mesh_device, timing=timing, **PROGRAMS[prog])
    rows = mlp.rows
    posts = [False, True] if rows == L.ROWS or mlp.out_split else [False]
    table = {}
    for name, picks in latency_cases(prog):
        n = len(picks)
        mlp.set_streams(crafted_streams(picks, rows))
        if rows == L.ROWS or mlp.out_split:
            mlp.set_f(torch.zeros(rows, HIDDEN))
        mlp.set_rows((1 << n) - 1)
        for post in posts:
            label = f"latency {prog} {name}" + (" (with the leading post-mix)" if post else "")
            g50.run_checked(mlp, label, post=post)
            ids, _, same, chips = g50.read_picks(mlp)
            got = [sorted(ids[r].tolist()) for r in range(rows)]
            want = [sorted(r) for r in picks] + [[g50.ROW_IDLE] * 8] * (rows - n)
            assert same == chips and got == want, f"{label}: picks identical on {same}/{chips} chips: {got}"
            run = lambda: mlp.run(post=post)
            eight = tracing.traced_ms(mesh_device, run, calls=8)["replay_ms"] * 1e3
            status = mlp.status()
            assert not status, f"{label} after the traces: words not at rest: {status}"
            table[name + (" + post" if post else "")] = eight
            logger.info(f"HY4_R16 {label} stamps={timing}: {eight:.1f} us per call (8 calls per trace)")
            if timing:
                s = g50.lat.stages(mlp)
                eo = s["experts_others"]
                grid = [[s["by_chip"][(r, c)] for c in range(4)] for r in range(8)]
                cols = [sorted(grid[r][c] for r in range(8)) for c in range(4)]
                logger.info(
                    f"HY4_R16 stages {prog} {name} post={post} (us, last replay): root site {s['site']:.1f}; x on the "
                    f"root's hub at {s['x_root']:.1f} (X1' send side {s['x_root'] - s['site']:.1f}); router phase "
                    f"root {s['router_root']:.1f} max {s['router_max']:.1f} [MoE hub on the root: x sent "
                    f"{s['moe_hub_root'][0]:.1f}, scores in {s['moe_hub_root'][1]:.1f}, released "
                    f"{s['moe_hub_root'][2]:.1f}]; experts root {s['experts_root']:.1f}, other chips min {eo[0]:.1f} "
                    f"median {eo[len(eo) // 2]:.1f} max {eo[-1]:.1f}; hand-on max {s['feed_max']:.1f}; slowest chip "
                    f"{s['slowest'][0]} x-to-partial {s['slowest'][1]:.1f}; root reduce: stage 1 landed "
                    f"{s['s1']:.1f}, stage 2 landed {s['s2']:.1f}, F written {s['f']:.1f}; X6 from the last partial "
                    f"to F {s['x6']:.1f}; x-to-partial by group (min / median / max of its 8 chips): "
                    + "; ".join(f"g{c} {v[0]:.0f} / {v[4]:.0f} / {v[-1]:.0f}" for c, v in enumerate(cols))
                )
    mlp.set_rows((1 << rows) - 1)
    logger.info(
        f"HY4_R16 latency summary {prog} [{FIDELITY}] stamps={timing}, us per call (8 calls per trace): "
        + "; ".join(f"{name}: {v:.1f}" for name, v in table.items())
    )


@galaxy
@pytest.mark.parametrize("delay", [8, 16, 24, 32], ids=lambda d: f"d{d}")
def test_root_delay(mesh_device, delay):
    """16 rows: the root's router cores start their prefetch ``delay`` us after the launch
    (MlpLayer(root_prefetch_delay_us)); the root's two sites fetch their fn pages from DRAM at the launch. Stamped
    build, 16 rows of 8 users x 2: the root's site, its router phase, the half."""
    if is_mock():
        pytest.skip("needs the board")
    mlp, _ = build(mesh_device, timing=True, root_prefetch_delay_us=delay)
    name, picks = latency_cases("r16")[0]
    mlp.set_streams(crafted_streams(picks, mlp.rows))
    mlp.set_f(torch.zeros(mlp.rows, HIDDEN))
    mlp.set_rows((1 << len(picks)) - 1)
    g50.run_checked(mlp, f"root delay {delay}")
    eight = tracing.traced_ms(mesh_device, lambda: mlp.run(post=True), calls=8)["replay_ms"] * 1e3
    s = g50.lat.stages(mlp)
    logger.info(
        f"HY4_R16 root delay {delay} us, {name}: {eight:.1f} us per call (stamped build); root site {s['site']:.1f}, "
        f"x on the root's hub at {s['x_root']:.1f}, router phase root {s['router_root']:.1f} max "
        f"{s['router_max']:.1f}, slowest chip x-to-partial {s['slowest'][1]:.1f}, F written {s['f']:.1f}"
    )


@galaxy
def test_dump(mesh_device):
    """After a launch that did not end (the same job, no -x): what it left in L1 (moe/tests/l1_dump.py)."""
    l1_dump.run_dump(mesh_device)
