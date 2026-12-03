# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP half in the form the model runs it (expert layout "tp8g4", arena, expert matmuls at "p02") with the time
options of fused/moe and fused/layer_common, each next to the half as it was, in one job.

    HY4_MOCK=1 pytest <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "rung and <opt> and solo"     (root alone)
    ... -k "rung and <opt> and first"                                                             (32 chips)
    pytest <this file> -x -k "layers and <opt>"
    pytest <this file> -x -k "latency and (base or <opt>)"
    pytest <this file> -x -k "chips and (base or <opt>)"

OPTIONS (MlpLayer(moe_kwargs=...), fused/moe/program.py): "base" nothing; "mask" row_mask; "relay" the hub as the
only multicaster of activation tiles; "rows" the router's matmul through hifi_mm, its weights buffered before x, the
top 8 of row r on router core r; "router" the same with both data-movement RISCs of a router core cutting (cut2);
"all" mask + relay + rows; "fast" relay + router; "full" mask + relay + router. HY4_G50_EXTRA="k=v,..." adds keyword
arguments to every set (integers, True / False or strings).

test_mock      compiles the 32 programs of an option set and runs the static audits of fused/moe/audit.py.
test_rung      checkpoint layer 1, one step of golden rows, the root alone / all 32 chips: test_mlp_layer's
               check_step; with a row mask then the same rows with only MASK decoding.
test_layers    checkpoint layers 1 to 5, four steps each: check_step.
test_latency   traced replay (20 replays, one synchronize; 8 calls per trace and a trace of its own) of the half in
               the form a layer runs (leading post + pre), zero expert weights, a crafted router replaying RECORDED
               picks: the union of 48 with groups [14, 11, 15, 8] of test_split.py, then the same with 1 and 4 idle
               rows (zero streams; with a row mask also masked out). With stamps: the stages.
test_chips     the stamped build, SINGLES blocking replays of one trace read back after each, then BURSTS rounds of
               20: per chip the router phase and the expert phase; which chip is the slowest, and whether it is the
               same chips (their group's union, placement) or another one every replay.
Log lines start with HY4_G50."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_mlp.program import E, HIDDEN, MlpLayer, is_mock
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_mlp_latency as lat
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
from models.experimental.hy4_preview.fused.moe.program import ROW_IDLE
from models.experimental.hy4_preview.fused.moe.tests import l1_dump
from models.experimental.hy4_preview.tests.common import pcc

SPLIT = os.environ.get("HY4_G50_SPLIT", "tp8g4")  # ("tp32": the same half with 1/32 of every expert on every chip)
FIDELITY = "p02"
# (every set names every switch: MlpLayer's own defaults are the "full" set since 2026-11-26)
_OFF = dict(
    row_mask=False,
    fin_count="atomic",
    router_mm="matmul",
    router_prefetch=0,
    router_rows=False,
    router_cut2=False,
    fin_scale_early=False,
    hub_go="atomic",
    router_scan=False,
)
_ROWS = dict(_OFF, router_mm="hifi4_plain", router_prefetch=144, router_rows=True)
OPTIONS = {
    "base": dict(_OFF),
    "mask": dict(_OFF, row_mask=True),
    "relay": dict(_OFF, fin_count="relay"),
    "rows": dict(_ROWS),
    "router": dict(_ROWS, router_cut2=True),
    "all": dict(_ROWS, row_mask=True, fin_count="relay"),
    "fast": dict(_ROWS, router_cut2=True, fin_count="relay"),
    "full": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True),
    "scale": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, fin_scale_early=True),
    "hubgo": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, hub_go="write"),
    "both": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, fin_scale_early=True, hub_go="write"),
    "scan": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, router_scan=True),
    "p128": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, router_prefetch=128),
    "three": dict(
        _ROWS,
        router_cut2=True,
        fin_count="relay",
        row_mask=True,
        fin_scale_early=True,
        hub_go="write",
        router_scan=True,
        router_prefetch=128,
    ),
    "default": {},  # MlpLayer's own defaults (layer_mlp/program.py moe_defaults, the environment)
    # goal50/mlp2: the defaults with the shared expert's plain slot streamed and computed before the release
    "early": dict(plain_early=True),
    # ... and with guessed experts as every chip's first slots (4 / 6 early slots a chip; HY4_MLP2_PRE_TABLE)
    "pre4": dict(pre_slots=4),
    "pre6": dict(pre_slots=6),
}
MASK = 0x5A
UNION = 48
SINGLES = int(os.environ.get("HY4_G50_SINGLES", "20"))
BURSTS = int(os.environ.get("HY4_G50_BURSTS", "6"))


def extra():
    out = {}
    for item in filter(None, os.environ.get("HY4_G50_EXTRA", "").split(",")):
        k, v = item.split("=")
        out[k] = {"True": True, "False": False}.get(v, int(v) if v.lstrip("-").isdigit() else v)
    return out


def moe_kwargs(opt):
    kw = dict(fidelity=FIDELITY, **OPTIONS[opt])
    probes = tuple(filter(None, os.environ.get("HY4_G50_PROBES", "").split(",")))
    if probes:
        kw["probes"] = probes
    kw.update(extra())
    return kw


def build(mesh_device, opt, layer=None, form="sync", **kw):
    """The half with an option set: checkpoint layer ``layer``, or (None) zero expert weights and the crafted router
    (expert e reads hidden channel e)."""
    mlp = MlpLayer(
        mesh_device,
        split=SPLIT,
        arena=True,
        wait_limit=FIRST_WAIT,
        moe_kwargs=moe_kwargs(opt),
        layer_args=form == "launch",
        **kw,
    )
    if "trail" in mlp.op.probes and not is_mock():
        # what a dump of L1 after a launch that did not end needs (moe/tests/l1_dump.py): the root's and the other
        # chips' instance, and the transport's words on the cores that wait on them
        t = mlp.t
        xy = lambda cores: [list(c) for c in cores]
        hub = [mlp.op.hub.x, mlp.op.hub.y]
        for name, op, coord in (("root", mlp.op_root, mlp.topo.root), ("chip", mlp.op, (1, 0))):
            cores = [hub, list(t.sender_core(coord))] + xy(t.reduce_cores(coord))
            l1_dump.leave(
                f"layer_{opt}_{name}",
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


def run_checked(mlp, label, post=False):
    ttnn.synchronize_device(mlp.mesh)
    mlp.run(post=post)
    ttnn.synchronize_device(mlp.mesh)
    status = mlp.status()
    logger.info(f"HY4_G50 {label}: status after the program: {status or 'all at rest'}")
    assert not status, f"{label}: words not at rest: {status}"


def read_picks(mlp):
    """(ids [8, 8], weights [8, 8], chips with the root's picks, chips) after a run."""
    chips = {c: mlp.read_chip(c) for c in mlp.topo.chips}
    first = chips[mlp.topo.root]
    same = sum(
        torch.equal(v["ids"], first["ids"]) and torch.equal(v["weights"], first["weights"]) for v in chips.values()
    )
    return first["ids"].long(), first["weights"], same, len(chips)


def masked_step(mlp, mask, label):
    """After a step with every row decoding (its picks and F still on the device): the same input with only ``mask``
    decoding: the decoding rows' picks and F rows as before, the masked rows' picks ROW_IDLE and their F rows zero."""
    ids0, w0, _, _ = read_picks(mlp)
    f0 = mlp.read_root()["f"]
    n_rows = getattr(mlp, "rows", L.ROWS)  # (8, or 16: MlpLayer(rows=16))
    mlp.set_rows(mask)
    run_checked(mlp, f"{label} mask {mask:#04x}")
    ids, w, same, n = read_picks(mlp)
    f = mlp.read_root()["f"]
    active = [r for r in range(n_rows) if (mask >> r) & 1]
    idle = [r for r in range(n_rows) if not (mask >> r) & 1]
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
        f"HY4_G50 {label} mask {mask:#04x}: picks identical on {same}/{n} chips; {len(active)} decoding rows with the "
        f"picks and weights of the step with every row decoding, union of {union} (was "
        f"{len(set(ids0.flatten().tolist()))}); their F rows against that step max_abs={diff:.3e} (rms "
        f"{f0[active].pow(2).mean().sqrt().item():.3e}); masked rows of F max_abs={idle_max:.1e}"
    )
    if idle_max != 0.0:
        failed.append(f"a masked row of F is not zero ({idle_max})")
    if active and pcc(f0[active], f[active]) < 0.99999:
        failed.append("the decoding rows of F moved")
    mlp.set_rows((1 << n_rows) - 1)
    assert not failed, f"{label} mask {mask:#04x}: " + "; ".join(failed)


@galaxy
def test_link2_layout(mesh_device):
    """HY4_MLP_LINK2 (MlpLayer.link2), the mock: where the collective's sender runs on a chip. 1: every chip but the
    root also on SENDER2 (X6 over the fabric's two links); 2: the root also on X_SENDER2 (X1'), where no MoE kernel
    runs then, and every hub waits for two counts of x."""
    from models.experimental.hy4_preview.fused.layer_mlp import program as M

    if not is_mock():
        pytest.skip("the mock: the descriptors")
    mlp, _ = build(mesh_device, "full")
    if not mlp.link2:
        pytest.skip("HY4_MLP_LINK2=1 | 2")
    cores_of = lambda k: {(c.x, c.y) for c in ttnn.corerange_to_cores(k.core_ranges)}
    for coord in mlp.topo.chips:
        desc, _ = mlp._chip_program(coord, post=True)
        senders = sorted(
            c for k in desc.kernels if str(k.kernel_source).endswith("collective_sender.cpp") for c in cores_of(k)
        )
        root = coord == mlp.topo.root
        want = [M.SENDER] + ([M.X_SENDER2] if root and mlp.link2 >= 2 else []) + ([] if root else [M.SENDER2])
        assert senders == sorted(want), (coord, senders)
        for core in set(want) - {M.SENDER}:
            others = [str(k.kernel_source).split("/")[-1] for k in desc.kernels if core in cores_of(k)]
            assert others == ["collective_sender.cpp"], (coord, core, others)
        hub = desc.kernels[0]
        parts = dict(hub.defines).get("HY4L_X_PARTS", "1")
        assert parts == ("2" if mlp.link2 >= 2 else "1"), (coord, parts)
    logger.info(
        f"HY4_G50 link2 = {mlp.link2}: the second senders of {len(mlp.topo.chips)} programs as said; split {mlp.t.split} of {mlp.t.parts} parts"
    )


@galaxy
@pytest.mark.parametrize("form", ["sync", "launch"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_mock(mesh_device, opt, form):
    if not is_mock():
        pytest.skip("the mock's compile and static checks")
    mlp, _ = build(mesh_device, opt, form=form, timing=bool(os.environ.get("HY4_MLP_TIMING")))
    for post in (False, True):
        mlp.run(post=post)
    if mlp.row_mask:
        mlp.set_rows(MASK)
    total = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1).total_bytes_per_bank
    for name, coord in (("root", (0, 0)), ("head", (1, 0)), ("other", (0, 1)), ("other, shared group", (0, 3))):
        desc, _ = mlp._chip_program(coord, post=True)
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
        logger.info(
            f"HY4_G50 mock {opt} {form} {name} chip: {len(desc.kernels)} kernels, {len(desc.cbs)} CBs; cb_audit "
            f"{len(rows)} (core, buffer) rows, one producer and one consumer each; {feeds} feed rows fed as consumed; "
            f"largest CB set {per_core[worst]} B on core {worst}; with the tensors {per_core[worst] + mlp.l1_bytes()} "
            f"of {total} B"
        )


@galaxy
@pytest.mark.parametrize("rung", ["solo", "first"])
@pytest.mark.parametrize("form", ["sync", "launch"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_rung(mesh_device, opt, form, rung):
    if is_mock():
        pytest.skip("needs the board")
    layer = 1
    hf = golden_layer(layer)
    mlp, w = build(mesh_device, opt, layer, form, chips=RUNGS[rung])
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
    if is_mock():
        pytest.skip("needs the board")
    hf = golden_layer(layer)
    mlp, w = build(mesh_device, opt, layer)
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
        f"HY4_G50 summary {opt} L{layer}: unions {[r['union'] for r in results]}; rows with the host router's picks "
        f"{[r['picks']['rows_exact'] for r in results]} of 8 (worst pick below the cut "
        f"{max(r['picks']['below'] for r in results):.1e}, smallest margin "
        f"{min(r['picks']['margin'] for r in results):.1e}, device scores within "
        f"{max(r['picks']['score_err'] for r in results):.1e}); F vs reference pcc "
        f"{[round(r[a][0], 4) for r in results]} gain {[round(r[a][1], 4) for r in results]}; F vs exact arithmetic on "
        f"BFP4 pcc {[round(r[b][0], 5) for r in results]} gain {[round(r[b][1], 4) for r in results]}; streams update "
        f"pcc {[round(r['streams'][1], 4) for r in results]} gain {[round(r['streams'][2], 4) for r in results]}"
    )


# ---------------------------------------------------------------------------------------------------------------
# latency and per-chip stamps on recorded picks


def cases():
    """[(name, picks [8][8] of the decoding rows, decoding rows)]: the recorded union of 48, then the same rows with
    the last 1 and the last 4 idle (zero streams: without a mask an idle row picks the 8 lowest ids, bias zero)."""
    picks, groups, _, _ = ts.recorded_cases()[UNION]
    out = []
    for decoding in (8, 7, 4):
        rows = picks[:decoding]
        name = f"{decoding} rows" + (f" + {8 - decoding} idle" if decoding < 8 else "")
        out.append(
            (f"{name}, union {len({e for r in rows for e in r})} groups {ts.group_counts(rows)}", rows, decoding)
        )
    return out


def idle_streams(rows):
    """crafted streams for the decoding rows' picks; the other rows zero."""
    full = [list(r) for r in rows] + [list(range(8))] * (L.ROWS - len(rows))
    s = ts.crafted_streams(full)
    s[len(rows) :] = 0.0
    return s


def us(ticks):
    return (int(ticks) & 0xFFFFFFFF) * lat.CYCLE_NS / 1e3


def sample(mlp):
    """Per chip: the hub's stamps (us from the hub's start) and the MoE piece's per-core (first hand-over, end)
    after the release, by role."""
    topo, t = mlp.topo, mlp.t
    words = t.read_words()
    hub = (mlp.op.hub.x, mlp.op.hub.y)
    status = ttnn.get_device_tensors(mlp.op.status)
    steps = "router_stamps" in mlp.op.probes and mlp.op.router_rows
    sync = {False: ttnn.get_device_tensors(mlp.op.sync), True: ttnn.get_device_tensors(mlp.op_root.sync)}
    gx = mlp.t.grid[0]
    out = {}
    for coord in topo.chips:
        w = t.core_words(words[coord], hub)
        st = [int(v) for v in w[tp.W_STAMP : tp.W_STAMP + 4]] + [int(w[15])]
        op = mlp.op_root if coord == topo.root else mlp.op
        sw = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(status[topo.chip(coord)]).flatten().tolist()]

        def core(c):
            n = op._noc(c)
            i = 16 + 2 * ((n.y - 2) * 16 + n.x)
            return (us(sw[i]), us(sw[i + 1]))

        end = lambda cores: max((core(c)[1] for c in cores), default=0.0)
        out[coord] = {
            "x": us(st[1] - st[0]),
            "router": us(st[2] - st[1]),
            "experts": us(st[3] - st[2]),
            "feed": us(st[4] - st[3]),
            "moe_hub": [us(v) for v in sw[8:11]],
            "gate_up": max(end(op.g_cores[b]) for b in op.banks),
            "finish": end(op.fin),
            "down": max(end(op.d_cores[b]) for b in op.banks),
            "router_cores": [core(c) for c in op.r_cores],
        }
        if steps:  # per router core: us after x to (the bias in hand, lists cut and sent, the others' lists in, sent)
            w = ttnn.to_torch(sync[coord == topo.root][topo.chip(coord)]).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
            out[coord]["router_steps"] = [[us(v) for v in w[c.y * gx + c.x, 12:16]] for c in op.r_cores]
    return out


def analyse(samples, root, label):
    """The per-chip table (by group = mesh column) and what the slowest chip of a sample is: the busiest group's
    median chip, or a chip late on its own."""
    chips = sorted(samples[0])
    n = len(samples)
    ex = torch.tensor([[s[c]["experts"] for c in chips] for s in samples])
    ro = torch.tensor([[s[c]["router"] for c in chips] for s in samples])
    tot = ex + ro
    med = ex.median(dim=0).values
    slowest = tot.argmax(dim=1)
    counts = torch.bincount(slowest, minlength=len(chips)).tolist()
    lines = []
    for g in range(4):
        idx = [i for i, c in enumerate(chips) if c[1] == g]
        gm = med[idx].median().item()
        own = ", ".join(
            f"{chips[i]} {med[i]:.1f} [{ex[:, i].min():.1f}..{ex[:, i].max():.1f}] x{counts[i]}" for i in idx
        )
        lines.append(f"g{g}: median of its chips {gm:.1f}, slowest in {sum(counts[i] for i in idx)} of {n}: {own}")
    logger.info(
        f"HY4_G50 {label}: expert phase per chip over {n} samples (us; chip median [min..max] x times slowest "
        f"x-to-partial): " + " | ".join(lines)
    )
    # each sample: the slowest chip's x-to-partial against the median chip of the mesh and of its own group
    grp = lambda i: [j for j, c in enumerate(chips) if c[1] == chips[i][1]]
    worst = tot.max(dim=1).values
    mesh_med = tot.median(dim=1).values
    own_grp = torch.tensor([tot[k, grp(slowest[k])].median().item() for k in range(n)])
    busiest_grp = torch.tensor(
        [max(tot[k, [j for j, c in enumerate(chips) if c[1] == g]].median().item() for g in range(4)) for k in range(n)]
    )
    out = dict(
        router=(ro.min().item(), ro.median().item(), ro.max().item()),
        experts_median=ex.median().item(),
        worst=worst.mean().item(),
        over_mesh_median=(worst - mesh_med).mean().item(),
        over_busiest_group=(worst - busiest_grp).mean().item(),
        over_own_group=(worst - own_grp).mean().item(),
        distinct=sum(1 for v in counts if v),
    )
    logger.info(
        f"HY4_G50 {label} summary: {n} samples x {len(chips)} chips; router phase min {out['router'][0]:.1f} median "
        f"{out['router'][1]:.1f} max {out['router'][2]:.1f}; expert phase median chip {out['experts_median']:.1f}; "
        f"x-to-partial of the slowest chip of a sample mean {out['worst']:.1f} (min {worst.min():.1f} max "
        f"{worst.max():.1f}): {out['over_mesh_median']:.1f} over the sample's median chip, "
        f"{out['over_busiest_group']:.1f} over the median chip of the busiest group, {out['over_own_group']:.1f} over "
        f"the median chip of its own group; the slowest chip was {out['distinct']} different chips "
        f"({max(counts)} times the most frequent one); stages of the slowest chip of each sample after the release "
        f"(gate|up end, finishers end, down end, experts): "
        + " | ".join(
            f"{chips[slowest[k]]} {s[chips[slowest[k]]]['gate_up']:.0f} {s[chips[slowest[k]]]['finish']:.0f} "
            f"{s[chips[slowest[k]]]['down']:.0f} {s[chips[slowest[k]]]['experts']:.0f}"
            for k, s in enumerate(samples[:12])
        )
    )
    rc = [v for s in samples for c in chips for v in s[c]["router_cores"]]
    if any(v[1] for v in rc):
        t1, t2 = torch.tensor([v[0] for v in rc]), torch.tensor([v[1] for v in rc])
        logger.info(
            f"HY4_G50 {label} router cores (us after x on the core): score tile median {t1.median():.1f} max "
            f"{t1.max():.1f}; end median {t2.median():.1f} max {t2.max():.1f}"
        )
    if "router_steps" in samples[0][chips[0]]:
        st = torch.tensor([core for s in samples for c in chips for core in s[c]["router_steps"]])
        logger.info(
            f"HY4_G50 {label} router cores' steps (us after x on the core; median / max over cores, chips and "
            f"samples): the tile and the bias in hand {st[:, 0].median():.1f} / {st[:, 0].max():.1f}; lists cut and sent "
            f"{st[:, 1].median():.1f} / {st[:, 1].max():.1f}; the other columns' lists in {st[:, 2].median():.1f} / "
            f"{st[:, 2].max():.1f}; the row's result sent {st[:, 3].median():.1f} / {st[:, 3].max():.1f}"
        )
    return out


def set_case(mlp, rows, decoding):
    mlp.set_streams(idle_streams(rows))
    mlp.set_f(torch.zeros(L.ROWS, HIDDEN))
    if mlp.row_mask:
        mlp.set_rows((1 << decoding) - 1)
    ttnn.synchronize_device(mlp.mesh)


def check_picks(mlp, rows, decoding, label):
    ids, _, same, n = read_picks(mlp)
    assert same == n, f"{label}: picks identical on {same} of {n} chips"
    got = [sorted(ids[r].tolist()) for r in range(L.ROWS)]
    want = [sorted(r) for r in rows] + [[ROW_IDLE] * 8 if mlp.row_mask else list(range(8))] * (L.ROWS - decoding)
    assert got == want, f"{label}: picks {got}"


@galaxy
@pytest.mark.parametrize("timing", [False, True], ids=["plain", "stamps"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_latency(mesh_device, opt, timing):
    if is_mock():
        pytest.skip("needs the board")
    mlp, _ = build(mesh_device, opt, timing=timing)
    table = {}
    for name, rows, decoding in cases():
        label = f"latency {SPLIT} {opt} {name}"
        set_case(mlp, rows, decoding)
        run_checked(mlp, label, post=True)
        check_picks(mlp, rows, decoding, label)
        run = lambda: mlp.run(post=True)
        one = tracing.traced_ms(mesh_device, run, calls=1)["replay_ms"] * 1e3
        eight = tracing.traced_ms(mesh_device, run, calls=8)["replay_ms"] * 1e3
        status = mlp.status()
        assert not status, f"{label} after the traces: words not at rest: {status}"
        check_picks(mlp, rows, decoding, label + " after the traces")
        table[name] = (eight, one)
        logger.info(
            f"HY4_G50 {label} [{FIDELITY}] stamps={timing}: {eight:.1f} us per call with 8 calls per trace, {one:.1f} "
            f"us as a trace of its own"
        )
        if timing:
            s = lat.stages(mlp)
            eo = s["experts_others"]
            grid = [[s["by_chip"][(r, c)] for c in range(4)] for r in range(8)]
            cols = [sorted(grid[r][c] for r in range(8)) for c in range(4)]
            logger.info(
                f"HY4_G50 stages {SPLIT} {opt} {name} (us, last replay): root site {s['site']:.1f}; x on the root's "
                f"hub at {s['x_root']:.1f} (X1' send side {s['x_root'] - s['site']:.1f}); router phase root "
                f"{s['router_root']:.1f} max {s['router_max']:.1f} [MoE hub on the root: x sent "
                f"{s['moe_hub_root'][0]:.1f}, scores in {s['moe_hub_root'][1]:.1f}, released "
                f"{s['moe_hub_root'][2]:.1f}]; experts root {s['experts_root']:.1f}, other chips min {eo[0]:.1f} "
                f"median {eo[len(eo) // 2]:.1f} max {eo[-1]:.1f}; hand-on max {s['feed_max']:.1f}; slowest chip "
                f"{s['slowest'][0]} x-to-partial {s['slowest'][1]:.1f}; root reduce: stage 1 landed {s['s1']:.1f}, "
                f"stage 2 landed {s['s2']:.1f}, F written {s['f']:.1f}; X6 from the last partial to F {s['x6']:.1f}; "
                f"traced {eight:.1f} per call; x-to-partial by group (min / median / max of its 8 chips): "
                + "; ".join(f"g{c} {v[0]:.0f} / {v[4]:.0f} / {v[-1]:.0f}" for c, v in enumerate(cols))
            )
    if mlp.row_mask:
        mlp.set_rows((1 << L.ROWS) - 1)
    logger.info(
        f"HY4_G50 latency {SPLIT} {opt} [{FIDELITY}] stamps={timing} summary, us per call (8 calls per trace / own "
        f"trace): " + ", ".join(f"{name}: {v[0]:.1f} / {v[1]:.1f}" for name, v in table.items())
    )


@galaxy
@pytest.mark.parametrize("delay", [0, 10, 16, 22, 28], ids=lambda d: f"d{d}")
def test_root_delay(mesh_device, delay):
    """The root's router cores start their prefetch ``delay`` us after the launch (MlpLayer(root_prefetch_delay_us)):
    the root's site (it fetches its fn pages from DRAM at the launch), the root's router phase, the half. Option
    set HY4_G50_DELAY_OPT (default "fast"), the recorded union of 48, stamped build."""
    if is_mock():
        pytest.skip("needs the board")
    opt = os.environ.get("HY4_G50_DELAY_OPT", "fast")
    mlp, _ = build(mesh_device, opt, timing=True, root_prefetch_delay_us=delay)
    name, rows, decoding = cases()[0]
    label = f"root delay {delay} us {SPLIT} {opt} {name}"
    set_case(mlp, rows, decoding)
    run_checked(mlp, label, post=True)
    check_picks(mlp, rows, decoding, label)
    run = lambda: mlp.run(post=True)
    eight = tracing.traced_ms(mesh_device, run, calls=8)["replay_ms"] * 1e3
    assert not mlp.status(), f"{label}: words not at rest"
    s = lat.stages(mlp)
    logger.info(
        f"HY4_G50 {label}: {eight:.1f} us per call (8 calls per trace, stamped build); root site {s['site']:.1f}; x on "
        f"the root's hub at {s['x_root']:.1f}; router phase root {s['router_root']:.1f} max {s['router_max']:.1f} "
        f"[MoE hub on the root: x sent {s['moe_hub_root'][0]:.1f}, scores in {s['moe_hub_root'][1]:.1f}, released "
        f"{s['moe_hub_root'][2]:.1f}]; slowest chip {s['slowest'][0]} x-to-partial {s['slowest'][1]:.1f}; F written "
        f"{s['f']:.1f}; X6 {s['x6']:.1f}"
    )


@galaxy
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_chips(mesh_device, opt):
    if is_mock():
        pytest.skip("needs the board")
    mlp, _ = build(mesh_device, opt, timing=True)
    name, rows, decoding = cases()[0]
    label = f"chips {SPLIT} {opt} {name}"
    set_case(mlp, rows, decoding)
    run_checked(mlp, label, post=True)
    check_picks(mlp, rows, decoding, label)
    run = lambda: mlp.run(post=True)
    trace_id, _ = tracing.capture(mesh_device, run)
    singles, bursts, burst_us = [], [], []
    try:
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        for _ in range(SINGLES):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh_device)
            singles.append(sample(mlp))
        for _ in range(BURSTS):
            burst_us.append(tracing.replay_ms(mesh_device, trace_id, 20) * 1e3)
            bursts.append(sample(mlp))
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    status = mlp.status()
    assert not status, f"{label} after the replays: words not at rest: {status}"
    logger.info(
        f"HY4_G50 {label}: traced, 20 replays back to back, one call per trace: {[round(v, 1) for v in burst_us]} us "
        f"per call"
    )
    analyse(singles, mlp.topo.root, f"{label} single")
    analyse(bursts, mlp.topo.root, f"{label} burst")


@galaxy
def test_cores(mesh_device):
    """Mock only, a listing: the core roles of the root, a head and another chip on the worker grid, the free cores,
    the DRAM banks' anchor cores of the placement."""
    if not is_mock():
        pytest.skip("the mock: a listing")
    from models.experimental.hy4_preview.fused.moe.program import bank_anchors

    mlp, _ = build(mesh_device, os.environ.get("HY4_G50_CORES_OPT", "base"))
    gx, gy = mlp.t.grid
    logger.info(f"HY4_G50 cores: grid {gx} x {gy}; bank anchors {[(a.x, a.y) for a in bank_anchors(mesh_device)]}")
    for name, coord in (("root", (0, 0)), ("head", (1, 0)), ("other", (0, 1))):
        op = mlp.op_root if name == "root" else mlp.op
        mark = {}
        put = lambda cores, ch: mark.update({(c.x, c.y) if hasattr(c, "x") else tuple(c): ch for c in cores})
        put(op.g_kernel_cores, "g")
        put(op.all_g, "G")
        put(op.d_kernel_cores, "d")
        put(op.all_d, "D")
        put(op.fin, "F")
        put(op.r_cores, "R")
        put([op.hub], "H")
        put([mlp.t.sender_core(coord)], "S")
        if mlp.topo.is_head(coord):
            put(mlp.t.reduce_cores(coord), "+")
        if name == "root":
            put(mlp.site.cores, "s")
        rows = " / ".join("".join(mark.get((x, y), ".") for x in range(gx)) for y in range(gy))
        free = [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in mark]
        logger.info(
            f"HY4_G50 cores {name} chip (rows y = 0.. of x = 0..; G gate|up, g idle gate|up, D down, d idle down, F "
            f"finisher, R router, H hub, S sender, + reduce, s site): {rows}; free {free}"
        )


@galaxy
def test_set_rows(mesh_device):
    """MlpLayer.set_rows(mask): the host's time for the call (N calls, each followed by nothing; one synchronize at
    the end), and for the call followed by a blocking launch against the launch alone. Option set: MlpLayer's
    defaults."""
    import time

    mlp, _ = build(mesh_device, "default")
    if is_mock():
        mlp.set_rows(MASK)
        mlp.run(post=True)
        return
    name, rows, decoding = cases()[0]
    set_case(mlp, rows, decoding)
    run_checked(mlp, "set_rows", post=True)
    n = 200
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    for i in range(n):
        mlp.set_rows(0xFF if i % 2 else 0x7F)
    t1 = time.perf_counter()
    ttnn.synchronize_device(mesh_device)
    t2 = time.perf_counter()
    mlp.set_rows(0xFF)
    ttnn.synchronize_device(mesh_device)
    logger.info(
        f"HY4_G50 set_rows: {n} calls (a [1, 16] uint32 host tensor replicated to the hub core of all "
        f"{mesh_device.get_num_devices()} chips, command queue 0): {(t1 - t0) / n * 1e6:.0f} us of host time a call to "
        f"enqueue, {(t2 - t0) / n * 1e6:.0f} us a call with the queue drained"
    )


@galaxy
def test_dump(mesh_device):
    """After a launch that did not end (the same job, no -x): what it left in L1 (moe/tests/l1_dump.py)."""
    l1_dump.run_dump(mesh_device)
