# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The transport of X4 in its four-link form, alone (kernels/attn_x4q_coord.cpp says what goes where): the
coordinator, the collective's sender in its hand-over form and nothing else. No compute kernel, no attention: the
pieces are host-written patterns, every stage-1 piece is ready at the start and every stage-2 piece is on the sender
core already, so the time is what the links and the sender core's staging take for X4's bytes, with nothing hidden
behind anything.

Per chip (mesh row r, column c): E op to (r, c + 1) and W op to (r, c - 1), 8 hand-overs each (a piece a group);
column op g to (g, c), two hand-overs; the opposite op to (r, c + 2), one. Landings: the E neighbour's pieces on
(6, 1), the W neighbour's on (6, 0), the opposite chip's on (6, 2), the column partner of mesh row r' on (5, r').

    pytest <this file> -x -k "parse and galaxy"      PARSE ONLY: nothing is opened or sent
    pytest <this file> -x -k "send and pair_row"     then row4, pair_col, col8, galaxy, one rung a job
    pytest <this file> -x -k time                    32 chips, traced: us a step, and the stamps

Checks (send): every landing holds exactly the pattern of the piece that was to land there (chip, kind, group in
every word) and the fill elsewhere; counters, ready, served and status words at rest. Log lines start with HY4_G50A."""

import os
import statistics

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.layer_common.sender import Sender, unicast
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
KERNELS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "kernels"))
SENDER, LW, LE, LO = (6, 9), (6, 0), (6, 1), (6, 2)
GROUP = [(5, g) for g in range(8)]
RECT = ((5, 0), (6, 9))  # the arena's cores, one range: shard index = (y - 0) * 2 + (x - 5)
PIECE = 2 * 17 * 512  # 17,408
# (the layer's sender core has 9: 5 in X5's staging, which nothing writes before ctx, and 4 in front of the stage-2 slots)
SLOTS = int(os.environ.get("HY4_X4Q_SLOTS", "9"))
assert 3 <= SLOTS <= 9
CHUNK = int(os.environ.get("HY4_X4Q_CHUNK", str(17 * 512)))
PARTS = int(os.environ.get("HY4_X4Q_PARTS", "2"))  # hand-overs a piece (2: one packet each)
# sender core: the staging slots | 8 stage-2 slots. Group core: east, west, column piece | the column landing (two
# pieces). (6, 0), (6, 1): 8 pieces; (6, 2): one. Every core: the words at A_W
A_SLOTS, A_STAGE2 = 0, SLOTS * PIECE
A_OUT, A_COL_LAND = 0, 3 * PIECE
A_W = (9 + 8) * PIECE  # 295,936
A_PARSE = A_W + 1024
ARENA = 303_104
# words (uint32 index from A_W). Sender core: ready, served, status, 4 stamps, 8 stage-1 counts, 8 stage-2 counts,
# the hand-over table. Landing cores: the op's control block (counter; the sender's status at + 12), the watch's
# stamp and status
W_READY, W_SERVED, W_STATUS, W_STAMP, W_COUNT1, W_COUNT2, W_TABLE = 0, 1, 2, 4, 8, 16, 32
W_CTRL, W_WATCH, W_WATCH_STATUS = 0, 20, 21
FILL = 0x0EEEEEEE
KIND_E, KIND_W, KIND_COL, KIND_COL2, KIND_OPP = range(5)
MHZ = 1350.0
NONE = 0xFFFF

galaxy = pytest.mark.parametrize("device_params, mesh_device", [(pb.device_params(), MESH)], indirect=True, ids=["8x4"])
RUNGS = {
    "pair_row": [(0, 0), (0, 1)],
    "row4": [(0, k) for k in range(4)],
    "pair_col": [(0, 0), (1, 0)],
    "col8": [(g, 0) for g in range(8)],
    "galaxy": None,
}


def pattern(chip, kind, group):
    return (chip << 24) | (kind << 20) | (group << 16) | torch.arange(PIECE // 4, dtype=torch.int64)


def core_index(core):
    return (core[1] - RECT[0][1]) * 2 + (core[0] - RECT[0][0])


def order_of(r):
    return [(r + k) % 8 for k in (0, 1, -1, 2, -2, 3, -3, 4)]


def build(mesh_device, rung, parse_only):
    topo = tp.Topology(tuple(mesh_device.shape), (0, 0), RUNGS[rung])
    chips = set(topo.chips)
    rect = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*RECT[0]), ttnn.CoreCoord(*RECT[1]))])
    arena = tp.core_buffer(mesh_device, rect, ARENA, ttnn.uint32)
    base = tp.address(arena)
    word = lambda i: base + A_W + 4 * i
    noc = lambda core: (lambda p: p.x | (p.y << 16))(mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*core)))
    limit = 2_000_000 if parse_only else 10_000_000
    mesh_desc, parsed, needs = ttnn.MeshProgramDescriptor(), {}, {}
    for coord in topo.chips:
        r, c = coord
        east, west, opp = (r, (c + 1) % 4), (r, (c - 1) % 4), (r, (c + 2) % 4)
        desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
        s = Sender(
            mesh_device,
            coord,
            SENDER,
            word(W_READY),
            limit,
            served=word(W_SERVED),
            parse_page=base + A_PARSE if parse_only else None,
            handovers=word(W_TABLE),
        )
        # a fabric packet takes 12,352 B here. A piece as packets of that size is 12,352 + 5,056 B, and the sender,
        # which serves a hand-over to its end, waits for the link to take the first packet before it can queue the
        # second; HY4_X4Q_CHUNK sets the packet (default: a partial, 8,704 B, two equal packets a piece)
        max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
        chunk = min(max_payload - max_payload % 64, PIECE, CHUNK)
        ops = dict(e=NONE, w=NONE, opp=NONE, col=[NONE] * 8)
        ctrl = word(W_CTRL)
        # (a two-chip row: the east neighbour is the west one as well; it then gets the E op only)
        if east in chips and east != coord:
            ops["e"] = s.op(
                base + A_SLOTS, PIECE, chunk, LW, base, ctrl, [unicast(east)], own=False, handovers=8 * PARTS
            )
        if west in chips and west not in (coord, east):
            ops["w"] = s.op(
                base + A_SLOTS, PIECE, chunk, LE, base, ctrl, [unicast(west)], own=False, handovers=8 * PARTS
            )
        for g in range(8):
            if g != r and (g, c) in chips:
                ops["col"][g] = s.op(
                    base + A_SLOTS,
                    PIECE,
                    chunk,
                    GROUP[r],
                    base + A_COL_LAND,
                    ctrl,
                    [unicast((g, c))],
                    own=False,
                    handovers=2 * PARTS,
                )
        if opp in chips and opp not in (coord, east, west):
            ops["opp"] = s.op(base + A_SLOTS, PIECE, chunk, LO, base, ctrl, [unicast(opp)], own=False, handovers=PARTS)
        if not s.ops:
            continue
        s.finish(desc)
        parsed[coord] = s.parsed
        rt = ttnn.RuntimeArgs()
        rt[SENDER[0]][SENDER[1]] = (
            [word(W_READY), word(W_SERVED), word(W_TABLE), word(W_STATUS), word(W_STAMP), word(W_COUNT1), 0]
            + [word(W_COUNT2), PIECE, base + A_SLOTS, SLOTS, base + A_STAGE2, r]
            + [base + A_OUT + k * PIECE for k in range(3)]
            + [ops["e"], ops["w"], ops["opp"]]
            + ops["col"]
            + [0] * 8
            + [noc(g) for g in GROUP]
            + order_of(r)
            + [SLOTS, 0, 0xFFFFFFFF, 0, PARTS]
        )
        dm = lambda source, cores, args, defines: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNELS, source),
            core_ranges=cores,
            compile_time_args=[],
            runtime_args=args,
            defines=defines,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        desc.kernels = list(desc.kernels) + [
            dm("attn_x4q_coord.cpp", tp.core_set([SENDER]), rt, [("X4Q_WAIT_LIMIT", f"{limit // 10}u")])
        ]
        # the watches: how many arrivals each landing core of this chip gets
        need = {}
        if west in chips and west != coord:  # (the west neighbour's E op lands on LW)
            need[LW] = 8 * PARTS
        if east in chips and east not in (coord, west):
            need[LE] = 8 * PARTS
        if opp in chips and opp not in (coord, east, west):
            need[LO] = PARTS
        for g in range(8):
            if g != r and (g, c) in chips:
                need[GROUP[g]] = 2 * PARTS
        needs[coord] = need
        if need and not parse_only:
            rt = ttnn.RuntimeArgs()
            for core, n in need.items():
                rt[core[0]][core[1]] = [ctrl, n, word(W_WATCH), word(W_WATCH_STATUS)]
            desc.kernels = list(desc.kernels) + [
                dm("attn_x4q_watch.cpp", tp.core_set(sorted(need)), rt, [("X4Q_WATCH_LIMIT", f"{limit}u")])
            ]
        mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
    return topo, [arena, tp.core_buffer(mesh_device, [SENDER], 1024)], mesh_desc, parsed, needs


def images(mesh_device, arena):
    """Per chip the arena of the rectangle's cores, [cores, words] int64."""
    cores = (RECT[1][0] - RECT[0][0] + 1) * (RECT[1][1] - RECT[0][1] + 1)
    return [(ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF).reshape(cores, -1) for t in ttnn.get_device_tensors(arena)]


def fill(mesh_device, arena, topo):
    """Every chip: its pieces on the group cores and in the stage-2 slots, FILL in every landing, zero words."""
    cores = (RECT[1][0] - RECT[0][0] + 1) * (RECT[1][1] - RECT[0][1] + 1)
    shards = []
    for chip in range(mesh_device.get_num_devices()):
        r = chip // MESH[1]
        image = torch.zeros(cores, ARENA // 4, dtype=torch.int64)
        for g, core in enumerate(GROUP):
            row = image[core_index(core)]
            for kind in (KIND_E, KIND_W, KIND_COL):
                row[(A_OUT + kind * PIECE) // 4 : (A_OUT + (kind + 1) * PIECE) // 4] = pattern(chip, kind, g)
            row[A_COL_LAND // 4 : (A_COL_LAND + 2 * PIECE) // 4] = FILL
        for core in (LW, LE):
            image[core_index(core), : 8 * PIECE // 4] = FILL
        image[core_index(LO), : PIECE // 4] = FILL
        sender = image[core_index(SENDER)]
        for g in range(8):
            kind = KIND_OPP if g == r else KIND_COL2
            sender[(A_STAGE2 + g * PIECE) // 4 : (A_STAGE2 + (g + 1) * PIECE) // 4] = pattern(chip, kind, g)
        signed = torch.where(image >= 2**31, image - 2**32, image).to(torch.int32)
        shards.append(ttnn.from_torch(signed.reshape(-1, 256), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(shards, mesh_device.shape), arena)


def expected(topo, coord):
    """{landing core: (first word, expected words)} of the chip at ``coord``."""
    r, c = coord
    chips = set(topo.chips)
    east, west, opp = (r, (c + 1) % 4), (r, (c - 1) % 4), (r, (c + 2) % 4)
    chip = lambda p: p[0] * MESH[1] + p[1]
    full = lambda source, kind: torch.cat([pattern(chip(source), kind, g) for g in range(8)])
    none = torch.full((8 * PIECE // 4,), FILL, dtype=torch.int64)
    want = {}
    want[LW] = (0, full(west, KIND_E) if west in chips and west != coord else none)
    want[LE] = (0, full(east, KIND_W) if east in chips and east not in (coord, west) else none)
    has_opp = opp in chips and opp not in (coord, east, west)
    want[LO] = (0, pattern(chip(opp), KIND_OPP, r) if has_opp else none[: PIECE // 4])
    for g in range(8):
        if g != r and (g, c) in chips:
            both = torch.cat([pattern(chip((g, c)), KIND_COL, r), pattern(chip((g, c)), KIND_COL2, r)])
        else:
            both = none[: 2 * PIECE // 4]
        want[GROUP[g]] = (A_COL_LAND // 4, both)
    return want


def check(mesh_device, arena, topo, needs, label):
    bad = []
    for chip, image in enumerate(images(mesh_device, arena)):
        coord = (chip // MESH[1], chip % MESH[1])
        if coord not in topo.chips:
            continue
        wrong = {}
        for core, (first, want) in expected(topo, coord).items():
            got = image[core_index(core), first : first + want.numel()]
            n = int((got != want).sum())
            if n:
                i = int((got != want).nonzero()[0])
                wrong[core] = (n, i, hex(int(got[i])), hex(int(want[i])))
        w = lambda core, i: int(image[core_index(core), A_W // 4 + i])
        words = [w(SENDER, W_READY), w(SENDER, W_SERVED), w(SENDER, W_STATUS)]
        counters = {core: w(core, W_CTRL) for core in needs.get(coord, {})}
        sender_status = {core: hex(w(core, W_CTRL + 12)) for core in needs.get(coord, {}) if w(core, W_CTRL + 12)}
        watch = {core: hex(w(core, W_WATCH_STATUS)) for core in needs.get(coord, {}) if w(core, W_WATCH_STATUS)}
        ok = not wrong and not any(words) and not any(counters.values()) and not sender_status and not watch
        logger.info(
            f"HY4_G50A x4q transport {label} chip {coord}: landings wrong {wrong or 'none'}; ready / served / status "
            f"{[hex(v) for v in words]}; counters left {counters}; sender status {sender_status or 'none'}; watch "
            f"status {watch or 'none'}"
        )
        if not ok:
            bad.append((coord, wrong, words, counters, sender_status, watch))
    assert not bad, f"{label}: {bad[:4]}"


def stamps(mesh_device, arena, topo, needs):
    """Per chip, us after its coordinator's start: first hand-over, last hand-over made, every hand-over served, the
    last arrival on its landings."""
    out = {}
    for chip, image in enumerate(images(mesh_device, arena)):
        coord = (chip // MESH[1], chip % MESH[1])
        if coord not in topo.chips or coord not in needs:
            continue
        w = lambda core, i: int(image[core_index(core), A_W // 4 + i])
        start = w(SENDER, W_STAMP)
        us = lambda v: ((v - start) & 0xFFFFFFFF) / MHZ
        arrivals = {core: us(w(core, W_WATCH)) for core in needs[coord]}
        out[coord] = dict(
            first=us(w(SENDER, W_STAMP + 1)),
            made=us(w(SENDER, W_STAMP + 2)),
            served=us(w(SENDER, W_STAMP + 3)),
            arrived=max(arrivals.values()) if arrivals else 0.0,
            west=arrivals.get(LW, 0.0),
            east=arrivals.get(LE, 0.0),
            opp=arrivals.get(LO, 0.0),
            col=max([v for k, v in arrivals.items() if k in GROUP] or [0.0]),
        )
    return out


def skip_mock(rung):
    if tp.is_mock() and RUNGS[rung] is not None and not os.environ.get("HY4_XFER_MOCK_ALL"):
        pytest.skip("the mock runs whole-mesh programs only")


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS), ids=list(RUNGS))
def test_parse(mesh_device, rung):
    """PARSE ONLY: every sender reads its table (10 ops, 27 hand-overs on a whole mesh) and writes what it parsed to a
    page; nothing is opened or sent. The coordinator's first hand-over is never served: its bounded wait runs out
    (expected, 0xE3 in its status word)."""
    skip_mock(rung)
    topo, io, desc, parsed, _ = build(mesh_device, rung, True)
    arena = io[0]
    if tp.is_mock():
        ttnn.experimental.prepare_generic_op(io, desc)
        return
    ttnn.generic_op(io, desc)
    ttnn.synchronize_device(mesh_device)
    wrong = []
    for chip, image in enumerate(images(mesh_device, arena)):
        coord = (chip // MESH[1], chip % MESH[1])
        if coord not in parsed:
            continue
        want = parsed[coord]
        page = image[core_index(SENDER), A_PARSE // 4 : A_PARSE // 4 + len(want)].tolist()
        words = image[core_index(SENDER), A_W // 4 : A_W // 4 + 3].tolist()
        same = page == want
        logger.info(
            f"HY4_G50A x4q parse {rung} chip {coord}: {len(want)} words, "
            f"{'equal to the host table' if same else 'DIFFERENT'}; ops {want[5]}, connections {want[6]}, routes "
            f"{want[7]}; ready / served / status words {[hex(v) for v in words]}"
        )
        if not same:
            wrong.append((coord, [(i, hex(a), hex(b)) for i, (a, b) in enumerate(zip(page, want)) if a != b][:8]))
    assert not wrong, f"{rung}: the sender parsed its table differently: {wrong}"


@galaxy
@pytest.mark.parametrize("rung", list(RUNGS), ids=list(RUNGS))
def test_send(mesh_device, rung):
    skip_mock(rung)
    topo, io, desc, _, needs = build(mesh_device, rung, False)
    arena = io[0]
    if tp.is_mock():
        ttnn.experimental.prepare_generic_op(io, desc)
        return
    for round_ in range(2):  # (the second launch finds the words as the first left them)
        fill(mesh_device, arena, topo)
        ttnn.synchronize_device(mesh_device)
        ttnn.generic_op(io, desc)
        ttnn.synchronize_device(mesh_device)
        check(mesh_device, arena, topo, needs, f"{rung} round {round_}")
    s = stamps(mesh_device, arena, topo, needs)
    logger.info(f"HY4_G50A x4q transport {rung} (untraced; the chips start one after another): {s}")


@galaxy
def test_time(mesh_device):
    """32 chips, traced: us a step with 1 and 8 steps a trace, then one blocking replay for the stamps."""
    topo, io, desc, _, needs = build(mesh_device, "galaxy", False)
    arena = io[0]
    if tp.is_mock():
        ttnn.experimental.prepare_generic_op(io, desc)
        return
    fill(mesh_device, arena, topo)
    ttnn.synchronize_device(mesh_device)
    step = lambda: ttnn.generic_op(io, desc)
    out = {}
    for calls in (1, 8):
        r = tracing.traced_ms(mesh_device, step, calls=calls)
        out[calls] = r["replay_ms"] * 1e3
        logger.info(
            f"HY4_G50A x4q transport time, {calls} step(s) a trace: {out[calls]:.1f} us a step (rounds "
            f"{[round(v * 1e3, 1) for v in r['rounds_ms']]})"
        )
    check(mesh_device, arena, topo, needs, "after the traces")
    trace_id, _ = tracing.capture(mesh_device, step)
    try:
        rows = []
        for _ in range(5):
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh_device)
            rows.append(stamps(mesh_device, arena, topo, needs))
    finally:
        ttnn.release_trace(mesh_device, trace_id)
    for key in ("first", "made", "served", "west", "east", "opp", "col", "arrived"):
        per_replay = [[s[c][key] for c in s] for s in rows]
        med = statistics.median([statistics.median(v) for v in per_replay])
        logger.info(
            f"HY4_G50A x4q transport stamps, us after the chip's coordinator started, {key}: median chip {med:.1f}, "
            f"min {min(min(v) for v in per_replay):.1f}, max {max(max(v) for v in per_replay):.1f} (5 replays)"
        )
    logger.info(
        f"HY4_G50A x4q transport: X4's bytes in the four-link form (E 139 KB, W 139 KB, column 122 + 122 KB, opposite "
        f"17 KB a chip; every piece ready at the start): {out[8]:.1f} us a step with 8 steps a trace, {out[1]:.1f} as "
        f"a trace of its own"
    )
