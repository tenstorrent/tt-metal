# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul_reduce_scatter — mesh program descriptor (one ProgramDescriptor per chip, one generic_op dispatch).

Design (op_design.md): a bidirectional ring reduce-scatter fused with a 2D-multicast matmul.

* Block r = chip r's M/G output rows. Its columns are cut into two halves, one per ring direction: the forward half
  (columns [0, N/2)) travels toward chip p+1, the backward half toward p-1. On chip p, step t of direction d
  (sign +1 forward, -1 backward) computes owner (p - sign * (1 + t)) mod G: the chain start first, the own block last.
* Matmul cores: the worker grid minus its last column (gx-1 x gy). The top gy/2 rows are the forward half, the
  bottom gy/2 the backward half. Grid row i of a half owns block rows [i h, (i+1) h), grid column j owns the half's
  columns split j (ceil / floor). Two feeds on the two data-movement RISCs, so they progress concurrently: the
  reader (NCRISC, NoC0) feeds W down each half-column from its TOP core (a NoC0 multicast travels south: no wrap
  around the column ring; no per-round handshake; step 0 only; kept resident for all G steps), then pushes each landed
  upstream partial to compute; the writer (BRISC, NoC1) feeds A along each grid row from its LAST core (a NoC1
  multicast travels west; every step, the step's owner rows), paced behind the W load in step 0, and hands each
  finished chunk to its port as soon as compute has packed it (between and inside the A windows' handshakes).
* Each core keeps its h x w output in fp32 DEST over all of K (step 0 multiplies W round by round as it lands), adds
  the arrived upstream partial in DEST (relay and owner steps: DEST += 0 + arrival, an exact fp32 add), and hands the
  bf16 chunk to its port (steps 0..G-2) or writes it to the output (step G-1).
* Step-0 fill (G = 4, spare DEST): while step 0 waits for W, the spare fp32 DEST tiles accumulate step 2's first p
  columns. Step 2's owner block of one ring half is the other half's step-0 block, so each row's A sender copies its
  step-0 windows to the other half's row sender, which multicasts them along its row (no DRAM read); the partials are
  parked in fp32 (cb_park) and reloaded exactly at step 2, which multiplies only the other w - p columns.
* Ports: 2 x num_links cores on the last column (one producer per direction and link). Matmul cores of a half are
  dealt round-robin to its links; each port orders its cores full-width first, then the narrow ones (row-major
  within): the tie-break of its readiness-ordered sends. A port sends each core's chunk into the same core's arrival
  slot on the next chip.
  Forward ports write into their routers on NoC1, backward ports on NoC0 (PORT_NOC), so the four ports' payloads do
  not share NoC segments on the way to the Ethernet cores.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Circular buffers (every CB on every op core: the same L1 address on every core of every chip).
CB_ACT = 0  # A K-windows (h x kb): a step's h x Kt rows stay for all its chunks
CB_WEIGHT = 1  # W slice (Kt x w), chunk-major, resident for the whole call
CB_ARRIVAL = 2  # landing slots of the upstream partial, one per relayed entry (written by the fabric)
CB_OUT = 3  # finished bf16 chunk, compute -> writer
CB_STAGING = 4  # port cores: C slots per assigned matmul core (written by the matmul writers)
CB_ZERO = 5  # one zero tile in W's format: srcA of the arrival add (DEST += 0 + arrival), written once by the reader
CB_MAILBOX = 6  # port cores: one 16 B word per assigned matmul core (its handed-in entry count)
MAILBOX_STRIDE = 16
CB_PARK = 7  # step-0 fill: step 2's h x p fp32 partials, step 0 -> step 2 (UnpackToDestFp32: exact reload)
CB_FILL_TOK = 8  # step-0 fill: one page per forwarded step-2 A window landed during step 0 (writer -> compute)
FILL_TOK_PAGE = 16

# Program semaphores (fixed ids: the generic_op program cache ignores ids).
SEM_FREE = 0  # matmul cores: staging slots released by the port (C at its start, then one per entry sent)
SEM_A_MCAST = 1  # Mcast A channel: ids 1, 2
SEM_W_MCAST = 3  # Mcast W channel: ids 3, 4
SEM_X = 5  # step-0 fill (A senders): the other half's step-0 windows copied into this core's step-2 slot

# Knobs (single source of truth; op_design.md Blocking Model).
A_STEPS = 2  # steps of A rows cb_act holds (a step's rows serve all its chunks; the next steps' prefetch on the writer)
OUT_DEPTH = 2  # finished chunks in flight (compute -> writer)
CHUNKS = 1  # C: column chunks per core per step (entries = G * C); transport of chunk c overlaps chunk c+1
KB_CANDIDATES = (16, 8, 4, 2, 1)  # K tiles per window: the largest that divides Kt
MAX_DEST_TILES = 8  # fp32 DEST, full sync
MAX_PORT_CORES = 64  # cores per port the readiness-ordered port tracks (port kernel kMaxCores)
# W feed (reader kernel head; Perf 2, perf_experiments/w_feed_stream): the half-column's top core reads round r when the
# feed reaches round r - W_LEAD, with up to W_AHEAD rounds in flight (one read transaction id each, 1..4).
W_LEAD = 1
W_AHEAD = 2
# Step-0 fill (perf_experiments/step0_fill; compute and writer kernel heads): step 0's spare fp32 DEST tiles accumulate
# step 2's first p columns, with the other ring half's step-0 A rows (G = 4: the same owner block), over every W round
# (FILL_LAG rounds behind step 0); cb_act then holds 3 steps. Off (the plain path) without spare DEST, G != 4 or C > 1.
FILL_LAG = 0
FILL_STEP = 2


# Fidelity phases of one tile matmul (a step's matmul time scales with h * w * Kt * phases).
_PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
# Step-0 fill carve-out (measured regressions): with at most this much fidelity-weighted matmul work per step
# (h * w_max * Kt * phases) a step's matmul is shorter than a port entry, the chain after step 0 is transport-bound,
# and the fill's later step-0 end (~+2 us: the first handoff) is never repaid. Measured (perf_experiments/step0_fill,
# 1x4 Galaxy ring, fastest chip, us, fill vs plain): 1536 (640x2048x4096 HiFi4) -4.4; 1152 (same, HiFi3) +1.1 (within
# noise: keeps the fill); 1024 (640x2048x2816 HiFi4, w = 4) +1.4; 768 (640x2048x4096 HiFi2) +2.5; 768 (640x1024x4096
# HiFi4) +3.6.
FILL_MIN_STEP_WORK = 1024


def fidelity_phases(math_fidelity):
    return _PHASES[str(math_fidelity).rsplit(".", 1)[-1]]


def fill_plan(plan, Kt, nkb, C, G, phases):
    """(p, lag, F) of the step-0 fill: p columns of step 2 over F W rounds; p = 0: the plain path."""
    rounds = w_rounds(Kt, plan["used_rows"], nkb)
    h, w_max = plan["h"], plan["w_max"]
    w_min = min(c["w"] for cores in plan["halves"] for c in cores)
    # At most a third of a step's columns: the fill has to fit in step 0's idle compute (W-starved). Measured
    # (perf_experiments/step0_fill, 1x4 Galaxy ring, fastest chip, us): p = w/3 (640x2048x4096, w = 6) -4.5; p = w/2
    # (640x2048x2816, w = 4, p = 2) +1.85; p = w (same, p = 4) +6.9.
    p = max(0, min((MAX_DEST_TILES - h * w_max) // h, w_min, w_max // 3))
    # The forward half's step-2 owner (p - 3) is the backward half's step-0 owner (p + 1) only when G divides 4.
    if p == 0 or C != 1 or G != 4:
        return 0, FILL_LAG, 0
    # Carve-out (measured regression): too little matmul per step (FILL_MIN_STEP_WORK above).
    if h * w_max * Kt * phases <= FILL_MIN_STEP_WORK:
        return 0, FILL_LAG, 0
    return p, FILL_LAG, rounds - FILL_LAG


def a_steps(plan, Kt, nkb, C, G, phases):
    """Steps of A rows cb_act holds: 3 with the fill (step 2's rows land during step 0), else A_STEPS."""
    return 3 if fill_plan(plan, Kt, nkb, C, G, phases)[0] else A_STEPS


NOC0 = ttnn.NOC.NOC_0
NOC1 = ttnn.NOC.NOC_1
# NoC of the forward / backward ports' fabric writes. NoC1 routes -Y then -X: with all four ports (last grid column)
# on NoC1 every port climbs that column to the Ethernet row and walks it west, so those segments carry four links'
# payload (~80 GB/s of a NoC link's ~86) and every port slows down. NoC0 routes +X along the port's own row, then +Y
# down its Ethernet core's column: the backward ports' paths share nothing with the forward ports'.
# Measured (perf_experiments/port_entry_rate, Perf 1): exchange alone 59.7 -> 52.3 us per call; with the faster
# step 0 of Perf 1 the whole op -2.9 us (perf_experiments/combo).
PORT_NOC = (NOC1, NOC0)


def _tile_bytes(dtype):
    return int(ttnn.tile_size(dtype))


def _k_block(Kt):
    return next(kb for kb in KB_CANDIDATES if Kt % kb == 0)


def w_rounds(Kt, rows, nkb):
    """W multicast rounds per chunk over K: the fewest that divide Kt, give every core of a half-column a turn and are
    a multiple of the K-windows (step 0 interleaves them with the A windows in K order)."""
    return next((d for d in range(rows, Kt + 1) if Kt % d == 0 and d % nkb == 0), Kt)


def _split(n, parts):
    """n tiles over `parts` owners: the first n % parts get one more."""
    base, extra = divmod(n, parts)
    return [base + (1 if j < extra else 0) for j in range(parts)]


def plan_cores(mesh_device, Mt, Nt, G, num_links, chunks=CHUNKS):
    """The chip layout (identical on every chip): matmul cores per half with their blocks, and the port cores."""
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    if gx < 2 or gy < 2 or gy % 2:
        raise ValueError(f"matmul_reduce_scatter: worker grid {gx}x{gy} needs >= 2 columns and an even row count")
    if 2 * num_links > gy:
        raise ValueError(f"matmul_reduce_scatter: {2 * num_links} port cores do not fit the last grid column ({gy})")
    Mb, Nh = Mt // G, Nt // 2
    rows_half, cols = gy // 2, gx - 1
    h = math.ceil(Mb / rows_half)
    used_rows = math.ceil(Mb / h)
    used_cols = min(cols, Nh)
    widths = _split(Nh, used_cols)
    w_max = max(widths)
    if h * w_max > MAX_DEST_TILES:
        raise ValueError(f"matmul_reduce_scatter: per-core block {h}x{w_max} exceeds the fp32 DEST ({MAX_DEST_TILES})")
    C = max(1, min(chunks, min(widths)))
    col0 = [sum(widths[:j]) for j in range(used_cols)]
    halves = []
    for d in range(2):
        y0 = d * rows_half
        cores = []
        for i in range(used_rows):
            hi = min(h, Mb - i * h)
            for j in range(used_cols):
                cores.append(dict(x=j, y=y0 + i, h=hi, w=widths[j], row0=i * h, col0=d * Nh + col0[j]))
        for k, c in enumerate(cores):
            c["link"] = k % num_links
        # Each port's order (its staging slot / mailbox word i): full-width cores first, then the narrow ones,
        # row-major within. The port sends in readiness order and breaks ties by i; with a backlog the full-width
        # cores (the longest remaining work after their arrival: the chip's critical path) get their partials first,
        # the narrow ones (one column less per step, ~6 us of slack here) last.
        # Measured (perf_experiments/port_order, Perf 2): readiness order alone 92.71 / 103.5 us, + this order
        # 92.55 / 101.4 (same session: row-major in-order 92.89 / 106.0).
        for l in range(num_links):
            mine = sorted((c for c in cores if c["link"] == l), key=lambda c: (c["w"] < w_max, c["row0"], c["x"]))
            for i, c in enumerate(mine):
                c["slot"] = i
        halves.append(cores)
    # Ports on the last column, spread over their half's rows.
    ports = {}
    for d in range(2):
        for l in range(num_links):
            ports[(d, l)] = (gx - 1, d * rows_half + ((2 * l + 1) * rows_half) // (2 * num_links))
    port_slots = max(sum(1 for c in halves[d] if c["link"] == l) for d in range(2) for l in range(num_links))
    if port_slots > MAX_PORT_CORES:
        raise ValueError(f"matmul_reduce_scatter: {port_slots} cores per port exceed the port's {MAX_PORT_CORES}")
    return dict(
        gx=gx, gy=gy, Mb=Mb, Nh=Nh, h=h, w_max=w_max, used_rows=used_rows, used_cols=used_cols, C=C,
        rows_half=rows_half, halves=halves, ports=ports, port_slots=port_slots, chunk_slot=h * math.ceil(w_max / C),
    )


def _core(x, y):
    return ttnn.CoreCoord(x, y)


def _crs(coords):
    return ttnn.CoreRangeSet([ttnn.CoreRange(_core(x, y), _core(x, y)) for x, y in sorted(coords)])


def matmul_core_set(plan):
    return _crs((c["x"], c["y"]) for cores in plan["halves"] for c in cores)


def port_core_set(plan):
    return _crs(plan["ports"].values())


def all_core_set(plan):
    return _crs([(c["x"], c["y"]) for cores in plan["halves"] for c in cores] + list(plan["ports"].values()))


def footprint_bytes(plan, G, Kt, kb, a_tile, w_tile, o_tile, phases):
    """CB bytes per core (every CB is declared on every op core): the op_design.md L1 ledger total."""
    slot, C = plan["chunk_slot"], plan["C"]
    nkb = Kt // kb
    p, _, _ = fill_plan(plan, Kt, nkb, C, G, phases)
    return (
        a_steps(plan, Kt, nkb, C, G, phases) * plan["h"] * Kt * a_tile
        + Kt * plan["w_max"] * w_tile
        + ((G - 1) * C + OUT_DEPTH + plan["port_slots"] * C) * slot * o_tile
        + w_tile
        + plan["port_slots"] * MAILBOX_STRIDE
        + max(1, plan["h"] * p) * int(ttnn.tile_size(ttnn.float32))
        + nkb * FILL_TOK_PAGE
    )


def create_mesh_program_descriptor(
    mesh_device,
    input_tensor,
    weight,
    output,
    *,
    groups,
    plan,
    links,
    arrival_addr,
    ready_addr,
    math_fidelity,
    mcasts,
):
    """groups: list of (list of mesh coords in ring order). links[(coord, d)]: the fabric link ids toward the
    direction-d neighbour. mcasts: (A Mcast, W Mcast)."""
    G = len(groups[0])
    a_shape, w_shape = list(input_tensor.padded_shape), list(weight.padded_shape)
    Mt, Kt, Nt = a_shape[-2] // 32, a_shape[-1] // 32, w_shape[-1] // 32
    kb = _k_block(Kt)
    nkb = Kt // kb
    a_tile, w_tile, o_tile = _tile_bytes(input_tensor.dtype), _tile_bytes(weight.dtype), _tile_bytes(output.dtype)
    slot, C = plan["chunk_slot"], plan["C"]
    pkt_tiles = max(1, int(ttnn.get_tt_fabric_max_payload_size_bytes()) // o_tile)
    num_links = len(next(iter(links.values())))
    row_mop = 1 if "blackhole" in ttnn.get_arch_name() else 0

    mm_set = matmul_core_set(plan)
    all_set = all_core_set(plan)
    virt = lambda x, y: mesh_device.worker_core_from_logical_core(_core(x, y))
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))

    def cb(index, pages, dtype, page_bytes):
        return ttnn.CBDescriptor(
            total_size=pages * page_bytes,
            core_ranges=all_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
        )

    a_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    a_addr, w_addr, out_addr = int(input_tensor.buffer_address()), int(weight.buffer_address()), int(
        output.buffer_address()
    )
    dm = lambda risc, noc: ttnn.DataMovementConfigDescriptor(processor=getattr(ttnn.DataMovementProcessor, risc), noc=noc)
    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
    )
    phases = fidelity_phases(math_fidelity)
    fill_p, fill_lag, fill_F = fill_plan(plan, Kt, nkb, C, G, phases)
    if fill_p:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_PARK] = ttnn.UnpackToDestMode.UnpackToDestFp32  # the parked fp32 partials reload exactly
        compute_config.unpack_to_dest_mode = modes
    k_rows = Kt // w_rounds(Kt, plan["used_rows"], nkb)
    n_steps_a = a_steps(plan, Kt, nkb, C, G, phases)
    a_mcast, w_mcast = mcasts
    # Per-stage device zones (kernels/zones.hpp): compiled in only for a breakdown run.
    defines = [("MRS_STAGE_ZONES", "1")] if os.environ.get("TT_MRS_STAGE_ZONES") == "1" else []
    # Perf-breakdown ablations (kernels/zones.hpp): stub a stage's payload, keep its synchronization. Output is wrong.
    defines += [(f"MRS_ABLATE_{t.strip()}", "1") for t in os.environ.get("TT_MRS_ABLATE", "").split(",") if t.strip()]

    mesh_desc = ttnn.MeshProgramDescriptor()
    for ring in groups:
        for p, coord in enumerate(ring):
            peers = {0: ring[(p + 1) % G], 1: ring[(p - 1) % G]}
            program = ttnn.ProgramDescriptor()
            program.cbs = [
                cb(CB_ACT, n_steps_a * plan["h"] * Kt, input_tensor.dtype, a_tile),
                cb(CB_WEIGHT, Kt * plan["w_max"], weight.dtype, w_tile),
                cb(CB_ARRIVAL, (G - 1) * C * slot, output.dtype, o_tile),
                cb(CB_OUT, OUT_DEPTH * slot, output.dtype, o_tile),
                cb(CB_STAGING, plan["port_slots"] * C * slot, output.dtype, o_tile),
                cb(CB_ZERO, 1, weight.dtype, w_tile),
                cb(CB_MAILBOX, 1, ttnn.uint32, plan["port_slots"] * MAILBOX_STRIDE),
                cb(CB_PARK, max(1, plan["h"] * fill_p), ttnn.float32, int(ttnn.tile_size(ttnn.float32))),
                cb(CB_FILL_TOK, nkb, ttnn.uint32, FILL_TOK_PAGE),
            ]
            program.semaphores = [
                ttnn.SemaphoreDescriptor(id=SEM_FREE, core_type=ttnn.CoreType.WORKER, core_ranges=mm_set, initial_value=0),
                ttnn.SemaphoreDescriptor(id=SEM_X, core_type=ttnn.CoreType.WORKER, core_ranges=mm_set, initial_value=0),
            ]
            reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for d, cores in enumerate(plan["halves"]):
                sign = 1 if d == 0 else -1
                owners = [(p - sign * (1 + t)) % G for t in range(G)]
                for c in cores:
                    x, y = c["x"], c["y"]
                    reader_rt[x][y] = [w_addr, c["w"], c["col0"], arrival_addr]
                    compute_rt[x][y] = [c["h"], c["w"]]
                    pv = virt(*plan["ports"][(d, c["link"])])
                    # step-0 fill: the A sender (last core) of the other half's same grid row
                    yo = (1 - d) * plan["rows_half"] + (y - d * plan["rows_half"])
                    osend = virt(plan["used_cols"] - 1, yo)
                    writer_rt[x][y] = [
                        out_addr, c["h"], c["w"], c["row0"], c["col0"], pv.x, pv.y, c["slot"], arrival_addr, a_addr,
                    ] + [o * plan["Mb"] + c["row0"] for o in owners] + [osend.x, osend.y]
            reader = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_reader.cpp"),
                core_ranges=mm_set,
                compile_time_args=[nkb, Kt, CB_WEIGHT, w_rounds(Kt, plan["used_rows"], nkb), Nt, w_tile, C, W_LEAD,
                                   W_AHEAD, CB_ZERO] + w_ct + [CB_ARRIVAL, slot, G],
                runtime_args=reader_rt,
                defines=defines,
                config=dm("RISCV_1", NOC0),
            )
            compute = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_compute.cpp"),
                core_ranges=mm_set,
                compile_time_args=[CB_ACT, CB_WEIGHT, CB_ARRIVAL, CB_OUT, CB_ZERO, kb, nkb, slot, G, row_mop, C,
                                   k_rows, fill_p, fill_lag, fill_F, CB_PARK, CB_FILL_TOK, FILL_STEP],
                runtime_args=compute_rt,
                defines=defines,
                config=compute_config,
            )
            writer = ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_writer.cpp"),
                core_ranges=mm_set,
                compile_time_args=[
                    CB_ARRIVAL, CB_OUT, CB_STAGING, slot, G, o_tile, Nt, CB_MAILBOX, SEM_FREE, C, MAILBOX_STRIDE,
                    CB_ACT, kb, nkb, Kt, a_tile, n_steps_a, CB_WEIGHT, plan["used_cols"] - 1,
                ] + o_ct + a_ct + [1 if fill_p else 0, -(-fill_F // (kb // k_rows)), SEM_X, CB_FILL_TOK],
                runtime_args=writer_rt,
                defines=defines,
                config=dm("RISCV_0", NOC1),
            )
            a_mcast.attach(program, "a_mc", [writer], SEM_A_MCAST)  # A feed on the writer RISC (NoC1)
            w_mcast.attach(program, "w_mc", [reader], SEM_W_MCAST)

            port_rt = {dd: ttnn.RuntimeArgs() for dd in range(2)}
            for (d, l), (px, py) in plan["ports"].items():
                peer = peers[d]
                pn = node(peer)
                rv = virt(*plan["ports"][(1 - d, l)])  # the peer's port that sends to this chip
                words = []
                for c in sorted((c for c in plan["halves"][d] if c["link"] == l), key=lambda c: c["slot"]):
                    cv = virt(c["x"], c["y"])
                    words.append(cv.x | (cv.y << 8) | (c["h"] << 16) | (c["w"] << 24))
                assert len(words) == sum(1 for c in plan["halves"][d] if c["link"] == l)
                args = [ready_addr, arrival_addr, int(pn.mesh_id), int(pn.chip_id), rv.x, rv.y, len(words)] + words
                args += list(
                    ttnn.setup_fabric_connection(
                        mesh_device, node(coord), pn, links[(coord, d)][l], program, _core(px, py)
                    )
                )
                port_rt[d][px][py] = args
            # One port kernel per direction: its NoC is PORT_NOC[d].
            ports = [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "matmul_reduce_scatter_port.cpp"),
                    core_ranges=_crs(xy for (dd, _), xy in plan["ports"].items() if dd == d),
                    compile_time_args=[CB_STAGING, CB_ARRIVAL, slot, o_tile, (G - 1) * C, pkt_tiles, CB_MAILBOX, MAILBOX_STRIDE, SEM_FREE, C],
                    runtime_args=port_rt[d],
                    defines=defines,
                    config=dm("RISCV_0", PORT_NOC[d]),
                )
                for d in range(2)
            ]
            program.kernels = [reader, compute, writer] + ports
            r, c = coord
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(r, c), ttnn.MeshCoordinate(r, c))] = program
    return mesh_desc
