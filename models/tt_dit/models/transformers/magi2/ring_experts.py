# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 routed experts with the x all-gather inside the expert program (a48, MAGI2_RING_EXPERTS=1, opt-in).

Today's MoE path gathers every device's x rows over the SP ring (all-gather of tiles, ~1.8 ms per MoE layer at 10 s),
untilizes the gathered rows (~0.9 ms), then runs the expert kernel (expert_kernel.routed_experts). Here one program
per device does both, as ring attention does with K / V:

- 2 * L sender cores (one per link and direction, the last cores of the grid's last column, mhc_kernels/ring_x_send.cpp)
  move the x shards around the ring, store and forward: each device sends its own rows (untilized locally, 1/8 of
  the untilize) to both neighbours, and forwards the shards it received on to the next device in the same direction
  up to half way round (each shard crosses each link once, as the all-gather's multicast does). Link l carries the
  pages q % L == l. After its pages of a shard, a sender increments that shard's arrival slot on the next device's
  gate core.
- the gate (mhc_kernels/ring_gate.cpp, the other RISC of one sender core) waits for the slots in this device's hop
  order r, r - 1, r + 1, r - 2, ..., clears them and counts the arrived shards into the READY semaphore of every core
  of the program.
- the expert cores (all the others) run the expert kernel in hops (reader_experts.cpp EX_RING): hop k is a deal of
  every expert's rows of shard s_k (from the routing index's per-chunk counts and prefixes), read once READY >= k.
  Each unit's rows keep their place in the expert's region, so y is the same as the expert kernel's: bit-identical
  rows, and combine_idx / the reduce-scatter after it are unchanged.

The x_all buffer (the gathered rows, PR rows per page) and the arrival slots (L1, the gate core) live for the run:
a peer may write into them as soon as it gets there, before this device's program starts (they are only reused a
layer later, after collectives every device joins). Only the lossless configuration (bf16 weights, HiFi4, FAST
kernel settings without DUO / JROT / stamps)."""

from __future__ import annotations

import os
import zlib

import torch
import ttnn

from . import expert_kernel
from .expert_kernel import (
    BF16_TILE,
    CB_CNT,
    CB_DN,
    CB_GU,
    CB_H,
    CB_IDX,
    CB_OUT,
    CB_PART,
    CB_PLAN,
    CB_X,
    CB_XRM,
    F32_TILE,
    IX_EC,
    TILE,
)
from .mhc_mix import KERNEL_DIR

# min_rows: rows per device below which the gathered path runs: each hop re-reads the weights of every expert with
# rows in that shard, so the ring pays up to S times the weight reads when experts get few rows per shard (512 rows
# per device: 4.43 vs 1.77 ms per MoE call, job 254651); at 10 s (14,496 rows) a hop's rows per expert (~340) are
# about one unit (mt 12 row tiles), as many weight reads as the gathered path's units
RING = {"on": os.environ.get("MAGI2_RING_EXPERTS", "0") == "1", "calls": 0,
        "min_rows": int(os.environ.get("MAGI2_RING_MIN_ROWS", "8192"))}
CB_RSCR = 10
READY_SEM = 0
# timing diagnostics only (wrong results): bit 1 the expert readers do not wait for arrivals, bit 2 no transfers
DIAG = {"v": 0}
# sender: pages per bank (2 banks; one flush per bank: 254704's sender flushed per packet)
SEND = {"k": int(os.environ.get("MAGI2_RING_SEND_K", "4"))}
ROW_BYTES = 512  # one bf16 row of d = 256

_STATE: dict = {}  # mesh id -> {"slots": tensor, "x_all": {shape: tensor}}
_PROGS: dict = {}


def supported(layout, x_local: ttnn.Tensor, wl: ttnn.Tensor, gu: ttnn.Tensor) -> bool:
    """Ring position count >= 2 on a ring topology, d = 256, R a multiple of 32, the lossless kernel settings."""
    c = expert_kernel.cfg()
    if layout.sp < 2 or layout.ccl_manager.topology != ttnn.Topology.Ring:
        return False
    if c["duo"] or c["jrot"] or c["stamp"] or c["diag"]:
        return False
    if gu.dtype != ttnn.bfloat16 or x_local.shape[-1] * 2 != ROW_BYTES:
        return False
    hl, n = wl.shape[1], wl.shape[2]
    return n % (layout.sp * TILE) == 0 and expert_kernel.index_supported(wl)


def _state(mesh_device, gate: ttnn.CoreCoord, s: int, links: int) -> dict:
    key = id(mesh_device)
    st = _STATE.get(key)
    if st is None:
        core = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
        slots = ttnn.from_torch(
            torch.zeros(1, 16 * ((s * links + 15) // 16), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(core, [1, 16 * ((s * links + 15) // 16)], ttnn.ShardOrientation.ROW_MAJOR),
            ),
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        st = _STATE[key] = {"slots": slots, "x_all": {}}
        ttnn.synchronize_device(mesh_device)
    return st


def _x_all(st: dict, mesh_device, rows: int, pr: int) -> ttnn.Tensor:
    shape = (rows // pr, pr * ROW_BYTES // 2)
    t = st["x_all"].get(shape)
    if t is None:
        t = st["x_all"][shape] = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
    return t


def _hop_order(r: int, s: int) -> list[int]:
    order = [r]
    d = 1
    while len(order) < s:
        a, b = (r - d) % s, (r + d) % s
        order.append(a)
        if len(order) < s and b != a:
            order.append(b)
        d += 1
    return order


def _sender_items(r: int, s: int, fwd: bool) -> list[int]:
    """Flattened (t, kind, own, ready) items of ring position r's forward / backward sender."""
    f = (s - 1) // 2
    hop = _hop_order(r, s)
    step = -1 if fwd else 1  # forward sender: own shard, then r - 1, r - 2, ... (they came from behind)
    items = []
    for j in range(f + (1 if s % 2 == 0 else 0)):
        t = (r + step * j) % s
        kind = 0 if j < f else (1 if fwd else 2)
        own = int(j == 0)
        items += [t, kind, own, 0 if own else hop.index(t)]
    return items


def routed_experts_ring(layout, x_local: ttnn.Tensor, x_row_index: ttnn.Tensor, counts: ttnn.Tensor, tables,
                        gu: ttnn.Tensor, dn: ttnn.Tensor, n: int, groups: int, hl: int) -> ttnn.Tensor:  # fmt: skip
    """x_local [hl * R, d] bf16 row-major (this device's rows of its head group), x_row_index / counts / tables from
    expert_kernel.routing_index of the all-to-all's routing weights (all n = S * R rows), gu / dn from
    expert_kernel.prepare_weights -> y [groups * n, d] bf16 row-major, the same rows as expert_kernel.routed_experts
    on the gathered x."""
    mesh = layout.mesh_device
    s_ring, links, sp_axis = layout.sp, layout.ccl_manager.num_links, layout.sp_axis
    d = x_local.shape[-1]
    r_rows = n // s_ring
    assert x_local.shape[0] == hl * r_rows and r_rows % TILE == 0, (x_local.shape, n, s_ring)
    cnt, ltab, p_chunks = tables[:3]
    c = expert_kernel.cfg()
    inter = dn.shape[0] // groups
    nb, mt_max, xrows, wcost, il = gu.shape[-1] // (2 * TILE), c["mt"], c["xrows"], c["wcost"], c["il"]
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    pr = next(v for v in (8, 4, 2, 1) if v * ROW_BYTES <= max_payload and r_rows % v == 0)
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    nsend = 2 * links
    assert gy > nsend and gx >= 2, (gx, gy, nsend)
    gate = ttnn.CoreCoord(gx - 1, gy - 1)
    st = _state(mesh, gate, s_ring, links)
    x_all = _x_all(st, mesh, hl * n, pr)
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([groups * n, d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [x_local, x_row_index, counts, gu, dn, x_all, cnt, ltab, st["slots"], y]
    key = ("ring", id(mesh), DIAG["v"], SEND["k"], groups, n, d, inter, nb, mt_max, xrows, wcost, il, pr, p_chunks, hl,
           tuple(sorted((k, v) for k, v in c.items())), expert_kernel._layouts(io))  # fmt: skip
    hit = _PROGS.get(key)
    if hit is None:
        hit = _PROGS[key] = _build(layout, io, groups, n, d, inter, nb, mt_max, xrows, wcost, il, c, hl, r_rows, pr,
                                   p_chunks, gate)  # fmt: skip
    mesh_prog, per_prog = hit
    addr = [t.buffer_address() for t in io]
    for (_, prog), r in zip(mesh_prog, per_prog):
        prog.kernels[0].common_runtime_args = addr[:8] + [r]
        prog.kernels[1].common_runtime_args = [y.buffer_address(), 0, dn.buffer_address()]
        sender = prog.kernels[3]
        sender.common_runtime_args = [addr[0], addr[5], *sender.common_runtime_args[2:4], addr[8]]
        gk = prog.kernels[4]
        gk.common_runtime_args = [addr[8], *gk.common_runtime_args[1:]]
    RING["calls"] += 1
    return ttnn.generic_op(io, mesh_prog)


def _build(layout, io, groups, n, d, inter, nb, mt_max, xrows, wcost, il, c, hl, r_rows, pr, p_chunks, gate):
    mesh = layout.mesh_device
    s_ring, links, sp_axis = layout.sp, layout.ccl_manager.num_links, layout.sp_axis
    x_local, x_row_index, counts, gu, dn, x_all, cnt, ltab, slots, y = io
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    nsend = 2 * links
    ncores = gx * gy - nsend  # expert cores: ids x * gy + y below this (the senders are the last ids)
    expert_cores = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 2, gy - 1)),
        ttnn.CoreRange(ttnn.CoreCoord(gx - 1, 0), ttnn.CoreCoord(gx - 1, gy - nsend - 1)),
    ])  # fmt: skip
    senders = [ttnn.CoreCoord(gx - 1, gy - nsend + i) for i in range(nsend)]
    send_cores = ttnn.CoreRangeSet([ttnn.CoreRange(senders[0], senders[-1])])
    gate_cores = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    dt, ht = d // TILE, inter // TILE
    plan_cap = groups + 64
    plan_bytes = (4 * (1 + 4 * plan_cap + 2) + 63) // 64 * 64
    t_tiles = n // TILE
    defines = [
        ("EX_G", str(groups)), ("EX_N", str(n)), ("EX_DT", str(dt)), ("EX_NB", str(nb)), ("EX_J", str(ht // nb)),
        ("EX_MTMAX", str(mt_max)), ("EX_NCORES", str(ncores)), ("EX_GRID_Y", str(gy)),
        ("EX_PLAN_CAP", str(plan_cap)), ("EX_IDX_BYTES", str(groups * n * 4)), ("EX_WCOST", str(wcost)),
        ("EX_IL", str(il)), ("EX_NOACT", str(c["noact"])), ("EX_XN", str(hl * n)), ("EX_WTILE", str(BF16_TILE)),
        ("EX_DIAG", "0"), ("EX_ACTFN", str(c["act"])), ("EX_ROWMOP", str(c["rowmop"])), ("EX_STAMP", "0"),
        ("EX_ROT", str(c["rot"])), ("EX_JROT", "0"), ("EX_DNW", str(c["dnw"])), ("EX_ACTMATH", str(c["actmath"])),
        ("EX_WAUTO", str(c["wauto"])), ("EX_GALLOP", str(c["gallop"])), ("EX_INVAL", str(c["inval"])),
        ("EX_FENCE", str(c["fence"])), ("EX_DZERO", str(c["dzero"])), ("EX_DUO", "0"), ("EX_SCATTER", "0"),
        # ring
        ("EX_RING", str(s_ring)), ("EX_PR", str(pr)), ("EX_R", str(r_rows)), ("EX_IXP", str(p_chunks)),
        ("EX_IXT", str(t_tiles)), ("EX_TS", str(r_rows // TILE)), ("EX_HL", str(hl)),
        ("EX_READY_SEM", str(READY_SEM)), ("EX_RSCR", str(CB_RSCR)), ("EX_PLAN_BYTES", str(plan_bytes)),
        ("EX_RDIAG", str(DIAG["v"])),
    ]  # fmt: skip
    assert groups == hl * IX_EC, (groups, hl)

    def cb(index, pages, dtype, page, cores=expert_cores):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

    def rounded(nbytes):
        return (nbytes + 63) // 64 * 64

    gu_tiles, dn_tiles = dt * 2 * nb, nb * dt
    scr_words = hl * p_chunks * 32 + hl * (s_ring - 1) * 32 + groups * (s_ring + 1) + groups
    page_bytes = pr * ROW_BYTES
    cbs = [
        cb(CB_XRM, xrows * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_GU, c["wbuf"] * gu_tiles, ttnn.bfloat16, BF16_TILE),
        cb(CB_DN, c["wbuf"] * dn_tiles, ttnn.bfloat16, BF16_TILE),
        cb(CB_X, mt_max * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_H, (2 if il else 1) * mt_max * nb, ttnn.bfloat16, BF16_TILE),
        cb(CB_PART, mt_max * dt, ttnn.float32, F32_TILE),
        cb(CB_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_PLAN, s_ring, ttnn.uint32, plan_bytes),
        cb(CB_CNT, 1, ttnn.uint32, rounded(4 * groups)),
        cb(CB_IDX, 1, ttnn.uint32, rounded(4 * mt_max * TILE + 128)),
        cb(CB_RSCR, 1, ttnn.uint32, rounded(4 * scr_words)),
        cb(0, 2 * SEND["k"], ttnn.bfloat16, page_bytes, cores=send_cores),
        cb(1, 1, ttnn.uint32, 192 * (2 * SEND["k"] + 1), cores=send_cores),  # packet headers
    ]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    reader_ct = [CB_XRM, CB_GU, CB_DN, CB_PLAN, CB_CNT, CB_IDX] + acc(x_local) + acc(x_row_index) + acc(counts)
    reader_ct += acc(gu) + acc(dn) + acc(x_all) + acc(cnt) + acc(ltab)
    writer_ct = [CB_OUT, CB_PLAN, 9, CB_DN] + acc(dn) + acc(y)
    compute_ct = [CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_OUT, CB_PLAN]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes
    qs = r_rows // pr
    send_ct = [hl * qs, qs, n // pr, pr, ROW_BYTES, links, READY_SEM] + acc(x_local) + acc(x_all)
    gate_noc = mesh.worker_core_from_logical_core(gate)
    corners = []
    for lo, hi in (((0, 0), (gx - 2, gy - 1)), ((gx - 1, 0), (gx - 1, gy - 2))):
        a = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*lo))
        b = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*hi))
        corners += [a.x, a.y, b.x, b.y]
    gate_ct = [s_ring, links, READY_SEM, (gx - 1) * gy, gy - 1]
    semaphores = [ttnn.SemaphoreDescriptor(id=READY_SEM, core_ranges=all_cores, initial_value=0)]

    def kd(src, cores, ct, common, config, rt=None, defs=None):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, src), core_ranges=cores,
                                     compile_time_args=ct, runtime_args=rt if rt is not None else ttnn.RuntimeArgs(),
                                     common_runtime_args=common, config=config, defines=defs or [])  # fmt: skip

    rows, cols = tuple(mesh.shape)
    per_prog = []
    mesh_prog = ttnn.MeshProgramDescriptor()
    for i in range(rows):
        for j in range(cols):
            coord = ttnn.MeshCoordinate(i, j)
            r = coord[sp_axis]
            send_rt = ttnn.RuntimeArgs()
            for k, core in enumerate(senders):
                link, fwd = k // 2, k % 2 == 0
                items = _sender_items(r, s_ring, fwd)
                send_rt[core.x][core.y] = [link, len(items) // 4, *items]
            kernels = [
                kd("reader_experts.cpp", expert_cores, reader_ct, [0] * 9, ttnn.ReaderConfigDescriptor(),
                   defs=defines),
                kd("writer_experts.cpp", expert_cores, writer_ct, [0] * 3, ttnn.WriterConfigDescriptor(),
                   defs=defines),
                kd("compute_experts.cpp", expert_cores, compute_ct, [], compute_cfg, defs=defines),
                kd("ring_x_send.cpp", send_cores, send_ct, [0, 0, gate_noc.x, gate_noc.y, 0],
                   ttnn.WriterConfigDescriptor(), rt=send_rt,
                   defs=[("RDIAG", str(DIAG["v"])), ("SEND_K", str(SEND["k"]))]),
                kd("ring_gate.cpp", gate_cores, gate_ct, [0, r, *corners, gate_noc.x, gate_noc.y],
                   ttnn.ReaderConfigDescriptor(), defs=[("RDIAG", str(DIAG["v"]))]),
            ]  # fmt: skip
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
            src = mesh.get_fabric_node_id(coord)
            for k, core in enumerate(senders):
                link, fwd = k // 2, k % 2 == 0
                peer = [coord[0], coord[1]]
                peer[sp_axis] = (peer[sp_axis] + (1 if fwd else -1)) % s_ring
                dst = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
                fabric = list(ttnn.setup_fabric_connection(mesh, src, dst, link, prog, core))
                prog.kernels[3].runtime_args[core.x][core.y].extend([1, *fabric, 0] if fwd else [0, 1, *fabric])
            prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
            mesh_prog[ttnn.MeshCoordinateRange(coord, coord)] = prog
            per_prog.append(r)  # (the descriptor iterates its programs in insertion order)
    return mesh_prog, per_prog


# ---- v2 (NOT WIRED INTO THE MODEL): the combine and the reduce-scatter as one ring program. First run (job 254743):
# wrong values (inf; likely the sum's copy into dest under the matmul's reversed source order) and slower than
# combine_idx + reduce-scatter (34.94 vs 34.60 ms per MoE call at 14,496 rows, 4.84 vs 4.43 at 512): each item's
# sum must reach the next device before its next step, so with 2 x 2 parts in flight the steps serialize compute and
# transfer. Kept for reference only (unhooked; commit 70c3aafa had the model hook and its test).
#
# combine_idx's dense combine (W @ Y per token tile) per item of ring_combine_sched.hpp: the partial sum of a part of
# shard s starts at s + 1 (forward parts) / s - 1 (backward parts), each device adds its experts' combine of the
# part's tokens to the sum it received and passes it on, and the shard's own device adds the last term into the
# output. 2 * RC parts per shard (RC per direction) keep several sums in flight per link. Sums are carried in bf16
# (as the reduce-scatter's partials): another summation order than combine + reduce-scatter (not bit-identical).
# The ring buffer ([hl * n, d] TILE, every device's partial sums in place) and the arrival slots live for the run.

COMBINE = {"on": os.environ.get("MAGI2_RING_COMBINE", "0") == "1",
           "parts": int(os.environ.get("MAGI2_RING_PARTS", "2")), "calls": 0}
CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_SUM, CC_OUT = 0, 1, 2, 3, 4, 5, 16
DONE_SEM = 1


def _slots(mesh_device, gate: ttnn.CoreCoord, words: int, tag: str) -> ttnn.Tensor:
    key = (id(mesh_device), tag, words)
    t = _STATE.get(key)
    if t is None:
        words = 16 * ((words + 15) // 16)
        core = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
        t = _STATE[key] = ttnn.from_torch(
            torch.zeros(1, words, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                            ttnn.ShardSpec(core, [1, words], ttnn.ShardOrientation.ROW_MAJOR)))  # fmt: skip
        ttnn.synchronize_device(mesh_device)
    return t


def _persistent(mesh_device, shape, layout, tag: str) -> ttnn.Tensor:
    key = (id(mesh_device), tag, tuple(shape))
    t = _STATE.get(key)
    if t is None:
        t = _STATE[key] = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), ttnn.bfloat16, layout, mesh_device,
                                                          ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    return t


def combine_supported(layout, wl: ttnn.Tensor, tables) -> bool:
    c = expert_kernel.cfg()
    n = wl.shape[2]
    return (COMBINE["on"] and len(tables) > 3 and bool(c["cdense"]) and bool(c["cmask"]) and layout.sp >= 2
            and layout.ccl_manager.topology == ttnn.Topology.Ring and (n // layout.sp) % TILE == 0
            and (n // layout.sp // TILE) >= 2 * COMBINE["parts"])  # fmt: skip


def combine_ring(layout, y: ttnn.Tensor, wl: ttnn.Tensor, tables, slots_k: int) -> ttnn.Tensor:
    """y [groups * n, d] bf16 row-major (the routed expert rows), wl [1, hl, n, 32] fp32 TILE, tables from
    expert_kernel.routing_index (with the mask rows) -> [1, hl, R, d] bf16 TILE: this device's rows of the sum over
    every device's experts (= reduce_scatter(combine_idx(...)), summed in another order)."""
    mesh = layout.mesh_device
    s_ring, links = layout.sp, layout.ccl_manager.num_links
    cnt, ltab, p_chunks, mtab = tables[0], tables[1], tables[2], tables[3]
    hl, n = wl.shape[1], wl.shape[2]
    d = y.shape[-1]
    r_rows = n // s_ring
    grid = mesh.compute_with_storage_grid_size()
    gate = ttnn.CoreCoord(grid.x - 1, grid.y - 1)
    rc = COMBINE["parts"]
    slots = _slots(mesh, gate, s_ring * 2 * rc * links, "combine")
    buf = _persistent(mesh, [1, 1, hl * n, d], ttnn.TILE_LAYOUT, "combine_buf")
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, hl, r_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, wl, cnt, ltab, mtab, buf, slots, out]
    key = ("ring_combine", id(mesh), y.shape[0], d, hl, n, p_chunks, slots_k, rc, expert_kernel._layouts(io))
    hit = _PROGS.get(key)
    if hit is None:
        hit = _PROGS[key] = _build_combine(layout, io, hl, n, d, p_chunks, slots_k, rc, gate)
    mesh_prog, per_prog = hit
    a = [t.buffer_address() for t in io]
    for (_, prog), r in zip(mesh_prog, per_prog):
        prog.kernels[0].common_runtime_args = a[:6] + [r]
        wk = prog.kernels[1]
        wk.common_runtime_args = [a[5], a[7], r, *wk.common_runtime_args[3:]]
        sk = prog.kernels[3]
        sk.common_runtime_args = [a[5], *sk.common_runtime_args[1:3], a[6], r]
        gk = prog.kernels[4]
        gk.common_runtime_args = [a[6], *gk.common_runtime_args[1:]]
    COMBINE["calls"] += 1
    return ttnn.generic_op(io, mesh_prog)


def _build_combine(layout, io, hl, n, d, p_chunks, slots_k, rc, gate):
    mesh = layout.mesh_device
    s_ring, links, sp_axis = layout.sp, layout.ccl_manager.num_links, layout.sp_axis
    y, wl, cnt, ltab, mtab, buf, slots, out = io
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    nsend = 2 * links
    ncores = gx * gy - nsend
    work = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 2, gy - 1)),
        ttnn.CoreRange(ttnn.CoreCoord(gx - 1, 0), ttnn.CoreCoord(gx - 1, gy - nsend - 1)),
    ])  # fmt: skip
    senders = [ttnn.CoreCoord(gx - 1, gy - nsend + i) for i in range(nsend)]
    send_cores = ttnn.CoreRangeSet([ttnn.CoreRange(senders[0], senders[-1])])
    gate_cores = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    dt, t_tiles, ts = d // TILE, n // TILE, n // s_ring // TILE
    defines = [("IX_T", str(t_tiles)), ("IX_P", str(p_chunks)), ("IX_N", str(n)), ("EX_SLOTS", str(slots_k)),
               ("RC_S", str(s_ring)), ("RC_C", str(rc)), ("RC_TS", str(ts)), ("RC_HL", str(hl)),
               ("RC_NC", str(ncores)), ("RC_GRID_Y", str(gy)), ("RC_READY_SEM", str(READY_SEM)),
               ("RC_DONE_SEM", str(DONE_SEM)), ("RC_L", str(links)),
               ("EX_FENCE", str(expert_kernel.cfg()["fence"]))]  # fmt: skip

    def cb(index, pages, dtype, page, cores=work):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

    scr = (F32_TILE + 256) + F32_TILE + 3 * 32 * slots_k * 4 + p_chunks * 128 + 128
    cbs = [
        cb(CC_XRM, 2 * slots_k * dt, ttnn.bfloat16, BF16_TILE),
        cb(CC_W, 2 * slots_k, ttnn.float32, F32_TILE),
        cb(CC_META, 2, ttnn.uint32, 64),
        cb(CC_SCR, 1, ttnn.uint32, (scr + 63) // 64 * 64),
        cb(CC_X, slots_k * dt, ttnn.bfloat16, BF16_TILE),
        cb(CC_SUM, 2 * dt, ttnn.bfloat16, BF16_TILE),
        cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        cb(0, 2 * dt, ttnn.bfloat16, BF16_TILE, cores=send_cores),
    ]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, dt, y.shape[0], CC_SUM] + acc(y) + acc(wl) + acc(cnt) + acc(ltab)
    reader_ct += acc(buf)
    compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt, CC_SUM]
    writer_ct = [CC_OUT, dt] + acc(buf) + acc(out)
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    send_ct = [dt, DONE_SEM] + acc(buf)
    gate_noc = mesh.worker_core_from_logical_core(gate)
    corners = []
    for lo, hi in (((0, 0), (gx - 2, gy - 1)), ((gx - 1, 0), (gx - 1, gy - 2))):
        p0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*lo))
        p1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*hi))
        corners += [p0.x, p0.y, p1.x, p1.y]
    sender_noc = []  # forward senders (one per link), then backward
    for fwd in (True, False):
        for k, core in enumerate(senders):
            if (k % 2 == 0) == fwd:
                c = mesh.worker_core_from_logical_core(core)
                sender_noc += [c.x, c.y]
    gate_ct = [READY_SEM, (gx - 1) * gy, gy - 1]
    semaphores = [ttnn.SemaphoreDescriptor(id=READY_SEM, core_ranges=all_cores, initial_value=0),
                  ttnn.SemaphoreDescriptor(id=DONE_SEM, core_ranges=all_cores, initial_value=0)]  # fmt: skip

    def kd(src, cores, ct, common, config, rt=None):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, src), core_ranges=cores,
                                     compile_time_args=ct, runtime_args=rt if rt is not None else ttnn.RuntimeArgs(),
                                     common_runtime_args=common, config=config, defines=defines)  # fmt: skip

    rows, cols = tuple(mesh.shape)
    per_prog = []
    mesh_prog = ttnn.MeshProgramDescriptor()
    for i in range(rows):
        for j in range(cols):
            coord = ttnn.MeshCoordinate(i, j)
            r = coord[sp_axis]
            send_rt = ttnn.RuntimeArgs()
            for k, core in enumerate(senders):
                send_rt[core.x][core.y] = [k // 2, k % 2]
            kernels = [
                kd("reader_ring_combine.cpp", work, reader_ct, [0] * 7, ttnn.ReaderConfigDescriptor()),
                kd("writer_ring_combine.cpp", work, writer_ct, [0, 0, r, *sender_noc], ttnn.WriterConfigDescriptor()),
                kd("compute_ring_combine.cpp", work, compute_ct, [], compute_cfg),
                kd("ring_sum_send.cpp", send_cores, send_ct, [0, gate_noc.x, gate_noc.y, 0, r],
                   ttnn.WriterConfigDescriptor(), rt=send_rt),
                kd("ring_sum_gate.cpp", gate_cores, gate_ct, [0, r, *corners, gate_noc.x, gate_noc.y],
                   ttnn.ReaderConfigDescriptor()),
            ]  # fmt: skip
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
            src = mesh.get_fabric_node_id(coord)
            for k, core in enumerate(senders):
                link, fwd = k // 2, k % 2 == 0
                peer = [coord[0], coord[1]]
                peer[sp_axis] = (peer[sp_axis] + (1 if fwd else -1)) % s_ring
                dst = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
                fabric = list(ttnn.setup_fabric_connection(mesh, src, dst, link, prog, core))
                prog.kernels[3].runtime_args[core.x][core.y].extend([1, *fabric, 0] if fwd else [0, 1, *fabric])
            prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
            mesh_prog[ttnn.MeshCoordinateRange(coord, coord)] = prog
            per_prog.append(r)
    return mesh_prog, per_prog
