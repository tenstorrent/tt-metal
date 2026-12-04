# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a70: ring2's combine and the SP reduce-scatter after it as one ring program (MAGI2_R2_RS=1, default off).

Today: ring2_combine (W @ Y per token tile of all rows: [1, hl, n, d], ~1.29 ms per MoE layer at 10 s) writes every
device's partial sums, then the reduce-scatter (~1.76 ms) sums them over SP. Here the partial of a token tile is made
when the ring needs it (a48's v2 schedule, mhc_kernels/ring_rs_sched.hpp): shard s's tiles are cut into 2 RC parts
(RC forward, RC backward); at step k a device makes its partial of the part of shard r - 1 - k (forward) / r + 1 + k
(backward), plus the sum the previous device passed on, and passes the result on; step S - 1 is its own shard, the
final sum. The previous device's sum enters the combine's matmul as one more K tile with W = identity, so each step is
W @ Y + sum in the fp32 dest, rounded to bf16 once (the reduce-scatter adds bf16 partials: another rounding order).

Kernels: reader_r2rs.cpp / compute_r2rs.cpp / writer_r2rs.cpp on the work cores (everything but the sender column's
last 2 L cores), ring_rs_send.cpp (one core per link and direction, 16 KB ring buffer pages in CH-byte packets) and
ring_rs_gate.cpp (arrivals -> READY). The ring buffer ([hl * n / 32, 32 d] bf16 row-major, one page per token tile) and
the arrival slots live for the run (a peer may write into them before this device's program starts; they are reused a
layer later). Output [1, hl, R, d] bf16 TILE (written row-major, then tilized)."""

from __future__ import annotations

import os

import torch
import ttnn

from .mhc_mix import KERNEL_DIR, TILE

RS = {"on": os.environ.get("MAGI2_R2_RS", "0") == "1", "calls": 0, "parts": int(os.environ.get("MAGI2_R2_RS_PARTS", "4")),
      "send_k": int(os.environ.get("MAGI2_R2_RS_SENDK", "2")),
      # 1: the last step packs tiles straight into a TILE output (no row-major output + tilize)
      "tile": int(os.environ.get("MAGI2_R2_RS_TILE", "0")),
      # sender cores per link and direction (each its own fabric connection; ttnn's CCLs use several workers per link)
      "workers": int(os.environ.get("MAGI2_R2_RS_WORKERS", "1")),
      # a70 s22 split: the sender core's other RISC waits for the items and reads the pages (ring_rs_read.cpp); the
      # gate on its own core (one work core fewer). (workers > 1 hung: 256903)
      "split": int(os.environ.get("MAGI2_R2_RS_SPLIT", "0"))}  # fmt: skip
READY_SEM, DONE_SEM = 0, 1
CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT = 0, 1, 2, 3, 4, 16
BF16_TILE, F32_TILE = TILE * TILE * 2, TILE * TILE * 4

_STATE: dict = {}
_PROGS: dict = {}


def supported(layout, n: int, d: int, pack1: int) -> bool:
    if layout.sp < 2 or layout.ccl_manager.topology != ttnn.Topology.Ring or not pack1 or d != 256:
        return False
    r = n // layout.sp
    if RS["parts"] * (layout.sp - 1) > 32:  # per-direction done counters
        return False
    grid = layout.mesh_device.compute_with_storage_grid_size()
    return r % TILE == 0 and (r // TILE) >= 2 * RS["parts"] and grid.y > 2 * layout.ccl_manager.num_links * RS["workers"]


def _slots(mesh_device, gate: ttnn.CoreCoord, words: int) -> ttnn.Tensor:
    key = ("slots", id(mesh_device), words)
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


def _done(mesh_device, grid, nsend: int, split: int = 0) -> ttnn.Tensor:
    """Per-item done counters: [nsend, 32] uint32 in L1, one shard (row) per sender core (same address on each)."""
    key = ("done", id(mesh_device), nsend, split)
    t = _STATE.get(key)
    if t is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, grid.y - nsend - split),
                                                  ttnn.CoreCoord(grid.x - 1, grid.y - 1 - split))])  # fmt: skip
        t = _STATE[key] = ttnn.from_torch(
            torch.zeros(nsend, 32, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                            ttnn.ShardSpec(cores, [1, 32], ttnn.ShardOrientation.ROW_MAJOR)))  # fmt: skip
        ttnn.synchronize_device(mesh_device)
    return t


def _buf(mesh_device, rows: int, d: int) -> ttnn.Tensor:
    key = ("buf", id(mesh_device), rows, d)
    t = _STATE.get(key)
    if t is None:
        t = _STATE[key] = ttnn.allocate_tensor_on_device(ttnn.Shape([rows // TILE, TILE * d]), ttnn.bfloat16,
                                                          ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    return t


def _items(s: int, rc: int, ts: int, hl: int) -> list[int]:
    out = []
    for i in range(s * 2 * rc):
        p = i % (2 * rc)
        t0, t1 = p * ts // (2 * rc), (p + 1) * ts // (2 * rc)
        out.append(hl * (t1 - t0))
    return out


def combine_rs(layout, y: ttnn.Tensor, r2_all: ttnn.Tensor, tables, info: ttnn.Tensor, top_k: int) -> ttnn.Tensor:
    """ring2_combine + reduce_scatter(dim 2 over SP) -> [1, hl, R, d] bf16 TILE (this device's rows of the sum)."""
    from . import ring2

    mesh = layout.mesh_device
    s_ring, links = layout.sp, layout.ccl_manager.num_links
    cnt, ltab, p_chunks = tables[:3]
    (hl, pack1), n = ring2._heads(r2_all, top_k), r2_all.shape[2]
    d = y.shape[-1]
    r_rows = n // s_ring
    grid = mesh.compute_with_storage_grid_size()
    gate = ttnn.CoreCoord(grid.x - 1, grid.y - 1)
    rc, w = RS["parts"], RS["workers"]
    slots = _slots(mesh, gate, s_ring * 2 * rc * links * w)
    buf = _buf(mesh, hl * n, d)
    split = int(bool(RS["split"]))
    done = _done(mesh, grid, 2 * links * w, split)
    tile = int(bool(RS["tile"]))
    if tile:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, hl, r_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([hl * r_rows, d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, r2_all, cnt, ltab, info, buf, slots, done, out]
    key = ("r2rs", id(mesh), y.shape[0], d, hl, n, p_chunks, top_k, rc, RS["send_k"], pack1, tile, w, split,
           repr([str(t.memory_config()) for t in io]))  # fmt: skip
    hit = _PROGS.get(key)
    if hit is None:
        hit = _PROGS[key] = _build(layout, io, hl, n, d, p_chunks, top_k, rc, gate, pack1, tile, w, split)
    mesh_prog, per_prog = hit
    a = [t.buffer_address() for t in io]
    for (_, prog), r in zip(mesh_prog, per_prog):
        prog.kernels[0].common_runtime_args = a[:6] + [r]
        wk = prog.kernels[1]
        wk.common_runtime_args = [a[5], a[8], r, *wk.common_runtime_args[3:-1], a[7]]
        sk = prog.kernels[3]
        sk.common_runtime_args = [a[5], *sk.common_runtime_args[1:3], a[6], r, a[7]]
        gk = prog.kernels[4]
        gk.common_runtime_args = [a[6], *gk.common_runtime_args[1:]]
        if split:
            prog.kernels[5].common_runtime_args = list(sk.common_runtime_args)
    RS["calls"] += 1
    res = ttnn.generic_op(io, mesh_prog)
    if tile:
        return res
    tiled = ttnn.to_layout(ttnn.reshape(res, [1, hl, r_rows, d]), ttnn.TILE_LAYOUT)
    ttnn.deallocate(res)
    return tiled


def _build(layout, io, hl, n, d, p_chunks, top_k, rc, gate, pack1, tile=0, w=1, split=0):
    from . import ring2

    mesh = layout.mesh_device
    s_ring, links, sp_axis = layout.sp, layout.ccl_manager.num_links, layout.sp_axis
    y, r2_all, cnt, ltab, info, buf, slots, done, out = io
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    lw = links * w  # sender shares per direction: w workers per link
    nsend = 2 * lw
    ncores = gx * gy - nsend - split  # split: the gate (last core) on its own, the senders below it
    work = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 2, gy - 1)),
        ttnn.CoreRange(ttnn.CoreCoord(gx - 1, 0), ttnn.CoreCoord(gx - 1, gy - nsend - split - 1)),
    ])  # fmt: skip
    senders = [ttnn.CoreCoord(gx - 1, gy - nsend - split + i) for i in range(nsend)]
    send_cores = ttnn.CoreRangeSet([ttnn.CoreRange(senders[0], senders[-1])])
    gate_cores = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    dt = d // TILE
    t_tiles, ts = n // TILE, n // s_ring // TILE
    _, _, _, p2, lmax, ntmax = ring2._geometry(mesh, hl, n)
    assert p2 == p_chunks, (p2, p_chunks)
    maxt = sum(-(-m // ncores) for m in _items(s_ring, rc, ts, hl)) + 1
    slots_k = top_k + 1  # K tiles: the pairs (<= 32 k rows) + the sum
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    page = TILE * d * 2
    ch = next(c for c in (4096, 2048, 1024, 512) if c <= max_payload and page % c == 0)
    send_k = RS["send_k"]
    defines = ring2._defines(hl, n, t_tiles, p_chunks, lmax, ntmax, grid, top_k, s_ring, pack1) + [
        ("EX_SLOTS", str(slots_k)), ("EX_DZERO", "1"),
        ("RC_S", str(s_ring)), ("RC_C", str(rc)), ("RC_TS", str(ts)), ("RC_HL", str(hl)), ("RC_NC", str(ncores)),
        ("RC_GRID_Y", str(gy)), ("RC_READY_SEM", str(READY_SEM)), ("RC_DONE_SEM", str(DONE_SEM)),
        ("RC_L", str(links)), ("RC_LW", str(lw)), ("RC_TILEOUT", str(tile)), ("RC_MAXT", str(maxt)), ("RC_DT", str(dt)), ("RC_SEND_K", str(send_k))]  # fmt: skip

    def cb(index, pages, dtype, pg, cores=work):
        return ttnn.CBDescriptor(total_size=pages * pg, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=pg)])  # fmt: skip

    words = ring2.layout(hl)["words"]
    scr = 2 * (BF16_TILE + 512) + max(d * 2, F32_TILE) + 3 * 32 * top_k * 4 + hl * p_chunks * 512 + words * 4
    scr += maxt * 4 + 128
    cbs = [
        cb(CC_XRM, 2 * slots_k * dt, ttnn.bfloat16, BF16_TILE),
        cb(CC_W, 2 * slots_k, ttnn.float32, F32_TILE),
        cb(CC_META, 2, ttnn.uint32, 64),
        cb(CC_SCR, 1, ttnn.uint32, (scr + 63) // 64 * 64),
        cb(CC_X, slots_k * dt, ttnn.bfloat16, BF16_TILE),
        cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        cb(0, 2 * send_k, ttnn.bfloat16, page, cores=send_cores) if split else
        cb(0, 1, ttnn.bfloat16, 2 * send_k * page, cores=send_cores),
        cb(1, 1, ttnn.uint32, 192 * (2 * send_k * (page // ch) + 1), cores=send_cores),  # packet headers
    ]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, dt, y.shape[0]] + acc(y) + acc(r2_all) + acc(cnt) + acc(ltab)
    reader_ct += acc(info) + acc(buf)
    writer_ct = [CC_OUT, dt] + acc(buf) + acc(out)
    compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    send_ct = [DONE_SEM, ch] + acc(buf)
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

    def kd(src, cores, ct, common, config, rt=None, extra=()):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, src), core_ranges=cores,
                                     compile_time_args=ct, runtime_args=rt if rt is not None else ttnn.RuntimeArgs(),
                                     common_runtime_args=common, config=config, defines=defines + list(extra))  # fmt: skip

    rows, cols = tuple(mesh.shape)
    per_prog = []
    mesh_prog = ttnn.MeshProgramDescriptor()
    for i in range(rows):
        for j in range(cols):
            coord = ttnn.MeshCoordinate(i, j)
            r = coord[sp_axis]
            send_rt, read_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for k, core in enumerate(senders):
                send_rt[core.x][core.y] = [k // 2, k % 2]
                read_rt[core.x][core.y] = [k // 2, k % 2]
            kernels = [
                kd("reader_r2rs.cpp", work, reader_ct, [0] * 7, ttnn.ReaderConfigDescriptor()),
                kd("writer_r2rs.cpp", work, writer_ct, [0, 0, r, *sender_noc, 0], ttnn.WriterConfigDescriptor()),
                kd("compute_r2rs.cpp", work, compute_ct, [], compute_cfg),
                kd("ring_rs_send.cpp", send_cores, send_ct, [0, gate_noc.x, gate_noc.y, 0, r, 0],
                   ttnn.WriterConfigDescriptor(), rt=send_rt, extra=[("RS_SPLIT", str(split))]),
                kd("ring_rs_gate.cpp", gate_cores, gate_ct, [0, r, *corners, gate_noc.x, gate_noc.y],
                   ttnn.ReaderConfigDescriptor()),
            ]  # fmt: skip
            if split:
                kernels.append(kd("ring_rs_read.cpp", send_cores, send_ct, [0, gate_noc.x, gate_noc.y, 0, r, 0],
                                  ttnn.ReaderConfigDescriptor(), rt=read_rt))
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
            src = mesh.get_fabric_node_id(coord)
            for k, core in enumerate(senders):
                link, fwd = (k // 2) % links, k % 2 == 0
                peer = [coord[0], coord[1]]
                peer[sp_axis] = (peer[sp_axis] + (1 if fwd else -1)) % s_ring
                dst = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
                fabric = list(ttnn.setup_fabric_connection(mesh, src, dst, link, prog, core))
                prog.kernels[3].runtime_args[core.x][core.y].extend([1, *fabric, 0] if fwd else [0, 1, *fabric])
            prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
            mesh_prog[ttnn.MeshCoordinateRange(coord, coord)] = prog
            per_prog.append(r)
    return mesh_prog, per_prog
