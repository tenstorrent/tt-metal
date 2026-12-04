# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a70: the ring2 routed experts with the x all-gather inside the expert program (MAGI2_R2_RING=1).

a48's ring experts (MAGI2_RING_EXPERTS, session 17, rejected then because the busiest device's wait stayed) on the
a58 ring2 block, whose per-call balance removed that wait. ring2 today gathers every device's x rows over the SP ring
(tile all-gather, ~1.84 ms per MoE layer at 10 s), untilizes the gathered rows (~0.81 ms), then runs the expert kernel.
Here one program per device does all three, as ring attention does with K / V:

- 2 * L sender cores (one per link and direction, the last cores of the grid's last column, mhc_kernels/ring_x_send.cpp)
  move the x shards around the ring, store and forward: each device sends its own rows (untilized locally: 1 / 8 of the
  untilize) to both neighbours and forwards the shards it received on, up to half way round (each shard crosses each
  link once). Link l carries the pages q % L == l. After its pages of a shard, a sender increments that shard's
  arrival slot on the next device's gate core.
- the gate (mhc_kernels/ring_gate.cpp, the other RISC of one sender core) waits for the slots in this device's hop
  order r, r - 1, r + 1, r - 2, ..., clears them and counts the arrived shards into the READY semaphore of every core.
- the expert cores (all the others) run the ring2 expert kernel in hops (reader_experts.cpp EX_RING): hop k is a deal
  of every local expert's rows of shard s_k (the ring2 gather's per-expert shard offsets, ring2_index(soff=True)),
  read once READY >= k. Each unit's rows keep their place in the expert's dense y rows, so y is the same as the
  expert kernel's on the gathered x: bit-identical, and ring2_combine / the reduce-scatter after it are unchanged.

The x_all buffer (the gathered rows, PR rows per page) and the arrival slots (L1, the gate core) live for the run: a
peer may write into them as soon as it gets there, before this device's program starts (they are reused a layer
later, after the reduce-scatter every SP device joins). Lossless configuration only (bf16 weights, HiFi4)."""

from __future__ import annotations

import os

import torch
import ttnn

from . import expert_kernel
from .expert_kernel import BF16_TILE, CB_CNT, CB_DN, CB_GU, CB_H, CB_IDX, CB_OUT, CB_PART, CB_PLAN, CB_X, CB_XRM, CB_YBASE, F32_TILE, TILE
from .mhc_mix import KERNEL_DIR

# wauto: the per-hop deal's EX_WAUTO (-1: the expert kernel's; 0: one budget search per hop instead of two)
RING = {"on": os.environ.get("MAGI2_R2_RING", "0") == "1", "calls": 0,
        "wauto": int(os.environ.get("MAGI2_R2_RING_WAUTO", "-1")),
        # fast: k > 0 = the per-hop deals without a budget search (one pass at the lower bound + k - 1 row tiles,
        # experts_plan::make_plan_fast); 0: the searched deal
        "fast": int(os.environ.get("MAGI2_R2_RING_FAST", "0")),
        # late: experts with at most this many row tiles in all run whole in the last hop (0: every expert per hop)
        "late": int(os.environ.get("MAGI2_R2_RING_LATE", "0")),
        # hopg: hop groups, bit k (k >= 1) = hop k starts a new deal (one deal over several shards: one weight read
        # per expert and deal); 0xFE: a deal per hop. 10 = {0}, {1, 2}, {3 .. 7}
        "hopg": int(os.environ.get("MAGI2_R2_RING_HOPG", str(0xFE)), 0)}
CB_WSOFF = 12
CB_RSCR = 11
READY_SEM = 0
SEND = {"k": int(os.environ.get("MAGI2_RING_SEND_K", "4")),  # sender: pages per bank (2 banks)
        # a70 s22: sender cores per link and direction (each its own fabric connection; one core moved ~12 GB/s).
        # Untested: ring_rs's equivalent (MAGI2_R2_RS_WORKERS=2) hung (256903), likely one worker connection per link
        # and direction without the fabric mux; keep 1
        "workers": int(os.environ.get("MAGI2_R2_RING_WORKERS", "1")),
        # a70 s22 split: the sender core's other RISC reads the pages (ring_x_read.cpp) while the sender writes them
        # to the fabric; the gate moves to its own core (one expert core fewer)
        "split": int(os.environ.get("MAGI2_R2_RING_SPLIT", "0"))}
ROW_BYTES = 512  # one bf16 row of d = 256
SLOTS = 64  # ring2 local slots per head

_STATE: dict = {}  # mesh id -> {"slots": tensor, "x_all": {shape: tensor}}
_PROGS: dict = {}


def supported(layout, x_heads: ttnn.Tensor, gu: ttnn.Tensor, fidelity) -> bool:
    c = expert_kernel.cfg()
    if layout.sp < 2 or layout.ccl_manager.topology != ttnn.Topology.Ring:
        return False
    if c["duo"] or c["jrot"] or c["stamp"] or c["diag"] or c["il"] or fidelity is not None:
        return False
    if gu.dtype != ttnn.bfloat16 or x_heads.shape[-1] * 2 != ROW_BYTES:
        return False
    grid = layout.mesh_device.compute_with_storage_grid_size()
    return x_heads.shape[2] % TILE == 0 and grid.y > 2 * layout.ccl_manager.num_links * SEND["workers"]


def _state(mesh_device, gate: ttnn.CoreCoord, s: int, links: int) -> dict:
    key = id(mesh_device)
    st = _STATE.get(key)
    if st is None:
        core = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
        words = 16 * ((s * max(links, 8) + 15) // 16)  # (room for up to 8 sender shares per direction)
        slots = ttnn.from_torch(
            torch.zeros(1, words, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                            ttnn.ShardSpec(core, [1, words], ttnn.ShardOrientation.ROW_MAJOR)))  # fmt: skip
        st = _STATE[key] = {"slots": slots, "x_all": {}}
        ttnn.synchronize_device(mesh_device)
    return st


def _x_all(st: dict, mesh_device, rows: int, pr: int) -> ttnn.Tensor:
    shape = (rows // pr, pr * ROW_BYTES // 2)
    t = st["x_all"].get(shape)
    if t is None:
        t = st["x_all"][shape] = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    return t


def release() -> None:
    """Free the persistent buffers (x_all, slots)."""
    for st in _STATE.values():
        for t in st["x_all"].values():
            ttnn.deallocate(t)
        ttnn.deallocate(st["slots"])
    _STATE.clear()


def _hop_order(r: int, s: int) -> list[int]:
    order, d = [r], 1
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


def routed_experts_ring(layout, x_heads: ttnn.Tensor, xri: ttnn.Tensor, info: ttnn.Tensor, soff: ttnn.Tensor,
                        gu: ttnn.Tensor, dn: ttnn.Tensor, n: int, y_rows: int) -> ttnn.Tensor:  # fmt: skip
    """x_heads [1, hl, R, d] bf16 TILE (this device's rows), xri / info / soff from ring2.ring2_index(soff=True), gu /
    dn the ring2 expert weights -> y [y_rows, d] bf16 row-major: the same rows as expert_kernel.routed_experts(...,
    info=info) on the gathered x."""
    mesh = layout.mesh_device
    s_ring, links = layout.sp, layout.ccl_manager.num_links
    hl, r_rows, d = x_heads.shape[1], x_heads.shape[2], x_heads.shape[3]
    assert n == s_ring * r_rows and r_rows % TILE == 0, (n, s_ring, r_rows)
    groups = hl * SLOTS
    x_local = ttnn.reshape(ttnn.to_layout(x_heads, ttnn.ROW_MAJOR_LAYOUT), [hl * r_rows, d])
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    pr = next(v for v in (8, 4, 2, 1) if v * ROW_BYTES <= max_payload and r_rows % v == 0)
    grid = mesh.compute_with_storage_grid_size()
    gate = ttnn.CoreCoord(grid.x - 1, grid.y - 1)
    st = _state(mesh, gate, s_ring, links * SEND["workers"])
    x_all = _x_all(st, mesh, hl * n, pr)
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([y_rows, d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [x_local, xri, info, gu, dn, x_all, soff, st["slots"], y]
    c = expert_kernel.cfg()
    if RING["wauto"] >= 0:
        c = {**c, "wauto": RING["wauto"]}
    key = ("r2ring", id(mesh), SEND["k"], SEND["workers"], SEND["split"], RING["fast"], RING["late"], RING["hopg"], groups, n, d, y_rows, pr, hl, info.shape[-1],
           tuple(sorted((k, v) for k, v in c.items())), expert_kernel._layouts(io))  # fmt: skip
    hit = _PROGS.get(key)
    if hit is None:
        hit = _PROGS[key] = _build(layout, io, groups, n, d, hl, r_rows, pr, gate, c)
    mesh_prog, per_prog = hit
    addr = [t.buffer_address() for t in io]
    for (_, prog), r in zip(mesh_prog, per_prog):
        prog.kernels[0].common_runtime_args = addr[:7] + [r]
        prog.kernels[1].common_runtime_args = [y.buffer_address(), 0, dn.buffer_address(), info.buffer_address(),
                                               soff.buffer_address(), r]
        sender = prog.kernels[3]
        sender.common_runtime_args = [addr[0], addr[5], *sender.common_runtime_args[2:4], addr[7]]
        gk = prog.kernels[4]
        gk.common_runtime_args = [addr[7], *gk.common_runtime_args[1:]]
        if SEND["split"]:
            prog.kernels[5].common_runtime_args = [addr[0], addr[5]]
    RING["calls"] += 1
    out = ttnn.generic_op(io, mesh_prog)
    ttnn.deallocate(x_local)
    return out


def _build(layout, io, groups, n, d, hl, r_rows, pr, gate, c):
    from . import ring2

    mesh = layout.mesh_device
    s_ring, links, sp_axis = layout.sp, layout.ccl_manager.num_links, layout.sp_axis
    x_local, xri, info, gu, dn, x_all, soff, slots, y = io
    inter = dn.shape[0] // groups
    nb, mt_max, xrows, wcost = gu.shape[-1] // (2 * TILE), c["mt"], c["xrows"], c["wcost"]
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    lw = links * SEND["workers"]  # sender shares per direction
    nsend = 2 * lw
    split = int(bool(SEND["split"]))  # split: the gate (last core) on its own, the senders just below it
    ncores = gx * gy - nsend - split  # expert cores: ids x * gy + y below this (senders / gate are the last ids)
    expert_cores = ttnn.CoreRangeSet([
        ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 2, gy - 1)),
        ttnn.CoreRange(ttnn.CoreCoord(gx - 1, 0), ttnn.CoreCoord(gx - 1, gy - nsend - split - 1)),
    ])  # fmt: skip
    senders = [ttnn.CoreCoord(gx - 1, gy - nsend - split + i) for i in range(nsend)]
    send_cores = ttnn.CoreRangeSet([ttnn.CoreRange(senders[0], senders[-1])])
    gate_cores = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    dt, ht = d // TILE, inter // TILE
    plan_cap = groups + 64
    hopg = RING["hopg"] & ((1 << s_ring) - 1) & ~1
    nplan = 1 + bin(hopg).count("1")
    plan_bytes = (4 * (1 + 4 * plan_cap + 2) + 63) // 64 * 64
    info_bytes = info.shape[-1] * 4
    defines = [
        ("EX_G", str(groups)), ("EX_N", str(n)), ("EX_DT", str(dt)), ("EX_NB", str(nb)), ("EX_J", str(ht // nb)),
        ("EX_MTMAX", str(mt_max)), ("EX_NCORES", str(ncores)), ("EX_GRID_Y", str(gy)),
        ("EX_PLAN_CAP", str(plan_cap)), ("EX_IDX_BYTES", str(groups * n * 4)), ("EX_WCOST", str(wcost)),
        ("EX_IL", "0"), ("EX_NOACT", "0"), ("EX_XN", str(hl * n)), ("EX_XPACK", "1"), ("EX_WTILE", str(BF16_TILE)),
        ("EX_DIAG", "0"), ("EX_ACTFN", str(c["act"])), ("EX_ROWMOP", str(c["rowmop"])), ("EX_STAMP", "0"),
        ("EX_ROT", str(c["rot"])), ("EX_JROT", "0"), ("EX_DNW", str(c["dnw"])), ("EX_ACTMATH", str(c["actmath"])),
        ("EX_WAUTO", str(c["wauto"])), ("EX_GALLOP", str(c["gallop"])), ("EX_INVAL", str(c["inval"])),
        ("EX_FENCE", str(c["fence"])), ("EX_DZERO", str(c["dzero"])), ("EX_DUO", "0"), ("EX_SCATTER", "0"),
        ("EX_YBASE", "1"), ("EX_YBASE_OFF", str(ring2.layout(hl)["base"])), ("EX_YBASE_BYTES", str(info_bytes)),
        ("EX_YBASE_CB", str(CB_YBASE)),
        # ring
        ("EX_FASTPLAN", str(RING["fast"])), ("EX_LATE", str(RING["late"])), ("EX_RING", str(s_ring)), ("EX_PR", str(pr)), ("EX_R", str(r_rows)), ("EX_SLOTSH", str(SLOTS)),
        ("EX_READY_SEM", str(READY_SEM)), ("EX_RSCR", str(CB_RSCR)), ("EX_PLAN_BYTES", str(plan_bytes)),
        ("EX_HOPG", str(hopg)), ("EX_NPLAN", str(nplan)), ("EX_WSOFF_CB", str(CB_WSOFF)),
    ]  # fmt: skip

    def cb(index, pages, dtype, page, cores=expert_cores):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

    def rounded(nbytes):
        return (nbytes + 63) // 64 * 64

    gu_tiles, dn_tiles = dt * 2 * nb, nb * dt
    cnt_w = (groups + 15) // 16 * 16
    scr_words = cnt_w + groups * 16 + groups
    page_bytes = pr * ROW_BYTES
    cbs = [
        cb(CB_XRM, xrows * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_GU, c["wbuf"] * gu_tiles, ttnn.bfloat16, BF16_TILE),
        cb(CB_DN, c["wbuf"] * dn_tiles, ttnn.bfloat16, BF16_TILE),
        cb(CB_X, mt_max * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_H, mt_max * nb, ttnn.bfloat16, BF16_TILE),
        cb(CB_PART, mt_max * dt, ttnn.float32, F32_TILE),
        cb(CB_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_PLAN, s_ring, ttnn.uint32, plan_bytes),
        cb(CB_CNT, 1, ttnn.uint32, rounded(4 * groups)),
        cb(CB_IDX, 1, ttnn.uint32, rounded(2 * 4 * mt_max * TILE + 128 * (s_ring + 2))),  # ids + staging (hop groups)
        cb(CB_WSOFF, 1, ttnn.uint32, rounded(groups * 64)),
        cb(CB_YBASE, 1, ttnn.uint32, rounded(info_bytes)),
        cb(CB_RSCR, 1, ttnn.uint32, rounded(4 * scr_words)),
        cb(0, 2 * SEND["k"], ttnn.bfloat16, page_bytes, cores=send_cores),
        cb(1, 1, ttnn.uint32, 192 * (2 * SEND["k"] + 1), cores=send_cores),  # packet headers
    ]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    reader_ct = [CB_XRM, CB_GU, CB_DN, CB_PLAN, CB_CNT, CB_IDX] + acc(x_local) + acc(xri) + acc(info)
    reader_ct += acc(gu) + acc(dn) + acc(x_all) + acc(soff)
    writer_ct = [CB_OUT, CB_PLAN, 9, CB_DN] + acc(dn) + acc(y) + acc(info) + acc(soff)
    compute_ct = [CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_OUT, CB_PLAN]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = modes
    qs = r_rows // pr
    send_ct = [hl * qs, qs, n // pr, pr, ROW_BYTES, lw, READY_SEM] + acc(x_local) + acc(x_all)
    gate_noc = mesh.worker_core_from_logical_core(gate)
    corners = []
    for lo, hi in (((0, 0), (gx - 2, gy - 1)), ((gx - 1, 0), (gx - 1, gy - 2))):
        a = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*lo))
        b = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*hi))
        corners += [a.x, a.y, b.x, b.y]
    gate_ct = [s_ring, lw, READY_SEM, (gx - 1) * gy, gy - 1]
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
            send_rt, read_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for k, core in enumerate(senders):
                fwd = k % 2 == 0
                items = _sender_items(r, s_ring, fwd)
                send_rt[core.x][core.y] = [k // 2, len(items) // 4, *items]
                read_rt[core.x][core.y] = [k // 2, len(items) // 4, *items]
            kernels = [
                kd("reader_experts.cpp", expert_cores, reader_ct, [0] * 8, ttnn.ReaderConfigDescriptor(), defs=defines),
                kd("writer_experts.cpp", expert_cores, writer_ct, [0] * 6, ttnn.WriterConfigDescriptor(),
                   defs=defines),
                kd("compute_experts.cpp", expert_cores, compute_ct, [], compute_cfg, defs=defines),
                kd("ring_x_send.cpp", send_cores, send_ct, [0, 0, gate_noc.x, gate_noc.y, 0],
                   ttnn.WriterConfigDescriptor(), rt=send_rt,
                   defs=[("RDIAG", "0"), ("SEND_K", str(SEND["k"])), ("SEND_SPLIT", str(split))]),
                kd("ring_gate.cpp", gate_cores, gate_ct, [0, r, *corners, gate_noc.x, gate_noc.y],
                   ttnn.ReaderConfigDescriptor(), defs=[("RDIAG", "0")]),
            ]  # fmt: skip
            if split:
                kernels.append(kd("ring_x_read.cpp", send_cores, send_ct, [0, 0], ttnn.ReaderConfigDescriptor(),
                                  rt=read_rt, defs=[("RDIAG", "0"), ("SEND_K", str(SEND["k"]))]))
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
            per_prog.append(r)  # (the descriptor iterates its programs in insertion order)
    return mesh_prog, per_prog
