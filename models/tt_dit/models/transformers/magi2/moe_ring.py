# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a70 s23: the ring2 MoE block as ONE token-and-accumulator ring program per device (MAGI2_R2_MRING=1, default off).

Replaces (x rm4 + all-gather, untilize, expert kernel, ring2_combine, reduce-scatter) after ring2_index. Per mesh row
of S SP devices, ring position r. Each shard's rows are cut in two token halves (forward: token tiles 0 .. TSF - 1 of
every head, backward: the rest), each with its own accumulator; the forward half of shard s visits s, s + 1, ...,
s + S - 1, the backward half s, s - 1, ... At hop k device r holds the forward half of shard r - k and the backward half
of shard r + k:
  - expert cores (columns 0 .. CE - 1): the ring2 expert kernel (reader / compute / writer_experts.cpp, EX_RING +
    EX_MRING), one deal per hop of every local expert's rows of the hop's two halves (the gather's half-shard offsets,
    ring2_index(soff=2)); x rows of the own shard from x_local, the others from x_all once they arrived (READY_X); y
    rows at the same dense positions as the expert kernel's (bit-identical y). After each hop one count per core on the
    gate's hub semaphore.
  - combine cores (the other columns but the last, and the last column's cores below the senders): ring2_combine's
    W @ Y per token tile of the hop's halves (reader / compute / writer_r2rs.cpp, RC_MRING), plus from hop 1 on the
    previous device's sum as one more K tile with W = identity (fp32 dest, one bf16 rounding per hop), once the gate
    says every expert core's y of the hop is written (YREADY) and the sum arrived (READY_A of the direction). The sums
    go to the ring buffer (row-major token-tile pages; the last hop's packed as tiles).
  - senders (one core per link and direction, mring_send.cpp): the x halves (store and forward, running ahead) and the
    accumulator parts (as soon as all combine cores wrote a part) to the next device; the last hop's sums to the
    owner's output tiles. X is not sent on the last hop.
  - gate (the last sender core's other RISC, mring_gate.cpp): arrivals and the y hub -> READY counts.
After S hops the owner holds the full sums of its own rows: the reduce-scatter's output [1, hl, R, d] bf16 TILE.
The sums are added in another order than ring2_combine + reduce-scatter (bf16 partials per hop): lossless by the stage
rule. x_all, the ring buffer and the arrival slots live for the run (a peer may write into them before this device's
program starts; reused a layer later). Lossless configuration only (bf16 weights)."""

from __future__ import annotations

import os

import torch
import ttnn

from . import expert_kernel
from .expert_kernel import BF8_TILE, BF16_TILE, CB_CNT, CB_DN, CB_GU, CB_H, CB_IDX, CB_OUT, CB_PART, CB_PLAN, CB_X, CB_XRM, CB_YBASE, F32_TILE, TILE
from .mhc_mix import KERNEL_DIR

MR = {"on": os.environ.get("MAGI2_R2_MRING", "0") == "1", "calls": 0,
      # combine columns (full grid columns before the last one) besides the last column's cores below the senders
      "ccols": int(os.environ.get("MAGI2_MRING_CCOLS", "2")),
      # accumulator parts per direction and hop (a part is sent as soon as the combine cores finished it)
      "parts": int(os.environ.get("MAGI2_MRING_PARTS", "2")),
      # sender bank bytes (two banks; X 4 KB pages, A 16 KB pages)
      "bank": int(os.environ.get("MAGI2_MRING_BANK", "32768")),
      # per-hop deals without a budget search (ring_x.RING["fast"] semantics): 0 = searched
      "fast": int(os.environ.get("MAGI2_MRING_FAST", "0")),
      # timeline tests: the gate's event stamps per call into MR["stamps"] ([1, 128] uint32 per call, mring_gate.cpp)
      "stamp": 0, "stamps": [],
      # split senders (a70 s23): batch choice + DRAM reads on the sender core's reader RISC, fabric writes on the writer
      # RISC, MR["slots"] batch slots between them; the gate on its own core below the senders
      "split": int(os.environ.get("MAGI2_MRING_SPLIT", "0")), "slots": int(os.environ.get("MAGI2_MRING_SLOTS", "4")),
      # expert deal groups: bit k = hop k starts a new deal (one weight read per expert and deal); 0xFE: a deal per
      # hop; 0xAA: {0}, {1, 2}, {3, 4}, {5, 6}, {7}
      "hopg": int(os.environ.get("MAGI2_MRING_HOPG", str(0xFE)), 0),
      # expert cores (core ids below it; 0: by ccols), the rest up to the senders combine
      "ne": int(os.environ.get("MAGI2_MRING_NE", "0")),
      # merged work cores (a70 s23): every work core runs the experts and the combine (EX_MRW: the combine of deal k - 1
      # after deal k), no separate combine cores; the expert row tiles per unit then MR["mt"] (L1)
      "merged": int(os.environ.get("MAGI2_MRING_MERGED", "0")), "mt": int(os.environ.get("MAGI2_MRING_MT", "8")),
      # a70 s24: expert row tiles per unit in any mode (0: merged MR["mt"], else expert_kernel's); the combine's x /
      # weight buffers on merged cores (1: single, 2: double)
      "emt": int(os.environ.get("MAGI2_MRING_EMT", "0")), "cbuf": int(os.environ.get("MAGI2_MRING_CBUF", "1")),
      # timeline tests: per-core stamps of the merged work cores into MR["cstamps"] (writer_experts.cpp EX_CSTAMP)
      "cstamp": 0, "cstamps": [],
      # merged cores: the combine of deal k - lag after deal k (a lag of 2 hides the slowest core's deal k - 1)
      "lag": int(os.environ.get("MAGI2_MRING_LAG", "1")),
      # merged cores: grid rows below it run no experts (combine only)
      "prow0": int(os.environ.get("MAGI2_MRING_PROW0", "0")),
      # with prow0: those rows' expert budget in percent of the others' (0: no experts there)
      "pslow": int(os.environ.get("MAGI2_MRING_PSLOW", "0")),
      # separate cores: the combine on the grid rows below crows, the experts on the rows from crows (0: by ccols)
      "crows": int(os.environ.get("MAGI2_MRING_CROWS", "0")),
      # separate cores: split combine (P = W @ Y per hop as soon as its y is written, then A = P + the arrived sum)
      "psplit": int(os.environ.get("MAGI2_MRING_PSPLIT", "0")),
      # separate cores: the combine's y row reads split over the reader and writer RISCs (both NoCs)
      "rsplit": int(os.environ.get("MAGI2_MRING_RSPLIT", "0")),
      # separate cores: the accumulator of shard s starts at s + 1 and ends at s (own shard combined last, locally)
      "mlast": int(os.environ.get("MAGI2_MRING_MLAST", "0")),
      # separate combine cores' math fidelity (2: HiFi2, 3: HiFi3, else HiFi4)
      "cfid": int(os.environ.get("MAGI2_MRING_CFID", "4")),
      # separate combine cores: the two directions' items in arrival order
      "dyn": int(os.environ.get("MAGI2_MRING_DYN", "0")),
      # ringx diagnostics on the expert cores (wrong results; bench re-runs only): bit 1 no weight reads, 2 no
      # matmuls / activation, 4 no wait for the x arrivals
      "diag": 0,
      # ringx: staggered two-hop windows per expert class (separate cores, a deal per hop; ring_seg::stag_mask)
      "stag": int(os.environ.get("MAGI2_MRING_STAG", "0")),
      # ringx: expert deals of whole experts (planner weight cost k, no per-call wauto choice; 0: expert_kernel's).
      # 257683: units of <= 6 row tiles make the expert kernel weight-read bound (12.2 vs 7.3 ms per call)
      "wcost": int(os.environ.get("MAGI2_MRING_WCOST", "0")),
      # ringx: expert weight read order rotated per core (expert_kernel "rot"); weight blocks buffered (0: default)
      "rot": int(os.environ.get("MAGI2_MRING_ROT", "0")), "wbuf": int(os.environ.get("MAGI2_MRING_WBUF", "0")),
      # ringx weight-resident experts (separate cores, a deal per hop): expert affinity for the whole call (each
      # core runs fixed pieces of experts every hop) and the first "ws" blocks of its pieces resident in L1 (read
      # from DRAM once per call); -1 off. Expert row tiles per unit "emt" (default 6 in this mode: L1)
      "ws": int(os.environ.get("MAGI2_MRING_WS", "-1")),
      # ws: the affinity deal's cost of a piece's per-hop weight reads, in row tiles per call
      "wswc": int(os.environ.get("MAGI2_MRING_WSWC", "24")),
      # ringx: allow the low-precision expert path (bfloat8_b weights, the LP fidelity / activation)
      "lp": int(os.environ.get("MAGI2_MRING_LP", "0"))}  # fmt: skip
LP_ARGS: dict = {"fidelity": None, "act": None}  # the caller's expert fidelity / activation (set per call)
WS_CAP = 16  # whole-call pieces per core at most (reader scratch)
# ringx bench: per moe_ring call, host-synchronized time of the program, then of each MR["diag"] variant in BENCH["diags"]
# on the same inputs (outputs discarded) -> BENCH["log"] [(variant, us)]
BENCH = {"on": 0, "diags": [], "log": []}
SEM_X, SEM_AF, SEM_AB, SEM_Y, SEM_YDONE = 0, 1, 2, 3, 4
CB_WSOFF, CB_RSCR = 12, 11
CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT = 0, 1, 2, 3, 4, 16
ROW_BYTES = 512
SLOTS = 64

_STATE: dict = {}
_PROGS: dict = {}


def supported(layout, x_heads: ttnn.Tensor, gu: ttnn.Tensor, fidelity, n: int, pack1: int) -> bool:
    c = expert_kernel.cfg()
    if layout.sp < 2 or layout.ccl_manager.topology != ttnn.Topology.Ring or not pack1:
        return False
    if c["duo"] or c["jrot"] or c["stamp"] or c["diag"] or c["il"]:
        return False
    # ringx: the low-precision expert path too (bfloat8_b weights, its fidelity / activation), opt-in (MR["lp"])
    if fidelity is not None and not MR["lp"]:
        return False
    if gu.dtype not in ((ttnn.bfloat16, ttnn.bfloat8_b) if MR["lp"] else (ttnn.bfloat16,)) or x_heads.shape[-1] * 2 != ROW_BYTES:
        return False
    r = n // layout.sp
    if r % TILE or (r // TILE) < 2 * MR["parts"] or MR["parts"] * layout.sp > 32:
        return False
    grid = layout.mesh_device.compute_with_storage_grid_size()
    return grid.y > 2 * layout.ccl_manager.num_links + 1 and grid.x > MR["ccols"] + 2


def _persist(key, make):
    t = _STATE.get(key)
    if t is None:
        t = _STATE[key] = make()
    return t


def _l1_zeros(mesh, cores: ttnn.CoreRangeSet, rows: int, words: int) -> ttnn.Tensor:
    t = ttnn.from_torch(
        torch.zeros(rows, words, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                        ttnn.ShardSpec(cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR)))  # fmt: skip
    ttnn.synchronize_device(mesh)
    return t


def release() -> None:
    for t in _STATE.values():
        ttnn.deallocate(t)
    _STATE.clear()


def _items(s: int, rc: int, ts: int, hl: int) -> list[int]:
    """Tiles per schedule item (ring_rs_sched.hpp, RC_MRING)."""
    tsf = (ts + 1) // 2
    tsb = ts - tsf
    out = []
    for i in range(s * 2 * rc):
        p = i % (2 * rc)
        if p < rc:
            t0, t1 = p * tsf // rc, (p + 1) * tsf // rc
        else:
            pp = p - rc
            t0, t1 = pp * tsb // rc, (pp + 1) * tsb // rc
        out.append(hl * (t1 - t0))
    return out


def moe_ring(layout, x_heads, r2_all, xri, info, tables, gu, dn, n: int, y_rows: int, top_k: int) -> ttnn.Tensor:
    if not BENCH["on"]:
        return _moe_ring_once(layout, x_heads, r2_all, xri, info, tables, gu, dn, n, y_rows, top_k)
    import time

    mesh = layout.mesh_device
    args = (layout, x_heads, r2_all, xri, info, tables, gu, dn, n, y_rows, top_k)
    ttnn.synchronize_device(mesh)
    t0 = time.perf_counter()
    out = _moe_ring_once(*args)
    ttnn.synchronize_device(mesh)
    BENCH["log"].append((0, (time.perf_counter() - t0) * 1e6))
    d0, st0, cst0 = MR["diag"], MR["stamp"], MR["cstamp"]
    MR["stamp"], MR["cstamp"] = 0, 0
    for dg in BENCH["diags"]:
        MR["diag"] = dg
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        o2 = _moe_ring_once(*args)
        ttnn.synchronize_device(mesh)
        BENCH["log"].append((dg, (time.perf_counter() - t0) * 1e6))
        ttnn.deallocate(o2)
    MR["diag"], MR["stamp"], MR["cstamp"] = d0, st0, cst0
    return out


def _moe_ring_once(layout, x_heads: ttnn.Tensor, r2_all: ttnn.Tensor, xri: ttnn.Tensor, info: ttnn.Tensor, tables,
                   gu: ttnn.Tensor, dn: ttnn.Tensor, n: int, y_rows: int, top_k: int) -> ttnn.Tensor:  # fmt: skip
    """x_heads [1, hl, R, d] bf16 TILE; r2_all, xri, info, tables = ring2.ring2_index(..., soff=2) -> [1, hl, R, d]
    bf16 TILE: this device's rows of the MoE output summed over SP (the reduce-scatter's result)."""
    from . import ring2

    mesh = layout.mesh_device
    if os.environ.get("MAGI2_RINGX_L1DUMP", "0") == "1" and not _STATE.get("l1dump"):  # ringx: who holds top L1
        _STATE["l1dump"] = True
        try:
            from loguru import logger

            bufs = [b for b in ttnn._ttnn.reports.get_buffers(mesh) if "L1" in str(b.buffer_type) and b.device_id == 0]
            bufs.sort(key=lambda b: -b.address)
            logger.info("RINGX L1 buffers on device 0 at the moe_ring call (address, bytes per bank, layout, type): "
                        + "; ".join(f"{b.address} {b.max_size_per_bank} {b.buffer_layout} {b.buffer_type}" for b in bufs[:60]))
        except Exception as e:  # noqa: BLE001 - diagnostics only
            print("RINGX L1 dump failed", e)
    s_ring, links = layout.sp, layout.ccl_manager.num_links
    hl, r_rows, d = x_heads.shape[1], x_heads.shape[2], x_heads.shape[3]
    assert n == s_ring * r_rows and r_rows % TILE == 0, (n, s_ring, r_rows)
    cnt, ltab, p_chunks, soff = tables[0], tables[1], tables[2], tables[3]
    pack1 = ring2._heads(r2_all, top_k)[1]
    x_local = ttnn.reshape(ttnn.to_layout(x_heads, ttnn.ROW_MAJOR_LAYOUT), [hl * r_rows, d])
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    ts = r_rows // TILE
    rf = (ts + 1) // 2 * TILE
    pr = next(v for v in (8, 4, 2, 1) if v * ROW_BYTES <= max_payload and r_rows % v == 0 and rf % v == 0)
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    nsend = 2 * links
    split = int(bool(MR["split"]))
    gate = ttnn.CoreCoord(gx - 1, gy - 1 - split * nsend)  # split: the gate on its own core below the senders
    rc = MR["parts"]
    xw = 2 * s_ring * links
    # x slots, accumulator slots (sized for the most parts: S RC <= 32 per direction), per-hop y counters
    yw = xw + 2 * 32 * links
    slots = _persist(("slots", id(mesh), xw, split), lambda: _l1_zeros(
        mesh, ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)]), 1, 16 * ((yw + s_ring + 15) // 16)))
    done = _persist(("done", id(mesh), nsend), lambda: _l1_zeros(
        mesh, ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(gx - 1, gy - nsend), ttnn.CoreCoord(gx - 1, gy - 1))]),
        nsend, 32))  # fmt: skip
    x_all = _persist(("x_all", id(mesh), hl * n, pr), lambda: ttnn.allocate_tensor_on_device(
        ttnn.Shape([hl * n // pr, pr * d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG))
    buf = _persist(("buf", id(mesh), hl * n, d), lambda: ttnn.allocate_tensor_on_device(
        ttnn.Shape([hl * n // TILE, TILE * d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG))
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([y_rows, d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, hl, r_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [x_local, xri, info, gu, dn, x_all, soff, slots, y, r2_all, cnt, ltab, buf, done, out]
    stamp = None
    if MR["stamp"]:
        stamp = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 128]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        io = io[:-1] + [stamp, out]
    pbuf = None
    if MR["psplit"] and not MR["merged"]:  # a70 s24 split combine: the per-hop partials W @ Y (as the ring buffer)
        pbuf = _persist(("pbuf", id(mesh), hl * n, d), lambda: ttnn.allocate_tensor_on_device(
            ttnn.Shape([hl * n // TILE, TILE * d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG))
    cst = None
    if MR["cstamp"]:  # a70 s24: per-core stamps of the expert / merged work cores ([cores, 64] uint32)
        g_ = mesh.compute_with_storage_grid_size()
        cst = ttnn.allocate_tensor_on_device(ttnn.Shape([g_.x * g_.y, 64]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                             ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    c = expert_kernel.cfg()
    from .layers_magi2 import linear_fidelity

    if MR["merged"]:
        c = {**c, "mt": MR["mt"]}  # (L1: the combine's buffers share the cores)
    if MR["emt"]:
        c = {**c, "mt": MR["emt"]}
    if MR["diag"]:
        c = {**c, "diag": MR["diag"]}
    if MR["wcost"]:
        c = {**c, "wauto": 0, "wcost": MR["wcost"]}
    if LP_ARGS["act"] is not None:
        c = {**c, "act": LP_ARGS["act"]}
    if MR["ws"] >= 0:
        assert not MR["merged"] and (MR["hopg"] & 0xFE) == 0xFE and not MR["stag"], "ws: separate cores, per hop"
        c = {**c, "wauto": 0, "mt": MR["emt"] or 6}
    if MR["rot"]:
        c = {**c, "rot": MR["rot"]}
    if MR["wbuf"]:
        c = {**c, "wbuf": MR["wbuf"]}
    if MR["stag"]:
        assert not MR["merged"] and (MR["hopg"] & 0xFE) == 0xFE, "stag: separate cores, a deal per hop"
    key = ("mring", id(mesh), str(linear_fidelity()), str(LP_ARGS["fidelity"]), str(gu.dtype), MR["ws"], MR["wswc"], MR["stag"], split, MR["merged"], MR["cbuf"], MR["lag"], MR["prow0"], MR["pslow"], MR["crows"], pbuf is not None, MR["rsplit"], MR["mlast"], MR["cfid"], MR["dyn"], cst is not None, MR["hopg"], MR["ne"], MR["slots"], MR["ccols"], rc, MR["bank"], MR["fast"], int(bool(MR["stamp"])), hl, n, d, y_rows, pr, top_k, p_chunks,
           info.shape[-1], tuple(sorted((k, v) for k, v in c.items())), expert_kernel._layouts(io))  # fmt: skip
    hit = _PROGS.get(key)
    if hit is None:
        hit = _PROGS[key] = _build(layout, io, hl, n, d, r_rows, rf, pr, p_chunks, top_k, pack1, c, cst, pbuf)
    mesh_prog, per_prog = hit
    a = [t.buffer_address() for t in io[:14]] + [out.buffer_address()]
    st_addr = stamp.buffer_address() if stamp is not None else 0
    gate_noc = mesh.worker_core_from_logical_core(gate)
    merged = int(bool(MR["merged"]))
    ks, kg = (3, 4) if merged else (6, 7)  # sender, gate kernel index
    for (_, prog), r in zip(mesh_prog, per_prog):
        k = prog.kernels
        ex_w = [a[8], 0, a[4], a[2], a[6], r, gate_noc.x, gate_noc.y, a[7] + 4 * yw]
        if merged:  # expert kernels with the combine (EX_MRW): its args after the experts'
            k[0].common_runtime_args = a[:7] + [r] + [a[8], a[9], a[10], a[11], a[2], a[12]]
            nl = 4 * links
            k[1].common_runtime_args = ex_w + [a[12], *k[1].common_runtime_args[10:10 + nl], a[13]] + (
                [cst.buffer_address()] if cst is not None else [])  # fmt: skip
        else:
            k[0].common_runtime_args = a[:7] + [r]  # expert reader
            k[1].common_runtime_args = ex_w + ([cst.buffer_address()] if cst is not None else [])  # expert writer
            pb = [pbuf.buffer_address()] if pbuf is not None else []
            k[3].common_runtime_args = [a[8], a[9], a[10], a[11], a[2], a[12], r] + pb  # combine reader
            nl = 4 * links
            ry = [a[8]] if (MR["rsplit"] and pbuf is None) else []  # (split y reads: the writer's y address)
            k[4].common_runtime_args = [a[12], a[14], r, *k[4].common_runtime_args[3:3 + nl], a[13]] + pb + ry
        k[ks].common_runtime_args = [a[0], a[5], a[12], a[14], gate_noc.x, gate_noc.y, a[7], a[13], r]  # senders
        k[kg].common_runtime_args = [a[7], *k[kg].common_runtime_args[1:15], st_addr]  # gate
        if split:
            k[kg + 1].common_runtime_args = list(k[ks].common_runtime_args)  # sender reader RISCs
    MR["calls"] += 1
    ttnn.generic_op(io, mesh_prog)
    ttnn.deallocate(x_local)
    ttnn.deallocate(y)
    if stamp is not None:
        MR["stamps"].append(stamp)
    if cst is not None:
        MR["cstamps"].append(cst)
    return out


def _build(layout, io, hl, n, d, r_rows, rf, pr, p_chunks, top_k, pack1, c, cst=None, pbuf=None):
    from . import ring2

    mesh = layout.mesh_device
    s_ring, links, sp_axis = layout.sp, layout.ccl_manager.num_links, layout.sp_axis
    x_local, xri, info, gu, dn, x_all, soff, slots, y, r2_all, cnt, ltab, buf, done = io[:14]
    out = io[-1]
    stamp = int(len(io) > 15)
    groups = hl * SLOTS
    inter = dn.shape[0] // groups
    nb, mt_max, xrows, wcost = gu.shape[-1] // (2 * TILE), c["mt"], c["xrows"], c["wcost"]
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    nsend = 2 * links
    split = int(bool(MR["split"]))
    # expert cores: the core ids x gy + y below ne (MR["ne"], else the first gx - 1 - ccols columns); combine cores: the
    # ids from ne up to the senders / gate (both ranges contiguous in id order)
    merged = int(bool(MR["merged"]))
    last = gx * gy - nsend - split  # first id of the gate / senders
    ne = last if merged else (MR["ne"] or (gx - 1 - MR["ccols"]) * gy)

    def id_ranges(a, b):  # core ids [a, b) as column-major core ranges
        out = []
        while a < b:
            x, y = divmod(a, gy)
            y1 = min(gy, y + (b - a))
            out.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y1 - 1)))
            a += y1 - y
        return ttnn.CoreRangeSet(out)

    assert merged or 0 < ne < last - 1, (ne, last)
    nc = ne if merged else last - ne  # (merged: every work core combines)
    # a70 s24 (merged): grid rows below prow0 run no experts, only the combine (rows 0 / 1 next to the fabric's
    # Ethernet row ran ~1.5x slower per expert row in 257541)
    # (separate expert cores: whole columns only; then prow0 needs pslow, the expert cores stay the same)
    prow0 = MR["prow0"] if (merged or (ne % gy == 0 and MR["pslow"])) else 0
    if merged:
        n_plan = ne if not prow0 else (gx - 1) * (gy - prow0) + max(0, (gy - nsend - split) - prow0)
    else:
        n_plan = ne if not prow0 else (ne // gy) * (gy - prow0)
    # pslow (percent): those rows run experts too, last in each deal, at pslow % of the other cores' budget
    pslow = MR["pslow"] if prow0 else 0
    slow_defs = []
    if pslow:
        assert not merged or gy - nsend - split >= prow0, (gy, nsend, split, prow0)
        slow_defs = [("EX_NFULL", str(n_plan)), ("EX_SLOW_FROM", str(n_plan)), ("EX_SLOW_PCT", str(pslow))]
        n_plan = ne
    expert_cores = id_ranges(0, ne)
    comb_cores = expert_cores if merged else id_ranges(ne, last)
    crows = 0 if merged else MR["crows"]
    rsplit = bool(MR["rsplit"]) and not merged and pbuf is None
    # a70 s24: each accumulator ends at its owner (own shard combined last): no final hop transfer
    mlast = bool(MR["mlast"]) and not merged and pbuf is None
    # a70 s24: the combine cores take the two directions' items in arrival order (a late backward sum does not stall)
    dyn = bool(MR["dyn"]) and not merged and pbuf is None and not mlast and not rsplit
    if crows:  # a70 s24: the combine on the grid rows below crows (next to the fabric), the experts on the others
        ylast = gy - nsend - split  # (the last column's work cores are its rows below the gate / senders)
        assert 0 < crows < ylast, (crows, ylast)
        expert_cores = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, crows), ttnn.CoreCoord(gx - 2, gy - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(gx - 1, crows), ttnn.CoreCoord(gx - 1, ylast - 1))])  # fmt: skip
        comb_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, crows - 1))])
        ne = (gx - 1) * (gy - crows) + (ylast - crows)  # expert cores (the gate's y count)
        nc = gx * crows
        prow0, n_plan, pslow, slow_defs = crows, ne, 0, []
    senders = [ttnn.CoreCoord(gx - 1, gy - nsend + i) for i in range(nsend)]
    send_cores = ttnn.CoreRangeSet([ttnn.CoreRange(senders[0], senders[-1])])
    gate = ttnn.CoreCoord(gx - 1, gy - 1 - split * nsend)
    gate_cores = ttnn.CoreRangeSet([ttnn.CoreRange(gate, gate)])
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    dt, ht = d // TILE, inter // TILE
    ts, t_tiles = r_rows // TILE, n // TILE
    rc = MR["parts"]

    # ---- expert cores (ring_x.py's program with EX_MRING)
    wdt = gu.dtype  # (ringx LP: bfloat8_b weights)
    w_tile = BF8_TILE if wdt == ttnn.bfloat8_b else BF16_TILE
    hopg = MR["hopg"] & ((1 << s_ring) - 1) & ~1
    nplan = 1 + bin(hopg).count("1")
    plan_cap = 32 if MR["ws"] >= 0 else groups + 64  # (ringx ws: a few units per hop)
    plan_bytes = (4 * (1 + 4 * plan_cap + 2) + 63) // 64 * 64
    info_bytes = info.shape[-1] * 4
    ex_defines = [
        ("EX_G", str(groups)), ("EX_N", str(n)), ("EX_DT", str(dt)), ("EX_NB", str(nb)), ("EX_J", str(ht // nb)),
        ("EX_MTMAX", str(mt_max)), ("EX_NCORES", str(n_plan)), ("EX_PROW0", str(prow0)), ("EX_GRID_Y", str(gy)),
        ("EX_PLAN_CAP", str(plan_cap)), ("EX_IDX_BYTES", str(groups * n * 4)), ("EX_WCOST", str(wcost)),
        ("EX_IL", "0"), ("EX_NOACT", "0"), ("EX_XN", str(hl * n)), ("EX_XPACK", "1"), ("EX_WTILE", str(w_tile)),
        ("EX_DIAG", str(c["diag"] & 3)), ("EX_NOWAIT", str((c["diag"] >> 2) & 1)), ("EX_WSKIP", str(4 if c["diag"] & 16 else 2 if c["diag"] & 8 else 1)), ("EX_ACTFN", str(c["act"])), ("EX_ROWMOP", str(c["rowmop"])), ("EX_STAMP", "0"),
        ("EX_ROT", str(c["rot"])), ("EX_JROT", "0"), ("EX_DNW", str(c["dnw"])), ("EX_ACTMATH", str(c["actmath"])),
        ("EX_WAUTO", str(c["wauto"])), ("EX_GALLOP", str(c["gallop"])), ("EX_INVAL", str(c["inval"])),
        ("EX_FENCE", str(c["fence"])), ("EX_DZERO", str(c["dzero"])), ("EX_DUO", "0"), ("EX_SCATTER", "0"),
        ("EX_YBASE", "1"), ("EX_YBASE_OFF", str(ring2.layout(hl)["base"])), ("EX_YBASE_BYTES", str(info_bytes)),
        ("EX_YBASE_CB", str(CB_YBASE)),
        ("EX_FASTPLAN", str(MR["fast"])), ("EX_LATE", "0"), ("EX_RING", str(s_ring)), ("EX_PR", str(pr)),
        ("EX_R", str(r_rows)), ("EX_SLOTSH", str(SLOTS)), ("EX_READY_SEM", str(SEM_X)), ("EX_RSCR", str(CB_RSCR)),
        ("EX_PLAN_BYTES", str(plan_bytes)), ("EX_HOPG", str(hopg)), ("EX_NPLAN", str(nplan)),
        ("EX_WSOFF_CB", str(CB_WSOFF)), ("EX_MRING", "1"), ("EX_YDONE_SEM", str(SEM_YDONE)),
        ("EX_STAG", str(MR["stag"])),
    ] + ([("EX_WS", "1"), ("EX_WS_RB", str(MR["ws"])), ("EX_WS_MT", "65535"), ("EX_WS_CAP", str(WS_CAP)),
          ("EX_WS_GUR_CB", "13"), ("EX_WS_DNR_CB", "14"), ("EX_WS_WC", str(MR["wswc"]))] if MR["ws"] >= 0 else []) + [
    ] + slow_defs  # fmt: skip

    def cb(index, pages, dtype, page, cores):
        return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

    def rounded(nbytes):
        return (nbytes + 63) // 64 * 64

    gu_tiles, dn_tiles = dt * 2 * nb, nb * dt
    cnt_w = (groups + 15) // 16 * 16
    scr_words = cnt_w + groups * 32 + groups + (4 * WS_CAP + n_plan + 3 * groups if MR["ws"] >= 0 else 0)
    ec = expert_cores
    cbs = [
        cb(CB_XRM, xrows * dt, ttnn.bfloat16, BF16_TILE, ec),
        cb(CB_GU, c["wbuf"] * gu_tiles, wdt, w_tile, ec),
        cb(CB_DN, c["wbuf"] * dn_tiles, wdt, w_tile, ec),
        cb(CB_X, mt_max * dt, ttnn.bfloat16, BF16_TILE, ec),
        cb(CB_H, mt_max * nb, ttnn.bfloat16, BF16_TILE, ec),
        cb(CB_PART, mt_max * dt, ttnn.float32, F32_TILE, ec),
        cb(CB_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE, ec),
        cb(CB_PLAN, s_ring, ttnn.uint32, plan_bytes, ec),
        cb(CB_CNT, 1, ttnn.uint32, rounded(4 * groups), ec),
        cb(CB_IDX, 1, ttnn.uint32, rounded(2 * 4 * mt_max * TILE + 128 * (2 * s_ring + 2)), ec),
        cb(CB_WSOFF, 1, ttnn.uint32, rounded(groups * 128), ec),
        cb(CB_YBASE, 1, ttnn.uint32, rounded(info_bytes), ec),
        cb(CB_RSCR, 1, ttnn.uint32, rounded(4 * scr_words), ec),
    ]
    if MR["ws"] > 0:  # ringx: the resident gate / up (reader) and down (writer) blocks
        cbs += [cb(13, MR["ws"] * gu_tiles, ttnn.bfloat16, BF16_TILE, ec),
                cb(14, MR["ws"] * dn_tiles, ttnn.bfloat16, BF16_TILE, ec)]
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    ex_reader_ct = [CB_XRM, CB_GU, CB_DN, CB_PLAN, CB_CNT, CB_IDX] + acc(x_local) + acc(xri) + acc(info)
    ex_reader_ct += acc(gu) + acc(dn) + acc(x_all) + acc(soff)
    ex_writer_ct = [CB_OUT, CB_PLAN, 9, CB_DN] + acc(dn) + acc(y) + acc(info) + acc(soff)
    ex_compute_ct = [CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_OUT, CB_PLAN]
    from .layers_magi2 import linear_fidelity  # a74: the experts' lossless fidelity (HiFi2; MAGI2_HIFI4=1 HiFi4)

    ex_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=LP_ARGS["fidelity"] or linear_fidelity(), fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ex_cfg.unpack_to_dest_mode = modes

    # ---- combine cores (ring_rs.py's work cores, RC_MRING schedule)
    _, _, _, p2, lmax, ntmax = ring2._geometry(mesh, hl, n)
    assert p2 == p_chunks, (p2, p_chunks)
    maxt = sum(-(-m // nc) for m in _items(s_ring, rc, ts, hl)) + 1
    slots_k = top_k + 1
    max_payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    apage = TILE * d * 2
    ch = next(v for v in (4096, 2048, 1024, 512) if v <= max_payload and apage % v == 0)
    rc_defines = ring2._defines(hl, n, t_tiles, p_chunks, lmax, ntmax, grid, top_k, s_ring, pack1) + [
        ("EX_SLOTS", str(slots_k)), ("EX_DZERO", "1"),
        ("RC_S", str(s_ring)), ("RC_C", str(rc)), ("RC_TS", str(ts)), ("RC_HL", str(hl)), ("RC_NC", str(nc)),
        ("RC_GRID_Y", str(gy)), ("RC_READY_SEM", str(SEM_AF)), ("RC_DONE_SEM", "5"), ("RC_L", str(links)),
        ("RC_LW", str(links)), ("RC_TILEOUT", "1"), ("RC_MAXT", str(maxt)), ("RC_DT", str(dt)), ("RC_SEND_K", "2"),
        ("RC_MRING", "1"), ("RC_CBASE", str(0 if merged else ne)), ("RC_YREADY_SEM", str(SEM_Y))] + (
        [("RC_CROWS", str(crows))] if crows else []) + (
        [("RC_PSPLIT", "1"), ("RC_WMETA_CB", "5"), ("RC_PDONE_SEM", "6")] if pbuf is not None else []) + (
        [("RC_RSPLIT", "1"), ("RC_RS_REQ", "7"), ("RC_RS_DONE", "8"), ("RC_RS_MB", "9")] if rsplit else []) + (
        [("RC_MLAST", "1")] if mlast else []) + ([("RC_DYN", "1"), ("RC_WMETA_CB", "5")] if dyn else [])  # fmt: skip
    words = ring2.layout(hl)["words"]
    scr = 2 * (BF16_TILE + 512) + max(d * 2, F32_TILE) + 3 * 32 * top_k * 4 + hl * p_chunks * 512 + words * 4
    scr += maxt * 4 + 128
    cc = comb_cores
    # merged: the combine's CBs next to the experts' (other indices, single-buffered x rows / weights: L1)
    # a70 s24: merged, the combine's tilized x in the experts' CB_X (free while the combine runs; mt >= slots)
    xshare = merged and mt_max >= slots_k
    ci = (17, 18, 19, 20, CB_X if xshare else 21, 22) if merged else (CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT)
    nbuf = MR["cbuf"] if merged else 2
    cbs += [
        cb(ci[0], nbuf * slots_k * dt, ttnn.bfloat16, BF16_TILE, cc),
        cb(ci[1], nbuf * slots_k, ttnn.float32, F32_TILE, cc),
        cb(ci[2], 2, ttnn.uint32, 64, cc),
        cb(ci[3], 1, ttnn.uint32, rounded(scr), cc),
        cb(ci[5], 2 * dt, ttnn.bfloat16, BF16_TILE, cc),
    ]
    if pbuf is not None or dyn:  # the reader's per-op words to the writer
        cbs.append(cb(5, 64, ttnn.uint32, 32, cc))
    if not xshare:
        cbs.append(cb(ci[4], slots_k * dt, ttnn.bfloat16, BF16_TILE, cc))
    rc_reader_ct = [ci[0], ci[1], ci[2], ci[3], dt, y.shape[0]] + acc(y) + acc(r2_all) + acc(cnt) + acc(ltab)
    rc_reader_ct += acc(info) + acc(buf)
    rc_writer_ct = [ci[5], dt] + acc(buf) + acc(out) + (acc(y) if rsplit else [])
    rc_compute_ct = [ci[0], ci[1], ci[2], ci[4], ci[5], dt]
    if merged:  # the experts' kernels with the combine fragments (mrw_*.inc): defines of both (the experts' win)
        ex_keys = {k for k, _ in ex_defines}
        mrw_defines = ex_defines + [kv for kv in rc_defines if kv[0] not in ex_keys and kv[0] != "EX_SLOTS"] + [
            ("EX_MRW", "1"), ("MRW_SLOTS", str(slots_k)), ("MRW_LAG", str(max(1, MR["lag"])))] + (
            [("MRW_XPAGES", str(mt_max * dt))] if xshare else [])  # fmt: skip
        mrw_reader_ct = ex_reader_ct + rc_reader_ct
        mrw_writer_ct = ex_writer_ct + [ci[5], dt] + acc(buf) + (acc(cst) if cst is not None else [])
        mrw_compute_ct = ex_compute_ct + rc_compute_ct
    # (a70 s24 cfid: the combine's W @ Y at HiFi2, the stage's lossless default fidelity; 4 = HiFi4 as ring2_combine)
    cfid = {2: ttnn.MathFidelity.HiFi2, 3: ttnn.MathFidelity.HiFi3}.get(MR["cfid"], ttnn.MathFidelity.HiFi4)
    rc_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=cfid, fp32_dest_acc_en=True)

    # ---- senders, gate
    bank = MR["bank"]
    xpage = pr * ROW_BYTES
    assert bank % xpage == 0 and bank % apage == 0, (bank, xpage, apage)
    hdrs = max(bank // xpage, (bank // apage) * max(apage // ch, dt))
    if split:  # MR["slots"] batch slots between the reader and writer RISCs, descriptors in CB 3
        cbs += [cb(0, MR["slots"], ttnn.bfloat16, bank, send_cores),
                cb(3, MR["slots"] + 2, ttnn.uint32, 64, send_cores)]  # fmt: skip
    else:
        cbs.append(cb(0, 1, ttnn.bfloat16, 2 * bank, send_cores))
    cbs.append(cb(1, 1, ttnn.uint32, 192 * (2 * hdrs + 1), send_cores))  # packet headers
    send_defines = rc_defines + [("MR_PR", str(pr)), ("MR_R", str(r_rows)), ("MR_RF", str(rf)), ("MR_CH", str(ch)),
                                 ("MR_BANK", str(bank)), ("MR_HDRS", str(hdrs)), ("MR_READY_X", str(SEM_X))]  # fmt: skip
    send_ct = acc(x_local) + acc(x_all) + acc(buf) + acc(out)
    gate_defines = [("MR_S", str(s_ring)), ("MR_L", str(links)), ("MR_RC", str(rc)), ("MR_NE", str(ne)),
                    ("MR_READY_X", str(SEM_X)), ("MR_READY_A", str(SEM_AF)), ("MR_YREADY", str(SEM_Y)),
                    ("MR_YDONE", str(SEM_YDONE)), ("MR_STAMP", str(stamp)), ("MR_MLAST", str(int(mlast)))]  # fmt: skip
    if stamp:
        cbs.append(cb(2, 1, ttnn.uint32, 512, gate_cores))
    gate_noc = mesh.worker_core_from_logical_core(gate)
    # multicast rectangles (the gate itself outside them): all but the last column; the last column below the gate;
    # split: the sender cores above it
    rects = [((0, 0), (gx - 2, gy - 1)), ((gx - 1, 0), (gx - 1, gate.y - 1))]
    rects.append(((gx - 1, gy - nsend), (gx - 1, gy - 1)) if split else None)
    corners, gate_ct = [], []
    for rc_ in rects:
        if rc_ is None or rc_[1][1] < rc_[0][1]:
            corners += [0, 0, 0, 0]
            gate_ct.append(0)
            continue
        (lo, hi) = rc_
        p0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*lo))
        p1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*hi))
        corners += [p0.x, p0.y, p1.x, p1.y]
        gate_ct.append((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1))
    sender_noc = []  # forward senders (one per link), then backward (writer_r2rs.cpp's done targets)
    for fwd in (True, False):
        for k, core in enumerate(senders):
            if (k % 2 == 0) == fwd:
                p0 = mesh.worker_core_from_logical_core(core)
                sender_noc += [p0.x, p0.y]
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0)
                  for i in (SEM_X, SEM_AF, SEM_AB, SEM_Y, SEM_YDONE) + ((6,) if pbuf is not None else ()) + (
                      (7, 8, 9) if rsplit else ())]  # fmt: skip

    def kd(src, cores, ct, common, config, defs, rt=None):
        return ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, src), core_ranges=cores,
                                     compile_time_args=ct, runtime_args=rt if rt is not None else ttnn.RuntimeArgs(),
                                     common_runtime_args=common, config=config, defines=defs)  # fmt: skip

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
            if merged:
                kernels = [
                    kd("reader_experts.cpp", ec, mrw_reader_ct, [0] * 14, ttnn.ReaderConfigDescriptor(),
                       mrw_defines + [("MRW_CT", str(len(ex_reader_ct))), ("MRW_CA", "8")]),
                    kd("writer_experts.cpp", ec, mrw_writer_ct, [0] * 9 + [0, *sender_noc, 0] + [0] * int(cst is not None),
                       ttnn.WriterConfigDescriptor(), mrw_defines + [("MRW_CT", str(len(ex_writer_ct))), ("MRW_CA", "9"),
                                                                    ("EX_CSTAMP", str(int(cst is not None)))]),
                    kd("compute_experts.cpp", ec, mrw_compute_ct, [], ex_cfg,
                       mrw_defines + [("MRW_CT", str(len(ex_compute_ct)))]),
                ]  # fmt: skip
            else:
                kernels = [
                    kd("reader_experts.cpp", ec, ex_reader_ct, [0] * 8, ttnn.ReaderConfigDescriptor(), ex_defines),
                    kd("writer_experts.cpp", ec, ex_writer_ct + (acc(cst) if cst is not None else []),
                       [0] * (9 + int(cst is not None)), ttnn.WriterConfigDescriptor(),
                       ex_defines + [("EX_CSTAMP", str(int(cst is not None)))]),
                    kd("compute_experts.cpp", ec, ex_compute_ct, [], ex_cfg, ex_defines),
                    kd("reader_r2rs.cpp", cc, rc_reader_ct, [0] * (7 + int(pbuf is not None)),
                       ttnn.ReaderConfigDescriptor(), rc_defines),
                    kd("writer_r2rs.cpp", cc, rc_writer_ct, [0, 0, r, *sender_noc, 0] + [0] * (int(pbuf is not None) + int(rsplit)),
                       ttnn.WriterConfigDescriptor(), rc_defines),
                    kd("compute_r2rs.cpp", cc, rc_compute_ct, [], rc_cfg, rc_defines),
                ]  # fmt: skip
            ks = len(kernels)
            kernels += [
                kd("mring_send.cpp", send_cores, send_ct, [0] * 9, ttnn.WriterConfigDescriptor(),
                   send_defines + [("MR_ROLE", "2" if split else "0")], rt=send_rt),
                kd("mring_gate.cpp", gate_cores, gate_ct, [0, *corners, gate_noc.x, gate_noc.y, 0],
                   ttnn.ReaderConfigDescriptor(), gate_defines),
            ]  # fmt: skip
            if split:
                kernels.append(kd("mring_send.cpp", send_cores, send_ct, [0] * 9, ttnn.ReaderConfigDescriptor(),
                                  send_defines + [("MR_ROLE", "1")], rt=read_rt))  # fmt: skip
            prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
            src = mesh.get_fabric_node_id(coord)
            for k, core in enumerate(senders):
                link, fwd = (k // 2) % links, k % 2 == 0
                peer = [coord[0], coord[1]]
                peer[sp_axis] = (peer[sp_axis] + (1 if fwd else -1)) % s_ring
                dst = mesh.get_fabric_node_id(ttnn.MeshCoordinate(*peer))
                fabric = list(ttnn.setup_fabric_connection(mesh, src, dst, link, prog, core))
                prog.kernels[ks].runtime_args[core.x][core.y].extend([1, *fabric, 0] if fwd else [0, 1, *fabric])
            prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
            mesh_prog[ttnn.MeshCoordinateRange(coord, coord)] = prog
            per_prog.append(r)
    return mesh_prog, per_prog
