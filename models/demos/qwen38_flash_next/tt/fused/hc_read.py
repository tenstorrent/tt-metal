# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The hyper-connection read (HyperConnection._mix) as fused programs, decode (one tile row) only.

Work split: the residual h [1, 1, N, S*H] is S*H/32 tiles (320 for Flash-Next); each of the workers owns tpc
consecutive tiles of one stream (4: 80 workers, 20 per stream). The first worker of a stream is its reducer. Data stays
in the worker's L1 between stages; only small tiles cross cores:

Program A (hc_read_a):
- stream norm: each worker's partial sum of squares (one column tile) goes to its stream's reducer, which sums them,
  makes 1 / sqrt(mean + eps) and sends it back to the stream's workers; each then makes
  xn = x * (1 / rms) * (1 + w) / S, rounded to bf16 once (the RMSNorm of the chain: fp32 statistics, its weight fp32);
- di = xn @ W_di: each worker multiplies its tpc xn tiles by its tpc rows of W_di (fp32), and sends tile j of that
  partial to di reducer (j, g) of its worker group g; each sums its group's partials in fp32 (SFPU), and the root
  (g = 0) adds the other groups' sums, then makes act = silu(di) (a low-rank tile) or gains = sigmoid(di) (the inject
  tile), bf16 once.
- optional write stage in front (Task 113, the decode block boundary, tt/fused/boundary.py): with write=WriteStage(y,
  gains) each worker first makes its tiles of h' = h + y * 2 g_s (the addcmul of tt/fused/hc_write.py, rounded to bf16
  once from the fp32 dest), writes them to the new residual and normalizes h' straight from L1: the separate write
  program and its DRAM round trip go away. An fp32 y (GDN) is rounded to bf16 inside the program, by the SFPU
  conversion ttnn.typecast runs, before the multiply: the separate typecast goes away too.

Program B (hc_read_b): each worker's gate = sigmoid(act @ W_up[:, its columns]), gated = gate * xn, and the stream sum
on the stream-0 worker of each hidden column.

The merged read (hc_read_v2, switch QWEN38_HC_READ_V2, Task 137): A and B as one program on A's layout. xn stays in the
worker's L1 (no xn tensor), the di roots multicast act into every worker's L1 (no act tensor), W_up is read while di is
reduced, the stream reducer multicasts 1 / rms, the di group sums copy several partials per init. Every core runs the
same LLK sequence on the same data in the same order as A + B: bitwise the two programs.

The rounding points follow the chain's; the summation order does not, so the result is close to it, not bitwise.
"""

import struct
from dataclasses import dataclass

import ttnn
from models.demos.qwen38_flash_next.tt.fused import hc_write
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "hc_read"
TILES_PER_WORKER = 4
A_KERNELS = {k: fp.kernel_source(NAME, f"norm_{k}.cpp") for k in ("reader", "compute", "writer")}
DSUM_KERNELS = {k: fp.kernel_source(NAME, f"dsum_{k}.cpp") for k in ("reader", "compute", "writer")}
# (index, dtype, pages): str pages are sized per call.
WORKER_CBS = {
    "cb_x": (0, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_w": (1, ttnn.float32, TILES_PER_WORKER),
    "cb_scaler": (2, ttnn.bfloat16, 1),
    "cb_sq": (3, ttnn.float32, TILES_PER_WORKER),
    "cb_part": (4, ttnn.float32, 1),
    "cb_gather": (5, ttnn.float32, "cps"),  # one partial per worker of the stream
    "cb_r": (6, ttnn.float32, 1),
    "cb_rin": (7, ttnn.float32, 1),
    "cb_t": (8, ttnn.float32, TILES_PER_WORKER),
    "cb_xn": (9, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_wdi": (10, ttnn.bfloat16, "wdi"),  # tpc rows of W_di
    "cb_dpart": (11, ttnn.float32, "ndi"),
    "cb_out": (16, ttnn.bfloat16, TILES_PER_WORKER),
}
SHARED_CBS = {"cb_dgather": (12, ttnn.float32, "group")}  # on the workers too: one L1 address everywhere
REDUCER_CBS = {
    "cb_dsub": (13, ttnn.float32, "subs"),  # the other groups' sums, on the root
    "cb_dfwd": (14, ttnn.float32, 1),
    "cb_dout": (17, ttnn.bfloat16, 1),
}
SEM_GATHER, SEM_R, SEM_D, SEM_SUB = 0, 1, 2, 3
# Worker groups of the di sum: more groups split the serial fp32 sum (workers / groups partials, then groups - 1 more
# on the root), at ndi more cores each.
MAX_GROUPS = 4
# The root reducer's cb_dsub slot argument: the root never forwards its sum (dsum_writer takes that path only when
# is_root is 0, and asserts the slot is not this).
NO_SLOT = 0xFFFF_FFFF


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _ranges(cores):
    """The cores of a program's kernels, CBs and semaphores as few rectangles (fp.merged_core_ranges): with one range
    per core (113 for program A) dispatch writes the binaries core by core, a ~30 us gap before program A in the
    traced decode profile. Placement and runtime args (per core) are unchanged."""
    return fp.merged_core_ranges(cores)


def layout(streams, hidden_tiles, ndi, grid):
    """(workers, reducers, cps): worker k owns residual tiles [k*tpc, (k+1)*tpc), all in stream k // cps;
    reducers[g][j] sums tile j of di over worker group g (as many groups as the grid fits, up to MAX_GROUPS, and never
    more than workers: every group is nonempty). ndi = 0: no reducers (program B). All fill the grid in column-major
    order from (0, 0), workers first."""
    if streams < 1 or ndi < 0:
        raise ValueError(f"{streams} streams, {ndi} di tiles")
    if hidden_tiles < 1 or hidden_tiles % TILES_PER_WORKER:
        raise ValueError(f"{hidden_tiles} tiles per stream do not split into {TILES_PER_WORKER}-tile workers")
    cps = hidden_tiles // TILES_PER_WORKER
    n = streams * cps
    groups = min(MAX_GROUPS, n, (grid.x * grid.y - n) // ndi) if ndi else 0
    if ndi and groups < 1:
        raise ValueError(f"{n} workers and {ndi} reducers do not fit the {grid.x}x{grid.y} grid")
    cores = [ttnn.CoreCoord(k // grid.y, k % grid.y) for k in range(n + groups * ndi)]
    return cores[:n], [cores[n + g * ndi : n + (g + 1) * ndi] for g in range(groups)], cps


def _group_bounds(n, groups):
    """Worker k is in group g for bounds[g] <= k < bounds[g + 1]."""
    return [g * n // groups for g in range(groups + 1)]


def _interleaved_tile(t, dtype):
    """An interleaved (DRAM or L1) TILE tensor of this dtype: what the programs' tensor accessors read and write."""
    return (
        t is not None
        and t.dtype == dtype
        and t.layout == ttnn.TILE_LAYOUT
        and not t.is_sharded()
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def supports(h, scale, w_di, w_up, streams, inject):
    """Whether hc_read_a(h, scale, w_di, streams, eps, inject) then hc_read_b(act, xn, w_up, streams) take these
    operands; otherwise HyperConnection keeps the chain (prefill, or any other configuration):
    - h [1, 1, N, S*H]: one tile row of bf16, S = streams (1..32: the inject logits are columns of one tile), each
      stream whole TILES_PER_WORKER tile groups;
    - scale [1, 1, 1, S*H] fp32 (one padded tile row), as wide as h;
    - w_di [1, 1, S*H, 32*ndi] bf16: ndi tiles, the last the inject logits with inject, at least one low-rank tile;
    - w_up [1, 1, 32*nlr, S*H] bf16: one row of tiles per low-rank tile of w_di, as wide as h;
    - every operand interleaved TILE, on h's device; the workers plus the ndi di reducers fit the compute grid."""
    if not (1 <= streams <= fp.TILE and fp.is_row_tile(h) and _interleaved_tile(h, ttnn.bfloat16)):
        return False
    width = h.shape[-1]
    width_tiles, rem = divmod(width, fp.TILE)
    if rem or width_tiles % streams or (width_tiles // streams) < 1 or (width_tiles // streams) % TILES_PER_WORKER:
        return False
    if not (_interleaved_tile(scale, ttnn.float32) and scale.shape[-1] == width and scale.shape[-2] == 1):
        return False
    if not (_interleaved_tile(w_di, ttnn.bfloat16) and w_di.shape[-2] == width and w_di.shape[-1] % fp.TILE == 0):
        return False
    ndi = w_di.shape[-1] // fp.TILE
    nlr = ndi - int(inject)
    if nlr < 1:
        return False
    if not (_interleaved_tile(w_up, ttnn.bfloat16) and (w_up.shape[-2], w_up.shape[-1]) == (nlr * fp.TILE, width)):
        return False
    device = h.device()
    if any(t.device() != device for t in (scale, w_di, w_up)):
        return False
    grid = device.compute_with_storage_grid_size()
    return width_tiles // TILES_PER_WORKER + ndi <= grid.x * grid.y


# The write stage in front of the norm (Task 113, tt/fused/boundary.py): hc_read_a(write=WriteStage(y, gains)).
# cb_block takes y's dtype (write_cbs).
WRITE_CBS = {
    "cb_res": (18, ttnn.bfloat16, TILES_PER_WORKER),  # the residual's tiles (the norm reads h' from cb_x instead)
    "cb_block": (19, ttnn.bfloat16, TILES_PER_WORKER),  # the block output's tiles of the worker's hidden columns
    "cb_gain": (20, ttnn.bfloat16, 1),  # the write's gains, the worker's stream in column 0
    "cb_hout": (21, ttnn.bfloat16, TILES_PER_WORKER),  # h' for the new residual (the writer)
}
# The reader moves the stream's gain within one 16x16 face (kernels/hc_read/norm_reader.cpp): at most 16 streams.
MAX_WRITE_STREAMS = 16
# The block output dtypes the write stage takes: bf16, or fp32 (the GDN's all-reduced output), which the compute
# unpacks into the fp32 dest and rounds to bf16 with ttnn.typecast's own conversion before the multiply.
WRITE_BLOCK_DTYPES = (ttnn.bfloat16, ttnn.float32)


def write_cbs(block_dtype):
    """WRITE_CBS with cb_block in the block output's dtype."""
    if block_dtype not in WRITE_BLOCK_DTYPES:
        raise ValueError(f"the write stage takes a bf16 or fp32 block output, got {block_dtype}")
    index, _, pages = WRITE_CBS["cb_block"]
    return dict(WRITE_CBS, cb_block=(index, block_dtype, pages))


@dataclass(frozen=True)
class WriteStage:
    """The hyper-connection write folded in front of the read: h' = h + y * 2 g_s per stream (tt/fused/hc_write.py's
    addcmul), h' written out and kept in L1 as the norm's input. y [1, 1, N, H] bf16 or fp32 (the block output,
    reduced; fp32 is rounded to bf16 first, as ttnn.typecast rounds it), gains [1, 1, N, 32] bf16 (the previous read's:
    sigmoid of the inject logits in columns 0..S-1)."""

    y: object
    gains: object


@dataclass(frozen=True)
class ReadAIO:
    """Buffer addresses and TensorAccessor compile-time args of a read program's tensors, by name. Program A: h, scale,
    w_di, xn, act, gains (the read's output; act again for the final mixer); program B: act, w_up, xn, x; the merged
    read: h, scale, w_di, w_up, x, gains (x again for the final mixer). With a write stage also y, write_gains and
    h_out."""

    addresses: dict
    accessors: dict


def write_columns(worker, cps):
    """(stream, first hidden tile) of a worker in the layout of layout(): its tiles are hidden columns
    (worker % cps) * TILES_PER_WORKER ... of stream worker // cps."""
    return worker // cps, (worker % cps) * TILES_PER_WORKER


# ------------------------------------------------------------------------------------------- the merged read (v2)
# QWEN38_HC_READ_V2 (Task 137): program B folded into program A, one program per read. Program B's CBs on the workers
# (cb_act on every core: the di roots multicast into it at their own address of it). CB 22 and semaphore 4 stay free
# for the boundary's receive stage (the TP reduction inside the boundary, tt/fused/boundary.py "later").
GATE_CBS = {
    "cb_wup": (23, ttnn.bfloat16, "wup"),  # nlr rows x tpc columns of W_up
    "cb_gate": (25, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_gated": (26, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_sgather": (27, ttnn.bfloat16, "sgather"),  # the other streams' gated tiles, on the column owner
    "cb_mixed": (28, ttnn.bfloat16, TILES_PER_WORKER),  # the owner's block-input tiles (x)
}
ACT_CBS = {"cb_act": (24, ttnn.bfloat16, "nlr")}
# The merged read's semaphores, after program A's (SEM_GATHER .. SEM_SUB): SEM_ACT the act tiles landed (nlr multicast
# increments), SEM_GATE_STREAMS the other streams' gated tiles landed on the owner, SEM_ONE a constant 1 (the source
# word of the 1 / rms flag's multicast set).
SEM_ACT, SEM_GATE_STREAMS, SEM_ONE = 5, 6, 7
# The root that collects the act tiles and multicasts them to the workers in one block (dsum_writer.cpp): a multicast
# per root to the same worker rectangles stalled one of them by up to ~40 us at random (traced Galaxy profile).
ACT_COLLECTOR_PAGE = 0
# NoC rectangles of one multicast destination set (kernels/hc_read/mcast_rects.h): the column-major worker block
# splits where the NoC coordinates of the logical columns are not adjacent, and a stream starting or ending inside a
# column adds a partial column on each side.
MAX_RECTS = 4
RECT_FIELDS = 5  # x0, y0, x1, y1, dests
RECT_ARGS = 1 + RECT_FIELDS * MAX_RECTS  # the count, then the rectangles


def mcast_rects(cores, noc_xy, sender=None):
    """The NoC rectangles that cover exactly `cores` (logical CoreCoords): [(x0, y0, x1, y1, dests)], dests the cores a
    non-loopback multicast from `sender` (a logical core, or None) reaches in that rectangle (the sender itself is
    skipped; a rectangle that holds only the sender is left out). Each rectangle's every NoC coordinate is one of the
    cores (a multicast writes every node it spans). Raises ValueError for more than MAX_RECTS rectangles."""
    xy = {(c.x, c.y): tuple(noc_xy(c)) for c in cores}
    if len(set(xy.values())) != len(xy):
        raise ValueError("two cores share a NoC coordinate")
    sender_xy = None if sender is None else tuple(noc_xy(sender))
    columns = {}
    for x, y in xy.values():
        columns.setdefault(x, []).append(y)
    segments = []  # (x, y0, y1): the contiguous NoC runs of each NoC column
    for x in sorted(columns):
        ys = sorted(columns[x])
        run_start = ys[0]
        for prev, y in zip(ys, ys[1:]):
            if y != prev + 1:
                segments.append((x, run_start, prev))
                run_start = y
        segments.append((x, run_start, ys[-1]))
    rects = []
    for x, y0, y1 in segments:
        last = rects[-1] if rects else None
        extends_last = last is not None and last[2] == x - 1 and (last[1], last[3]) == (y0, y1)
        if extends_last:
            rects[-1] = (last[0], y0, x, y1)
        else:
            rects.append((x, y0, x, y1))
    out = []
    for x0, y0, x1, y1 in rects:
        area = (x1 - x0 + 1) * (y1 - y0 + 1)
        has_sender = sender_xy is not None and x0 <= sender_xy[0] <= x1 and y0 <= sender_xy[1] <= y1
        dests = area - int(has_sender)
        if dests:
            out.append((x0, y0, x1, y1, dests))
    if len(out) > MAX_RECTS:
        raise ValueError(f"{len(cores)} cores need {len(out)} NoC rectangles, the kernels take {MAX_RECTS}")
    return out


def rect_args(rects):
    """The kernels' runtime-arg block of rectangles (mcast_rects.h): count, then MAX_RECTS x RECT_FIELDS (zeros
    past the count)."""
    if len(rects) > MAX_RECTS:
        raise ValueError(f"{len(rects)} rectangles, the kernels take {MAX_RECTS}")
    flat = [v for r in rects for v in r]
    return [len(rects)] + flat + [0] * (RECT_ARGS - 1 - len(flat))


NO_RECTS = rect_args([])


def read_a_program(grid, noc_xy, streams, hidden_tiles, ndi, eps, inject, io, write=False, block_dtype=ttnn.bfloat16):
    """Program A as (kernels, CBs, semaphores) for generic_op, from the tensors' addresses and accessor args (io,
    ReadAIO) only: no device access, so it is built and checked on the host. noc_xy(core) -> the NoC x, y of a logical
    worker core. write: with the write stage (io has y, write_gains and h_out); block_dtype: y's dtype
    (WRITE_BLOCK_DTYPES)."""
    return _read_program(grid, noc_xy, streams, hidden_tiles, ndi, eps, inject, io, write, block_dtype, gate=False)[:3]


def read_v2_program(grid, noc_xy, streams, hidden_tiles, ndi, eps, inject, io, write=False, block_dtype=ttnn.bfloat16):
    """The merged read (QWEN38_HC_READ_V2) as (kernels, CBs, semaphores): program A with program B's gate stage on the
    same workers (no xn / act tensors), the 1 / rms scatter and the act hand-off as multicasts, the di group sums
    batched. io (ReadAIO) has h, scale, w_di, w_up, x (the block input, the output), gains (with inject; else a
    placeholder) and, with a write stage, y, write_gains, h_out. Same layout, same sums in the same order as
    read_a_program + read_b_program: bitwise the two programs."""
    return _read_program(grid, noc_xy, streams, hidden_tiles, ndi, eps, inject, io, write, block_dtype, gate=True)[:3]


def _read_program(grid, noc_xy, streams, hidden_tiles, ndi, eps, inject, io, write, block_dtype, gate):
    """-> (kernels, CBs, semaphores, per-core runtime args of each kernel, as given to it): the last for _program."""
    if write and streams > MAX_WRITE_STREAMS:
        raise ValueError(f"the write stage takes at most {MAX_WRITE_STREAMS} streams, got {streams}")
    block_cbs = write_cbs(block_dtype)
    block_fp32 = int(write and block_dtype == ttnn.float32)
    addr, acc = io.addresses, io.accessors
    nlr = ndi - int(inject)
    if nlr < 1:
        raise ValueError(f"W_di has {ndi} tiles: no low-rank tile besides the inject one (inject {inject})")
    workers, reducers, cps = layout(streams, hidden_tiles, ndi, grid)
    n, groups = len(workers), len(reducers)
    bounds = _group_bounds(n, groups)
    if groups < 1 or any(lo >= hi for lo, hi in zip(bounds, bounds[1:])):
        raise ValueError(f"di reducer groups {bounds} of {n} workers: a group without workers")
    flat_reducers = [c for group in reducers for c in group]
    worker_cores, reducer_cores = _ranges(workers), _ranges(flat_reducers)
    all_cores = _ranges(workers + flat_reducers)
    xy = [noc_xy(c) for c in workers]
    group_xy = [[v for c in group for v in noc_xy(c)] for group in reducers]
    if gate:
        # The 1 / rms multicast of each stream reducer to its stream, and the act multicast of the roots to all.
        stream_rects = [
            mcast_rects(workers[s * cps : (s + 1) * cps], noc_xy, sender=workers[s * cps]) for s in range(streams)
        ]
        worker_rects = mcast_rects(workers, noc_xy)
        sender_inside = any(dests != (x1 - x0 + 1) * (y1 - y0 + 1) for x0, y0, x1, y1, dests in worker_rects)
        if sender_inside:
            raise ValueError("the act multicast's rectangles must not hold a sender")

    pages = {
        "cps": cps,
        "ndi": ndi,
        "wdi": TILES_PER_WORKER * ndi,
        "group": max(b - a for a, b in zip(bounds, bounds[1:])),
        "subs": max(groups - 1, 1),
        "nlr": nlr,
        "wup": nlr * TILES_PER_WORKER,
        "sgather": max(streams - 1, 1) * TILES_PER_WORKER,
    }
    tables = {**WORKER_CBS, **SHARED_CBS, **REDUCER_CBS, **WRITE_CBS, **GATE_CBS, **ACT_CBS}
    named = {name: index for name, (index, _, _) in tables.items()}
    named.update(
        tpc=TILES_PER_WORKER,
        cps=cps,
        ndi=ndi,
        workers=n,
        sem_gather=SEM_GATHER,
        sem_r=SEM_R,
        sem_d=SEM_D,
        sem_sub=SEM_SUB,
        inv_h=_f32_bits(1.0 / (hidden_tiles * fp.TILE)),
        eps=_f32_bits(eps),
        fuse_write=int(write),
        block_fp32=block_fp32,
        # The merged read (placeholders in program A: every kernel source names them).
        fuse_gate=int(gate),
        mcast_rms=int(gate),
        batched_dsum=int(gate),
        nlr=nlr,
        streams=streams,
        width_tiles=streams * hidden_tiles,
        sem_act=SEM_ACT,
        sem_s=SEM_GATE_STREAMS,
        sem_one=SEM_ONE,
        max_rects=MAX_RECTS,
    )
    reader_args, writer_args, compute_args = [], [], []
    for k, core in enumerate(workers):
        first = k * TILES_PER_WORKER
        reducer = (k // cps) * cps
        is_reducer = int(k == reducer)
        owner = k % cps  # the stream-0 worker of the worker's hidden columns (the gate stage's stream sum)
        is_owner = int(k == owner)
        group = next(g for g in range(groups) if k < bounds[g + 1])
        reader = [addr["h"], addr["scale"], first, is_reducer, addr["w_di"]]
        if write:
            reader += [addr["y"], addr["write_gains"], *write_columns(k, cps)]
        if gate:
            named["gate_arg"] = len(reader)  # the same on every worker (the write's args are on all or none)
            reader += [addr["w_up"], is_owner]
        reader_args.append((core, reader))
        out_addr = 0 if gate else addr["xn"]  # the merged read writes no xn
        writer = [out_addr, first, *xy[reducer], k - reducer, is_reducer, k - bounds[group], *group_xy[group]]
        if gate:
            writer += rect_args(stream_rects[k // cps]) if is_reducer else NO_RECTS
        else:
            writer += [v for j in range(reducer, reducer + cps) for v in xy[j]] if is_reducer else []
        writer += [addr["h_out"]] if write else []
        if gate:
            writer += [addr["x"], owner * TILES_PER_WORKER, is_owner, k // cps, *xy[owner]]
        writer_args.append((core, writer))
        compute_args.append((core, [is_reducer, is_owner] if gate else [is_reducer]))
    named.setdefault("gate_arg", 0)  # program A: the gate args do not exist

    dsum_reader, dsum_writer, dsum_compute = [], [], []
    for g, group in enumerate(reducers):
        count, is_root = bounds[g + 1] - bounds[g], int(g == 0)
        for j, core in enumerate(group):
            is_gain = int(inject and j == nlr)
            dsum_reader.append((core, [count, is_root, groups - 1]))
            dsum_compute.append((core, [count, is_root, groups - 1, is_gain]))
            writer = [
                is_root,
                *noc_xy(reducers[0][j]),
                g - 1 if g else NO_SLOT,  # unused by the root
                0 if gate else addr["act"],  # the merged read multicasts act instead
                addr["gains"],
                0 if is_gain else j,
                is_gain,
            ]
            if gate:
                # The act hand-off goes through one collector (the page-0 root): the other low-rank roots write their
                # tile into its cb_act, it multicasts all nlr to the workers (kernels/hc_read/dsum_writer.cpp).
                is_collector = int(is_root and j == ACT_COLLECTOR_PAGE)
                writer += rect_args(worker_rects) if is_collector else NO_RECTS
                writer += [is_collector, *noc_xy(reducers[0][ACT_COLLECTOR_PAGE])]
            dsum_writer.append((core, writer))

    # Without the write stage the kernels still take the y / gains / h' accessor args (placeholders, never used): a
    # TensorAccessorArgs past the last compile-time arg does not compile even where it is not read. The same for the
    # merged read's W_up and x in program A, and program A's xn and act in the merged read.
    placeholder = acc["x"] if gate else acc["xn"]
    write_acc = acc["y"] + acc["write_gains"] if write else acc["h"] + acc["h"]
    hout_acc = acc["h_out"] if write else placeholder
    wup_acc = acc["w_up"] if gate else acc["h"]
    xn_acc = placeholder
    act_acc = acc["gains"] if gate else acc["act"]
    kernels = [
        fp.reader_kernel(
            A_KERNELS["reader"],
            worker_cores,
            acc["h"] + acc["scale"] + acc["w_di"] + write_acc + wup_acc,
            reader_args,
            named=named,
        ),
        fp.writer_kernel(A_KERNELS["writer"], worker_cores, xn_acc + hout_acc + placeholder, writer_args, named=named),
        fp.compute_kernel(
            A_KERNELS["compute"],
            worker_cores,
            compute_args,
            named=named,
            fp32_dest=True,
            # An fp32 block output unpacked straight into the fp32 dest: the FPU path would truncate it to tf32 before
            # the rounding to bf16 (ttnn.typecast unpacks it the same way).
            unpack_to_dest_fp32=[block_cbs["cb_block"][0]] if block_fp32 else (),
        ),
        fp.reader_kernel(DSUM_KERNELS["reader"], reducer_cores, [], dsum_reader, named=named),
        fp.writer_kernel(DSUM_KERNELS["writer"], reducer_cores, act_acc + acc["gains"], dsum_writer, named=named),
        fp.compute_kernel(
            DSUM_KERNELS["compute"],
            reducer_cores,
            dsum_compute,
            named=named,
            fp32_dest=True,
            unpack_to_dest_fp32=[SHARED_CBS["cb_dgather"][0], REDUCER_CBS["cb_dsub"][0]],
        ),
    ]

    def cbs(table, cores):
        return [fp.cb_descriptor(index, dtype, pages.get(p, p), cores) for index, dtype, p in table.values()]

    # The merged read keeps xn in cb_xn and writes no xn tensor: no cb_out.
    worker_table = {k: v for k, v in WORKER_CBS.items() if not (gate and k == "cb_out")}
    descriptors = cbs(worker_table, worker_cores) + cbs(SHARED_CBS, all_cores) + cbs(REDUCER_CBS, reducer_cores)
    if write:
        descriptors += cbs(block_cbs, worker_cores)
    if gate:
        descriptors += cbs(GATE_CBS, worker_cores) + cbs(ACT_CBS, all_cores)
    sems = [
        fp.semaphore(SEM_GATHER, worker_cores),
        fp.semaphore(SEM_R, worker_cores),
        fp.semaphore(SEM_D, all_cores),
        fp.semaphore(SEM_SUB, reducer_cores),
    ]
    if gate:
        sems += [
            fp.semaphore(SEM_ACT, all_cores),  # raised on the workers; its address read on the roots
            fp.semaphore(SEM_GATE_STREAMS, worker_cores),
            fp.semaphore(SEM_ONE, worker_cores, initial=1),
        ]
    args = [reader_args, writer_args, compute_args, dsum_reader, dsum_writer, dsum_compute]
    return kernels, descriptors, sems, args


def _write_front(h, streams, write, allocate, tensors, inputs):
    """The write stage's tensors (program A and the merged read alike): checks them, adds y, write_gains and the new
    residual h_out to tensors and y, write_gains to inputs -> h_out (None without write)."""
    if write is None:
        return None
    if not write_supports(h, write.y, write.gains, streams):
        raise ValueError(
            "the write stage takes one tile row of interleaved TILE residual and gains (bf16) and y (bf16 or fp32)"
        )
    h_out = allocate(h.shape[-1])
    tensors.update(y=write.y, write_gains=write.gains, h_out=h_out)
    inputs += [write.y, write.gains]
    return h_out


# A read program is built once per _program key and each launch only puts its tensors' buffer addresses into the
# cached descriptors: building one (layout, NoC coordinates, multicast rectangles, the per-core args of ~200 cores)
# costs ~1 ms of host time (2026-11-28, host builder alone), paid per eager read and per read of a trace capture. The
# addresses sit at fixed places in the per-core runtime args; the first build finds them by giving tensor i the
# placeholder address ADDRESS_MARK + i, a value no other runtime arg takes (core coordinates, counts and flags are
# small, NO_SLOT is 0xFFFFFFFF).
ADDRESS_MARK = 0xADD0_0000
_PROGRAMS = {}  # _program key -> CachedRead


@dataclass(frozen=True)
class CachedRead:
    """A read program for one key: its kernels, CBs and semaphores, the tensor names in placeholder order, and per
    kernel with addresses (kernel, per-core args with placeholders, [(core index, arg index, tensor index)])."""

    kernels: list
    cbs: list
    sems: list
    names: tuple
    slots: list

    def runtime_args(self, tensors):
        """(kernel, [(core, args)]) pairs with these tensors' addresses for fp.run."""
        addresses = [tensors[name].buffer_address() for name in self.names]
        out = []
        for kernel, template, places in self.slots:
            per_core = [list(args) for _, args in template]
            for core, arg, tensor in places:
                per_core[core][arg] = addresses[tensor]
            out.append((kernel, [(core, args) for (core, _), args in zip(template, per_core)]))
        return out


def mesh_key(mesh):
    """What a read program depends on of the mesh: the architecture and compute grid (fp.device_key) and the NoC
    coordinates of the grid's first and last worker (the multicast rectangles and the kernels' NoC args), so a mesh
    with another core translation never shares a program or a v2_layout_fits answer. Unlike id(mesh) it stays valid
    when a mesh is closed and another one gets its Python id."""
    grid = mesh.compute_with_storage_grid_size()
    corners = (ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
    return (str(mesh.arch()), grid.x, grid.y, *(fp.noc_xy(mesh, core) for core in corners))


def _program(kind, tensors, build, *key):
    """The CachedRead of a read program: kind ("a", "b", "v2") and key (its build arguments besides the tensors), the
    mesh (mesh_key) and each tensor's shape, dtype and memory config (the accessor args). build(io) -> (kernels, CBs,
    semaphores, per-core args) as _read_program."""
    mesh = next(iter(tensors.values())).device()
    shapes = tuple((name, tuple(t.padded_shape), str(t.dtype), repr(t.memory_config())) for name, t in tensors.items())
    full_key = (kind, mesh_key(mesh), shapes, *key)
    cached = _PROGRAMS.get(full_key)
    if cached is not None:
        return cached
    names = tuple(tensors)
    marks = {name: ADDRESS_MARK + i for i, name in enumerate(names)}
    io = ReadAIO(addresses=marks, accessors={k: fp.accessor_args(t) for k, t in tensors.items()})
    kernels, cbs, sems, args = build(io)
    slots = []
    for kernel, per_core in zip(kernels, args):
        places = [
            (c, a, value - ADDRESS_MARK)
            for c, (_, core_args) in enumerate(per_core)
            for a, value in enumerate(core_args)
            if ADDRESS_MARK <= value < ADDRESS_MARK + len(names)
        ]
        if places:
            slots.append((kernel, [(core, list(core_args)) for core, core_args in per_core], places))
    _PROGRAMS[full_key] = cached = CachedRead(kernels, cbs, sems, names, slots)
    return cached


def _launch(cached, io_tensors, tensors):
    """Run a CachedRead on these tensors (by name, as _program got them)."""
    fp.run(io_tensors, cached.kernels, cached.cbs, cached.sems, runtime_args=cached.runtime_args(tensors))


def hc_read_a(h, scale, w_di, streams, eps, inject, write=None):
    """Program A of the read. h [1, 1, N, S*H] bf16 (one tile row), scale [1, 1, 1, S*H] fp32 TILE ((1 + w) / S per
    stream, row 0), w_di [1, 1, S*H, 32*ndi] bf16; inject: the last tile of di = xn @ w_di holds the inject logits
    (attention / MoE hyper-connection), else the final mixer -> (xn [1, 1, N, S*H] bf16, each stream RMS-normalized and
    scaled; act [1, 1, N, 32*nlr] bf16, silu of the low-rank tiles of di; gains [1, 1, N, 32] bf16, sigmoid of the
    inject logits, or None).
    write (WriteStage, Task 113): the read runs on h' = h + y * 2 g_s instead of h, and returns (h', xn, act, gains)
    with h' [1, 1, N, S*H] bf16 like h (the separate hc_write's addcmul, rounded once from the fp32 dest)."""
    mesh = h.device()
    grid = mesh.compute_with_storage_grid_size()
    hidden_tiles = h.shape[-1] // fp.TILE // streams
    ndi = w_di.shape[-1] // fp.TILE
    nlr = ndi - int(inject)
    rows = h.shape[-2]

    def allocate(width):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, h.memory_config()
        )

    xn = allocate(h.shape[-1])
    act = allocate(nlr * fp.TILE)
    gains = allocate(fp.TILE) if inject else act  # unused without an inject tile: no reducer writes it
    tensors = {"h": h, "scale": scale, "w_di": w_di, "xn": xn, "act": act, "gains": gains}
    inputs = [h, scale, w_di]
    outputs = [xn, act, gains] if inject else [xn, act]
    h_out = _write_front(h, streams, write, allocate, tensors, inputs)
    if h_out is not None:
        outputs = [h_out] + outputs
    fuse_write, block_dtype = write is not None, ttnn.bfloat16 if write is None else write.y.dtype

    def build(io):
        noc = lambda core: fp.noc_xy(mesh, core)
        return _read_program(grid, noc, streams, hidden_tiles, ndi, eps, inject, io, fuse_write, block_dtype, False)

    cached = _program("a", tensors, build, streams, hidden_tiles, ndi, eps, inject, fuse_write, str(block_dtype))
    _launch(cached, inputs + outputs, tensors)
    for t in outputs:
        t.update_tensor_topology(h.tensor_topology())
    result = (xn, act, (gains if inject else None))
    return result if write is None else (outputs[0], *result)


def v2_layout_fits(grid, noc_xy, streams, hidden_tiles, ndi):
    """Whether the merged read's multicasts fit the kernels on this grid: every stream's workers and all workers as at
    most MAX_RECTS NoC rectangles (layout() as program A's; ValueError where that does not fit)."""
    try:
        workers, _, cps = layout(streams, hidden_tiles, ndi, grid)
        for s in range(streams):
            mcast_rects(workers[s * cps : (s + 1) * cps], noc_xy, sender=workers[s * cps])
        mcast_rects(workers, noc_xy)
    except ValueError:
        return False
    return True


_V2_FITS = {}  # (mesh_key, streams, hidden tiles, ndi) -> v2_layout_fits on such a mesh


def v2_supports(h, scale, w_di, w_up, streams, inject):
    """Whether hc_read_v2 takes these operands: those supports() takes, and the merged read's multicast rectangles fit
    the mesh's NoC coordinates (v2_layout_fits). Otherwise the caller runs hc_read_a + hc_read_b."""
    if not supports(h, scale, w_di, w_up, streams, inject):
        return False
    mesh = h.device()
    hidden_tiles = h.shape[-1] // fp.TILE // streams
    ndi = w_di.shape[-1] // fp.TILE
    key = (mesh_key(mesh), streams, hidden_tiles, ndi)
    if key not in _V2_FITS:
        grid = mesh.compute_with_storage_grid_size()
        _V2_FITS[key] = v2_layout_fits(grid, lambda core: fp.noc_xy(mesh, core), streams, hidden_tiles, ndi)
    return _V2_FITS[key]


def hc_read_v2(h, scale, w_di, w_up, streams, eps, inject, write=None):
    """The merged read (QWEN38_HC_READ_V2): hc_read_a then hc_read_b as one program, bitwise the two. Operands as
    theirs (v2_supports) -> (x [1, 1, N, H] bf16 the block input, gains [1, 1, N, 32] bf16 or None for the final
    mixer); with write (WriteStage, as hc_read_a's) -> (h', x, gains)."""
    mesh = h.device()
    grid = mesh.compute_with_storage_grid_size()
    hidden_tiles = h.shape[-1] // fp.TILE // streams
    ndi = w_di.shape[-1] // fp.TILE
    rows = h.shape[-2]

    def allocate(width):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, rows, width]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, h.memory_config()
        )

    x = allocate(hidden_tiles * fp.TILE)
    gains = allocate(fp.TILE) if inject else None
    # Without an inject tile no reducer writes gains: x stands in for its address and accessor.
    tensors = {"h": h, "scale": scale, "w_di": w_di, "w_up": w_up, "x": x, "gains": gains if inject else x}
    inputs = [h, scale, w_di, w_up]
    outputs = [x, gains] if inject else [x]
    h_out = _write_front(h, streams, write, allocate, tensors, inputs)
    if h_out is not None:
        outputs = [h_out] + outputs
    fuse_write, block_dtype = write is not None, ttnn.bfloat16 if write is None else write.y.dtype

    def build(io):
        noc = lambda core: fp.noc_xy(mesh, core)
        return _read_program(grid, noc, streams, hidden_tiles, ndi, eps, inject, io, fuse_write, block_dtype, True)

    cached = _program("v2", tensors, build, streams, hidden_tiles, ndi, eps, inject, fuse_write, str(block_dtype))
    _launch(cached, inputs + outputs, tensors)
    for t in outputs:
        t.update_tensor_topology(h.tensor_topology())
    result = (x, gains)
    return result if write is None else (h_out, *result)


def write_supports(h, y, gains, streams):
    """Whether the write stage takes these operands: one tile row (decode) of those of the separate write
    (hc_write.supports: interleaved bf16 TILE, y one stream wide, one gains tile), y in bf16 or fp32
    (WRITE_BLOCK_DTYPES)."""
    return fp.is_row_tile(h) and hc_write.supports(h, y, gains, streams, block_dtypes=WRITE_BLOCK_DTYPES)


B_KERNELS = {k: fp.kernel_source(NAME, f"gate_{k}.cpp") for k in ("reader", "compute", "writer")}
B_CBS = {
    "cb_wup": (1, ttnn.bfloat16, "wup"),  # nlr rows x tpc columns of W_up
    "cb_xn": (2, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_act": (3, ttnn.bfloat16, "nlr"),
    "cb_gate": (5, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_gated": (6, ttnn.bfloat16, TILES_PER_WORKER),
    "cb_sgather": (7, ttnn.bfloat16, "sgather"),  # the other streams' gated tiles, on the column owner
    "cb_x": (16, ttnn.bfloat16, TILES_PER_WORKER),
}
SEM_S = 0


def read_b_program(grid, noc_xy, streams, hidden_tiles, nlr, io):
    """Program B as (kernels, CBs, semaphores) from its tensors' addresses and accessor args (io, ReadAIO: act, w_up,
    xn, x) only, as read_a_program: built and checked on the host."""
    return _read_b_program(grid, noc_xy, streams, hidden_tiles, nlr, io)[:3]


def _read_b_program(grid, noc_xy, streams, hidden_tiles, nlr, io):
    """-> (kernels, CBs, semaphores, per-core runtime args of each kernel), as _read_program."""
    addr, acc = io.addresses, io.accessors
    width_tiles = streams * hidden_tiles
    workers, _, cps = layout(streams, hidden_tiles, 0, grid)
    worker_cores = _ranges(workers)
    xy = [noc_xy(c) for c in workers]
    pages = {"nlr": nlr, "wup": nlr * TILES_PER_WORKER, "sgather": (streams - 1) * TILES_PER_WORKER}
    named = {name: index for name, (index, _, _) in B_CBS.items()}
    named.update(tpc=TILES_PER_WORKER, nlr=nlr, streams=streams, width_tiles=width_tiles, sem_s=SEM_S)
    reader_args, writer_args, compute_args = [], [], []
    for k, core in enumerate(workers):
        first = k * TILES_PER_WORKER
        owner = k % cps
        is_owner = int(k == owner)
        reader_args.append((core, [addr["act"], addr["w_up"], addr["xn"], first, is_owner]))
        writer_args.append((core, [addr["x"], owner * TILES_PER_WORKER, is_owner, k // cps, *xy[owner]]))
        compute_args.append((core, [is_owner]))

    kernels = [
        fp.reader_kernel(
            B_KERNELS["reader"], worker_cores, acc["act"] + acc["w_up"] + acc["xn"], reader_args, named=named
        ),
        fp.writer_kernel(B_KERNELS["writer"], worker_cores, acc["x"], writer_args, named=named),
        fp.compute_kernel(B_KERNELS["compute"], worker_cores, compute_args, named=named, fp32_dest=True),
    ]
    descriptors = [fp.cb_descriptor(i, dtype, pages.get(p, p), worker_cores) for i, dtype, p in B_CBS.values()]
    sems = [fp.semaphore(SEM_S, worker_cores)]
    return kernels, descriptors, sems, [reader_args, writer_args, compute_args]


def hc_read_b(act, xn, w_up, streams):
    """Program B of the read. act [1, 1, N, 32*nlr] and xn [1, 1, N, S*H] bf16 from hc_read_a, w_up
    [1, 1, 32*nlr, S*H] bf16 -> x [1, 1, N, H] bf16, the block input: the streams of sigmoid(act @ w_up) * xn summed."""
    mesh = xn.device()
    grid = mesh.compute_with_storage_grid_size()
    width_tiles = xn.shape[-1] // fp.TILE
    hidden_tiles = width_tiles // streams
    nlr = w_up.shape[-2] // fp.TILE
    if nlr < 1 or act.shape[-1] != nlr * fp.TILE:
        raise ValueError(f"act has {act.shape[-1]} columns, W_up {nlr} tile rows")
    x = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, xn.shape[-2], hidden_tiles * fp.TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        xn.memory_config(),
    )
    tensors = {"act": act, "w_up": w_up, "xn": xn, "x": x}

    def build(io):
        return _read_b_program(grid, lambda core: fp.noc_xy(mesh, core), streams, hidden_tiles, nlr, io)

    _launch(_program("b", tensors, build, streams, hidden_tiles, nlr), [act, w_up, xn, x], tensors)
    x.update_tensor_topology(xn.tensor_topology())
    return x
