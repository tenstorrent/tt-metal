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

Program B (hc_read_b): each worker's gate = sigmoid(act @ W_up[:, its columns]), gated = gate * xn, and the stream sum
on the stream-0 worker of each hidden column.

The rounding points follow the chain's; the summation order does not, so the result is close to it, not bitwise.
"""

import struct

import ttnn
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
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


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


def hc_read_a(h, scale, w_di, streams, eps, inject):
    """Program A of the read. h [1, 1, N, S*H] bf16 (one tile row), scale [1, 1, 1, S*H] fp32 TILE ((1 + w) / S per
    stream, row 0), w_di [1, 1, S*H, 32*ndi] bf16; inject: the last tile of di = xn @ w_di holds the inject logits
    (attention / MoE hyper-connection), else the final mixer -> (xn [1, 1, N, S*H] bf16, each stream RMS-normalized and
    scaled; act [1, 1, N, 32*nlr] bf16, silu of the low-rank tiles of di; gains [1, 1, N, 32] bf16, sigmoid of the
    inject logits, or None)."""
    mesh = h.device()
    grid = mesh.compute_with_storage_grid_size()
    hidden_tiles = h.shape[-1] // fp.TILE // streams
    ndi = w_di.shape[-1] // fp.TILE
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
    xy = [fp.noc_xy(mesh, c) for c in workers]
    group_xy = [[v for c in group for v in fp.noc_xy(mesh, c)] for group in reducers]
    xn = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, h.memory_config())
    act = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, h.shape[-2], nlr * fp.TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, h.memory_config()
    )
    gains = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, h.shape[-2], fp.TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, h.memory_config()
        )
        if inject
        else act  # unused: no reducer writes gains without an inject tile
    )

    pages = {
        "cps": cps,
        "ndi": ndi,
        "wdi": TILES_PER_WORKER * ndi,
        "group": max(b - a for a, b in zip(bounds, bounds[1:])),
        "subs": max(groups - 1, 1),
    }
    named = {name: index for name, (index, _, _) in {**WORKER_CBS, **SHARED_CBS, **REDUCER_CBS}.items()}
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
    )
    reader_args, writer_args, compute_args = [], [], []
    for k, core in enumerate(workers):
        first = k * TILES_PER_WORKER
        reducer = (k // cps) * cps
        is_reducer = int(k == reducer)
        group = next(g for g in range(groups) if k < bounds[g + 1])
        reader_args.append(
            (core, [h.buffer_address(), scale.buffer_address(), first, is_reducer, w_di.buffer_address()])
        )
        stream_xy = [v for j in range(reducer, reducer + cps) for v in xy[j]] if is_reducer else []
        writer_args.append(
            (
                core,
                [
                    xn.buffer_address(),
                    first,
                    *xy[reducer],
                    k - reducer,
                    is_reducer,
                    k - bounds[group],
                    *group_xy[group],
                    *stream_xy,
                ],
            )
        )
        compute_args.append((core, [is_reducer]))

    dsum_reader, dsum_writer, dsum_compute = [], [], []
    for g, group in enumerate(reducers):
        count, is_root = bounds[g + 1] - bounds[g], int(g == 0)
        for j, core in enumerate(group):
            is_gain = int(inject and j == nlr)
            dsum_reader.append((core, [count, is_root, groups - 1]))
            dsum_compute.append((core, [count, is_root, groups - 1, is_gain]))
            dsum_writer.append(
                (
                    core,
                    [
                        is_root,
                        *fp.noc_xy(mesh, reducers[0][j]),
                        g - 1 if g else NO_SLOT,  # unused by the root
                        act.buffer_address(),
                        gains.buffer_address(),
                        0 if is_gain else j,
                        is_gain,
                    ],
                )
            )

    kernels = [
        fp.reader_kernel(
            A_KERNELS["reader"],
            worker_cores,
            fp.accessor_args(h) + fp.accessor_args(scale) + fp.accessor_args(w_di),
            reader_args,
            named=named,
        ),
        fp.writer_kernel(A_KERNELS["writer"], worker_cores, fp.accessor_args(xn), writer_args, named=named),
        fp.compute_kernel(A_KERNELS["compute"], worker_cores, compute_args, named=named, fp32_dest=True),
        fp.reader_kernel(DSUM_KERNELS["reader"], reducer_cores, [], dsum_reader, named=named),
        fp.writer_kernel(
            DSUM_KERNELS["writer"],
            reducer_cores,
            fp.accessor_args(act) + fp.accessor_args(gains),
            dsum_writer,
            named=named,
        ),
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

    descriptors = cbs(WORKER_CBS, worker_cores) + cbs(SHARED_CBS, all_cores) + cbs(REDUCER_CBS, reducer_cores)
    sems = [
        fp.semaphore(SEM_GATHER, worker_cores),
        fp.semaphore(SEM_R, worker_cores),
        fp.semaphore(SEM_D, all_cores),
        fp.semaphore(SEM_SUB, reducer_cores),
    ]
    outputs = [xn, act, gains] if inject else [xn, act]
    fp.run([h, scale, w_di, *outputs], kernels, descriptors, sems)
    for t in outputs:
        t.update_tensor_topology(h.tensor_topology())
    return xn, act, (gains if inject else None)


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
    workers, _, cps = layout(streams, hidden_tiles, 0, grid)
    worker_cores = _ranges(workers)
    xy = [fp.noc_xy(mesh, c) for c in workers]
    x = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, xn.shape[-2], hidden_tiles * fp.TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh,
        xn.memory_config(),
    )

    pages = {"nlr": nlr, "wup": nlr * TILES_PER_WORKER, "sgather": (streams - 1) * TILES_PER_WORKER}
    named = {name: index for name, (index, _, _) in B_CBS.items()}
    named.update(tpc=TILES_PER_WORKER, nlr=nlr, streams=streams, width_tiles=width_tiles, sem_s=SEM_S)
    reader_args, writer_args, compute_args = [], [], []
    for k, core in enumerate(workers):
        first = k * TILES_PER_WORKER
        owner = k % cps
        is_owner = int(k == owner)
        reader_args.append((core, [act.buffer_address(), w_up.buffer_address(), xn.buffer_address(), first, is_owner]))
        writer_args.append((core, [x.buffer_address(), owner * TILES_PER_WORKER, is_owner, k // cps, *xy[owner]]))
        compute_args.append((core, [is_owner]))

    kernels = [
        fp.reader_kernel(
            B_KERNELS["reader"],
            worker_cores,
            fp.accessor_args(act) + fp.accessor_args(w_up) + fp.accessor_args(xn),
            reader_args,
            named=named,
        ),
        fp.writer_kernel(B_KERNELS["writer"], worker_cores, fp.accessor_args(x), writer_args, named=named),
        fp.compute_kernel(B_KERNELS["compute"], worker_cores, compute_args, named=named, fp32_dest=True),
    ]
    descriptors = [fp.cb_descriptor(i, dtype, pages.get(p, p), worker_cores) for i, dtype, p in B_CBS.values()]
    fp.run([act, w_up, xn, x], kernels, descriptors, [fp.semaphore(SEM_S, worker_cores)])
    x.update_tensor_topology(xn.tensor_topology())
    return x
