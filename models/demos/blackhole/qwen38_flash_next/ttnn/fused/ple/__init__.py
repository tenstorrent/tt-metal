# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``ple``: the parallel-lookup-embedding layer's device body (``Qwen38TTNNPLE.forward_prepared``) as fused programs.

Each stage issues the chain's LLK calls in the chain's order around the chain's collectives; ``gate`` runs everything
of ``_gate`` after the key/query norm all_gathers as one program on one core (see kernels/gate_compute.cpp)."""

from __future__ import annotations

import math
import os

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "ple"
TP_AXIS = 1
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP_SIZE  # per device
BRANCHES = 4
GLOBAL_TILES = HIDDEN // fp.TILE  # 80
LOCAL_TILES = LOCAL_HIDDEN // fp.TILE  # per device
GATE_SCALE = HIDDEN**-0.5
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
NORM_COMPUTE = fp.kernel_source(NAME, "norm_gamma_rows_compute.cpp")
NORM_BLOCK = math.gcd(LOCAL_TILES, 4)  # tiles per norm / stream batch (divides LOCAL_TILES)
STATS_TILES = TP_SIZE  # gathered stats tiles per row-block
EPS = 1e-6
CONV_COMPUTE = fp.kernel_source(NAME, "conv_compute.cpp")
CONV_READER = fp.kernel_source(NAME, "conv_reader.cpp")
CONV_DEFINES = [("PLE_BLOCK_TILES", str(LOCAL_TILES))]
CONV_WRITER = fp.kernel_source(NAME, "conv_writer.cpp")
CONV_STATE_LENGTH = 9
CONV_TAPS = 4
CONV_DILATION = 3
MAC_FORM = 0  # 0: the SFPU mac(row, tap, acc) = row * tap + acc; 1: the FPU row * tap, then + acc
DOTS_COMPUTE = fp.kernel_source(NAME, "dots_compute.cpp")
GATE_COMPUTE = fp.kernel_source(NAME, "gate_compute.cpp")
GATE_READER = fp.kernel_source(NAME, "gate_reader.cpp")
GATE_WRITER = fp.kernel_source(NAME, "gate_writer.cpp")
ROW_TILES_CORES = 10
ROW_TILES_WRITER = fp.kernel_source(NAME, "row_tiles_writer.cpp")
PRODUCTS_COMPUTE = fp.kernel_source(NAME, "products_compute.cpp")
# The switches below apply at TP=4, the shapes their programs were proven on; other TP sizes run the per-norm programs.
ROW_TILES_ENV = "QWEN38_PLE_ROW_TILES"  # 0: the host row's tilize runs as ttnn.to_layout
ROW_TILES_MAX_ROWS = 16
ROWS_FUSED_ENV = "QWEN38_PLE_ROWS_FUSED"  # 0: the verify rows' PLE runs the chain (forward_prepared_rows)
ROWS_FUSED_MAX = 8  # the verify rows (k + 1); prefill's 32 / 128-row blocks keep the chain
ROWS_DRAM_SHARDED_ENV = "QWEN38_PLE_ROWS_DRAM_SHARDED"  # 0: the rows' linears on their own interleaved weights
ROWS_PAIR_ENV = "QWEN38_PLE_ROWS_PAIR"  # 0: the rows' key and query norms one by one
PAIR_NORMS_ENV = "QWEN38_PLE_PAIR_NORMS"  # 0: the key and query group norms and their gathers run one by one
GATE_PRODUCTS_ENV = "QWEN38_PLE_GATE_PRODUCTS"  # 0: the pair's norms are gathered and the gate core forms the products
GATE_ROW_SFPU_ENV = "QWEN38_PLE_GATE_ROW_SFPU"  # 0: the gate's fold, scalar chain and products run on whole tiles
_CONSTANTS: dict[int, tuple] = {}


def constants(mesh):
    """Per mesh, uploaded once: the fp32 tile filled with 2560^-0.5 (binary_ng's scalar operand) and the bf16 zero
    tile (the repeat's padding rows)."""

    key = id(mesh)
    if key not in _CONSTANTS:
        scale = torch.full((1, 1, fp.TILE, fp.TILE), GATE_SCALE, dtype=torch.float32)
        zero = torch.zeros(1, 1, fp.TILE, fp.TILE)
        _CONSTANTS[key] = (
            ttnn.from_torch(
                scale, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
            ),
            ttnn.from_torch(
                zero, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
            ),
        )
    return _CONSTANTS[key]


def _expect(tensor, shape, dtype, label):
    got = tuple(int(v) for v in tensor.shape)
    if got != shape or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{label} must be {dtype} TILE {shape}, got {tensor.dtype} {tensor.layout} {got}")


def _one_core(mesh):
    core = ttnn.CoreCoord(0, 0)
    return core, ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def row_tiles(row):
    """``ttnn.to_layout(row, TILE)`` of the PLE host rows, ROW_MAJOR bf16 ``[1,1,R,640]`` (R <= 16): rows
    0..R-1 hold the rows, the others are zero, bit for bit the tilize's zero padding."""

    got = tuple(int(v) for v in row.shape)
    rows = got[2] if len(got) == 4 else 0
    if got != (1, 1, rows, LOCAL_HIDDEN) or not 1 <= rows <= ROW_TILES_MAX_ROWS:
        raise ValueError(f"PLE host rows must be [1,1,R,640] with 1 <= R <= {ROW_TILES_MAX_ROWS}, got {got}")
    if row.dtype != BF16 or row.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"PLE host rows must be ROW_MAJOR bf16, got {row.dtype} {row.layout}")
    mesh = row.device()
    out = fp.allocate((1, 1, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    # one core copies the values of eight rows in 30 us
    count = 1 if rows == 1 else ROW_TILES_CORES
    tiles = LOCAL_TILES // count
    cores = [ttnn.CoreCoord(i, 0) for i in range(count)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    stage_pages = -(-rows * tiles * fp.TILE * 2 // TILE_BF16) + 1
    cbs = [fp.cb_descriptor(0, BF16, TILE_BF16, tiles + stage_pages, core_set)]
    writer = fp.writer_kernel(
        ROW_TILES_WRITER,
        core_set,
        [tiles, rows] + fp.accessor_args(row) + fp.accessor_args(out),
        [(core, [row.buffer_address(), out.buffer_address(), i * tiles]) for i, core in enumerate(cores)],
    )
    return fp.run_program([row, out], fp.program_descriptor([writer], cbs=cbs))


def _row_tiles_on() -> bool:
    return TP_SIZE == 4 and os.environ.get(ROW_TILES_ENV, "1") != "0"


def _pair_norms_on() -> bool:
    return TP_SIZE == 4 and os.environ.get(PAIR_NORMS_ENV, "1") != "0"


def _gate_products_on() -> bool:
    return os.environ.get(GATE_PRODUCTS_ENV, "1") != "0"


def _gate_row_sfpu() -> int:
    """The gate core's products fold, scalar chain and gated products run their SFPU ops on tile rows 0-3, the
    branch rows."""
    return int(TP_SIZE == 4 and os.environ.get(GATE_ROW_SFPU_ENV, "1") != "0")


def stats(x):
    """``rms_norm_pre_all_gather`` of one ``[1,1,4,640]`` bf16 row-block -> its stats tile ``[1,1,4,32]`` bf16 on one
    core."""

    from .. import gr_read as gr

    _expect(x, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, "PLE group-norm input")
    mesh = x.device()
    out = fp.allocate((1, 1, BRANCHES, fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    core, one = _one_core(mesh)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, LOCAL_TILES, one),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(2, FP32, TILE_FP32, LOCAL_TILES, one),
        fp.cb_descriptor(16, BF16, TILE_BF16, 1, one),
    ]
    reader = gr._reader(
        one,
        [(x, 0)],
        [(gr.CONST_SCALER, 1)],
        [(core, ([gr._stream(x, 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK)], [gr._bits(1.0)]))],
    )
    compute = fp.compute_kernel(gr.STATS, one, [LOCAL_TILES], fp32_dest=True)
    writer = gr._writer(one, [(out, 16)], [(core, [(1, 0, 1, 1)])])
    return fp.run_program([x, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def normalize(x, gathered_stats, weight):
    """``rms_norm_post_all_gather(x, gathered, eps, weight=)`` of one row-block, then the chain's FUSE_GAMMA multiply.

    ``weight`` fp32 TILE ``[1,1,4,640]``; its row 0 scales every row."""

    from .. import gr_read as gr

    _expect(x, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, "PLE group-norm input")
    _expect(gathered_stats, (1, 1, BRANCHES, fp.TILE * STATS_TILES), BF16, "PLE gathered stats")
    _expect(weight, (1, 1, BRANCHES, LOCAL_HIDDEN), FP32, "PLE norm weight")
    mesh = x.device()
    out = fp.allocate((1, 1, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    core, one = _one_core(mesh)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, LOCAL_TILES, one),
        fp.cb_descriptor(1, BF16, TILE_BF16, STATS_TILES, one),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, one),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, one),
        fp.cb_descriptor(4, FP32, TILE_FP32, LOCAL_TILES, one),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(7, FP32, TILE_FP32, LOCAL_TILES, one),  # x_normed: fp32 under the op's fp32 dest (FUSE_GAMMA)
        fp.cb_descriptor(16, BF16, TILE_BF16, LOCAL_TILES, one),
    ]
    reader = gr._reader(
        one,
        [(gathered_stats, 1), (x, 0), (weight, 4)],
        [(gr.CONST_SCALER, 2), (gr.CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [
                        gr._stream(gathered_stats, 1, STATS_TILES, 0, 1, 0, STATS_TILES),
                        gr._stream(x, 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK),
                        gr._stream(weight, 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK),
                    ],
                    [gr.AVG_SCALER_BITS, gr._bits(EPS)],
                ),
            )
        ],
    )
    compute = fp.compute_kernel(NORM_COMPUTE, one, [LOCAL_TILES, STATS_TILES, NORM_BLOCK, 16], fp32_dest=True)
    writer = gr._writer(one, [(out, 16)], [(core, [(LOCAL_TILES, 0, 1, NORM_BLOCK)])])
    return fp.run_program([x, gathered_stats, weight, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def group_norm_composed(x, gathered_stats, weight, compute_config, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The chain's post-gather op of ``_distributed_group_norm``."""

    return ttnn.rms_norm_post_all_gather(
        x,
        gathered_stats,
        epsilon=EPS,
        weight=weight,
        memory_config=memory_config,
        compute_kernel_config=compute_config,
        dtype=BF16,
    )


def stats_composed(x, compute_config, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    s = ttnn.rms_norm_pre_all_gather(x, dtype=BF16, memory_config=memory_config, compute_kernel_config=compute_config)
    return ttnn.reshape(s, (1, 1, BRANCHES, fp.TILE))


def gate(key_global, query_global, value, *, debug: bool = False, query_first: int = 0, products_in: bool = False):
    """``_gate`` after its all_gathers: ``(key_global, query_global)`` bf16 TILE ``[1,1,4,2560]`` (replicated), ``value``
    bf16 TILE ``[1,1,1,640]`` -> gated bf16 ``[1,1,4,640]``. ``query_first`` is the query's first tile in
    ``query_global`` (``gate_pair`` passes the one [1,2,4,2560] tensor for both).

    ``debug`` also returns the fp32 gate tile and the fp32 coefficient tile as ``[1,1,32,32]`` tensors."""

    if products_in:
        _expect(key_global, (1, 1, BRANCHES, HIDDEN), FP32, "PLE gathered gate products")
    elif query_first == 0:
        _expect(key_global, (1, 1, BRANCHES, HIDDEN), BF16, "PLE key global norm")
        _expect(query_global, (1, 1, BRANCHES, HIDDEN), BF16, "PLE query global norm")
    _expect(value, (1, 1, 1, LOCAL_HIDDEN), BF16, "PLE value projection")
    mesh = key_global.device()
    scale, zero = constants(mesh)
    out = fp.allocate((1, 1, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    dbg = (
        [fp.allocate((1, 1, fp.TILE, fp.TILE), FP32, ttnn.TILE_LAYOUT, mesh) for _ in range(2)] if debug else [out, out]
    )
    core = ttnn.CoreCoord(0, 0)
    one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, GLOBAL_TILES, one),
        fp.cb_descriptor(1, BF16, TILE_BF16, GLOBAL_TILES, one),
        fp.cb_descriptor(2, FP32, TILE_FP32, GLOBAL_TILES, one),
        fp.cb_descriptor(3, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(4, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(7, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(8, FP32, TILE_FP32, 1, one),
        fp.cb_descriptor(9, BF16, TILE_BF16, LOCAL_TILES, one),
        fp.cb_descriptor(16, BF16, TILE_BF16, LOCAL_TILES, one),
    ]
    if debug:
        cbs += [fp.cb_descriptor(17, FP32, TILE_FP32, 1, one), fp.cb_descriptor(18, FP32, TILE_FP32, 1, one)]
    reader = fp.reader_kernel(
        GATE_READER,
        one,
        [GLOBAL_TILES, LOCAL_TILES]
        + sum((fp.accessor_args(t) for t in (key_global, query_global, value, scale, zero)), []),
        [(core, [t.buffer_address() for t in (key_global, query_global, value, scale, zero)] + [0, 0, query_first])],
        defines=[("PRODUCTS_IN", "1")] if products_in else (),
    )
    compute = fp.compute_kernel(
        GATE_COMPUTE,
        one,
        [GLOBAL_TILES, LOCAL_TILES, int(debug), int(products_in), _gate_row_sfpu()],
        fp32_dest=True,
        unpack_to_dest_fp32=(2, 4, 5, 6, 7, 8),
    )
    writer = fp.writer_kernel(
        GATE_WRITER,
        one,
        [LOCAL_TILES, int(debug)] + sum((fp.accessor_args(t) for t in (out, dbg[0], dbg[1])), []),
        [(core, [out.buffer_address(), dbg[0].buffer_address(), dbg[1].buffer_address(), 0])],
    )
    norms = [key_global] if query_global is key_global else [key_global, query_global]
    io = [*norms, value, scale, zero, out] + (dbg if debug else [])
    fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))
    return (out, dbg[0], dbg[1]) if debug else out


def stats_pair(key, query):
    """``stats`` of the key and query row-blocks ``[1,1,4,640]`` in one program (one core each) -> ``[1,2,4,32]``:
    row-block 0 the key's stats tile, 1 the query's."""

    from .. import gr_read as gr

    _expect(key, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, "PLE key")
    _expect(query, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, "PLE query")
    mesh = key.device()
    out = fp.allocate((1, 2, BRANCHES, fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    cores, core_set = _lane_core_set(2)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, LOCAL_TILES, core_set),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(2, FP32, TILE_FP32, LOCAL_TILES, core_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, 1, core_set),
    ]
    reader = gr._reader(
        core_set,
        [(key, 0)],
        [(gr.CONST_SCALER, 1)],
        [
            (c, ([gr._stream(x, 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK)], [gr._bits(1.0)]))
            for x, c in zip((key, query), cores)
        ],
    )
    compute = fp.compute_kernel(gr.STATS, core_set, [LOCAL_TILES], fp32_dest=True)
    writer = gr._writer(core_set, [(out, 16)], [(c, [(1, u, 1, 1)]) for u, c in enumerate(cores)])
    return fp.run_program([key, query, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def normalize_pair(key, query, gathered_stats, key_weight, query_weight):
    """``normalize`` of the key and query row-blocks in one program (one core each): ``gathered_stats``
    ``[1,2,4,128]`` (``stats_pair`` all-gathered) -> ``[1,2,4,640]``, row-block 0 the key's norm, 1 the query's."""

    from .. import gr_read as gr

    _expect(key, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, "PLE key")
    _expect(query, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, "PLE query")
    _expect_lanes(gathered_stats, 2, fp.TILE * STATS_TILES, BF16, "PLE pair gathered stats")
    for label, w in (("key", key_weight), ("query", query_weight)):
        _expect(w, (1, 1, BRANCHES, LOCAL_HIDDEN), FP32, f"PLE {label} norm weight")
    mesh = key.device()
    out = fp.allocate((1, 2, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    cores, core_set = _lane_core_set(2)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, LOCAL_TILES, core_set),
        fp.cb_descriptor(1, BF16, TILE_BF16, STATS_TILES, core_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, core_set),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, core_set),
        fp.cb_descriptor(4, FP32, TILE_FP32, LOCAL_TILES, core_set),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(7, FP32, TILE_FP32, LOCAL_TILES, core_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, LOCAL_TILES, core_set),
    ]
    reader = gr._reader(
        core_set,
        [(gathered_stats, 1), (key, 0), (key_weight, 4)],
        [(gr.CONST_SCALER, 2), (gr.CONST_COL_SCALAR, 3)],
        [
            (
                c,
                (
                    [
                        gr._stream(gathered_stats, 1, STATS_TILES, u * STATS_TILES, 1, 0, STATS_TILES),
                        gr._stream(x, 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK),
                        gr._stream(w, 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK),
                    ],
                    [gr.AVG_SCALER_BITS, gr._bits(EPS)],
                ),
            )
            for u, (c, x, w) in enumerate(zip(cores, (key, query), (key_weight, query_weight)))
        ],
    )
    compute = fp.compute_kernel(NORM_COMPUTE, core_set, [LOCAL_TILES, STATS_TILES, NORM_BLOCK, 16], fp32_dest=True)
    writer = gr._writer(
        core_set, [(out, 16)], [(c, [(LOCAL_TILES, u * LOCAL_TILES, 1, NORM_BLOCK)]) for u, c in enumerate(cores)]
    )
    io = [key, query, gathered_stats, key_weight, query_weight, out]
    return fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))


def gate_pair(pair_global, value):
    """``gate`` on the all-gathered ``normalize_pair`` output ``[1,2,4,2560]``: row-block 0 the key's global norm,
    1 the query's."""

    _expect_lanes(pair_global, 2, HIDDEN, BF16, "PLE key/query global norms")
    return gate(pair_global, pair_global, value, query_first=GLOBAL_TILES)


def products(pair):
    """The gate's products per device, before any gather: ``normalize_pair``'s local ``[1,2,4,640]`` (row-block 0 the
    key's norm, 1 the query's) -> fp32 ``[1,1,4,640]``, fp32(key) * fp32(query) with the one-core gate's LLK calls, one
    tile per core."""

    from .. import gr_read as gr

    _expect_lanes(pair, 2, LOCAL_HIDDEN, BF16, "PLE key/query local norms")
    mesh = pair.device()
    out = fp.allocate((1, 1, BRANCHES, LOCAL_HIDDEN), FP32, ttnn.TILE_LAYOUT, mesh)
    work = fp.split_work(LOCAL_TILES, mesh, LOCAL_TILES)
    cores = fp.core_rectangle(work, mesh)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(1, BF16, TILE_BF16, 1, cores),
        fp.cb_descriptor(16, FP32, TILE_FP32, 1, cores),
    ]
    reader = gr._reader(
        cores,
        [(pair, 0), (pair, 1)],
        [],
        [
            (
                w.core,
                (
                    [
                        gr._stream(pair, 1, w.count, w.start, 1, 0, 1),
                        gr._stream(pair, 1, w.count, LOCAL_TILES + w.start, 1, 0, 1),
                    ],
                    [],
                ),
            )
            for w in work
        ],
    )
    compute = fp.compute_kernel(PRODUCTS_COMPUTE, cores, [1], fp32_dest=True)
    writer = gr._writer(cores, [(out, 16)], [(w.core, [(w.count, w.start, 1, 1)]) for w in work])
    return fp.run_program([pair, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def gate_composed(key_global, query_global, value, compute_config, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The chain's ops of ``_gate`` after the all_gathers (ttnn/ple.py), as written."""

    key_fp32 = ttnn.typecast(key_global, FP32, memory_config=ttnn.L1_MEMORY_CONFIG)
    query_fp32 = ttnn.typecast(query_global, FP32, memory_config=ttnn.L1_MEMORY_CONFIG)
    products = ttnn.multiply(key_fp32, query_fp32, memory_config=ttnn.L1_MEMORY_CONFIG)
    unscaled_gate = ttnn.sum(
        products, dim=3, keepdim=True, memory_config=memory_config, compute_kernel_config=compute_config
    )
    gate_t = ttnn.multiply(unscaled_gate, GATE_SCALE, memory_config=memory_config)
    magnitude = ttnn.abs(gate_t, memory_config=memory_config)
    bounded = ttnn.clamp(magnitude, min=1.0e-6, memory_config=memory_config)
    root = ttnn.sqrt(bounded, memory_config=memory_config)
    direction = ttnn.sign(gate_t, memory_config=memory_config)
    transformed = ttnn.multiply(root, direction, memory_config=memory_config)
    coefficient = ttnn.sigmoid(transformed, memory_config=memory_config)
    value_branches = ttnn.repeat(value, (1, 1, BRANCHES, 1), memory_config=memory_config)
    gated = ttnn.multiply(value_branches, coefficient, memory_config=memory_config)
    for t in (
        key_fp32,
        query_fp32,
        products,
        unscaled_gate,
        magnitude,
        bounded,
        root,
        direction,
        transformed,
        value_branches,
    ):
        ttnn.deallocate(t)
    return gated, gate_t, coefficient


def conv(
    state_rows,
    normalized,
    taps,
    gated,
    *,
    mac_form: int = MAC_FORM,
    shift: bool = True,
    debug_stage: int = 0,
    inject_residual=None,
):
    """``_convolve`` + the delta add of one row-block -> the delta bf16 ``[1,1,4,640]``.

    ``state_rows`` are the nine bf16 conv rows at fixed addresses; with ``shift`` the reader performs the chain's nine
    in-place state copies once the compute's inputs are in the CBs."""

    if len(state_rows) != CONV_STATE_LENGTH or len(taps) != CONV_TAPS:
        raise ValueError("PLE conv takes nine state rows and four taps")
    for label, t in (
        ("normalized", normalized),
        ("gated", gated),
        *((f"state row {i}", r) for i, r in enumerate(state_rows)),
        *((f"tap {i}", w) for i, w in enumerate(taps)),
    ):
        _expect(t, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, f"PLE conv {label}")
    mesh = normalized.device()
    inject = inject_residual is not None
    if inject:
        _expect(inject_residual, (1, BRANCHES, 1, LOCAL_HIDDEN), BF16, "PLE layer residual")
    out = fp.allocate((1, 1, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    injected = fp.allocate((1, BRANCHES, 1, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh) if inject else out
    work = fp.split_work(LOCAL_TILES, mesh)  # one column tile per core, as the chain's elementwise ops
    cores = fp.core_rectangle(work, mesh)
    per_core = work[0].count
    if inject and per_core != 1:
        raise ValueError("the injected form needs one column tile per core")
    inputs = [state_rows[0], state_rows[3], state_rows[6], normalized, *taps, gated]
    others = [state_rows[i] for i in (1, 2, 4, 5, 7, 8)]  # the shift's other rows (reader only)
    residual_in = [inject_residual] if inject else [gated]  # the sixteenth accessor slot (unused without INJECT)
    cbs = [fp.cb_descriptor(i, BF16, TILE_BF16, per_core, cores) for i in range(9)]
    cbs += [fp.cb_descriptor(i, BF16, TILE_BF16, 1, cores) for i in (9, 10, 11)]
    cbs += [
        fp.cb_descriptor(16, BF16, TILE_BF16, per_core, cores),
        fp.cb_descriptor(17, BF16, TILE_BF16, per_core, cores),
    ]
    if inject:
        cbs += [fp.cb_descriptor(i, BF16, TILE_BF16, BRANCHES, cores) for i in (18, 19, 20)]
    reader_tensors = inputs + others + residual_in
    reader = fp.reader_kernel(
        CONV_READER,
        cores,
        [per_core, int(shift), int(inject)] + sum((fp.accessor_args(t) for t in reader_tensors), []),
        [(w.core, [t.buffer_address() for t in reader_tensors] + [w.start, w.start]) for w in work],
        defines=CONV_DEFINES,
    )
    compute = fp.compute_kernel(
        CONV_COMPUTE, cores, [per_core, int(mac_form), int(debug_stage), int(inject)], fp32_dest=False
    )
    writer = fp.writer_kernel(
        CONV_WRITER,
        cores,
        [per_core, int(inject)] + fp.accessor_args(out) + fp.accessor_args(injected),
        [(w.core, [out.buffer_address(), w.start, injected.buffer_address()]) for w in work],
        defines=CONV_DEFINES,
    )
    io = list(inputs) + others + ([inject_residual, out, injected] if inject else [out])  # each buffer once
    fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))
    if inject:
        ttnn.deallocate(out)
        return injected
    return out


def conv_stages_composed(state_rows, normalized, taps):
    """The chain's intermediates: the tap-0 product, the accumulator after the three macs, the silu (no shift)."""

    rows = (state_rows[0], state_rows[3], state_rows[6], normalized)
    product = ttnn.multiply(rows[0], taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
    acc = product
    for row, tap in zip(rows[1:], taps[1:]):
        acc = ttnn.mac(row, tap, acc)
    return product, acc, ttnn.silu(acc, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def conv_composed(state_rows, normalized, taps, gated, *, shift: bool = True, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The chain's ops of ``_convolve`` and the delta add (ttnn/ple.py), as written, the state shift included."""

    rows = (state_rows[0], state_rows[3], state_rows[6], normalized)
    convolution = ttnn.multiply(rows[0], taps[0], memory_config=ttnn.L1_MEMORY_CONFIG)
    for row, tap in zip(rows[1:], taps[1:]):
        convolution = ttnn.mac(row, tap, convolution)
    convolution = ttnn.silu(convolution, memory_config=memory_config)
    if shift:
        for index in range(CONV_STATE_LENGTH - 1):
            ttnn.copy(state_rows[index + 1], state_rows[index])
        ttnn.copy(normalized, state_rows[-1])
    return ttnn.add(gated, convolution, memory_config=memory_config)


def _group_norm(module, x, weight):
    """``_distributed_group_norm`` on the fused programs around the chain's stats all_gather."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    s = stats(x)
    s.update_tensor_topology(x.tensor_topology())
    module.mesh_contract.validate_tensor(s, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gathered = ttnn.all_gather(s, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(s)
    module.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    out = normalize(x, gathered, weight)
    ttnn.deallocate(gathered)
    out.update_tensor_topology(x.tensor_topology())
    module._validate_residual(out, label="PLE group-norm output")
    return out


def _pair_norms(module, key, query):
    """The key and query group norms as one stats program, one stats all_gather and one normalize program -> the local
    ``[1,2,4,640]`` (row-block 0 the key's norm, 1 the query's)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    module._validate_residual(key, label="PLE key projection")
    module._validate_residual(query, label="PLE residual input")
    s = stats_pair(key, query)
    s.update_tensor_topology(key.tensor_topology())
    module.mesh_contract.validate_tensor(s, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gathered = ttnn.all_gather(s, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(s)
    module.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    norms = normalize_pair(key, query, gathered, module.weights.norm_key, module.weights.norm_query)
    ttnn.deallocate(gathered)
    norms.update_tensor_topology(key.tensor_topology())
    return norms


def _pair_gate(module, key, query, value):
    """``_gate`` on the pair norms: the products per device and one all_gather of them (the norms' gathers otherwise),
    then the one-core fold, scalar chain and value broadcast."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    norms = _pair_norms(module, key, query)
    gathered_input = norms
    if _gate_products_on():
        gathered_input = products(norms)
        gathered_input.update_tensor_topology(key.tensor_topology())
        ttnn.deallocate(norms)
    gathered = ttnn.all_gather(gathered_input, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(gathered_input)
    module.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    if _gate_products_on():
        gated = gate(gathered, gathered, value, products_in=True)
    else:
        gated = gate_pair(gathered, value)
    ttnn.deallocate(gathered)
    return gated


def _body(module, residual_rows, prepared, state, *, inject_residual=None):
    """The fused stages of ``forward_prepared`` on the PLE-layout residual ``[1,1,4,640]``.

    With ``inject_residual`` (the layer's branch-major residual) the conv program also performs the layer's
    ``add(residual, delta)`` and returns the injected residual instead of the delta."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    if _row_tiles_on():
        embedding_tile = row_tiles(prepared.embedding_sharded)
    else:
        embedding_tile = ttnn.to_layout(
            prepared.embedding_sharded, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    embedding_tile.update_tensor_topology(prepared.embedding_sharded.tensor_topology())
    module.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    key, value = module._project(embedding_tile)
    if _pair_norms_on():
        gated = _pair_gate(module, key, residual_rows, value)
        ttnn.deallocate(key)
    else:
        key_norm = _group_norm(module, key, module.weights.norm_key)
        query_norm = _group_norm(module, residual_rows, module.weights.norm_query)
        ttnn.deallocate(key)
        from .. import edge_trim  # the hidden-width gathers on row_gather (ple_gather)

        key_global = edge_trim.hidden_gather(key_norm, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        query_global = edge_trim.hidden_gather(query_norm, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(key_norm)
        ttnn.deallocate(query_norm)
        for tensor in (key_global, query_global):
            module.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        gated = gate(key_global, query_global, value)
        ttnn.deallocate(key_global)
        ttnn.deallocate(query_global)
    ttnn.deallocate(value)
    gated.update_tensor_topology(residual_rows.tensor_topology())
    module._validate_residual(gated, label="PLE gated value")  # the residual's shape [1,1,4,640]
    normalized = _group_norm(module, gated, module.weights.norm_conv)
    output = conv(state.conv, normalized, module.weights.conv_taps, gated, shift=True, inject_residual=inject_residual)
    ttnn.deallocate(normalized)
    ttnn.deallocate(gated)
    output.update_tensor_topology(residual_rows.tensor_topology())
    return output


def ple_fused(module, residual, prepared, state):
    """``Qwen38TTNNPLE.forward_prepared`` on the fused programs; the state shift happens in the conv program."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    module._validate_residual(residual, label="PLE residual input")
    state.validate()
    if not isinstance(prepared, pm.Qwen38TTNNPLEPreparedInput) or not prepared.active:
        raise TypeError("PLE prepared input must be a live Qwen38TTNNPLEPreparedInput")
    if not module._same_host_context(state.token_context, prepared.source_token_context):
        raise RuntimeError("prepared PLE input does not match the state's host token context")
    module._validate_prepared_row(prepared.embedding_sharded, label="prepared PLE row")
    output = _body(module, residual, prepared, state)
    module._validate_residual(output, label="PLE residual delta")
    state.token_context = prepared.next_token_context
    state.validate()
    return pm.Qwen38TTNNPLEResult(output, state)


def ple_layer_fused(layer, residual, state, *, token_id=None, prepared_ple=None, release_input: bool = True):
    """``Qwen38TTNNDecoderLayer._apply_ple`` on the fused body; the output permute and residual add run in the conv
    program. The eager host-token branch and the layers without a PLE take the chain."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    if layer.ple is None or prepared_ple is None:
        return type(layer)._apply_ple(
            layer, residual, state, token_id=token_id, prepared_ple=prepared_ple, release_input=release_input
        )
    module, ple_state = layer.ple, state.ple
    branch_rows = ttnn.permute(residual, (0, 2, 1, 3), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    module._validate_residual(branch_rows, label="PLE residual input")
    ple_state.validate()
    if not isinstance(prepared_ple, pm.Qwen38TTNNPLEPreparedInput) or not prepared_ple.active:
        raise TypeError("PLE prepared input must be a live Qwen38TTNNPLEPreparedInput")
    if not module._same_host_context(ple_state.token_context, prepared_ple.source_token_context):
        raise RuntimeError("prepared PLE input does not match the state's host token context")
    module._validate_prepared_row(prepared_ple.embedding_sharded, label="prepared PLE row")
    injected = _body(module, branch_rows, prepared_ple, ple_state, inject_residual=residual)
    ttnn.deallocate(branch_rows)
    if release_input:
        ttnn.deallocate(residual)
    layer._validate_residual(injected, label="PLE-injected residual")
    ple_state.token_context = prepared_ple.next_token_context
    ple_state.validate()
    return injected, ple_state


def ple_composed(module, residual, prepared, state):
    return type(module).forward_prepared(module, residual, prepared, state)


# ---------------------------------------------------------------------------------------------- the lanes (B row-blocks)
# forward_prepared_lanes runs the same stages on [1, B, 4, 640] tensors (lane u = dim-1 index u): the 1-row kernels
# with one core per lane (stats, normalize, gate) or one column block per core (conv: a block never spans two lanes).

LANE_COLUMNS = 8


def _lane_core_set(lanes: int):
    cores = [ttnn.CoreCoord(u % LANE_COLUMNS, u // LANE_COLUMNS) for u in range(lanes)]
    by_row: dict[int, list[int]] = {}
    for core in cores:
        by_row.setdefault(core.y, []).append(core.x)
    return cores, ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(min(xs), y), ttnn.CoreCoord(max(xs), y)) for y, xs in sorted(by_row.items())]
    )


def _expect_lanes(tensor, lanes: int, width: int, dtype, label: str) -> None:
    got = tuple(int(v) for v in tensor.shape)
    if got != (1, lanes, BRANCHES, width) or tensor.dtype != dtype or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"{label} must be {dtype} TILE {(1, lanes, BRANCHES, width)}, got {tensor.dtype} {tensor.layout} {got}"
        )


def _expect_lane_state(tensor, lanes: int, width: int, dtype, label: str) -> None:
    """As :func:`_expect_lanes` for a state row: the lane axis may exceed ``lanes`` (lane u is addressed from u alone)."""

    got = tuple(int(v) for v in tensor.shape)
    if (
        len(got) != 4
        or got[0] != 1
        or got[1] < lanes
        or got[2:] != (BRANCHES, width)
        or tensor.dtype != dtype
        or tensor.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(
            f"{label} must be {dtype} TILE {(1, f'>= {lanes}', BRANCHES, width)}, got {tensor.dtype} {tensor.layout} {got}"
        )


def _pair_blocks(x, second, lanes: int, label: str) -> list[tuple]:
    """The row-blocks one lane program reads: x's B blocks, then ``second``'s (same accessor layout) when given."""

    _expect_lanes(x, lanes, LOCAL_HIDDEN, BF16, f"PLE lanes {label} input")
    if second is None:
        return [(x, u) for u in range(lanes)]
    _expect_lanes(second, lanes, LOCAL_HIDDEN, BF16, f"PLE lanes {label} second input")
    if fp.accessor_args(second) != fp.accessor_args(x):
        raise ValueError("a lane pair reads both inputs through one accessor layout")
    return [(x, u) for u in range(lanes)] + [(second, u) for u in range(lanes)]


def stats_lanes(x, lanes: int, *, second=None):
    """``rms_norm_pre_all_gather`` of the B row-blocks ``[1,B,4,640]`` -> their stats tiles ``[1,B,4,32]``; one core
    per lane. With ``second`` (``[1,B,4,640]``) its B blocks follow: ``[1,2B,4,32]``."""

    from .. import gr_read as gr

    blocks = _pair_blocks(x, second, lanes, "group-norm")
    mesh = x.device()
    out = fp.allocate((1, len(blocks), BRANCHES, fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    cores, core_set = _lane_core_set(len(blocks))
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, LOCAL_TILES, core_set),
        fp.cb_descriptor(1, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(2, FP32, TILE_FP32, LOCAL_TILES, core_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, 1, core_set),
    ]
    reader = gr._reader(
        core_set,
        [(x, 0)],
        [(gr.CONST_SCALER, 1)],
        [
            (c, ([gr._stream(source, 1, LOCAL_TILES, block * LOCAL_TILES, 1, 0, NORM_BLOCK)], [gr._bits(1.0)]))
            for (source, block), c in zip(blocks, cores)
        ],
    )
    compute = fp.compute_kernel(gr.STATS, core_set, [LOCAL_TILES], fp32_dest=True)
    writer = gr._writer(core_set, [(out, 16)], [(c, [(1, u, 1, 1)]) for u, c in enumerate(cores)])
    inputs = [x] if second is None else [x, second]
    return fp.run_program([*inputs, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def normalize_lanes(
    x, gathered_stats, weight, lanes: int, *, out=None, second=None, second_weight=None, branch_weights: bool = False
):
    """``rms_norm_post_all_gather(x, gathered, eps, weight=)`` of the B row-blocks: ``gathered_stats`` ``[1,B,4,128]``
    (lane u's four devices' stats tiles), ``weight`` fp32 TILE ``[1,1,4,640]`` (every lane); one core per lane.
    ``out`` (bf16 TILE ``[1,B,4,640]``) is written in place instead of a new tensor. With ``second`` (and its
    ``second_weight``) its B blocks follow x's: stats ``[1,2B,4,128]``, output ``[1,2B,4,640]``. ``branch_weights``: every
    residual branch by its own row of the weight, instead of the op's row 0 for all."""

    from .. import gr_read as gr

    blocks = _pair_blocks(x, second, lanes, "group-norm")
    count = len(blocks)
    _expect_lanes(gathered_stats, count, fp.TILE * STATS_TILES, BF16, "PLE lanes gathered stats")
    weights = [weight] * lanes + ([] if second is None else [second_weight] * lanes)
    for w in {id(w): w for w in weights}.values():
        _expect(w, (1, 1, BRANCHES, LOCAL_HIDDEN), FP32, "PLE norm weight")
    if second is not None and fp.accessor_args(second_weight) != fp.accessor_args(weight):
        raise ValueError("a lane pair reads both norm weights through one accessor layout")
    mesh = x.device()
    if out is None:
        out = fp.allocate((1, count, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    else:
        _expect_lanes(out, count, LOCAL_HIDDEN, BF16, "PLE lanes group-norm output")
    cores, core_set = _lane_core_set(count)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, LOCAL_TILES, core_set),
        fp.cb_descriptor(1, BF16, TILE_BF16, STATS_TILES, core_set),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, core_set),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, core_set),
        fp.cb_descriptor(4, FP32, TILE_FP32, LOCAL_TILES, core_set),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(7, FP32, TILE_FP32, LOCAL_TILES, core_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, LOCAL_TILES, core_set),
    ]
    reader = gr._reader(
        core_set,
        [(gathered_stats, 1), (x, 0), (weight, 4)],
        [(gr.CONST_SCALER, 2), (gr.CONST_COL_SCALAR, 3)],
        [
            (
                c,
                (
                    [
                        gr._stream(gathered_stats, 1, STATS_TILES, u * STATS_TILES, 1, 0, STATS_TILES),
                        gr._stream(blocks[u][0], 1, LOCAL_TILES, blocks[u][1] * LOCAL_TILES, 1, 0, NORM_BLOCK),
                        gr._stream(weights[u], 1, LOCAL_TILES, 0, 1, 0, NORM_BLOCK),
                    ],
                    [gr.AVG_SCALER_BITS, gr._bits(EPS)],
                ),
            )
            for u, c in enumerate(cores)
        ],
    )
    defines = [("PLE_BRANCH_GAMMA", "1")] if branch_weights else []
    compute = fp.compute_kernel(
        NORM_COMPUTE, core_set, [LOCAL_TILES, STATS_TILES, NORM_BLOCK, 16], defines=defines, fp32_dest=True
    )
    writer = gr._writer(
        core_set, [(out, 16)], [(c, [(LOCAL_TILES, u * LOCAL_TILES, 1, NORM_BLOCK)]) for u, c in enumerate(cores)]
    )
    inputs = [x, gathered_stats, weight] if second is None else [x, second, gathered_stats, weight, second_weight]
    return fp.run_program([*inputs, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))


def dots_lanes(norms, lanes: int):
    """The device's part of the gate's dot products, fp32 ``[1,B,4,32]`` (column 0), from the pair ``[1,2B,4,640]`` of its key
    norms and query norms; one core per lane. Their sum over the devices is the dot product of the global rows."""

    from .. import gr_read as gr

    _expect_lanes(norms, 2 * lanes, LOCAL_HIDDEN, BF16, "PLE lanes norm pair")
    out = fp.allocate((1, lanes, BRANCHES, fp.TILE), FP32, ttnn.TILE_LAYOUT, norms.device())
    cores, core_set = _lane_core_set(lanes)
    cbs = [fp.cb_descriptor(i, BF16, TILE_BF16, LOCAL_TILES, core_set) for i in (0, 1)]
    cbs.append(fp.cb_descriptor(16, FP32, TILE_FP32, 1, core_set))
    stream = lambda block: gr._stream(norms, 1, LOCAL_TILES, block * LOCAL_TILES, 1, 0, LOCAL_TILES)  # noqa: E731
    runtime = [(c, ([stream(u), stream(lanes + u)], [])) for u, c in enumerate(cores)]
    kernels = [
        gr._reader(core_set, [(norms, 0), (norms, 1)], [], runtime),
        fp.compute_kernel(DOTS_COMPUTE, core_set, [LOCAL_TILES], fp32_dest=True),
        gr._writer(core_set, [(out, 16)], [(c, [(1, u, 1, 1)]) for u, c in enumerate(cores)]),
    ]
    return fp.run_program([norms, out], fp.program_descriptor(kernels, cbs=cbs))


def gate_lanes(key_global, query_global, value, lanes: int, *, dots=None):
    """``_gate_rows`` after its all_gathers on B lanes: ``key_global`` / ``query_global`` bf16 TILE ``[1,B,4,2560]``,
    ``value`` bf16 TILE ``[1,B,1,640]`` -> gated bf16 ``[1,B,4,640]``; one core per lane. ``query_global is
    key_global``: the pair ``[1,2B,4,2560]`` (the key norms, then the query norms). ``dots``: the devices' parts of the dot
    products ``[1,B,4,128]`` (:func:`dots_lanes`, gathered) instead of the norms."""

    pair = query_global is key_global
    if dots is None:
        _expect_lanes(key_global, 2 * lanes if pair else lanes, HIDDEN, BF16, "PLE lanes key global norm")
        _expect_lanes(query_global, 2 * lanes if pair else lanes, HIDDEN, BF16, "PLE lanes query global norm")
    else:
        _expect_lanes(dots, lanes, TP_SIZE * fp.TILE, FP32, "PLE lanes dot products")
        key_global = query_global = dots
    global_tiles = GLOBAL_TILES if dots is None else TP_SIZE
    query_lane = lanes if pair else 0
    got = tuple(int(v) for v in value.shape)
    if got != (1, lanes, 1, LOCAL_HIDDEN) or value.dtype != BF16 or value.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"PLE lanes value projection must be bf16 TILE {(1, lanes, 1, LOCAL_HIDDEN)}, got {got}")
    mesh = key_global.device()
    scale, zero = constants(mesh)
    out = fp.allocate((1, lanes, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    cores, core_set = _lane_core_set(lanes)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, global_tiles, core_set),
        fp.cb_descriptor(1, BF16, TILE_BF16, global_tiles, core_set),
        fp.cb_descriptor(2, FP32, TILE_FP32, global_tiles, core_set),
        fp.cb_descriptor(3, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(4, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(7, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(8, FP32, TILE_FP32, 1, core_set),
        fp.cb_descriptor(9, BF16, TILE_BF16, LOCAL_TILES, core_set),
        fp.cb_descriptor(16, BF16, TILE_BF16, LOCAL_TILES, core_set),
    ]
    tensors = (key_global, query_global, value, scale, zero)
    reader = fp.reader_kernel(
        GATE_READER,
        core_set,
        [global_tiles, LOCAL_TILES] + sum((fp.accessor_args(t) for t in tensors), []),
        [
            (
                c,
                [t.buffer_address() for t in tensors]
                + [u * global_tiles, u * LOCAL_TILES, (query_lane + u) * global_tiles],
            )
            for u, c in enumerate(cores)
        ],
        defines=[] if dots is None else [("PRODUCTS_IN", "1")],
    )
    compute = fp.compute_kernel(
        GATE_COMPUTE,
        core_set,
        [global_tiles, LOCAL_TILES, 0, int(dots is not None), _gate_row_sfpu()],
        fp32_dest=True,
        unpack_to_dest_fp32=(2, 4, 5, 6, 7, 8),
    )
    writer = fp.writer_kernel(
        GATE_WRITER,
        core_set,
        [LOCAL_TILES, 0] + sum((fp.accessor_args(t) for t in (out, out, out)), []),
        [
            (c, [out.buffer_address(), out.buffer_address(), out.buffer_address(), u * LOCAL_TILES])
            for u, c in enumerate(cores)
        ],
    )
    norms = [key_global] if query_global is key_global else [key_global, query_global]
    fp.run_program([*norms, value, scale, zero, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))
    return out


def conv_lanes(state_rows, normalized, taps, gated, lanes: int, *, mac_form: int = MAC_FORM, shift: bool = True):
    """``_convolve_lanes`` + the delta add on the B row-blocks -> the delta ``[1,B,4,640]``.

    ``state_rows`` are the nine bf16 ``[1,B,4,640]`` slots, shifted in place by the reader. One block of T tiles per
    core, with T dividing 20 so a block stays inside one lane."""

    if len(state_rows) != CONV_STATE_LENGTH or len(taps) != CONV_TAPS:
        raise ValueError("PLE conv takes nine state rows and four taps")
    for label, t in (("normalized", normalized), ("gated", gated)):
        _expect_lanes(t, lanes, LOCAL_HIDDEN, BF16, f"PLE lanes conv {label}")
    for i, r in enumerate(state_rows):
        _expect_lane_state(r, lanes, LOCAL_HIDDEN, BF16, f"PLE lanes conv state row {i}")
    for i, w in enumerate(taps):
        _expect(w, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, f"PLE conv tap {i}")
    mesh = normalized.device()
    out = fp.allocate((1, lanes, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    tiles = lanes * LOCAL_TILES
    per_core = next(T for T in (1, 2, 4, 5, 10, 20) if LOCAL_TILES % T == 0 and tiles // T <= grid.x * grid.y)
    work = fp.split_work(tiles // per_core, mesh)  # one block of per_core consecutive tiles per core
    cores = fp.core_rectangle(work, mesh)
    inputs = [state_rows[0], state_rows[3], state_rows[6], normalized, *taps, gated]
    others = [state_rows[i] for i in (1, 2, 4, 5, 7, 8)]
    reader_tensors = inputs + others + [gated]  # the sixteenth accessor slot (the residual, unused without INJECT)
    cbs = [fp.cb_descriptor(i, BF16, TILE_BF16, per_core, cores) for i in range(9)]
    cbs += [fp.cb_descriptor(i, BF16, TILE_BF16, 1, cores) for i in (9, 10, 11)]
    cbs += [
        fp.cb_descriptor(16, BF16, TILE_BF16, per_core, cores),
        fp.cb_descriptor(17, BF16, TILE_BF16, per_core, cores),
    ]
    reader = fp.reader_kernel(
        CONV_READER,
        cores,
        [per_core, int(shift), 0] + sum((fp.accessor_args(t) for t in reader_tensors), []),
        [
            (
                w.core,
                [t.buffer_address() for t in reader_tensors] + [w.start * per_core, (w.start * per_core) % LOCAL_TILES],
            )
            for w in work
        ],
        defines=CONV_DEFINES,
    )
    compute = fp.compute_kernel(CONV_COMPUTE, cores, [per_core, int(mac_form), 0, 0], fp32_dest=False)
    writer = fp.writer_kernel(
        CONV_WRITER,
        cores,
        [per_core, 0] + fp.accessor_args(out) + fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start * per_core, out.buffer_address()]) for w in work],
        defines=CONV_DEFINES,
    )
    io = list(inputs) + others + [out]  # each buffer once
    fp.run_program(io, fp.program_descriptor([reader, compute, writer], cbs=cbs))
    return out


def conv_window(history, normalized, taps, gated, lanes: int = 1):
    """``_convolve_rows`` + the delta add -> the delta ``[1,R,4,640]``: row j's taps read rows j, j + 3, j + 6 of
    ``[history | normalized]`` (``history`` the nine ``[1,9,4,640]`` rows, ``normalized`` this pass's R rows) and its
    own normalized row; the history is not shifted. The lane conv's programs with the reader's WINDOW mode. With
    ``lanes`` = B the R rows are B sequences' of R / B rows each, ``history`` their ``[1,9 B,4,640]`` rows."""

    rows = int(normalized.shape[1])
    own_rows = rows // lanes
    _expect_lanes(history, lanes * CONV_STATE_LENGTH, LOCAL_HIDDEN, BF16, "PLE rows conv history")
    for label, t in (("normalized", normalized), ("gated", gated)):
        _expect_lanes(t, rows, LOCAL_HIDDEN, BF16, f"PLE rows conv {label}")
    for i, w in enumerate(taps):
        _expect(w, (1, 1, BRANCHES, LOCAL_HIDDEN), BF16, f"PLE conv tap {i}")
    if len(taps) != CONV_TAPS:
        raise ValueError("PLE conv takes four taps")
    if fp.accessor_args(history) != fp.accessor_args(normalized):
        raise ValueError("the conv window reads the history and the normalized rows through one accessor layout")
    mesh = normalized.device()
    out = fp.allocate((1, rows, BRANCHES, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    grid = mesh.compute_with_storage_grid_size()
    tiles = rows * LOCAL_TILES
    per_core = next(T for T in (1, 2, 4, 5, 10, 20) if LOCAL_TILES % T == 0 and tiles // T <= grid.x * grid.y)
    work = fp.split_work(tiles // per_core, mesh)  # one block of per_core consecutive tiles per core
    cores = fp.core_rectangle(work, mesh)
    reader_tensors = [history, history, history, normalized, *taps, gated] + [gated] * 7  # no shift, no residual
    cbs = [fp.cb_descriptor(i, BF16, TILE_BF16, per_core, cores) for i in range(9)]
    cbs += [fp.cb_descriptor(i, BF16, TILE_BF16, 1, cores) for i in (9, 10, 11)]
    cbs += [
        fp.cb_descriptor(16, BF16, TILE_BF16, per_core, cores),
        fp.cb_descriptor(17, BF16, TILE_BF16, per_core, cores),
    ]

    def window_args(first: int) -> list[int]:
        row, column = divmod(first, LOCAL_TILES)
        lane, row = divmod(row, own_rows)
        sources = []
        for tap in range(CONV_TAPS - 1):
            source_row = row + tap * CONV_DILATION
            if source_row < CONV_STATE_LENGTH:
                sources.append(
                    (history.buffer_address(), (lane * CONV_STATE_LENGTH + source_row) * LOCAL_TILES + column)
                )
            else:
                own = lane * own_rows + source_row - CONV_STATE_LENGTH
                sources.append((normalized.buffer_address(), own * LOCAL_TILES + column))
        addresses = [address for address, _ in sources] + [t.buffer_address() for t in reader_tensors[3:]]
        return addresses + [first, column] + [page for _, page in sources]

    reader = fp.reader_kernel(
        CONV_READER,
        cores,
        [per_core, 0, 0] + sum((fp.accessor_args(t) for t in reader_tensors), []),
        [(w.core, window_args(w.start * per_core)) for w in work],
        defines=[("WINDOW", "1"), *CONV_DEFINES],
    )
    compute = fp.compute_kernel(CONV_COMPUTE, cores, [per_core, MAC_FORM, 0, 0], fp32_dest=False)
    writer = fp.writer_kernel(
        CONV_WRITER,
        cores,
        [per_core, 0] + fp.accessor_args(out) + fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start * per_core, out.buffer_address()]) for w in work],
        defines=CONV_DEFINES,
    )
    fp.run_program([history, normalized, *taps, gated, out], fp.program_descriptor([reader, compute, writer], cbs=cbs))
    return out


def _group_norm_lanes(module, x, weight, lanes: int, *, out=None, branch_weights: bool = False):
    """``_distributed_group_norm_rows`` on the fused lane programs around the chain's stats all_gather (into ``out``
    when given)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    s = stats_lanes(x, lanes)
    s.update_tensor_topology(x.tensor_topology())
    module.mesh_contract.validate_tensor(s, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gathered = ttnn.all_gather(s, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(s)
    module.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    out = normalize_lanes(x, gathered, weight, lanes, out=out, branch_weights=branch_weights)
    ttnn.deallocate(gathered)
    out.update_tensor_topology(x.tensor_topology())
    module._validate_rows_residual(out, lanes, label="PLE lanes group-norm output")
    return out


def ple_lanes_fused(module, residual_lanes, prepared, lanes_state):
    """``Qwen38TTNNPLE.forward_prepared_lanes`` on the fused lane programs; the state shift happens in the conv
    program's reader."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    lanes_state.validate()
    lanes = lanes_state.lanes
    module._validate_rows_residual(residual_lanes, lanes, label="PLE lanes residual input")
    if not isinstance(prepared, pm.Qwen38TTNNPLELanesPreparedInput) or not prepared.active:
        raise TypeError("PLE lanes input must be a live Qwen38TTNNPLELanesPreparedInput")
    if prepared.source_contexts != lanes_state.token_contexts:
        raise RuntimeError(
            f"prepared PLE lanes were looked up from contexts {prepared.source_contexts}, the state holds "
            f"{lanes_state.token_contexts}"
        )
    module._validate_prepared_rows(prepared.embedding_rows, lanes, label="prepared PLE lanes")
    embedding_tile = ttnn.to_layout(prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    embedding_tile.update_tensor_topology(prepared.embedding_rows.tensor_topology())
    module.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    key, value = module._project_rows(embedding_tile, lanes)
    key_norm = _group_norm_lanes(module, key, module.weights.norm_key, lanes)
    query_norm = _group_norm_lanes(module, residual_lanes, module.weights.norm_query, lanes)
    ttnn.deallocate(key)
    key_global = ttnn.all_gather(key_norm, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    query_global = ttnn.all_gather(query_norm, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(key_norm)
    ttnn.deallocate(query_norm)
    for tensor in (key_global, query_global):
        module.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    gated = gate_lanes(key_global, query_global, value, lanes)
    ttnn.deallocate(key_global)
    ttnn.deallocate(query_global)
    ttnn.deallocate(value)
    gated.update_tensor_topology(residual_lanes.tensor_topology())
    module._validate_rows_residual(gated, lanes, label="PLE lanes gated value")
    normalized = _group_norm_lanes(module, gated, module.weights.norm_conv, lanes)
    output = conv_lanes(lanes_state.conv, normalized, module.weights.conv_taps, gated, lanes, shift=True)
    ttnn.deallocate(normalized)
    ttnn.deallocate(gated)
    output.update_tensor_topology(residual_lanes.tensor_topology())
    module._validate_rows_residual(output, lanes, label="PLE lanes residual delta")
    lanes_state.token_contexts = prepared.next_contexts
    lanes_state.validate()
    return output


def ple_lanes_composed(module, residual_lanes, prepared, lanes_state):
    return type(module).forward_prepared_lanes(module, residual_lanes, prepared, lanes_state)


# ------------------------------------------------------------------------------------------------ the verify rows
# forward_prepared_rows (R tokens of one sequence, token-major [1,R,4,640]) is the lane form's front op for op with
# row j as lane j; only the conv differs (the window [history | normalized], no shift; the commit selects the history).


def rows_fused_admits(rows: int) -> bool:
    return TP_SIZE == 4 and rows <= ROWS_FUSED_MAX and os.environ.get(ROWS_FUSED_ENV, "1") != "0"


def _project_rows_dram_sharded(module, embedding_tile, rows: int):
    """``_project_rows`` with ``_project``'s DRAM-sharded linears (the decode weight copies) on the R-row tile."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    full_embedding = ttnn.all_gather(
        embedding_tile, dim=3, cluster_axis=TP_AXIS, memory_config=module.decode_activation_memory_config
    )
    ttnn.deallocate(embedding_tile)
    module.mesh_contract.validate_tensor(full_embedding, placement=TensorPlacement.REPLICATED)
    key_flat = module._linear_dram_sharded(full_embedding, module.weights.key_decode, module.key_decode_program_config)
    value_flat = module._linear_dram_sharded(
        full_embedding, module.weights.value_decode, module.value_decode_program_config
    )
    ttnn.deallocate(full_embedding)
    key = ttnn.reshape(key_flat, pm._rows_residual_shape(rows))
    value_shape = (1, rows, 1, LOCAL_HIDDEN)
    same_shape = tuple(int(v) for v in value_flat.shape) == value_shape
    value = value_flat if same_shape else ttnn.reshape(value_flat, value_shape)
    ttnn.deallocate(key_flat)
    if value is not value_flat:
        ttnn.deallocate(value_flat)
    module._validate_rows_residual(key, rows, label="PLE rows key projection")
    return key, value


def _pair_norms_rows(module, key, query, rows: int, branch_weights: bool = False):
    """The R key and R query group norms as one stats program, one stats all_gather and one normalize program -> the
    local ``[1,2R,4,640]`` (blocks 0..R-1 the key's norms, R..2R-1 the query's)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    s = stats_lanes(key, rows, second=query)
    s.update_tensor_topology(key.tensor_topology())
    module.mesh_contract.validate_tensor(s, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    gathered = ttnn.all_gather(s, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(s)
    module.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    weights = module.weights
    norms = normalize_lanes(
        key,
        gathered,
        weights.norm_key,
        rows,
        second=query,
        second_weight=weights.norm_query,
        branch_weights=branch_weights,
    )
    ttnn.deallocate(gathered)
    norms.update_tensor_topology(key.tensor_topology())
    return norms


def _rows_dram_sharded(module) -> bool:
    return module.decode_activation_memory_config is not None and os.environ.get(ROWS_DRAM_SHARDED_ENV, "1") != "0"


def _gated_rows(module, residual_rows, prepared, rows: int, normalized, *, branch_weights: bool = False):
    """The body of the rows form in front of its convolution: returns the gated value rows ``[1,R,4,640]`` and leaves their
    conv norm in ``normalized`` (the same shape). ``branch_weights``: :func:`normalize_lanes`'."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    if _row_tiles_on() and rows <= ROW_TILES_MAX_ROWS:
        embedding_tile = row_tiles(prepared.embedding_rows)
    else:
        embedding_tile = ttnn.to_layout(
            prepared.embedding_rows, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    embedding_tile.update_tensor_topology(prepared.embedding_rows.tensor_topology())
    module.mesh_contract.validate_tensor(embedding_tile, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    if _rows_dram_sharded(module):
        key, value = _project_rows_dram_sharded(module, embedding_tile, rows)
    else:
        key, value = module._project_rows(embedding_tile, rows)
    if os.environ.get(ROWS_PAIR_ENV, "1") != "0" and fp.accessor_args(key) == fp.accessor_args(residual_rows):
        norms = _pair_norms_rows(module, key, residual_rows, rows, branch_weights)
        ttnn.deallocate(key)
        local = dots_lanes(norms, rows) if branch_weights else norms  # the sum over the devices in another order
        local.update_tensor_topology(norms.tensor_topology())
        pair_global = ttnn.all_gather(local, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(norms)
        if local is not norms:
            ttnn.deallocate(local)
        module.mesh_contract.validate_tensor(pair_global, placement=TensorPlacement.REPLICATED)
        gated = gate_lanes(pair_global, pair_global, value, rows, dots=pair_global if branch_weights else None)
        ttnn.deallocate(pair_global)
    else:
        key_norm = _group_norm_lanes(module, key, module.weights.norm_key, rows, branch_weights=branch_weights)
        query_norm = _group_norm_lanes(
            module, residual_rows, module.weights.norm_query, rows, branch_weights=branch_weights
        )
        ttnn.deallocate(key)
        key_global = ttnn.all_gather(key_norm, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        query_global = ttnn.all_gather(query_norm, dim=3, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(key_norm)
        ttnn.deallocate(query_norm)
        for tensor in (key_global, query_global):
            module.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        gated = gate_lanes(key_global, query_global, value, rows)
        ttnn.deallocate(key_global)
        ttnn.deallocate(query_global)
    ttnn.deallocate(value)
    gated.update_tensor_topology(residual_rows.tensor_topology())
    module._validate_rows_residual(gated, rows, label="PLE rows gated value")
    _group_norm_lanes(module, gated, module.weights.norm_conv, rows, out=normalized, branch_weights=branch_weights)
    return gated


def ple_rows_fused(module, residual_rows, prepared, rows_state):
    """``Qwen38TTNNPLE.forward_prepared_rows`` on the lane programs and the conv window: the delta ``[1,R,4,640]``; the
    conv norm lands in ``rows_state.normalized``, the history is not advanced."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple as pm

    rows_state.validate()
    rows = rows_state.rows
    module._validate_rows_residual(residual_rows, rows, label="PLE rows residual input")
    if not isinstance(prepared, pm.Qwen38TTNNPLERowsPreparedInput) or not prepared.active:
        raise TypeError("PLE rows input must be a live Qwen38TTNNPLERowsPreparedInput")
    module._validate_prepared_rows(prepared.embedding_rows, rows, label="prepared PLE rows")
    gated = _gated_rows(module, residual_rows, prepared, rows, rows_state.normalized)
    output = conv_window(rows_state.history, rows_state.normalized, module.weights.conv_taps, gated)
    ttnn.deallocate(gated)
    output.update_tensor_topology(residual_rows.tensor_topology())
    module._validate_rows_residual(output, rows, label="PLE rows residual delta")
    return pm.Qwen38TTNNPLERowsResult(output, rows_state)


def ple_lane_rows_fused(module, residual_rows, prepared, lanes_state):
    """``Qwen38TTNNPLE.forward_prepared_rows_lanes`` on the same programs: the B x R rows of B sequences, each with its own
    conv window; the norms weigh every residual branch by its own row, as that method's chain does."""

    lanes, total = lanes_state.lanes, lanes_state.lanes * lanes_state.rows
    module._validate_prepared_rows(prepared.embedding_rows, total, label="prepared PLE lane rows")
    flat = lambda tensor, rows: ttnn.experimental.view(tensor, (1, rows, BRANCHES, LOCAL_HIDDEN))  # the same pages
    normalized, history = flat(lanes_state.normalized, total), flat(lanes_state.history, lanes * CONV_STATE_LENGTH)
    gated = _gated_rows(module, residual_rows, prepared, total, normalized, branch_weights=True)
    output = conv_window(history, normalized, module.weights.conv_taps, gated, lanes)
    ttnn.deallocate(gated)
    output.update_tensor_topology(residual_rows.tensor_topology())
    module._validate_rows_residual(output, total, label="PLE lane rows residual delta")
    return output


register(
    FusedKernel(
        name=NAME,
        replaces="Qwen38TTNNPLE.forward_prepared (layer 1, once per step): the group norms (3 x [pre, reshape, post]), the "
        "gate chain (12 programs), the convolution (multiply, 3 mac, silu), the delta add and the 10 state copies -> stats x3, "
        "normalize x3, gate, conv = 8 programs; tilize, the embedding gather, the two linears and the 6 collectives stay; "
        "forward_prepared_lanes runs the same 8 programs on the B row-blocks (one core per lane, the conv per column "
        "block); forward_prepared_rows (R <= 8) runs them with row j as lane j, the conv reading the [history | rows] "
        "window",
        tolerance=BITWISE,
        fused=ple_fused,
        composed=ple_composed,
        gate=None,
    )
)
