# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""matmul: `torch.matmul(a, b)` of two float tensors, as one Metal 2.0 ProgramSpec dispatch.

INPUT_TAGGERS (the properties of a call, axes.py), SUPPORTED, EXCLUSIONS and validate(), then the public entry
point, which validates and dispatches exactly one `ttnn.generic_op` of one ProgramSpec
(matmul_program_artifacts.py).
"""

from __future__ import annotations

import math

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .axes import (
    AXES,
    FLOAT_DTYPES,
    LEGACY_FAMILIES,
    MX,
    applied_activations,
    canonical_program_config,
    cell_of_call,
    default_compute_fields,
    product_shape,
)
from .matmul_program_artifacts import create_program_artifacts, create_zero_fill_artifacts


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io (tensor_indices: name ->
    index in io)."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS: the properties of a call derived from its shapes and arguments (axes.py).
# ---------------------------------------------------------------------------

INPUT_TAGGERS = AXES

# ---------------------------------------------------------------------------
# 2. SUPPORTED: the values of each property of a call that the op accepts.
#
#    The operands. bfloat16, float32 and the eight MX formats, each operand in its own format (mixed pairs too),
#    both in tile layout or both row-major. Each is interleaved in DRAM or in L1, or height-, width- or
#    block-sharded in L1, whatever the other one's placement: one data path serves every pair, each operand read
#    through its TensorAccessor, which resolves a tile to its DRAM bank, L1 bank or shard core. An MXFP4 operand
#    whose matmul partner is not MXFP4 (another dtype, or a transposed a's staged ring) is converted into a
#    bfloat16 ring by the compute kernel first: Quasar's matmul takes MXFP4 only as a 2x-packed source both
#    operands share. Row-major operands are gathered into tiles by the reader, or tilized by the compute kernel,
#    so the math stays on tiles, and their result is row-major (the compute kernel packs it untilized).
#
#    The shapes. Ranks 1 to 6; a batch of pairs, one b for a batch of a (folded into one tall product), one a for
#    a batch of b and torch's two-sided broadcast (the reader maps each result image to a's and b's matrix); M, K
#    and N that are not multiples of 32 (the reader zeroes the last K tile's padding, so it adds nothing to a
#    sum); a vector b (the reader builds the vector's row tiles; a's tiles are transposed by the matmul unpacker),
#    a vector a (the matrix-vector product b^T a) and the dot product; an operand with a dimension of 0 (zeros of
#    the result's shape from a zero-fill program of its own, and no dispatch where the result has no elements).
#    `transpose_a` reads a's stored tile (k, m) for the product's (m, k), `transpose_b` b's stored tile (n, k) for
#    the product's (k, n).
#
#    The result. `dtype` names bfloat16, float32 or an MX format (None: a's dtype, or the dtype of
#    `optional_output_tensor`); the out ring takes the result's format, so the packer rounds DEST into it once.
#    `memory_config` names any destination: interleaved in DRAM or L1, or sharded in L1; the writer stores through
#    the result's accessor, and the op makes a shard spec for a sharded config without one ("/auto").
#    `optional_output_tensor` is the program's output buffer, checked against the result's shape, layout, dtype
#    and memory config first. `output_tile` is None or the 32 x 32 `ttnn.Tile`, which is the tile every ring
#    already carries (any other tile reads as its shape, a value outside SUPPORTED).
#
#    The configs. `fp32_dest_acc_en=True` is a 32-bit DEST, False a 16-bit one, with any operand and result dtype
#    (under a 16-bit DEST a float32 result is packed as bfloat16 and widened by the writer, which is exact). A
#    program config of tt-metal's unified, 1D, 2D or Reuse family, of either class family, is read by attributes;
#    every field is a hint the op's own blocking chooser ignores, except three: a legacy (1D, 2D, Reuse) config's
#    `per_core_M` / `per_core_N` give a sharded result its shard shape (`_output_memory_config`), a 1D config's
#    `untilize_out` gives a row-major result, and a `fused_activation` is applied. The families that do not run
#    on Quasar (DRAM-sharded, 1D with gather_in0) read as values outside SUPPORTED. A core grid is a hint as well
#    (the result is the same); it only lowers the default fidelity.
#
#    The activations, by name, as a `ttnn.UnaryWithParam` (read by its `op_type`) or fused in a program config:
#    each is applied by the compute kernel to the finished sum in DEST before the one rounding, with tt-metal's
#    parameters and by the SFPU call tt-metal's unary table gives the name (gelu_tanh, whose tt-metal kernel does
#    not build on Quasar, by the compute kernel's own). An unknown name, and an argument and a fused activation
#    at once, read as values outside SUPPORTED.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, *MX],
    "fp32_dest_acc_en": [False, True],
    "dtype_b": [ttnn.bfloat16, ttnn.float32, *MX],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["DRAM", "L1"],
    "sharding": ["interleaved", "height", "width", "block"],
    "memory_config_b": ["DRAM", "L1"],
    "sharding_b": ["interleaved", "height", "width", "block"],
    "transpose_a": [False, True],
    "transpose_b": [False, True],
    "output_memory": [
        "DRAM",
        "L1",
        "L1/height",
        "L1/width",
        "L1/block",
        "L1/height/auto",
        "L1/width/auto",
        "L1/block/auto",
    ],
    "output_dtype": [None, ttnn.bfloat16, ttnn.float32, *MX],
    "program_config": ["none", "unified", "1d", "2d", "reuse"],
    "untilize_out": [False, True],
    "activation": [
        None,
        "relu",
        "gelu",
        "silu",
        "relu6",
        "tanh",
        "sigmoid",
        "hardsigmoid",
        "hardtanh",
        "selu",
        "softplus",
        "gelu_approx",
        "sigmoid_approx",
        "exp",
        "sin",
        "cos",
        "cosh",
        "sinh",
        "abs",
        "sign",
        "square",
        "xielu",
        "alt_complex_rotate90",
        "hardmish",
        "mish",
        "mish_approx",
        "gelu_tanh",
    ],
    "activation_given": ["none", "argument", "object", "fused"],
    "core_grid": [None, "given"],
    "output_tile": [None, "32x32"],
    "optional_output_tensor": ["none", "given"],
    "form": ["matrix", "matrix_vector", "vector_matrix", "dot"],
    "rank": [1, 2, 3, 4, 5, 6],
    "batch": ["single", "batched", "broadcast_b", "broadcast_a", "broadcast_both"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "volume": ["nonzero", "zero"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS: combinations of supported values that the op refuses. An operand sharded in DRAM, which no single
#    property names (the buffer and the sharding are each supported). Row-major operands are gathered into tiles
#    from whole-row pages: a width- or block-sharded row-major operand (a page that is part of a row) and a vector
#    operand (the matrix-vector path builds its row tiles from tile pages) are not built.
# ---------------------------------------------------------------------------

_ROW_MAJOR = ttnn.ROW_MAJOR_LAYOUT
EXCLUSIONS = [
    *[
        {buffer: "DRAM", sharding: how}
        for buffer, sharding in (("memory_config", "sharding"), ("memory_config_b", "sharding_b"))
        for how in ("height", "width", "block")
    ],
    *[{"layout": _ROW_MAJOR, axis: how} for axis in ("sharding", "sharding_b") for how in ("width", "block")],
    *[{"layout": _ROW_MAJOR, "form": form} for form in ("matrix_vector", "vector_matrix", "dot")],
]


# ---------------------------------------------------------------------------
# 4. validate(): refuses a malformed call and a call the op does not support.
# ---------------------------------------------------------------------------


def default_compute_kernel_config(output_dtype=ttnn.float32, operand_dtypes=(ttnn.float32, ttnn.float32), hinted=False):
    """What `compute_kernel_config=None` means: tt-metal's default (`default_compute_fields`), defined here and
    only here."""
    return ttnn.ComputeConfigDescriptor(**default_compute_fields(output_dtype, operand_dtypes, hinted))


def _result_dtype(input_tensor_a, dtype, optional_output_tensor):
    if dtype is not None:
        return dtype
    if optional_output_tensor is not None:
        return optional_output_tensor.dtype
    return input_tensor_a.dtype


def _resolve_config(
    input_tensor_a, input_tensor_b, compute_kernel_config, dtype, optional_output_tensor, program_config, core_grid
):
    """The three fields the op reads, as a ComputeConfigDescriptor: off the caller's config (a
    `ttnn.ComputeConfigDescriptor` or tt-metal's device compute kernel config, read as attributes), or the default
    resolved with the call's dtypes and hints."""
    if compute_kernel_config is None:
        return default_compute_kernel_config(
            output_dtype=_result_dtype(input_tensor_a, dtype, optional_output_tensor),
            operand_dtypes=(input_tensor_a.dtype, input_tensor_b.dtype),
            hinted=program_config is not None or core_grid is not None,
        )
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_kernel_config.math_fidelity,
        fp32_dest_acc_en=bool(compute_kernel_config.fp32_dest_acc_en),
        math_approx_mode=bool(getattr(compute_kernel_config, "math_approx_mode", False)),
    )


def _check_structure(input_tensor_a, input_tensor_b, transpose_a, transpose_b):
    """Malformed calls, refused with ValueError before the call's properties are read: an operand of rank 0, a
    dtype that is not a float, operands in two layouts, inner dimensions that differ, batch dimensions that do
    not broadcast."""
    a, b = tuple(input_tensor_a.shape), tuple(input_tensor_b.shape)
    if len(a) == 0 or len(b) == 0:
        raise ValueError(f"matmul: each operand needs at least one dimension, got {list(a)} and {list(b)}")
    for name, tensor in (("input_tensor_a", input_tensor_a), ("input_tensor_b", input_tensor_b)):
        if tensor.dtype not in FLOAT_DTYPES:
            raise ValueError(f"matmul: {name} has dtype {tensor.dtype}; the op multiplies float tensors")
    if input_tensor_a.layout != input_tensor_b.layout:
        raise ValueError(f"matmul: operands in two layouts ({input_tensor_a.layout}, {input_tensor_b.layout})")
    ka = a[-2] if transpose_a and len(a) >= 2 else a[-1]
    kb = b[0] if len(b) == 1 else (b[-1] if transpose_b else b[-2])
    if ka != kb:
        raise ValueError(
            f"matmul: inner dimensions differ ({list(a)} x {list(b)}, transposes {transpose_a}, {transpose_b})"
        )
    try:
        product_shape(a, b, transpose_a, transpose_b)
    except RuntimeError as e:
        raise ValueError(f"matmul: batch dimensions of {list(a)} and {list(b)} do not broadcast") from e


def _check_row_major_result(input_tensor_a, dtype, optional_output_tensor):
    """Row-major operands give a row-major result, which a block format (an MX type) cannot be."""
    if input_tensor_a.layout != ttnn.ROW_MAJOR_LAYOUT:
        return
    result = _result_dtype(input_tensor_a, dtype, optional_output_tensor)
    if result not in (ttnn.bfloat16, ttnn.float32):
        raise ValueError(f"matmul: row-major operands give a row-major result, which cannot be {result}")


def _untilize_out(program_config):
    """A program config's `untilize_out` (the 1D config's field, read by attribute) asks for a row-major result."""
    return bool(getattr(program_config, "untilize_out", False))


def _check_untilize_out(input_tensor_a, memory_config, dtype, program_config, optional_output_tensor):
    """`untilize_out`: a row-major result needs a sharded `memory_config` and a bfloat16 or float32 result,
    refused with ValueError otherwise (an `optional_output_tensor` stands for both when they are None)."""
    if not _untilize_out(program_config):
        return
    where = (
        memory_config
        if memory_config is not None
        else (optional_output_tensor.memory_config() if optional_output_tensor is not None else None)
    )
    if where is None or not where.is_sharded():
        raise ValueError("matmul: untilize_out needs a sharded memory_config")
    result = _result_dtype(input_tensor_a, dtype, optional_output_tensor)
    if result not in (ttnn.bfloat16, ttnn.float32):
        raise ValueError(f"matmul: untilize_out needs a bfloat16 or float32 result, not {result}")


def _result_layout(input_tensor_a, program_config):
    """The result's layout: row-major for row-major operands and with `untilize_out`, else tile."""
    row_major = _untilize_out(program_config) or input_tensor_a.layout == ttnn.ROW_MAJOR_LAYOUT
    return ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT


def _check_output_tensor(
    input_tensor_a,
    input_tensor_b,
    transpose_a,
    transpose_b,
    memory_config,
    dtype,
    program_config,
    output_tile,
    optional_output_tensor,
):
    """The tensor that receives the result, refused with ValueError: it must have the result's shape and layout,
    the dtype `dtype` names and the memory config `memory_config` names (each when given), and it cannot come
    with an `output_tile`."""
    if optional_output_tensor is None:
        return
    if output_tile is not None:
        raise ValueError("matmul: output_tile and optional_output_tensor are mutually exclusive")
    shape = product_shape(tuple(input_tensor_a.shape), tuple(input_tensor_b.shape), transpose_a, transpose_b)
    if list(optional_output_tensor.shape) != list(shape):
        raise ValueError(
            f"matmul: optional_output_tensor has shape {list(optional_output_tensor.shape)}, the result "
            f"is {list(shape)}"
        )
    if optional_output_tensor.layout != _result_layout(input_tensor_a, program_config):
        raise ValueError(
            f"matmul: optional_output_tensor is in {optional_output_tensor.layout}; the result is in "
            f"{_result_layout(input_tensor_a, program_config)}"
        )
    if dtype is not None and optional_output_tensor.dtype != dtype:
        raise ValueError(
            f"matmul: optional_output_tensor has dtype {optional_output_tensor.dtype}, dtype names {dtype}"
        )
    if memory_config is not None:
        theirs = optional_output_tensor.memory_config()
        same = theirs == memory_config or (
            # A sharded config without a shard spec names a buffer and a sharding, which the tensor must have.
            memory_config.is_sharded()
            and memory_config.shard_spec is None
            and (theirs.buffer_type, theirs.memory_layout) == (memory_config.buffer_type, memory_config.memory_layout)
        )
        if not same and memory_config.is_sharded():
            # The shards the op itself would give the result (a legacy program config's shard shape).
            same = theirs == _output_memory_config(
                memory_config,
                program_config,
                shape,
                input_tensor_a.device(),
                _result_layout(input_tensor_a, program_config),
            )
        if not same:
            raise ValueError(f"matmul: optional_output_tensor is in {theirs}, memory_config names {memory_config}")


def validate(
    input_tensor_a,
    input_tensor_b,
    *,
    transpose_a=False,
    transpose_b=False,
    memory_config=None,
    dtype=None,
    program_config=None,
    activation=None,
    compute_kernel_config=None,
    core_grid=None,
    output_tile=None,
    optional_output_tensor=None,
    global_cb=None,
    sub_device_id=None,
):
    """Refuse a malformed call (ValueError / TypeError / NotImplementedError) and anything outside SUPPORTED or
    inside EXCLUSIONS (UnsupportedAxisValue / ExcludedCell). The call's properties are read with `cell_of_call`
    (axes.py). Returns the resolved compute config."""
    # tt-metal's `global_cb` serves a factory that does not run on Quasar, and the op takes no sub-device.
    if global_cb is not None:
        raise NotImplementedError("matmul: global_cb must be None")
    if sub_device_id is not None:
        raise NotImplementedError("matmul: sub_device_id must be None")
    _check_structure(input_tensor_a, input_tensor_b, transpose_a, transpose_b)
    _check_row_major_result(input_tensor_a, dtype, optional_output_tensor)
    _check_untilize_out(input_tensor_a, memory_config, dtype, program_config, optional_output_tensor)
    if core_grid is not None and program_config is not None:
        raise ValueError("matmul: core_grid and program_config are mutually exclusive")
    # With an operand that has a dimension of 0 the result is zeros and optional_output_tensor is not looked at.
    if not _has_zero_dimension(input_tensor_a, input_tensor_b):
        _check_output_tensor(
            input_tensor_a,
            input_tensor_b,
            transpose_a,
            transpose_b,
            memory_config,
            dtype,
            program_config,
            output_tile,
            optional_output_tensor,
        )
    config = _resolve_config(
        input_tensor_a, input_tensor_b, compute_kernel_config, dtype, optional_output_tensor, program_config, core_grid
    )

    axes = cell_of_call(
        input_tensor_a,
        input_tensor_b,
        fp32_dest_acc_en=config.fp32_dest_acc_en,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        memory_config=memory_config,
        dtype=dtype,
        program_config=program_config,
        activation=activation,
        core_grid=core_grid,
        output_tile=output_tile,
        optional_output_tensor=optional_output_tensor,
    )

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"matmul: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"matmul: unsupported combination: {exc}")
    return config


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def matmul(
    input_tensor_a: ttnn.Tensor,
    input_tensor_b: ttnn.Tensor,
    *,
    transpose_a: bool = False,
    transpose_b: bool = False,
    memory_config: "ttnn.MemoryConfig" = None,
    dtype: ttnn.DataType = None,
    program_config=None,
    activation=None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    core_grid=None,
    output_tile=None,
    optional_output_tensor: ttnn.Tensor = None,
    global_cb=None,
    sub_device_id=None,
) -> ttnn.Tensor:
    call = prepare(
        input_tensor_a,
        input_tensor_b,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        memory_config=memory_config,
        dtype=dtype,
        program_config=program_config,
        activation=activation,
        compute_kernel_config=compute_kernel_config,
        core_grid=core_grid,
        output_tile=output_tile,
        optional_output_tensor=optional_output_tensor,
        global_cb=global_cb,
        sub_device_id=sub_device_id,
    )
    if call["zeros"]:
        return _zeros(input_tensor_a, call["shape"], dtype, memory_config, _result_layout(input_tensor_a, None))
    output = call["output"]
    spec, run_args, tensor_indices = create_program_artifacts(
        input_tensor_a,
        input_tensor_b,
        output,
        call["config"],
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        activation=call["activation"],
    )
    return _generic_op([input_tensor_a, input_tensor_b, output], spec, run_args, tensor_indices)


def prepare(
    input_tensor_a,
    input_tensor_b,
    *,
    transpose_a=False,
    transpose_b=False,
    memory_config=None,
    dtype=None,
    program_config=None,
    activation=None,
    compute_kernel_config=None,
    core_grid=None,
    output_tile=None,
    optional_output_tensor=None,
    global_cb=None,
    sub_device_id=None,
):
    """What the entry point settles before it builds the program, in its order: validate (the resolved compute
    config), the result's shape, whether the call is the zero-fill one (an operand with a dimension of 0), the
    result tensor (the caller's, or allocated where `memory_config` says) and the one activation applied."""
    config = validate(
        input_tensor_a,
        input_tensor_b,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        memory_config=memory_config,
        dtype=dtype,
        program_config=program_config,
        activation=activation,
        compute_kernel_config=compute_kernel_config,
        core_grid=core_grid,
        output_tile=output_tile,
        optional_output_tensor=optional_output_tensor,
        global_cb=global_cb,
        sub_device_id=sub_device_id,
    )
    shape = product_shape(tuple(input_tensor_a.shape), tuple(input_tensor_b.shape), transpose_a, transpose_b)
    call = {
        "config": config,
        "shape": shape,
        "zeros": _has_zero_dimension(input_tensor_a, input_tensor_b),
        "output": None,
        "activation": None,
    }
    if call["zeros"]:
        return call
    if optional_output_tensor is not None:
        # The result is written into the caller's tensor (validate() checked it), which is returned.
        call["output"] = optional_output_tensor
    else:
        layout = _result_layout(input_tensor_a, program_config)
        where = _output_memory_config(memory_config, program_config, shape, input_tensor_a.device(), layout)
        call["output"] = _allocate_output(input_tensor_a, shape, dtype, where, layout)
    # validate() admits one activation at most: the argument's or the program config's fused one.
    call["activation"] = next(iter(applied_activations(activation, program_config)), None)
    return call


def _has_zero_dimension(input_tensor_a, input_tensor_b):
    return 0 in tuple(input_tensor_a.shape) or 0 in tuple(input_tensor_b.shape)


def _zeros(input_tensor_a, shape, dtype, memory_config, layout=ttnn.TILE_LAYOUT):
    """An operand with a dimension of 0. The result has the output's shape, `dtype` else a's, tile layout and the
    placement `memory_config` names (row-major for row-major operands), every element zero; `program_config`,
    `activation` and `optional_output_tensor` are not looked at. With elements (K = 0) the zeros are the call's
    one dispatch, a zero-fill program of the op's own; without any the result needs no device work."""
    output = _allocate_output(
        input_tensor_a,
        shape,
        dtype,
        _output_memory_config(memory_config, None, shape, input_tensor_a.device(), layout),
        layout,
    )
    if math.prod(int(d) for d in shape) == 0:
        return output
    spec, run_args, tensor_indices = create_zero_fill_artifacts(output)
    return _generic_op([output], spec, run_args, tensor_indices)


def _output_memory_config(memory_config, program_config, shape, device, layout=ttnn.TILE_LAYOUT):
    """Where the result goes: a ttnn memory config with a shard spec wherever it is sharded.

    - None: DRAM interleaved. An interleaved config, or a sharded one with a shard spec: used exactly.
    - A sharded config without a shard spec (`ttnn.L1_<HOW>_SHARDED_MEMORY_CONFIG`): a spec the op makes for the
      result's shape, every shard a whole number of tiles (`_sized_shards`).
    - Under a 1D, 2D or Reuse program config a sharded result's shards are the config's
      `[per_core_M * 32, per_core_N * 32]`, as tt-metal's factories of those configs take the shard shape from
      the program config: on the caller's cores and orientation where the memory config names them, else on as
      many cores as the result has shards of that shape.
    The program config is read by attributes, never by class. The writer stores through the result's
    TensorAccessor, so every placement takes the same kernels."""
    if memory_config is None:
        return ttnn.DRAM_MEMORY_CONFIG
    if not memory_config.is_sharded():
        return memory_config
    spec = memory_config.shard_spec
    if canonical_program_config(program_config) in LEGACY_FAMILIES:
        shard = [int(program_config.per_core_M) * 32, int(program_config.per_core_N) * 32]
        if spec is not None:
            if list(spec.shape) == shard:
                return memory_config
            return ttnn.MemoryConfig(
                memory_config.memory_layout,
                memory_config.buffer_type,
                ttnn.ShardSpec(spec.grid, shard, spec.orientation),
            )
        return _config_shards(memory_config, shard, shape, device)
    if spec is not None:
        return memory_config
    how = _SHARDING_OF[memory_config.memory_layout]
    return _sized_shards(how, tuple(shape), layout, device)


_SHARDING_OF = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "height",
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: "width",
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: "block",
}


def _config_shards(memory_config, shard, shape, device):
    """A sharded config of `shard`-shaped shards covering a result of `shape` (tile-padded; every dimension but
    the last flattened into rows), dealt row-major over the device's grid as many as there are shards (a legacy
    program config's shard shape, for a memory config without a shard spec)."""

    def padded(extent):
        return -(-int(extent) // 32) * 32

    rows = math.prod(int(d) for d in shape[:-2]) * padded(shape[-2]) if len(shape) >= 2 else 32
    cols = padded(shape[-1]) if len(shape) >= 1 else 32
    down, across = -(-rows // shard[0]), -(-cols // shard[1])
    grid = device.compute_with_storage_grid_size()
    layout = memory_config.memory_layout
    if layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        if across > grid.x or down > grid.y:
            raise UnsupportedAxisValue(
                f"matmul: the program config's {down} x {across} result shards do not fit the {grid.y} x {grid.x} grid"
            )
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
    else:
        count = down if layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED else across
        if count > grid.x * grid.y:
            raise UnsupportedAxisValue(
                f"matmul: the program config's {count} result shards exceed the {grid.x * grid.y} cores"
            )
        cores = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
    return ttnn.MemoryConfig(
        layout, memory_config.buffer_type, ttnn.ShardSpec(cores, shard, ttnn.ShardOrientation.ROW_MAJOR)
    )


# The shards the op gives a result whose sharded memory config has no shard spec: the way tt-metal's model tests
# size a sharded tensor of a shape.

_TILE = 32


def _height_shards(shape, tile: bool, cores: int) -> tuple:
    """(number of cores, (rows per shard, width)) of a height-sharded tensor of `shape`.

    Every dimension but the last is flattened into rows, and the rows are dealt evenly to the largest number of
    cores, at most `cores`, that divides them. In tile layout the rows are those of the padded shape and a shard
    holds whole tiles, so its height is a multiple of 32. One core always qualifies."""
    shape = [1] * (2 - len(shape)) + [int(d) for d in shape]
    if tile:
        shape = shape[:-2] + [-(-shape[-2] // _TILE) * _TILE, -(-shape[-1] // _TILE) * _TILE]
    rows, width, step = math.prod(shape[:-1]), shape[-1], _TILE if tile else 1
    count = next(n for n in range(max(1, min(cores, rows)), 0, -1) if rows % n == 0 and (rows // n) % step == 0)
    return count, (rows // count, width)


def _width_shards(shape, tile: bool, cores: int) -> tuple:
    """(number of cores, (rows, columns per shard)) of a width-sharded tensor of `shape`.

    Every core holds all the rows (every dimension but the last, flattened) and a run of columns: the columns are
    dealt evenly to the largest number of cores, at most `cores`, that divides them. In tile layout the shape is
    the padded one and a shard holds whole tiles, so its width is a multiple of 32. One core always qualifies.
    ([1, 1, 32, 256] in tile layout over two cores is the shard shape [32, 128].)"""
    shape = [1] * (2 - len(shape)) + [int(d) for d in shape]
    if tile:
        shape = shape[:-2] + [-(-shape[-2] // _TILE) * _TILE, -(-shape[-1] // _TILE) * _TILE]
    rows, width, step = math.prod(shape[:-1]), shape[-1], _TILE if tile else 1
    count = next(n for n in range(max(1, min(cores, width)), 0, -1) if width % n == 0 and (width // n) % step == 0)
    return count, (rows, width // count)


def _block_shards(shape, tile: bool, grid_x: int, grid_y: int) -> tuple:
    """((columns of cores, rows of cores), (rows per shard, columns per shard)) of a block-sharded tensor of
    `shape`.

    The rows (every dimension but the last, flattened) are dealt to rows of cores and the columns to columns of
    cores, each as the other two schemes deal theirs: evenly, to the largest number the device's grid has that
    divides them, whole tiles to a shard in tile layout. A rectangle of cores from the grid's corner holds the
    tensor; one core always qualifies. ([1, 1, 64, 128] in tile layout over a 2 x 2 rectangle is the shard shape
    [32, 64].)"""
    shape = [1] * (2 - len(shape)) + [int(d) for d in shape]
    if tile:
        shape = shape[:-2] + [-(-shape[-2] // _TILE) * _TILE, -(-shape[-1] // _TILE) * _TILE]
    rows, width, step = math.prod(shape[:-1]), shape[-1], _TILE if tile else 1
    down = next(n for n in range(max(1, min(grid_y, rows)), 0, -1) if rows % n == 0 and (rows // n) % step == 0)
    across = next(n for n in range(max(1, min(grid_x, width)), 0, -1) if width % n == 0 and (width // n) % step == 0)
    return (across, down), (rows // down, width // across)


def _sized_shards(how, shape, layout, device):
    """The L1 memory config of a tensor of `shape` and `layout` sharded `how` ("height", "width" or "block"),
    sized for this tensor on this device."""
    grid = device.compute_with_storage_grid_size()
    tile = layout == ttnn.TILE_LAYOUT
    if how == "block":
        (across, down), shard = _block_shards(shape, tile, grid.x, grid.y)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})
        strategy = ttnn.ShardStrategy.BLOCK
    else:
        sizer, strategy = {
            "height": (_height_shards, ttnn.ShardStrategy.HEIGHT),
            "width": (_width_shards, ttnn.ShardStrategy.WIDTH),
        }[how]
        count, shard = sizer(shape, tile, grid.x * grid.y)
        cores = ttnn.num_cores_to_corerangeset(count, grid, row_wise=True)
    return ttnn.create_sharded_memory_config(
        shape=shard,
        core_grid=cores,
        strategy=strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _allocate_output(input_tensor_a, shape, dtype, memory_config, layout=ttnn.TILE_LAYOUT):
    """The result: torch.matmul's shape (after the transposes), `dtype` else a's, tile layout (row-major with
    `untilize_out` and for row-major operands: the compute kernel packs it untilized), where `memory_config`
    says."""
    out_spec = ttnn.TensorSpec(
        ttnn.Shape(shape),
        dtype if dtype is not None else input_tensor_a.dtype,
        layout,
        memory_config,
    )
    return ttnn.allocate_tensor_on_device(out_spec, input_tensor_a.device())
