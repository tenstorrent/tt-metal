# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The routes of an SFPU op type on the Quasar-native binary_ng factory.

  SrcS   float32 or bfloat16 operands (int32 for add) and an output of their dtype, no activation, no held operand, no
         ROW operand to expand
  mixed  the same, with an activation chain on exactly one operand: on a, or on b of a commutative op
  Dest   the rest: a post activation, a chain on both operands or on b of a non-commutative op, a held operand
         (COL, SCALAR), a bfloat16 ROW operand, an output of another dtype

Each case names its route; the test reads the route that ran from the compute kernel's defines.
"""

import os
import pathlib
import re

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    INSPECTOR_YAML,
    _matches_none,
    bound_kernel_sources,
)
from tt_py_test_utils_common.utility_functions import is_quasar


def _native_enabled():
    # The native factory is the default on Quasar; TTNN_QSR_NATIVE=0 turns it off. Off Quasar the gate refuses every op.
    return is_quasar() and os.environ.get("TTNN_QSR_NATIVE", "") != "0"


_SQUARE = [ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]
_RELU = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
# 96 tiles, 3 per cluster of the 8x4 worker grid.
_SHAPE = (1, 1, 8 * 32, 12 * 32)


def _height_shards(device, shard_tiles):
    """(memory config, cluster count) of L1 height shards of `shard_tiles` tiles in column 0.

    Two clusters, or one on a device with one row of them, which has no L1 bank for a second shard.
    """
    clusters = min(2, device.compute_with_storage_grid_size().y)
    memory_config = ttnn.create_sharded_memory_config(
        (shard_tiles * 32, 32),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, clusters - 1))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    return memory_config, clusters


def _height_shards_of_33_tiles(device):
    # Shards of 33 tiles: 32 through the borrowed rings and 1 through the tail rings. The last of two shards holds 32.
    memory_config, clusters = _height_shards(device, 33)
    return memory_config, ((32 * clusters + 1) * 32, 32)


# name -> (a shape, b shape or a Python scalar, op arguments, the output's dtype, memory config, route, golden), of
# float32 add. In fp32 the reader fills a ROW operand to whole tiles; a COL operand is held. A case with a memory config
# takes both shapes from it, sized to the device's grid.
_CASES = {
    "plain": (_SHAPE, _SHAPE, {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "scalar_b": (_SHAPE, 0.75, {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "value_a": ((1, 1, 1, 1), _SHAPE, {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "row_b": (_SHAPE, (1, 1, 1, 12 * 32), {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "tails": (None, None, {}, ttnn.float32, _height_shards_of_33_tiles, "SrcS", lambda a, b: a + b),
    "narrowing": (_SHAPE, _SHAPE, {}, ttnn.bfloat16, None, "Dest", lambda a, b: a + b),
    "square_a": (
        _SHAPE,
        _SHAPE,
        {"input_tensor_a_activations": _SQUARE},
        ttnn.float32,
        None,
        "mixed",
        lambda a, b: a * a + b,
    ),
    "square_b": (
        _SHAPE,
        _SHAPE,
        {"input_tensor_b_activations": _SQUARE},
        ttnn.float32,
        None,
        "mixed",
        lambda a, b: a + b * b,
    ),
    "square_a_scalar_b": (
        _SHAPE,
        0.75,
        {"input_tensor_a_activations": _SQUARE},
        ttnn.float32,
        None,
        "mixed",
        lambda a, b: a * a + b,
    ),
    "square_a_narrowing": (
        _SHAPE,
        _SHAPE,
        {"input_tensor_a_activations": _SQUARE},
        ttnn.bfloat16,
        None,
        "Dest",
        lambda a, b: a * a + b,
    ),
    "square_both": (
        _SHAPE,
        _SHAPE,
        {"input_tensor_a_activations": _SQUARE, "input_tensor_b_activations": _SQUARE},
        ttnn.float32,
        None,
        "Dest",
        lambda a, b: a * a + b * b,
    ),
    "square_post": (
        _SHAPE,
        _SHAPE,
        {"activations": _SQUARE},
        ttnn.float32,
        None,
        "Dest",
        lambda a, b: (a + b) * (a + b),
    ),
    "relu_post": (_SHAPE, _SHAPE, {"activations": _RELU}, ttnn.float32, None, "Dest", lambda a, b: torch.relu(a + b)),
    "col_b": (_SHAPE, (1, 1, 8 * 32, 1), {}, ttnn.float32, None, "Dest", lambda a, b: a + b),
    "square_a_col_b": (
        _SHAPE,
        (1, 1, 8 * 32, 1),
        {"input_tensor_a_activations": _SQUARE},
        ttnn.float32,
        None,
        "Dest",
        lambda a, b: a * a + b,
    ),
}
# name -> (op, the operands' dtype, op arguments, route, golden): subtract does not commute, multiply does.
_OP_CASES = {
    "subtract": ("subtract", ttnn.float32, {}, "SrcS", lambda a, b: a - b),
    "subtract_square_a": (
        "subtract",
        ttnn.float32,
        {"input_tensor_a_activations": _SQUARE},
        "mixed",
        lambda a, b: a * a - b,
    ),
    "subtract_square_b": (
        "subtract",
        ttnn.float32,
        {"input_tensor_b_activations": _SQUARE},
        "Dest",
        lambda a, b: a - b * b,
    ),
    "subtract_square_post": (
        "subtract",
        ttnn.float32,
        {"activations": _SQUARE},
        "Dest",
        lambda a, b: (a - b) * (a - b),
    ),
    "multiply_square_b": (
        "multiply",
        ttnn.float32,
        {"input_tensor_b_activations": _SQUARE},
        "mixed",
        lambda a, b: a * (b * b),
    ),
    "lt": ("lt", ttnn.float32, {}, "SrcS", lambda a, b: (a < b).float()),
    "gt": ("gt", ttnn.float32, {}, "SrcS", lambda a, b: (a > b).float()),
    "le": ("le", ttnn.float32, {}, "SrcS", lambda a, b: (a <= b).float()),
    "ge": ("ge", ttnn.float32, {}, "SrcS", lambda a, b: (a >= b).float()),
    "eq": ("eq", ttnn.float32, {}, "SrcS", lambda a, b: (a == b).float()),
    "ne": ("ne", ttnn.float32, {}, "SrcS", lambda a, b: (a != b).float()),
    "rsub": ("rsub", ttnn.float32, {}, "SrcS", lambda a, b: b - a),
    "maximum": ("maximum", ttnn.float32, {}, "SrcS", torch.maximum),
    "minimum": ("minimum", ttnn.float32, {}, "SrcS", torch.minimum),
    # The mixed route of the other ops with an exact golden. A RELU keeps the ties of the compares.
    "rsub_square_a": ("rsub", ttnn.float32, {"input_tensor_a_activations": _SQUARE}, "mixed", lambda a, b: b - a * a),
    "maximum_square_b": (
        "maximum",
        ttnn.float32,
        {"input_tensor_b_activations": _SQUARE},
        "mixed",
        lambda a, b: torch.maximum(a, b * b),
    ),
    "minimum_square_a": (
        "minimum",
        ttnn.float32,
        {"input_tensor_a_activations": _SQUARE},
        "mixed",
        lambda a, b: torch.minimum(a * a, b),
    ),
    "lt_relu_a": (
        "lt",
        ttnn.float32,
        {"input_tensor_a_activations": _RELU},
        "mixed",
        lambda a, b: (torch.relu(a) < b).float(),
    ),
    "gt_relu_a": (
        "gt",
        ttnn.float32,
        {"input_tensor_a_activations": _RELU},
        "mixed",
        lambda a, b: (torch.relu(a) > b).float(),
    ),
    "le_relu_a": (
        "le",
        ttnn.float32,
        {"input_tensor_a_activations": _RELU},
        "mixed",
        lambda a, b: (torch.relu(a) <= b).float(),
    ),
    "ge_relu_a": (
        "ge",
        ttnn.float32,
        {"input_tensor_a_activations": _RELU},
        "mixed",
        lambda a, b: (torch.relu(a) >= b).float(),
    ),
    "eq_relu_b": (
        "eq",
        ttnn.float32,
        {"input_tensor_b_activations": _RELU},
        "mixed",
        lambda a, b: (a == torch.relu(b)).float(),
    ),
    "ne_relu_b": (
        "ne",
        ttnn.float32,
        {"input_tensor_b_activations": _RELU},
        "mixed",
        lambda a, b: (a != torch.relu(b)).float(),
    ),
    # gt does not commute, so a chain on b takes Dest.
    "gt_relu_b": (
        "gt",
        ttnn.float32,
        {"input_tensor_b_activations": _RELU},
        "Dest",
        lambda a, b: (a > torch.relu(b)).float(),
    ),
    "multiply_bf16": ("multiply", ttnn.bfloat16, {}, "SrcS", lambda a, b: a * b),
    "multiply_bf16_relu_a": (
        "multiply",
        ttnn.bfloat16,
        {"input_tensor_a_activations": _RELU},
        "mixed",
        lambda a, b: torch.relu(a) * b,
    ),
}


def _kernels_logged():
    """(JIT directory, source) of each kernel this process has compiled, in order, from the inspector's kernels.yaml."""
    bound_kernel_sources()  # asserts that the file is this process's
    lines = [ln.strip().removeprefix("- ") for ln in INSPECTOR_YAML.read_text().splitlines()]
    paths = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("path:")]
    sources = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("source:")]
    assert len(paths) == len(sources), f"kernels.yaml names {len(paths)} paths and {len(sources)} sources"
    return list(zip(paths, sources))


def _compute_kernel_since(before):
    """The JIT directory of the one binary_ng compute kernel that this process compiled after `before` kernels."""
    computes = [
        (path, source)
        for path, source in _kernels_logged()[before:]
        if "/binary_ng/device/kernels" in source and "/compute/" in source
    ]
    assert len(computes) == 1, f"the op compiled {len(computes)} binary_ng compute kernels: {computes}"
    return pathlib.Path(computes[0][0]), computes[0][1]


def _route(kernel_dir):
    """The route of the compute kernel in `kernel_dir`, and its defines, from its JIT defines."""
    defines = {}
    for line in (kernel_dir / "defines_generated.h").read_text().splitlines():
        words = line.split(None, 2)
        if len(words) >= 2 and words[0] == "#define":
            defines[words[1]] = words[2] if len(words) > 2 else ""
    route = "SrcS" if "BINARY_SFPU_SRCS" in defines else "mixed" if "BINARY_SFPU_MIXED" in defines else "Dest"
    return route, defines


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name", list(_CASES))
def test_fp32_add_route(device, name):
    """Float32 add runs native as an op type on the route its case names, and gives torch's sum."""
    a_shape, b_spec, op_kwargs, out_dtype, memory, route, model = _CASES[name]
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    memory_config = ttnn.DRAM_MEMORY_CONFIG
    if memory:
        memory_config, a_shape = memory(device)
        b_spec = a_shape
    cfg = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    gen = torch.Generator().manual_seed(11)
    a = torch.rand(a_shape, generator=gen) * 8 - 4
    # A broadcast operand sits in DRAM, whatever the case's memory config.
    out_shape = torch.broadcast_shapes(tuple(a_shape), () if isinstance(b_spec, float) else tuple(b_spec))
    placement = lambda shape: memory_config if tuple(shape) == tuple(out_shape) else ttnn.DRAM_MEMORY_CONFIG
    ta = ttnn.from_torch(a, memory_config=placement(a_shape), **cfg)
    if isinstance(b_spec, float):
        tb, b = b_spec, torch.tensor(b_spec, dtype=torch.float32)
    else:
        b = torch.rand(b_spec, generator=gen) * 8 - 4
        tb = ttnn.from_torch(b, memory_config=placement(b_spec), **cfg)

    before = len(_kernels_logged())
    out = ttnn.experimental.quasar.add(ta, tb, dtype=out_dtype, memory_config=memory_config, **op_kwargs)
    kernel_dir, source = _compute_kernel_since(before)

    assert "/kernels_qsr/compute/eltwise_binary_sfpu_dfb.cpp" in source, f"the op bound {source}"
    ran, defines = _route(kernel_dir)
    assert "BINARY_SFPU_OP_TAG" in defines, "the compute kernel names no op type"
    assert ran == route, f"the op ran on the {ran} route, the case expects {route}"
    if name == "tails":
        assert int(defines.get("TAIL_TILES", "0")) > 0, "the case ran no tail ring"
    if route == "SrcS":
        batch = re.search(r"num_tiles_per_cycle\{(\d+)", (kernel_dir / "kernel_args_generated.h").read_text())
        assert batch and int(batch.group(1)) == 1, "the SrcS route runs one tile per cycle"

    got = ttnn.to_torch(out)
    golden = model(a, b).expand(got.shape)
    if out_dtype == ttnn.bfloat16:
        # Dest route: the packer narrows the float32 sum. The same bound as the fp32 to bf16 add cases of
        # test_native_output_formats_match_the_model.
        assert got.dtype == torch.bfloat16, f"the output is {got.dtype}"
        golden = golden.to(torch.bfloat16)
    differ = _matches_none(got, [golden], 0)
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from torch's result"


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name", list(_OP_CASES))
def test_op_route(device, name):
    """An op type other than float32 add runs native on the route its case names, and gives torch's result."""
    op, dtype, op_kwargs, route, model = _OP_CASES[name]
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    cfg = dict(dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gen = torch.Generator().manual_seed(11)
    a = torch.rand(_SHAPE, generator=gen) * 8 - 4
    b = torch.rand(_SHAPE, generator=gen) * 8 - 4
    # Every other column of b equals a, so the compares see ties: le differs from lt there, and eq and ne have both
    # results.
    b[..., ::2] = a[..., ::2]
    ta = ttnn.from_torch(a, **cfg)
    tb = ttnn.from_torch(b, **cfg)
    # The operands as the device holds them: bfloat16 rounds the random values.
    a, b = ttnn.to_torch(ta).float(), ttnn.to_torch(tb).float()

    before = len(_kernels_logged())
    out = getattr(ttnn.experimental.quasar, op)(ta, tb, **op_kwargs)
    kernel_dir, source = _compute_kernel_since(before)

    assert "/kernels_qsr/compute/eltwise_binary_sfpu_dfb.cpp" in source, f"the op bound {source}"
    ran, defines = _route(kernel_dir)
    assert "BINARY_SFPU_OP_TAG" in defines, "the compute kernel names no op type"
    assert ran == route, f"the op ran on the {ran} route, the case expects {route}"
    got = ttnn.to_torch(out)
    if dtype == ttnn.bfloat16:
        # The store narrows the product; the result is within one bfloat16 ULP of it.
        differ = _matches_none(got, [model(a, b).to(torch.bfloat16)], 1)
    else:
        differ = _matches_none(got, [model(a, b)], 0)
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from torch's result"


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_int32_add_route(device):
    """Plain int32 add runs native as an op type on SrcS, on two's complement words, and gives torch's sum."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    cfg = dict(dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gen = torch.Generator().manual_seed(11)
    # Both signs, and sums that wrap.
    a = torch.randint(-(2**31), 2**31, _SHAPE, generator=gen, dtype=torch.int64).to(torch.int32)
    b = torch.randint(-(2**31), 2**31, _SHAPE, generator=gen, dtype=torch.int64).to(torch.int32)

    before = len(_kernels_logged())
    out = ttnn.experimental.quasar.add(ttnn.from_torch(a, **cfg), ttnn.from_torch(b, **cfg))
    kernel_dir, source = _compute_kernel_since(before)

    assert "/kernels_qsr/compute/eltwise_binary_sfpu_dfb.cpp" in source, f"the op bound {source}"
    ran, defines = _route(kernel_dir)
    assert "BINARY_SFPU_OP_TAG" in defines, "the compute kernel names no op type"
    assert ran == "SrcS", f"the op ran on the {ran} route"
    differ = ttnn.to_torch(out) != a + b
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from torch's result"


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_fp32_add_in_place_route(device):
    """In-place float32 add of L1 height shards runs on SrcS: packer 1 writes each tile over the one unpacker 2 took."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    # Shards of 32 tiles, which the four compute threads divide: no tail ring.
    memory_config, clusters = _height_shards(device, 32)
    cfg = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    gen = torch.Generator().manual_seed(13)
    shape = (clusters * 32 * 32, 32)
    a = torch.rand(shape, generator=gen) * 8 - 4
    b = torch.rand(shape, generator=gen) * 8 - 4
    ta, tb = ttnn.from_torch(a, **cfg), ttnn.from_torch(b, **cfg)

    before = len(_kernels_logged())
    out = ttnn.experimental.quasar.add_(ta, tb)
    kernel_dir, source = _compute_kernel_since(before)

    assert "/kernels_qsr/compute/eltwise_binary_sfpu_dfb.cpp" in source, f"the op bound {source}"
    ran, _ = _route(kernel_dir)
    assert ran == "SrcS", f"the op ran on the {ran} route, the case expects SrcS"
    differ = _matches_none(ttnn.to_torch(out), [a + b], 0)
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from torch's result"
