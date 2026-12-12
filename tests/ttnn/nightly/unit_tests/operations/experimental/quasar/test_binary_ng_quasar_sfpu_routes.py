# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The routes of float32 add, an SFPU op type, on the Quasar-native binary_ng factory.

  SrcS   no activation, no held operand
  mixed  an activation chain on exactly one operand
  Dest   a post activation, a chain on both operands, or a held operand (COL, SCALAR)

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


def _height_shards_of_33_tiles():
    # Shards of 33 tiles on two clusters: 32 through the borrowed rings and 1 through the tail rings.
    return ttnn.create_sharded_memory_config(
        (33 * 32, 32),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )


# name -> (a shape, b shape or a Python scalar, op arguments, the output's dtype, memory config, route, golden).
# In fp32 the reader fills a ROW operand to whole tiles; a COL operand is held.
_CASES = {
    "plain": (_SHAPE, _SHAPE, {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "scalar_b": (_SHAPE, 0.75, {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "value_a": ((1, 1, 1, 1), _SHAPE, {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "row_b": (_SHAPE, (1, 1, 1, 12 * 32), {}, ttnn.float32, None, "SrcS", lambda a, b: a + b),
    "tails": ((65 * 32, 32), (65 * 32, 32), {}, ttnn.float32, _height_shards_of_33_tiles, "SrcS", lambda a, b: a + b),
    "narrowing": (_SHAPE, _SHAPE, {}, ttnn.bfloat16, None, "SrcS", lambda a, b: a + b),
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
        "mixed",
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
    memory_config = memory() if memory else ttnn.DRAM_MEMORY_CONFIG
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
        # The packer narrows the sum; here the result is within one bfloat16 ULP of it.
        assert got.dtype == torch.bfloat16, f"the output is {got.dtype}"
        differ = _matches_none(got, [golden.to(torch.bfloat16)], 1)
    else:
        differ = _matches_none(got, [golden], 0)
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
    # Shards of 32 tiles on two clusters, which the four compute threads divide: no tail ring.
    memory_config = ttnn.create_sharded_memory_config(
        (32 * 32, 32),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    cfg = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    gen = torch.Generator().manual_seed(13)
    a = torch.rand((64 * 32, 32), generator=gen) * 8 - 4
    b = torch.rand((64 * 32, 32), generator=gen) * 8 - 4
    ta, tb = ttnn.from_torch(a, **cfg), ttnn.from_torch(b, **cfg)

    before = len(_kernels_logged())
    out = ttnn.experimental.quasar.add_(ta, tb)
    kernel_dir, source = _compute_kernel_since(before)

    assert "/kernels_qsr/compute/eltwise_binary_sfpu_dfb.cpp" in source, f"the op bound {source}"
    ran, _ = _route(kernel_dir)
    assert ran == "SrcS", f"the op ran on the {ran} route, the case expects SrcS"
    differ = _matches_none(ttnn.to_torch(out), [a + b], 0)
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from torch's result"
