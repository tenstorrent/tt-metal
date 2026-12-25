# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Shared helpers for the VAD-variant per-op test suite (``tests/vad_variant_ops/``).

Goal
----
Demonstrate that the ttnn ops a VAD/SSR-style autonomous-driving model runs — *with that
model's shapes* — work on Quasar. The model itself can't be run or landed here; it lives
on a fork. These tests import NO model code: each op's shapes / dtypes /
memory configs were reverse-engineered from a **tt-metal kernel cache** of one Blackhole run
of the model (``tt-metal-cache/3204133098312896700``).

How the shapes were recovered
-----------------------------
Each ``kernels/<name>/<hash>/`` cache entry holds the generated defines, CB data formats,
math fidelity, and the compiled ELF. The compile-time args survive in the ELF's DWARF
(``kernel_compile_time_args`` has a ``DW_AT_const_value``). The program factories
map those args back to per-core block sizes, page sizes, shard specs, and so on.
Runtime args are NOT cached, so:

  * shapes are **cache-determined** where a compile-time arg pins them (sharded tensors,
    conv/matmul blocking, page sizes, reduction extents) — marked ``[H]`` in docstrings;
  * shapes are **inferred** from the model architecture where only the op / dtype /
    memory config is pinned (interleaved eltwise ops) — marked ``[M]`` / ``[L]``.

Each test docstring cites the cache kernel(s) (``<kernel>/<hash prefix>``) its cases come from.

Model facts recovered from the cache
------------------------------------
ResNet-50 backbone on 6 camera images of 384x640 (run one image at a time), so the
stride-32 feature map is 12x20 = 240 keys at 1 level. The BEVFormer-style encoder has a
100x100 = 10000-query BEV grid, embed 256, 8 heads x 32 head_dim. Temporal self-attention
uses 4 sampling points over a 2-frame queue; spatial cross-attention uses 8 points.
The run used a **20-core (5x4) worker grid** — every work split and sharded tensor
accessor in the cache has 20 banks — so the "model-faithful" sharded cases shard over
``CoreRange((0,0),(4,3))``.

Fork vs main
------------
The fork predates some main changes (it still has ``eltwise/unary_ng``), so on main an op may
route to a different program factory than in the cache. These tests pin the *op call* (shapes,
dtypes, memory configs, compute config) rather than the kernel that main dispatches to.
The fork's custom ops (deformable attention, nonzero, getitem, setitem, reshard)
are not in main; they are covered with their closest stock-ttnn equivalents at the
recovered shapes.

Conventions (mirror tests/yolo_ops/):
  * use the ``ttnn_mesh_device`` fixture (from tests/conftest.py), parametrized ``indirect``,
  * compare against a torch reference with ``assert_pcc``; ``assert_lossless`` for
    value-preserving data movement,
  * parametrize with a ``shape`` / ``in_shape`` tuple or an ``hw`` int so conftest can tag
    emulator-sized cases; mark 20-core sharded cases ``blackhole_scale``.
"""

from __future__ import annotations

import os

import pytest  # noqa: F401  (re-exported convenience for op files)
import torch  # noqa: F401

import ttnn

# Generic tensor/assert helpers (arch-agnostic), shared with the other Quasar op suites.
from models.experimental.llama32_1b_quasar.tests.ops.op_utils import (  # noqa: F401
    assert_pcc,
    assert_shape_dtype,
    comp_pcc,
    from_tt,
    to_tt,
    torch_rand,
    with_default_mesh,
)
from models.experimental.ops.quasar.tests.yolo_ops.op_utils import (  # noqa: F401
    assert_lossless,
    nhwc_to_tt,
    with_mesh_l1small,
)

# =============================================================================
# Model constants (recovered from the kernel cache)
# =============================================================================

TILE = 32

# Camera images / backbone
NUM_CAMS = 6
IMG_H, IMG_W = 384, 640
FEAT_H, FEAT_W = IMG_H // 32, IMG_W // 32  # 12 x 20 stride-32 map
NUM_KEYS = FEAT_H * FEAT_W  # 240 keys per camera (1 FPN level)

# BEV encoder
BEV_H = BEV_W = 100
NUM_QUERY = BEV_H * BEV_W  # 10000
EMBED = 256
FFN = 512
NUM_HEADS = 8
HEAD_DIM = EMBED // NUM_HEADS  # 32
TSA_POINTS = 4  # temporal self-attention
SCA_POINTS = 8  # spatial cross-attention
BEV_QUEUE = 2  # temporal self-attention batch (prev + cur BEV)

# Per-camera-group padded hit counts the spatial cross-attention ran with
# (nonzero output padded to a multiple of 32): batch 1/1/2/2 -> 6 cameras.
SCA_QUERY_GROUPS = [(1, 3680), (1, 3072), (2, 1376), (2, 992)]

# Worker grid the model ran on (5 x 4 = 20 cores).
MODEL_GRID_X, MODEL_GRID_Y = 5, 4
MODEL_NUM_CORES = MODEL_GRID_X * MODEL_GRID_Y

# Emulator classification thresholds (heuristic; tune on the emulator).
EMU_MAX_HW = 48  # conv/pool input side that still fits the 2-node emulator
EMU_MAX_ELEMS = 48 * 48 * 256  # ~0.6M elements — fallback for shape-tuple params

# conv2d / max_pool2d allocate from the device L1-small region.
VAD_L1_SMALL_SIZE = 32768


def is_quasar() -> bool:
    return "quasar" in ttnn.get_arch_name()


def op(name: str, *, experimental: bool = False):
    """The ttnn op ``name``, using its Quasar port (``ttnn.experimental.quasar.<name>``) on Quasar.

    Mainline factories that still build legacy ``DataMovementKernel`` / ``ComputeKernel`` objects are
    rejected on Quasar. Elsewhere the mainline op (``ttnn.<name>``, or ``ttnn.experimental.<name>``
    for ``experimental=True``) is used.
    """
    if is_quasar():
        return getattr(ttnn.experimental.quasar, name)
    return getattr(ttnn.experimental if experimental else ttnn, name)


def xfail_no_quasar_port(op_name: str) -> None:
    """xfail on Quasar for an op whose mainline factory builds legacy kernels and has no port yet."""
    xfail_on_quasar(f"{op_name} has no Quasar port: its mainline factory builds legacy DataMovementKernels")


def xfail_on_quasar(reason: str) -> None:
    """Mark the running case xfail on Quasar for a known, tracked Quasar limitation."""
    if is_quasar():
        pytest.xfail(reason)


def xfail_if_l1_too_small(mesh_device, specs) -> None:
    """xfail when the interleaved L1 tensors ``specs`` (``ttnn.TensorSpec``) can't all fit in L1 at once.

    Each tensor's pages are spread over every L1 bank, so the check sums each tensor's share of one bank
    and compares it with the largest free block in a bank. Quasar variants differ in L1 per core (e.g.
    Trinity has 3 MB, Grendel 4 MB) and in core count, so a fixed test size can fit on one and not
    another (#70436).
    """
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    alignment = ttnn.get_l1_alignment(mesh_device)
    needed = sum(spec.compute_consumed_memory_bytes_per_bank(alignment, view.num_banks) for spec in specs)
    free = view.largest_contiguous_bytes_free_per_bank
    if needed > free:
        pytest.xfail(
            f"L1 tensors need {needed} B per bank but only {free} B is free "
            f"({view.num_banks} banks of {view.total_bytes_per_bank} B)"
        )


# =============================================================================
# bfloat8_b stand-ins (Quasar has no block-float formats)
# =============================================================================

# Quasar has no bfloat8_b (``is_supported_quasar`` in tt_backend_api_types.cpp), so a bfloat8_b
# case is rejected before the op runs. The same three env switches as the oft_ops / gpt_oss /
# panoptic_deeplab suites pick what bfloat8_b is run as instead (set at most one):
#
#   * ``TTNN_GRAPH_OPS_BF8_AS_BF16=1``   bfloat8_b -> bfloat16
#   * ``TTNN_GRAPH_OPS_BF8_AS_MXFP8R=1`` bfloat8_b -> MXFP8R (``ttnn.mxfp8_e5m2``, 5-bit exponent)
#   * ``TTNN_GRAPH_OPS_BF8_AS_MXFP8P=1`` bfloat8_b -> MXFP8P (``ttnn.mxfp8_e4m3``, 4-bit exponent)
#
# The switches apply on every architecture, so a stand-in can also be checked on Wormhole /
# Blackhole. Only the files that call ``bf8_dtype`` honour them. Other suites can import these
# helpers from here, so different suites always pick the same stand-in.


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "") not in ("", "0", "false", "False")


BF8_AS_BF16 = _env_flag("TTNN_GRAPH_OPS_BF8_AS_BF16")
BF8_AS_MXFP8R = _env_flag("TTNN_GRAPH_OPS_BF8_AS_MXFP8R")
BF8_AS_MXFP8P = _env_flag("TTNN_GRAPH_OPS_BF8_AS_MXFP8P")
if BF8_AS_BF16 + BF8_AS_MXFP8R + BF8_AS_MXFP8P > 1:
    raise ValueError(
        "set at most one of TTNN_GRAPH_OPS_BF8_AS_BF16, TTNN_GRAPH_OPS_BF8_AS_MXFP8R, TTNN_GRAPH_OPS_BF8_AS_MXFP8P"
    )

# ttnn dtype that bfloat8_b is replaced with, or None when no switch is set.
BF8_STAND_IN = (
    ttnn.bfloat16 if BF8_AS_BF16 else ttnn.mxfp8_e5m2 if BF8_AS_MXFP8R else ttnn.mxfp8_e4m3 if BF8_AS_MXFP8P else None
)

# Block-float dtypes: values share a per-block exponent, so results get a looser PCC floor.
BLOCK_FLOAT_DTYPES = (ttnn.bfloat8_b, ttnn.mxfp8_e5m2, ttnn.mxfp8_e4m3)


def bf8_dtype(name: str):
    """The ttnn dtype for ``DTYPES`` key ``name``, with bfloat8_b replaced by the switch's stand-in."""
    dtype = DTYPES[name]
    if dtype == ttnn.bfloat8_b and BF8_STAND_IN is not None:
        return BF8_STAND_IN
    return dtype


def xfail_bf8_on_quasar(*names: str) -> None:
    """xfail on Quasar when a bfloat8_b case runs with no ``TTNN_GRAPH_OPS_BF8_AS_*`` switch set."""
    if BF8_STAND_IN is None and "bfp8" in names:
        xfail_on_quasar(
            "Quasar has no bfloat8_b format; set TTNN_GRAPH_OPS_BF8_AS_BF16, "
            "TTNN_GRAPH_OPS_BF8_AS_MXFP8R or TTNN_GRAPH_OPS_BF8_AS_MXFP8P to run it as a stand-in"
        )


def is_mx_stand_in(name: str) -> bool:
    """True when ``DTYPES`` key ``name`` is bfloat8_b and the switch replaces it with an MX format."""
    return name == "bfp8" and BF8_STAND_IN in (ttnn.mxfp8_e5m2, ttnn.mxfp8_e4m3)


def xfail_bf16_mx_activation_on_quasar(a_dt: str, b_dt: str) -> None:
    """xfail on Quasar for a bf16 + bfloat8_b binary op with a fused activation when bfloat8_b runs as MX.

    Quasar binary_ng refuses a bf16 and an MX operand with an activation (#69692).
    """
    if sorted((a_dt, b_dt)) == ["bf16", "bfp8"] and is_mx_stand_in("bfp8"):
        xfail_on_quasar(
            "Quasar binary_ng refuses a bf16 + MX pair with a fused activation (#69692); "
            "run it with TTNN_GRAPH_OPS_BF8_AS_BF16"
        )


# =============================================================================
# uint32 stand-in (Quasar has no uint32 format)
# =============================================================================

# Quasar has no uint32 either (``is_supported_quasar``), so a uint32 tensor is rejected before the
# op runs. ``TTNN_GRAPH_OPS_UINT32_AS_INT32=1`` runs uint32 tensors as int32 instead. Results are
# the same as long as every value stays below 2^31; tests that use ``uint32_dtype`` keep them there.
# Like the bfloat8_b switches, it applies on every architecture, so the stand-in can also be
# checked on Wormhole / Blackhole.

UINT32_AS_INT32 = _env_flag("TTNN_GRAPH_OPS_UINT32_AS_INT32")


def uint32_dtype():
    """``ttnn.uint32``, or ``ttnn.int32`` when ``TTNN_GRAPH_OPS_UINT32_AS_INT32`` is set."""
    return ttnn.int32 if UINT32_AS_INT32 else ttnn.uint32


def xfail_uint32_on_quasar() -> None:
    """xfail on Quasar when a uint32 case runs without ``TTNN_GRAPH_OPS_UINT32_AS_INT32``."""
    if not UINT32_AS_INT32:
        xfail_on_quasar("Quasar has no uint32 format; set TTNN_GRAPH_OPS_UINT32_AS_INT32 to run it as int32")


# =============================================================================
# Memory-config helpers for the model's 20-core grid
# =============================================================================


def model_grid(mesh_device, grid_x=MODEL_GRID_X, grid_y=MODEL_GRID_Y) -> ttnn.CoreRangeSet:
    """A ``grid_x`` x ``grid_y`` sub-grid of the model's 5x4 worker grid; skip when the device can't provide it."""
    grid = mesh_device.compute_with_storage_grid_size()
    if grid.x < grid_x or grid.y < grid_y:
        pytest.skip(f"model-faithful shard needs a {grid_x}x{grid_y} grid; device has {grid.x}x{grid.y}")
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})


def hs20(mesh_device, shard_shape) -> ttnn.MemoryConfig:
    """HEIGHT_SHARDED, ROW_MAJOR orientation over the model's 20 cores with an explicit shard shape."""
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(model_grid(mesh_device), list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR),
    )


def bs_colmajor(mesh_device, shard_shape, grid_x=MODEL_GRID_X) -> ttnn.MemoryConfig:
    """BLOCK_SHARDED, COL_MAJOR orientation (height split over x, width over the 4 y-cores).

    ResNet layer3 tensors use the full 5x4 grid; layer4 tensors use 3x4 (240 rows / 96-row shards).
    """
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(model_grid(mesh_device, grid_x), list(shard_shape), ttnn.ShardOrientation.COL_MAJOR),
    )


def resolve_memcfg(spec, mesh_device):
    """Resolve a compact memory-config spec used in case tables.

    ``"dram"`` / ``"l1"`` -> interleaved; ``("hs", (h, w))`` -> ``hs20``;
    ``("bs", (h, w)[, grid_x])`` -> ``bs_colmajor``.
    Specs (not MemoryConfig objects) keep the parametrize tables device-free.
    """
    if spec == "dram":
        return ttnn.DRAM_MEMORY_CONFIG
    if spec == "l1":
        return ttnn.L1_MEMORY_CONFIG
    kind, shard, *rest = spec
    if kind == "hs":
        return hs20(mesh_device, shard)
    if kind == "bs":
        return bs_colmajor(mesh_device, shard, *rest)
    raise ValueError(f"unknown memory-config spec {spec!r}")


def is_sharded_spec(spec) -> bool:
    return isinstance(spec, tuple)


def to_tt_mem(torch_tensor, mesh_device, spec, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    """Upload to DRAM, then move to ``spec`` (interleaved or sharded).

    Going via DRAM avoids device tilize straight into L1/sharded buffers, and is how these
    tensors reach the op in the model anyway (produced by a previous op, not uploaded).
    """
    x = to_tt(torch_tensor, mesh_device, dtype=dtype, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if spec == "dram":
        return x
    return ttnn.to_memory_config(x, resolve_memcfg(spec, mesh_device))


DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "fp32": ttnn.float32}


# =============================================================================
# Binary-op runner shared by the eltwise test files
# =============================================================================


def run_binary(
    mesh,
    tt_op,
    torch_op,
    a_shape,
    b_shape,
    a_dt,
    b_dt,
    a_mem,
    b_mem,
    out_mem,
    *,
    relu=False,
    layout=ttnn.TILE_LAYOUT,
    b_transform=None,
    pcc=0.99,
):
    """Run ``tt_op(a, b)`` with the cached dtypes / memory configs and compare to ``torch_op``.

    ``a_mem`` / ``b_mem`` / ``out_mem`` are ``resolve_memcfg`` specs. ``relu`` fuses ReLU via
    ``activations`` (the ResNet residual adds ran with ``PACK_RELU``). ``b_transform`` maps the
    random torch ``b`` into the op's valid domain (e.g. nonzero divisors). A ``"bfp8"`` operand
    runs as the ``TTNN_GRAPH_OPS_BF8_AS_*`` stand-in when one is set (see ``bf8_dtype``).
    """
    # The output takes the broadcast shape and the first input's dtype.
    out_shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
    l1_specs = [
        ttnn.TensorSpec(ttnn.Shape(list(shape)), bf8_dtype(dt), layout, buffer_type=ttnn.BufferType.L1)
        for shape, dt, mem in ((a_shape, a_dt, a_mem), (b_shape, b_dt, b_mem), (out_shape, a_dt, out_mem))
        if mem == "l1"
    ]
    xfail_if_l1_too_small(mesh, l1_specs)

    a_torch = torch_rand(a_shape)
    b_torch = torch_rand(b_shape)
    if b_transform is not None:
        b_torch = b_transform(b_torch)
    a = to_tt_mem(a_torch, mesh, a_mem, dtype=bf8_dtype(a_dt), layout=layout)
    b = to_tt_mem(b_torch, mesh, b_mem, dtype=bf8_dtype(b_dt), layout=layout)

    kwargs = {"memory_config": resolve_memcfg(out_mem, mesh)}
    if relu:
        kwargs["activations"] = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
    out = tt_op(a, b, **kwargs)

    # Reference on the values the device actually saw (bfp8 quantization included).
    a_seen = from_tt(a, mesh).reshape(-1)[: a_torch.numel()].reshape(a_shape)
    b_seen = from_tt(b, mesh).reshape(-1)[: b_torch.numel()].reshape(b_shape)
    ref = torch_op(a_seen, b_seen)
    if relu:
        ref = torch.relu(ref)
    assert_pcc(ref, out, pcc=pcc, mesh_device=mesh)


def seen(tt_tensor, like: torch.Tensor, mesh_device=None) -> torch.Tensor:
    """Host copy of ``tt_tensor``'s logical data, shaped like ``like``.

    Use as the reference for value-preserving ops on bfloat8_b inputs: the op must preserve
    the *quantized* values the device holds, not the original float values.
    """
    host = from_tt(tt_tensor, mesh_device)
    return host.reshape(-1)[: like.numel()].reshape(like.shape)
