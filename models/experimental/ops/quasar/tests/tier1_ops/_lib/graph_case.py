# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Runtime for the generated tier-1 per-op suite (``tests/tier1_ops/``).

Every ``single_device/test_<op>.py`` / ``multi_device/test_<op>.py`` is **generated** by
``_inventory/tools/gen_tests.py`` from ``_inventory/merged.json`` (static analysis of the tier-1 model
tests, deduplicated and shrunk per program factory; see ``../README.md``). A generated file holds data
only: ``_OP`` (the op name the model calls) and ``CASES`` (one dict per distinct kernel key, in the
record format of ``_inventory/SCHEMA.md`` plus ``id`` / ``kernel_key`` / ``covers``). All
interpretation lives here, so a fix is made once and every generated test picks it up without
regeneration.

This module is a fork of ``panoptic_deeplab_ops/graph_case.py`` (the newest graph-capture runtime) with
the extras of ``gpt_oss_ops`` / ``qwen3_vl_ops`` merged in, adapted to the static-analysis record format.

What ``run_case(op_name, case, mesh_device)`` does
--------------------------------------------------
1. resolves the callable (``resolve_op``): on Quasar the ``ttnn.experimental.quasar`` copy of the op
   whenever one exists (``QUASAR_COPY``, user decision), else the mainline op; operators such as
   ``ttnn.Tensor.__getitem__`` through ``SPECIAL_OPS``;
2. skips ONLY when the case needs more device than is open (``_capacity_skip``): a shard grid,
   program-config grid, ``sub_core_grids`` or per-op core count beyond the device grid, an L1 buffer
   whose per-bank share exceeds the bank, or (in the fixture) a mesh the system does not have. There
   are deliberately NO skips / xfails for unported or unsupported ops: such a case runs and fails
   until the op is fixed, so op owners never edit tests;
3. materializes every input: random data of the recorded per-device shape / dtype / layout / memory
   config (index-like tensors get semantic values, ``INDEX_VALUES``); on a multi-device case every float
   tensor gets a distinct random shard per device (``ShardTensor2dMesh`` placements on a concatenated
   global tensor), everything else is replicated; runtime objects the record names by placeholder
   (global semaphores, sub-device ids, the mesh device, topologies, ...) are created here
   (``_resolve_placeholder``); REQUIRED CCL arguments the record omits (semaphores the model passes via
   its ccl_manager, the mesh device) are created (``REQUIRED_ARGS``); ``dram_prefetcher`` gets its
   global circular buffer and sub-devices (``_run_dram_prefetcher``);
4. calls the op and checks every returned tensor against the recorded output spec (shape, dtype,
   layout, memory layout, buffer type) or, where the record has none, what the call itself implies
   (``_derived_spec``), plus finiteness, per device;
5. compares against a torch golden where one is unambiguous (``GOLDEN``; per device for the CCLs),
   bit-exact for ops that only move data (``LOSSLESS``), else PCC with the floor from ``golden_pcc``;
   ops whose result is only observable through their side effects get a ``POSTCONDITION``.

Golden coverage
---------------
=====================================  ==========================================================
torch golden (PCC or bit-exact)        unary / binary / ternary eltwise (abs .. where, incl. fused
                                       activations), comparisons / logical, reductions (sum, mean,
                                       max, min, cumsum, fast_reduce_nc), argmax / topk (checked by
                                       consistency: the returned index holds the reference max),
                                       softmax, rms_norm, layer_norm, group_norm, matmul / linear /
                                       minimal_matmul / minimal_matmul_split (bias, fused activation),
                                       conv1d / conv2d / max_pool2d / avg_pool2d / upsample, embedding,
                                       data movement (concat, slice, getitem, permute, transpose,
                                       reshape / view / squeeze / unsqueeze, repeat, repeat_interleave,
                                       expand, split, chunk, pad, gather, scatter, scatter_add, fill,
                                       full*, zeros*, ones, arange, typecast, tilize / untilize /
                                       to_layout / to_memory_config / reshard / clone / copy ...),
                                       head ops (nlp_create_qkv_heads[_decode], nlp_concat_heads
                                       [_decode], concatenate_heads, split_query_key_value_and_split
                                       _heads), rotary_embedding / _llama / _hf (prefill), SDPA
                                       prefill (scaled_dot_product_attention, no mask), plus_one,
                                       fill_cache, mesh_partition and the CCLs all_gather /
                                       all_gather_async[_reversed] / high_bw_all_gather (concat over the
                                       cluster group), reduce_scatter* (sum, then this device's chunk),
                                       all_reduce* (sum)
POSTCONDITION (side effect checked)    paged_update_cache, paged_fill_cache, paged_fused_update_cache
                                       (the written value lands where the page table says), copy,
                                       dram_prefetcher (weights intact)
shape / dtype / placement / finite     everything else: the fused / model-specific ops (dit_*, kda.*,
only                                   deepseek_prefill.*, moe*, sampling, sparse / ring / joint /
                                       chunked / MLA / decode SDPA, indexer_score_*, gated delta rule,
                                       conv3d, fold, halo / neighbor_pad, the fused matmul+CCL ops,
                                       all_gather_concat, all_to_all*, sparse_matmul, rms_norm_pre/post
                                       _all_gather, rotary _fused_qk / _indexed, rgb_to_yuv, sampling,
                                       manual_seed, the prepare_* ops ...), where
                                       a reference would have to re-implement the op's routing / layout
                                       semantics and a subtly wrong reference is worse than none.
=====================================  ==========================================================

Environment knobs
-----------------
``TIER1_OPS_NO_GOLDEN=1``       structural checks only (also ``TTNN_GRAPH_OPS_NO_GOLDEN``).
``TIER1_OPS_QUASAR_COPY=auto|1|0``  route to the ``ttnn.experimental.quasar`` copies on Quasar only
                                (auto, default), always, or never.
``TIER1_OPS_STRICT_PLACEMENT=1``  also compare the output shard grid / shape / orientation (outs are
                                statically inferred, so by default only memory layout + buffer type).
``TIER1_OPS_STRICT_SHAPES=1``   fail (instead of warn) when an op with no golden returns a shape that
                                differs from the recorded (statically inferred) output shape.
``TIER1_OPS_FIT_GRIDS=1``       fit a 2D-mcast matmul grid larger than the device to it instead of
                                skipping (the qwen3_vl adaptation; changes the kernel key).
``TIER1_OPS_L1_SMALL_SIZE``     L1_SMALL the mesh is opened with (default 4 KiB, conv/pool need it).

PCC floors (``_golden_pcc``)
----------------------------
0.999 by default; 0.99 for ops that reduce or approximate (matmul family, conv, norms, softmax,
transcendental SFPU ops, SDPA, rotary, reductions), 0.98 for a reduction deeper than 4096.
**MXFP8_E4M3**: any case with an ``MXFP8_E4M3`` tensor, dtype argument or output gets a 0.99 floor.
E4M3 keeps 3 mantissa bits per element under a shared power-of-two scale per 32 elements, so one
quantization adds ~2^-3/sqrt(12) = 3.6% RMS relative noise (PCC ~0.9993 for gaussian data); a case
quantizes up to three times (inputs, output, an MX dtype argument), which lands near 0.998, and the
remaining margin absorbs the shared-scale flush of small elements. A layout / indexing / reduction bug
scores far below 0.9, so 0.99 still discriminates.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import re
import warnings
from typing import Any

import pytest
import torch

import ttnn
from models.experimental.ops.quasar.tests.tier1_ops._lib import op_utils as U
from models.experimental.ops.quasar.tests.tier1_ops._lib import known_failures


def _env_flag(*names):
    return any(os.environ.get(n, "") not in ("", "0", "false", "False") for n in names)


NO_GOLDEN = _env_flag("TIER1_OPS_NO_GOLDEN", "TTNN_GRAPH_OPS_NO_GOLDEN")
STRICT_PLACEMENT = _env_flag("TIER1_OPS_STRICT_PLACEMENT")
STRICT_SHAPES = _env_flag("TIER1_OPS_STRICT_SHAPES")
FIT_GRIDS = _env_flag("TIER1_OPS_FIT_GRIDS")


def _capacity_skip(why):
    """The case needs more device (cores, DRAM banks, L1, devices) than is open: the only allowed skip."""
    pytest.skip(f"device capacity: {why}")


# =============================================================================
# Enum tables (record string -> ttnn object)
# =============================================================================

DTYPE = {
    "BFLOAT16": ttnn.bfloat16,
    "FLOAT32": ttnn.float32,
    "UINT32": ttnn.int32,
    "INT32": ttnn.int32,
    "UINT16": ttnn.int32,
    "UINT8": ttnn.uint8,
    # MX: per-element E4M3 under a shared E8M0 scale per 32 elements (``LLK MxFp8P``). TILE only:
    # ``ttnn.from_torch`` packs it on the host (tt_metal/impl/tensor/mx_host_packing.hpp,
    # pack_as_mxfp8_e4m3_tiles) and ``ttnn.to_torch`` unpacks to float32 (ttnn/core.py).
    "MXFP8_E4M3": ttnn.mxfp8_e4m3,
}
# The inventory never emits block-float any more (merge.py rewrites leftovers to BFLOAT16); keep the
# names resolvable for hand-written cases, on builds that still have them.
for _name, _attr in (("BFLOAT8_B", "bfloat8_b"), ("BFLOAT4_B", "bfloat4_b")):
    if hasattr(ttnn, _attr):
        DTYPE[_name] = getattr(ttnn, _attr)

_MX_DTYPES = frozenset({"MXFP8_E4M3"})
_INT_DTYPES = frozenset({"UINT32", "INT32", "UINT16", "UINT8"})

LAYOUT = {"TILE": ttnn.TILE_LAYOUT, "ROW_MAJOR": ttnn.ROW_MAJOR_LAYOUT}

MEM_LAYOUT = {
    "INTERLEAVED": ttnn.TensorMemoryLayout.INTERLEAVED,
    "HEIGHT_SHARDED": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "WIDTH_SHARDED": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "BLOCK_SHARDED": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}

BUFFER_TYPE = {
    "L1": ttnn.BufferType.L1,
    "DRAM": ttnn.BufferType.DRAM,
    "L1_SMALL": ttnn.BufferType.L1_SMALL,
    "TRACE": ttnn.BufferType.TRACE,
}

ORIENTATION = {"ROW_MAJOR": ttnn.ShardOrientation.ROW_MAJOR, "COL_MAJOR": ttnn.ShardOrientation.COL_MAJOR}


# =============================================================================
# Op resolution: mainline op, or its ttnn.experimental.quasar copy on Quasar
# =============================================================================


@functools.lru_cache(maxsize=None)  # called once per case at collection; the arch can't change in a process
def is_quasar() -> bool:
    try:
        return "quasar" in ttnn.get_arch_name()
    except Exception:
        return False


# User decision: on Quasar, call the ``ttnn.experimental.quasar`` copy of an op whenever one exists.
# Every path below was read from ``ttnn/cpp/ttnn/operations/experimental/quasar/quasar_nanobind.cpp``
# and the bind_* functions it calls: a ``ttnn::bind_function<"name", "ttnn.experimental.quasar[.sub].">``
# registers the op at exactly that python path (``ttnn/ttnn/__init__.py`` auto_register_ttnn_cpp_operations
# uses ``python_fully_qualified_name``), so ``transformer.*`` (transformer_nanobind.cpp), ``kda.*``
# (kda_nanobind.cpp) and ``deepseek_prefill.*`` (each *_nanobind.cpp prefix) live in nested modules. No
# python-level registration under ttnn/ttnn/*.py adds or renames a quasar op. Entries cover every op
# of the tier-1 inventory (``_inventory/merged.json``) that has a copy, plus the rest of the copies so a
# new case of them is routed without editing this table.
_Q = "ttnn.experimental.quasar."
QUASAR_COPY = {
    # data movement (bind_pad, bind_tilize, ..., detail::bind_* in quasar_nanobind.cpp)
    "ttnn.pad": _Q + "pad",
    "ttnn.tilize": _Q + "tilize",
    "ttnn.move": _Q + "move",
    "ttnn.untilize_with_unpadding": _Q + "untilize_with_unpadding",
    "ttnn.slice": _Q + "slice",
    "ttnn.transpose": _Q + "transpose",
    "ttnn.reshard": _Q + "reshard",
    "ttnn.fold": _Q + "fold",
    "ttnn.to_memory_config": _Q + "to_memory_config",
    "ttnn.reshape": _Q + "reshape",
    "ttnn.untilize": _Q + "untilize",
    "ttnn.tilize_with_val_padding": _Q + "tilize_with_val_padding",
    "ttnn.tilize_with_zero_padding": _Q + "tilize_with_zero_padding",
    "ttnn.to_layout": _Q + "to_layout",
    "ttnn.reallocate": _Q + "reallocate",
    "ttnn.to_device": _Q + "to_device",
    "ttnn.padded_slice": _Q + "padded_slice",
    "ttnn.experimental.padded_slice": _Q + "padded_slice",
    "ttnn.experimental.slice_write": _Q + "slice_write",
    "ttnn.sharded_to_interleaved": _Q + "sharded_to_interleaved",
    "ttnn.interleaved_to_sharded": _Q + "interleaved_to_sharded",
    "ttnn.std": _Q + "std",
    "ttnn.var": _Q + "var",
    # normalization (bind_softmax, bind_batch_norm)
    "ttnn.softmax": _Q + "softmax",
    "ttnn.batch_norm": _Q + "batch_norm",
    # conv / pool (bind_conv2d, pool::quasar::py_module, conv1d, conv_transpose2d, grid_sample, rotate, upsample)
    "ttnn.conv2d": _Q + "conv2d",
    "ttnn.conv1d": _Q + "conv1d",
    "ttnn.conv_transpose2d": _Q + "conv_transpose2d",
    "ttnn.max_pool2d": _Q + "max_pool2d",
    "ttnn.avg_pool2d": _Q + "avg_pool2d",
    "ttnn.adaptive_avg_pool2d": _Q + "adaptive_avg_pool2d",
    "ttnn.adaptive_max_pool2d": _Q + "adaptive_max_pool2d",
    "ttnn.grid_sample": _Q + "grid_sample",
    "ttnn.rotate": _Q + "rotate",
    "ttnn.upsample": _Q + "upsample",
    "ttnn.experimental.convert_to_chw": _Q + "convert_to_chw",
    "ttnn.experimental.convert_to_hwc": _Q + "convert_to_hwc",
    "ttnn.experimental.conv3d": _Q + "conv3d",
    "ttnn.experimental.prepare_conv3d_weights": _Q + "prepare_conv3d_weights",
    # matmul (matmul::py_module: matmul, linear, matmul_batched_weights, addmm; NOT sparse_matmul)
    "ttnn.matmul": _Q + "matmul",
    "ttnn.linear": _Q + "linear",
    "ttnn.matmul_batched_weights": _Q + "matmul_batched_weights",
    "ttnn.addmm": _Q + "addmm",
    # binary front-end (binary::py_module, binary_nanobind.cpp:1662-2366)
    **{
        f"ttnn.{name}": _Q + name
        for name in (
            "add",
            "add_",
            "subtract",
            "subtract_",
            "multiply",
            "multiply_",
            "divide",
            "divide_",
            "div",
            "eq",
            "ne",
            "lt",
            "le",
            "gt",
            "ge",
            "eq_",
            "ne_",
            "lt_",
            "le_",
            "gt_",
            "ge_",
            "logical_and",
            "logical_or",
            "logical_xor",
            "logical_and_",
            "logical_or_",
            "logical_xor_",
            "ldexp",
            "ldexp_",
            "logaddexp",
            "logaddexp_",
            "logaddexp2",
            "logaddexp2_",
            "squared_difference",
            "squared_difference_",
            "bias_gelu",
            "bias_gelu_",
            "xlogy",
            "rsub",
            "rsub_",
            "bitwise_and",
            "bitwise_or",
            "bitwise_xor",
            "bitwise_left_shift",
            "bitwise_right_shift",
            "logical_left_shift",
            "logical_right_shift",
            "hypot",
            "nextafter",
            "minimum",
            "maximum",
            "atan2",
            "gcd",
            "lcm",
            "addalpha",
            "subalpha",
            "isclose",
            "div_no_nan",
            "floor_div",
            "prelu",
            "outer",
            "polyval",
            "fmod",
            "remainder",
            "pow",
            "where",
        )
    },
    # transformer (nested ttnn.experimental.quasar.transformer: sdpa_decode_nanobind.cpp, sdpa_nanobind.cpp)
    **{
        f"ttnn.transformer.{name}": _Q + "transformer." + name
        for name in (
            "scaled_dot_product_attention",
            "chunked_scaled_dot_product_attention",
            "joint_scaled_dot_product_attention",
            "flash_mla_prefill",
            "chunked_flash_mla_prefill",
            "scaled_dot_product_attention_decode",
            "paged_scaled_dot_product_attention_decode",
            "flash_multi_latent_attention_decode",
            "paged_flash_multi_latent_attention_decode",
        )
    },
    # experimental ops bound flat on the quasar module
    "ttnn.experimental.high_bw_all_gather": _Q + "high_bw_all_gather",
    "ttnn.experimental.ring_attention_all_gather_async": _Q + "ring_attention_all_gather_async",
    "ttnn.experimental.topk_large_indices": _Q + "topk_large_indices",
    "ttnn.experimental.indexer_score_dsa": _Q + "indexer_score_dsa",
    "ttnn.experimental.indexer_score_msa": _Q + "indexer_score_msa",
    "ttnn.experimental.ring_indexer_score_dsa": _Q + "ring_indexer_score_dsa",
    # kda (nested ttnn.experimental.quasar.kda, kda_nanobind.cpp)
    **{
        f"ttnn.experimental.kda.{name}": _Q + "kda." + name
        for name in (
            "affine_exclusive_scan",
            "chain_affine_transforms",
            "qkv_causal_conv1d_silu",
            "qkv_causal_conv1d_silu_with_carry",
            "recurrent_chunk_scan",
            "summarize_chunk_recurrence",
            "prepare_chunk_recurrence",
            "sigmoid_gated_rms_norm",
        )
    },
    # deepseek_prefill (each bind_function prefix "ttnn.experimental.quasar.deepseek_prefill.")
    **{
        f"ttnn.experimental.deepseek_prefill.{name}": _Q + "deepseek_prefill." + name
        for name in (
            "masked_bincount",
            "offset_cumsum",
            "outbound_socket_service_sync",
            "inbound_socket_service_sync",
            "mhc_split_sinkhorn",
            "post_combine_reduce",
            "moe_grouped_topk",
            "moe_hash_gate",
            "attn_res_block_mix",
            "attn_res_block_stats",
            "attn_res_gather_softmax",
            "pack_scaled_fp8_kv_cache",
            "per_token_cast_to_fp8",
            "per_token_cast_back",
            "compressor_state_exchange",
            "csa_compressor",
            "dispatch",
            "combine",
            "unified_routed_expert_moe",
            "moe_fused_swiglu",
            "extract",
            "insert",
            "update_padded_kv_cache",
            "zero_padded_kv_cache",
            "rotary_embedding_indexed",
        )
    },
}

# Program-config classes the quasar copies bind as their OWN C++ types (a mainline instance is rejected).
# Looked up on the nanobind module the copy was bound into (classes are not auto-registered under
# ttnn.experimental): matmul configs (quasar/matmul/matmul_nanobind.cpp:55-649), Conv3dConfig
# (quasar/conv3d/conv3d_nanobind.cpp:96), IndexerScoreProgramConfig (quasar/indexer_score_nanobind.cpp:16),
# QkvCausalConv1dSiluProgramConfig (quasar/kda/qkv_causal_conv1d_silu_nanobind.cpp:9, kda submodule).
# SDPAProgramConfig / PagedCacheGeometryOverride / Conv2dConfig / Op2DSliceConfig are shared with mainline.
_QUASAR_OWN_CONFIG_CLASSES = {
    "MatmulMultiCoreReuseProgramConfig": "",
    "MatmulMultiCoreReuseMultiCastProgramConfig": "",
    "MatmulMultiCoreReuseMultiCast1DProgramConfig": "",
    "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig": "",
    "MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig": "",
    "Conv3dConfig": "",
    "IndexerScoreProgramConfig": "",
    "QkvCausalConv1dSiluProgramConfig": "kda",
}

# Fields the mainline class has but the quasar copy does not, with the mainline default: a recorded
# default is dropped, any other value is passed and lets the ctor reject it (no skip).
QUASAR_CONFIG_DROPPED_FIELDS = {"MatmulMultiCoreReuseMultiCast1DProgramConfig": {"stream_in1": False}}


def quasar_copies_enabled() -> bool:
    v = os.environ.get("TIER1_OPS_QUASAR_COPY", os.environ.get("TTNN_GRAPH_OPS_QUASAR_FORKS", "auto")).lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return is_quasar()


def _resolve_path(path):
    obj = ttnn
    for part in path.split(".")[1:]:
        obj = getattr(obj, part)
    return obj


def _getitem(tensor, key):
    return tensor[key]


# Ops that are not module attributes (operators); the record normalizes t[...] to ttnn.Tensor.__getitem__.
SPECIAL_OPS = {"ttnn.Tensor.__getitem__": _getitem}


def resolve_op(op_name):
    """(callable, quasar path or None). Quasar routing first (QUASAR_COPY), then operators, then ttnn.<path>."""
    if op_name in QUASAR_COPY and quasar_copies_enabled():
        return _resolve_path(QUASAR_COPY[op_name]), QUASAR_COPY[op_name]
    if op_name in SPECIAL_OPS:
        return SPECIAL_OPS[op_name], None
    return _resolve_path(op_name), None


def _quasar_config_class(kind):
    sub = _QUASAR_OWN_CONFIG_CLASSES.get(kind)
    if sub is None:
        return None
    mod = ttnn._ttnn.operations.experimental.quasar
    if sub:
        mod = getattr(mod, sub)
    return getattr(mod, kind, None)


# =============================================================================
# Device geometry and capacity checks (the only allowed skips)
# =============================================================================


def _grid(mesh_device):
    g = mesh_device.compute_with_storage_grid_size()
    return g.x, g.y


def _num_cores(ranges):
    return sum((x1 - x0 + 1) * (y1 - y0 + 1) for x0, y0, x1, y1 in ranges)


def _check_ranges_fit(ranges, mesh_device, what):
    gx, gy = _grid(mesh_device)
    max_x = max(r[2] for r in ranges)
    max_y = max(r[3] for r in ranges)
    if max_x >= gx or max_y >= gy:
        _capacity_skip(f"{what} needs cores up to ({max_x},{max_y}); device compute grid is {gx}x{gy}")


def _check_grid_fits(xy, mesh_device, what):
    gx, gy = _grid(mesh_device)
    x, y = int(xy[0]), int(xy[1])
    if x > gx or y > gy:
        _capacity_skip(f"{what} is {x}x{y}; device compute grid is {gx}x{gy}")


def _check_core_count(n, mesh_device, what):
    gx, gy = _grid(mesh_device)
    if n > gx * gy:
        _capacity_skip(f"{what} needs {n} cores; device has {gx * gy}")


def _dram_banks(mesh_device):
    fn = getattr(mesh_device, "dram_grid_size", None)
    if callable(fn):
        g = fn()
        return g.x, g.y
    return None


def _range_set(ranges):
    return ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for (x0, y0, x1, y1) in ranges}
    )


def _full_grid_ranges(mesh_device):
    gx, gy = _grid(mesh_device)
    return [[0, 0, gx - 1, gy - 1]]


def _first_n_cores(n, mesh_device, orientation="ROW_MAJOR"):
    """n cores row-major (or column-major) from (0,0), as [x0,y0,x1,y1] ranges."""
    gx, gy = _grid(mesh_device)
    _check_core_count(n, mesh_device, "the recorded shard core count")
    ranges = []
    if orientation == "COL_MAJOR":
        full, rest = divmod(n, gy)
        if full:
            ranges.append([0, 0, full - 1, gy - 1])
        if rest:
            ranges.append([full, 0, full, rest - 1])
    else:
        full, rest = divmod(n, gx)
        if full:
            ranges.append([0, 0, gx - 1, full - 1])
        if rest:
            ranges.append([0, full, rest - 1, full])
    return ranges


# Ops that put one unit of work on each of a fixed number of cores derived from the call (from qwen3_vl).
# nlp_concat_heads_decode width-shards its output one head per core and FATALs on a smaller grid.
_REQUIRED_CORES = {
    "ttnn.experimental.nlp_concat_heads_decode": lambda case: _lit(case, "num_heads"),
}

_L1_NEVER_FITS = re.compile(r"each bank needs to store (\d+) B, but bank size is (\d+) B")
_L1_NEVER_FITS_HYBRID = re.compile(r"\bL1 across \d+ banks \((\d+) B per bank\), bank size is (\d+) B")


# An op that places one worker per DRAM bank (get_optimal_dram_bank_to_logical_worker_assignment) and needs more banks
# than the part has (topk_router_gpt_program_factory.cpp: "requires at least N DRAM-aligned cores, got M").
_DRAM_WORKERS_SHORT = re.compile(r"requires at least (\d+) DRAM-aligned cores, got (\d+)")


def _l1_never_fits(msg):
    """(needed, bank) when an L1 OOM can never succeed on this part (from gpt_oss), else None."""
    m = _L1_NEVER_FITS.search(msg) if "L1 buffer across " in msg else None
    if m is None:
        m = _L1_NEVER_FITS_HYBRID.search(msg)
    if "Out of Memory" in msg and m is not None and int(m.group(1)) > int(m.group(2)):
        return int(m.group(1)), int(m.group(2))
    return None


# =============================================================================
# Memory configs
# =============================================================================


def _shard_ranges(spec, mesh_device):
    """The recorded shard grid as [x0,y0,x1,y1] ranges; {"cores": n} means n cores from (0,0)."""
    shard = spec["shard"]
    if shard.get("grid") is not None:
        return [list(r) for r in shard["grid"]]
    if shard.get("cores") is not None:
        return _first_n_cores(int(shard["cores"]), mesh_device, shard.get("orientation", "ROW_MAJOR"))
    raise AssertionError(f"shard spec without grid or core count: {shard}")


def _check_shard_fits(spec, mesh_device):
    """Skip (capacity) when the shard grid names cores / DRAM banks this device does not have."""
    ranges = _shard_ranges(spec, mesh_device)
    if spec["buffer"] == "DRAM":
        banks = _dram_banks(mesh_device)
        if banks is not None:
            max_x = max(r[2] for r in ranges)
            max_y = max(r[3] for r in ranges)
            if max_x >= banks[0] or max_y >= banks[1]:
                _capacity_skip(f"DRAM shard grid needs banks up to ({max_x},{max_y}); device DRAM grid is {banks}")
    else:
        _check_ranges_fit(ranges, mesh_device, "L1 shard grid")
    return ranges


def _derived_shard(spec_tensor, mem, mesh_device):
    """A shard spec for an input whose record names a sharded layout but no shard (or a placeholder).

    HEIGHT_SHARDED: one shard of [rows-per-unit, W] per leading unit when the units fit the grid (the
    decode heads layout ``nlp_create_qkv_heads_decode`` produces: one user per core), else one core.
    WIDTH / BLOCK: one core holding the whole tensor.
    """
    shape = list(spec_tensor["shape"])
    tile = spec_tensor["layout"] == "TILE"
    width = shape[-1] if shape else 1
    rows = math.prod(shape[:-1]) if len(shape) > 1 else 1
    if tile:
        width = -(-width // 32) * 32
    if mem["layout"] == "HEIGHT_SHARDED" and len(shape) >= 2:
        units = math.prod(shape[:-2]) if len(shape) > 2 else 1
        h = shape[-2]
        h = -(-h // 32) * 32 if tile else h
        gx, gy = _grid(mesh_device)
        if 1 < units <= gx * gy:
            return _first_n_cores(units, mesh_device), [h, width]
        return [[0, 0, 0, 0]], [units * h, width]
    if tile:  # every [.., H, W] face stack is padded to whole tiles in H
        rows = 32 if len(shape) < 2 else math.prod(shape[:-2]) * (-(-shape[-2] // 32) * 32)
    return [[0, 0, 0, 0]], [rows, width]


def build_memory_config(mem, mesh_device, tensor_spec=None):
    """Rebuild a recorded memory spec. ``tensor_spec`` is the tensor it belongs to (for derived shards)."""
    if mem is None:
        return None
    layout, buffer = mem.get("layout"), mem.get("buffer")
    if buffer in (None, "HOST"):
        return None
    shard = mem.get("shard")
    if layout == "ND_SHARDED":
        ranges = _check_shard_fits(mem, mesh_device)
        nd = ttnn.NdShardSpec(
            ttnn.Shape(list(shard["shape"])), _range_set(ranges), ORIENTATION[shard.get("orientation", "ROW_MAJOR")]
        )
        return ttnn.MemoryConfig(BUFFER_TYPE[buffer], nd)
    if layout == "INTERLEAVED" or layout is None:
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, BUFFER_TYPE[buffer])
    if (
        isinstance(shard, dict)
        and (shard.get("grid") is not None or shard.get("cores") is not None)
        and shard.get("shape")
    ):
        ranges = _check_shard_fits(mem, mesh_device)
        shard_spec = ttnn.ShardSpec(
            _range_set(ranges), list(shard["shape"]), ORIENTATION[shard.get("orientation", "ROW_MAJOR")]
        )
        return ttnn.MemoryConfig(MEM_LAYOUT[layout], BUFFER_TYPE[buffer], shard_spec)
    if tensor_spec is not None:
        ranges, shape = _derived_shard(tensor_spec, mem, mesh_device)
        shard_spec = ttnn.ShardSpec(_range_set(ranges), shape, ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(MEM_LAYOUT[layout], BUFFER_TYPE[buffer], shard_spec)
    # An output memory config may name the sharded layout alone; the op derives the shard.
    return ttnn.MemoryConfig(MEM_LAYOUT[layout], BUFFER_TYPE[buffer])


# =============================================================================
# Activations (record strings -> ttnn.UnaryWithParam / torch reference)
# =============================================================================

_ACT_RE = re.compile(r"^\s*([A-Za-z_0-9]+)\s*(?:\((.*)\))?\s*$")


def _number(text):
    """'1.702', '-1e30', '1/1.702' -> float."""
    text = str(text).strip()
    if "/" in text:
        num, den = text.split("/", 1)
        return float(num) / float(den)
    return float(text)


def parse_activation(entry):
    """'silu' | 'CLAMP_TSS(-7.0,7.0)' | ['GELU', False] -> (UPPER_NAME, [float params])."""
    if isinstance(entry, (list, tuple)):
        name, params = str(entry[0]), [float(p) for p in entry[1:] if p is not None]
        return name.upper(), params
    if isinstance(entry, dict):  # {"op": "RELU", "params": [...]} (graph-capture form)
        return str(entry["op"]).upper(), [float(p) for p in entry.get("params", [])]
    m = _ACT_RE.match(str(entry))
    if m is None:
        raise AssertionError(f"unparseable activation {entry!r}")
    params = [_number(p) for p in m.group(2).split(",")] if m.group(2) else []
    return m.group(1).upper(), params


def unary_with_param(entry):
    name, params = parse_activation(entry)
    op_type = getattr(ttnn.UnaryOpType, name)  # AttributeError = the record names an op this build lacks
    return ttnn.UnaryWithParam(op_type, *params) if params else ttnn.UnaryWithParam(op_type)


def _torch_activation(name, params):
    """Torch reference of a fused activation, or None when not modelled."""
    f = torch.nn.functional
    if name == "RELU":
        return torch.relu
    if name == "SILU":
        return f.silu
    if name == "SIGMOID":
        return torch.sigmoid
    if name == "EXP":
        return torch.exp
    if name == "TANH":
        return torch.tanh
    if name == "GELU":
        approx = bool(params and params[0])
        return functools.partial(f.gelu, approximate="tanh" if approx else "none")
    if name == "GELU_TANH":
        return functools.partial(f.gelu, approximate="tanh")
    if name == "SOFTPLUS":
        beta, threshold = (params + [1.0, 20.0])[:2]
        return functools.partial(f.softplus, beta=beta, threshold=threshold)
    if name in ("CLAMP_TSS", "CLAMP"):
        lo, hi = (params + [None, None])[:2]
        return lambda x: torch.clamp(x, min=lo, max=hi)
    if name == "ADD_UNARY_SFPU" and params:
        return lambda x: x + params[0]
    if name == "MUL_UNARY_SFPU" and params:
        return lambda x: x * params[0]
    if name == "SUB_UNARY_SFPU" and params:
        return lambda x: x - params[0]
    return None


def apply_activations(x, entries):
    """Apply recorded activations in order; None when one is not modelled."""
    for entry in entries or ():
        fn = _torch_activation(*parse_activation(entry))
        if fn is None:
            return None
        x = fn(x)
    return x


# =============================================================================
# Placeholder literals -> runtime objects
# =============================================================================
#
# Static analysis records runtime objects it cannot encode as a literal string naming them
# ("mesh_device", "global_semaphore", "worker SubDeviceId(1)", "ping-pong persistent", ...). They are
# rebuilt here from the name of the argument and the text. ``_DROP`` removes a keyword argument so the
# op's default applies (documented per rule); a positional ``_DROP`` becomes None.

_DROP = object()


class _Ctx:
    """What a placeholder may need: the device, the case, the args built so far, the torch sink."""

    def __init__(self, mesh_device, case, op_name):
        self.mesh_device = mesh_device
        self.case = case
        self.op_name = op_name
        self.args = []
        self.torch_inputs = {}
        self.per_device = {}
        self.keepalive = []
        self.routed = False  # set by run_case: the call goes to a ttnn.experimental.quasar copy


def _semaphore(ctx):
    sem = ttnn.create_global_semaphore(ctx.mesh_device, _range_set(_full_grid_ranges(ctx.mesh_device)), 0)
    ctx.keepalive.append(sem)
    return sem


def _semaphores(name, value, ctx):
    """Global semaphore(s) on the whole compute grid. The count follows the op's API:

    an explicit 'x3' in the text; reduce-scatter ping-pong sets are 3 (reduce_scatter_minimal_async
    takes a vector of 3, all_reduce_async's rs_global_semaphores too); other ping-pong / plural
    arguments are 2 (all_gather_async multi_device_global_semaphore, ag_global_semaphores,
    barrier_semaphores, ring attention handles); everything else is a single semaphore.
    """
    text = f"{name} {value}".lower()
    m = re.search(r"x\s*(\d+)", str(value))
    if m:
        n = int(m.group(1))
    elif "reduce_scatter_minimal" in ctx.op_name and name == "multi_device_global_semaphore":
        n = 3
    elif name.startswith("rs_"):
        n = 3
    elif "ping" in text or name.endswith("semaphores") or "handles" in text:
        n = 2
    else:
        return _semaphore(ctx)
    return [_semaphore(ctx) for _ in range(n)]


_CRS_RE = re.compile(r"\((\d+)\s*,\s*(\d+)\)\s*-\s*\((\d+)\s*,\s*(\d+)\)")
_COORD_RE = re.compile(r"CoreCoord\(\s*(\d+)\s*,\s*(\d+)\s*\)")
_TILE_RE = re.compile(r"Tile\(\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*\)")


def _parse_index_key(text):
    """'[:, :1]' -> (slice(None), slice(None, 1)); ints and Ellipsis supported."""
    body = text.strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    out = []
    for part in body.split(","):
        part = part.strip()
        if part == "...":
            out.append(Ellipsis)
        elif ":" in part:
            fields = [int(x) if x.strip() else None for x in part.split(":")]
            out.append(slice(*fields))
        else:
            out.append(int(part))
    return tuple(out)


def _shard_grid_of_arg0(ctx):
    spec = next((a for a in ctx.case["args"] if a.get("k") == "t"), None)
    mem = (spec or {}).get("mem") or {}
    if isinstance(mem.get("shard"), dict):
        return _range_set(_shard_ranges(mem, ctx.mesh_device))
    return None


def _slice_bound_tensor(ctx, which):
    """Tensor-bound slice starts/ends: INT32 [rank] on device; starts 0, ends the full input extent."""
    spec = ctx.case["kwargs"].get("input_tensor") or next(a for a in ctx.case["args"] if a.get("k") == "t")
    shape = spec["shape"]
    data = torch.zeros(len(shape), dtype=torch.int32) if which == "starts" else torch.tensor(shape, dtype=torch.int32)
    return ttnn.from_torch(
        data,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=ctx.mesh_device,
        mesh_mapper=ttnn.replicate_tensor_to_mesh_mapper(ctx.mesh_device),
    )


def _enum_from_text(text, routed=False):
    """'DispatchAlgorithm.SPARSE_UNICAST' -> the enum member on ttnn / ttnn.experimental / ttnn.transformer.

    A call routed to a Quasar copy takes the copy's own enum type when it has one
    (``ttnn.experimental.quasar.RoutedExpertActivation``, not the deepseek_prefill one)."""
    owner, _, member = text.partition(".")
    mods = [ttnn, getattr(ttnn, "experimental", None), getattr(ttnn, "transformer", None)]
    if routed:
        # The copy's enums are registered on the native submodule; ttnn.experimental.quasar may not re-export them.
        native = getattr(
            getattr(getattr(getattr(ttnn, "_ttnn", None), "operations", None), "experimental", None), "quasar", None
        )
        mods[:0] = [getattr(getattr(ttnn, "experimental", None), "quasar", None), native]
    for mod in mods:
        cls = getattr(mod, owner, None) if mod is not None else None
        if cls is not None and hasattr(cls, member):
            return getattr(cls, member)
    return None


# Numeric placeholders: a python scalar the model computes at run time. Any finite value exercises the
# same kernel (the scalar is a runtime arg); these are chosen to be exact in bfloat16.
_NUMERIC_PLACEHOLDERS = {"<scalar>": 1.5, "<python float mean>": 0.25, "dt": 0.5, "nan": float("nan"), "index % 32": 0}


def _resolve_placeholder(name, value, ctx):
    """A recorded string literal -> the object the model passed; the string itself if it is a real string."""
    name = str(name)
    low = value.lower()
    if (
        name in ("device", "mesh_device")
        or value in ("mesh_device", "<mesh_device>")
        or value.startswith("MeshDevice[")
    ):
        return ctx.mesh_device
    if name == "topology" or name.endswith("_topology"):
        return getattr(ttnn.Topology, value)
    if value in _NUMERIC_PLACEHOLDERS:
        return _NUMERIC_PLACEHOLDERS[value]
    if "semaphore" in name.lower() or "semaphore" in low or low.startswith("ccl_manager"):
        return _semaphores(name, value, ctx)
    if "subdevice" in name.replace("_", "").lower() or "subdeviceid" in low or value in ("worker", "worker_sub_device"):
        # No sub-device manager is loaded, so the default manager's single sub-device 0 is the worker.
        return ttnn.SubDeviceId(0)
    if name == "global_cb":
        # A prefetcher-fed matmul needs a dram_prefetcher running concurrently on its own sub-device; the
        # case is run on the plain (non-global-CB) path of the same op instead. dram_prefetcher itself
        # builds its global CB in _run_dram_prefetcher.
        return _DROP
    if name.startswith("persistent_output_buffer") or name == "persistent_output_tensor":
        return None  # optional: the op allocates its own
    if name == "mesh_coords":
        return _DROP  # every device of the (sub)mesh
    if value == "in-place":
        return ctx.args[0]
    if name == "math_op":
        return getattr(ttnn.ReduceType, value)
    if name == "variant":
        return getattr(ttnn.GeluVariant, value.split(".")[-1])
    m = _TILE_RE.search(value)
    if m:
        return ttnn.Tile([int(m.group(1)), int(m.group(2))])
    m = _COORD_RE.search(value)
    if m:
        return ttnn.CoreCoord(int(m.group(1)), int(m.group(2)))
    if value.startswith("CoreRangeSet"):
        ranges = [[int(g) for g in m.groups()] for m in _CRS_RE.finditer(value)]
        _check_ranges_fit(ranges, ctx.mesh_device, f"{name}")
        return _range_set(ranges)
    if name == "sub_core_grids":
        grid = _shard_grid_of_arg0(ctx) if "shard" in low else None
        return grid if grid is not None else _DROP
    if name == "coefficients":
        mod = ttnn._ttnn.operations.experimental
        return (mod.yuv_bt709_coefficients if "709" in value else mod.yuv_bt601_coefficients)()
    if name in ("starts", "ends") and "tensor-bound" in value:
        return _slice_bound_tensor(ctx, name)
    if name in ("begins", "ends") and ctx.op_name.endswith("slice_write"):
        shape = ctx.case["args"][0]["shape"]
        return [0] * len(shape) if name == "begins" else list(shape)
    if "." in value and value.split(".")[0][:1].isupper():
        enum = _enum_from_text(value, routed=ctx.routed)
        if enum is not None:
            return enum
    if ctx.op_name == "ttnn.Tensor.__getitem__" and value.startswith("["):
        return _parse_index_key(value)
    return value  # a genuine string argument ("zeros", "OIHW", "rear", "silu", ...)


def _resolve_list_literal(name, value, ctx):
    """List literals whose argument type is a ttnn object."""
    if name == "sub_core_grids" and value and isinstance(value[0], (list, tuple)):
        _check_ranges_fit(value, ctx.mesh_device, "sub_core_grids")
        return _range_set(value)
    if name == "core_grid" and len(value) == 2:
        _check_grid_fits(value, ctx.mesh_device, "core_grid")
        return ttnn.CoreGrid(x=value[0], y=value[1])
    if name.endswith("core_grid_offset") and len(value) == 2:
        _check_grid_fits([value[0] + 1, value[1] + 1], ctx.mesh_device, f"{name} {value}")
        return ttnn.CoreCoord(value[0], value[1])
    if name == "output_tile" and len(value) == 2:
        return ttnn.Tile(list(value))
    return value


# =============================================================================
# Config builders (cfg records)
# =============================================================================

# Record-only annotations the analysers attach to configs; not ctor fields.
_CFG_NOTE_FIELDS = frozenset({"note", "_source", "blocking"})

_SLICE_TYPE = {
    "L1_FULL": "L1Full",
    "DRAM_HEIGHT": "DRAMSliceHeight",
    "DRAM_WIDTH": "DRAMSliceWidth",
    "Conv2dL1Full": "L1Full",
    "Conv2dDRAMSliceHeight": "DRAMSliceHeight",
    "Conv2dDRAMSliceWidth": "DRAMSliceWidth",
}

_FIDELITY = {"LoFi": "LoFi", "HiFi2": "HiFi2", "HiFi3": "HiFi3", "HiFi4": "HiFi4"}

_UWP_RE = re.compile(r"^UnaryWithParam\((.*)\)$")


def _is_compute_kernel_config(kind):
    return "ComputeKernelConfig" in kind or "compute_kernel_config" in kind.lower()


def build_compute_kernel_config(spec, mesh_device):
    """Any recorded compute config (Wormhole/Blackhole class, init_device_compute_kernel_config, ...)
    rebuilt for the OPEN device's arch from its fields; the recorded class reflects the model's arch."""
    kwargs = {}
    for name, value in (spec.get("fields") or {}).items():
        if name in _CFG_NOTE_FIELDS or value is None:
            continue
        if name == "math_fidelity":
            value = getattr(ttnn.MathFidelity, _FIDELITY.get(str(value).split(".")[-1], str(value)))
        elif isinstance(value, (bool, int)) and name != "throttle_level":
            value = bool(value)
        kwargs[name] = value
    return ttnn.init_device_compute_kernel_config(mesh_device.arch(), **kwargs)


def _convert_cfg_field(kind, name, value, mesh_device):
    """One recorded config field -> the ctor value (enum strings, grids, activations, ranges)."""
    if value is None:
        return None
    if name.endswith("grid_size") or name == "compute_with_storage_grid_size":
        if isinstance(value, str):  # "device grid", "agmm_worker_grid": the model used the full grid
            gx, gy = _grid(mesh_device)
            return ttnn.CoreCoord(gx, gy)
        _check_grid_fits(value, mesh_device, f"{kind}.{name}")
        return ttnn.CoreCoord(*value)
    if name in ("sub_core_grids", "hop_cores", "allowed_worker_cores", "core_grid") and isinstance(value, list):
        if not value:
            return ttnn.CoreRangeSet([])
        _check_ranges_fit(value, mesh_device, f"{kind}.{name}")
        return _range_set(value)
    if name in ("fused_activation", "activation"):
        if isinstance(value, str):
            m = _UWP_RE.match(value)
            return unary_with_param(m.group(1) if m else value)
        if isinstance(value, (list, dict)):
            return unary_with_param(value if isinstance(value, dict) else value)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value in DTYPE:
            return DTYPE[value]
        if value in MEM_LAYOUT:
            return MEM_LAYOUT[value]
        if value in LAYOUT:
            return LAYOUT[value]
        if value in _FIDELITY:
            return getattr(ttnn.MathFidelity, value)
        if "::" in value:
            ns, _, member = value.partition("::")
            enum = getattr(ttnn, ns, None)
            if enum is not None and hasattr(enum, member):
                return getattr(enum, member)
        m = _UWP_RE.match(value)
        if m:
            return unary_with_param(m.group(1))
    return value


# Matmul / LayerNorm / SDPA ctor args bound ``.noconvert()`` as bool: the record may carry 0/1.
_BOOL_FIELDS = frozenset(
    {
        "inplace",
        "legacy_reduction",
        "use_welford",
        "transpose_mcast",
        "fuse_batch",
        "mcast_in0",
        "gather_in0",
        "untilize_out",
        "exp_approx_mode",
        "stream_in1",
        "deallocate_activation",
        "reallocate_halo_output",
        "config_tensors_in_dram",
        "reshard_if_not_optimal",
        "override_sharding_config",
        "transpose_shards",
        "enable_act_double_buffer",
        "enable_weights_double_buffer",
        "full_inner_dim",
        "enable_kernel_stride_folding",
        "enable_activation_reuse",
        "force_split_reader",
        "override_output_sharding_config",
    }
)


def _cfg_class(kind, routed):
    if routed:
        cls = _quasar_config_class(kind)
        if cls is not None:
            return cls
    alias = {"Conv1dConfig": "Conv2dConfig", "Conv2dSliceConfig": "Op2DSliceConfig"}.get(kind, kind)
    for mod in (ttnn, ttnn.transformer, ttnn.experimental, getattr(ttnn, "operations", None)):
        cls = getattr(mod, alias, None) if mod is not None else None
        if cls is not None:
            return cls
    raise AssertionError(f"config class {kind} is not exposed on this ttnn build")


def build_slice_config(spec):
    fields = spec.get("fields") or {}
    raw = str(fields.get("slice_type", "")).split("::")[-1].split(".")[-1]
    member = getattr(ttnn.Op2DSliceConfig.SliceTypeEnum, _SLICE_TYPE.get(raw, raw))
    if fields.get("num_slices") is None:
        return ttnn.Op2DSliceConfig(slice_type=member)
    return ttnn.Op2DSliceConfig(slice_type=member, num_slices=int(fields["num_slices"]))


# Ctor fields without a default that extraction did not record (the model built the config from a helper):
# the helper's values (1D: in0 multicast over a fused batch; 2D: no transposed multicast; sharded norm: not in place).
_REQUIRED_CFG_DEFAULTS = {
    "MatmulMultiCoreReuseMultiCast1DProgramConfig": {"mcast_in0": True, "fuse_batch": True},
    "MatmulMultiCoreReuseMultiCastProgramConfig": {"transpose_mcast": False, "fuse_batch": False},
    "LayerNormShardedMultiCoreProgramConfig": {"inplace": False},
}


def build_config(spec, mesh_device, routed=False):
    """Rebuild a recorded cfg (program / conv / slice / compute config). Capacity -> skip; else build or fail."""
    kind = spec["kind"]
    if _is_compute_kernel_config(kind):
        return build_compute_kernel_config(spec, mesh_device)
    if kind in ("Op2DSliceConfig", "Conv2dSliceConfig"):
        return build_slice_config(spec)
    fields = spec.get("fields") or {}
    if kind == "CoreGrid":
        _check_grid_fits([fields["x"], fields["y"]], mesh_device, "CoreGrid")
        return ttnn.CoreGrid(x=fields["x"], y=fields["y"])
    kwargs: dict[str, Any] = {}
    for name, value in fields.items():
        if name in _CFG_NOTE_FIELDS:
            continue
        value = _convert_cfg_field(kind, name, value, mesh_device)
        if name in _BOOL_FIELDS and value is not None:
            value = bool(value)
        if value is None and name in ("fused_activation", "sub_core_grids", "allowed_worker_cores"):
            continue  # optional, default None
        kwargs[name] = value
    if kwargs:  # a notes-only record builds nothing (see _notes_only_cfg); otherwise fill required fields
        for name, default in _REQUIRED_CFG_DEFAULTS.get(kind, {}).items():
            kwargs.setdefault(name, default)
    if routed:
        for name, default in QUASAR_CONFIG_DROPPED_FIELDS.get(kind, {}).items():
            if name in kwargs and kwargs[name] == default:
                kwargs.pop(name)
    return _cfg_class(kind, routed)(**kwargs)


def _largest_divisor(n, at_most):
    return next(d for d in range(min(n, at_most), 0, -1) if n % d == 0)


def _fit_program_config(spec, mesh_device, case):
    """qwen3_vl adaptation (TIER1_OPS_FIT_GRIDS=1): a 2D-mcast matmul grid larger than the device is fitted
    to it (same matmul, fewer cores, bigger blocks). Returns a modified spec, or the spec unchanged."""
    if not FIT_GRIDS or spec.get("kind") != "MatmulMultiCoreReuseMultiCastProgramConfig":
        return spec
    gx, gy = _grid(mesh_device)
    fields = dict(spec["fields"])
    cx, cy = fields["compute_with_storage_grid_size"]
    if cx <= gx and cy <= gy:
        return spec
    tensors = [a for a in case["args"] if a.get("k") == "t"]
    if len(tensors) < 2:
        return spec
    act, weight = tensors[0]["shape"], tensors[1]["shape"]
    nx, ny = min(cx, gx), min(cy, gy)
    m = math.prod(act[:-1]) if fields.get("fuse_batch") else act[-2]
    per_core_M = math.ceil(math.ceil(m / 32) / ny)
    per_core_N = math.ceil(math.ceil(weight[-1] / 32) / nx)
    fields.update(
        compute_with_storage_grid_size=[nx, ny],
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=_largest_divisor(per_core_M, 8),
        out_block_w=_largest_divisor(per_core_N, 32),
        per_core_M=per_core_M,
        per_core_N=per_core_N,
    )
    return dict(spec, fields=fields)


def _lit(case, name, default=None):
    """A keyword literal's recorded value (or default)."""
    spec = case["kwargs"].get(name)
    if isinstance(spec, dict) and spec.get("k") == "lit":
        return spec.get("v")
    return default


# =============================================================================
# Input tensors
# =============================================================================


def _numel(shape):
    return math.prod(shape) if shape else 1


def _rand(shape):
    """Standard-normal bfloat16 data of ``shape`` (0-d shapes included)."""
    return torch.randn(list(shape)).to(torch.bfloat16)


def _arg_spec(case, key):
    """The tensor spec at argument ``key`` ("0", "1", ... or a kwarg name), or None."""
    if key.isdigit():
        i = int(key)
        spec = case["args"][i] if i < len(case["args"]) else None
    else:
        spec = case["kwargs"].get(key)
    return spec if isinstance(spec, dict) and spec.get("k") == "t" else None


def _first_spec(case, *keys):
    for key in keys:
        spec = _arg_spec(case, key)
        if spec is not None:
            return spec
    return None


def _positions_capacity(case):
    """How many KV positions the cache of this case holds (page_table cols x block, else the seq dim)."""
    page_table = _first_spec(case, "page_table_tensor", "page_table")
    cache = _first_spec(case, "1", "0")
    if page_table is not None and cache is not None and len(page_table["shape"]) >= 1:
        return page_table["shape"][-1] * cache["shape"][-2]
    if cache is not None and len(cache["shape"]) >= 2:
        return cache["shape"][-2]
    return 32


def _small_position(spec, case):
    """cur_pos / update_idxs: a valid, small, non-zero KV position for every user."""
    pos = max(0, min(8, _positions_capacity(case) - 1))
    return torch.full(spec["shape"], pos, dtype=torch.int32)


def _pages(spec, case):
    """Page table: distinct page ids that index the cache (arg 0 of the cache ops, arg 1 of SDPA decode)."""
    cache = _first_spec(case, "1") if "attention" in case["op"] or "mla" in case["op"] else _first_spec(case, "0")
    n_pages = cache["shape"][0] if cache is not None else _numel(spec["shape"])
    return (torch.arange(_numel(spec["shape"]), dtype=torch.int32) % max(1, n_pages)).reshape(spec["shape"])


def _embedding_ids(spec, case):
    table = _first_spec(case, "weight", "1")
    rows = table["shape"][-2] if table is not None else 32
    return torch.randint(0, rows, spec["shape"], dtype=torch.int32)


def _dim_of(case, default=-1):
    dim = _lit(case, "dim")
    if dim is None:
        dim = next((a["v"] for a in case["args"][1:2] if a.get("k") == "lit" and isinstance(a.get("v"), int)), default)
    return dim


def _gather_index(spec, case):
    src = _first_spec(case, "0", "input_tensor")
    dim = _dim_of(case)
    return torch.randint(0, src["shape"][dim], spec["shape"], dtype=torch.int32)


def _distinct_index(spec, case):
    """scatter index: distinct positions along the scattered dim, so the result is order-independent."""
    src = _first_spec(case, "0", "input_tensor")
    dim = _dim_of(case) % len(spec["shape"])
    extent = src["shape"][dim]
    shape = list(spec["shape"])
    moved = [s for i, s in enumerate(shape) if i != dim] + [shape[dim]]
    rows = _numel(moved[:-1])
    idx = torch.stack([torch.randperm(extent)[: moved[-1]] for _ in range(rows)]).reshape(moved).to(torch.int32)
    return idx.movedim(-1, dim).contiguous()


def _any_index(spec, case):
    src = _first_spec(case, "0", "input_tensor")
    dim = _dim_of(case) % len(spec["shape"])
    return torch.randint(0, src["shape"][dim], spec["shape"], dtype=torch.int32)


def _arange_last(spec, case):
    shape = spec["shape"]
    return torch.arange(shape[-1], dtype=torch.int32).expand(*shape).contiguous()


def _arange_flat(spec, case):
    return torch.arange(_numel(spec["shape"]), dtype=torch.int32).reshape(spec["shape"])


def _const(value, dtype=torch.int32):
    return lambda spec, case: torch.full(spec["shape"], value, dtype=dtype)


def _qkv_full_capacity(spec, case):
    """with_carry's exclusive global valid end at full capacity: local rows x SP ranks (a nonempty interval)."""
    rows = case["args"][0]["shape"][1]
    axis = int(_lit(case, "sequence_parallel_axis") or 0)
    ranks = case["mesh"]["shape"][axis] if case.get("multi_device") else 1
    return torch.full(spec["shape"], rows * ranks, dtype=torch.int32)


def _kda_full_capacity(spec, case):
    """The KDA chronology ops' exclusive global valid end at full capacity: local rows x SP ranks (every rank's rows
    valid; ttkda passes a replicated end). Local rows: prepare's sequence length, the scans' chunks x groups x 32, the
    affine scan's local_rows."""
    op = case["op"]
    if op.endswith("prepare_chunk_recurrence"):
        rows = case["args"][0]["shape"][1]
    elif op.endswith("affine_exclusive_scan"):
        rows = int(_lit(case, "local_rows"))
    else:  # recurrent_chunk_scan / summarize_chunk_recurrence: v_beta [B*H*G, chunks, 32, V]
        rows = case["args"][0]["shape"][1] * 32 * int(_lit(case, "groups_per_head") or 1)
    axis = int(_lit(case, "sequence_parallel_axis") or 0)
    ranks = case["mesh"]["shape"][axis] if case.get("multi_device") else 1
    return torch.full(spec["shape"], rows * ranks, dtype=torch.int32)


def _gdn_state_pages(spec, case):
    """gdn_decode_step state_page_idx [2*Nv, >= B]: row h < Nv = value head h's first state page (Dk*Dv/1024 tiles per
    head), row Nv + h = its first conv_hist page (4 tiles per head); distinct per head so the heads do not alias
    (gdn_step_dataflow_helpers.hpp read_state_page_idx)."""
    nv = spec["shape"][0] // 2
    args = case["args"]
    kv = (int(args[7]["v"]) // 32) * (int(args[8]["v"]) // 32) if len(args) > 8 else 16
    rows = [h * kv for h in range(nv)] + [h * 4 for h in range(nv)]
    col = torch.tensor(rows, dtype=torch.int32).reshape(-1, 1)
    return col.expand(*spec["shape"]).contiguous()


def _binary_mask(spec, case):
    return torch.randint(0, 2, spec["shape"]).to(torch.bfloat16)


def _positive(spec, case):
    return _rand(spec["shape"]).abs() + 0.1


def _with_specials(spec, case):
    data = _rand(spec["shape"])
    flat = data.reshape(-1)
    if flat.numel() >= 2:
        flat[0], flat[1] = float("inf"), float("nan")
    return data


# A cache write is checked by looking for this value in the cache afterwards (fork of the panoptic suite).
# A power of two is exact in bfloat16 and MXFP8 (E4M3 under a shared power-of-two scale), and random
# standard-normal cache data cannot produce it.
CACHE_SENTINEL = 1024.0
_CACHE_SENTINEL_TOL = 8.0


def _cache_sentinel(spec, case):
    return torch.full(spec["shape"], CACHE_SENTINEL, dtype=torch.bfloat16)


def _conv_input(spec, case):
    """A conv activation whose channels beyond ``in_channels`` are zero (the model pads RGB to 8 / 16)."""
    data = _rand(spec["shape"])
    in_channels = _lit(case, "in_channels")
    if isinstance(in_channels, int) and in_channels < spec["shape"][-1]:
        data[..., in_channels:] = 0
    return data


def _slice_last_part(which):
    """Tensor-bound slice starts / ends [rank]: the last of num_devices equal parts of slice_dim, the part the op
    returns for these bounds. A nonzero start, so a reader that ignores starts fails the golden."""

    def bounds(spec, case):
        shape = list(case["kwargs"]["input_tensor"]["shape"])
        dim = int(_lit(case, "slice_dim"))
        starts = [0] * len(shape)
        starts[dim] = shape[dim] - shape[dim] // int(_lit(case, "num_devices"))
        return torch.tensor(starts if which == "starts" else shape, dtype=torch.int32)

    return bounds


# (op name, argument key) -> value generator. Random data in an index tensor faults the device or makes
# the result order-dependent, so these are the arguments whose values carry meaning.
INDEX_VALUES = {
    ("ttnn.embedding", "0"): _embedding_ids,
    ("ttnn.embedding", "input_tensor"): _embedding_ids,
    ("ttnn.experimental.paged_update_cache", "1"): _cache_sentinel,
    ("ttnn.experimental.paged_update_cache", "page_table"): _pages,
    ("ttnn.experimental.paged_update_cache", "update_idxs_tensor"): _small_position,
    ("ttnn.experimental.paged_fused_update_cache", "1"): _cache_sentinel,
    ("ttnn.experimental.paged_fused_update_cache", "3"): _cache_sentinel,
    ("ttnn.experimental.paged_fused_update_cache", "page_table"): _pages,
    ("ttnn.experimental.paged_fused_update_cache", "update_idxs_tensor"): _small_position,
    ("ttnn.experimental.paged_fill_cache", "1"): _cache_sentinel,
    ("ttnn.experimental.paged_fill_cache", "2"): _pages,
    ("ttnn.experimental.paged_fill_cache", "page_table"): _pages,
    ("ttnn.experimental.paged_fill_cache", "batch_idx_tensor"): _const(0),
    ("ttnn.transformer.paged_scaled_dot_product_attention_decode", "page_table_tensor"): _pages,
    ("ttnn.transformer.paged_scaled_dot_product_attention_decode", "cur_pos_tensor"): _small_position,
    ("ttnn.transformer.paged_flash_multi_latent_attention_decode", "page_table_tensor"): _pages,
    ("ttnn.transformer.paged_flash_multi_latent_attention_decode", "cur_pos_tensor"): _small_position,
    ("ttnn.transformer.scaled_dot_product_attention_decode", "cur_pos_tensor"): _small_position,
    ("ttnn.transformer.chunked_scaled_dot_product_attention", "page_table_tensor"): _pages,
    ("ttnn.conv2d", "input_tensor"): _conv_input,
    ("ttnn.conv1d", "input_tensor"): _conv_input,
    ("ttnn.gather", "index"): _gather_index,
    ("ttnn.gather", "1"): _gather_index,
    ("ttnn.scatter", "index"): _distinct_index,
    ("ttnn.scatter", "2"): _distinct_index,
    ("ttnn.scatter_add", "2"): _any_index,
    ("ttnn.scatter_add", "index"): _any_index,
    ("ttnn.topk", "indices_tensor"): _arange_last,
    ("ttnn.sampling", "1"): _arange_last,
    ("ttnn.sampling", "k"): _const(4),
    ("ttnn.sampling", "p"): _const(0.9, torch.bfloat16),
    ("ttnn.sampling", "temp"): _const(1.0, torch.bfloat16),
    ("ttnn.manual_seed", "seeds"): lambda spec, case: _arange_flat(spec, case) + 1,
    ("ttnn.manual_seed", "user_ids"): _arange_flat,
    ("ttnn.slice", "starts"): _slice_last_part("starts"),
    ("ttnn.slice", "ends"): _slice_last_part("ends"),
    ("ttnn.where", "0"): _binary_mask,
    ("ttnn.experimental.deepseek_prefill.update_padded_kv_cache", "slot_idx"): _const(0),
    ("ttnn.experimental.deepseek_prefill.update_padded_kv_cache", "kv_actual_global"): _const(1),
    ("ttnn.experimental.kda.qkv_causal_conv1d_silu", "actual_start"): _const(0),
    ("ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry", "actual_start"): _const(0),
    ("ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry", "actual_end"): _qkv_full_capacity,
    ("ttnn.experimental.kda.prepare_chunk_recurrence", "actual_end"): _kda_full_capacity,
    ("ttnn.experimental.kda.summarize_chunk_recurrence", "actual_end"): _kda_full_capacity,
    ("ttnn.experimental.kda.recurrent_chunk_scan", "actual_end"): _kda_full_capacity,
    ("ttnn.experimental.kda.affine_exclusive_scan", "actual_end"): _kda_full_capacity,
    ("ttnn.experimental.gdn.gdn_decode_step", "state_page_idx"): _gdn_state_pages,
}

# Float inputs that must avoid a domain edge for a meaningful golden (log/sqrt/rsqrt/reciprocal of
# <= 0; division by ~0) and inputs that need non-finite values for the op to be exercised at all.
_POSITIVE_INPUTS = {
    ("ttnn.sqrt", "0"),
    ("ttnn.rsqrt", "0"),
    ("ttnn.log", "0"),
    ("ttnn.reciprocal", "0"),
    ("ttnn.divide", "1"),
}
_SPECIAL_VALUE_INPUTS = {("ttnn.isinf", "0"), ("ttnn.isnan", "0")}

# Ops whose integer tensors are plain data (eltwise, comparison, data movement): random small ints.
# Integer tensors of every other op are index-like with semantics not modelled here: zeros, which are
# always in range (the fork's choice).
INT_DATA_OPS = frozenset(
    {
        "ttnn.add",
        "ttnn.subtract",
        "ttnn.multiply",
        "ttnn.eq",
        "ttnn.eq_",
        "ttnn.lt",
        "ttnn.le",
        "ttnn.gt",
        "ttnn.ge",
        "ttnn.relu",
        "ttnn.bitwise_and",
        "ttnn.bitwise_right_shift",
        "ttnn.plus_one",
        "ttnn.typecast",
        "ttnn.to_layout",
        "ttnn.reshape",
        "ttnn.view",
        "ttnn.experimental.view",
        "ttnn.clone",
        "ttnn.pad",
        "ttnn.slice",
        "ttnn.concat",
        "ttnn.permute",
        "ttnn.transpose",
        "ttnn.Tensor.__getitem__",
        "ttnn.repeat",
        "ttnn.untilize",
        "ttnn.untilize_with_unpadding",
        "ttnn.tilize",
        "ttnn.tilize_with_zero_padding",
        "ttnn.tilize_with_val_padding",
        "ttnn.to_memory_config",
        "ttnn.scatter_add",
        "ttnn.cumsum",
        "ttnn.sum",
        "ttnn.max",
        "ttnn.min",
        "ttnn.where",
        "ttnn.copy",
        "ttnn.fill",
        "ttnn.squeeze",
        "ttnn.unsqueeze",
        "ttnn.reallocate",
        "ttnn.sharded_to_interleaved",
        "ttnn.interleaved_to_sharded",
        "ttnn.reshard",
    }
)


def _int_data(spec):
    lo = -8 if spec["dtype"] == "INT32" else 0
    return torch.randint(lo, 16, spec["shape"], dtype=torch.int32)


def _torch_data(spec, case, op_name, key):
    base_key = key.split("[")[0]
    hook = INDEX_VALUES.get((op_name, key)) or INDEX_VALUES.get((op_name, base_key))
    if hook is not None:
        return hook(spec, case)
    if spec["dtype"] in _INT_DTYPES:
        return _int_data(spec) if op_name in INT_DATA_OPS else torch.zeros(spec["shape"], dtype=torch.int32)
    if (op_name, key) in _POSITIVE_INPUTS:
        return _positive(spec, case)
    if (op_name, key) in _SPECIAL_VALUE_INPUTS:
        return _with_specials(spec, case)
    return _rand(spec["shape"])


def _rows_of(shape):
    return math.prod(shape[:-1]) if len(shape) > 1 else 1


def _is_partial_shard(spec, mesh_device):
    """The logical shape does not fill its height-shard region (rope cos/sin at [1,1,1,64] in a 32-row shard):
    handing that memory config to from_torch would pad the logical shape, so the tensor is built interleaved
    and resharded (fork of the panoptic suite)."""
    mem = spec.get("mem") or {}
    shard = mem.get("shard")
    if not isinstance(shard, dict) or not shard.get("shape") or mem.get("layout") not in ("HEIGHT_SHARDED",):
        return False
    try:
        cores = _num_cores(_shard_ranges(mem, mesh_device))
    except Exception:
        return False
    return _rows_of(spec["shape"]) < shard["shape"][0] * cores


def _is_host_spec(spec):
    mem = spec.get("mem")
    return bool(spec.get("host")) or not mem or mem.get("buffer") in (None, "HOST")


# Ops that take a HOST tensor where the record has a memory spec anyway.
HOST_INPUT = {("ttnn.to_device", "0")}


def _distinct_per_device(spec, case):
    """Give every device its own data? Only multi-device cases, only float tensors (CCLs reduce / gather
    them); index-like and integer tensors stay replicated so they stay valid on every device."""
    return bool(case.get("multi_device")) and spec["dtype"] not in _INT_DTYPES


def _mesh_mapper_for(per_device, mesh_device):
    """(mapper, global torch tensor) that hands device (r, c) the tensor per_device[r * C + c]."""
    rows, cols = tuple(mesh_device.shape)
    nd = per_device[0].dim()
    if rows == 1 or cols == 1:
        placements = (
            [ttnn.PlacementReplicate(), ttnn.PlacementShard(0)]
            if rows == 1
            else [ttnn.PlacementShard(0), ttnn.PlacementReplicate()]
        )
        return ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig(placements=placements)), torch.cat(
            per_device, dim=0
        )
    if nd < 2:
        return None, None
    row_tensors = [torch.cat(per_device[r * cols : (r + 1) * cols], dim=nd - 1) for r in range(rows)]
    placements = [ttnn.PlacementShard(0), ttnn.PlacementShard(nd - 1)]
    return ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig(placements=placements)), torch.cat(
        row_tensors, dim=0
    )


# Inputs that keep their recorded unsigned dtype instead of running as int32. On Quasar topk runs 16-bit
# indices as Int16 internally, and embedding reads its ids as raw bytes in its data-movement kernels; both
# reject int32 here.
_KEEP_UNSIGNED = {("ttnn.topk", "indices_tensor"), ("ttnn.embedding", "0"), ("ttnn.embedding", "input_tensor")}
_UNSIGNED_DTYPE = {"UINT32": ttnn.uint32, "UINT16": ttnn.uint16}


def _input_dtype(spec, op_name, key):
    if (op_name, key.split("[")[0]) in _KEEP_UNSIGNED and spec["dtype"] in _UNSIGNED_DTYPE:
        return _UNSIGNED_DTYPE[spec["dtype"]]
    return DTYPE[spec["dtype"]]


def build_tensor(spec, ctx, key):
    """Materialize one recorded input tensor. Returns the ttnn tensor; records the torch values it holds."""
    case, op_name, mesh_device = ctx.case, ctx.op_name, ctx.mesh_device
    dtype, layout = _input_dtype(spec, op_name, key), LAYOUT[spec["layout"]]
    if _is_host_spec(spec) or (op_name, key) in HOST_INPUT:
        data = _torch_data(spec, case, op_name, key)
        tt = ttnn.from_torch(data, dtype=dtype, layout=layout)
        ctx.torch_inputs[key] = data if spec["dtype"] in _INT_DTYPES or NO_GOLDEN else ttnn.to_torch(tt).float()
        ctx.per_device[key] = [ctx.torch_inputs[key]]
        return tt

    memory_config = build_memory_config(spec.get("mem"), mesh_device, tensor_spec=spec) or ttnn.DRAM_MEMORY_CONFIG
    partial = _is_partial_shard(spec, mesh_device)
    n_dev = U.num_devices(mesh_device)

    sources = None
    mapper, upload = None, None
    if n_dev > 1 and _distinct_per_device(spec, case):
        sources = [_torch_data(spec, case, op_name, key) for _ in range(n_dev)]
        mapper, upload = _mesh_mapper_for(sources, mesh_device)
    if mapper is None:
        data = _torch_data(spec, case, op_name, key)
        sources = [data] * n_dev
        mapper, upload = ttnn.replicate_tensor_to_mesh_mapper(mesh_device), data
    if spec["dtype"] in _MX_DTYPES:
        upload = upload.float()  # the MX host packers take float input

    tt = ttnn.from_torch(
        upload,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if partial else memory_config,
        mesh_mapper=mapper,
    )
    if partial:
        tt = ttnn.to_memory_config(tt, memory_config)
    _record_held_values(tt, spec, ctx, key, sources)
    return tt


def _record_held_values(tt, spec, ctx, key, sources):
    """The values each device actually holds, shaped like the recorded per-device shape.

    An MX tensor is quantized on upload (shared power-of-two scale per 32 elements), so the golden is built
    from the read-back: data-movement ops can then be held to bit-exactness and computing ops are not charged
    for the upload's rounding. Integer inputs are exact either way and are kept as generated.
    """
    shape = list(spec["shape"])
    if NO_GOLDEN or spec["dtype"] in _INT_DTYPES:
        shards = [s.reshape(shape) for s in sources]
    else:
        shards = [s.reshape(-1)[: _numel(shape)].reshape(shape) for s in U.device_shards(tt, ctx.mesh_device)]
    ctx.per_device[key] = shards
    ctx.torch_inputs[key] = shards[0]


def _conv_host_weight(name, ctx):
    """conv2d / conv1d 'prepared' weight / bias placeholder -> the raw host tensor conv prepares itself."""
    case = ctx.case
    out_c, in_c, groups = _lit(case, "out_channels"), _lit(case, "in_channels"), _lit(case, "groups") or 1
    kernel = _lit(case, "kernel_size")
    kernel = list(kernel) if isinstance(kernel, (list, tuple)) else [kernel] * (2 if "conv2d" in ctx.op_name else 1)
    if name == "weight_tensor":
        shape = [out_c, in_c // groups] + kernel
    else:
        shape = [1, 1, 1, out_c]
    data = _rand(shape)
    tt = ttnn.from_torch(data, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ctx.torch_inputs[name] = ttnn.to_torch(tt).float()
    ctx.per_device[name] = [ctx.torch_inputs[name]]
    return tt


def build_value(spec, ctx, key, routed=False):
    """Turn one recorded argument into the object passed to the op (``_DROP`` removes a kwarg)."""
    if not isinstance(spec, dict) or "k" not in spec:
        return spec
    kind = spec["k"]
    if kind == "t":
        return build_tensor(spec, ctx, key)
    if kind == "tlist":
        return [build_tensor(sub, ctx, f"{key}[{i}]") for i, sub in enumerate(spec.get("v", spec.get("tensors", [])))]
    if kind == "mem":
        return build_memory_config(spec, ctx.mesh_device)
    if kind == "cfg":
        return build_config(_fit_program_config(spec, ctx.mesh_device, ctx.case), ctx.mesh_device, routed=routed)
    if kind == "dtype":
        return DTYPE[spec["v"]]
    if kind == "layout":
        return LAYOUT[spec["v"]]
    if kind == "acts":
        entries = spec["v"]
        if key in ("fused_activation",):  # a single UnaryWithParam (minimal_matmul & friends)
            return unary_with_param(entries[0]) if entries else None
        return [unary_with_param(e) for e in entries]
    if kind == "uwp":
        found = [unary_with_param(u) for u in spec["v"]]
        return found if spec.get("list", True) else found[0]
    if kind == "slices":
        return tuple(slice(*s) if isinstance(s, (list, tuple)) else s for s in spec["v"])
    if kind == "tile":
        return ttnn.Tile(spec["shape"])
    if kind == "device":
        return ctx.mesh_device
    if kind == "lit":
        value = spec.get("v")
        if isinstance(value, str):
            if key in ("weight_tensor", "bias_tensor") and value.startswith("prepared"):
                return _conv_host_weight(key, ctx)
            return _resolve_placeholder(key, value, ctx)
        if isinstance(value, list):
            if key.endswith("activations"):
                return [unary_with_param(e) for e in value]
            return _resolve_list_literal(key, value, ctx)
        return value
    if kind == "expr":
        raise AssertionError(
            f"argument {key} is unresolved in the inventory ({spec.get('v')!r}); fix the record, not the runtime"
        )
    raise AssertionError(f"unknown argument kind {kind!r} at {key}")


# =============================================================================
# Golden references
# =============================================================================
#
# A reference sees ONE device's view of the call (``_View``): its tensor inputs as float torch tensors
# (exactly what that device holds, read back after upload) and every other argument as the python value
# passed to the op. CCL references also see the other devices of their cluster group. A reference returns
# a tensor, a list (one per op output; None entries are skipped), or None when the call is outside what it
# models -- the case then keeps its structural checks only. See the module docstring for the coverage table.


def _tensor_specs(case):
    for spec in list(case["args"]) + list(case["kwargs"].values()):
        if not isinstance(spec, dict):
            continue
        if spec.get("k") == "t":
            yield spec
        elif spec.get("k") == "tlist":
            yield from spec.get("v", spec.get("tensors", []))


class _View:
    """One device's view of a call, for a golden reference."""

    def __init__(self, ctx, dev, args, kwargs):
        self.ctx, self.dev, self.case, self.op = ctx, dev, ctx.case, ctx.op_name
        self._args, self._kwargs = args, kwargs

    def t(self, key):
        shards = self.ctx.per_device.get(key)
        return None if shards is None else shards[min(self.dev, len(shards) - 1)].float()

    def _value(self, key, built):
        if key in self.ctx.per_device:
            return self.t(key)
        return built

    def a(self, i, default=None):
        """Positional ``i``: a tensor (torch) or the python value passed."""
        if i >= len(self._args):
            return default
        return self._value(str(i), self._args[i])

    def kw(self, name, default=None):
        if name not in self._kwargs:
            return default
        return self._value(name, self._kwargs[name])

    def get(self, i, name, default=None):
        """Keyword ``name`` if passed, else positional ``i`` (None for i skips the positional)."""
        if name in self._kwargs:
            return self.kw(name)
        if i is not None and i < len(self._args):
            return self.a(i)
        return default

    def first(self, *keys):
        """The first tensor input among ``keys``."""
        return next((self.t(k) for k in keys if k in self.ctx.per_device), None)

    def tlist(self, key="0"):
        keys = sorted(
            (k for k in self.ctx.per_device if k.startswith(f"{key}[")), key=lambda s: int(s[len(key) + 1 : -1])
        )
        return [self.t(k) for k in keys]

    # Cluster-group helpers for CCL references -------------------------------------------------------
    def group(self, cluster_axis):
        """Linear device indices of this device's cluster group, in mesh order."""
        rows, cols = tuple(self.ctx.mesh_device.shape)
        r, c = divmod(self.dev, cols)
        if cluster_axis is None:
            return list(range(rows * cols))
        if int(cluster_axis) == 1:
            return [r * cols + j for j in range(cols)]
        return [i * cols + c for i in range(rows)]

    def on(self, key, dev):
        if key == "0" and key not in self.ctx.per_device:
            key = "input_tensor"
        shards = self.ctx.per_device[key]
        return shards[min(dev, len(shards) - 1)].float()


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _operand(v, i, name=None):
    """A binary/ternary operand: a tensor or a python number; None when it is neither."""
    x = v.get(i, name) if name else v.a(i)
    if isinstance(x, torch.Tensor) or _num(x):
        return x
    return None


def _eltwise(fn, n):
    """fn over the first ``n`` operands (tensors or scalars, at least one tensor)."""

    def ref(v):
        ops = [_operand(v, i) for i in range(n)]
        if any(o is None for o in ops) or not any(isinstance(o, torch.Tensor) for o in ops):
            return None
        ops = [o if isinstance(o, torch.Tensor) else torch.tensor(float(o)) for o in ops]
        return fn(*ops)

    return ref


def _binary(fn):
    """Binary op with the binary_ng fused activations (input_tensor_a/b_activations, activations)."""

    def ref(v):
        a, b = _operand(v, 0, "input_tensor_a"), _operand(v, 1, "input_tensor_b")
        if a is None or b is None or not (isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor)):
            return None
        a = a if isinstance(a, torch.Tensor) else torch.tensor(float(a))
        b = b if isinstance(b, torch.Tensor) else torch.tensor(float(b))
        for which, key in (("a", "input_tensor_a_activations"), ("b", "input_tensor_b_activations")):
            acts = _acts_of(v.case, key)
            if acts:
                x = apply_activations(a if which == "a" else b, acts)
                if x is None:
                    return None
                a, b = (x, b) if which == "a" else (a, x)
        out = fn(a, b, v)
        acts = _acts_of(v.case, "activations")
        return apply_activations(out, acts) if acts else out

    return ref


def _acts_of(case, key):
    spec = case["kwargs"].get(key)
    if not isinstance(spec, dict):
        return None
    if spec.get("k") in ("acts", "lit") and isinstance(spec.get("v"), list):
        return spec["v"]
    if spec.get("k") == "uwp":
        return spec["v"]
    return None


def _divide(a, b, v):
    mode = v.kw("rounding_mode")
    if mode in ("floor", "trunc"):
        return torch.div(a, b, rounding_mode=mode)
    return a / b


def _bool_out(fn):
    return lambda a, b, v: fn(a, b).float()


def _unary(fn):
    def ref(v):
        x = v.first("0", "input_tensor")
        return None if x is None else fn(x)

    return ref


def _ref_gelu(v):
    x = v.first("0", "input_tensor")
    variant = v.kw("variant")
    approx = "tanh" if (v.kw("fast_and_approximate_mode") is True or "Tanh" in str(variant)) else "none"
    return torch.nn.functional.gelu(x, approximate=approx)


def _ref_clamp(v):
    x = v.t("0")
    lo, hi = v.get(1, "min"), v.get(2, "max")
    lo = lo if _num(lo) else None
    hi = hi if _num(hi) else None
    return torch.clamp(x, min=lo, max=hi)


def _ref_softcap(v):
    cap = v.get(1, "cap")
    return None if not _num(cap) else cap * torch.tanh(v.t("0") / cap)


def _ref_tri(fn):
    return lambda v: fn(v.t("0"), diagonal=int(v.get(1, "diagonal", 0) or 0))


def _ref_swiglu(v):
    """swiglu(x, dim) = a * silu(b), x split in halves along dim (ttnn/operations/eltwise/unary)."""
    a, b = torch.chunk(v.t("0"), 2, dim=int(v.get(1, "dim", -1)))
    return a * torch.nn.functional.silu(b)


def _ref_clamped_silu_glu(v):
    gate, up, limit = v.t("0"), v.t("1"), v.get(2, "limit")
    if not _num(limit):
        return None
    return torch.nn.functional.silu(torch.clamp(gate, max=limit)) * torch.clamp(up, -limit, limit)


def _ref_alt_complex_rotate90(v):
    x = v.t("0")
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape(x.shape)


def _ref_addcmul(v):
    a, b, c = v.t("0"), v.t("1"), v.t("2")
    value = v.get(3, "value", 1.0)
    return a + float(value) * b * c


def _ref_lerp(v):
    a, b, w = v.t("0"), v.t("1"), _operand(v, 2, "weight")
    return None if w is None else a + w * (b - a)


def _ref_where(v):
    cond = v.t("0")
    t, f = _operand(v, 1, "true_value"), _operand(v, 2, "false_value")
    if cond is None or t is None or f is None:
        return None
    t = t if isinstance(t, torch.Tensor) else torch.tensor(float(t))
    f = f if isinstance(f, torch.Tensor) else torch.tensor(float(f))
    return torch.where(cond != 0, t, f)


# Reductions -----------------------------------------------------------------------------------------


def _dims(dim, nd):
    if dim is None:
        return list(range(nd))
    dims = dim if isinstance(dim, (list, tuple)) else [dim]
    return sorted(int(d) % nd for d in dims)


def _reduce(fn):
    def ref(v):
        x = v.t("0")
        dims = _dims(v.get(1, "dim"), x.dim())
        keep = bool(v.kw("keepdim", False))
        out = x
        for d in reversed(dims):
            out = fn(out, d, True)
        if not keep:
            out = out.reshape([s for i, s in enumerate(x.shape) if i not in dims])
        return out

    return ref


_SUM = lambda x, d, k: x.sum(d, keepdim=k)  # noqa: E731
_MEAN = lambda x, d, k: x.mean(d, keepdim=k)  # noqa: E731
_MAX = lambda x, d, k: x.amax(d, keepdim=k)  # noqa: E731
_MIN = lambda x, d, k: x.amin(d, keepdim=k)  # noqa: E731


def _ref_cumsum(v):
    return torch.cumsum(v.t("0"), dim=int(v.get(1, "dim")))


def _ref_fast_reduce_nc(v):
    x = v.t("0")
    for d in v.kw("dims") or [0]:
        x = x.sum(int(d), keepdim=True)
    return x


def _ref_softmax(v):
    return torch.softmax(v.t("0"), dim=int(v.get(1, "dim", -1)))


# Norms ----------------------------------------------------------------------------------------------


def _affine(v, out, width):
    weight, bias = v.t("weight"), v.t("bias")
    if weight is not None:
        out = out * weight.reshape(-1)[:width]
    if bias is not None:
        out = out + bias.reshape(-1)[:width]
    return out


def _ref_rms_norm(v):
    x = v.t("0")
    if v.t("residual_input_tensor") is not None:
        x = x + v.t("residual_input_tensor")
    eps = v.kw("epsilon", 1e-12)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return _affine(v, out, x.shape[-1])


def _ref_layer_norm(v):
    x = v.t("0")
    if v.t("residual_input_tensor") is not None:
        x = x + v.t("residual_input_tensor")
    eps = v.kw("epsilon", 1e-12)
    out = (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + eps)
    return _affine(v, out, x.shape[-1])


def _ref_group_norm(v):
    """[N, 1, H*W, C] input, groups over C (no input_mask: the masked form is a tiled layout detail)."""
    x, groups = v.t("0"), v.kw("num_groups")
    if x.dim() != 4 or x.shape[1] != 1 or not isinstance(groups, int) or "input_mask" in v.case["kwargs"]:
        return None
    n, _, hw, c = x.shape
    g = x.reshape(n, hw, groups, c // groups)
    mean = g.mean(dim=(1, 3), keepdim=True)
    var = g.var(dim=(1, 3), unbiased=False, keepdim=True)
    out = ((g - mean) * torch.rsqrt(var + v.kw("epsilon", 1e-5))).reshape(x.shape)
    return _affine(v, out, c)


# Matmul family --------------------------------------------------------------------------------------


def _mm(a, b, ta=False, tb=False):
    a = a.transpose(-1, -2) if ta else a
    b = b.transpose(-1, -2) if tb else b
    return a @ b


def _ref_matmul(v):
    a, b = v.first("0", "input_tensor_a"), v.first("1", "input_tensor_b", "weight")
    if a is None or b is None:
        return None
    out = _mm(a, b, bool(v.kw("transpose_a")), bool(v.kw("transpose_b")))
    bias = v.t("bias")
    if bias is not None:
        out = out + bias.reshape(-1)[: out.shape[-1]] if bias.numel() >= out.shape[-1] else out + bias
    act = v.kw("activation")
    if isinstance(act, str):
        out = apply_activations(out, [act])
    elif act is not None:
        return None  # a ttnn object (UnaryWithParam) we cannot read back reliably
    return out


def _ref_minimal_matmul(v):
    a, w = v.first("input_tensor", "0"), v.first("weight_tensor", "1")
    off = ttnn.experimental.SwigluMode.Off
    if a is None or w is None or v.kw("swiglu_mode", off) != off:
        return None  # swiglu_mode: the gate / up column split is a kernel layout detail, not modelled
    out = a @ w
    bias = v.first("bias_tensor", "bias")
    if bias is not None:
        out = out + bias.reshape(-1)[: out.shape[-1]]
    acts = _acts_of(v.case, "fused_activation")
    return apply_activations(out, acts) if acts else out


def _ref_minimal_matmul_split(v):
    out = _ref_minimal_matmul(v)
    if out is None:
        return None
    return list(torch.chunk(out, int(v.kw("chunks", 1)), dim=int(v.kw("dim", -1))))


# Data movement --------------------------------------------------------------------------------------


def _ref_identity(v):
    return v.first("0", "input_tensor")


def _ref_typecast(v):
    """Value-preserving cast; a float -> integer cast rounds in an op-specific way: not modelled."""
    x = v.first("0", "input_tensor")
    out_dtype = next(
        (
            s["v"]
            for s in list(v.case["args"][1:]) + list(v.case["kwargs"].values())
            if isinstance(s, dict) and s.get("k") == "dtype"
        ),
        None,
    )
    in_dtype = next(iter(_tensor_specs(v.case)))["dtype"]
    if out_dtype in _INT_DTYPES and in_dtype not in _INT_DTYPES:
        return None
    return x


def _ref_concat(v):
    parts = v.tlist("0")
    dim = v.get(1, "dim", 0)
    return torch.cat(parts, dim=int(dim)) if parts and _num(dim) else None


def _ref_slice(v):
    x = v.first("0", "input_tensor")
    starts, ends, steps = v.get(1, "starts"), v.get(2, "ends"), v.get(3, "steps")
    starts, ends = (b.int().tolist() if isinstance(b, torch.Tensor) else b for b in (starts, ends))
    if not isinstance(starts, (list, tuple)) or not isinstance(ends, (list, tuple)) or len(starts) != x.dim():
        return None
    steps = steps if isinstance(steps, (list, tuple)) else [1] * x.dim()
    return x[tuple(slice(s, e, st) for s, e, st in zip(starts, ends, steps))]


def _ref_getitem(v):
    key = v.a(1)
    if isinstance(key, slice):
        key = (key,)
    if not isinstance(key, tuple):
        return None
    return v.t("0")[key]


def _ref_permute(v):
    dims = v.get(1, "dims")
    return v.t("0").permute(*dims) if isinstance(dims, (list, tuple)) else None


def _ref_transpose(v):
    d0, d1 = v.get(1, "dim0"), v.get(2, "dim1")
    return v.t("0").transpose(d0, d1) if _num(d0) and _num(d1) else None


def _ref_reshape(v):
    shape = v.get(1, "shape")
    x = v.t("0")
    if not isinstance(shape, (list, tuple)):
        return None
    shape = list(shape)
    if -1 not in shape and math.prod(shape) != x.numel():
        return None
    return x.reshape(shape)


def _ref_squeeze(v):
    dim = v.get(1, "dim")
    x = v.t("0")
    return x.squeeze(int(dim)) if _num(dim) else x.squeeze()


def _ref_unsqueeze(v):
    return v.t("0").unsqueeze(int(v.get(1, "dim")))


def _ref_unsqueeze_to_4d(v):
    x = v.t("0")
    return x.reshape([1] * (4 - x.dim()) + list(x.shape)) if x.dim() <= 4 else None


def _ref_repeat(v):
    reps = v.get(1, "repeat_dims", v.kw("shape"))
    return v.t("0").repeat(*reps) if isinstance(reps, (list, tuple)) else None


def _ref_repeat_interleave(v):
    reps, dim = v.get(1, "repeats"), v.get(2, "dim")
    if not _num(reps) or not _num(dim):
        return None
    return v.t("0").repeat_interleave(int(reps), dim=int(dim))


def _ref_expand(v):
    shape = v.get(1, "output_shape", v.kw("shape"))
    x = v.t("0")
    if not isinstance(shape, (list, tuple)) or len(shape) != x.dim():
        return None
    return x.expand(*shape).contiguous()


def _ref_split(v):
    size, dim = v.get(1, "split_size"), v.get(2, "dim", 0)
    if not _num(size) or not _num(dim):
        return None
    return list(torch.split(v.t("0"), int(size), dim=int(dim)))


def _ref_chunk(v):
    n, dim = v.get(1, "chunks"), v.get(2, "dim", 0)
    if not _num(n) or not _num(dim):
        return None
    return list(torch.chunk(v.t("0"), int(n), dim=int(dim)))


def _ref_pad(v):
    """ttnn.pad(x, [[before, after], ...], value): pairs align with the TRAILING dims."""
    x, pairs, value = v.t("0"), v.get(1, "padding"), v.get(2, "value", 0)
    if (
        not isinstance(pairs, (list, tuple))
        or not pairs
        or not isinstance(pairs[0], (list, tuple))
        or len(pairs) > x.dim()
    ):
        return None
    flat = []
    for before, after in reversed(pairs):
        flat += [int(before), int(after)]
    return torch.nn.functional.pad(x, flat, value=float(value or 0))


def _ref_tilize_with_val_padding(v):
    """The output's LOGICAL shape is the input's (TilizeWithValPaddingDeviceOperation::compute_output_specs);
    output_tensor_shape only sets the padded shape, which to_torch does not read back."""
    x, shape = v.t("0"), v.get(1, "output_tensor_shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != x.dim():
        return None
    return x


def _ref_untilize_with_unpadding(v):
    x, end = v.t("0"), v.get(1, "output_tensor_end")
    if not isinstance(end, (list, tuple)) or len(end) != x.dim():
        return None
    return x[tuple(slice(0, int(e) + 1) for e in end)]


def _ref_gather(v):
    x, idx, dim = v.t("0"), v.first("index", "2"), v.get(1, "dim")
    return None if idx is None or not _num(dim) else torch.gather(x, int(dim), idx.long())


def _ref_scatter(add):
    def ref(v):
        x, dim = v.t("0"), v.get(1, "dim")
        idx, src = v.first("index", "2"), v.first("src", "3")
        if idx is None or src is None or not _num(dim):
            return None
        src = src[tuple(slice(0, s) for s in idx.shape)]
        if add:
            return x.scatter_add(int(dim), idx.long(), src)
        return x.scatter(int(dim), idx.long(), src)

    return ref


def _ref_fill(v):
    value = v.get(1, "fill_value")
    return None if not _num(value) else torch.full_like(v.t("0"), float(value))


def _shape_arg(v):
    shape = v.get(0, "shape")
    if isinstance(shape, (list, tuple)):
        return list(shape)
    return None


def _ref_full(value_fn):
    def ref(v):
        shape = _shape_arg(v)
        value = value_fn(v)
        if shape is None or not _num(value):
            return None
        return torch.full(shape, float(value))

    return ref


def _ref_full_like(v):
    value = v.get(1, "fill_value")
    return None if not _num(value) else torch.full_like(v.t("0"), float(value))


def _ref_arange(v):
    start, end, step = v.get(0, "start"), v.get(1, "end"), v.get(2, "step", 1)
    if not all(_num(x) for x in (start, end, step)):
        return None
    if "start" not in v._kwargs and "end" not in v._kwargs and end is None:
        start, end = 0, start
    return torch.arange(start, end, step).float()


def _ref_plus_one(v):
    x = v.t("0")
    if v.kw("skip_negative_entries"):
        return torch.where(x < 0, x, x + 1.0)
    return x + 1.0


def _ref_embedding(v):
    ids, table = v.first("0", "input_tensor"), v.first("1", "weight")
    if ids is None or table is None:
        return None
    # embedding.cpp: rank-1 ids -> [S, H], else [ids.shape[0], ids.shape[-1], H] (middle dims must be 1)
    if ids.dim() > 2:
        if ids.numel() != ids.shape[0] * ids.shape[-1]:
            return None
        ids = ids.reshape(ids.shape[0], ids.shape[-1])
    return torch.nn.functional.embedding(ids.long(), table.reshape(-1, table.shape[-1]))


def _ref_fill_cache(v):
    cache, x, idx = v.t("0").clone(), v.t("1"), v.get(2, "batch_idx", 0)
    if not _num(idx) or x.dim() != 4 or x.shape[-2] > cache.shape[-2]:
        return None
    cache[int(idx), :, : x.shape[-2], :] = x[0]
    return cache


def _ref_copy(v):
    return v.t("0")


def _ref_mesh_partition(v):
    """Device d keeps chunk (its index in the cluster group) of the input along ``dim``."""
    x, dim = v.t("0"), v.get(1, "dim")
    group = v.group(v.kw("cluster_axis"))
    if not _num(dim) or x.shape[int(dim)] % len(group):
        return None
    return torch.chunk(x, len(group), dim=int(dim))[group.index(v.dev)]


# Heads ----------------------------------------------------------------------------------------------


def _ref_create_qkv_heads(v):
    """[B, 1, S, (H + 2 KV) * D] -> Q [B, H, S, D], K/V [B, KV, S, D] (no fused kv input, K not transposed)."""
    x = v.t("0")
    heads, kv = v.kw("num_heads"), v.kw("num_kv_heads", v.kw("num_heads"))
    # transpose_k_heads defaults to True (nlp_create_qkv_heads_nanobind.cpp)
    if x.dim() != 4 or not isinstance(heads, int) or v.kw("transpose_k_heads", True) or "1" in v.ctx.per_device:
        return None
    width = x.shape[-1]
    if width % (heads + 2 * kv):
        return None
    d = width // (heads + 2 * kv)
    b, s = x.shape[0], x.shape[2]

    def split(chunk, n):
        return chunk.reshape(b, s, n, d).permute(0, 2, 1, 3)

    return [
        split(x[..., : heads * d], heads),
        split(x[..., heads * d : (heads + kv) * d], kv),
        split(x[..., (heads + kv) * d :], kv),
    ]


def _ref_create_qkv_heads_decode(v):
    """[1, 1, B, (H + 2 KV) * D] -> Q [1, B, H, D], K/V [1, B, KV, D]."""
    x = v.t("0")
    heads, kv = v.kw("num_heads"), v.kw("num_kv_heads", v.kw("num_heads"))
    if x.dim() != 4 or not isinstance(heads, int) or not isinstance(kv, int) or x.shape[-1] % (heads + 2 * kv):
        return None
    d = x.shape[-1] // (heads + 2 * kv)
    b = x.shape[2]
    rows = x[0, 0]
    return [
        rows[:, : heads * d].reshape(1, b, heads, d),
        rows[:, heads * d : (heads + kv) * d].reshape(1, b, kv, d),
        rows[:, (heads + kv) * d :].reshape(1, b, kv, d),
    ]


def _ref_concat_heads(v):
    """[B, H, S, D] -> [B, 1, S, H * D]."""
    x = v.t("0")
    if x.dim() != 4:
        return None
    b, h, s, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, 1, s, h * d)


def _ref_concatenate_heads(v):
    """ttnn.transformer.concatenate_heads: [B, H, S, D] -> [B, S, H * D]."""
    x = v.t("0")
    if x.dim() != 4:
        return None
    b, h, s, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, s, h * d)


def _ref_concat_heads_decode(v):
    """[1, B, H_padded, D] -> [1, 1, B, H * D] (the first num_heads heads)."""
    x, heads = v.t("0"), v.kw("num_heads")
    if x.dim() != 4 or not isinstance(heads, int) or x.shape[2] < heads:
        return None
    b, d = x.shape[1], x.shape[3]
    return x[:, :, :heads, :].reshape(1, 1, b, heads * d)


def _ref_split_qkv_heads(v):
    """[B, S, 3 * H * D] -> Q/K/V [B, H, S, D] (K transposed when transpose_key)."""
    x, heads = v.t("0"), v.kw("num_heads")
    if (
        x.dim() != 3
        or not isinstance(heads, int)
        or "kv_input_tensor" in v.case["kwargs"]
        or v.kw("num_kv_heads") not in (None, heads)
    ):
        return None
    b, s, w = x.shape
    d = w // (3 * heads)
    q, k, val = (t.reshape(b, s, heads, d).permute(0, 2, 1, 3) for t in torch.split(x, heads * d, dim=-1))
    if v.kw("transpose_key", True):
        k = k.transpose(-1, -2)
    return [q, k, val]


# Rotary ---------------------------------------------------------------------------------------------


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_rotary_embedding_llama(v):
    """Meta-format rope: x * cos + (x @ trans) * sin, trans applied per 32-wide tile (prefill only)."""
    if v.kw("is_decode_mode"):
        return None
    x, cos, sin, trans = (v.t(k) for k in ("0", "1", "2", "3"))
    if x.shape[-1] % 32 or cos.shape[-2] != x.shape[-2]:
        return None
    tile = trans.reshape(-1, trans.shape[-2], trans.shape[-1])[0, :32, :32]
    rotation = torch.block_diag(*([tile] * (x.shape[-1] // 32)))
    return x * cos + (x @ rotation) * sin


def _ref_rotary_embedding_hf(v):
    """HF rope (rotate_half), prefill: cos/sin [1, 1, S_max, D] -> the first S rows."""
    if v.kw("is_decode_mode"):
        return None
    x, cos, sin = v.t("0"), v.t("1"), v.t("2")
    s = x.shape[-2]
    if cos.shape[-2] < s:
        return None
    return x * cos[..., :s, :] + _rotate_half(x) * sin[..., :s, :]


def _ref_rotary_embedding(v):
    """ttnn.experimental.rotary_embedding: rotate_half rope; token_index selects one cache row (decode)."""
    x, cos, sin = v.t("0"), v.t("1"), v.t("2")
    token = v.get(3, "token_index")
    if _num(token):
        c, s_ = cos[..., int(token) : int(token) + 1, :], sin[..., int(token) : int(token) + 1, :]
    else:
        n = x.shape[-2]
        if cos.shape[-2] < n:
            return None
        c, s_ = cos[..., :n, :], sin[..., :n, :]
    return x * c + _rotate_half(x) * s_


# Attention ------------------------------------------------------------------------------------------


def _ref_sdpa(v):
    """Prefill SDPA, [B, H, S, D]; GQA by repeating KV heads; causal or full; no mask / window / chunking."""
    q, k, val = v.t("0"), v.t("1"), v.t("2")
    kw = v.case["kwargs"]
    if any(isinstance(kw.get(n), dict) and kw[n].get("k") == "t" for n in ("attention_sink", "cu_window_seqlens")):
        return None
    if v.kw("sliding_window_size") or v.kw("chunk_start_idx"):
        return None
    if q is None or k is None or val is None or q.dim() != 4 or k.dim() != 4 or q.shape[1] % k.shape[1]:
        return None
    rep = q.shape[1] // k.shape[1]
    k, val = k.repeat_interleave(rep, dim=1), val.repeat_interleave(rep, dim=1)
    scale = v.kw("scale")
    scale = float(scale) if _num(scale) else 1.0 / math.sqrt(q.shape[-1])
    causal = bool(v.kw("is_causal", True))
    mask = v.t("attn_mask")
    if mask is not None:
        if causal:
            return None
        mask = mask[..., : q.shape[-2], : k.shape[-2]]  # additive, tile-padded in the record
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, val, attn_mask=mask, is_causal=causal and mask is None, scale=scale
    )
    if v.kw("output_concat_heads"):
        b, h, s_, d = out.shape
        out = out.permute(0, 2, 1, 3).reshape(b, s_, h * d)
    return out


# CCLs -----------------------------------------------------------------------------------------------
# Each device's output from the inputs of every device in its cluster group (``_View.group``).


def _ccl_axis(v):
    return v.kw("cluster_axis")


def _gather(reverse=False):
    def ref(v):
        dim = v.get(1, "dim")
        if not _num(dim) or v.kw("input_batch_index") is not None or v.kw("gathered_dim_size") is not None:
            return None
        group = v.group(_ccl_axis(v))
        if reverse:
            group = list(reversed(group))
        return torch.cat([v.on("0", d) for d in group], dim=int(dim))

    return ref


def _ref_all_reduce(v):
    return sum(v.on("0", d) for d in v.group(_ccl_axis(v)))


def _reduce_scatter(dim_pos):
    def ref(v):
        dim = v.get(dim_pos, "dim")
        if not _num(dim):
            return None
        group = v.group(_ccl_axis(v))
        total = sum(v.on("0", d) for d in group)
        if total.shape[int(dim)] % len(group):
            return None
        return torch.chunk(total, len(group), dim=int(dim))[group.index(v.dev)]

    return ref


_UNARY_TORCH = {
    "ttnn.abs": torch.abs,
    "ttnn.cos": torch.cos,
    "ttnn.sin": torch.sin,
    "ttnn.erf": torch.erf,
    "ttnn.exp": torch.exp,
    "ttnn.expm1": torch.expm1,
    "ttnn.floor": torch.floor,
    "ttnn.log": torch.log,
    "ttnn.neg": torch.neg,
    "ttnn.reciprocal": torch.reciprocal,
    "ttnn.rsqrt": torch.rsqrt,
    "ttnn.sqrt": torch.sqrt,
    "ttnn.square": torch.square,
    "ttnn.tanh": torch.tanh,
    "ttnn.sigmoid": torch.sigmoid,
    "ttnn.silu": torch.nn.functional.silu,
    "ttnn.relu": torch.relu,
    "ttnn.sign": torch.sign,
    "ttnn.isinf": lambda x: torch.isinf(x).float(),
    "ttnn.isnan": lambda x: torch.isnan(x).float(),
    "ttnn.logical_not": lambda x: (x == 0).float(),
}

_BINARY_TORCH = {
    "ttnn.add": lambda a, b, v: a + b,
    "ttnn.add_": lambda a, b, v: a + b,
    "ttnn.subtract": lambda a, b, v: a - b,
    "ttnn.multiply": lambda a, b, v: a * b,
    "ttnn.multiply_": lambda a, b, v: a * b,
    "ttnn.divide": _divide,
    "ttnn.rsub": lambda a, b, v: b - a,
    "ttnn.pow": lambda a, b, v: torch.pow(a, b),
    "ttnn.remainder": lambda a, b, v: torch.remainder(a, b),
    "ttnn.maximum": lambda a, b, v: torch.maximum(a, b),
    "ttnn.minimum": lambda a, b, v: torch.minimum(a, b),
    "ttnn.eq": _bool_out(torch.eq),
    "ttnn.eq_": _bool_out(torch.eq),
    "ttnn.gt": _bool_out(torch.gt),
    "ttnn.ge": _bool_out(torch.ge),
    "ttnn.lt": _bool_out(torch.lt),
    "ttnn.le": _bool_out(torch.le),
    "ttnn.logical_and": _bool_out(lambda a, b: (a != 0) & (b != 0)),
    "ttnn.logical_or": _bool_out(lambda a, b: (a != 0) | (b != 0)),
    "ttnn.bitwise_and": lambda a, b, v: (a.long() & b.long()).float(),
    "ttnn.bitwise_right_shift": lambda a, b, v: (a.long() >> b.long()).float(),
}

GOLDEN = {
    **{op: _unary(fn) for op, fn in _UNARY_TORCH.items()},
    **{op: _binary(fn) for op, fn in _BINARY_TORCH.items()},
    "ttnn.gelu": _ref_gelu,
    "ttnn.clamp": _ref_clamp,
    "ttnn.softcap": _ref_softcap,
    "ttnn.tril": _ref_tri(torch.tril),
    "ttnn.triu": _ref_tri(torch.triu),
    "ttnn.swiglu": _ref_swiglu,
    "ttnn.clamped_silu_glu": _ref_clamped_silu_glu,
    "ttnn.alt_complex_rotate90": _ref_alt_complex_rotate90,
    "ttnn.addcmul": _ref_addcmul,
    "ttnn.lerp": _ref_lerp,
    "ttnn.mac": _eltwise(lambda a, b, c: a * b + c, 3),
    "ttnn.where": _ref_where,
    # reductions
    "ttnn.sum": _reduce(_SUM),
    "ttnn.mean": _reduce(_MEAN),
    "ttnn.max": _reduce(_MAX),
    "ttnn.min": _reduce(_MIN),
    "ttnn.cumsum": _ref_cumsum,
    "ttnn.experimental.fast_reduce_nc": _ref_fast_reduce_nc,
    "ttnn.softmax": _ref_softmax,
    # norms
    "ttnn.rms_norm": _ref_rms_norm,
    "ttnn.layer_norm": _ref_layer_norm,
    "ttnn.group_norm": _ref_group_norm,
    # matmul
    "ttnn.matmul": _ref_matmul,
    "ttnn.linear": _ref_matmul,
    "ttnn.experimental.minimal_matmul": _ref_minimal_matmul,
    "ttnn.experimental.minimal_matmul_split": _ref_minimal_matmul_split,
    # data movement / creation
    "ttnn.to_memory_config": _ref_identity,
    "ttnn.to_layout": _ref_identity,
    "ttnn.sharded_to_interleaved": _ref_identity,
    "ttnn.interleaved_to_sharded": _ref_identity,
    "ttnn.reshard": _ref_identity,
    "ttnn.clone": _ref_identity,
    "ttnn.reallocate": _ref_identity,
    "ttnn.tilize": _ref_identity,
    "ttnn.tilize_with_zero_padding": _ref_identity,
    "ttnn.untilize": _ref_identity,
    "ttnn.typecast": _ref_typecast,
    "ttnn.copy": _ref_copy,
    "ttnn.concat": _ref_concat,
    "ttnn.slice": _ref_slice,
    "ttnn.Tensor.__getitem__": _ref_getitem,
    "ttnn.permute": _ref_permute,
    "ttnn.transpose": _ref_transpose,
    "ttnn.reshape": _ref_reshape,
    "ttnn.view": _ref_reshape,
    "ttnn.experimental.view": _ref_reshape,
    "ttnn.squeeze": _ref_squeeze,
    "ttnn.unsqueeze": _ref_unsqueeze,
    "ttnn.unsqueeze_to_4D": _ref_unsqueeze_to_4d,
    "ttnn.repeat": _ref_repeat,
    "ttnn.repeat_interleave": _ref_repeat_interleave,
    "ttnn.expand": _ref_expand,
    "ttnn.split": _ref_split,
    "ttnn.chunk": _ref_chunk,
    "ttnn.pad": _ref_pad,
    "ttnn.tilize_with_val_padding": _ref_tilize_with_val_padding,
    "ttnn.untilize_with_unpadding": _ref_untilize_with_unpadding,
    "ttnn.gather": _ref_gather,
    "ttnn.scatter": _ref_scatter(add=False),
    "ttnn.scatter_add": _ref_scatter(add=True),
    "ttnn.fill": _ref_fill,
    "ttnn.full": _ref_full(lambda v: v.get(1, "fill_value")),
    "ttnn.moreh_full": _ref_full(lambda v: v.get(1, "fill_value")),
    "ttnn.zeros": _ref_full(lambda v: 0.0),
    "ttnn.ones": _ref_full(lambda v: 1.0),
    "ttnn.full_like": _ref_full_like,
    "ttnn.zeros_like": lambda v: torch.zeros_like(v.t("0")),
    "ttnn.arange": _ref_arange,
    "ttnn.plus_one": _ref_plus_one,
    "ttnn.embedding": _ref_embedding,
    "ttnn.fill_cache": _ref_fill_cache,
    "ttnn.mesh_partition": _ref_mesh_partition,
    # heads / rotary / attention
    "ttnn.experimental.nlp_create_qkv_heads": _ref_create_qkv_heads,
    "ttnn.experimental.nlp_create_qkv_heads_decode": _ref_create_qkv_heads_decode,
    "ttnn.experimental.nlp_concat_heads": _ref_concat_heads,
    "ttnn.experimental.nlp_concat_heads_decode": _ref_concat_heads_decode,
    "ttnn.transformer.concatenate_heads": _ref_concatenate_heads,
    "ttnn.transformer.split_query_key_value_and_split_heads": _ref_split_qkv_heads,
    "ttnn.experimental.rotary_embedding_llama": _ref_rotary_embedding_llama,
    "ttnn.experimental.rotary_embedding_hf": _ref_rotary_embedding_hf,
    "ttnn.experimental.rotary_embedding": _ref_rotary_embedding,
    "ttnn.transformer.scaled_dot_product_attention": _ref_sdpa,
    # CCLs (per device, over the cluster group)
    "ttnn.all_gather": _gather(),
    "ttnn.experimental.all_gather_async": _gather(),
    "ttnn.experimental.all_gather_async_reversed": _gather(reverse=True),
    "ttnn.experimental.high_bw_all_gather": _gather(),
    "ttnn.all_reduce": _ref_all_reduce,
    "ttnn.experimental.all_reduce_async": _ref_all_reduce,
    "ttnn.reduce_scatter": _reduce_scatter(1),
    "ttnn.experimental.reduce_scatter_minimal_async": _reduce_scatter(1),
    "ttnn.experimental.reduce_scatter_minimal_direct": _reduce_scatter(1),
    "ttnn.experimental.llama_reduce_scatter": _reduce_scatter(2),
}


# =============================================================================
# CNN references (fork of the panoptic-deeplab suite; ttnn takes NHWC, flattened or 4D)
# =============================================================================


def _pair(value):
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(x, int) for x in value):
        return tuple(value)
    return None


def _nchw(x, n, h, w):
    if x is None or x.numel() % (n * h * w):
        return None
    return x.reshape(n, h, w, -1).permute(0, 3, 1, 2)


def _flat_nhwc(y):
    """NCHW -> [1, 1, N*H*W, C], the layout the sliding-window ops return."""
    return y.permute(0, 2, 3, 1).reshape(1, 1, -1, y.shape[1])


def _geometry(case, h_key, w_key, c_key):
    n, h, w, c = (_lit(case, k) for k in ("batch_size", h_key, w_key, c_key))
    kernel, stride = _pair(_lit(case, "kernel_size")), _pair(_lit(case, "stride") or 1)
    pre_pad, padding = _conv_padding(case)
    dilation = _pair(_lit(case, "dilation") or 1)
    if None in (n, h, w, c, kernel, stride, padding, dilation):
        return None
    return n, h, w, c, kernel, stride, (pre_pad, padding), dilation


def _conv_activation(y, case):
    act = ((case["kwargs"].get("conv_config") or {}).get("fields") or {}).get("activation")
    if act is None:
        return y
    if isinstance(act, str):
        m = _UWP_RE.match(act)
        act = m.group(1) if m else act
    return apply_activations(y, [act])


def _conv_padding(case):
    """(F.pad argument or None, symmetric (h, w) padding): ttnn also takes (top, bottom, left, right)."""
    padding = _lit(case, "padding") or 0
    if isinstance(padding, (list, tuple)) and len(padding) == 4:
        top, bottom, left, right = (int(p) for p in padding)
        return (left, right, top, bottom), (0, 0)
    return None, _pair(padding)


def _ref_conv2d(v):
    geom = _geometry(v.case, "input_height", "input_width", "in_channels")
    weight = v.t("weight_tensor")
    if geom is None or weight is None or weight.dim() != 4:
        return None
    n, h, w, c, _, stride, (pre_pad, padding), dilation = geom
    x = _nchw(v.first("input_tensor", "0"), n, h, w)
    if x is None or x.shape[1] < c:
        return None
    x = x[:, :c] if pre_pad is None else torch.nn.functional.pad(x[:, :c], pre_pad)
    bias = v.t("bias_tensor")
    y = torch.nn.functional.conv2d(
        x,
        weight,
        None if bias is None else bias.reshape(-1),
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=_lit(v.case, "groups") or 1,
    )
    y = _conv_activation(y, v.case)
    return None if y is None else _flat_nhwc(y)


def _ref_conv1d(v):
    case = v.case
    n, length, c = _lit(case, "batch_size"), _lit(case, "input_length"), _lit(case, "in_channels")
    weight, x = v.t("weight_tensor"), v.first("input_tensor", "0")
    k, stride, pad, dil = (
        _lit(case, "kernel_size"),
        _lit(case, "stride") or 1,
        _lit(case, "padding") or 0,
        _lit(case, "dilation") or 1,
    )
    if (
        None in (n, length, c, weight, x)
        or not all(isinstance(q, int) for q in (k, stride, pad, dil))
        or x.numel() % (n * length)
    ):
        return None
    x = x.reshape(n, length, -1).permute(0, 2, 1)[:, :c]
    bias = v.t("bias_tensor")
    y = torch.nn.functional.conv1d(
        x,
        weight,
        None if bias is None else bias.reshape(-1),
        stride=stride,
        padding=pad,
        dilation=dil,
        groups=_lit(case, "groups") or 1,
    )
    y = _conv_activation(y, case)
    return None if y is None else y.permute(0, 2, 1).reshape(1, 1, -1, y.shape[1])


def _ref_max_pool2d(v):
    geom = _geometry(v.case, "input_h", "input_w", "channels")
    if geom is None:
        return None
    n, h, w, _, kernel, stride, (pre_pad, padding), dilation = geom
    x = _nchw(v.first("input_tensor", "0"), n, h, w)
    if x is None or pre_pad is not None:
        return None
    y = torch.nn.functional.max_pool2d(
        x, kernel, stride=stride, padding=padding, dilation=dilation, ceil_mode=bool(_lit(v.case, "ceil_mode"))
    )
    return _flat_nhwc(y)


def _ref_avg_pool2d(v):
    case = v.case
    n, h, w, c = (_lit(case, k) for k in ("batch_size", "input_h", "input_w", "channels"))
    kernel, stride = _pair(_lit(case, "kernel_size")), _pair(_lit(case, "stride") or 1)
    padding = _lit(case, "padding") or 0
    if isinstance(padding, (list, tuple)) and len(padding) == 4:
        if padding[0] != padding[1] or padding[2] != padding[3]:
            return None
        padding = (padding[0], padding[2])
    padding = _pair(padding)
    if None in (n, h, w, c, kernel, stride, padding) or _lit(case, "divisor_override") is not None:
        return None
    x = _nchw(v.first("input_tensor", "0"), n, h, w)
    if x is None:
        return None
    cip = _lit(case, "count_include_pad")
    y = torch.nn.functional.avg_pool2d(
        x,
        kernel,
        stride=stride,
        padding=padding,
        ceil_mode=bool(_lit(case, "ceil_mode")),
        count_include_pad=True if cip is None else bool(cip),
    )
    return _flat_nhwc(y)


def _ref_upsample(v):
    """Nearest-neighbour upsampling of [N, H, W, C]."""
    x = v.first("0", "input_tensor")
    scale = _pair(v.get(1, "scale_factor"))
    if x is None or x.dim() != 4 or scale is None or (v.kw("mode") or "nearest") != "nearest":
        return None
    return x.repeat_interleave(scale[0], dim=1).repeat_interleave(scale[1], dim=2)


GOLDEN.update(
    {
        "ttnn.conv2d": _ref_conv2d,
        "ttnn.conv1d": _ref_conv1d,
        "ttnn.max_pool2d": _ref_max_pool2d,
        "ttnn.avg_pool2d": _ref_avg_pool2d,
        "ttnn.upsample": _ref_upsample,
    }
)


# =============================================================================
# Consistency checks (ops whose exact result is legitimately ambiguous)
# =============================================================================
# argmax / topk on random bf16 data tie often enough that torch's index and the op's index can both be
# right and differ. So the check is that the RETURNED index points at a value equal to the true extreme.


def _check_argmax(v, outs):
    x, dim = v.t("0"), v.get(1, "dim")
    if not outs or not _num(dim):
        return
    dim = int(dim) % x.dim()
    idx = outs[0].reshape(-1)[: x.numel() // x.shape[dim]].long()
    rows = x.movedim(dim, -1).reshape(-1, x.shape[dim])
    assert idx.numel() == rows.shape[0], f"argmax returned {idx.numel()} indices for {rows.shape[0]} rows"
    assert bool(((idx >= 0) & (idx < rows.shape[1])).all()), "argmax returned an out-of-range index"
    got = rows.gather(1, idx[:, None])[:, 0]
    want = rows.amax(1)
    assert torch.equal(got, want), f"argmax: {int((got != want).sum())} row(s) index a non-maximal value"


def _check_topk(v, outs):
    x, k = v.t("0"), v.get(1, "k")
    if len(outs) < 2 or not _num(k) or int(v.get(2, "dim", -1)) % x.dim() != x.dim() - 1:
        return
    k = int(k)
    largest = v.kw("largest", True) is not False
    want = torch.topk(x, k, dim=-1, largest=largest, sorted=True).values
    values = outs[0].reshape(-1, outs[0].shape[-1])[: want.numel() // k, :k].reshape(want.shape)
    idx = outs[1].reshape(-1, outs[1].shape[-1])[: want.numel() // k, :k].reshape(want.shape).long()
    srt = values.sort(dim=-1, descending=largest).values
    assert torch.equal(srt, want), "topk: returned values are not the k extreme values"
    assert bool(((idx >= 0) & (idx < x.shape[-1])).all()), "topk returned an out-of-range index"
    assert torch.equal(x.gather(-1, idx), values), "topk: an index does not point at its returned value"


CONSISTENCY = {"ttnn.argmax": _check_argmax, "ttnn.topk": _check_topk}


# =============================================================================
# Postconditions (in-place ops: the effect is in an argument, not a returned tensor)
# =============================================================================


def _paged_write_region(ctx, op_name, cache_shape, update_shape):
    """Mask of the cache cells the write must touch (page table + positions are generated here), or None."""
    if len(cache_shape) != 4 or len(update_shape) != 4 or update_shape[3] != cache_shape[3]:
        return None
    n_pages, cache_heads, block, _ = cache_shape
    mask = torch.zeros(cache_shape, dtype=torch.bool)
    page_table = ctx.torch_inputs.get(
        "page_table", ctx.torch_inputs.get("2") if op_name.endswith("fill_cache") else None
    )

    if not op_name.endswith("fill_cache"):
        positions = ctx.torch_inputs.get("update_idxs_tensor")
        batch, heads = update_shape[1], update_shape[2]
        if positions is None or heads > cache_heads:
            return None
        positions = positions.reshape(-1)
        for user in range(batch):
            pos = int(positions[min(user, positions.numel() - 1)])
            if page_table is None:
                if user >= n_pages or pos >= block:
                    return None
                mask[user, :heads, pos, :] = True
                continue
            table = page_table.reshape(batch, -1) if page_table.numel() % batch == 0 else None
            if table is None or pos // block >= table.shape[1]:
                return None
            page = int(table[user, pos // block])
            if not 0 <= page < n_pages:
                return None
            mask[page, :heads, pos % block, :] = True
        return mask

    if page_table is None or page_table.dim() != 2:
        return None
    user = _lit(ctx.case, "batch_idx", 0) or 0
    heads, seq = update_shape[1], update_shape[2]
    if heads > cache_heads or user >= page_table.shape[0]:
        return None
    for start in range(0, seq, block):
        b = start // block
        if b >= page_table.shape[1]:
            return None
        page = int(page_table[user, b])
        if not 0 <= page < n_pages:
            return None
        mask[page, :heads, : min(block, seq - start), :] = True
    return mask


def _check_one_cache(ctx, args, cache_pos, update_pos):
    op_name, case = ctx.op_name, ctx.case
    cache_shape, update_shape = case["args"][cache_pos]["shape"], case["args"][update_pos]["shape"]
    for dev, host in enumerate(U.device_shards(args[cache_pos], ctx.mesh_device)):
        host = host.reshape(-1)[: _numel(cache_shape)].reshape(cache_shape)
        hits = (host - CACHE_SENTINEL).abs() <= _CACHE_SENTINEL_TOL
        region = _paged_write_region(ctx, op_name, cache_shape, update_shape)
        if region is None:
            want = _numel(update_shape) if op_name.endswith("fill_cache") else 1
            assert (
                int(hits.sum()) >= want
            ), f"{op_name} device {dev}: cache arg {cache_pos} holds {int(hits.sum())} written value(s), expected >= {want}"
            continue
        inside, outside, want = int((hits & region).sum()), int((hits & ~region).sum()), int(region.sum())
        assert (
            inside == want
        ), f"{op_name} device {dev}: {inside} of {want} cells the page table maps hold the written value"
        assert outside == 0, f"{op_name} device {dev}: {outside} written value(s) landed outside the mapped region"


def _check_cache_written(ctx, args, out):
    _check_one_cache(ctx, args, 0, 1)
    if ctx.op_name.endswith("paged_fused_update_cache"):
        _check_one_cache(ctx, args, 2, 3)


def _check_copied(ctx, args, out):
    """ttnn.copy(src, dst): dst holds src afterwards."""
    src = ctx.per_device["0"]
    for dev, got in enumerate(U.device_shards(args[1], ctx.mesh_device)):
        U.assert_exact(src[min(dev, len(src) - 1)], got, "ttnn.copy destination")


POSTCONDITION = {
    "ttnn.experimental.paged_update_cache": _check_cache_written,
    "ttnn.experimental.paged_fused_update_cache": _check_cache_written,
    "ttnn.experimental.paged_fill_cache": _check_cache_written,
    "ttnn.copy": _check_copied,
}


# =============================================================================
# Exactness and PCC floors
# =============================================================================

# Ops whose output must hold exactly the input values (data movement, creation, comparisons, integer ops).
LOSSLESS = frozenset(
    {
        "ttnn.to_memory_config",
        "ttnn.to_layout",
        "ttnn.sharded_to_interleaved",
        "ttnn.interleaved_to_sharded",
        "ttnn.reshard",
        "ttnn.clone",
        "ttnn.reallocate",
        "ttnn.copy",
        "ttnn.tilize",
        "ttnn.tilize_with_zero_padding",
        "ttnn.tilize_with_val_padding",
        "ttnn.untilize",
        "ttnn.untilize_with_unpadding",
        "ttnn.typecast",
        "ttnn.concat",
        "ttnn.slice",
        "ttnn.Tensor.__getitem__",
        "ttnn.permute",
        "ttnn.transpose",
        "ttnn.reshape",
        "ttnn.view",
        "ttnn.experimental.view",
        "ttnn.squeeze",
        "ttnn.unsqueeze",
        "ttnn.unsqueeze_to_4D",
        "ttnn.repeat",
        "ttnn.repeat_interleave",
        "ttnn.expand",
        "ttnn.split",
        "ttnn.chunk",
        "ttnn.pad",
        "ttnn.gather",
        "ttnn.scatter",
        "ttnn.fill",
        "ttnn.full",
        "ttnn.moreh_full",
        "ttnn.zeros",
        "ttnn.ones",
        "ttnn.full_like",
        "ttnn.zeros_like",
        "ttnn.arange",
        "ttnn.plus_one",
        "ttnn.embedding",
        "ttnn.fill_cache",
        "ttnn.mesh_partition",
        "ttnn.experimental.nlp_create_qkv_heads",
        "ttnn.experimental.nlp_create_qkv_heads_decode",
        "ttnn.experimental.nlp_concat_heads",
        "ttnn.experimental.nlp_concat_heads_decode",
        "ttnn.transformer.concatenate_heads",
        "ttnn.transformer.split_query_key_value_and_split_heads",
        "ttnn.all_gather",
        "ttnn.experimental.all_gather_async",
        "ttnn.experimental.all_gather_async_reversed",
        "ttnn.experimental.high_bw_all_gather",
        "ttnn.eq",
        "ttnn.eq_",
        "ttnn.gt",
        "ttnn.ge",
        "ttnn.lt",
        "ttnn.le",
        "ttnn.logical_and",
        "ttnn.logical_or",
        "ttnn.logical_not",
        "ttnn.isinf",
        "ttnn.isnan",
        "ttnn.bitwise_and",
        "ttnn.bitwise_right_shift",
        "ttnn.tril",
        "ttnn.triu",
        "ttnn.max",
        "ttnn.min",
        "ttnn.neg",
        "ttnn.abs",
        "ttnn.relu",
        "ttnn.sign",
    }
)

# Integer arithmetic is exact when every tensor is an integer.
_EXACT_WHEN_INT = frozenset(
    {"ttnn.add", "ttnn.subtract", "ttnn.multiply", "ttnn.cumsum", "ttnn.sum", "ttnn.scatter_add", "ttnn.where"}
)

# Ops that re-pack a block-float (MX) output through the packer rather than copying its tiles.
_TILE_COPY_OPS = frozenset(
    {
        "ttnn.to_memory_config",
        "ttnn.sharded_to_interleaved",
        "ttnn.interleaved_to_sharded",
        "ttnn.reshard",
        "ttnn.clone",
        "ttnn.reallocate",
        "ttnn.copy",
        "ttnn.all_gather",
        "ttnn.experimental.all_gather_async",
        "ttnn.experimental.all_gather_async_reversed",
        "ttnn.experimental.high_bw_all_gather",
        "ttnn.mesh_partition",
    }
)

_EXACT_INTO = {
    "FLOAT32": {"FLOAT32"},
    "BFLOAT16": {"BFLOAT16", "FLOAT32"},
    "MXFP8_E4M3": {"MXFP8_E4M3", "BFLOAT16", "FLOAT32"},
    "BFLOAT8_B": {"BFLOAT8_B", "BFLOAT16", "FLOAT32"},
    "BFLOAT4_B": {"BFLOAT4_B", "BFLOAT8_B", "BFLOAT16", "FLOAT32"},
}


def _dtype_name(dtype):
    for name, tt in DTYPE.items():
        if tt == dtype:
            return name
    return str(dtype)


def _is_exact(op_name, case, out_dtype):
    in_dtypes = [s["dtype"] for s in _tensor_specs(case)]
    out_name = _dtype_name(out_dtype)
    if op_name in _EXACT_WHEN_INT:
        return bool(in_dtypes) and all(d in _INT_DTYPES for d in in_dtypes) and out_name in _INT_DTYPES
    if op_name not in LOSSLESS:
        return False
    if out_name in _MX_DTYPES and op_name not in _TILE_COPY_OPS:
        return False
    for d in in_dtypes:
        if d in _INT_DTYPES:
            if (
                out_name not in _INT_DTYPES
                and out_name not in ("FLOAT32",)
                and op_name not in ("ttnn.embedding", "ttnn.gather", "ttnn.scatter")
            ):
                return False
            continue
        if out_name in _INT_DTYPES:
            continue  # comparisons / isinf on float input -> integer 0/1
        if out_name not in _EXACT_INTO.get(d, ()):
            return False
    return True


_DEFAULT_PCC = 0.999
_APPROX_PCC = 0.99
_DEEP_K, _DEEP_K_PCC = 4096, 0.98
_MX_PCC = 0.99

_APPROX_OPS = frozenset(
    {
        "ttnn.matmul",
        "ttnn.linear",
        "ttnn.experimental.minimal_matmul",
        "ttnn.experimental.minimal_matmul_split",
        "ttnn.conv2d",
        "ttnn.conv1d",
        "ttnn.avg_pool2d",
        "ttnn.rms_norm",
        "ttnn.layer_norm",
        "ttnn.group_norm",
        "ttnn.softmax",
        "ttnn.transformer.scaled_dot_product_attention",
        "ttnn.experimental.rotary_embedding",
        "ttnn.experimental.rotary_embedding_hf",
        "ttnn.experimental.rotary_embedding_llama",
        "ttnn.sum",
        "ttnn.mean",
        "ttnn.cumsum",
        "ttnn.experimental.fast_reduce_nc",
        "ttnn.all_reduce",
        "ttnn.experimental.all_reduce_async",
        "ttnn.reduce_scatter",
        "ttnn.experimental.reduce_scatter_minimal_async",
        "ttnn.experimental.reduce_scatter_minimal_direct",
        "ttnn.experimental.llama_reduce_scatter",
        "ttnn.exp",
        "ttnn.expm1",
        "ttnn.log",
        "ttnn.erf",
        "ttnn.gelu",
        "ttnn.silu",
        "ttnn.sigmoid",
        "ttnn.tanh",
        "ttnn.cos",
        "ttnn.sin",
        "ttnn.sqrt",
        "ttnn.rsqrt",
        "ttnn.reciprocal",
        "ttnn.divide",
        "ttnn.pow",
        "ttnn.softcap",
        "ttnn.swiglu",
        "ttnn.clamped_silu_glu",
        "ttnn.remainder",
        "ttnn.addcmul",
        "ttnn.lerp",
        "ttnn.mac",
    }
)
_DEEP_OPS = frozenset(
    {
        "ttnn.matmul",
        "ttnn.linear",
        "ttnn.experimental.minimal_matmul",
        "ttnn.experimental.minimal_matmul_split",
        "ttnn.sum",
        "ttnn.mean",
        "ttnn.cumsum",
    }
)


def _has_mx(case):
    if any(s["dtype"] in _MX_DTYPES for s in _tensor_specs(case)):
        return True
    for spec in list(case["args"]) + list(case["kwargs"].values()):
        if isinstance(spec, dict) and spec.get("k") == "dtype" and spec.get("v") in _MX_DTYPES:
            return True
    return any((o or {}).get("dtype") in _MX_DTYPES for o in case.get("outs") or [])


def golden_pcc(case, op_name):
    """PCC floor: 0.999; 0.99 for approximating ops; 0.98 deep reductions; 0.99 with MXFP8 anywhere."""
    floors = [_DEFAULT_PCC]
    if op_name in _APPROX_OPS:
        floors.append(_APPROX_PCC)
    if _has_mx(case):
        floors.append(_MX_PCC)
    if op_name in _DEEP_OPS:
        specs = list(_tensor_specs(case))
        if specs and specs[0]["shape"] and specs[0]["shape"][-1] >= _DEEP_K:
            floors.append(_DEEP_K_PCC)
    return min(floors)


# =============================================================================
# Record adaptations (arguments the static analysis could not record)
# =============================================================================
#
# Models pass CCL semaphores, the mesh device and core offsets through manager objects
# (``ccl_manager.get_*_semaphore()``) that static analysis cannot see, so most CCL records omit REQUIRED
# arguments. They are filled in here, by keyword, only when the record has no value for them.


def _sems(n):
    return lambda ctx, args, kwargs: [_semaphore(ctx) for _ in range(n)]


def _sem1(ctx, args, kwargs):
    return _semaphore(ctx)


def _np_sems(ctx, args, kwargs):
    """neighbor_pad_async: one semaphore per padded dim (the length of the padding lists)."""
    left = args[2] if len(args) > 2 else kwargs.get("padding_left")
    return [_semaphore(ctx) for _ in range(len(left) if isinstance(left, (list, tuple)) else 1)]


def _mesh(ctx, args, kwargs):
    return ctx.mesh_device


def _last_row_offset(ctx, args, kwargs):
    """The fused CCL's own cores: the row after the matmul grid, else the device's last row."""
    gx, gy = _grid(ctx.mesh_device)
    return ttnn.CoreCoord(0, gy - 1)


def _qkv_exchange_buffer(ctx, args, kwargs):
    """qkv_causal_conv1d_silu_with_carry's persistent fabric landing buffer (glm53 ttkda/kda.py:_HistoryExchange):
    [1, 15 (qkv_conv::exchange_rows), Q+K+V] bf16 ROW_MAJOR DRAM, zeros."""
    channels = sum(int(w) for w in args[6:9])
    buf = ttnn.zeros(
        (1, 15, channels),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=ctx.mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ctx.keepalive.append(buf)
    return buf


def _qkv_exchange_semaphores(ctx, args, kwargs):
    """Its 4 global semaphores (qkv_causal_conv1d_silu.cpp:134-150) on the exchange core, in L1_SMALL when the
    mesh has one (as _HistoryExchange.allocate does: a fabric mux may overwrite raw L1 below it)."""
    mod = ttnn._ttnn.operations.experimental
    if quasar_copies_enabled():
        mod = mod.quasar
    core = mod.kda.qkv_causal_conv1d_silu_exchange_core(ctx.mesh_device.compute_with_storage_grid_size())
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)})
    buffer_type = ttnn.BufferType.L1_SMALL if U.L1_SMALL_SIZE > 0 else ttnn.BufferType.L1
    sems = [ttnn.create_global_semaphore(ctx.mesh_device, cores, 0, buffer_type) for _ in range(4)]
    ctx.keepalive.extend(sems)
    return sems


def _gathered_kv(index):
    """Ring SDPA's persistent all-gather landing buffer for the local K (index 1) or V (index 2): that tensor's
    shape with the gather dim times the ring size, same dtype, TILE DRAM interleaved, replicated (zeros). The
    validate (ring_joint_sdpa_device_operation.cpp:158-217) requires exactly that; the models get it from
    ccl_manager.get_ag_ping_pong_buffer, which static analysis records as a placeholder string."""

    def build(ctx, args, kwargs):
        src = args[index]
        dim = int(kwargs.get("dim", 2))
        axis = int(kwargs.get("cluster_axis", 1))
        ring = int(tuple(ctx.mesh_device.shape)[axis])
        shape = list(ctx.case["args"][index]["shape"])
        shape[dim] *= ring
        buf = ttnn.zeros(
            shape,
            dtype=src.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=ctx.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ctx.keepalive.append(buf)
        return buf

    return build


# create_stats_buffer keyword arguments each DiT fused norm passes through (their nanobind signatures)
_DIT_STATS_KWARGS = {
    "rmsnorm": ("num_heads_per_device", "per_head_norm", "weight", "transformation_mat", "rope_cos", "rope_sin"),
    "layernorm": ("num_heads_per_device", "weight", "transformation_mat", "rope_cos", "rope_sin"),
    "groupnorm": (),
}


def _dit_stats_buffer(ctx, args, kwargs):
    """The DiT fused norms' persistent stats DRAM scratch, required on the all-gather path (TP>1, whole-row norm:
    dit_fused_distributed_rmsnorm_device_operation.cpp:38-44). Models allocate it with the op's
    *_create_stats_buffer (recorded as the placeholder 'stats buffer (create_stats_buffer)', which resolves to
    None); that helper returns None where the op needs none."""
    kind = ctx.op_name.rsplit("_", 1)[-1]
    create = getattr(ttnn.experimental, f"dit_fused_distributed_{kind}_create_stats_buffer")
    names = ("input_tensor", "num_groups", "cluster_axis") if kind == "groupnorm" else ("input_tensor", "cluster_axis")
    vals = [args[i] if i < len(args) else kwargs.get(n) for i, n in enumerate(names)]
    if kind == "groupnorm":
        return create(*vals, ctx.mesh_device)
    extra = {n: kwargs[n] for n in _DIT_STATS_KWARGS[kind] if kwargs.get(n) is not None}
    if kwargs.get("num_preferred_links") is not None:
        extra["num_links"] = kwargs["num_preferred_links"]
    if kwargs.get("row_capacity") is not None:
        extra["row_capacity"] = kwargs["row_capacity"]
    buf = create(*vals, ctx.mesh_device, **extra)
    if buf is not None:
        ctx.keepalive.append(buf)
    return buf


_AG2 = {"multi_device_global_semaphore": _sems(2)}
_DIT_NORM = {**_AG2, "mesh_device": _mesh, "persistent_output_buffer": _dit_stats_buffer}
_RING_SDPA = (
    {
        **_AG2,
        "mesh_device": _mesh,
        "persistent_output_buffer_k": _gathered_kv(1),
        "persistent_output_buffer_v": _gathered_kv(2),
    },
    6,
)
_RS3 = {"multi_device_global_semaphore": _sems(3)}

# op -> {kwarg: builder(ctx, args, kwargs)}; positional index the kwarg would occupy, to not double-pass it.
REQUIRED_ARGS = {
    "ttnn.experimental.all_gather_async": (_AG2, 2),
    "ttnn.experimental.all_gather_async_reversed": (_AG2, 2),
    "ttnn.experimental.reduce_scatter_minimal_async": (_RS3, 3),
    "ttnn.experimental.all_gather_minimal_matmul_async": (_AG2, 2),
    "ttnn.experimental.strided_all_gather_minimal_matmul_async": (_AG2, 4),
    "ttnn.experimental.all_gather_matmul_async": (_AG2, 3),
    "ttnn.experimental.minimal_matmul_strided_reduce_scatter_async": (
        {**_RS3, "reduce_scatter_core_grid_offset": _last_row_offset},
        3,
    ),
    "ttnn.experimental.dit_fused_distributed_rmsnorm": (_DIT_NORM, 3),
    "ttnn.experimental.dit_fused_distributed_layernorm": (_DIT_NORM, 3),
    "ttnn.experimental.dit_fused_distributed_groupnorm": (_DIT_NORM, 4),
    "ttnn.experimental.neighbor_pad_async": ({"neighbor_semaphore": _np_sems, "barrier_semaphore": _np_sems}, 6),
    "ttnn.experimental.neighbor_pad_halo": (
        {"h_neighbor_semaphore": _sem1, "barrier_semaphore": _sem1, "w_neighbor_semaphore": _sem1},
        2,
    ),
    "ttnn.transformer.ring_joint_scaled_dot_product_attention": _RING_SDPA,
    "ttnn.transformer.sparse_ring_sdpa": _RING_SDPA,
    "ttnn.experimental.kda.qkv_causal_conv1d_silu_with_carry": (
        {"exchange_buffer": _qkv_exchange_buffer, "exchange_semaphores": _qkv_exchange_semaphores},
        9,
    ),
}


def _inject_required(op_name, args, kwargs, ctx):
    table = REQUIRED_ARGS.get(op_name)
    if table is None:
        return
    builders, first_pos = table
    if len(args) > first_pos:
        return  # the record passed them positionally
    for name, build in builders.items():
        if kwargs.get(name) is None:  # absent, or a placeholder the resolver maps to None
            kwargs[name] = build(ctx, args, kwargs)


_COMMUTATIVE_SCALAR_FIRST = frozenset({"ttnn.add", "ttnn.multiply", "ttnn.mul"})


def _adapt_case(op_name, case):
    """Record-shape fixes applied before materialization (returns a copy when it changes anything)."""
    kwargs = case["kwargs"]
    args = case["args"]
    if (
        op_name in _COMMUTATIVE_SCALAR_FIRST
        and len(args) == 2
        and args[0].get("k") == "lit"
        and isinstance(args[0].get("v"), (int, float))
        and args[1].get("k") == "t"
    ):
        # ``1.0 + x`` records as add(1.0, x); the binding takes the tensor first, and the program is the same
        case = copy.deepcopy(case)
        case["args"] = [case["args"][1], case["args"][0]]
        kwargs = case["kwargs"]
    if op_name.endswith("slice_write") and len(args) == 2 and {"begins", "ends"} <= set(kwargs):
        # slice_write(input, output, start, end, step) is positional (minimax_h3 calls it so); the record spells
        # the bounds as begins/ends placeholders. Write the whole input at the origin of the output, step 1.
        case = copy.deepcopy(case)
        shape = list(case["args"][0]["shape"])
        for name in ("begins", "ends"):
            case["kwargs"].pop(name)
        case["args"] += [{"k": "lit", "v": v} for v in ([0] * len(shape), shape, [1] * len(shape))]
        kwargs = case["kwargs"]
    if "mmrs_params" in kwargs:
        # minimal_matmul_strided_reduce_scatter_async has no mmrs_params kwarg: the record carries the
        # model's FusedMMRSConfig; its real fields are kwargs of the op (blocking is a model-side table).
        case = copy.deepcopy(case)
        params = case["kwargs"].pop("mmrs_params")
        for name, value in (params.get("fields") or {}).items():
            if name not in _CFG_NOTE_FIELDS:
                case["kwargs"].setdefault(name, {"k": "lit", "v": value})
    return case


def _notes_only_cfg(spec):
    """A program config the record names only by a note ('prefetcher ring config'): use the op default."""
    if not isinstance(spec, dict) or spec.get("k") != "cfg" or _is_compute_kernel_config(spec.get("kind", "")):
        return False
    fields = spec.get("fields") or {}
    return bool(fields) and set(fields) <= _CFG_NOTE_FIELDS


# Per-arch adaptation hooks: op -> fn(args, kwargs, ctx) run right before the call. Empty by default; the
# place to put a Quasar-only argument adjustment (QUASAR_MAX_TOKENS-style caps, compute-config overrides)
# without touching the generated tests. Keep each entry commented with why.
ARCH_ADAPTERS: dict = {}


# =============================================================================
# Output checks
# =============================================================================


def _output_tensors(out):
    """Every returned tensor, depth first (the order outs are recorded in)."""
    if isinstance(out, ttnn.Tensor):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for item in out for t in _output_tensors(item)]
    return []


_OUTPUT_LAYOUT = {
    "ttnn.untilize": "ROW_MAJOR",
    "ttnn.untilize_with_unpadding": "ROW_MAJOR",
    "ttnn.tilize": "TILE",
    "ttnn.tilize_with_val_padding": "TILE",
    "ttnn.tilize_with_zero_padding": "TILE",
}


def _derived_spec(case, op_name, index):
    """What the call itself pins down about output ``index`` when the record has no out spec."""
    if index != 0:
        return {}
    spec = {}
    layout = _OUTPUT_LAYOUT.get(op_name)
    if layout is None:
        layout = next((v["v"] for v in case["kwargs"].values() if isinstance(v, dict) and v.get("k") == "layout"), None)
    if layout is not None:
        spec["layout"] = layout
    dtype = next((v["v"] for v in case["kwargs"].values() if isinstance(v, dict) and v.get("k") == "dtype"), None)
    if dtype is None:
        dtype = next((a["v"] for a in case["args"][1:] if isinstance(a, dict) and a.get("k") == "dtype"), None)
    if dtype is not None:
        spec["dtype"] = dtype
    mem = case["kwargs"].get("memory_config")
    if isinstance(mem, dict) and mem.get("k") == "mem" and mem.get("buffer") not in (None, "HOST"):
        spec["mem"] = mem
    return spec


# Ops whose output shape depends on the mesh the case runs on (a single-device case recorded on a larger
# model mesh): the recorded shape is the model mesh's, so only the golden (computed for THIS mesh) decides.
_MESH_DEPENDENT_OPS = frozenset(
    {"ttnn.mesh_partition", "ttnn.all_gather", "ttnn.reduce_scatter", "ttnn.all_reduce"}
    | {op for op in GOLDEN if "gather" in op or "reduce_scatter" in op or "all_reduce" in op}
)


def _mesh_differs(case):
    mesh = case.get("mesh") or {}
    model = mesh.get("model_mesh")
    return model is not None and list(model) != list(mesh.get("shape", [1, 1]))


def _check_placement(got, spec, op_name, index, source):
    if "layout" in spec:
        want = LAYOUT[spec["layout"]]
        assert got.layout == want, f"{op_name}: output[{index}] layout {got.layout} != {source} {want}"
    mem = spec.get("mem")
    if not mem or mem.get("buffer") in (None, "HOST") or not ttnn.is_tensor_storage_on_device(got):
        return
    got_mem = got.memory_config()
    want_layout = MEM_LAYOUT.get(mem.get("layout"))
    if want_layout is not None:
        assert (
            got_mem.memory_layout == want_layout
        ), f"{op_name}: output[{index}] memory layout {got_mem.memory_layout} != {source} {want_layout}"
    want_buffer = BUFFER_TYPE[mem["buffer"]]
    assert (
        got_mem.buffer_type == want_buffer
    ), f"{op_name}: output[{index}] buffer {got_mem.buffer_type} != {source} {want_buffer}"
    shard = mem.get("shard")
    if STRICT_PLACEMENT and isinstance(shard, dict) and shard.get("shape") and got_mem.shard_spec is not None:
        assert list(got_mem.shard_spec.shape) == list(
            shard["shape"]
        ), f"{op_name}: output[{index}] shard shape {list(got_mem.shard_spec.shape)} != {source} {shard['shape']}"


def _input_elements(case):
    return sum(_numel(s["shape"]) for s in _tensor_specs(case))


# Ops that fully define outputs larger than all of their inputs (no padding allowance in _check_finite).
FULLY_DEFINED_OUTPUT_OPS = frozenset(
    {
        "ttnn.upsample",
        "ttnn.matmul",
        "ttnn.linear",
        "ttnn.conv2d",
        "ttnn.conv1d",
        "ttnn.repeat",
        "ttnn.repeat_interleave",
        "ttnn.expand",
        "ttnn.full",
        "ttnn.zeros",
        "ttnn.ones",
        "ttnn.moreh_full",
        "ttnn.arange",
        "ttnn.experimental.minimal_matmul",
    }
)
# Ops whose job may be to produce non-finite values (inputs carry inf/nan on purpose, or a fill of nan).
_NONFINITE_OK = frozenset({"ttnn.full", "ttnn.isinf", "ttnn.isnan", "ttnn.fill", "ttnn.full_like", "ttnn.where"})


def _check_finite(host, case, op_name, index, dev):
    if op_name in _NONFINITE_OK:
        return
    finite = torch.isfinite(host)
    if bool(finite.all()):
        return
    budget = _input_elements(case)
    if host.numel() > budget and op_name not in FULLY_DEFINED_OUTPUT_OPS and budget:
        bad = int((~finite.reshape(-1)[:budget]).sum())
        assert (
            bad == 0
        ), f"{op_name}: output[{index}] device {dev}: {bad} non-finite value(s) in the leading {budget} element(s)"
        return
    n_bad = int((~finite).sum())
    raise AssertionError(
        f"{op_name}: output[{index}] device {dev}: {n_bad} of {host.numel()} element(s) are non-finite"
    )


def _check_structure(tensors, case, op_name, golden_shapes):
    """Count, shape, dtype, layout, memory layout / buffer of every output.

    Recorded outs are statically inferred; a record merged from several call sites can carry another
    site's output shape. When a golden exists its shape (computed from the actual inputs) wins over the
    recorded one; ops whose output shape depends on the mesh (CCLs on a single-device case recorded on a
    larger model mesh) are judged by their golden only.
    """
    expected = case.get("outs") or []
    if expected:
        assert len(tensors) == len(
            expected
        ), f"{op_name}: op returned {len(tensors)} tensor(s), record has {len(expected)}"
    for i, got in enumerate(tensors):
        spec, source = (expected[i] if i < len(expected) else None), "recorded"
        if spec is None:
            spec, source = _derived_spec(case, op_name, i), "implied by the call"
        if not spec:
            continue
        golden_shape = golden_shapes[i] if i < len(golden_shapes) else None
        if "shape" in spec:
            got_shape, want = list(got.shape), list(spec["shape"])
            if golden_shape is not None and got_shape == list(golden_shape):
                pass  # the golden's shape is authoritative (see docstring)
            elif not (op_name in _MESH_DEPENDENT_OPS and _mesh_differs(case)) and got_shape != want:
                msg = f"{op_name}: output[{i}] shape {got_shape} != {source} {want}"
                # A golden's shape is checked against the golden itself; without one the recorded shape is a
                # static inference that may belong to another merged call site, so only warn by default.
                if golden_shape is not None or STRICT_SHAPES:
                    raise AssertionError(msg)
                warnings.warn(msg + " (recorded shape is statically inferred; TIER1_OPS_STRICT_SHAPES=1 fails)")
        if "dtype" in spec and spec["dtype"] in DTYPE:
            want_dtype = DTYPE[spec["dtype"]]
            assert got.dtype == want_dtype, f"{op_name}: output[{i}] dtype {got.dtype} != {source} {want_dtype}"
        _check_placement(got, spec, op_name, i, source)


# =============================================================================
# Value comparison
# =============================================================================


def _align(got, ref):
    """``got`` (one device's read-back) cut to the reference's logical region."""
    got = got.float()
    if got.shape == ref.shape:
        return got
    if got.numel() == ref.numel():
        return got.reshape(ref.shape)
    if got.dim() == ref.dim() and all(g >= r for g, r in zip(got.shape, ref.shape)):
        return got[tuple(slice(0, r) for r in ref.shape)]
    if ref.dim() >= 1 and got.dim() >= 1 and got.shape[-1] >= ref.shape[-1]:
        rows = ref.numel() // max(1, ref.shape[-1])
        flat = got.reshape(-1, got.shape[-1])
        if flat.shape[0] >= rows:
            return flat[:rows, : ref.shape[-1]].reshape(ref.shape)
    if got.numel() >= ref.numel():
        return got.reshape(-1)[: ref.numel()].reshape(ref.shape)
    raise AssertionError(
        f"output has {got.numel()} element(s), the reference {ref.numel()} ({tuple(got.shape)} vs {tuple(ref.shape)})"
    )


def _compare(ref, got, *, exact, pcc, what):
    ref = ref.float()
    got = _align(got, ref)
    if exact:
        U.assert_exact(ref, got, what)
        return
    keep = torch.isfinite(ref)
    finite_ref = ref[keep]
    if finite_ref.numel() < 2 or float(finite_ref.std()) == 0.0:
        # PCC is undefined on a constant / single-element reference: compare values directly.
        tol = 2 * (1 - pcc)
        scale = float(finite_ref.abs().max()) if finite_ref.numel() else 0.0
        diff = (got[keep] - finite_ref).abs()
        assert bool((torch.isfinite(got) == keep).all()), f"{what}: non-finite pattern differs from the reference"
        assert bool(
            (diff <= tol * max(scale, 1e-3) + tol * finite_ref.abs()).all()
        ), f"{what}: constant reference mismatch (max |diff| {float(diff.max()) if diff.numel() else 0.0:.4g})"
        return
    U.assert_pcc(ref, pcc=pcc, got=got)


def _golden_refs(ctx, args, kwargs):
    """Per device: the reference output list (None entries / None result = not modelled)."""
    ref_fn = None if NO_GOLDEN else GOLDEN.get(ctx.op_name)
    if ref_fn is None:
        return None
    refs = []
    for dev in range(U.num_devices(ctx.mesh_device)):
        try:
            one = ref_fn(_View(ctx, dev, args, kwargs))
        except Exception as e:  # a reference that cannot model this record must not fail the op's test
            warnings.warn(f"{ctx.op_name}: golden reference not applicable to this case ({type(e).__name__}: {e})")
            return None
        if one is None:
            return None
        refs.append(list(one) if isinstance(one, (list, tuple)) else [one])
    return refs


# =============================================================================
# dram_prefetcher (needs a global CB and a sender / receiver sub-device split around the call)
# =============================================================================


def _run_dram_prefetcher(op, case, mesh_device):
    setup = case["prefetch_setup"]
    senders = [ttnn.CoreCoord(x, y) for x, y in setup["sender_cores"]]
    receivers = [[ttnn.CoreCoord(x, y) for x, y in group] for group in setup["receiver_cores_per_sender"]]
    for c in senders + [r for group in receivers for r in group]:
        _check_grid_fits([c.x + 1, c.y + 1], mesh_device, f"prefetcher core ({c.x},{c.y})")
    ctx = _Ctx(mesh_device, case, case["op"])
    specs = case["args"][0]["v"]
    weights = [build_tensor(s, ctx, f"0[{i}]") for i, s in enumerate(specs[:-1])]

    # Address table: every weight's DRAM address, one row per DRAM reader, height-sharded on the senders.
    first = [ttnn.get_device_tensors(w)[0] if U.num_devices(mesh_device) > 1 else w for w in weights]
    addrs = torch.tensor([t.buffer_address() for t in first], dtype=torch.int64).repeat(int(setup["num_dram_banks"]), 1)
    sender_set = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in senders})
    addr_mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(sender_set, [addrs.shape[0] // len(senders), addrs.shape[1]], ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_addrs = ttnn.from_torch(
        addrs,
        dtype=ttnn.int32,
        device=mesh_device,
        memory_config=addr_mem,
        mesh_mapper=ttnn.replicate_tensor_to_mesh_mapper(mesh_device),
    )

    mapping = [(s, ttnn.CoreRangeSet({ttnn.CoreRange(r, r) for r in group})) for s, group in zip(senders, receivers)]
    global_cb = ttnn.create_global_circular_buffer(mesh_device, mapping, int(setup["global_cb_size_bytes"]))
    receiver_set = ttnn.CoreRangeSet({ttnn.CoreRange(r, r) for group in receivers for r in group})
    manager = mesh_device.create_sub_device_manager([ttnn.SubDevice([sender_set]), ttnn.SubDevice([receiver_set])], 0)
    mesh_device.load_sub_device_manager(manager)
    try:
        op(weights + [tt_addrs], num_layers=_lit(case, "num_layers", 1), global_cb=global_cb)
        mesh_device.set_sub_device_stall_group([ttnn.SubDeviceId(1)])
        ttnn.synchronize_device(mesh_device)
    finally:
        mesh_device.reset_sub_device_stall_group()
        mesh_device.clear_loaded_sub_device_manager()
        mesh_device.remove_sub_device_manager(manager)
    # Postcondition: streaming the weights out must leave them intact.
    for i, w in enumerate(weights):
        for dev, got in enumerate(U.device_shards(w, mesh_device)):
            U.assert_exact(ctx.per_device[f"0[{i}]"][dev], got, f"dram_prefetcher weight {i} device {dev}")


SPECIAL_RUNNERS = {"ttnn.dram_prefetcher": _run_dram_prefetcher}


# =============================================================================
# Case runner
# =============================================================================

# Destination kwargs: when the record's spec equals argument 0 the model passed the same tensor (in place).
_DESTINATION_KWARGS = {"output_tensor"}

_SWIGLU_MODE_OPS = {"ttnn.experimental.minimal_matmul", "ttnn.experimental.minimal_matmul_split"}


# Ops whose factory hard-codes a minimum compute grid (x, y).
_REQUIRED_GRID = {
    # unified_routed_expert_ffn_types.hpp:28-29 kCoreGridX/Y, checked in the program factory (:233)
    "ttnn.experimental.deepseek_prefill.unified_routed_expert_moe": (11, 8),
}


def _check_required_cores(op_name, case, mesh_device):
    grid = _REQUIRED_GRID.get(op_name)
    if grid is not None:
        _check_grid_fits(grid, mesh_device, f"{op_name} fixed compute grid")
    fn = _REQUIRED_CORES.get(op_name)
    n = fn(case) if fn is not None else None
    if isinstance(n, int):
        _check_core_count(n, mesh_device, f"{op_name} (one unit of work per core)")


def _build_call(op_name, case, ctx, routed):
    for i, spec in enumerate(case["args"]):
        value = _DROP if _notes_only_cfg(spec) else build_value(spec, ctx, str(i), routed)
        ctx.args.append(None if value is _DROP else value)
    kwargs = {}
    for name, spec in case["kwargs"].items():
        if (
            name in _DESTINATION_KWARGS
            and isinstance(spec, dict)
            and spec.get("k") == "t"
            and case["args"]
            and case["args"][0] == spec
        ):
            kwargs[name] = ctx.args[0]
            continue
        value = _DROP if _notes_only_cfg(spec) else build_value(spec, ctx, name, routed)
        if value is not _DROP:
            kwargs[name] = value
    if op_name in _SWIGLU_MODE_OPS and "fuse_swiglu" in kwargs:
        # older records carry fuse_swiglu
        mode = ttnn.experimental.SwigluMode
        kwargs["swiglu_mode"] = mode.Silu if kwargs.pop("fuse_swiglu") else mode.Off
    _inject_required(op_name, ctx.args, kwargs, ctx)
    adapter = ARCH_ADAPTERS.get(op_name)
    if adapter is not None:
        adapter(ctx.args, kwargs, ctx)
    return list(ctx.args), kwargs


def run_case(op_name, case, mesh_device):
    """Materialize one recorded call, run it, check its outputs (structure, finiteness, golden)."""
    op, quasar_path = resolve_op(op_name)
    if op_name in SPECIAL_RUNNERS:
        return SPECIAL_RUNNERS[op_name](op, case, mesh_device)
    _check_required_cores(op_name, case, mesh_device)
    case = _adapt_case(op_name, case)
    ctx = _Ctx(mesh_device, case, op_name)
    ctx.routed = quasar_path is not None
    args, kwargs = _build_call(op_name, case, ctx, routed=ctx.routed)
    ctx.kwargs = kwargs

    try:
        out = op(*args, **kwargs)
    except RuntimeError as e:
        never = _l1_never_fits(str(e))
        if never is not None:
            _capacity_skip(f"L1 buffer needs {never[0]} B per bank; bank is {never[1]} B on this device")
        short = _DRAM_WORKERS_SHORT.search(str(e))
        if short is not None:
            _capacity_skip(
                f"needs {short.group(1)} DRAM-aligned worker cores (one per DRAM bank); device has {short.group(2)}"
            )
        raise

    tensors = _output_tensors(out)
    refs = _golden_refs(ctx, args, kwargs)
    golden_shapes = [None if r is None else tuple(r.shape) for r in (refs[0] if refs else [])]
    _check_structure(tensors, case, op_name, golden_shapes)

    floor = golden_pcc(case, op_name)
    for i, t in enumerate(tensors):
        shards = U.device_shards(t, mesh_device)
        for dev, host in enumerate(shards):
            _check_finite(host, case, op_name, i, dev)
            if refs is not None and i < len(refs[dev]) and refs[dev][i] is not None:
                _compare(
                    refs[dev][i],
                    host,
                    exact=_is_exact(op_name, case, t.dtype),
                    pcc=floor,
                    what=f"{op_name} output[{i}] device {dev}",
                )

    check = CONSISTENCY.get(op_name)
    if check is not None and not NO_GOLDEN:
        check(_View(ctx, 0, args, kwargs), [U.host(t, mesh_device) for t in tensors])
    post = POSTCONDITION.get(op_name)
    if post is not None:
        post(ctx, args, out)
    return out


# =============================================================================
# Parametrization
# =============================================================================

# 2-node Quasar emulator subset (``-m emulator``): thresholds from qwen3_vl_ops/conftest.py, but every core
# the record names must be inside a 2x1 grid (the emulator has two nodes). Collection-time estimate; the run-time capacity checks above
# are authoritative.
_EMU_MAX_ROWS = 128
_EMU_GRID = (2, 1)  # the 2-node emulator's compute grid (x, y), the grid the shrinker targets
_EMU_MAX_INPUT_BYTES = 16 << 20
_EMU_MAX_SCALAR_ELEMS = {"ttnn.argmax": 1 << 20}
_ELEM_BYTES = {"FLOAT32": 4, "INT32": 4, "UINT32": 4, "BFLOAT16": 2, "UINT16": 4, "UINT8": 1, "MXFP8_E4M3": 1.03125}
# Ops whose arg 0 is a cache, not the activation that decides "prefill sized".
_PRIMARY_ARG = {
    "ttnn.experimental.paged_update_cache": 1,
    "ttnn.experimental.paged_fill_cache": 1,
    "ttnn.experimental.paged_fused_update_cache": 1,
    "ttnn.fill_cache": 1,
}


def _ranges_fit(ranges, gx, gy):
    return all(int(r[2]) < gx and int(r[3]) < gy for r in ranges)


def _fits_grid(value, gx, gy):
    """Whether every core a recorded value names (shard grid, cfg grid, sub_core_grids, core_grid) is
    inside a gx x gy compute grid."""
    if not isinstance(value, dict):
        return True
    kind = value.get("k")
    if kind == "t":
        mem = value.get("mem") or {}
        shard = mem.get("shard")
        if not isinstance(shard, dict) or mem.get("buffer") != "L1":
            return True
        if shard.get("grid"):
            return _ranges_fit(shard["grid"], gx, gy)
        return int(shard.get("cores") or 1) <= gx * gy
    if kind == "tlist":
        return all(_fits_grid(s, gx, gy) for s in value.get("v", []))
    if kind == "mem":
        shard = value.get("shard")
        return not (isinstance(shard, dict) and value.get("buffer") == "L1" and shard.get("grid")) or _ranges_fit(
            shard["grid"], gx, gy
        )
    if kind == "cfg":
        fields = value.get("fields") or {}
        for name, f in fields.items():
            if (
                (name.endswith("grid_size") or name == "compute_with_storage_grid_size")
                and isinstance(f, list)
                and len(f) == 2
            ):
                if int(f[0]) > gx or int(f[1]) > gy:
                    return False
            elif name in ("sub_core_grids", "core_grid") and isinstance(f, list) and f and isinstance(f[0], list):
                if not _ranges_fit(f, gx, gy):
                    return False
        if value.get("kind") == "CoreGrid" and (int(fields.get("x", 1)) > gx or int(fields.get("y", 1)) > gy):
            return False
        return True
    if kind == "lit":
        v = value.get("v")
        if isinstance(v, list) and v and isinstance(v[0], list) and len(v[0]) == 4:
            return _ranges_fit(v, gx, gy)
        if isinstance(v, str) and v.startswith("CoreRangeSet"):
            return _ranges_fit([[int(g) for g in m.groups()] for m in _CRS_RE.finditer(v)], gx, gy)
    return True


def fits_emulator(case):
    """Single device, small, and every core named anywhere in the record inside ``_EMU_GRID``."""
    if case.get("multi_device"):
        return False
    op = case.get("op")
    start = _PRIMARY_ARG.get(op, 0)
    tensors = [a for a in case["args"][start:] if isinstance(a, dict) and a.get("k") == "t"]
    if not tensors:
        tensors = [v for v in case["kwargs"].values() if isinstance(v, dict) and v.get("k") == "t"][:1]
    primary = tensors[0] if tensors else None
    if primary is not None and _rows_of(primary["shape"]) > _EMU_MAX_ROWS:
        return False
    cap = _EMU_MAX_SCALAR_ELEMS.get(op)
    if cap is not None and primary is not None and _numel(primary["shape"]) > cap:
        return False
    total = sum(_numel(s["shape"]) * _ELEM_BYTES.get(s["dtype"], 2) for s in _tensor_specs(case))
    if total > _EMU_MAX_INPUT_BYTES:
        return False
    gx, gy = _EMU_GRID
    if not all(_fits_grid(v, gx, gy) for v in list(case["args"]) + list(case["kwargs"].values())):
        return False
    required = _REQUIRED_CORES.get(op)
    if required is not None:
        n = required(case)
        if isinstance(n, int) and n > gx * gy:
            return False
    setup = case.get("prefetch_setup")
    if setup:
        cores = list(setup.get("sender_cores", [])) + [c for g in setup.get("receiver_cores_per_sender", []) for c in g]
        if not all(x < gx and y < gy for x, y in cores):
            return False
    return True


def _topology(case):
    spec = case["kwargs"].get("topology")
    if isinstance(spec, dict) and spec.get("k") == "lit":
        return str(spec.get("v"))
    return None


def case_params(cases):
    """pytest.param(case, fixture-params, id, marks) for ``@pytest.mark.parametrize(..., indirect=["ttnn_mesh_device"])``.

    Single-device cases open (1, 1) whatever mesh the model ran on (``mesh.model_mesh`` is provenance);
    multi-device cases open the recorded mesh shape, with a ring fabric when the call uses Ring topology.
    """
    params = []
    for case in cases:
        multi = bool(case.get("multi_device"))
        shape = tuple(case["mesh"]["shape"]) if multi else (1, 1)
        fixture = {"mesh_shape": shape, "l1_small_size": U.L1_SMALL_SIZE}
        if multi and _topology(case) == "Ring":
            fixture["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING
        marks = [pytest.mark.emulator] if fits_emulator(case) else []
        # The tables record Quasar failures; on Wormhole/Blackhole resolve_op runs the mainline op.
        if is_quasar():
            marks += known_failures.marks_for(case)
        params.append(pytest.param(case, fixture, id=case["id"], marks=marks))
    return params
