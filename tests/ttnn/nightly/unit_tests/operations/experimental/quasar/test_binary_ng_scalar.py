# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-scalar for the Quasar binary_ng DFB factories (native and Metal 2.0).

Black-box, same op/golden/PCC as the no-broadcast suite, but the RHS is a Python number instead of a
tensor. On Quasar the native gate goes first and takes the cases it admits, unless TTNN_QSR_NATIVE=0: its reader
fills one full tile of the RHS input DFB (in1) per Neo with the packed scalar, inside scoped_write_lock. On the
Metal 2.0 path the writer becomes the producer of the RHS input DFB (in1) and fills it ONCE
with the packed scalar via a coherent store (the non-cacheable L1 alias on Quasar DM cores, since the
DM write-back D$ is incoherent with the TL1 the compute consumer reads); the reader produces in0 only;
the compute waits on in1 once and reuses tile index 0. This is the make-or-break coherence proof: a
plain cacheable fill would leave the consumer reading zeros (out ~ a / ~ 0) or corrupt the neighbor DFB.

add/subtract are bf16-FPU. The metal_v2 / DFB tensor-scalar path is arch-portable -- CB-backed on
Wormhole/Blackhole, overlay-backed on Quasar, where it runs only with TTNN_QSR_NATIVE=0 -- so these tests
run on all three.

Routing: every case here runs a DFB factory: on Quasar the native factory by default, and the Metal 2.0 factory with
TTNN_QSR_NATIVE=0 or off Quasar; an op outside their slices throws. The program-cache test below guards the property
that makes both DFB paths safe: the packed scalar is baked into the program, so it must participate in the cache key.
This op's operation_attributes_t::attribute_values() includes `scalar` (unlike production binary_ng, which excludes it
and patches it as a runtime arg), and the adapter's default compute_program_hash folds the whole attribute tuple, so a
distinct scalar mints a distinct program.

Run on the Quasar simulator:
    unset TT_METAL_DISABLE_SFPLOADMACRO
    TT_METAL_SIMULATOR=<path>/libttsim.so TT_SIMULATOR_LOCALHOST=1 TT_METAL_SLOW_DISPATCH_MODE=1 \
        pytest tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_binary_ng_scalar.py

Run on real Wormhole / Blackhole (first-silicon validation of the DFB path):
    pytest tests/ttnn/nightly/unit_tests/operations/experimental/quasar/test_binary_ng_scalar.py
"""
import os

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    _assert_nd_only,
    _run_scalar,
    _height_sharded_config,
    _nd_sharded_config,
)
from tt_py_test_utils_common.utility_functions import is_quasar


@pytest.mark.parametrize("op_name", ["add", "subtract"])
@pytest.mark.parametrize("scalar", [3.5, -2.0])
@pytest.mark.parametrize("shape", [[2, 1, 64, 128], [1, 1, 32, 32]])
def test_scalar_fpu_bf16_interleaved(device, op_name, scalar, shape):
    # DRAM-interleaved bf16 tensor-scalar add/subtract. subtract (non-commutative) guards against an
    # a/scalar operand swap. Two scalars per shape also exercise the program-hash scalar fold: same
    # shape + different scalar must not false-hit the cache (the metal_v2 cache-hit adapter refreshes
    # only tensor bindings, not the baked packed_scalar runtime arg).
    _run_scalar(device, op_name, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, shape, scalar)


@pytest.mark.parametrize("op_name", ["multiply", "divide"])
@pytest.mark.parametrize("scalar", [3.5, -2.0])
@pytest.mark.parametrize("shape", [[2, 1, 64, 128]])
def test_scalar_sfpu_bf16_interleaved(device, op_name, scalar, shape):
    # DRAM-interleaved bf16 tensor-scalar multiply/divide: the SFPU sibling of
    # test_scalar_fpu_bf16_interleaved above, exercising eltwise_binary_sfpu_scalar_dfb.cpp (the
    # copy_tile-to-DST / BINARY_SFPU_OP path with the RHS scalar tile waited once and reused at index 0)
    # instead of the FPU BINARY_OP path. maximum/minimum tensor-scalar are intentionally excluded: their
    # ttnn.experimental.quasar overloads route through the unary clamp path (UnaryOpType::MAXIMUM/MINIMUM),
    # not invoke_binary_ng, so they never reach this DFB factory -- a separate, documented Quasar gap.
    _run_scalar(device, op_name, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, shape, scalar)


@pytest.mark.parametrize("op_name", ["add", "subtract", "multiply", "divide"])
@pytest.mark.parametrize("scalar", [2.0, -3.5])
def test_scalar_fp32_interleaved(device, op_name, scalar):
    # fp32 tensor-scalar, DRAM-interleaved. The gate's scalar RHS format is derived (no b tensor): the
    # DFB path is taken only when the derived b_dtype == a. is_binary_sfpu_op is dtype-aware, so ALL of
    # add/subtract/multiply/divide are SFPU for fp32 (a==b==FLOAT32) -- integer/float add & subtract route
    # the SFPU on Quasar (#49883), not just multiply/divide -- hence b_dtype = fp32 = a for every op here
    # and all four are admitted (the tensor-tensor no-bcast suite validates the same fp32 set). subtract
    # (non-commutative) guards an a/scalar operand swap; two scalars exercise the program-hash scalar fold.
    # Reuses _run_scalar (fp32 is exact enough for the file's _PCC[float32] = 0.9999).
    #
    # int32 tensor-scalar is not covered: the gates refuse int32 with a scalar (the native gate admits int32 only
    # as a plain tensor-tensor add), because the Metal 2.0 factory unpacks Int32 through SrcA, and Quasar cannot
    # do that (32-bit data unpacks only to Dest or SrcS).
    _run_scalar(device, op_name, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32, [2, 1, 64, 128], scalar)


# --- Layout + activation generality: sharded LHS, fused LHS activation ---------------------------------
# A scalar has no `b` tensor, so the DFB factory's all-or-nothing borrow_shards (= a_sharded && b_sharded
# && c_sharded, binary_ng_metal_v2_factory.cpp) can NEVER be true for a scalar op: b_sharded is derived
# from get_shard_volumes(a, is_scalar ? nullopt : b, c), and a nullopt b always yields an empty
# b_shard_volume, so b_sharded is unconditionally false. A sharded `a` (and, since _run_scalar applies one
# mem_config to both the input and the output, a sharded `c`) therefore never take the borrowed-shard
# fast path -- they are read/written over the NoC via their own sharding-aware TensorAccessor, exactly the
# reader_no_bcast_dfb.cpp in0 path reader_scalar_op_dfb.cpp preserves untouched (the #if SRC_SHARDED
# borrow branch simply never compiles in for this reader; only the else/TensorAccessor branch is live).
# Shape [2, 1, 64, 128] flattens (N*C*H, W) to a physical (128, 128) = 4 tile-rows x 4 tile-cols (16
# tiles); height-shard across 4 cores, one tile-row (32 rows) per core -- the same physical layout
# test_binary_ng_bcast.py's _ROW_B_FULL_HEIGHT uses for this exact shape.
_SCALAR_LHS_SHAPE = [2, 1, 64, 128]
_SCALAR_LHS_HEIGHT = _height_sharded_config([1 * 32, 4 * 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}))


@pytest.mark.parametrize("op_name", ["add", "multiply"])
def test_scalar_sharded_lhs(device, op_name):
    # Sharded LHS (+ sharded output, via _run_scalar's single mem_config) with a Python scalar RHS: proves
    # the in0 sharding-aware NoC path reader_scalar_op_dfb.cpp inherited from reader_no_bcast_dfb.cpp
    # handles a sharded operand correctly even though nothing is borrowed. add takes the FPU compute
    # kernel, multiply the SFPU kernel -- both exercised sharded.
    _run_scalar(device, op_name, _SCALAR_LHS_HEIGHT, ttnn.bfloat16, _SCALAR_LHS_SHAPE, 3.5)


# An ND_SHARDED config is sharded but has no 2D shard spec. Quasar's native gate refuses it. The Metal 2.0 gate, which
# runs off Quasar and with TTNN_QSR_NATIVE=0, admits any sharding beside a scalar, and its kernels read and write the ND
# shards through a TensorAccessor.
_SCALAR_ND = _nd_sharded_config()


def _run_scalar_nd(device, expect_error, a_mem, out_mem=None, output_tensor_mem=None):
    """a + 4 on integers up to 254, which bf16 holds exactly, with an ND-only `a` or output tensor."""

    def to_device(values, mem_config):
        tensor = ttnn.from_torch(
            values, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
        )
        if mem_config is _SCALAR_ND:
            _assert_nd_only(tensor)
        return tensor

    # Each tile holds its own values, so a misplaced shard shows.
    a = (torch.arange(128 * 128).reshape(1, 1, 128, 128) % 251).float()
    a_tt = to_device(a, a_mem)
    kwargs = {}
    if out_mem is not None:
        kwargs["memory_config"] = out_mem
    if output_tensor_mem is not None:
        kwargs["output_tensor"] = to_device(torch.zeros(a.shape), output_tensor_mem)
    if is_quasar() and os.environ.get("TTNN_QSR_NATIVE") != "0":
        with expect_error(RuntimeError, "is not supported for"):
            ttnn.experimental.quasar.add(a_tt, 4.0, **kwargs)
        return
    out = ttnn.experimental.quasar.add(a_tt, 4.0, **kwargs)
    assert torch.equal(ttnn.to_torch(out).float(), a + 4.0)


@pytest.mark.parametrize("a_mem", [ttnn.DRAM_MEMORY_CONFIG, _SCALAR_ND], ids=["dram_a", "nd_a"])
def test_scalar_nd_sharded_output_tensor(device, expect_error, a_mem):
    _run_scalar_nd(device, expect_error, a_mem, output_tensor_mem=_SCALAR_ND)


def test_scalar_nd_sharded_input_with_specless_memory_config(device, expect_error):
    # The output's config names a layout but no shard spec, and an ND-sharded `a` has no 2D spec to inherit.
    _run_scalar_nd(device, expect_error, _SCALAR_ND, out_mem=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)


@pytest.mark.parametrize("op_name", ["add", "multiply"])
@pytest.mark.parametrize("lhs_act", [ttnn.UnaryOpType.RELU])
def test_scalar_lhs_activation(device, op_name, lhs_act):
    # Fused LHS (pre) activation on the tensor operand, then the binary op against the scalar --
    # relu(a) op scalar. The FPU/SFPU scalar compute kernels carry the same PREPROCESS(LHS, ...) /
    # add_activation_defines machinery as the no-bcast kernels (test_no_bcast_lhs_activation in
    # test_binary_ng_no_bcast.py), and _run_scalar already threads lhs_act into both the ttnn call kwarg
    # (input_tensor_a_activations) and the torch golden (_ACT_GOLDEN[lhs_act](a)), mirroring _run/_run_mixed.
    _run_scalar(device, op_name, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, _SCALAR_LHS_SHAPE, 3.5, lhs_act=lhs_act)


# 8 tiles on each of the 32 Quasar cores. The lhs activation helper then runs once per tile, and multiply also calls
# the SFPU kernel's per-chunk function several times. A DataflowBuffer built inside either function drains at every
# return and hangs.
_SCALAR_TALL_SHAPE = [1, 1, 64 * 32, 4 * 32]


@pytest.mark.parametrize("op_name", ["add", "multiply"])
def test_scalar_lhs_activation_several_tiles_per_core(device, op_name):
    _run_scalar(
        device, op_name, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, _SCALAR_TALL_SHAPE, 3.5, lhs_act=ttnn.UnaryOpType.GELU
    )


# --- The packed scalar must participate in the program-cache key ----------------------------------------
def test_scalar_participates_in_program_cache_key(device):
    # Both DFB factories BAKE the packed scalar into the program (a packed_scalar arg: the native reader's,
    # or the Metal 2.0 writer's), and the cache-hit adapter refreshes only tensor bindings -- it does
    # not re-emit that arg. So a cached program is only reusable for the scalar it was built with, and the
    # scalar MUST be part of the cache key or a second call with a different scalar would silently reuse
    # the stale baked value. Assert exactly that, on the SAME shape:
    #   - repeating the SAME scalar   -> program-cache HIT   (+0 entries)
    #   - a DISTINCT scalar           -> a distinct program  (+1 entry)
    # This holds because operation_attributes_t::attribute_values() includes `scalar` and the adapter's
    # default compute_program_hash folds the whole tuple (binary_ng_device_operation.hpp). Requires the
    # program cache (the `device` fixture enables it, as in
    # test_binary_ng_resnet_add.py / test_binary_ng_descriptor_cache_hit.py). _run_scalar PCC-checks every
    # call, so a stale-scalar reuse would fail on the value, not just the count.
    shape = [1, 1, 32, 32]
    mem = ttnn.DRAM_MEMORY_CONFIG

    # Warm up the add-for-3.5 program (and any from_torch/to_torch machinery) so the deltas below isolate
    # the binary program.
    _run_scalar(device, "add", mem, ttnn.bfloat16, shape, 3.5)

    n0 = device.num_program_cache_entries()
    _run_scalar(device, "add", mem, ttnn.bfloat16, shape, 3.5)  # same shape + SAME scalar
    n1 = device.num_program_cache_entries()
    assert n1 - n0 == 0, f"same shape + same scalar must hit the program cache, got {n1 - n0} new entries"

    _run_scalar(device, "add", mem, ttnn.bfloat16, shape, -2.0)  # same shape, DISTINCT scalar
    n2 = device.num_program_cache_entries()
    assert n2 - n1 == 1, (
        f"a distinct scalar must create a distinct program-cache entry (the packed scalar is baked into the "
        f"program and folded into the hash via attribute_values()) -- got {n2 - n1} new; 0 would mean the "
        f"scalar dropped out of the cache key, so a cache hit could reuse a stale baked scalar"
    )
