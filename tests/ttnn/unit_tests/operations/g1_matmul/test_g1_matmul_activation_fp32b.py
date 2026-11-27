# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5 pins: the activation at the final pack, on every compute walk, and a float32 B on every regime.

The acceptance tests cover one shape per activation (interleaved / height_sharded). These pin the paths where an
activation could leak onto a partial sum or a stale PACK_RELU could clamp the next block's partials:
- the helper walk with several K-blocks, several blocks per core (L1 budget squeezed) and several batches per block;
- the raw K-walk (its final copy carries the activation; forced on with NONE_RAW_WALK_MIN_RATIO = 0);
- transpose_a (its PreKBlockFn packs transposed A tiles after the helper armed PACK_RELU on the last K-block);
- 16-bit DEST (block_k capped at 8 -> a multi-K-block walk) with a bf8b output;
- the sharded regimes R2 / R3 / R4 / R4w, in place and routed.
relu on zero-mean data is the sharpest probe: a relu'd partial changes the result by O(1).
float32 B: interleaved with a poisoned K tail (the mask's fp32 element variant), and R2 / R3 / R4 / R4w landings.

Each case also asserts the compute path it was written for (the descriptor's compute kernel defines / CT args).
"""

from __future__ import annotations

import math
import sys

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    TOLERANCES,
    activation_memory_config,
    check_output,
    create_ttnn_input_tensor,
    output_memory_config,
    quantize,
    stored_shape,
    weight_memory_config,
)
from ttnn.operations.g1_matmul import g1_matmul
import ttnn.operations.g1_matmul.g1_matmul_program_descriptor as pd

op_module = sys.modules["ttnn.operations.g1_matmul.g1_matmul"]

BF16, BF8, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
_ACT = {None: lambda y: y, "relu": torch.relu, "silu": torch.nn.functional.silu, "gelu": torch.nn.functional.gelu}

# compute CT arg indices (g1_matmul_compute.cpp)
CT_BLOCK_BATCHES, CT_NUM_K_BLOCKS = 4, 10


def _compute_kernels(descriptor):
    return [k for k in descriptor.kernels if str(k.kernel_source).endswith(pd.COMPUTE_KERNEL)]


@pytest.fixture
def recorded(monkeypatch):
    """Records the compute kernels of every descriptor the op builds: (defines dict, CT args)."""
    seen = []
    real = op_module.create_program_descriptor

    def wrapper(*args, **kwargs):
        d = real(*args, **kwargs)
        for k in _compute_kernels(d):
            seen.append((dict(k.defines), list(k.compile_time_args)))
        return d

    monkeypatch.setattr(op_module, "create_program_descriptor", wrapper)
    return seen


def _run(
    device,
    a_logical,
    b_logical,
    *,
    dtype=BF16,
    weight_dtype=BF16,
    out_dtype=None,
    fp32_dest_acc_en=True,
    transpose_a=False,
    activation=None,
    placement="interleaved",
    extras=None,
    poison_padding=False,
):
    torch.manual_seed(5)
    extras = dict(extras or {})
    a_stored = stored_shape(list(a_logical), transpose_a)
    b_stored = list(b_logical)
    A = torch.randn(a_stored)
    B = torch.randn(b_stored) / math.sqrt(a_logical[-1])
    act_mc = activation_memory_config(placement, a_stored, dtype, device, extras)
    w_mc = weight_memory_config(placement, b_stored, device, extras)
    ttnn_A = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=act_mc)
    ttnn_B = create_ttnn_input_tensor(B, device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, memory_config=w_mc)
    if poison_padding:
        ttnn_B = ttnn.fill_implicit_tile_padding(ttnn_B, -42.0)
        a_ref, b_ref = ttnn.to_torch(ttnn_A).float(), ttnn.to_torch(ttnn_B).float()
    else:
        a_ref, b_ref = quantize(A, dtype).float(), quantize(B, weight_dtype).float()
    a_ref = a_ref.transpose(-1, -2) if transpose_a else a_ref
    expected = _ACT[activation](torch.matmul(a_ref, b_ref))
    final_dtype = out_dtype if out_dtype is not None else dtype
    out_mc, _ = output_memory_config(placement, act_mc, list(expected.shape), final_dtype, device, extras)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32_dest_acc_en)
    out = g1_matmul(
        ttnn_A,
        ttnn_B,
        transpose_a=transpose_a,
        memory_config=out_mc,
        dtype=out_dtype,
        activation=activation,
        compute_kernel_config=cfg,
    )
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=final_dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCES[(final_dtype, fp32_dest_acc_en)],
    )


def _assert_path(recorded, activation, *, raw_walk=None, multi_k=None, batches=None):
    assert recorded, "no compute kernel recorded"
    defines, ct = recorded[-1]
    want = pd.ACTIVATION_KINDS[activation or "none"]
    assert int(defines.get("GM_ACT", "0")) == want
    if raw_walk is not None:
        assert ("GM_NONE_RAW_WALK" in defines) == raw_walk, defines
    if multi_k is not None:
        assert (ct[CT_NUM_K_BLOCKS] > 1) == multi_k, ct
    if batches is not None:
        assert ct[CT_BLOCK_BATCHES] > 1, ct


ACTS = ["relu", "silu", "gelu"]


@pytest.mark.parametrize("activation", ACTS)
def test_helper_walk_multi_block(device, monkeypatch, recorded, activation):
    """Helper walk, several K-blocks and several blocks per core (budget squeezed): PACK_RELU must be cleared
    before the next block's partials."""
    monkeypatch.setattr(pd, "NONE_RAW_WALK", False)
    monkeypatch.setattr(pd, "L1_RESERVE_BYTES", pd.L1_RESERVE_BYTES + 1_200_000)
    _run(device, (1, 1024, 2048), (2048, 1024), activation=activation)
    _assert_path(recorded, activation, raw_walk=False, multi_k=True)


@pytest.mark.parametrize("activation", ACTS)
def test_raw_walk(device, monkeypatch, recorded, activation):
    """The raw K-walk: the activation rides its final copy only."""
    monkeypatch.setattr(pd, "NONE_RAW_WALK_MIN_RATIO", 0.0)
    monkeypatch.setattr(pd, "L1_RESERVE_BYTES", pd.L1_RESERVE_BYTES + 1_200_000)
    _run(device, (1, 1024, 2048), (2048, 1024), activation=activation)
    _assert_path(recorded, activation, raw_walk=True, multi_k=True)


@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_batched_blocks(device, recorded, activation):
    """Batched B (R1d): several batches per block, each batch's final pack activated, its partials not."""
    _run(device, (16, 64, 1024), (16, 1024, 64), activation=activation)
    _assert_path(recorded, activation)


@pytest.mark.parametrize("activation", ["relu", "silu"])
def test_transpose_a(device, monkeypatch, recorded, activation):
    """transpose_a's PreKBlockFn packs the transposed A of the last K-block after the helper armed PACK_RELU."""
    monkeypatch.setattr(pd, "L1_RESERVE_BYTES", pd.L1_RESERVE_BYTES + 1_200_000)
    _run(device, (1, 256, 2048), (2048, 512), transpose_a=True, activation=activation)
    _assert_path(recorded, activation, raw_walk=False, multi_k=True)


@pytest.mark.parametrize("activation", ACTS)
def test_dest16_bf8b_out(device, recorded, activation):
    """16-bit DEST (block_k capped -> multi-K-block walk), bf8b A / B / output."""
    _run(
        device, (1, 256, 2048), (2048, 512), dtype=BF8, weight_dtype=BF8, fp32_dest_acc_en=False, activation=activation
    )
    _assert_path(recorded, activation, multi_k=True)


SHARDED = [
    ("height_sharded", ((1, 1, 2048, 256), (256, 512))),
    ("block_sharded", ((1, 1, 512, 512), (512, 1024))),
    ("width_sharded", ((1, 1, 64, 1024), (1024, 512))),
    ("dram_sharded", ((1, 2048), (2048, 1536))),
]


@pytest.mark.parametrize("activation", ACTS)
@pytest.mark.parametrize("placement,shapes", SHARDED, ids=[p for p, _ in SHARDED])
def test_sharded_activation(device, recorded, placement, shapes, activation):
    _run(device, *shapes, activation=activation, placement=placement)
    _assert_path(recorded, activation)


@pytest.mark.parametrize("placement", ["height_sharded", "block_sharded"])
def test_sharded_routed_relu(device, recorded, placement):
    """Sharded A, L1-interleaved output (the routed sink): the activation rides the same final pack."""
    _run(device, (1, 1, 2048, 256), (256, 512), activation="relu", placement=placement, extras={"out_memory": "l1"})
    _assert_path(recorded, "relu")


# ---------------------------------------------------------------------------------------------------------------
# float32 B
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [(BF16, True), (BF8, False), (FP32, True)], ids=["a_bf16", "a_bf8b_d16", "a_fp32"])
def test_fp32_b_k_tail(device, cell):
    """fp32 B with K padding poisoned (-42): the mask's fp32 element variant."""
    dtype, acc = cell
    _run(device, (1, 64, 113), (113, 96), dtype=dtype, weight_dtype=FP32, fp32_dest_acc_en=acc, poison_padding=True)


FP32_B_SHARDED = SHARDED + [("interleaved", ((1, 1, 512, 4096), (4096, 1024)))]


@pytest.mark.parametrize("placement,shapes", FP32_B_SHARDED, ids=[p for p, _ in FP32_B_SHARDED])
def test_fp32_b_regimes(device, placement, shapes):
    _run(device, *shapes, weight_dtype=FP32, placement=placement, activation="gelu")
