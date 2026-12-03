# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Acceptance test for gen_dit_minimal_matmul_addcmul_fused (immutable spec; see op_design.md).

    out = residual + scalar * (A @ B + bias) * gate

A (..., M, K) folds its leading dims into the rows; B (..., K, N) has leading 1s; the residual holds A's folded rows
in B's dtype (its own leading dims may differ); the gate is one broadcast row ((N,) / [1.., 1, N]) or the residual's
rows (full). Every case below is inside Phase 0 SUPPORTED (gate in bfloat16, residual and gate interleaved).

Accuracy is gated on PCC and relative RMS together with the golden suite's limits (helpers.tolerance_for: TOLERANCES
for HiFi4 / HiFi3, HIFI2_TOLERANCES, LOFI_TOLERANCES, keyed by (output dtype, fp32_dest_acc_en)). The reference is
computed in fp32 from the operands as the device stores them (after bfloat8_b / bfloat4_b quantization).
"""

import math

import pytest
import torch
import ttnn

from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    default_compute_kernel_config,
    gen_dit_minimal_matmul_addcmul_fused,
)
from eval.golden_tests.gen_dit_minimal_matmul_addcmul_fused.helpers import quantize, tolerance_for
from eval.metrics import check_output

HIFI4 = ttnn.MathFidelity.HiFi4
HIFI2 = ttnn.MathFidelity.HiFi2
LOFI = ttnn.MathFidelity.LoFi


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


def torch_reference(A, B, scalar, residual, gate, bias=None):
    """residual + scalar * (A @ B + bias) * gate in fp32, A's leading dims kept. The residual and a full gate are read
    in the output's shape (same folded rows); a broadcast gate and the bias are one row of N."""
    k, n = B.shape[-2], B.shape[-1]
    y = torch.matmul(A.float(), B.float().reshape(k, n))
    if bias is not None:
        y = y + bias.float().reshape(n)
    g = gate.float()
    g = g.reshape(n) if g.dim() < 2 or g.shape[-2] == 1 else g.reshape(y.shape)
    return residual.float().reshape(y.shape) + scalar * y * g


def _to_device(t, device, dtype, memory_config=None):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )


def _compute_config(device, kind, fidelity, fp32_acc):
    if kind == "none":
        return None
    if kind == "native":
        return ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=True,
        )
    return ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=fp32_acc, math_approx_mode=False)


def run_case(
    device,
    a_shape,
    b_shape,
    gate_shape,
    *,
    residual_shape=None,
    bias_shape=None,
    scalar=1.0,
    dtype=ttnn.bfloat16,
    weight_dtype=ttnn.bfloat16,
    gate_dtype=ttnn.bfloat16,
    bias_dtype=None,
    fidelity=HIFI4,
    fp32_acc=True,
    compute="descriptor",
    out_dtype=None,
    act_memory_config=None,
    memory_config=None,
    call_form="positional",
):
    torch.manual_seed(42)
    k, n = b_shape[-2], b_shape[-1]
    out_shape = list(a_shape[:-1]) + [n]
    residual_shape = list(residual_shape or out_shape)

    A = torch.randn(a_shape)
    W = torch.randn(b_shape) / math.sqrt(k)
    R = torch.randn(residual_shape)
    G = torch.randn(gate_shape) * 0.5 + 1.0
    Z = torch.randn(bias_shape) * 0.5 if bias_shape is not None else None
    bias_dtype = bias_dtype or weight_dtype

    tt_A = _to_device(A, device, dtype, act_memory_config)
    tt_B = _to_device(W, device, weight_dtype)
    tt_R = _to_device(R, device, weight_dtype)
    tt_G = _to_device(G, device, gate_dtype)
    tt_Z = _to_device(Z, device, bias_dtype) if Z is not None else None

    kwargs = {}
    ckc = _compute_config(device, compute, fidelity, fp32_acc)
    if ckc is not None:
        kwargs["compute_kernel_config"] = ckc
    if out_dtype is not None:
        kwargs["dtype"] = out_dtype
    if memory_config is not None:
        kwargs["memory_config"] = memory_config

    if call_form == "keywords":
        out = gen_dit_minimal_matmul_addcmul_fused(
            matmul_input_tensor=tt_A,
            matmul_weight_tensor=tt_B,
            scalar=scalar,
            addcmul_input_tensor1=tt_R,
            addcmul_input_tensor2=tt_G,
            bias_tensor=tt_Z,
            **kwargs,
        )
    elif call_form == "bias_positional":
        out = gen_dit_minimal_matmul_addcmul_fused(tt_A, tt_B, scalar, tt_R, tt_G, tt_Z, **kwargs)
    else:
        if tt_Z is not None:
            kwargs["bias_tensor"] = tt_Z
        out = gen_dit_minimal_matmul_addcmul_fused(tt_A, tt_B, scalar, tt_R, tt_G, **kwargs)

    expected = torch_reference(
        quantize(A, dtype),
        quantize(W, weight_dtype),
        scalar,
        quantize(R, weight_dtype),
        quantize(G, gate_dtype),
        quantize(Z, bias_dtype) if Z is not None else None,
    )
    result_dtype = out_dtype or dtype
    tolerance = tolerance_for(result_dtype, fp32_acc, {"math_fidelity": fidelity})
    check_output(
        out,
        expected,
        shape=out_shape,
        dtype=result_dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance,
    )

    expected_mc = memory_config or tt_A.memory_config()
    got_mc = out.memory_config()
    assert got_mc.buffer_type == expected_mc.buffer_type, f"output buffer {got_mc.buffer_type} != {expected_mc}"
    assert got_mc.memory_layout == expected_mc.memory_layout, f"output layout {got_mc.memory_layout} != {expected_mc}"
    return out


# ---------------------------------------------------------------------------
# Shapes x gate kind x bias x scalar (bf16, HiFi4, fp32 DEST)
# ---------------------------------------------------------------------------

SHAPE_CASES = {
    # (A, B, gate, residual or None, bias or None, scalar)
    "single_tile": ((32, 32), (32, 32), (1, 32), None, None, 1.0),
    "multi_tile_bias": ((256, 512), (512, 1024), (1, 1024), None, (1, 1024), -0.75),
    "nonsquare_full_gate_m200": ((1, 200, 512), (512, 384), (1, 200, 384), None, None, 2.0),
    "folded_refolded_residual": ((2, 3, 64, 256), (256, 384), (1, 1, 1, 384), (6, 64, 384), (1, 384), 0.5),
    "folded_full_gate_m50": ((2, 50, 128), (128, 96), (2, 50, 96), None, None, -1.5),
    "k_n_non_aligned_scalar0": ((96, 250), (250, 200), (96, 200), None, (1, 200), 0.0),
    "deep_k_rank1_gate_bias": ((1, 1, 64, 4096), (4096, 512), (512,), None, (512,), 1.0),
    "tall_narrow": ((1, 4096, 256), (256, 64), (1, 1, 64), None, (1, 1, 64), 1.0),
    "one_tile_row_wide_full_gate": ((1, 32, 1024), (1024, 2048), (1, 32, 2048), None, None, 100.0),
    "m1": ((1, 512), (512, 384), (1, 384), None, (384,), -0.75),
}


@pytest.mark.parametrize("case", list(SHAPE_CASES), ids=list(SHAPE_CASES))
def test_shapes(device, case):
    a, b, g, r, z, scalar = SHAPE_CASES[case]
    run_case(device, a, b, g, residual_shape=r, bias_shape=z, scalar=scalar)


# ---------------------------------------------------------------------------
# Operand dtypes and DEST width (the residual follows B's dtype)
# ---------------------------------------------------------------------------

DTYPE_CASES = {
    "bf16_bfp8": (ttnn.bfloat16, ttnn.bfloat8_b, True),
    "bfp8_bfp8": (ttnn.bfloat8_b, ttnn.bfloat8_b, True),
    "bfp4_bfp4": (ttnn.bfloat4_b, ttnn.bfloat4_b, True),
    "fp32_fp32": (ttnn.float32, ttnn.float32, True),
    "bf16_bf16_dest16": (ttnn.bfloat16, ttnn.bfloat16, False),
    "fp32_bf16_dest16": (ttnn.float32, ttnn.bfloat16, False),
}


@pytest.mark.parametrize("gate_kind", ["broadcast", "full"])
@pytest.mark.parametrize("case", list(DTYPE_CASES), ids=list(DTYPE_CASES))
def test_dtypes(device, case, gate_kind):
    dtype, weight_dtype, fp32_acc = DTYPE_CASES[case]
    a, b = (1, 256, 1024), (1024, 384)
    g = (1, 1, 384) if gate_kind == "broadcast" else (1, 256, 384)
    run_case(
        device, a, b, g, bias_shape=(1, 384), scalar=-0.75, dtype=dtype, weight_dtype=weight_dtype, fp32_acc=fp32_acc
    )


def test_bias_dtype_differs_from_b(device):
    run_case(
        device,
        (256, 512),
        (512, 384),
        (1, 384),
        bias_shape=(1, 384),
        bias_dtype=ttnn.float32,
        scalar=0.5,
        weight_dtype=ttnn.bfloat8_b,
    )


# ---------------------------------------------------------------------------
# Compute configs: None (the op's default, HiFi2), native objects, LoFi, 16-bit DEST
# ---------------------------------------------------------------------------


def test_default_compute_kernel_config():
    cfg = default_compute_kernel_config()
    assert cfg.math_fidelity == HIFI2
    assert bool(cfg.fp32_dest_acc_en) is True
    assert bool(cfg.math_approx_mode) is False


@pytest.mark.parametrize(
    "compute, fidelity, fp32_acc",
    [
        ("none", HIFI2, True),
        ("native", HIFI2, True),
        ("native", LOFI, True),
        ("descriptor", HIFI2, False),
        ("descriptor", LOFI, False),
    ],
    ids=["default", "native_hifi2", "native_lofi", "hifi2_dest16", "lofi_dest16"],
)
def test_compute_configs(device, compute, fidelity, fp32_acc):
    run_case(
        device,
        (1, 512, 2048),
        (2048, 512),
        (1, 1, 512),
        scalar=1.0,
        compute=compute,
        fidelity=fidelity,
        fp32_acc=fp32_acc,
    )


def test_model_like_qwen_lofi(device):
    """Qwen-Image call form at a reduced size: LoFi, native config, memory_config=DRAM, dtype=bf16, broadcast gate."""
    run_case(
        device,
        (1, 512, 1024),
        (1024, 1024),
        (1, 1, 1024),
        scalar=1.0,
        compute="native",
        fidelity=LOFI,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        out_dtype=ttnn.bfloat16,
    )


def test_model_like_wan_bias(device):
    """Wan2.2 call form at a reduced size: 4-D operands, rank-4 gate, a bias, HiFi2."""
    run_case(
        device,
        (1, 1, 1024, 640),
        (640, 320),
        (1, 1, 1, 320),
        bias_shape=(1, 320),
        scalar=1.0,
        compute="native",
        fidelity=HIFI2,
    )


# ---------------------------------------------------------------------------
# Output dtype and placement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.bfloat8_b], ids=["fp32", "bfp8"])
def test_output_dtype(device, out_dtype):
    run_case(device, (256, 512), (512, 384), (1, 384), bias_shape=(1, 384), scalar=-0.75, out_dtype=out_dtype)


def test_output_defaults_to_a_memory_config(device):
    """memory_config=None: the output takes A's memory config (L1 interleaved here), not DRAM."""
    run_case(device, (256, 512), (512, 384), (1, 384), scalar=-0.75, act_memory_config=ttnn.L1_MEMORY_CONFIG)


def test_output_explicit_memory_config_wins(device):
    run_case(
        device,
        (256, 512),
        (512, 384),
        (1, 384),
        scalar=-0.75,
        act_memory_config=ttnn.L1_MEMORY_CONFIG,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def test_output_height_sharded(device):
    mc = ttnn.create_sharded_memory_config((256, 384), ttnn.CoreGrid(y=1, x=4), ttnn.ShardStrategy.HEIGHT)
    out = run_case(device, (256, 512), (512, 384), (256, 384), bias_shape=(1, 384), scalar=-0.75, memory_config=mc)
    assert out.memory_config().shard_spec is not None


# ---------------------------------------------------------------------------
# Call forms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("call_form", ["keywords", "bias_positional"])
def test_call_forms(device, call_form):
    run_case(device, (256, 512), (512, 384), (1, 1, 384), bias_shape=(1, 384), scalar=2.0, call_form=call_form)


# ---------------------------------------------------------------------------
# Determinism: repeated calls are bit-identical (multi-K-block walk)
# ---------------------------------------------------------------------------


def test_repeat_bit_identical(device):
    torch.manual_seed(42)
    A = _to_device(torch.randn(1, 512, 4096), device, ttnn.bfloat16)
    B = _to_device(torch.randn(4096, 1024) / 64.0, device, ttnn.bfloat16)
    R = _to_device(torch.randn(1, 512, 1024), device, ttnn.bfloat16)
    G = _to_device(torch.randn(1, 1, 1024), device, ttnn.bfloat16)
    Z = _to_device(torch.randn(1, 1024), device, ttnn.bfloat16)
    outs = [ttnn.to_torch(gen_dit_minimal_matmul_addcmul_fused(A, B, -0.75, R, G, bias_tensor=Z)) for _ in range(3)]
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])


# ---------------------------------------------------------------------------
# Contract refusals (ValueError / RuntimeError before any device work)
# ---------------------------------------------------------------------------

# Every contract refusal message starts with the op name (op_design.md, Validation order).
REFUSAL_PREFIX = "gen_dit_minimal_matmul_addcmul_fused"

REFUSALS = {
    # name: (A, B, residual, gate, bias, residual dtype, layout of A)
    "k_mismatch": ((64, 128), (96, 64), (64, 64), (1, 64), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "batched_b": ((64, 128), (2, 128, 64), (64, 64), (1, 64), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "residual_wrong_n": ((64, 128), (128, 64), (64, 96), (1, 64), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "residual_wrong_m": ((64, 128), (128, 64), (96, 64), (1, 64), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "residual_wrong_rows": ((2, 64, 128), (128, 64), (3, 64, 64), (1, 64), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "residual_dtype_not_b": ((64, 128), (128, 64), (64, 64), (1, 64), None, ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
    "gate_wrong_n": ((64, 128), (128, 64), (64, 64), (1, 96), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "gate_per_batch": (
        (2, 1, 64, 128),
        (128, 64),
        (2, 1, 64, 64),
        (2, 1, 1, 64),
        None,
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
    ),
    "gate_wrong_m": ((64, 128), (128, 64), (64, 64), (96, 64), None, ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "bias_wrong_n": ((64, 128), (128, 64), (64, 64), (1, 64), (1, 96), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "bias_leading_dim": ((64, 128), (128, 64), (64, 64), (1, 64), (2, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT),
    "row_major_a": ((64, 128), (128, 64), (64, 64), (1, 64), None, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
}


@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_contract_refusals(device, expect_error, case):
    a, b, r, g, z, r_dtype, a_layout = REFUSALS[case]
    torch.manual_seed(42)
    tt_A = ttnn.from_torch(torch.randn(a), dtype=ttnn.bfloat16, layout=a_layout, device=device)
    tt_B = _to_device(torch.randn(b), device, ttnn.bfloat16)
    tt_R = _to_device(torch.randn(r), device, r_dtype)
    tt_G = _to_device(torch.randn(g), device, ttnn.bfloat16)
    tt_Z = _to_device(torch.randn(z), device, ttnn.bfloat16) if z is not None else None
    with expect_error((ValueError, RuntimeError), REFUSAL_PREFIX):
        gen_dit_minimal_matmul_addcmul_fused(tt_A, tt_B, 1.0, tt_R, tt_G, bias_tensor=tt_Z)


# Stock's own refusal check (tests/ttnn/nightly/unit_tests/operations/experimental/test_minimal_matmul.py::
# test_fused_ternary_per_batch_gate_refused), verbatim operands and config, with this op standing in for stock.
STOCK_PER_BATCH_GATE_MSG = "fused_ternary_input_b broadcasts over the rows only when every upper dim is 1"


def test_stock_per_batch_gate_refused(device, expect_error, monkeypatch):
    monkeypatch.setattr(ttnn.experimental, "dit_minimal_matmul_addcmul_fused", gen_dit_minimal_matmul_addcmul_fused)
    B, M, K, N = 2, 256, 512, 1024
    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    matmul_config = ttnn.MinimalMatmulConfig(
        M_block_size=8,
        K_block_size=8,
        N_block_size=8,
        subblock_h=2,
        subblock_w=2,
        compute_with_storage_grid_size=device.compute_with_storage_grid_size(),
    )

    def to_device(shape):
        return ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT)

    tt_input, tt_weight = to_device((B, 1, M, K)), to_device((K, N))
    tt_addcmul_a, tt_addcmul_b = to_device((B, 1, M, N)), to_device((B, 1, 1, N))
    with expect_error(RuntimeError, STOCK_PER_BATCH_GATE_MSG):
        ttnn.experimental.dit_minimal_matmul_addcmul_fused(
            tt_input,
            tt_weight,
            1.0,
            tt_addcmul_a,
            tt_addcmul_b,
            compute_kernel_config=compute_config,
            config=matmul_config,
        )


def test_sharded_memory_config_without_shard_spec_refused(device, expect_error):
    tt_A = _to_device(torch.randn(64, 128), device, ttnn.bfloat16)
    tt_B = _to_device(torch.randn(128, 64), device, ttnn.bfloat16)
    tt_R = _to_device(torch.randn(64, 64), device, ttnn.bfloat16)
    tt_G = _to_device(torch.randn(1, 64), device, ttnn.bfloat16)
    with expect_error((ValueError, RuntimeError), REFUSAL_PREFIX):
        gen_dit_minimal_matmul_addcmul_fused(
            tt_A, tt_B, 1.0, tt_R, tt_G, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        )
