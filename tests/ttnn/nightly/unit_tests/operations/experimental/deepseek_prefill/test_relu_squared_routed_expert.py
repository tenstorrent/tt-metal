# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Single-chip PCC test for the ungated ReLU^2 activation of ``unified_routed_expert_moe`` (Amazon Ergo).

``activation=RoutedExpertActivation.ReluSquared`` takes an empty ``gate_projs`` list: the op reads only the up and
down weights and computes ``relu(x @ up)^2 @ down`` per expert, with no gate reads, gate matmul or gate circular
buffers. Several experts run on one chip at Ergo's expert dims with token counts that cover a small ragged expert, an
empty one, one past 256 rows and one spanning several M chunks, laid out ``max_tokens`` apart like the real dispatch
buffer. Further count sets cover the split-K path, which serves an expert of at most eight row tiles (256 rows) by
splitting the gate/up reduction over the eight cores of each grid column, four row tiles per pass over the same
weights: experts on either side of the one-pass (128 rows) and two-pass (256 rows) edges, several split-K experts back
to back, and split-K experts mixed with large and empty ones. Both dispatch
layouts run: ROW_MAJOR bf16 (tilized in the op, Ergo's path) and TILE bf8 (written in place),
each with bfp8 and bf16 intermediates. Each expert's rows are compared with a torch reference built from the device's
own bfp4 weights, so the check isolates the op from weight quantization. On the same inputs, bf16 intermediates must
land closer to that fp32 reference than bfp8 ones; that comparison runs at HiFi3 because LoFi and HiFi2 multiply only
the top 7 mantissa bits of the activation operand, which a bfp8 tile already fits and a bf16 one exceeds by a bit.
Dispatch drops the tokens past its buffer but keeps the routed counts, so one test cuts the buffer two tiles into the
last expert's region: the rows that fit must match and the tensor allocated right after the op's output must not
change. One test runs every count set with a ROW_MAJOR bf16 output, which the op untilizes itself. A last test
checks that the gate list must match the activation.
"""

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import comp_pcc

SINGLE_CHIP_MESH_PARAMS = [
    pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip"),
]

# Ergo routed expert: hidden_size -> moe_intermediate_size.
EMB = 8192
HIDDEN = 4096
UP_SCALE = 0.02
DOWN_SCALE = 0.01
PCC = 0.97

# Small ragged, empty, past 256 rows, several M chunks.
COUNTS = [37, 0, 300, 2100]

# Split-K takes 128 rows per pass, at most two passes.
COUNT_SETS = [
    pytest.param(COUNTS, id="ragged"),
    pytest.param([128, 129], id="split-k-edge"),
    pytest.param([1, 32, 33, 100, 128], id="split-k-run"),
    pytest.param([256, 257], id="split-k-two-pass-edge"),
    pytest.param([160, 5, 255, 129, 192], id="split-k-two-pass-run"),
    pytest.param([142, 2100, 0, 128, 300, 200], id="split-k-two-pass-mix"),
    pytest.param([97, 2100, 0, 128, 300, 5], id="split-k-mix"),
]

X_LAYOUTS = [
    pytest.param(ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, id="rm"),
    pytest.param(ttnn.TILE_LAYOUT, ttnn.bfloat8_b, id="tile"),
]

INTERMEDIATE_DTYPES = [
    pytest.param(ttnn.bfloat8_b, id="bfp8"),
    pytest.param(ttnn.bfloat16, id="bf16"),
]


def _uint32(mesh_device, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, dtype=ttnn.uint32
    )


def _to_torch(mesh_device, t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()


def _weight(mesh_device, shape, scale):
    """A bfp4 DRAM weight (K, N) and its dequantized values."""
    w = ttnn.from_torch(
        torch.randn(shape) * scale,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return w, _to_torch(mesh_device, w)


def _expert_compute(mesh_device, math_fidelity):
    """Ergo's expert config: exact SFPU, fp32 dest, packer L1 accumulation."""
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _ergo_experts(mesh_device, counts, x_layout, x_dtype, rows=None):
    """Ergo-sized experts laid out ``max_tokens`` apart in a dispatch buffer of ``rows``, and their reference rows."""
    torch.manual_seed(0)
    num_experts = len(counts)
    max_tokens = -(-max(counts) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    offsets = [e * max_tokens for e in range(num_experts)]

    ups, downs, expected = [], [], []
    buf = torch.randn(num_experts * max_tokens, EMB)
    for e, count in enumerate(counts):
        up, up_ref = _weight(mesh_device, (EMB, HIDDEN), UP_SCALE)
        down, down_ref = _weight(mesh_device, (HIDDEN, EMB), DOWN_SCALE)
        ups.append(up)
        downs.append(down)
        x_e = buf[offsets[e] : offsets[e] + count]
        expected.append(torch.relu(x_e @ up_ref).square() @ down_ref)

    dispatched = ttnn.from_torch(
        buf[:rows],
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        layout=x_layout,
        device=mesh_device,
        dtype=x_dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return dispatched, ups, downs, offsets, max_tokens, expected


def _relu_squared_moe(
    mesh_device,
    counts,
    dispatched,
    ups,
    downs,
    offsets,
    max_tokens,
    math_fidelity,
    intermediate_dtype,
    output_row_major=False,
):
    """The op's output on host for the given experts, with no gate weights passed."""
    out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        dispatched,
        _uint32(mesh_device, offsets),
        _uint32(mesh_device, counts),
        _uint32(mesh_device, list(range(len(counts)))),
        [],
        ups,
        downs,
        max_dispatched_tokens_per_expert=max_tokens,
        compute_kernel_config=_expert_compute(mesh_device, math_fidelity),
        activation=ttnn.RoutedExpertActivation.ReluSquared,
        intermediate_dtype=intermediate_dtype,
        output_row_major=output_row_major,
    )
    return _to_torch(mesh_device, out)


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("counts", COUNT_SETS)
@pytest.mark.parametrize("x_layout, x_dtype", X_LAYOUTS)
@pytest.mark.parametrize("math_fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2], ids=["lofi", "hifi2"])
@pytest.mark.parametrize("intermediate_dtype", INTERMEDIATE_DTYPES)
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_relu_squared_routed_expert(
    mesh_device, device_params, counts, x_layout, x_dtype, math_fidelity, intermediate_dtype
):
    """Every expert's rows match relu(x @ up)^2 @ down, with no gate weights passed."""
    dispatched, ups, downs, offsets, max_tokens, expected = _ergo_experts(mesh_device, counts, x_layout, x_dtype)
    out_torch = _relu_squared_moe(
        mesh_device, counts, dispatched, ups, downs, offsets, max_tokens, math_fidelity, intermediate_dtype
    )

    for e, count in enumerate(counts):
        if count == 0:
            continue
        region = out_torch[offsets[e] : offsets[e] + count]
        assert torch.isfinite(region).all(), f"expert {e}: non-finite output"
        passing, pcc = comp_pcc(expected[e], region, PCC)
        logger.info(f"relu^2 expert {e} ({count} tokens): PCC {pcc}")
        assert passing, f"expert {e} ({count} tokens): PCC {pcc} < {PCC}"


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("counts", COUNT_SETS)
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_relu_squared_routed_expert_row_major_output(mesh_device, device_params, counts):
    """With a ROW_MAJOR bf16 output, every expert's rows match the reference."""
    dispatched, ups, downs, offsets, max_tokens, expected = _ergo_experts(
        mesh_device, counts, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16
    )
    out_torch = _relu_squared_moe(
        mesh_device,
        counts,
        dispatched,
        ups,
        downs,
        offsets,
        max_tokens,
        ttnn.MathFidelity.LoFi,
        ttnn.bfloat8_b,
        output_row_major=True,
    )

    for e, count in enumerate(counts):
        if count == 0:
            continue
        region = out_torch[offsets[e] : offsets[e] + count]
        assert torch.isfinite(region).all(), f"expert {e}: non-finite output"
        passing, pcc = comp_pcc(expected[e], region, PCC)
        logger.info(f"relu^2 row-major expert {e} ({count} tokens): PCC {pcc}")
        assert passing, f"expert {e} ({count} tokens): PCC {pcc} < {PCC}"


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("x_layout, x_dtype", X_LAYOUTS)
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_relu_squared_routed_expert_stops_at_buffer_end(mesh_device, device_params, x_layout, x_dtype):
    """With the buffer ending two tiles into the last expert's region, the rows that fit match and nothing past the
    output is written."""
    last = len(COUNTS) - 1
    max_tokens = -(-max(COUNTS) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    rows = last * max_tokens + 2 * ttnn.TILE_SIZE
    dispatched, ups, downs, offsets, max_tokens, expected = _ergo_experts(mesh_device, COUNTS, x_layout, x_dtype, rows)
    # Row-major x gets a new output, which reuses this placeholder's slot.
    placeholder = (
        ttnn.empty([rows, EMB], ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
        if x_layout == ttnn.ROW_MAJOR_LAYOUT
        else None
    )
    after_out = ttnn.from_torch(
        torch.randn(COUNTS[last], EMB),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    after_out_before = _to_torch(mesh_device, after_out)
    if placeholder is not None:
        ttnn.deallocate(placeholder)
    out_torch = _relu_squared_moe(
        mesh_device, COUNTS, dispatched, ups, downs, offsets, max_tokens, ttnn.MathFidelity.LoFi, ttnn.bfloat8_b
    )

    assert torch.equal(_to_torch(mesh_device, after_out), after_out_before), "the tensor after the output changed"
    for e, count in enumerate(COUNTS):
        fit = min(count, rows - offsets[e])
        if fit == 0:
            continue
        passing, pcc = comp_pcc(expected[e][:fit], out_torch[offsets[e] : offsets[e] + fit], PCC)
        logger.info(f"relu^2 expert {e} ({fit} of {count} tokens in the buffer): PCC {pcc}")
        assert passing, f"expert {e} ({fit} of {count} tokens): PCC {pcc} < {PCC}"


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("x_layout, x_dtype", X_LAYOUTS)
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_bf16_intermediates_closer_to_reference(mesh_device, device_params, x_layout, x_dtype):
    """On the same inputs at HiFi3, every expert's bf16-intermediate rows have a lower error than its bfp8 ones."""
    errors = {}
    for intermediate_dtype in (ttnn.bfloat8_b, ttnn.bfloat16):
        # TILE x is written in place: rebuild it.
        dispatched, ups, downs, offsets, max_tokens, expected = _ergo_experts(mesh_device, COUNTS, x_layout, x_dtype)
        out_torch = _relu_squared_moe(
            mesh_device,
            COUNTS,
            dispatched,
            ups,
            downs,
            offsets,
            max_tokens,
            ttnn.MathFidelity.HiFi3,
            intermediate_dtype,
        )
        errors[intermediate_dtype] = [
            ((out_torch[offsets[e] : offsets[e] + count] - expected[e]).norm() / expected[e].norm()).item()
            for e, count in enumerate(COUNTS)
            if count > 0
        ]
    logger.info(f"relative error per expert: bfp8 {errors[ttnn.bfloat8_b]}, bf16 {errors[ttnn.bfloat16]}")
    for bfp8_error, bf16_error in zip(errors[ttnn.bfloat8_b], errors[ttnn.bfloat16]):
        assert bf16_error < bfp8_error, f"bf16 intermediates error {bf16_error} >= bfp8 {bfp8_error}"


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "activation, pass_gate",
    [
        pytest.param(ttnn.RoutedExpertActivation.ReluSquared, True, id="ungated-with-gate"),
        pytest.param(ttnn.RoutedExpertActivation.ReluGlu, False, id="gated-without-gate"),
    ],
)
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_gate_projs_must_match_activation(mesh_device, device_params, expect_error, activation, pass_gate):
    """An ungated activation rejects a gate list and a gated one requires it."""
    # Rejected before any shape check, so one tile per dim is enough.
    dim = ttnn.TILE_SIZE
    up, _ = _weight(mesh_device, (dim, dim), UP_SCALE)
    down, _ = _weight(mesh_device, (dim, dim), DOWN_SCALE)
    dispatched = ttnn.from_torch(
        torch.randn(dim, dim),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "gate_projs is empty for an ungated activation"):
        ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            dispatched,
            _uint32(mesh_device, [0]),
            _uint32(mesh_device, [dim]),
            _uint32(mesh_device, [0]),
            [up] if pass_gate else [],
            [up],
            [down],
            max_dispatched_tokens_per_expert=dim,
            compute_kernel_config=_expert_compute(mesh_device, ttnn.MathFidelity.LoFi),
            activation=activation,
        )
