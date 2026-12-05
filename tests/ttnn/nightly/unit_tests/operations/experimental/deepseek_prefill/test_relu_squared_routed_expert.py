# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Single-chip PCC test for the ungated ReLU^2 activation of ``unified_routed_expert_moe`` (Amazon Ergo).

``activation=RoutedExpertActivation.ReluSquared`` takes an empty ``gate_projs`` list: the op reads only the up and
down weights and computes ``relu(x @ up)^2 @ down`` per expert, with no gate reads, gate matmul or gate circular
buffers. Several experts run on one chip at Ergo's expert dims with token counts that cover a small ragged expert, an
empty one, one past 256 rows and one spanning several M chunks, laid out ``max_tokens`` apart like the real dispatch
buffer. Both dispatch layouts run: ROW_MAJOR bf16 (tilized in the op, Ergo's path) and TILE bf8 (written in place).
Each expert's rows are compared with a torch reference built from the device's own bfp4 weights, so the check
isolates the op from weight quantization. A last test checks that the gate list must match the activation.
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

X_LAYOUTS = [
    pytest.param(ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, id="rm"),
    pytest.param(ttnn.TILE_LAYOUT, ttnn.bfloat8_b, id="tile"),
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


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("x_layout, x_dtype", X_LAYOUTS)
@pytest.mark.parametrize("math_fidelity", [ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2], ids=["lofi", "hifi2"])
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_relu_squared_routed_expert(mesh_device, device_params, x_layout, x_dtype, math_fidelity):
    """Every expert's rows match relu(x @ up)^2 @ down, with no gate weights passed."""
    torch.manual_seed(0)
    num_experts = len(COUNTS)
    max_tokens = -(-max(COUNTS) // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    offsets = [e * max_tokens for e in range(num_experts)]

    ups, downs, expected = [], [], []
    buf = torch.randn(num_experts * max_tokens, EMB)
    for e, count in enumerate(COUNTS):
        up, up_ref = _weight(mesh_device, (EMB, HIDDEN), UP_SCALE)
        down, down_ref = _weight(mesh_device, (HIDDEN, EMB), DOWN_SCALE)
        ups.append(up)
        downs.append(down)
        x_e = buf[offsets[e] : offsets[e] + count]
        expected.append(torch.relu(x_e @ up_ref).square() @ down_ref)

    dispatched = ttnn.from_torch(
        buf,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        layout=x_layout,
        device=mesh_device,
        dtype=x_dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
        dispatched,
        _uint32(mesh_device, offsets),
        _uint32(mesh_device, COUNTS),
        _uint32(mesh_device, list(range(num_experts))),
        [],
        ups,
        downs,
        max_dispatched_tokens_per_expert=max_tokens,
        compute_kernel_config=_expert_compute(mesh_device, math_fidelity),
        activation=ttnn.RoutedExpertActivation.ReluSquared,
    )
    out_torch = _to_torch(mesh_device, out)

    for e, count in enumerate(COUNTS):
        if count == 0:
            continue
        region = out_torch[offsets[e] : offsets[e] + count]
        assert torch.isfinite(region).all(), f"expert {e}: non-finite output"
        passing, pcc = comp_pcc(expected[e], region, PCC)
        logger.info(f"relu^2 expert {e} ({count} tokens): PCC {pcc}")
        assert passing, f"expert {e} ({count} tokens): PCC {pcc} < {PCC}"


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
