# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end KDA sequence-parallel correctness tests."""

from __future__ import annotations

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.kda import kda_forward_reference
from models.demos.deepseek_v3_d_p.reference.kda.config import KDAConfig
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.kda.utils import (
    collect_mesh_accuracy_and_determinism_results,
    kda_device_params,
    random_weights,
    reconstruct_convolution_at_sp_rank,
    reconstruct_sp_tp_tensor,
    reconstruct_state_at_sp_rank,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal, nrmse
from models.demos.deepseek_v3_d_p.tt.kda.config import KDAProgramConfig, KDARecurrenceProgramConfig
from models.demos.deepseek_v3_d_p.tt.kda.kda import ttKDA
from models.tt_transformers.tt.ccl import TT_CCL

# How much more NRMSE against the fp32 reference the SP-segmented output may have than the one-shot output.
_CHUNKED_ERROR_MARGIN = 1e-4
# The mesh whose SP axis has four ranks, where the segmented output departs further from the one-shot output.
_SP4_MESH_SHAPE = (4, 4)

pytestmark = run_for_blackhole()

_ON_4X4_STAGE = pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4")
# LoudBox with TP on either axis, and one 4x4 prefill stage (a Galaxy tray half) with its deployed layout:
# TP=4 on the axis-0 line, SP=4 on the axis-1 ring.
_ON_DISTRIBUTED_MESHES = pytest.mark.parametrize(
    "mesh_device,device_params,tensor_parallel_axis",
    [
        pytest.param((2, 4), kda_device_params((2, 4)), 0, id="2x4-tp0"),
        pytest.param((2, 4), kda_device_params((2, 4)), 1, id="2x4-tp1"),
        pytest.param(
            (4, 4),
            kda_device_params((4, 4)),
            0,
            marks=_ON_4X4_STAGE,
            id="4x4-torus-x-tp0",
        ),
        pytest.param(
            (4, 4),
            kda_device_params((4, 4), wrap_both_axes=True),
            0,
            marks=_ON_4X4_STAGE,
            id="4x4-torus-xy-tp0",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


def _to_sp_input(
    hidden: torch.Tensor,
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
) -> ttnn.Tensor:
    mesh_dims = [None, None]
    mesh_dims[sp_axis] = 1
    return ttnn.from_torch(
        hidden,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=tuple(mesh_dims), mesh_shape=tuple(mesh_device.shape)),
    )


@_ON_DISTRIBUTED_MESHES
def test_sp_explicit_grouping_matches_reference(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> None:
    config = KDAConfig(
        hidden_size=128,
        num_heads=8,
        head_k_dim=32,
        head_v_dim=32,
        conv_kernel_size=4,
        norm_eps=1e-5,
    )
    weights = random_weights(config)
    # Explicit five-chunk groups preserve both SP2 and SP4 geometries.
    sequence = 1280
    hidden = torch.randn(1, sequence, config.hidden_size, generator=torch.Generator().manual_seed(937)).to(
        torch.bfloat16
    )
    expected_output, expected_state = kda_forward_reference(hidden, weights, config)

    sp_axis = 1 - tensor_parallel_axis
    program_config = KDAProgramConfig(
        recurrence=KDARecurrenceProgramConfig(summary_group_chunks=5),
        gated_rms_output_dtype=ttnn.bfloat16,
        output_projection_math_fidelity=ttnn.MathFidelity.HiFi2,
    )
    layer = ttKDA(
        mesh_device,
        config,
        weights,
        tt_ccl=TT_CCL(mesh_device),
        sp_axis=sp_axis,
        tp_axis=tensor_parallel_axis,
        program_config=program_config,
        active_seq_len=sequence,
    )
    initial_state = layer.allocate_state(batch_size=1)
    hidden_tt = _to_sp_input(hidden, mesh_device, sp_axis)
    with ttnn.manage_config("throw_exception_on_fallback", True):
        output_tt, state = layer.forward(hidden_tt, initial_state, make_actual_start(layer.device))
    assert len(output_tt.shape) == 3

    actual_output = reconstruct_sp_tp_tensor(
        output_tt,
        mesh_device,
        sp_axis,
        tensor_parallel_axis,
        tp_dim=2,
        sp_dim=1,
    )
    expected_output = expected_output.to(torch.bfloat16)
    expected_convolution = torch.cat(
        (expected_state.q_convolution, expected_state.k_convolution, expected_state.v_convolution), dim=-1
    ).to(torch.bfloat16)
    sp_size = tuple(mesh_device.shape)[sp_axis]

    assert_accurate(
        expected_output,
        actual_output,
        name=f"tp_axis={tensor_parallel_axis} output",
        pcc_threshold=0.999,
        nrmse_threshold=0.02,
    )
    for sp_rank in range(sp_size):
        actual_recurrent = reconstruct_state_at_sp_rank(
            state.recurrent, mesh_device, sp_axis, tensor_parallel_axis, sp_rank
        )
        actual_convolution = reconstruct_convolution_at_sp_rank(
            state.convolution,
            mesh_device,
            sp_axis,
            tensor_parallel_axis,
            sp_rank,
            config,
            layer.convolution_page_channels,
        )
        assert_accurate(
            expected_state.recurrent,
            actual_recurrent,
            name=f"tp_axis={tensor_parallel_axis} sp_rank={sp_rank} recurrent",
            pcc_threshold=0.999,
            nrmse_threshold=0.03,
        )
        assert_accurate(
            expected_convolution,
            actual_convolution,
            name=f"tp_axis={tensor_parallel_axis} sp_rank={sp_rank} convolution",
            pcc_threshold=0.999,
            nrmse_threshold=0.004,
        )


@pytest.mark.parametrize(
    "mesh_device,device_params,tensor_parallel_axis,summary_group_chunks,splits",
    [
        pytest.param((2, 4), kda_device_params((2, 4)), 1, 8, (2048, 3072), id="2x4-tp1-uneven-split"),
        pytest.param((2, 4), kda_device_params((2, 4)), 0, 10, (2560, 2560), id="2x4-tp0-even-split"),
        pytest.param(
            (4, 4),
            kda_device_params((4, 4)),
            0,
            10,
            (2560, 2560),
            marks=_ON_4X4_STAGE,
            id="4x4-torus-x-tp0-even-split",
        ),
        pytest.param(
            (4, 4),
            kda_device_params((4, 4), wrap_both_axes=True),
            0,
            10,
            (2560, 2560),
            marks=_ON_4X4_STAGE,
            id="4x4-torus-xy-tp0-even-split",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_sp_segmented_prefill_matches_one_shot(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
    summary_group_chunks: int,
    splits: tuple[int, int],
) -> None:
    config = KDAConfig(
        hidden_size=128,
        num_heads=8,
        head_k_dim=32,
        head_v_dim=32,
        conv_kernel_size=4,
        norm_eps=1e-5,
    )
    weights = random_weights(config)
    sequence = sum(splits)
    hidden = torch.randn(1, sequence, config.hidden_size, generator=torch.Generator().manual_seed(421)).to(
        torch.bfloat16
    )
    reference, reference_state = kda_forward_reference(hidden, weights, config)
    sp_axis = 1 - tensor_parallel_axis
    layer = ttKDA(
        mesh_device,
        config,
        weights,
        tt_ccl=TT_CCL(mesh_device),
        sp_axis=sp_axis,
        tp_axis=tensor_parallel_axis,
        program_config=KDAProgramConfig(
            recurrence=KDARecurrenceProgramConfig(summary_group_chunks=summary_group_chunks)
        ),
        active_seq_len=sequence,
    )

    one_shot_input_state = layer.allocate_state(batch_size=1)
    with ttnn.manage_config("throw_exception_on_fallback", True):
        one_shot_tt, one_shot_state = layer.forward(
            _to_sp_input(hidden, mesh_device, sp_axis), one_shot_input_state, make_actual_start(layer.device)
        )
    one_shot = reconstruct_sp_tp_tensor(
        one_shot_tt,
        mesh_device,
        sp_axis,
        tensor_parallel_axis,
        tp_dim=2,
        sp_dim=1,
    )
    one_shot_recurrent = reconstruct_state_at_sp_rank(
        one_shot_state.recurrent, mesh_device, sp_axis, tensor_parallel_axis, sp_rank=0
    )
    one_shot_convolution = reconstruct_convolution_at_sp_rank(
        one_shot_state.convolution,
        mesh_device,
        sp_axis,
        tensor_parallel_axis,
        sp_rank=0,
        config=config,
        page_channels=layer.convolution_page_channels,
    )

    chunked_state = layer.allocate_state(batch_size=1)
    outputs = []
    start = 0
    with ttnn.manage_config("throw_exception_on_fallback", True):
        for split in splits:
            stop = start + split
            chunk_layer = ttKDA(
                mesh_device,
                config,
                weights=layer.weights,
                tt_ccl=layer.tt_ccl,
                sp_axis=sp_axis,
                tp_axis=tensor_parallel_axis,
                active_seq_len=split,
                program_config=KDAProgramConfig(
                    recurrence=KDARecurrenceProgramConfig(summary_group_chunks=summary_group_chunks)
                ),
            )
            output_tt, chunked_state = chunk_layer.forward(
                _to_sp_input(hidden[:, start:stop], mesh_device, sp_axis),
                chunked_state,
                make_actual_start(layer.device),
            )
            outputs.append(
                reconstruct_sp_tp_tensor(
                    output_tt,
                    mesh_device,
                    sp_axis,
                    tensor_parallel_axis,
                    tp_dim=2,
                    sp_dim=1,
                )
            )
            start = stop

    chunked = torch.cat(outputs, dim=1)
    chunked_recurrent = reconstruct_state_at_sp_rank(
        chunked_state.recurrent, mesh_device, sp_axis, tensor_parallel_axis, sp_rank=0
    )
    chunked_convolution = reconstruct_convolution_at_sp_rank(
        chunked_state.convolution,
        mesh_device,
        sp_axis,
        tensor_parallel_axis,
        sp_rank=0,
        config=config,
        page_channels=chunk_layer.convolution_page_channels,
    )
    label = f"tp_axis={tensor_parallel_axis} group={summary_group_chunks}"
    if tuple(mesh_device.shape) != _SP4_MESH_SHAPE:
        # The two runs reach a group's entry state through different compositions: the distributed prefix transports
        # each rank's composed transform as BF16, while the local scan applies the same groups in FP32. With few SP
        # ranks the outputs agree to one BF16 rounding of those entry states (output NRMSE on 2x4 1D: 5.7e-5 with an
        # [A | B] transport, 8.9e-6 with the complement form [E | B]); the carried states stay bit-identical.
        assert_accurate(one_shot, chunked, name=f"{label} chunked output", pcc_threshold=0.9999, nrmse_threshold=1e-4)
        assert_equal(one_shot_recurrent, chunked_recurrent, name=f"{label} chunked recurrent", bitwise=True)
    else:
        # With four SP ranks that difference grows (output NRMSE between the two runs: 2.0e-4 on 4x4), so it is not a
        # fixed bound. What the segmented path must not do is be less accurate than the one-shot path: both are scored
        # against the FP32 host reference of the whole sequence, and the chunked error may exceed the one-shot error
        # only by the 1e-4 that bounded their difference on 2x4.
        for name, output in (("one-shot", one_shot), ("chunked", chunked)):
            assert_accurate(
                reference.to(output.dtype),
                output,
                name=f"{label} {name} output vs fp32 reference",
                pcc_threshold=0.999,
                nrmse_threshold=0.02,
            )
        one_shot_error = float(nrmse(reference, one_shot))
        chunked_error = float(nrmse(reference, chunked))
        logger.info(f"{label}: NRMSE vs fp32 reference, one-shot {one_shot_error:.3e}, chunked {chunked_error:.3e}")
        assert chunked_error <= one_shot_error + _CHUNKED_ERROR_MARGIN, (
            f"{label} chunked output NRMSE {chunked_error:.3e} vs the fp32 reference exceeds the one-shot "
            f"{one_shot_error:.3e} by more than {_CHUNKED_ERROR_MARGIN:.0e}"
        )
        # The carried recurrent state takes the same BF16 entry-state roundings, so it is held to the same bound.
        for name, state in (("one-shot", one_shot_recurrent), ("chunked", chunked_recurrent)):
            assert_accurate(
                reference_state.recurrent,
                state,
                name=f"{label} {name} recurrent vs fp32 reference",
                pcc_threshold=0.999,
                nrmse_threshold=0.03,
            )
        one_shot_state_error = float(nrmse(reference_state.recurrent, one_shot_recurrent))
        chunked_state_error = float(nrmse(reference_state.recurrent, chunked_recurrent))
        logger.info(
            f"{label}: recurrent NRMSE vs fp32 reference, one-shot {one_shot_state_error:.3e}, "
            f"chunked {chunked_state_error:.3e}"
        )
        assert chunked_state_error <= one_shot_state_error + _CHUNKED_ERROR_MARGIN, (
            f"{label} chunked recurrent NRMSE {chunked_state_error:.3e} vs the fp32 reference exceeds the one-shot "
            f"{one_shot_state_error:.3e} by more than {_CHUNKED_ERROR_MARGIN:.0e}"
        )
    assert_equal(one_shot_convolution, chunked_convolution, name=f"{label} chunked convolution", bitwise=True)


@_ON_DISTRIBUTED_MESHES
def test_sp_minimal_group_matches_reference_and_is_deterministic(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> None:
    config = KDAConfig(
        hidden_size=128,
        num_heads=8,
        head_k_dim=32,
        head_v_dim=32,
        conv_kernel_size=4,
        norm_eps=1e-5,
    )
    weights = random_weights(config)
    sp_axis = 1 - tensor_parallel_axis
    sp_size = tuple(mesh_device.shape)[sp_axis]
    sequence = sp_size * ttnn.TILE_SIZE
    hidden = torch.randn(1, sequence, config.hidden_size, generator=torch.Generator().manual_seed(2421)).to(
        torch.bfloat16
    )
    expected_output, expected_state = kda_forward_reference(hidden, weights, config)
    expected_convolution = torch.cat(
        (expected_state.q_convolution, expected_state.k_convolution, expected_state.v_convolution), dim=-1
    ).to(torch.bfloat16)
    layer = ttKDA(
        mesh_device,
        config,
        weights,
        tt_ccl=TT_CCL(mesh_device),
        sp_axis=sp_axis,
        tp_axis=tensor_parallel_axis,
        program_config=KDAProgramConfig(recurrence=KDARecurrenceProgramConfig(summary_group_chunks=1)),
        active_seq_len=sequence,
    )
    hidden_tt = _to_sp_input(hidden, mesh_device, sp_axis)

    def run() -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        state = layer.allocate_state(batch_size=1)
        with ttnn.manage_config("throw_exception_on_fallback", True):
            output_tt, state = layer.forward(hidden_tt, state, make_actual_start(layer.device))
        return output_tt, state.recurrent, state.convolution

    (output_tt, recurrent_tt, convolution_tt), mismatch_markers = collect_mesh_accuracy_and_determinism_results(run)
    actual_output = reconstruct_sp_tp_tensor(output_tt, mesh_device, sp_axis, tensor_parallel_axis, tp_dim=2, sp_dim=1)
    assert_accurate(
        expected_output.to(actual_output.dtype),
        actual_output,
        name="SP layer output",
        pcc_threshold=0.999,
        nrmse_threshold=0.015,
    )
    for sp_rank in range(sp_size):
        actual_recurrent = reconstruct_state_at_sp_rank(
            recurrent_tt, mesh_device, sp_axis, tensor_parallel_axis, sp_rank
        )
        actual_convolution = reconstruct_convolution_at_sp_rank(
            convolution_tt,
            mesh_device,
            sp_axis,
            tensor_parallel_axis,
            sp_rank,
            config,
            layer.convolution_page_channels,
        )
        assert_accurate(
            expected_state.recurrent.to(actual_recurrent.dtype),
            actual_recurrent,
            name=f"SP layer recurrent sp_rank={sp_rank}",
            pcc_threshold=0.999,
            nrmse_threshold=0.03,
        )
        assert_accurate(
            expected_convolution.to(actual_convolution.dtype),
            actual_convolution,
            name=f"SP layer convolution sp_rank={sp_rank}",
            pcc_threshold=0.999,
            nrmse_threshold=0.004,
        )
    assert all(marker.item() == 0 for marker in mismatch_markers), "SP layer is not bit-identical across runs"
