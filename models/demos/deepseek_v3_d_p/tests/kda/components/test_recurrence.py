# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Blackhole contract tests for the KDA recurrence component."""

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.kda.ops import kda_recurrent_reference, sigmoid_gated_rms_norm_reference
from models.demos.deepseek_v3_d_p.tests.kda.chronology_oracle import chronological_topology
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.kda.utils import (
    collect_mesh_accuracy_and_determinism_results,
    kda_device_params,
    reconstruct_state_at_sp_rank,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tt.kda import recurrence
from models.demos.deepseek_v3_d_p.tt.kda.config import KDARecurrenceProgramConfig
from models.demos.deepseek_v3_d_p.tt.kda.relay_chunk_scan import OutputNorm

pytestmark = run_for_blackhole()

_ON_4X4_STAGE = pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4")
# The distributed recurrence on LoudBox, and on one 4x4 prefill stage (a Galaxy tray half) with its deployed
# layout: SP=4 on the axis-0 line, TP=4 on the axis-1 ring.
_ON_DISTRIBUTED_MESHES = pytest.mark.parametrize(
    "mesh_device,device_params,tensor_parallel_axis",
    [
        pytest.param((2, 4), kda_device_params((2, 4)), 1, id="2x4-tp1"),
        pytest.param((4, 2), kda_device_params((4, 2)), 1, id="4x2-tp1"),
        pytest.param(
            (4, 4),
            kda_device_params((4, 4)),
            1,
            marks=_ON_4X4_STAGE,
            id="4x4-torus-x",
        ),
        pytest.param(
            (4, 4),
            kda_device_params((4, 4), wrap_both_axes=True),
            1,
            marks=_ON_4X4_STAGE,
            id="4x4-torus-xy",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


def _to_mesh(
    tensor: torch.Tensor,
    mesh_device: ttnn.MeshDevice,
    mesh_dims: tuple[int | None, int | None],
    dtype: ttnn.DataType,
) -> ttnn.Tensor:
    return ttnn.from_torch(
        tensor,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=mesh_dims, mesh_shape=tuple(mesh_device.shape)),
    )


def _reconstruct_recurrence_output(
    tensor: ttnn.Tensor, mesh_device: ttnn.MeshDevice, activation_dims: tuple, heads: int
) -> torch.Tensor:
    """The SP recurrence's token-major [1, T, H*V] output, sharded like its inputs, as [1, T, H, V]."""
    output = ttnn.to_torch(
        tensor, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, tuple(mesh_device.shape), dims=activation_dims)
    )
    return output.reshape(*output.shape[:2], heads, -1)


def _activation_dims(sp_axis: int, tp_axis: int) -> tuple:
    """Token-major activations: the sequence over the SP axis, the heads' columns over the TP axis."""
    dims = [None, None]
    dims[sp_axis], dims[tp_axis] = 1, 2
    return tuple(dims)


_NORM_EPSILON = 1e-6


# The output gate's input width: a few of the relay's K blocks.
_GATE_INPUT = 256


def _output_norm(
    mesh_device: ttnn.MeshDevice,
    sequence: int,
    heads: int,
    local_heads: int,
    dim: int,
    activation_dims: tuple,
    generator: torch.Generator,
) -> tuple[OutputNorm, torch.Tensor, torch.Tensor]:
    """The SP recurrence's gated output norm, with a random BF16 input x (sequence over SP, replicated over TP) and
    gate projection W (heads' columns over TP) and weight, and the gate x @ W and the weight on host."""
    gate_input = torch.randn(1, sequence, _GATE_INPUT, generator=generator).bfloat16().float()
    gate_weight = (torch.randn(_GATE_INPUT, heads * dim, generator=generator) / _GATE_INPUT**0.5).bfloat16().float()
    weight = (1 + 0.1 * torch.randn(dim, generator=generator)).bfloat16().float()
    input_dims = tuple(1 if dim_ == 1 else None for dim_ in activation_dims)
    weight_dims = tuple(1 if dim_ == 2 else None for dim_ in activation_dims)
    norm = OutputNorm(
        gate_input=_to_mesh(gate_input, mesh_device, input_dims, ttnn.bfloat16),
        gate_weight=_to_mesh(gate_weight, mesh_device, weight_dims, ttnn.bfloat16),
        weight=ttnn.from_torch(
            weight,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        ),
        num_heads=local_heads,
        norm_epsilon=_NORM_EPSILON,
        output_dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    gate = gate_input.double() @ gate_weight.double()
    return norm, gate.reshape(1, sequence, heads, dim), weight


_DISTRIBUTED_HEADS = 8


def _distributed_recurrence_case(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> tuple[
    recurrence.KDARecurrence,
    tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, OutputNorm],
    torch.Tensor,
    torch.Tensor,
    int,
    ttnn.Tensor,
]:
    sp_axis = 1 - tensor_parallel_axis
    sequence, heads, dim = 128, _DISTRIBUTED_HEADS, 32
    generator = torch.Generator().manual_seed(1621 + tensor_parallel_axis)
    shape = (1, sequence, heads)
    q = torch.randn(*shape, dim, generator=generator)
    k = torch.randn(*shape, dim, generator=generator)
    v = torch.randn(*shape, dim, generator=generator)
    gate = -0.02 * torch.rand(*shape, dim, generator=generator)
    beta_logits = torch.randn(*shape, generator=generator).to(torch.bfloat16)
    beta = torch.sigmoid(beta_logits.float())
    initial_state = 0.02 * torch.randn(1, heads, dim, dim, generator=generator)
    expected_output, expected_state = kda_recurrent_reference(q, k, v, gate, beta, initial_state)

    activation_dims = _activation_dims(sp_axis, tensor_parallel_axis)
    state_dims = [None, None]
    state_dims[tensor_parallel_axis] = 1
    inputs = (
        _to_mesh(q.reshape(1, sequence, heads * dim), mesh_device, tuple(activation_dims), ttnn.bfloat16),
        _to_mesh(k.reshape(1, sequence, heads * dim), mesh_device, tuple(activation_dims), ttnn.bfloat16),
        _to_mesh(v.reshape(1, sequence, heads * dim), mesh_device, tuple(activation_dims), ttnn.bfloat16),
        _to_mesh(gate.reshape(1, sequence, heads * dim), mesh_device, tuple(activation_dims), ttnn.bfloat16),
        _to_mesh(beta_logits, mesh_device, tuple(activation_dims), ttnn.bfloat16),
        _to_mesh(initial_state, mesh_device, tuple(state_dims), ttnn.float32),
    )
    local_heads = heads // tuple(mesh_device.shape)[tensor_parallel_axis]
    norm, norm_gate, norm_weight = _output_norm(
        mesh_device, sequence, heads, local_heads, dim, activation_dims, generator
    )
    inputs = (*inputs, norm)
    expected_output = sigmoid_gated_rms_norm_reference(
        expected_output, norm_gate, norm_weight, _NORM_EPSILON, dtype=torch.float64
    ).float()
    executor = recurrence.KDARecurrence(
        mesh_device,
        KDARecurrenceProgramConfig(summary_group_chunks=sequence // tuple(mesh_device.shape)[sp_axis] // 32),
        sequence_parallel_axis=sp_axis,
        local_rows=sequence // tuple(mesh_device.shape)[sp_axis],
        heads=local_heads,
        key_dim=dim,
        value_dim=dim,
    )
    actual_start = make_actual_start(mesh_device)
    return executor, inputs, expected_output.to(torch.bfloat16), expected_state, sp_axis, actual_start


def _run_distributed_recurrence(
    executor: recurrence.KDARecurrence,
    inputs: tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, ttnn.Tensor, OutputNorm],
    actual_start: ttnn.Tensor,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    q, k, v, gate, beta, initial_state, output_norm = inputs
    with ttnn.manage_config("throw_exception_on_fallback", True):
        result = executor(
            q=q,
            k=k,
            v=v,
            gate=gate,
            beta=beta,
            beta_logits_column_offset=0,
            initial_state=initial_state,
            actual_start=actual_start,
            output_norm=output_norm,
        )
    return result.output, result.final_state


@_ON_DISTRIBUTED_MESHES
def test_distributed_recurrence_matches_serial_and_is_deterministic(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> None:
    executor, inputs, expected_output, expected_state, sp_axis, actual_start = _distributed_recurrence_case(
        mesh_device, tensor_parallel_axis
    )

    (output_tt, state_tt), mismatch_markers = collect_mesh_accuracy_and_determinism_results(
        lambda: _run_distributed_recurrence(executor, inputs, actual_start)
    )
    ttnn.synchronize_device(mesh_device)
    cache_entries = mesh_device.num_program_cache_entries()
    repeated_output, repeated_state = _run_distributed_recurrence(executor, inputs, actual_start)
    ttnn.synchronize_device(mesh_device)
    assert mesh_device.num_program_cache_entries() == cache_entries
    ttnn.deallocate(repeated_output)
    ttnn.deallocate(repeated_state)
    assert output_tt.dtype == ttnn.bfloat16
    assert state_tt.dtype == ttnn.float32
    assert all(marker.item() == 0 for marker in mismatch_markers), "distributed recurrence is not bit-identical"

    dims = _activation_dims(sp_axis, tensor_parallel_axis)
    actual_output = _reconstruct_recurrence_output(output_tt, mesh_device, dims, _DISTRIBUTED_HEADS)
    actual_state = reconstruct_state_at_sp_rank(state_tt, mesh_device, sp_axis, tensor_parallel_axis, sp_rank=0)
    label = f"tp_axis={tensor_parallel_axis}"
    assert_accurate(expected_output, actual_output, name=f"{label} output", nrmse_threshold=0.02, pcc_threshold=0.999)
    assert_accurate(expected_state, actual_state, name=f"{label} state", nrmse_threshold=0.01, pcc_threshold=0.999)


@_ON_DISTRIBUTED_MESHES
def test_distributed_recurrence_trace_replay_matches_eager(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> None:
    executor, inputs, _, _, sp_axis, actual_start = _distributed_recurrence_case(mesh_device, tensor_parallel_axis)
    eager_output_tt, eager_state_tt = _run_distributed_recurrence(executor, inputs, actual_start)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced_output_tt, traced_state_tt = _run_distributed_recurrence(executor, inputs, actual_start)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)

    dims = _activation_dims(sp_axis, tensor_parallel_axis)
    eager_output = _reconstruct_recurrence_output(eager_output_tt, mesh_device, dims, _DISTRIBUTED_HEADS)
    traced_output = _reconstruct_recurrence_output(traced_output_tt, mesh_device, dims, _DISTRIBUTED_HEADS)
    eager_state = reconstruct_state_at_sp_rank(eager_state_tt, mesh_device, sp_axis, tensor_parallel_axis, sp_rank=0)
    traced_state = reconstruct_state_at_sp_rank(traced_state_tt, mesh_device, sp_axis, tensor_parallel_axis, sp_rank=0)
    ttnn.release_trace(mesh_device, trace_id)

    assert_equal(eager_output, traced_output, name=f"tp_axis={tensor_parallel_axis} traced output", bitwise=True)
    assert_equal(eager_state, traced_state, name=f"tp_axis={tensor_parallel_axis} traced state", bitwise=True)


_STRADDLE_RANKS, _STRADDLE_LOCAL_ROWS = 4, 128


# SP4 along mesh axis 0, on 4x2 (four heads per chip) and on one 4x4 prefill stage (two heads per chip).
@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param((4, 2), kda_device_params((4, 2)), id="mesh-4x2"),
        pytest.param((4, 4), kda_device_params((4, 4)), marks=_ON_4X4_STAGE, id="4x4-torus-x"),
        pytest.param((4, 4), kda_device_params((4, 4), wrap_both_axes=True), marks=_ON_4X4_STAGE, id="4x4-torus-xy"),
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "groups,start,length",
    [
        # Unsplit control at the same geometry: calibrates the gates for a 512-token recurrence.
        pytest.param(1, 0, None, id="g1-unsplit-control"),
        # One group per head: the packed head summaries the relay carries.
        pytest.param(1, 128 + 64, None, id="g1-split-mid-rank1"),
        pytest.param(1, 2 * 128 + 96, None, id="g1-split-one-chunk-head"),
        pytest.param(1, 2 * 128 + 32, None, id="g1-split-one-chunk-tail"),
        pytest.param(1, 128 + 64, 352, id="g1-end-inside-last-rank"),
        # Ranks 3 and 0 hold no valid chunk: the relay must apply their identity summaries.
        pytest.param(1, 128 + 64, 160, id="g1-empty-ranks"),
        pytest.param(1, 128 + 64, 480, id="g1-end-inside-tail"),
        pytest.param(1, 4 * 128 + 128 + 32, None, id="g1-start-beyond-span"),
        # A sequence-parallel head is one group whatever summary_group_chunks asks: these splits (a three- or
        # two-chunk head, a reset at a chunk boundary) must match the one-group path too.
        pytest.param(2, 128 + 32, None, id="g2-split-mid-group1"),
        pytest.param(4, 128 + 32, None, id="g4-split-late-reset"),
        pytest.param(2, 128 + 64, None, id="g2-split-group-boundary"),
        pytest.param(4, 3 * 128 + 96, None, id="g4-split-mid-rank3"),
        pytest.param(2, 128 + 96, 320, id="g2-end-before-tail"),
    ],
)
def test_distributed_recurrence_split_interval_matches_reference(
    mesh_device: ttnn.MeshDevice, groups: int, start: int, length: int | None
) -> None:
    """A start inside a rank splits it into the chronological head and the wrapped tail; every chronological
    segment's output, and the final state, must match the fp32 reference."""
    sp_axis, tp_axis = 0, 1
    sequence, heads, dim = _STRADDLE_RANKS * _STRADDLE_LOCAL_ROWS, 8, 32
    length = sequence if length is None else length
    generator = torch.Generator().manual_seed(7301 + start + length)
    shape = (1, sequence, heads)
    q, k, v = (torch.randn(*shape, dim, generator=generator) for _ in range(3))
    gate = -0.02 * torch.rand(*shape, dim, generator=generator)
    beta_logits = torch.randn(*shape, generator=generator).to(torch.bfloat16)
    initial_state = 0.02 * torch.randn(1, heads, dim, dim, generator=generator)
    topology = chronological_topology(start, _STRADDLE_RANKS, _STRADDLE_LOCAL_ROWS)
    order = [rank * _STRADDLE_LOCAL_ROWS + row for rank, row in topology.chronological_rows()[:length]]
    expected_output, expected_state = kda_recurrent_reference(
        *(t[:, order] for t in (q, k, v, gate, torch.sigmoid(beta_logits.float()))), initial_state
    )

    activation_dims = _activation_dims(sp_axis, tp_axis)
    state_dims = [None, None]
    state_dims[tp_axis] = 1
    q_tt, k_tt, v_tt, gate_tt = (
        _to_mesh(t.reshape(1, sequence, heads * dim), mesh_device, tuple(activation_dims), ttnn.bfloat16)
        for t in (q, k, v, gate)
    )
    beta_tt = _to_mesh(beta_logits, mesh_device, tuple(activation_dims), ttnn.bfloat16)
    state_tt = _to_mesh(initial_state, mesh_device, tuple(state_dims), ttnn.float32)
    local_heads = heads // tuple(mesh_device.shape)[tp_axis]
    norm, norm_gate, norm_weight = _output_norm(
        mesh_device, sequence, heads, local_heads, dim, activation_dims, generator
    )
    expected_output = sigmoid_gated_rms_norm_reference(
        expected_output, norm_gate[:, order], norm_weight, _NORM_EPSILON, dtype=torch.float64
    ).float()
    executor = recurrence.KDARecurrence(
        mesh_device,
        KDARecurrenceProgramConfig(summary_group_chunks=_STRADDLE_LOCAL_ROWS // 32 // groups),
        sequence_parallel_axis=sp_axis,
        local_rows=_STRADDLE_LOCAL_ROWS,
        heads=local_heads,
        key_dim=dim,
        value_dim=dim,
    )
    actual_start = make_actual_start(mesh_device, start)
    actual_end = make_actual_start(mesh_device, start + length)
    with ttnn.manage_config("throw_exception_on_fallback", True):
        result = executor(
            q=q_tt,
            k=k_tt,
            v=v_tt,
            gate=gate_tt,
            beta=beta_tt,
            beta_logits_column_offset=0,
            initial_state=state_tt,
            actual_start=actual_start,
            actual_end=actual_end,
            output_norm=norm,
        )
    ttnn.synchronize_device(mesh_device)

    output = _reconstruct_recurrence_output(result.output, mesh_device, tuple(activation_dims), heads)[:, order].float()
    label = f"G={groups} start={start} length={length}"
    assert_accurate(expected_output, output, name=f"{label} output", nrmse_threshold=0.02, pcc_threshold=0.999)
    # A fault confined to one rank's head or tail must not average away: gate every chronological segment.
    boundaries = [0, topology.head_rows] + [
        topology.head_rows + step * _STRADDLE_LOCAL_ROWS for step in range(1, _STRADDLE_RANKS)
    ]
    for begin, end in zip(boundaries, boundaries[1:] + [sequence]):
        if begin < min(end, length):
            assert_accurate(
                expected_output[:, begin : min(end, length)],
                output[:, begin : min(end, length)],
                name=f"{label} output rows {begin}:{min(end, length)}",
                nrmse_threshold=0.03,
                pcc_threshold=0.999,
            )
    # The final state follows a separated tail only when the interval reaches it. After 512 tokens such intervals
    # measure ~1.1-1.2% state NRMSE and the prefix path ~0.7%; the source of the gap is not established, so each
    # path has its own gate.
    reaches_tail = length > topology.head_rows + (_STRADDLE_RANKS - 1) * _STRADDLE_LOCAL_ROWS
    state_threshold = 0.015 if reaches_tail else 0.01
    for sp_rank in range(_STRADDLE_RANKS):
        actual_state = reconstruct_state_at_sp_rank(result.final_state, mesh_device, sp_axis, tp_axis, sp_rank)
        assert_accurate(
            expected_state,
            actual_state,
            name=f"{label} state rank={sp_rank}",
            nrmse_threshold=state_threshold,
            pcc_threshold=0.999,
        )
