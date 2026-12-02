# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Blackhole contract tests for the KDA recurrence component."""

import time
from typing import Literal

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.reference.kda.ops import kda_recurrent_reference, sigmoid_gated_rms_norm_reference
from models.demos.deepseek_v3_d_p.tests.kda.chronology_oracle import chronological_topology
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.kda.utils import (
    distributed_prefix,
    kda_device_params,
    pack_complement,
    reconstruct_state_at_sp_rank,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, measure_accuracy
from models.demos.deepseek_v3_d_p.tests.measure.determinism import assert_deterministic
from models.demos.deepseek_v3_d_p.tt.kda import recurrence
from models.demos.deepseek_v3_d_p.tt.kda.config import KDARecurrenceProgramConfig
from models.demos.deepseek_v3_d_p.tt.kda.relay_chunk_scan import OutputNorm

pytestmark = run_for_blackhole()

_ON_4X4_STAGE = pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4")
# The distributed recurrence on LoudBox with TP on either axis, and on one 4x4 prefill stage (a Galaxy
# tray half) with its deployed layout: TP=4 on the axis-0 line, SP=4 on the axis-1 ring.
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


def _to_device(tensor: torch.Tensor, device: ttnn.Device, dtype: ttnn.DataType) -> ttnn.Tensor:
    return ttnn.from_torch(
        tensor,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _recurrence(
    device: ttnn.Device,
    q: ttnn.Tensor,
    v: ttnn.Tensor,
    beta: ttnn.Tensor,
    *,
    summary_group_chunks: int = 8,
    local_scan_strategy: Literal["direct", "grouped"] = "direct",
) -> recurrence.KDARecurrence:
    return recurrence.KDARecurrence(
        device,
        KDARecurrenceProgramConfig(
            summary_group_chunks=summary_group_chunks,
            local_scan_strategy=local_scan_strategy,
        ),
        sequence_parallel_axis=0,
        local_rows=beta.shape[1],
        heads=beta.shape[2],
        key_dim=q.shape[2] // beta.shape[2],
        value_dim=v.shape[2] // beta.shape[2],
        batch=beta.shape[0],
    )


def _run_recurrence(
    device: ttnn.Device,
    q: ttnn.Tensor,
    k: ttnn.Tensor,
    v: ttnn.Tensor,
    gate: ttnn.Tensor,
    beta: ttnn.Tensor,
    state: ttnn.Tensor,
    *,
    summary_group_chunks: int = 8,
    local_scan_strategy: Literal["direct", "grouped"] = "direct",
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    executor = _recurrence(
        device, q, v, beta, summary_group_chunks=summary_group_chunks, local_scan_strategy=local_scan_strategy
    )
    actual_start = make_actual_start(device, 0)
    result = executor(
        q=q, k=k, v=v, gate=gate, beta=beta, beta_logits_column_offset=0, initial_state=state, actual_start=actual_start
    )
    ttnn.deallocate(actual_start)
    return result.final_state, result.output


_CASES = pytest.mark.parametrize(
    "sequence,heads,key_dim,value_dim,summary_group_chunks,local_scan_strategy",
    [
        pytest.param(32, 2, 32, 32, 8, "direct", id="direct-minimal"),
        pytest.param(64, 2, 32, 128, 8, "direct", id="direct-nonsquare-state"),
        pytest.param(256, 2, 32, 32, 2, "grouped", id="grouped-minimal"),
        pytest.param(2816, 12, 128, 128, 11, "grouped", id="grouped-non-power-of-two"),
        pytest.param(5120, 1, 128, 128, 8, "grouped", id="grouped-production-length"),
        pytest.param(5152, 2, 32, 32, 7, "grouped", id="grouped-tail-chunk"),
        pytest.param(5152, 12, 128, 128, 20, "direct", id="direct-long-sequence"),
    ],
)


def _case_inputs(sequence: int, heads: int, key_dim: int, value_dim: int) -> tuple[torch.Tensor, ...]:
    """Host q, k, v, gate, beta logits, beta and initial state of one case."""
    generator = torch.Generator().manual_seed(401 + sequence + heads)
    shape = (1, sequence, heads)
    q = torch.randn(*shape, key_dim, generator=generator)
    k = torch.randn(*shape, key_dim, generator=generator)
    v = torch.randn(*shape, value_dim, generator=generator)
    gate = -0.02 * torch.rand(*shape, key_dim, generator=generator)
    beta_logits = torch.randn(*shape, generator=generator).to(torch.bfloat16)
    beta = torch.sigmoid(beta_logits.float())
    state = 0.02 * torch.randn(1, heads, key_dim, value_dim, generator=generator)
    return q, k, v, gate, beta_logits, beta, state


def _case_device_inputs(device: ttnn.Device, q, k, v, gate, beta_logits, state) -> tuple[ttnn.Tensor, ...]:
    _, sequence, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    return (
        _to_device(q.reshape(1, sequence, heads * key_dim), device, ttnn.bfloat16),
        _to_device(k.reshape(1, sequence, heads * key_dim), device, ttnn.bfloat16),
        _to_device(v.reshape(1, sequence, heads * value_dim), device, ttnn.bfloat16),
        _to_device(gate.reshape(1, sequence, heads * key_dim), device, ttnn.bfloat16),
        _to_device(beta_logits, device, ttnn.bfloat16),
        _to_device(state, device, ttnn.float32),
    )


@_CASES
@pytest.mark.use_module_device
def test_recurrence_is_deterministic(
    device: ttnn.Device,
    sequence: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    summary_group_chunks: int,
    local_scan_strategy: Literal["direct", "grouped"],
) -> None:
    q, k, v, gate, beta_logits, _, state = _case_inputs(sequence, heads, key_dim, value_dim)
    q_tt, k_tt, v_tt, gate_tt, beta_tt, state_tt = _case_device_inputs(device, q, k, v, gate, beta_logits, state)
    # Built once, outside the step: a trace cannot capture the host write of actual_start.
    executor = _recurrence(
        device,
        q_tt,
        v_tt,
        beta_tt,
        summary_group_chunks=summary_group_chunks,
        local_scan_strategy=local_scan_strategy,
    )
    actual_start = make_actual_start(device, 0)

    def run() -> tuple[ttnn.Tensor, ttnn.Tensor]:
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
            )
        return result.output, result.final_state

    label = f"H={heads},K={key_dim},V={value_dim},T={sequence},group={summary_group_chunks}"
    assert_deterministic(device, run, name=label, outputs=["output", "final state"])


@_CASES
@pytest.mark.use_module_device
def test_recurrence_matches_reference(
    device: ttnn.Device,
    sequence: int,
    heads: int,
    key_dim: int,
    value_dim: int,
    summary_group_chunks: int,
    local_scan_strategy: Literal["direct", "grouped"],
) -> None:
    q, k, v, gate, beta_logits, beta, state = _case_inputs(sequence, heads, key_dim, value_dim)
    print("KDA_CPU_REFERENCE_CACHE=disabled; computing deterministic operation oracle", flush=True)
    reference_start = time.perf_counter()
    golden_output, golden_state = kda_recurrent_reference(q, k, v, gate, beta, state)
    golden_output = golden_output.to(torch.bfloat16)
    print(f"KDA_CPU_REFERENCE_SECONDS={time.perf_counter() - reference_start:.3f}", flush=True)

    with ttnn.manage_config("throw_exception_on_fallback", True):
        final_state_tt, output_tt = _run_recurrence(
            device,
            *_case_device_inputs(device, q, k, v, gate, beta_logits, state),
            summary_group_chunks=summary_group_chunks,
            local_scan_strategy=local_scan_strategy,
        )
    actual_output, actual_state = ttnn.to_torch(output_tt), ttnn.to_torch(final_state_tt)

    assert final_state_tt.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    actual_output = actual_output.reshape(1, heads, sequence, value_dim).permute(0, 2, 1, 3)
    label = f"H={heads},K={key_dim},V={value_dim},T={sequence},group={summary_group_chunks}"
    failures = [
        *measure_accuracy(
            golden_output, actual_output, name=f"{label} output", pcc_threshold=0.999, nrmse_threshold=0.02
        ).failures,
        *measure_accuracy(
            golden_state, actual_state, name=f"{label} state", pcc_threshold=0.999, nrmse_threshold=0.02
        ).failures,
    ]
    assert not failures, "\n".join(failures)


@pytest.mark.use_module_device
def test_grouped_scan_preserves_weak_decay_across_group_sizes(device: ttnn.Device) -> None:
    sequence, heads, dim = 5120, 1, 32
    generator = torch.Generator().manual_seed(9401)
    shape = (1, sequence, heads, dim)
    q = torch.randn(*shape, generator=generator)
    k = torch.randn(*shape, generator=generator)
    v = torch.randn(*shape, generator=generator)
    gate = torch.full(shape, -1e-5)
    beta_logits = torch.randn(1, sequence, heads, generator=generator).to(torch.bfloat16)
    beta = torch.sigmoid(beta_logits.float())
    state = 0.02 * torch.randn(1, heads, dim, dim, generator=generator)
    golden_output, golden_state = kda_recurrent_reference(q, k, v, gate, beta, state)
    golden_output = golden_output.to(torch.bfloat16)

    with ttnn.manage_config("throw_exception_on_fallback", True):
        state_eight, output_eight_tt = _run_recurrence(
            device,
            _to_device(q.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(k.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(v.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(gate.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(beta_logits, device, ttnn.bfloat16),
            _to_device(state, device, ttnn.float32),
            summary_group_chunks=8,
            local_scan_strategy="grouped",
        )

    ttnn.synchronize_device(device)

    with ttnn.manage_config("throw_exception_on_fallback", True):
        state_two, output_two_tt = _run_recurrence(
            device,
            _to_device(q.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(k.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(v.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(gate.reshape(1, sequence, heads * dim), device, ttnn.bfloat16),
            _to_device(beta_logits, device, ttnn.bfloat16),
            _to_device(state, device, ttnn.float32),
            summary_group_chunks=2,
            local_scan_strategy="grouped",
        )

    output_eight = ttnn.to_torch(output_eight_tt).reshape(1, sequence, heads, dim)
    output_two = ttnn.to_torch(output_two_tt).reshape(1, sequence, heads, dim)
    label = "weak-decay production contract"
    assert_accurate(
        golden_output, output_eight, name=f"{label} grouped output", nrmse_threshold=0.02, pcc_threshold=0.999
    )
    assert_accurate(
        output_two,
        output_eight,
        name=f"{label} group-size output invariance",
        pcc_threshold=0.9999,
        nrmse_threshold=0.01,
    )
    assert_accurate(
        ttnn.to_torch(state_two),
        ttnn.to_torch(state_eight),
        name=f"{label} group-size state invariance",
        pcc_threshold=0.9999,
        nrmse_threshold=0.007,
    )
    assert_accurate(
        golden_state,
        ttnn.to_torch(state_eight),
        name=f"{label} grouped state",
        nrmse_threshold=0.02,
        pcc_threshold=0.999,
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
def test_distributed_recurrence_is_deterministic(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> None:
    executor, inputs, _, _, _, actual_start = _distributed_recurrence_case(mesh_device, tensor_parallel_axis)
    assert_deterministic(
        mesh_device,
        lambda: _run_distributed_recurrence(executor, inputs, actual_start),
        name=f"distributed recurrence tp_axis={tensor_parallel_axis}",
        outputs=["output", "state"],
    )


@_ON_DISTRIBUTED_MESHES
def test_distributed_recurrence_matches_serial(
    mesh_device: ttnn.MeshDevice,
    tensor_parallel_axis: int,
) -> None:
    executor, inputs, expected_output, expected_state, sp_axis, actual_start = _distributed_recurrence_case(
        mesh_device, tensor_parallel_axis
    )

    output_tt, state_tt = _run_distributed_recurrence(executor, inputs, actual_start)
    ttnn.synchronize_device(mesh_device)
    cache_entries = mesh_device.num_program_cache_entries()
    repeated_output, repeated_state = _run_distributed_recurrence(executor, inputs, actual_start)
    ttnn.synchronize_device(mesh_device)
    assert mesh_device.num_program_cache_entries() == cache_entries
    ttnn.deallocate(repeated_output)
    ttnn.deallocate(repeated_state)
    assert output_tt.dtype == ttnn.bfloat16
    assert state_tt.dtype == ttnn.float32

    dims = _activation_dims(sp_axis, tensor_parallel_axis)
    actual_output = _reconstruct_recurrence_output(output_tt, mesh_device, dims, _DISTRIBUTED_HEADS)
    actual_state = reconstruct_state_at_sp_rank(state_tt, mesh_device, sp_axis, tensor_parallel_axis, sp_rank=0)
    label = f"tp_axis={tensor_parallel_axis}"
    assert_accurate(expected_output, actual_output, name=f"{label} output", nrmse_threshold=0.02, pcc_threshold=0.999)
    assert_accurate(expected_state, actual_state, name=f"{label} state", nrmse_threshold=0.01, pcc_threshold=0.999)


_STRADDLE_RANKS, _STRADDLE_LOCAL_ROWS = 4, 128


# SP4 along mesh axis 1, on 2x4 and on 8x4 (one head per chip over 8 TP ranks).
@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param((2, 4), kda_device_params((2, 4)), id="mesh-2x4"),
        pytest.param(
            (8, 4),
            kda_device_params((8, 4)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="galaxy-8x4",
        ),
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
    sp_axis, tp_axis = 1, 0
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


@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [kda_device_params((2, 4))], indirect=True)
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_distributed_prefix_preserves_noncommuting_order_and_tp_lines(
    mesh_device: ttnn.MeshDevice, order: tuple[int, ...]
) -> None:
    a = torch.eye(32).repeat(2, 4, 1, 1)
    a[0, :, 0, 1] = 0.5
    a[1, :, 1, 0] = 0.25
    b = torch.stack([torch.full((4, 32, 32), 0.125 * (rank + 1)) for rank in range(2)])
    initial = torch.stack([torch.eye(32) * (tp + 1) for tp in range(4)]).unsqueeze(0)
    assert not torch.equal(a[0] @ a[1], a[1] @ a[0])

    def to_mesh(host: torch.Tensor, dims: tuple[int | None, int | None]) -> ttnn.Tensor:
        tensor = ttnn.from_torch(
            host,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=(2, 4)),
        )
        return ttnn.reshape(tensor, (1, 32, 32))

    # Each rank's packed complement form [E | B], E = A - I (exact in BF16 here), as the packed summary head
    # publishes it.
    packed = pack_complement(a, b, mesh_device, ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(2, 4)))
    entry, final = distributed_prefix(
        packed,
        to_mesh(initial, (None, 1)),
        sequence_parallel_axis=0,
        compute_config=ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
        ),
        actual_start=make_actual_start(mesh_device, order[0] * 32),
        local_rows=32,
    )
    carry = initial[0]
    entries = {}
    for rank in order:
        entries[rank] = carry
        carry = a[rank] @ carry + b[rank]
    for index, (local_entry, local_final) in enumerate(
        zip(ttnn.get_device_tensors(entry), ttnn.get_device_tensors(final), strict=True)
    ):
        rank, tp = divmod(index, 4)
        assert_accurate(
            entries[rank][tp].unsqueeze(0),
            ttnn.to_torch(local_entry),
            name=f"entry rank={rank} tp={tp}",
            nrmse_threshold=1e-06,
            pcc_threshold=0.999,
        )
        assert_accurate(
            carry[tp].unsqueeze(0),
            ttnn.to_torch(local_final),
            name=f"final rank={rank} tp={tp}",
            nrmse_threshold=1e-06,
            pcc_threshold=0.999,
        )


@pytest.mark.use_module_device
@pytest.mark.parametrize("case", ["nondivisible", "capacity"])
def test_explicit_grouping_rejects_infeasible_geometry(device, case, expect_error):
    grid = device.compute_with_storage_grid_size()
    heads = grid.x * grid.y + 1 if case == "capacity" else 1
    with expect_error(ValueError, "summary owners" if case == "capacity" else "must divide"):
        recurrence.KDARecurrence(
            device,
            KDARecurrenceProgramConfig(
                local_scan_strategy="grouped", summary_group_chunks=1 if case == "capacity" else 8
            ),
            sequence_parallel_axis=0,
            local_rows=640,
            heads=heads,
            key_dim=32,
            value_dim=32,
        )
