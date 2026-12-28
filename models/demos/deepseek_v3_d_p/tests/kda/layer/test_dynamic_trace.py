# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Changing actual_start values use one capture, including transitions into/out of local splits."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.kda import kda_forward_reference
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.kda.utils import (
    KIMI_K3_CONVOLUTION_NRMSE,
    LayerNrmseThresholds,
    assert_matches_reference,
    build_layer,
    deallocate_state,
    kda_device_params,
    mla_row_permutation,
    reference_case,
    to_sp_input,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_mesh
from tt_py_test_utils_common.measure.accuracy import assert_equal


@pytest.mark.parametrize(
    "mesh_device,sp_axis,tp_axis,local_rows,device_params",
    [
        ((1, 8), 0, 1, 2560, kda_device_params((1, 8))),
        ((2, 4), 0, 1, 2560, kda_device_params((2, 4))),
        ((2, 4), 0, 1, 640, kda_device_params((2, 4))),
        ((4, 2), 0, 1, 640, kda_device_params((4, 2))),
        ((4, 2), 0, 1, 2560, kda_device_params((4, 2))),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_changing_actual_start_single_capture(mesh_device, sp_axis, tp_axis, device_params, local_rows):
    p = tuple(mesh_device.shape)[sp_axis]
    config, weights, hidden, expected_output, expected_state = reference_case(p * local_rows)
    layer = build_layer(
        mesh_device, config, weights, sp_axis, tp_axis, summary_group_chunks=20, active_seq_len=hidden.shape[1]
    )
    actual_start = make_actual_start(mesh_device, 0)
    hidden_tt = to_sp_input(hidden, mesh_device, sp_axis)
    initial = layer.allocate_state(batch_size=1)
    trace = None
    output = state = None

    def snapshots(tensors):
        return [ttnn.to_torch(s).clone() for t in tensors for s in ttnn.get_device_tensors(t)]

    initial_snapshot = snapshots((initial.recurrent, initial.convolution))
    try:
        for _ in range(2):
            warm, carry = layer.forward(hidden_tt, initial, actual_start)
            ttnn.synchronize_device(mesh_device)
            for t in (warm, carry.recurrent, carry.convolution):
                ttnn.deallocate(t)
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        output, state = layer.forward(hidden_tt, initial, actual_start)
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        actual_start_values = [
            0,
            32,
            640,
            1312,
            2528,
            local_rows,
            local_rows + 1312,
            (p - 1) * local_rows + 320,
            2 * p * local_rows + 32,
            0,
        ]
        for actual_start_value in actual_start_values:
            permutation = mla_row_permutation(actual_start_value, p, local_rows)
            source = to_sp_input(hidden[:, permutation, :], mesh_device, sp_axis)
            ttnn.copy(source, hidden_tt)
            ttnn.deallocate(source)
            source = make_actual_start(mesh_device, actual_start_value)
            ttnn.copy(source, actual_start)
            ttnn.deallocate(source)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            assert_matches_reference(
                output_tt=output,
                state=state,
                permutation=permutation,
                expected_output=expected_output,
                expected_state=expected_state,
                mesh_device=mesh_device,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                config=config,
                page_channels=layer.convolution_page_channels,
                label=f"dynamic SP{p} actual_start_value={actual_start_value}",
                state_linf_threshold=0.65 if local_rows == 2560 else 0.6,
                nrmse=LayerNrmseThresholds(output=0.02, recurrent=0.03, convolution=0.003),
            )
            before = snapshots((output, state.recurrent, state.convolution))
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            for i, (a, b) in enumerate(
                zip(before, snapshots((output, state.recurrent, state.convolution)), strict=True)
            ):
                assert_equal(
                    a, b, name=f"dynamic replay SP{p} actual_start_value={actual_start_value} shard={i}", bitwise=True
                )
            for i, (a, b) in enumerate(
                zip(initial_snapshot, snapshots((initial.recurrent, initial.convolution)), strict=True)
            ):
                assert_equal(a, b, name=f"immutable input carry shard={i}", bitwise=True)
        # A cache owner advances carries outside the captured layer. Reuse the
        # same input addresses and verify that the layer leaves those inputs intact.
        reference_state = expected_state
        for chunk, actual_start_value in enumerate((p * local_rows + 32, 2 * p * local_rows + 640), 1):
            ttnn.copy(state.recurrent, initial.recurrent)
            ttnn.copy(state.convolution, initial.convolution)
            carry_before = snapshots((initial.recurrent, initial.convolution))
            assert all(torch.count_nonzero(t) for t in carry_before)
            expected, reference_state = kda_forward_reference(hidden, weights, config, reference_state)
            permutation = mla_row_permutation(actual_start_value, p, local_rows)
            source = to_sp_input(hidden[:, permutation, :], mesh_device, sp_axis)
            ttnn.copy(source, hidden_tt)
            ttnn.deallocate(source)
            source = make_actual_start(mesh_device, actual_start_value)
            ttnn.copy(source, actual_start)
            ttnn.deallocate(source)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            assert_matches_reference(
                output_tt=output,
                state=state,
                permutation=permutation,
                expected_output=expected.bfloat16(),
                expected_state=reference_state,
                mesh_device=mesh_device,
                sp_axis=sp_axis,
                tp_axis=tp_axis,
                config=config,
                page_channels=layer.convolution_page_channels,
                label=f"dynamic continuation SP{p} chunk={chunk}",
                state_linf_threshold=0.65 if local_rows == 2560 else 0.6,
                nrmse=LayerNrmseThresholds(output=0.02, recurrent=0.03, convolution=0.003),
            )
            for i, (a, b) in enumerate(
                zip(carry_before, snapshots((initial.recurrent, initial.convolution)), strict=True)
            ):
                assert_equal(a, b, name=f"immutable continuation carry shard={i}", bitwise=True)
    finally:
        if trace is not None:
            ttnn.release_trace(mesh_device, trace)
        for t in (actual_start, hidden_tt, initial.recurrent, initial.convolution):
            ttnn.deallocate(t)
        if output is not None:
            for t in (output, state.recurrent, state.convolution):
                ttnn.deallocate(t)


@pytest.mark.parametrize(
    "mesh_device,tp_axis,device_params",
    [
        pytest.param((1, 8), 1, kda_device_params((1, 8)), id="SP1xTP8"),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("local_rows", [640, 2560])
def test_production_local_trace(mesh_device, tp_axis, device_params, local_rows) -> None:
    axis = 1 - tp_axis
    sp = tuple(mesh_device.shape)[axis]
    # Use the established production K128 PCC policy for SP1; the small SP2
    # oracle's recurrent peak-error envelope is not calibrated for this geometry.
    from models.demos.deepseek_v3_d_p.tests.kda.reference_cache import load_or_compute_cpu_reference
    from models.demos.deepseek_v3_d_p.tests.kda.utils import make_kimi_k3_device_case, make_synthetic_kimi_k3_test_case

    case = make_synthetic_kimi_k3_test_case(sequence=local_rows)
    config, hidden = case.config, case.hidden
    expected_output, expected_state, _ = load_or_compute_cpu_reference(case)
    expected_output = expected_output.bfloat16()
    layer, unused = make_kimi_k3_device_case(mesh_device, case, tensor_parallel_axis=tp_axis, cache_weights=False)
    ttnn.deallocate(unused)
    for actual_start in (0, local_rows, 32, (sp - 1) * local_rows + 320):
        actual_start_tt = make_actual_start(mesh_device, actual_start)
        permutation = mla_row_permutation(actual_start, sp, local_rows)
        hidden_tt = to_sp_input(hidden[:, permutation, :], mesh_device, axis)
        state = layer.allocate_state(batch_size=1)
        for _ in range(2):
            output, next_state = layer.forward(hidden_tt, state, actual_start_tt)
            ttnn.synchronize_device(mesh_device)
            ttnn.deallocate(output)
            deallocate_state(next_state)
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        output, next_state = layer.forward(hidden_tt, state, actual_start_tt)
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)

        try:
            for _ in range(2):
                ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
                assert_matches_reference(
                    output_tt=output,
                    state=next_state,
                    permutation=permutation,
                    expected_output=expected_output,
                    expected_state=expected_state,
                    mesh_device=mesh_device,
                    sp_axis=axis,
                    tp_axis=tp_axis,
                    config=config,
                    page_channels=layer.convolution_page_channels,
                    label=f"compact SP{sp} start={actual_start}",
                    state_linf_threshold=None,
                    pcc_threshold=0.9995,
                    nrmse=LayerNrmseThresholds(output=0.015, recurrent=0.05, convolution=KIMI_K3_CONVOLUTION_NRMSE),
                )
        finally:
            ttnn.release_trace(mesh_device, trace)
            ttnn.deallocate(output)
            deallocate_state(next_state)
            deallocate_state(state)
        ttnn.deallocate(hidden_tt)
        ttnn.deallocate(actual_start_tt)


@flash_stage_mesh(trace_region_size=128 << 20)
def test_flash_gdp_relay_trace(mesh_device, device_params, request):
    """A single capture follows alternating slots, a split rank, new prompts and short continuations."""
    import os

    from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.kda.utils import _device_shards
    from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_reader
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
    from models.demos.deepseek_v3_d_p.tt.kda.multi_update import TtMultiUpdateKDA, multi_update_bounds
    from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import device_scalar
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, FlashStage
    from models.demos.deepseek_v3_d_p.tt.mla.rope import write_chunk_metadata
    from tt_py_test_utils_common.measure.accuracy import assert_accurate
    from tt_py_test_utils_common.measure.trace import TracedStep

    if not os.getenv("M5_CHECKPOINT"):
        pytest.skip("set M5_CHECKPOINT for the Flash multi-update relay case")
    mesh = mesh_device
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=(0,))
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=2)
    state = stage.allocate_caches(mesh)
    block = TtMultiUpdateKDA(
        mesh,
        ref.w[0],
        stage.layout.geo,
        chunk_size=stage.layout.chunk,
        max_seq_len=stage.layout.max_seq,
        eps=ref.eps,
        decay_lower_bound=ref.cfg["linear_decay_lower_bound"],
    )
    generator = torch.Generator().manual_seed(438)
    chunks = (
        (0, 0, 1600),
        (1, 0, CHUNK),
        (0, 1600, CHUNK),
        (1, CHUNK, 1),
        (0, 4160, 2),
        (1, 0, CHUNK),
        (0, 0, CHUNK),
        (1, CHUNK, CHUNK),
        (1, 2 * CHUNK, 672),
        (1, 5792, CHUNK),
        (1, 8352, 1),
        (1, 0, 2),
    )

    def live(y, start, length):
        order = rotate_chunk_tokens(list(range(CHUNK)), start, 4)
        out = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
        return out.reshape(CHUNK, -1)[torch.tensor(order).argsort()[:length]].clone()

    read = flash_stage_reader(mesh, stage, state, ref.cfg)
    cases, users, ends = [], {}, {}
    # Compare mixed placement against all-DRAM preparation with the same state.
    chosen = block.scan.preparation_l1_mask
    block.scan.preparation_l1_mask = 0
    for slot, start, length in chunks:
        if start == 0:
            users[slot] = ref.new_state(9000)
        ctx = ref.chunk_context(0, start, length, users[slot])
        ids = torch.randint(0, ref.cfg["vocab_size"], (CHUNK,), generator=generator)
        hidden = ref.embed_weight()[ids].float().repeat_interleave(3, dim=0)
        tokens = ref.component(0, "attn_norm")(ctx, hidden).bfloat16()
        order = rotate_chunk_tokens(list(range(CHUNK)), start, 4)
        x = chunk_to_device(mesh, tokens[order][None, None], (2, 3))
        value = block.forward_slot(x, state.kda_states, layer=0, slot=slot, start=start, length=length)
        y = live(value, start, length)
        expected = ref.component(0, "attention")(ctx, tokens[:length].float())
        ends[slot] = start + length
        snapshots = {s: (end, read(0, s, end)) for s, end in ends.items()}
        snapshot = snapshots[slot][1]
        for name, got, want in (
            ("projection", y.float(), expected),
            ("carry", snapshot["gdp_state"], ctx.state.rec),
            ("history", snapshot["conv_state"], ctx.state.conv),
        ):
            assert_accurate(
                want.float(), got.float(), name=f"GDP {name} at {start}", pcc_threshold=0.995, nrmse_threshold=0.02
            )
        cases.append((x, y, snapshots))
        ttnn.deallocate(value)

    block.scan.preparation_l1_mask = chosen
    assert block.scan._affine_relay.cores_per_head == 6
    metadata = tuple(ttnn.reshape(device_scalar(mesh, n), (1, 1, 1, 1)) for n in (0, 0, CHUNK))
    staged = ttnn.clone(cases[0][0])

    def run():
        bounds = multi_update_bounds(mesh, 0, 0, CHUNK, block.updates, metadata)
        return block.forward_slot(staged, state.kda_states, layer=0, slot=0, start=0, bounds=bounds)

    ttnn.deallocate(run())
    with TracedStep(mesh, run) as trace:
        trace.capture()
        for (slot, start, length), (x, want, slots) in zip(chunks, cases, strict=True):
            write_chunk_metadata(metadata, (slot, start, start + length), mesh_device=mesh, chunk_size_global=CHUNK)
            ttnn.copy(x, staged)
            trace.replay()
            torch.testing.assert_close(live(trace.output, start, length), want, atol=0, rtol=0)
            for s, (end, prior) in slots.items():
                torch.testing.assert_close(read(0, s, end), prior, atol=0, rtol=0)
    # The last two SP owners in each column each have one unused lane.
    slabs = state.kda_states
    carry = torch.stack(_device_shards(slabs.recurrent))
    for slot in ends:
        entry = carry[:, slabs.batch_index(slot, 0)]
        assert not entry.reshape(4, 4, 3, 128, 128)[2:, :, 2].count_nonzero()
