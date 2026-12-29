# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Command lists need no warm-up run: the first call of every op below happens while recording.

import sys

import pytest
import torch
import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

SHAPE = (1, 1, 64, 128)


@pytest.fixture
def builder(device):
    builder = ttnn.CommandListBuilder(device)
    yield builder
    if builder.is_recording:
        builder.__exit__(None, None, None)
    builder.deallocate()


@pytest.fixture
def command_lists(device):
    # Lists hold a raw device reference, so release them before the device closes.
    lists = []
    yield lists
    for command_list in lists:
        command_list.deallocate()


def allocate_input(device, shape=SHAPE):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)


def write_input(torch_input, device_input):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT), device_input)


def op_chain(x):
    # Intermediates stay allocated so nothing else is placed at the addresses replays write.
    relu = ttnn.relu(x)
    exp = ttnn.exp(relu)
    out = ttnn.softmax(exp, dim=-1)
    return out, [relu, exp]


def torch_op_chain(x):
    return torch.softmax(torch.exp(torch.relu(x.float())), dim=-1)


@skip_for_slow_dispatch()
@pytest.mark.parametrize("blocking", [True, False])
def test_record_build_replay(device, builder, command_lists, blocking):
    device_input = allocate_input(device)

    with builder:
        out, intermediates = op_chain(device_input)
    assert not builder.is_recording

    command_list = builder.build(cq_id=0)
    command_lists.append(command_list)
    assert command_list.cq_id == 0

    # Replays read whatever the input buffer holds, so new data needs no update_args.
    for _ in range(3):
        torch_input = torch.randn(SHAPE, dtype=torch.bfloat16)
        write_input(torch_input, device_input)
        command_list.enqueue(blocking=blocking, check_memory_hazards=True)
        assert_with_pcc(torch_op_chain(torch_input), ttnn.to_torch(out).float(), pcc=0.99)


@skip_for_slow_dispatch()
def test_same_op_recorded_twice_with_different_inputs(device, builder, command_lists):
    input_a = allocate_input(device)
    input_b = allocate_input(device)
    num_entries_before = device.num_program_cache_entries()
    with builder:
        out_a = ttnn.relu(input_a)
        out_b = ttnn.relu(input_b)
    # The second relu is a program cache hit, so both recordings come from the same cached program.
    assert device.num_program_cache_entries() - num_entries_before == 1

    command_list = builder.build()
    command_lists.append(command_list)
    torch_a = torch.randn(SHAPE, dtype=torch.bfloat16)
    torch_b = torch.randn(SHAPE, dtype=torch.bfloat16)
    write_input(torch_a, input_a)
    write_input(torch_b, input_b)
    command_list.enqueue(check_memory_hazards=True)
    assert_with_pcc(torch.relu(torch_a.float()), ttnn.to_torch(out_a).float(), pcc=0.99)
    assert_with_pcc(torch.relu(torch_b.float()), ttnn.to_torch(out_b).float(), pcc=0.99)


@skip_for_slow_dispatch()
def test_dram_overlap_check_rejects_partial_overlap(device, builder, command_lists, expect_error):
    # 64 and 32 tiles give different per-bank sizes on both Wormhole (12 banks) and Blackhole (8 banks).
    device_input = allocate_input(device, shape=(1, 1, 256, 256))
    with builder:
        out = ttnn.relu(device_input)
    command_list = builder.build()
    command_lists.append(command_list)

    # The smaller tensor lands in the range `out` just freed and fills only part of it.
    ttnn.deallocate(out)
    smaller = allocate_input(device, shape=(1, 1, 128, 256))
    with expect_error(RuntimeError, "overlaps a live allocation"):
        command_list.enqueue(check_memory_hazards=True)


@skip_for_slow_dispatch()
@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
def test_build_on_two_command_queues(device, builder, command_lists):
    device_input = allocate_input(device)
    with builder:
        out, intermediates = op_chain(device_input)
    command_lists.append(builder.build(cq_id=0))
    command_lists.append(builder.build(cq_id=1))
    # Built lists outlive the builder.
    builder.deallocate()

    for command_list, cq_id in zip(command_lists, [0, 1]):
        assert command_list.cq_id == cq_id
        torch_input = torch.randn(SHAPE, dtype=torch.bfloat16)
        write_input(torch_input, device_input)
        ttnn.synchronize_device(device)
        command_list.enqueue(blocking=True)
        assert_with_pcc(torch_op_chain(torch_input), ttnn.to_torch(out).float(), pcc=0.99)


@skip_for_slow_dispatch()
def test_command_list_keeps_device_alive(device, builder, command_lists):
    device_input = allocate_input(device)
    with builder:
        out = ttnn.relu(device_input)
    refs_before = sys.getrefcount(device)
    command_lists.append(builder.build())
    assert sys.getrefcount(device) == refs_before + 1


@skip_for_slow_dispatch()
@pytest.mark.parametrize("device_params", [{"num_command_queues": 2}], indirect=True)
def test_build_defaults_to_current_command_queue(device, builder, command_lists):
    device_input = allocate_input(device)
    with builder:
        out, intermediates = op_chain(device_input)

    command_lists.append(builder.build())
    assert command_lists[-1].cq_id == 0

    with ttnn.command_queue(1):
        command_lists.append(builder.build())
    assert command_lists[-1].cq_id == 1


@skip_for_slow_dispatch()
def test_clear_and_rerecord(device, builder, command_lists, expect_error):
    device_input = allocate_input(device)
    with builder:
        first_out, first_intermediates = op_chain(device_input)

    builder.clear()
    with expect_error(RuntimeError, "Cannot build an empty CommandList"):
        builder.build()

    with builder:
        out = ttnn.relu(device_input)
    command_list = builder.build()
    command_lists.append(command_list)

    torch_input = torch.randn(SHAPE, dtype=torch.bfloat16)
    write_input(torch_input, device_input)
    command_list.enqueue()
    assert_with_pcc(torch.relu(torch_input.float()), ttnn.to_torch(out).float(), pcc=0.99)


@skip_for_slow_dispatch()
def test_legacy_op_is_rejected(device, builder, command_lists, expect_error):
    device_input = allocate_input(device)
    device_output = allocate_input(device)
    # generic_op runs a ProgramDescriptor, the legacy program path no ported op uses (as in the LegacyOpIsRejected
    # gtest). Command lists are Metal 2.0 only.
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    program = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source="void kernel_main() {}",
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=core,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ]
    )
    with builder:
        relu = ttnn.relu(device_input)
        with expect_error(RuntimeError, "Command lists only support Metal 2.0 programs") as exc_info:
            ttnn.generic_op([relu, device_output], program)
        assert "cannot be recorded into a command list" in str(exc_info.value)
        assert builder.is_recording

    with expect_error(RuntimeError, "An error interrupted recording"):
        builder.build()
    with expect_error(RuntimeError, "An error interrupted recording"):
        with builder:
            pass

    builder.clear()
    with builder:
        relu = ttnn.relu(device_input)
        out = ttnn.exp(relu)
    command_list = builder.build()
    command_lists.append(command_list)
    torch_input = torch.randn(SHAPE, dtype=torch.bfloat16)
    write_input(torch_input, device_input)
    command_list.enqueue()
    assert_with_pcc(torch.exp(torch.relu(torch_input.float())), ttnn.to_torch(out).float(), pcc=0.99)


@skip_for_slow_dispatch()
def test_exception_ends_recording(device, builder, expect_error):
    device_input = allocate_input(device)
    with expect_error(ValueError, "user error"):
        with builder:
            raise ValueError("user error")
    assert not builder.is_recording
    with expect_error(RuntimeError, "An error interrupted recording"):
        builder.build()

    # Not recording: the op runs eagerly.
    torch_input = torch.randn(SHAPE, dtype=torch.bfloat16)
    write_input(torch_input, device_input)
    out = ttnn.relu(device_input)
    assert_with_pcc(torch.relu(torch_input.float()), ttnn.to_torch(out).float(), pcc=0.99)


@skip_for_slow_dispatch()
def test_empty_build_fails(builder, expect_error):
    with expect_error(RuntimeError, "Cannot build an empty CommandList"):
        builder.build()


@skip_for_slow_dispatch()
def test_clear_or_deallocate_while_recording_fails(builder, expect_error):
    with builder:
        with expect_error(RuntimeError, "Cannot clear a recording CommandListBuilder"):
            builder.clear()
        with expect_error(RuntimeError, "Cannot deallocate a recording CommandListBuilder"):
            builder.deallocate()


@skip_for_slow_dispatch()
def test_nested_recording_fails(builder, expect_error):
    with builder:
        with expect_error(RuntimeError, "CommandListBuilder is already recording"):
            with builder:
                pass
        assert builder.is_recording


@skip_for_slow_dispatch()
def test_calls_that_depend_on_recorded_work_fail_while_recording(device, builder, command_lists, expect_error):
    device_input = allocate_input(device)
    with builder:
        out = ttnn.relu(device_input)
    command_list = builder.build()
    command_lists.append(command_list)
    event = ttnn.record_event(device, 0)

    with builder:
        with expect_error(RuntimeError, "record_event cannot run while a CommandListBuilder is recording"):
            ttnn.record_event(device, 0)
        with expect_error(RuntimeError, "wait_for_event cannot run while a CommandListBuilder is recording"):
            ttnn.wait_for_event(0, event)
        with expect_error(RuntimeError, "CommandList::enqueue cannot run while a CommandListBuilder is recording"):
            command_list.enqueue()
        assert builder.is_recording


@skip_for_slow_dispatch()
def test_one_builder_per_device(device, builder, expect_error):
    with expect_error(RuntimeError, "Only one CommandListBuilder may exist for a MeshDevice"):
        ttnn.CommandListBuilder(device)


SOFTMAX_SHAPE = (1, 1, 64, 64)
MASK_SHAPE = (1, 1, 32, 64)


def to_device(device, torch_tensor, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(torch_tensor, dtype=ttnn.bfloat16, layout=layout, device=device)


@pytest.fixture
def mask(device):
    return to_device(device, torch.randn(MASK_SHAPE, dtype=torch.bfloat16))


@skip_for_slow_dispatch()
@pytest.mark.parametrize("by_param", [True, False])
def test_update_args_changes_input_and_scale(device, builder, command_lists, mask, by_param):
    input_a = to_device(device, torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16))
    input_b = to_device(device, torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16))
    expected_b = ttnn.to_torch(ttnn.scale_mask_softmax(input_b, 0.25, mask))
    num_entries_before = device.num_program_cache_entries()

    x = ttnn.CmdListParam(input_a, "x")
    scale = ttnn.CmdListParam(0.5, "scale")
    with builder:
        out = ttnn.scale_mask_softmax(input_tensor=x, scale=scale, mask=mask)
    # The eager call created the cache entry; recording bound the hit.
    assert device.num_program_cache_entries() == num_entries_before + 1
    command_list = builder.build()
    command_lists.append(command_list)

    command_list.update_args({x: input_b, scale: 0.25} if by_param else {"x": input_b, "scale": 0.25})
    command_list.enqueue(blocking=True)
    assert torch.equal(ttnn.to_torch(out), expected_b)


@skip_for_slow_dispatch()
def test_update_args_moves_an_in_place_op_to_the_new_input(device, builder, command_lists, mask):
    input_a = to_device(device, torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16))
    torch_b = torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16)
    input_b = to_device(device, torch_b)
    expected_b = to_device(device, torch_b)
    ttnn.scale_mask_softmax_in_place(expected_b, 0.5, mask)

    x = ttnn.CmdListParam(input_a, "x")
    with builder:
        ttnn.scale_mask_softmax_in_place(input_tensor=x, scale=0.5, mask=mask)
    command_list = builder.build()
    command_lists.append(command_list)
    a_before = ttnn.to_torch(input_a)

    command_list.update_args({x: input_b})
    command_list.enqueue(blocking=True)
    assert torch.equal(ttnn.to_torch(input_b), ttnn.to_torch(expected_b))
    assert torch.equal(ttnn.to_torch(input_a), a_before)


@skip_for_slow_dispatch()
def test_cmd_list_param_runs_with_its_default_outside_recording(device, mask):
    torch_input = torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16)
    expected = ttnn.to_torch(ttnn.scale_mask_softmax(to_device(device, torch_input), 0.5, mask))
    x = ttnn.CmdListParam(to_device(device, torch_input), "x")
    out = ttnn.scale_mask_softmax(input_tensor=x, scale=ttnn.CmdListParam(0.5, "scale"), mask=mask)
    assert torch.equal(ttnn.to_torch(out), expected)


@skip_for_slow_dispatch()
def test_update_args_rejects_unknown_names_and_kinds(device, builder, command_lists, mask, expect_error):
    device_input = to_device(device, torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16))
    with builder:
        ttnn.scale_mask_softmax(
            input_tensor=ttnn.CmdListParam(device_input, "x"),
            scale=ttnn.CmdListParam(0.5, "scale"),
            mask=mask,
        )
    command_list = builder.build()
    command_lists.append(command_list)

    with expect_error(RuntimeError, "Unknown TTNN command-list parameter 'nope'"):
        command_list.update_args({"nope": 1.0})
    with expect_error(RuntimeError, "TTNN command-list parameter 'scale' is a scalar"):
        command_list.update_args({"scale": device_input})
    with expect_error(RuntimeError, "TTNN command-list parameter 'x' is a tensor"):
        command_list.update_args({"x": 1.0})


@skip_for_slow_dispatch()
def test_cmd_list_param_must_be_passed_by_keyword(device, builder, mask, expect_error):
    device_input = to_device(device, torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16))
    with builder:
        with expect_error(TypeError, "CmdListParam 'x' must be passed by keyword"):
            ttnn.scale_mask_softmax(ttnn.CmdListParam(device_input, "x"), 0.5, mask)


@skip_for_slow_dispatch()
def test_unsupported_param_is_recorded_with_its_default(device, builder, command_lists, expect_error):
    device_input = to_device(device, torch.randn(SOFTMAX_SHAPE, dtype=torch.bfloat16))
    expected = ttnn.to_torch(ttnn.relu(device_input))
    with builder:
        # relu's factory maps no keywords.
        out = ttnn.relu(input_tensor=ttnn.CmdListParam(device_input, "x"))
    command_list = builder.build()
    command_lists.append(command_list)

    command_list.enqueue(blocking=True)
    assert torch.equal(ttnn.to_torch(out), expected)
    with expect_error(RuntimeError, "Unknown TTNN command-list parameter 'x'"):
        command_list.update_args({"x": device_input})


@skip_for_slow_dispatch()
@pytest.mark.parametrize(
    "shape, layout, message",
    [
        # The op tilizes a ROW_MAJOR input into a new tensor.
        (SOFTMAX_SHAPE, ttnn.ROW_MAJOR_LAYOUT, "is not the tensor the device operation reads"),
        # The op unsqueezes a 2D input into a 4D view of the same buffer.
        (SOFTMAX_SHAPE[2:], ttnn.TILE_LAYOUT, "through a view with a different TensorSpec"),
    ],
)
def test_param_the_op_replaces_is_rejected(device, builder, mask, expect_error, shape, layout, message):
    device_input = to_device(device, torch.randn(shape, dtype=torch.bfloat16), layout=layout)
    with builder:
        with expect_error(RuntimeError, message):
            ttnn.scale_mask_softmax(input_tensor=ttnn.CmdListParam(device_input, "x"), scale=0.5, mask=mask)


@skip_for_slow_dispatch()
@pytest.mark.parametrize("device_params", [{"trace_region_size": 200000}], indirect=True)
def test_trace_capture_fails_while_builder_exists(device, builder, expect_error):
    with expect_error(RuntimeError, "Cannot begin trace capture while a CommandListBuilder or CommandList exists"):
        ttnn.begin_trace_capture(device, cq_id=0)
