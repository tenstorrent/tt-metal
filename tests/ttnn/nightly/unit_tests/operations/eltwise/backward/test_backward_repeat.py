# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn
from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import data_gen_pt_tt, compare_pcc


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([1, 1, 32, 32])),
        (torch.Size([1, 1, 320, 384])),
    ),
)
@pytest.mark.parametrize("sizes", [[12, 1, 1, 1], [6, 1, 1, 1], [1, 24, 1, 1], [1, 3, 1, 1]])
def test_bw_repeat(input_shapes, sizes, device):
    in_data, input_tensor = data_gen_pt_tt(input_shapes, device, True)
    pyt_y = in_data.repeat(sizes)
    grad_data, grad_tensor = data_gen_pt_tt(pyt_y.shape, device, True)

    tt_output_tensor_on_device = ttnn.repeat_bw(grad_tensor, input_tensor, sizes)

    golden_function = ttnn.get_golden_function(ttnn.repeat_bw)
    golden_tensor = golden_function(grad_data, in_data, sizes)

    status = compare_pcc(tt_output_tensor_on_device, golden_tensor)
    assert status


# Every dim must return one gradient with the input's shape: the sum of the shape[dim] repeated blocks.
@pytest.mark.parametrize(
    "input_shapes, sizes",
    (
        (torch.Size([1, 1, 17, 37]), [2, 1, 1, 1]),
        (torch.Size([1, 3, 32, 32]), [1, 2, 1, 1]),
        (torch.Size([1, 1, 32, 32]), [1, 1, 2, 1]),
        (torch.Size([1, 1, 32, 32]), [1, 1, 1, 2]),
        (torch.Size([1, 1, 17, 37]), [1, 1, 3, 1]),
    ),
)
def test_bw_repeat_all_dims(input_shapes, sizes, device):
    in_data, input_tensor = data_gen_pt_tt(input_shapes, device, True)
    pyt_y = in_data.repeat(sizes)
    grad_data, grad_tensor = data_gen_pt_tt(pyt_y.shape, device, True)

    tt_output_tensor_on_device = ttnn.repeat_bw(grad_tensor, input_tensor, sizes)

    golden_function = ttnn.get_golden_function(ttnn.repeat_bw)
    golden_tensor = golden_function(grad_data, in_data, sizes)

    # compare_pcc loops over the list, so an empty list or a wrong shape would pass vacuously.
    assert len(tt_output_tensor_on_device) == len(golden_tensor) == 1
    assert list(tt_output_tensor_on_device[0].shape) == list(input_shapes)

    status = compare_pcc(tt_output_tensor_on_device, golden_tensor)
    assert status

    # PCC hides small drift; an allclose check guards the block-sum accumulation precision.
    got = ttnn.to_torch(tt_output_tensor_on_device[0]).float()
    assert torch.allclose(got, golden_tensor[0].float(), rtol=0.01, atol=0.01)


# The no-op repeat returns grad; it must still land in the requested memory config, not grad's.
def test_bw_repeat_honors_memory_config(device):
    torch.manual_seed(213919)
    in_tt = ttnn.from_torch(
        torch.randn(1, 1, 32, 32).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    grad_tt = ttnn.from_torch(
        torch.randn(1, 1, 32, 32).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    out = ttnn.repeat_bw(grad_tt, in_tt, [1, 1, 1, 1], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert len(out) == 1
    assert out[0].memory_config().buffer_type == ttnn.BufferType.DRAM
