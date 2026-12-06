# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import itertools

import pytest
import torch

import ttnn


@pytest.mark.parametrize("device_params", [{"l1_small_size": 2**15}], indirect=True)
@pytest.mark.parametrize(
    "in_channels, out_channels, input_sizes",
    [(32, 128, [(18, 128), (34, 256), (66, 512)])],
)
def test_prepare_conv_weights_config(device, in_channels, out_channels, input_sizes):
    torch.manual_seed(0)
    weight = ttnn.from_torch(torch.randn(out_channels, in_channels, 3, 3), dtype=ttnn.bfloat16)
    conv_config = ttnn.Conv2dConfig(weights_dtype=ttnn.bfloat16, act_block_h_override=32)

    configs, contents = [], []
    for input_height, input_width in input_sizes:
        kwargs = {
            "input_memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "input_layout": ttnn.ROW_MAJOR_LAYOUT,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "batch_size": 1,
            "input_height": input_height,
            "input_width": input_width,
            "kernel_size": (3, 3),
            "stride": (1, 1),
            "padding": (0, 0),
            "dilation": (1, 1),
            "has_bias": True,
            "groups": 1,
            "device": device,
            "input_dtype": ttnn.bfloat16,
            "conv_config": conv_config,
        }
        configs.append(ttnn.get_conv_weights_prep_config(**kwargs))
        prepared = ttnn.prepare_conv_weights(weight_tensor=weight, weights_format="OIHW", **kwargs)
        contents.append(prepared.cpu().to_torch_with_padded_shape())

    pairs = list(itertools.combinations(range(len(input_sizes)), 2))
    for i, j in pairs:
        same_bytes = contents[i].shape == contents[j].shape and torch.equal(contents[i], contents[j])
        assert (configs[i] == configs[j]) == same_bytes, (input_sizes[i], input_sizes[j], configs[i], configs[j])
        if same_bytes:
            assert hash(configs[i]) == hash(configs[j])
    assert any(configs[i] == configs[j] for i, j in pairs), "no two sizes share a layout"
    assert any(configs[i] != configs[j] for i, j in pairs), "every size has the same layout"
