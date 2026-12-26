# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn

from models.experimental.swin_v1.tt.common import linear


# Input channels of the reduction linear that runs height-sharded (stages 1 and 2); the last merge leaves the
# program config to ttnn.
HEIGHT_SHARDED_CHANNELS = {384, 768}


class TtPatchMerging:
    def __init__(self, device, parameters, dim, memory_config=ttnn.L1_MEMORY_CONFIG):
        self.dim = dim
        self.memory_config = memory_config
        self.device = device
        self.parameters = parameters

    def __call__(self, input_tensor):
        _, H, W, _ = input_tensor.shape
        input_tensor = ttnn.pad(input_tensor, input_tensor.shape, [0, 0, 0, 0], 0)
        input_tensor_0 = input_tensor[..., 0::2, 0::2, :]  # ... H/2 W/2 C
        input_tensor_1 = input_tensor[..., 1::2, 0::2, :]  # ... H/2 W/2 C
        input_tensor_2 = input_tensor[..., 0::2, 1::2, :]  # ... H/2 W/2 C
        input_tensor_3 = input_tensor[..., 1::2, 1::2, :]  # ... H/2 W/2 C
        output_tensor = ttnn.concat(
            [input_tensor_0, input_tensor_1, input_tensor_2, input_tensor_3], -1, memory_config=self.memory_config
        )
        output_tensor = ttnn.to_layout(output_tensor, layout=ttnn.TILE_LAYOUT, memory_config=self.memory_config)
        output_tensor = ttnn.layer_norm(
            output_tensor,
            weight=self.parameters.norm["weight"],
            bias=self.parameters.norm["bias"],
            memory_config=self.memory_config,
        )
        ttnn.deallocate(input_tensor_0)
        ttnn.deallocate(input_tensor_1)
        ttnn.deallocate(input_tensor_2)
        ttnn.deallocate(input_tensor_3)
        output_tensor = linear(
            self.device,
            output_tensor,
            self.parameters.reduction["weight"],
            height_sharded=output_tensor.shape[-1] in HEIGHT_SHARDED_CHANNELS,
            memory_config=self.memory_config,
        )
        output_tensor = ttnn.to_memory_config(output_tensor, self.memory_config, dtype=ttnn.bfloat16)
        return output_tensor
