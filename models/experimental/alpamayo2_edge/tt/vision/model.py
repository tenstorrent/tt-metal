# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Vision tower: packed camera patches in, image tokens for the language model out.

All frames run as one packed sequence. Attention stays within a frame through
``cu_window_seqlens``; the sequence is padded at the end to ``SEQ_ALIGN``, and the
padding forms its own window so it never mixes with real patches.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.reference.vision import cu_seqlens_from_grid
from models.experimental.alpamayo2_edge.tt.model_config import padded_seq_len
from models.experimental.alpamayo2_edge.tt.vision.encoder import TtVisionEncoder
from models.experimental.alpamayo2_edge.tt.vision.patch_embed import TtPatchEmbed
from models.experimental.alpamayo2_edge.tt.vision.projector import TtProjector


@dataclass
class VisionInputs:
    patches: ttnn.Tensor
    position_embeddings: ttnn.Tensor
    cu_window_seqlens: ttnn.Tensor
    num_tokens: int


def cu_window_seqlens(grid_thw: torch.Tensor, seq_len: int) -> torch.Tensor:
    cu = cu_seqlens_from_grid(grid_thw)
    return torch.cat([cu, torch.tensor([seq_len], dtype=cu.dtype)])


class TtVisionTower(LightweightModule):
    def __init__(self, device, config, visual_state_dict, projector_state_dict):
        super().__init__()
        self.device = device
        self.config = config
        self.patch_embed = TtPatchEmbed(device, config, visual_state_dict)
        self.encoder = TtVisionEncoder(device, config, visual_state_dict)
        self.projector = TtProjector(device, config, projector_state_dict)

    def prepare_inputs(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> VisionInputs:
        """Pad and upload packed patches ``[n, patch_dim]`` and their frame layout."""
        num_patches = pixel_values.shape[0]
        seq_len = padded_seq_len(num_patches)
        patches = F.pad(pixel_values, (0, 0, 0, seq_len - num_patches)).reshape(1, 1, seq_len, -1)
        return VisionInputs(
            patches=ttnn.from_torch(
                patches,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            position_embeddings=self.patch_embed.position_embeddings(grid_thw, seq_len),
            cu_window_seqlens=ttnn.from_torch(
                cu_window_seqlens(grid_thw, seq_len),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.device,
            ),
            num_tokens=num_patches // self.config.spatial_merge_size**2,
        )

    def forward(self, inputs: VisionInputs):
        """Image tokens ``[1, 1, S / 4, text_hidden]``; rows past ``inputs.num_tokens`` are padding."""
        x = self.patch_embed(inputs.patches, inputs.position_embeddings)
        x = self.encoder(x, inputs.cu_window_seqlens)
        out = self.projector(x)
        ttnn.deallocate(x)
        return out
