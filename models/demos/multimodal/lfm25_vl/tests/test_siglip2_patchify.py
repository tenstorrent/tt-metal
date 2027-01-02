# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""Host checks that ``TtSiglip2VisionEmbeddings`` uses the HF processor's patch element order."""

from unittest.mock import MagicMock

import pytest
import torch

import ttnn
from models.demos.multimodal.lfm25_vl.tt import siglip2_vision_embedding
from models.demos.multimodal.lfm25_vl.tt.siglip2_vision_embedding import TtSiglip2VisionEmbeddings

try:
    from transformers.models.lfm2_vl.image_processing_lfm2_vl import convert_image_to_patches
except ModuleNotFoundError:  # the module's name before transformers 5.4
    from transformers.models.lfm2_vl.image_processing_lfm2_vl_fast import convert_image_to_patches


@pytest.mark.parametrize("height, width", [(256, 256), (224, 320)])
def test_patchify_images_matches_hf_processor(height, width):
    torch.manual_seed(0)
    images = torch.rand(2, 3, height, width)

    patches, spatial_shapes = TtSiglip2VisionEmbeddings.patchify_images(images, 16)

    assert torch.equal(patches, convert_image_to_patches(images, 16))
    assert spatial_shapes.tolist() == [[height // 16, width // 16]] * 2


def test_conv_patch_weight_matches_hf_patches(monkeypatch):
    """A conv-form patch embedding, applied as a Linear to the HF processor's patches, must equal the convolution."""
    host_ttnn = MagicMock(wraps=ttnn)
    host_ttnn.as_tensor.side_effect = lambda tensor, **kwargs: tensor
    host_ttnn.ReplicateTensorToMesh.side_effect = lambda mesh_device: None
    host_ttnn.init_device_compute_kernel_config.side_effect = lambda *args, **kwargs: None
    monkeypatch.setattr(siglip2_vision_embedding, "ttnn", host_ttnn)

    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 64, kernel_size=16, stride=16)
    embeddings = TtSiglip2VisionEmbeddings(
        mesh_device=MagicMock(),
        state_dict={
            "patch_embedding.weight": conv.weight.data,
            "patch_embedding.bias": conv.bias.data,
            "position_embedding.weight": torch.zeros(4, 64),
        },
        state_dict_prefix="",
        dtype=ttnn.bfloat16,
        patch_size=16,
        num_channels=3,
        hidden_dim=64,
        num_patches=4,
    )

    images = torch.rand(2, 3, 32, 48)
    projected = convert_image_to_patches(images, 16) @ embeddings._linear_weight[0, 0] + embeddings._linear_bias
    torch.testing.assert_close(projected, conv(images).flatten(2).transpose(1, 2).detach())
