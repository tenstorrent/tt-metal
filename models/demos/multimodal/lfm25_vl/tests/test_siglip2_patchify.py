# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""Host check that ``TtSiglip2VisionEmbeddings.patchify_images`` flattens patches like the HF processor."""

import pytest
import torch
from transformers.models.lfm2_vl.image_processing_lfm2_vl import convert_image_to_patches

from models.demos.multimodal.lfm25_vl.tt.siglip2_vision_embedding import TtSiglip2VisionEmbeddings


@pytest.mark.parametrize("height, width", [(256, 256), (224, 320)])
def test_patchify_images_matches_hf_processor(height, width):
    torch.manual_seed(0)
    images = torch.rand(2, 3, height, width)

    patches, spatial_shapes = TtSiglip2VisionEmbeddings.patchify_images(images, 16)

    assert torch.equal(patches, convert_image_to_patches(images, 16))
    assert spatial_shapes.tolist() == [[height // 16, width // 16]] * 2
