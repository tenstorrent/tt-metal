# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights
from loguru import logger

from models.experimental.retinanet.num_layers import load_reduced
from models.experimental.retinanet.tests.pcc.head_levels import check_pcc_per_level
from models.experimental.retinanet.tt.custom_preprocessor import preprocess_classification_head_parameters
from models.experimental.retinanet.tt.tt_classification_head import ttnn_retinanet_classification_head


@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("pcc", [0.99])
def test_classification_head_full(device, pcc, reset_seeds):
    """The TTNN classification head on random features of the five pyramid levels."""
    torch.manual_seed(0)

    torch_model = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT)
    torch_model.eval()
    load_reduced(torch_model)
    torch_model = torch_model.to(dtype=torch.bfloat16)
    classification_head = torch_model.head.classification_head

    # Random features of the pyramid levels of a 512x512 input.
    batch_size = 1
    in_channels = 256
    input_shapes = [(64, 64), (32, 32), (16, 16), (8, 8), (4, 4)]
    torch_features = [torch.randn(batch_size, in_channels, H, W, dtype=torch.bfloat16) for H, W in input_shapes]

    num_anchors = 9
    num_classes = 91

    # PyTorch forward pass
    with torch.no_grad():
        torch_output = classification_head(torch_features)

    def device_features():
        return [
            ttnn.from_torch(
                feature.permute(0, 2, 3, 1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for feature in torch_features
        ]

    model_config = {
        "MATH_FIDELITY": ttnn.MathFidelity.HiFi4,
        "WEIGHTS_DTYPE": ttnn.bfloat16,
        "ACTIVATIONS_DTYPE": ttnn.bfloat16,
    }
    ttnn_parameters = preprocess_classification_head_parameters(
        torch_head=classification_head, device=device, mesh_mapper=None, model_config=model_config
    )

    # The first forward prepares each level's conv weights; the second runs on the prepared ones.
    for forward in range(2):
        ttnn_output = ttnn_retinanet_classification_head(
            feature_maps=device_features(),
            parameters=ttnn_parameters,
            device=device,
            in_channels=in_channels,
            num_anchors=num_anchors,
            num_classes=num_classes,
            batch_size=batch_size,
            input_shapes=input_shapes,
            model_config=model_config,
            optimization_profile="optimized",
        )
        results = check_pcc_per_level(torch_output, ttnn.to_torch(ttnn_output), input_shapes, num_anchors, pcc)
        for level, (_, message) in enumerate(results):
            logger.info(f"Classification head, forward {forward}, level {level}: PCC {message}")
        assert all(
            passed for passed, _ in results
        ), f"Classification head, forward {forward}: {[m for _, m in results]}"
