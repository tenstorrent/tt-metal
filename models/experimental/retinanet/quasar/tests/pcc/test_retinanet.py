# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ttnn
import torch
import pytest

from loguru import logger
from tracy import signpost
from ttnn.model_preprocessing import preprocess_model_parameters
from tt_py_test_utils_common.utils_for_testing import check_with_pcc

from torchvision.models.detection import retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights

from models.experimental.retinanet.num_layers import load_reduced

from models.experimental.retinanet.quasar.tt.tt_backbone import TTBackbone
from models.experimental.retinanet.quasar.tt.custom_preprocessor import (
    create_custom_mesh_preprocessor,
    preprocess_regression_head_parameters,
    preprocess_classification_head_parameters,
)

from models.experimental.retinanet.quasar.tt.tt_regression_head import ttnn_retinanet_regression_head
from models.experimental.retinanet.quasar.tt.tt_classification_head import ttnn_retinanet_classification_head
from models.experimental.retinanet.quasar.tt.tt_postprocess import TTDetectionDecoder, retinanet_anchors
from models.experimental.retinanet.tests.pcc.postprocess_reference import (
    assert_candidates_match,
    device_candidates,
    reference_candidates,
)
from models.experimental.retinanet.tests.pcc.head_levels import check_pcc_per_level
from models.experimental.retinanet.tests.pcc.synthetic_input import synthetic_image


class RetinaNetTestInfra:
    def __init__(self, device, batch_size, in_channels, height, width, model_config, name):
        super().__init__()
        if not hasattr(self, "_model_initialized"):
            torch.manual_seed(42)
            self._model_initialized = True
            torch.cuda.manual_seed_all(42)
            torch.backends.cudnn.deterministic = True

        self.pcc_passed = False
        self.pcc_message = "call validate()?"
        self.device = device
        self.num_devices = device.get_num_devices()
        self.batch_size = batch_size * self.num_devices
        self.name = name
        self.inputs_mesh_mapper, self.weights_mesh_mapper, self.output_mesh_composer = self.get_mesh_mappers(device)

        # Load full RetinaNet model
        retinanet = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT)
        retinanet.eval()
        load_reduced(retinanet)

        # Store backbone, regression head, and classification head
        self.torch_backbone = retinanet.backbone
        self.torch_regression_head = retinanet.head.regression_head
        self.torch_classification_head = retinanet.head.classification_head

        self.torch_input_tensor = synthetic_image()

        # Get backbone features
        backbone_features = self.torch_backbone(self.torch_input_tensor)

        # Run PyTorch regression head to get golden output
        torch_regression_output = self.torch_regression_head(list(backbone_features.values()))

        # Run PyTorch classification head to get golden output
        torch_classification_output = self.torch_classification_head(list(backbone_features.values()))

        # Store all outputs (backbone + regression head)
        self.torch_output_tensor = {
            **backbone_features,  # FPN levels: "0", "1", "2", "p6", "p7"
            "regression": torch_regression_output,
            "classification": torch_classification_output,
        }

        # Preprocess parameters for FULL RetinaNet model (backbone + regression head)
        parameters = preprocess_model_parameters(
            initialize_model=lambda: retinanet,  # Full model, not just backbone
            custom_preprocessor=create_custom_mesh_preprocessor(self.weights_mesh_mapper),
            device=None,
        )
        # Preprocess regression head parameters using specialized preprocessor
        regression_parameters = preprocess_regression_head_parameters(
            torch_head=retinanet.head.regression_head,
            device=device,
            mesh_mapper=self.weights_mesh_mapper,
            model_config=model_config,
        )
        # preprocess classification head parameters
        classification_parameters = preprocess_classification_head_parameters(
            torch_head=retinanet.head.classification_head,
            device=device,
            mesh_mapper=self.weights_mesh_mapper,
            model_config=model_config,
        )
        # Extract parameters for backbone and regression head
        self.backbone_parameters = parameters.get("backbone", parameters)  # Fallback to full params if no backbone key
        self.regression_parameters = regression_parameters
        self.classification_parameters = classification_parameters

        # Convert input to TTNN host tensor
        def to_ttnn_host(tensor):
            return ttnn.from_torch(
                tensor.permute(0, 2, 3, 1),
                dtype=ttnn.bfloat16,
                mesh_mapper=self.inputs_mesh_mapper,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )

        self.tt_host_tensor = to_ttnn_host(self.torch_input_tensor)

        # TTNN backbone model
        self.ttnn_model = TTBackbone(parameters=self.backbone_parameters, model_config=model_config)
        self.image_size = (height, width)
        self.topk_candidates = retinanet.topk_candidates
        self.decoder = TTDetectionDecoder(device, self.image_size, topk_candidates=self.topk_candidates)

        # The first forward prepares the conv weights; the second runs on the prepared ones.
        self.run()
        self.validate(0)
        # The device perf test measures only the forward between the signposts. Reading the
        # profiler empties its device buffers, which the first forward and its checks would fill.
        ttnn.ReadDeviceProfiler(self.device)
        signpost("start")
        self.run()
        signpost("stop")
        self.validate(1)

    def get_mesh_mappers(self, device):
        if device.get_num_devices() != 1:
            inputs_mesh_mapper = ttnn.ShardTensorToMesh(device, dim=0)
            weights_mesh_mapper = None
            output_mesh_composer = ttnn.ConcatMeshToTensor(device, dim=0)
        else:
            inputs_mesh_mapper = None
            weights_mesh_mapper = None
            output_mesh_composer = None
        return inputs_mesh_mapper, weights_mesh_mapper, output_mesh_composer

    def run(self):
        input_tensor = ttnn.to_device(self.tt_host_tensor, self.device)
        backbone_output = self.ttnn_model(input_tensor, self.device)

        # Convert backbone output dict to list for regression head
        fpn_features = [backbone_output[key] for key in ["0", "1", "2", "p6", "p7"]]

        self.input_shapes = input_shapes = [
            (self.torch_output_tensor["0"].shape[2], self.torch_output_tensor["0"].shape[3]),
            (self.torch_output_tensor["1"].shape[2], self.torch_output_tensor["1"].shape[3]),
            (self.torch_output_tensor["2"].shape[2], self.torch_output_tensor["2"].shape[3]),
            (self.torch_output_tensor["p6"].shape[2], self.torch_output_tensor["p6"].shape[3]),
            (self.torch_output_tensor["p7"].shape[2], self.torch_output_tensor["p7"].shape[3]),
        ]

        # Run regression head
        regression_output = ttnn_retinanet_regression_head(
            feature_maps=fpn_features,
            parameters=self.regression_parameters,
            device=self.device,
            in_channels=256,
            num_anchors=9,
            batch_size=self.batch_size,
            input_shapes=input_shapes,
            model_config=model_config,
            optimization_profile="optimized",
        )

        # Run classification head
        classification_output = ttnn_retinanet_classification_head(
            feature_maps=fpn_features,
            parameters=self.classification_parameters,
            device=self.device,
            in_channels=256,
            num_anchors=9,
            batch_size=self.batch_size,
            input_shapes=input_shapes,
            model_config=model_config,
            optimization_profile="optimized",
        )

        # The device postprocessing on the heads' own outputs
        self.candidates = self.decoder(classification_output, regression_output)

        # Combine all outputs
        self.output_tensor = {
            **backbone_output,
            "regression": regression_output,
            "classification": classification_output,
        }

        return self.output_tensor

    def validate(self, forward):
        tt_output = self.output_tensor

        # Add regression head PCC threshold
        valid_pcc = {
            "0": 0.99,
            "1": 0.99,
            "2": 0.99,
            "p6": 0.99,
            "p7": 0.99,
            "regression": 0.99,
            "classification": 0.99,
        }

        self.pcc_passed_all = []
        self.pcc_message_all = []
        pcc_results = {}
        tt_head_outputs = {}
        for key in tt_output:
            tt_output_tensor = tt_output[key]
            torch_output_tensor = self.torch_output_tensor[key]

            # Convert TTNN output to torch
            if key == "regression" or key == "classification":
                tt_output_tensor_torch = ttnn.to_torch(tt_output_tensor)
                tt_head_outputs[key] = tt_output_tensor_torch.float()
            else:
                # Backbone FPN outputs need permutation
                tt_output_tensor_torch = ttnn.to_torch(
                    tt_output_tensor,
                    dtype=torch_output_tensor.dtype,
                    device=self.device,
                    mesh_composer=self.output_mesh_composer,
                )

                expected_shape = torch_output_tensor.shape
                tt_output_tensor_torch = torch.reshape(
                    tt_output_tensor_torch, (expected_shape[0], expected_shape[2], expected_shape[3], expected_shape[1])
                )
                tt_output_tensor_torch = torch.permute(tt_output_tensor_torch, (0, 3, 1, 2))

            # Free device memory
            ttnn.deallocate(tt_output_tensor)

            if key in tt_head_outputs:
                results = check_pcc_per_level(
                    torch_output_tensor, tt_output_tensor_torch, self.input_shapes, NUM_ANCHORS, valid_pcc[key]
                )
            else:
                results = [check_with_pcc(torch_output_tensor, tt_output_tensor_torch, pcc=valid_pcc[key])]
            for level, (pcc_passed, pcc_message) in enumerate(results):
                name = f"{key}[{level}]" if key in tt_head_outputs else key
                self.pcc_passed_all.append(pcc_passed)
                self.pcc_message_all.append(f"{name}: {pcc_message}")
                pcc_results[name] = pcc_message

        assert all(self.pcc_passed_all), logger.error(f"PCC check failed: {self.pcc_message_all}")

        # The decoder against torchvision's selection and decoding of the same head outputs: the
        # heads' outputs differ from the reference's by their PCC, which reorders near-tied
        # candidates, so the decoder is checked exactly only on its own input.
        reference = reference_candidates(
            tt_head_outputs["classification"],
            tt_head_outputs["regression"],
            retinanet_anchors(self.image_size),
            self.topk_candidates,
            self.image_size,
        )
        candidates = device_candidates(*self.candidates)
        for level, (device_level, reference_level) in enumerate(zip(zip(*candidates), zip(*reference))):
            box_error, score_error = assert_candidates_match(device_level, reference_level, level)
            logger.info(f"Candidates of level {level}: max box error {box_error:.4f} px, score error {score_error:.2e}")

        # The candidates against the reference model's: the best scores of each level, which the
        # heads' error moves by a little and reorders only among near ties.
        model_reference = reference_candidates(
            self.torch_output_tensor["classification"].float(),
            self.torch_output_tensor["regression"].float(),
            retinanet_anchors(self.image_size),
            self.topk_candidates,
            self.image_size,
        )
        for level, (scores, ref_scores) in enumerate(zip(candidates[1], model_reference[1])):
            top = min(TOP_SCORES_COMPARED, len(ref_scores))
            score_error = (scores[:top] - ref_scores[:top]).abs().max().item()
            logger.info(f"Top {top} scores of level {level} against the reference model: max error {score_error:.2e}")
            assert (
                score_error < MODEL_SCORE_ATOL
            ), f"Level {level}: top scores differ from the reference by {score_error}"
        pcc_summary = ", ".join([f"{k}={v}" for k, v in pcc_results.items()])
        logger.info(
            f"\nRetinaNet forward {forward} - batch_size={self.batch_size}, "
            f"\nact_dtype={model_config['ACTIVATIONS_DTYPE']}, "
            f"\nweight_dtype={model_config['WEIGHTS_DTYPE']}, "
            f"\nmath_fidelity={model_config['MATH_FIDELITY']}, "
            f"\nPCC: {pcc_summary}"
        )

        return self.pcc_passed_all, self.pcc_message_all


NUM_ANCHORS = 9
# The best candidate scores of each level compared with the reference model's, and their tolerance:
# the heads' bfloat16 error moves a logit near 0 by up to about a quarter, which is 0.06 in score.
TOP_SCORES_COMPARED = 100
MODEL_SCORE_ATOL = 0.1

model_config = {
    "MATH_FIDELITY": ttnn.MathFidelity.HiFi4,
    "WEIGHTS_DTYPE": ttnn.bfloat16,
    "ACTIVATIONS_DTYPE": ttnn.bfloat16,
}


@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@pytest.mark.parametrize(
    "batch_size, in_channels, height, width, name",
    [
        (1, 3, 512, 512, "retinanet"),
    ],
)
def test_retinanet(device, batch_size, in_channels, height, width, name):
    RetinaNetTestInfra(device, batch_size, in_channels, height, width, model_config, name)
