# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, Optional, Tuple
import ttnn
from loguru import logger

from models.experimental.ops.quasar.panoptic_deeplab.tt.tt_semseg import TtDeepLabV3PlusHead
from models.experimental.ops.quasar.panoptic_deeplab.tt.tt_upsample import (
    BilinearUpsampleMatmulTTNN as TtBilinearUpsample,
)
from models.experimental.ops.quasar.panoptic_deeplab.reference.pytorch_semseg import ShapeSpec
from models.experimental.ops.quasar.panoptic_deeplab.tt.arch import block_float_dtype
from models.experimental.ops.quasar.panoptic_deeplab.tt import quasar_ops

try:
    from tracy import signpost
except ImportError:

    def signpost(*_args, **_kwargs):
        pass


class TtPanopticDeepLabInsEmbedHead(TtDeepLabV3PlusHead):
    """
    TTNN implementation for Panoptic-DeepLab instance embedding head.
    Uses TT CNN Builder API for convolutions and upsampling.

    Inherits from TtDeepLabV3PlusHead which provides the decoder and _create_conv_layer helper.
    """

    def __init__(
        self,
        parameters,
        device: ttnn.Device,
        *,
        input_shape: Dict[str, ShapeSpec],
        head_channels: int,
        project_channels,
        aspp_dilations,
        aspp_dropout: float,
        decoder_channels,
        common_stride: int,
        train_size: Optional[Tuple],
        model_configs=None,
    ):
        # Handle both dict and object parameter formats
        decoder_params = parameters["decoder"] if isinstance(parameters, dict) else parameters.decoder
        super().__init__(
            parameters=decoder_params,
            device=device,
            input_shape=input_shape,
            num_classes=None,  # decoder_only mode
            project_channels=project_channels,
            aspp_dilations=aspp_dilations,
            aspp_dropout=aspp_dropout,
            decoder_channels=decoder_channels,
            common_stride=common_stride,
            train_size=train_size,
            model_configs=model_configs,
        )
        assert self.decoder_only
        decoder_out_ch = decoder_channels[0]
        logger.debug(f"Initializing TtPanopticDeepLabInsEmbedHead with head_channels: {head_channels}")

        # --- Center Prediction Branch - use builder API ---
        center_head_params = parameters["center_head"] if isinstance(parameters, dict) else parameters.center_head
        self.center_head_0 = self._create_conv_layer(center_head_params[0], "instance_head.center_head.0")
        self.center_head_1 = self._create_conv_layer(center_head_params[1], "instance_head.center_head.1")

        center_predictor_params = (
            parameters["center_predictor"] if isinstance(parameters, dict) else parameters.center_predictor
        )
        self.center_predictor = self._create_conv_layer(center_predictor_params, "instance_head.center_predictor")

        # Store original output channels if padding was applied during preprocessing
        if isinstance(center_predictor_params, dict) and "original_out_channels" in center_predictor_params:
            self._center_output_original_channels = center_predictor_params["original_out_channels"]
            logger.debug(f"Center predictor: stored original_out_channels={self._center_output_original_channels}")

        # --- Offset Prediction Branch - use builder API ---
        offset_head_params = parameters["offset_head"] if isinstance(parameters, dict) else parameters.offset_head
        self.offset_head_0 = self._create_conv_layer(offset_head_params[0], "instance_head.offset_head.0")
        self.offset_head_1 = self._create_conv_layer(offset_head_params[1], "instance_head.offset_head.1")

        offset_predictor_params = (
            parameters["offset_predictor"] if isinstance(parameters, dict) else parameters.offset_predictor
        )
        self.offset_predictor = self._create_conv_layer(offset_predictor_params, "instance_head.offset_predictor")

        # Store original output channels if padding was applied during preprocessing
        if isinstance(offset_predictor_params, dict) and "original_out_channels" in offset_predictor_params:
            self._offset_output_original_channels = offset_predictor_params["original_out_channels"]
            logger.debug(f"Offset predictor: stored original_out_channels={self._offset_output_original_channels}")

        # Final upsample - matmul based bilinear upsample
        # perf wise this makes sense because we dont need to permute to channel last after it
        # we dont need to permute to channel last because this is final output that goes to the host

        final_upsample_mm_config1 = (
            self.model_configs.get_matmul_config("final_upsample_mm_config1") if self.model_configs else None
        )
        final_upsample_mm_config2 = (
            self.model_configs.get_matmul_config("final_upsample_mm_config2") if self.model_configs else None
        )

        self.final_upsample = TtBilinearUpsample(
            device,
            input_batch=1,
            input_channels=32,  # true value is 1 (offset) and 2 (logits); this is padded somewhere
            input_height=train_size[0] // common_stride if train_size else 128,
            input_width=train_size[1] // common_stride if train_size else 256,
            scale=common_stride,
            input_channels_first=False,
            output_channels_first=True,
            mm1_program_config=final_upsample_mm_config1,
            mm2_program_config=final_upsample_mm_config2,
            output_dtype=block_float_dtype(device),
        )

        # Initialize original output channels to None if not already set from parameters
        if not hasattr(self, "_center_output_original_channels"):
            self._center_output_original_channels = None
        if not hasattr(self, "_offset_output_original_channels"):
            self._offset_output_original_channels = None

        # Store spatial dimensions for upsample (will be set during forward pass)
        self._center_predictor_h = None
        self._center_predictor_w = None
        self._offset_predictor_h = None
        self._offset_predictor_w = None

        logger.debug("TtPanopticDeepLabInsEmbedHead initialization complete")

    def forward(self, features: Dict[str, ttnn.Tensor]) -> Tuple[ttnn.Tensor, ttnn.Tensor, Dict, Dict]:
        logger.debug("TtPanopticDeepLabInsEmbedHead forward pass starting")
        center_logits, offset_logits = self.layers(features)

        # --- Final Upsample for Center ---
        # Use saved spatial dimensions (predictors may output in TILE_LAYOUT with padding)
        current_h = self._center_predictor_h
        current_w = self._center_predictor_w

        # If flattened, reshape before upsample
        if center_logits.shape[1] == 1 and center_logits.shape[2] == current_h * current_w:
            logger.debug(
                f"Reshaping flattened center output from {center_logits.shape} to [1, {current_h}, {current_w}, {center_logits.shape[3]}]"
            )
            center_logits = ttnn.reshape(
                center_logits, (center_logits.shape[0], current_h, current_w, center_logits.shape[3])
            )

        # Convert to interleaved L1 if sharded
        if center_logits.is_sharded():
            center_logits = ttnn.sharded_to_interleaved(center_logits, ttnn.L1_MEMORY_CONFIG)
        else:
            center_logits = ttnn.to_memory_config(center_logits, ttnn.L1_MEMORY_CONFIG)

        # Matmul based upsample
        signpost("FINAL_UPSAMPLE_INSEMB_CENTER_START")
        center_logits = self.final_upsample(center_logits)
        signpost("FINAL_UPSAMPLE_INSEMB_CENTER_END")

        # --- Final Upsample for Offset ---
        # Use saved spatial dimensions
        current_h = self._offset_predictor_h
        current_w = self._offset_predictor_w

        # If flattened, reshape before upsample
        if offset_logits.shape[1] == 1 and offset_logits.shape[2] == current_h * current_w:
            logger.debug(
                f"Reshaping flattened offset output from {offset_logits.shape} to [1, {current_h}, {current_w}, {offset_logits.shape[3]}]"
            )
            offset_logits = ttnn.reshape(
                offset_logits, (offset_logits.shape[0], current_h, current_w, offset_logits.shape[3])
            )

        # Convert to interleaved L1 if sharded
        if offset_logits.is_sharded():
            offset_logits = ttnn.sharded_to_interleaved(offset_logits, ttnn.L1_MEMORY_CONFIG)
        else:
            offset_logits = ttnn.to_memory_config(offset_logits, ttnn.L1_MEMORY_CONFIG)

        # Calculate scale factors
        # Matmul based upsample
        signpost("FINAL_UPSAMPLE_INSEMB_OFFSET_START")
        offset_logits = self.final_upsample(offset_logits)
        signpost("FINAL_UPSAMPLE_INSEMB_OFFSET_END")

        # Apply offset scaling
        offset_logits = quasar_ops.op(offset_logits.device(), "mul")(offset_logits, self.common_stride)
        logger.debug(f"TtPanopticDeepLabInsEmbedHead offset upsample complete - shape: {offset_logits.shape}")

        logger.debug("TtPanopticDeepLabInsEmbedHead forward pass complete")
        return center_logits, offset_logits, {}, {}

    def _save_spatial_dimensions(self, y: ttnn.Tensor) -> None:
        """Save spatial dimensions for upsample (head convs have stride=1)"""
        self._center_predictor_h = y.shape[1]
        self._center_predictor_w = y.shape[2]
        self._offset_predictor_h = y.shape[1]
        self._offset_predictor_w = y.shape[2]
        logger.debug(f"Saved predictor spatial dimensions: H={self._center_predictor_h}, W={self._center_predictor_w}")

    def _execute_center_branch(self, y: ttnn.Tensor, use_memory_config_conversion: bool = False) -> ttnn.Tensor:
        """Execute center prediction branch with optional memory config handling"""
        signpost("INSEMB_HEAD_CENTER_PREDICTION_START")
        logger.info(f"🔷 Executing conv: instance_head.center_head.0")
        center_y = self.center_head_0(y)

        logger.info(f"🔷 Executing conv: instance_head.center_head.1")
        center_y = self.center_head_1(center_y)

        # Convert to interleaved for predictor if needed (20-core specific)
        if use_memory_config_conversion:
            if center_y.is_sharded():
                center_y = ttnn.sharded_to_interleaved(center_y, ttnn.DRAM_MEMORY_CONFIG)
            else:
                center_y = ttnn.to_memory_config(center_y, ttnn.DRAM_MEMORY_CONFIG)

        logger.info(f"🔷 Executing conv: instance_head.center_predictor")
        center_logits = self.center_predictor(center_y)
        signpost("INSEMB_HEAD_CENTER_PREDICTION_END")
        return center_logits

    def _execute_offset_branch(self, y: ttnn.Tensor, use_memory_config_conversion: bool = False) -> ttnn.Tensor:
        """Execute offset prediction branch with optional memory config handling"""
        signpost("INSEMB_HEAD_OFFSET_PREDICTION_START")
        logger.info(f"🔷 Executing conv: instance_head.offset_head.0")
        offset_y = self.offset_head_0(y)

        logger.info(f"🔷 Executing conv: instance_head.offset_head.1")
        offset_y = self.offset_head_1(offset_y)

        # Convert to interleaved for predictor if needed (20-core specific)
        if use_memory_config_conversion:
            if offset_y.is_sharded():
                offset_y = ttnn.sharded_to_interleaved(offset_y, ttnn.DRAM_MEMORY_CONFIG)
            else:
                offset_y = ttnn.to_memory_config(offset_y, ttnn.DRAM_MEMORY_CONFIG)

        logger.info(f"🔷 Executing conv: instance_head.offset_predictor")
        offset_logits = self.offset_predictor(offset_y)
        signpost("INSEMB_HEAD_OFFSET_PREDICTION_END")
        return offset_logits

    def layers(self, features: Dict[str, ttnn.Tensor]) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        if self.is_20_core:
            return self.layers_20_cores(features)
        else:
            return self.layers_110_cores(features)

    def layers_20_cores(self, features: Dict[str, ttnn.Tensor]) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        signpost("INSEMB_HEAD_DECODER_START")
        y = super().layers_20_cores(features)
        signpost("INSEMB_HEAD_DECODER_END")

        y = ttnn.to_memory_config(y, ttnn.DRAM_MEMORY_CONFIG)

        # Save spatial dimensions for upsample
        self._save_spatial_dimensions(y)

        # Execute prediction branches with memory config conversion for 20-core
        center_logits = self._execute_center_branch(y, use_memory_config_conversion=True)
        offset_logits = self._execute_offset_branch(y, use_memory_config_conversion=True)

        return center_logits, offset_logits

    def layers_110_cores(self, features: Dict[str, ttnn.Tensor]) -> Tuple[ttnn.Tensor, ttnn.Tensor]:
        signpost("INSEMB_HEAD_DECODER_START")
        y = super().layers_110_cores(features)
        signpost("INSEMB_HEAD_DECODER_END")

        # Save spatial dimensions for upsample
        self._save_spatial_dimensions(y)

        # Execute prediction branches without memory config conversion for 110-core
        center_logits = self._execute_center_branch(y, use_memory_config_conversion=False)
        offset_logits = self._execute_offset_branch(y, use_memory_config_conversion=False)

        return center_logits, offset_logits

    def get_center_output_channels_for_slicing(self):
        """Return the original (unpadded) center output channel count, or None if no padding was applied."""
        return self._center_output_original_channels

    def get_offset_output_channels_for_slicing(self):
        """Return the original (unpadded) offset output channel count, or None if no padding was applied."""
        return self._offset_output_original_channels
