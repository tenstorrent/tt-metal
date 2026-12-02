# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from abc import ABC, abstractmethod
from dataclasses import replace
from models.tt_cnn.tt.builder import (
    Conv2dConfiguration,
    MaxPool2dConfiguration,
    AutoShardedStrategyConfiguration,
    HeightSliceStrategyConfiguration,
    WidthSliceStrategyConfiguration,
    ChannelSliceStrategyConfiguration,
    L1FullSliceStrategyConfiguration,
    BlockShardedStrategyConfiguration,
    HeightShardedStrategyConfiguration,
)
from models.experimental.ops.quasar.panoptic_deeplab.tt.arch import block_float_dtype


class BaseModelOptimiser(ABC):
    """
    Abstract base class for model optimization strategies.

    Each concrete implementation provides core-grid-specific optimization
    configurations for different parts of the Panoptic-DeepLab model.
    """

    def __init__(self, model_config):
        """Initialize with reference to main ModelOptimisations instance."""
        self.config = model_config

    # ResNet backbone setup methods
    @abstractmethod
    def setup_stem(self):
        pass

    @abstractmethod
    def setup_res2_stage(self):
        pass

    @abstractmethod
    def setup_res3_stage(self):
        pass

    @abstractmethod
    def setup_res4_stage(self):
        pass

    @abstractmethod
    def setup_res5_stage(self):
        pass

    @abstractmethod
    def setup_resnet_conv1_deallocation(self):
        pass

    @abstractmethod
    def setup_resnet_activation_fusion(self):
        pass

    # ASPP setup method
    @abstractmethod
    def setup_aspp(self):
        pass

    # Decoder setup methods
    @abstractmethod
    def setup_decoder(self, iteration_index: int = 0):
        pass

    @abstractmethod
    def setup_decoder_fuse_conv_0(self, stage: str, iteration_index: int):
        pass

    @abstractmethod
    def setup_decoder_fuse_conv_1(self, stage: str):
        pass

    # Head setup methods
    @abstractmethod
    def setup_semantic_head(self):
        pass

    @abstractmethod
    def setup_instance_center_head(self):
        pass

    @abstractmethod
    def setup_instance_offset_head(self):
        pass


class ModelOptimisations:
    """
    Configuration manager for Panoptic-DeepLab model optimizations.

    This class manages default and layer-specific overrides mostly for Conv2dConfiguration,
    allowing fine-grained control over sharding strategies, slicing, data types,
    and other convolution parameters on a per-layer basis.
    """

    def __init__(
        self,
        device,
        conv_act_dtype=None,
        conv_w_dtype=None,
    ):
        """
        Initialize model optimization configurations.

        Args:
            device: Target device on which model optimizations will be applied.
            conv_act_dtype: Default data type for convolution activations
                (default: ``block_float_dtype(device)``, bfloat8_b except on Quasar).
            conv_w_dtype: Default data type for convolution weights (same default).
        """
        self.device = device
        self.conv_output_dtype = conv_act_dtype or block_float_dtype(device)
        self.conv_w_dtype = conv_w_dtype or block_float_dtype(device)
        conv_act_dtype, conv_w_dtype = self.conv_output_dtype, self.conv_w_dtype
        self.conv_ws_dtype = block_float_dtype(device)

        # Default overrides applied to all layers
        self.default_overrides = {
            "weights_dtype": conv_w_dtype,
            "output_dtype": conv_act_dtype,
            "activation_dtype": conv_act_dtype,
            "sharding_strategy": AutoShardedStrategyConfiguration(),
            "slice_strategy": L1FullSliceStrategyConfiguration(),
            "math_fidelity": ttnn.MathFidelity.LoFi,
            "fp32_dest_acc_en": True,
            "packer_l1_acc": False,
            "deallocate_activation": True,
            "enable_act_double_buffer": True,
            "enable_weights_double_buffer": False,
            "reallocate_halo_output": True,
            "activation": ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            "config_tensors_in_dram": True,
        }

        # Default overrides applied to all MaxPool2d layers
        self.default_maxpool_overrides = {}

        # Default overrides applied to all Matmul layers
        self.default_matmul_overrides = {}
        self._setup_matmul_configs()

        self.layer_overrides = {}

        compute_grid = device.compute_with_storage_grid_size()
        # Create the appropriate optimizer based on the device's core grid size
        if compute_grid.x == 5 and compute_grid.y == 4:
            self.optimiser = TwentyCoreOptimiser(self)
        elif compute_grid.x == 11 and compute_grid.y == 10:
            self.optimiser = HundredTenCoreOptimiser(self)
        else:
            self.optimiser = AnyGridOptimiser(self)
        # Set by AnyGridOptimiser: drop every per-layer sharding / spatial slicing choice (see there).
        self.auto_memory_layout = isinstance(self.optimiser, AnyGridOptimiser)

    # =========================================================================
    # CORE API METHODS
    # =========================================================================

    def apply_conv_overrides(self, base_config: Conv2dConfiguration, conv_path: str = None) -> Conv2dConfiguration:
        """
        Apply configuration overrides to a base Conv2dConfiguration.

        Args:
            base_config: Base Conv2dConfiguration from preprocessing
            conv_path: String path identifying the layer (e.g., "stem.conv1")

        Returns:
            Updated Conv2dConfiguration with overrides applied
        """
        overrides = self.default_overrides.copy()

        if conv_path is not None and conv_path in self.layer_overrides:
            overrides.update(self.layer_overrides[conv_path])
        if self.auto_memory_layout:
            # Keep input-channel slicing: the op's own DRAM slicing is spatial only, so it cannot fit a conv whose
            # halo'd input exceeds L1 at every spatial slice count (ASPP's dilated 3x3 convs on a 2-core grid).
            channel_slicing = overrides.get("slice_strategy")
            if not isinstance(channel_slicing, ChannelSliceStrategyConfiguration):
                channel_slicing = None
            overrides.update(sharding_strategy=AutoShardedStrategyConfiguration(), slice_strategy=channel_slicing)

        # Debug logging for stem layers
        if conv_path and conv_path.startswith("stem."):
            import loguru

            slice_strat = overrides.get("slice_strategy", None)
            slice_type = type(slice_strat).__name__ if slice_strat else "None"
            loguru.logger.debug(f"[CONFIG_DEBUG] {conv_path}: slice_strategy={slice_type}")
            if conv_path in self.layer_overrides:
                loguru.logger.debug(f"[CONFIG_DEBUG] {conv_path}: layer_overrides={self.layer_overrides[conv_path]}")

        return replace(base_config, **overrides)

    def apply_maxpool_overrides(
        self, base_config: MaxPool2dConfiguration, maxpool_path: str = None
    ) -> MaxPool2dConfiguration:
        """
        Apply configuration overrides to a base MaxPool2dConfiguration.

        Args:
            base_config: Base MaxPool2dConfiguration from preprocessing
            maxpool_path: String path identifying the layer (e.g., "stem.maxpool")

        Returns:
            Updated MaxPool2dConfiguration with overrides applied
        """
        overrides = self.default_maxpool_overrides.copy()

        if maxpool_path is not None and maxpool_path in self.layer_overrides:
            overrides.update(self.layer_overrides[maxpool_path])
        if self.auto_memory_layout:
            overrides.update(slice_strategy=None)

        return replace(base_config, **overrides)

    def register_layer_override(self, layer_path: str, **overrides):
        """
        Register layer-specific overrides for a layer (convolution or maxpool).

        Args:
            layer_path: String path identifying the layer (e.g., "stem.conv1", "stem.maxpool")
            **overrides: Keyword arguments for layer configuration fields

        Example:
            config.register_layer_override(
                "stem.conv1",
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
                slice_strategy=WidthSliceStrategyConfiguration(num_slices=4)
            )
            config.register_layer_override(
                "stem.maxpool",
                slice_strategy=ChannelSliceStrategyConfiguration(num_slices=2),
                dtype=ttnn.bfloat8_b
            )
        """
        if layer_path not in self.layer_overrides:
            self.layer_overrides[layer_path] = {}
        self.layer_overrides[layer_path].update(overrides)

    def get_conv_output_dtype(self):
        """Get the default output dtype for convolutions."""
        return self.conv_output_dtype

    def get_matmul_config(self, config_name: str):
        """Get a specific matmul configuration by name"""
        return self.default_matmul_overrides.get(config_name, None)

    # =========================================================================
    # HELPER METHODS FOR BULK REGISTRATION
    # =========================================================================

    def _register_multiple_layers(self, layer_paths: list, **overrides):
        """Register the same overrides for multiple layers."""
        for path in layer_paths:
            self.register_layer_override(path, **overrides)

    def _register_stage_blocks(self, stage: str, num_blocks: int, conv_name: str, start_idx: int = 0, **overrides):
        """Helper to register overrides for blocks starting from start_idx."""
        for i in range(start_idx, num_blocks):
            self.register_layer_override(f"{stage}.{i}.{conv_name}", **overrides)

    # =========================================================================
    # SETUP METHODS
    # =========================================================================

    def setup_all_layer_overrides(self):
        """
        Setup all layer-specific overrides for the complete Panoptic-DeepLab model.
        Convenience method that calls all individual setup methods.
        """
        self.setup_resnet_backbone()
        self.setup_aspp()
        self.setup_decoder()
        self.setup_heads()

    def _setup_matmul_configs(self):
        """Setup matmul configurations based on device capabilities"""
        compute_grid = self.device.compute_with_storage_grid_size()

        # Final upsample matmul configs (used by both semantic and instance heads)
        if compute_grid.x == 5 and compute_grid.y == 4:
            self.default_matmul_overrides.update(
                {
                    "final_upsample_mm_config1": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                        compute_with_storage_grid_size=(5, 4),
                        in0_block_w=2,
                        out_subblock_h=4,
                        out_subblock_w=2,
                        out_block_h=4,
                        out_block_w=2,
                        per_core_M=4,
                        per_core_N=2,
                        fuse_batch=False,
                        fused_activation=None,
                        mcast_in0=True,
                        gather_in0=False,
                        num_global_cb_receivers=0,
                        untilize_out=False,
                    ),
                    "final_upsample_mm_config2": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                        compute_with_storage_grid_size=(5, 4),
                        in0_block_w=2,
                        out_subblock_h=4,
                        out_subblock_w=2,
                        out_block_h=16,
                        out_block_w=2,
                        per_core_M=16,
                        per_core_N=2,
                        fuse_batch=False,
                        fused_activation=None,
                        mcast_in0=True,
                        gather_in0=False,
                        num_global_cb_receivers=0,
                        untilize_out=False,
                    ),
                }
            )
        elif compute_grid.x == 11 and compute_grid.y == 10:
            self.default_matmul_overrides.update(
                {
                    "final_upsample_mm_config1": ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                        compute_with_storage_grid_size=(8, 8),
                        in0_block_w=8,
                        out_subblock_h=1,
                        out_subblock_w=4,
                        out_block_h=16,
                        out_block_w=4,
                        per_core_M=16,
                        per_core_N=4,
                        fuse_batch=True,
                        fused_activation=None,
                        transpose_mcast=False,
                    ),
                    "final_upsample_mm_config2": ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                        compute_with_storage_grid_size=(4, 8),
                        in0_block_w=4,
                        out_subblock_h=4,
                        out_subblock_w=1,
                        out_block_h=16,
                        out_block_w=1,
                        per_core_M=16,
                        per_core_N=1,
                        fuse_batch=False,
                        fused_activation=None,
                        mcast_in0=True,
                        gather_in0=False,
                        untilize_out=False,
                    ),
                }
            )
        else:
            # Auto-config for other grid sizes
            self.default_matmul_overrides.update(
                {
                    "final_upsample_mm_config1": None,
                    "final_upsample_mm_config2": None,
                }
            )

    # -------------------------------------------------------------------------
    # RESNET BACKBONE CONFIGURATION
    # -------------------------------------------------------------------------

    def setup_resnet_backbone(self):
        """Setup ResNet50 backbone configurations (stem + res2-5 stages)."""
        self.optimiser.setup_stem()
        self.optimiser.setup_res2_stage()
        self.optimiser.setup_res3_stage()
        self.optimiser.setup_res4_stage()
        self.optimiser.setup_res5_stage()
        self.optimiser.setup_resnet_activation_fusion()
        self.optimiser.setup_resnet_conv1_deallocation()

        # Accumulate the K reduction in SRAM (packer_l1_acc) for the deep bottleneck 1x1 reduce/expand
        # convolutions. These stride-1 1x1 layers are lowered to matmul with a large reduction split
        # across many K-blocks; packer accumulation keeps that accumulation in fp32 while avoiding the
        # cross-block DEST reload. res4/res5 sit at 32x64 spatial resolution, so the resident fp32
        # accumulation buffer fits in SRAM here (unlike the large-spatial early stages).
        for stage, num_blocks in (("res4", 6), ("res5", 3)):
            for block in range(num_blocks):
                for conv in ("conv1", "conv3"):
                    self.register_layer_override(f"{stage}.{block}.{conv}", packer_l1_acc=True)

    def setup_aspp(self):
        """
        Setup ASPP configurations for all 5 branches.

        ASPP has 5 parallel branches:
        - Branch 0: 1x1 conv (no dilation)
        - Branch 1-3: 3x3 dilated convs (dilation=6, 12, 18)
        - Branch 4: Global average pooling + 1x1 conv
        - Project: 1x1 conv to combine branches

        ASPP is the direct consumer of res5 backbone features, so all branches
        must have deallocate_activation=False to preserve the backbone output.
        """
        self.optimiser.setup_aspp()

        # Accumulate the K reduction in SRAM (packer_l1_acc) for the 1x1 ASPP convolutions, which are
        # lowered to matmul with a large K split across blocks (see setup_resnet_backbone). At 32x64
        # resolution the resident fp32 accumulation buffer fits in SRAM.
        for path in ("aspp.convs.0", "aspp.project"):
            self.register_layer_override(path, packer_l1_acc=True)

    def setup_decoder(self, iteration_index: int = 0):
        """
        Setup decoder configurations for projection and fusion layers.

        Decoder processes features from res5->res4->res3->res2 stages,
        progressively upsampling and fusing features.

        Args:
            iteration_index: Decoder iteration (0 for first pass)
        """
        self.optimiser.setup_decoder(iteration_index)

    def setup_heads(self):
        """Setup all head configurations (semantic, center, offset)."""
        self.optimiser.setup_semantic_head()
        self.optimiser.setup_instance_center_head()
        self.optimiser.setup_instance_offset_head()


class TwentyCoreOptimiser(BaseModelOptimiser):
    """
    Optimization strategy for devices with 5x4 (20) core grids.

    Contains all the layer-specific configurations optimized for 20-core devices.
    """

    def setup_stem(self):
        """
        Stem: 3 convolutions that downsample 512x1024 -> 128x256
        - conv1: 3->64, stride=2, needs height sharding with large act_block_h
        - conv2, conv3: Use width slicing
        """
        self.config.register_layer_override(
            "stem.conv1",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=1312),  # 41 tiles
        )
        self.config._register_multiple_layers(
            ["stem.conv2", "stem.conv3"],
            slice_strategy=WidthSliceStrategyConfiguration(num_slices=0),
        )
        self.config.register_layer_override(
            "stem.maxpool",
            slice_strategy=ChannelSliceStrategyConfiguration(num_slices=2),
            dtype=block_float_dtype(self.config.device),
            output_layout=ttnn.TILE_LAYOUT,
        )

    def setup_res2_stage(self):
        """
        Res2 (128x256): 3 bottleneck blocks, 256 output channels
        - conv2: 3x3 convs need height sharding
        - conv3: 1x1 convs need width slicing to reduce buffer size
        """
        # Conv2: 3x3 spatial convolutions
        self.config._register_stage_blocks(
            "res2",
            3,
            "conv2",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=128),  # 4 tiles
        )

    def setup_res3_stage(self):
        """
        Res3 (128x256->64x128): 4 bottleneck blocks, 512 output channels
        - First block has stride=2 downsample
        - conv2: 3x3 convs with height sharding
        - shortcut: First block uses width slicing and block sharding
        """
        # Conv1: First block takes res2 output as input, must not deallocate it
        self.config.register_layer_override(
            "res3.0.conv1",
            deallocate_activation=False,
        )
        # Conv2: First block downsamples with stride=2
        self.config.register_layer_override(
            "res3.0.conv2",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=256),  # 8 tiles
        )

        # Conv2: Remaining blocks at 64x128 resolution
        self.config._register_stage_blocks(
            "res3",
            3,
            "conv2",
            sharding_strategy=HeightShardedStrategyConfiguration(),
            start_idx=1,
        )

        # Shortcut: Downsample layer in first block
        self.config.register_layer_override(
            "res3.0.shortcut",
            slice_strategy=WidthSliceStrategyConfiguration(num_slices=0),
            sharding_strategy=HeightShardedStrategyConfiguration(),
        )

    def setup_res4_stage(self):
        """
        Res4 (64x128->32x64): 6 bottleneck blocks, 1024 output channels
        - First block has stride=2 downsample
        - conv2: 3x3 convs with height sharding
        - shortcut: First block uses block sharding
        """
        # Conv2: First block downsamples with stride=2
        self.config.register_layer_override(
            "res4.0.conv2",
            sharding_strategy=HeightShardedStrategyConfiguration(),
        )

        # Conv2: Remaining blocks at 32x64 resolution
        for i in range(1, 6):
            self.config.register_layer_override(
                f"res4.{i}.conv2",
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),  # 2 tiles
            )

        # Shortcut: Downsample layer in first block
        self.config.register_layer_override(
            "res4.0.shortcut",
            sharding_strategy=BlockShardedStrategyConfiguration(),
            enable_weights_double_buffer=True,
        )

    def setup_res5_stage(self):
        """
        Res5 (32x64): 3 bottleneck blocks with dilation=2, 2048 output channels
        - All conv2: 3x3 dilated convs with block sharding and width slicing
        """
        for i in range(3):
            self.config.register_layer_override(
                f"res5.{i}.conv2",
                sharding_strategy=BlockShardedStrategyConfiguration(),
                slice_strategy=WidthSliceStrategyConfiguration(num_slices=2),
                enable_weights_double_buffer=True,
            )

    def setup_resnet_activation_fusion(self):
        """
        Disable ReLU fusion for layers where ReLU is applied after residual add.

        In ResNet bottlenecks:
        - conv3 (final 1x1 conv): Output goes to residual add, then ReLU
        - shortcut: Output goes to residual add, then ReLU
        """
        # Disable activation fusion for all conv3 and shortcut layers
        stage_configs = [("res2", 3), ("res3", 4), ("res4", 6), ("res5", 3)]

        for stage, num_blocks in stage_configs:
            for i in range(num_blocks):
                # Disable ReLU fusion for conv3 (output goes to residual add)
                self.config.register_layer_override(f"{stage}.{i}.conv3", activation=None)

                # First block in each stage has shortcut (downsample)
                if i == 0:
                    self.config.register_layer_override(
                        f"{stage}.{i}.shortcut",
                        activation=None,
                        deallocate_activation=False,
                    )

    def setup_resnet_conv1_deallocation(self):
        """
        Set deallocate_activation=False for conv1 in blocks that need to preserve
        the input tensor for residual connections, allowing us to avoid ttnn.clone().

        Blocks that need this:
        - All blocks without shortcuts (i > 0 in each stage)
        - All res4 blocks
        - All res5 blocks

        Exceptions:
        - res3.3: Keep deallocate_activation=True to avoid L1 memory issues
        """
        stage_configs = [("res2", 3), ("res3", 4), ("res4", 6), ("res5", 3)]

        for stage, num_blocks in stage_configs:
            for i in range(num_blocks):
                # Blocks without shortcuts (i > 0) need conv1 to not deallocate input
                # Also, res4 and res5 blocks always need this (even block 0)
                # Exception: res3.3 needs deallocate_activation=True to avoid L1 memory issues
                if (i > 0 or stage in ["res4", "res5"]) and not (stage == "res3" and i == 3):
                    self.config.register_layer_override(
                        f"{stage}.{i}.conv1",
                        deallocate_activation=False,
                    )

    def setup_aspp(self):
        """Setup ASPP configurations for 20-core devices."""
        # Branches without slicing (1x1 convs and pooling)
        no_slice_branches = ["aspp.convs.0", "aspp.convs.4", "aspp.project"]
        self.config._register_multiple_layers(
            no_slice_branches,
            deallocate_activation=False,
        )

        # Dilated conv branches with channel slicing
        dilated_configs = [
            ("aspp.convs.1", 2, 128),  # dilation=6,  2 slices, act_block_h=128
            ("aspp.convs.2", 4, 128),  # dilation=12, 4 slices, act_block_h=128
            ("aspp.convs.3", 4, 64),  # dilation=18, 4 slices, act_block_h=64
        ]

        for path, num_slices, act_block_h in dilated_configs:
            self.config.register_layer_override(
                path,
                slice_strategy=ChannelSliceStrategyConfiguration(num_slices=num_slices),
                sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=act_block_h),
                deallocate_activation=False,
                activation=None,
                enable_weights_double_buffer=True,
            )

        # Also set per-head ASPP paths explicitly to ensure backbone features are preserved
        # Each head has its own ASPP (as decoder.res5.project_conv)
        for head_prefix in ["semantic_head", "instance_head"]:
            # ASPP conv branches (0-4)
            for i in range(5):
                if i == 4:
                    # Branch 4 has a pooling conv
                    self.config.register_layer_override(
                        f"{head_prefix}.decoder.res5.project_conv.convs.4.1",
                        deallocate_activation=False,
                    )
                else:
                    self.config.register_layer_override(
                        f"{head_prefix}.decoder.res5.project_conv.convs.{i}",
                        deallocate_activation=False,
                    )
            # ASPP project layer
            self.config.register_layer_override(
                f"{head_prefix}.decoder.res5.project_conv.project",
                deallocate_activation=False,
            )

    def setup_decoder(self, iteration_index: int = 0):
        """Setup decoder configurations for 20-core devices."""
        # Projection layers: No slicing, preserve backbone outputs for head sharing
        # These are the direct consumers of backbone features, so they must not deallocate them
        projection_layers = [f"decoder.{stage}.project_conv" for stage in ["res5", "res4", "res3", "res2"]]
        self.config._register_multiple_layers(
            projection_layers,
            deallocate_activation=False,
        )

        # Each head has its own decoder, so we need to configure both semantic and instance heads
        for head_prefix in ["semantic_head", "instance_head"]:
            for stage in ["res5", "res4", "res3", "res2"]:
                self.config.register_layer_override(
                    f"{head_prefix}.decoder.{stage}.project_conv",
                    deallocate_activation=False,
                )

        # Fusion layers: Two convs per stage (except res5 which only has projection)
        for stage in ["res4", "res3", "res2"]:
            self.setup_decoder_fuse_conv_0(stage, iteration_index)
            self.setup_decoder_fuse_conv_1(stage)

    def setup_decoder_fuse_conv_0(self, stage: str, iteration_index: int):
        """
        Setup fuse_conv.0 (first fusion conv) for a decoder stage.

        Different stages use different slicing strategies:
        - res2, res3: Channel slicing (higher resolution needs more slicing)
        - res4: Height slicing
        """
        path = f"decoder.{stage}.fuse_conv.0"

        if iteration_index == 0 and stage in ["res3", "res2"]:
            self.config.register_layer_override(
                path,
                slice_strategy=None,
                sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=0),
                deallocate_activation=False,
                activation=None,
            )
        else:
            self.config.register_layer_override(
                path,
                slice_strategy=HeightSliceStrategyConfiguration(num_slices=2),
                sharding_strategy=HeightShardedStrategyConfiguration(),
                deallocate_activation=False,
            )

    def setup_decoder_fuse_conv_1(self, stage: str):
        """Setup fuse_conv.1 (second fusion conv) with width slicing."""
        self.config.register_layer_override(
            f"decoder.{stage}.fuse_conv.1",
            slice_strategy=WidthSliceStrategyConfiguration(num_slices=0),
            sharding_strategy=HeightShardedStrategyConfiguration(),
            deallocate_activation=False,
        )

    def setup_semantic_head(self):
        """
        Semantic segmentation head: 2 intermediate convs + predictor.
        - head.0, head.1: Width slicing with height sharding
        - predictor: No activation (raw logits)
        """
        head_layers = ["semantic_head.head.0", "semantic_head.head.1"]
        self.config._register_multiple_layers(
            head_layers,
            slice_strategy=WidthSliceStrategyConfiguration(num_slices=0),
            sharding_strategy=HeightShardedStrategyConfiguration(),
            deallocate_activation=False,
        )

        self.config.register_layer_override(
            "semantic_head.predictor",
            activation=None,  # Raw logits, no ReLU
            deallocate_activation=False,
        )

    def setup_instance_center_head(self):
        """
        Instance center head: 2 intermediate convs + predictor.
        Same configuration as semantic head.
        """
        head_layers = ["instance_head.center_head.0", "instance_head.center_head.1"]
        self.config._register_multiple_layers(
            head_layers,
            slice_strategy=WidthSliceStrategyConfiguration(num_slices=0),
            sharding_strategy=HeightShardedStrategyConfiguration(),
            deallocate_activation=False,
        )

        self.config.register_layer_override(
            "instance_head.center_predictor",
            activation=None,  # Raw logits, no ReLU
            deallocate_activation=False,
        )

    def setup_instance_offset_head(self):
        """
        Instance offset head: 2 intermediate convs + predictor.
        Same configuration as semantic head.
        """
        head_layers = ["instance_head.offset_head.0", "instance_head.offset_head.1"]
        self.config._register_multiple_layers(
            head_layers,
            slice_strategy=WidthSliceStrategyConfiguration(num_slices=0),
            sharding_strategy=HeightShardedStrategyConfiguration(),
            deallocate_activation=False,
        )

        self.config.register_layer_override(
            "instance_head.offset_predictor",
            activation=None,  # Raw logits, no ReLU
            deallocate_activation=False,
        )


class HundredTenCoreOptimiser(BaseModelOptimiser):
    """
    Optimization strategy for devices with 11x10 (110) core grids.

    Contains all the layer-specific configurations optimized for 110-core devices.
    """

    def setup_stem(self):
        """
        Stem: 3 convolutions that downsample 512x1024 -> 128x256
        - conv1: 3->64, stride=2, needs height sharding with large act_block_h
        - conv2, conv3: Use width slicing
        """
        self.config.register_layer_override(
            "stem.conv1",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            # padded_output_height_ntiles_per_core=38
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=19 * 32),
            enable_weights_double_buffer=True,
        )
        self.config._register_multiple_layers(
            ["stem.conv2", "stem.conv3"],
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=2 * 32),
            enable_weights_double_buffer=True,
        )
        self.config.register_layer_override(
            "stem.maxpool",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            dtype=block_float_dtype(self.config.device),
            output_layout=ttnn.TILE_LAYOUT,
        )

    def setup_res2_stage(self):
        """
        Res2 (128x256): 3 bottleneck blocks, 256 output channels
        Placeholder for 110-core specific optimizations.
        """
        # Shortcut: Downsample layer in first block
        self.config.register_layer_override(
            "res2.0.shortcut",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=320, reshard_if_not_optimal=True),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res2",
            3,
            "conv1",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=320, reshard_if_not_optimal=True),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res2",
            3,
            "conv2",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=320),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res2",
            3,
            "conv3",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=320),
            enable_weights_double_buffer=True,
        )

    def setup_res3_stage(self):
        """
        Res3 (128x256->64x128): 4 bottleneck blocks, 512 output channels
        - First block has stride=2 downsample
        """
        self.config.register_layer_override(
            "res3.0.shortcut",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=96),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res3",
            4,
            "conv1",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=96),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res3",
            4,
            "conv2",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=96),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res3",
            4,
            "conv3",
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=96),
            enable_weights_double_buffer=True,
        )

    def setup_res4_stage(self):
        """
        Res4 (64x128->32x64): 6 bottleneck blocks, 1024 output channels
        - First block has stride=2 downsample
        - conv2: 3x3 convs with height sharding
        - shortcut: override_output_sharding_config forcing to use the same core grid as convs
        """
        self.config.register_layer_override(
            "res4.0.shortcut",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=224, reshard_if_not_optimal=True),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res4",
            6,
            "conv1",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=256, reshard_if_not_optimal=True),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res4",
            6,
            "conv2",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=256),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res4",
            6,
            "conv3",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=256),
            enable_weights_double_buffer=True,
        )

    def setup_res5_stage(self):
        """
        Res5 (32x64): 3 bottleneck blocks with dilation=2, 2048 output channels
        """
        # Shortcut: Downsample layer in first block
        self.config.register_layer_override(
            "res5.0.shortcut",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=224),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res5",
            3,
            "conv1",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=224),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res5",
            3,
            "conv2",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=224),
            enable_weights_double_buffer=True,
        )
        self.config._register_stage_blocks(
            "res5",
            3,
            "conv3",
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=224),
            enable_weights_double_buffer=True,
        )

    def setup_resnet_activation_fusion(self):
        """
        Disable ReLU fusion for layers where ReLU is applied after residual add.

        In ResNet bottlenecks:
        - conv3 (final 1x1 conv): Output goes to residual add, then ReLU
        - shortcut: Output goes to residual add, then ReLU
        """
        # Disable activation fusion for all conv3 and shortcut layers
        stage_configs = [("res2", 3), ("res3", 4), ("res4", 6), ("res5", 3)]

        for stage, num_blocks in stage_configs:
            for i in range(num_blocks):
                # Disable ReLU fusion for conv3 (output goes to residual add)
                self.config.register_layer_override(f"{stage}.{i}.conv3", activation=None)

                # First block in each stage has shortcut (downsample)
                if i == 0:
                    self.config.register_layer_override(
                        f"{stage}.{i}.shortcut",
                        activation=None,
                        deallocate_activation=False,
                    )

    def setup_resnet_conv1_deallocation(self):
        """
        Set deallocate_activation=False for conv1 in blocks that need to preserve
        the input tensor for residual connections, allowing us to avoid ttnn.clone().

        Blocks that need this:
        - All blocks without shortcuts (i > 0 in each stage)
        - All res4 blocks
        - All res5 blocks
        """
        stage_configs = [("res2", 3), ("res3", 4), ("res4", 6), ("res5", 3)]

        for stage, num_blocks in stage_configs:
            for i in range(num_blocks):
                # Blocks without shortcuts (i > 0) need conv1 to not deallocate input
                # Also, res4 and res5 blocks always need this (even block 0)
                if i > 0 or stage in ["res4", "res5"]:
                    self.config.register_layer_override(
                        f"{stage}.{i}.conv1",
                        deallocate_activation=False,
                    )

    def setup_aspp(self):
        """Setup ASPP configurations for 110-core devices."""
        # Dilated conv branches
        dilated_configs = [
            ("aspp.convs.0", 256),  # 1x1 convolution
            ("aspp.convs.1", 128),  # dilation=6, act_block_h=128
            ("aspp.convs.2", 64),  # dilation=12, act_block_h=64
            ("aspp.convs.4", 512),  # pooling conv
            ("aspp.project", 512),  # project conv
        ]

        for path, act_block_h in dilated_configs:
            self.config.register_layer_override(
                path,
                slice_strategy=L1FullSliceStrategyConfiguration(),
                sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=act_block_h),
                deallocate_activation=False,
                enable_weights_double_buffer=True,
            )

        self.config.register_layer_override(
            "aspp.convs.3",  # dilation=18
            slice_strategy=ChannelSliceStrategyConfiguration(num_slices=2),
            sharding_strategy=BlockShardedStrategyConfiguration(act_block_h_override=256),
            deallocate_activation=False,
            activation=None,
            enable_weights_double_buffer=True,
        )

        self.config.register_layer_override(
            "aspp.project",
            deallocate_activation=True,
        )

        # Also set per-head ASPP paths explicitly to ensure backbone features are preserved
        # Each head has its own ASPP (as decoder.res5.project_conv)
        for head_prefix in ["semantic_head", "instance_head"]:
            # ASPP conv branches (0-4)
            for i in range(5):
                if i == 4:
                    # Branch 4 has a pooling conv
                    self.config.register_layer_override(
                        f"{head_prefix}.decoder.res5.project_conv.convs.4.1",
                        deallocate_activation=False,
                    )
                else:
                    self.config.register_layer_override(
                        f"{head_prefix}.decoder.res5.project_conv.convs.{i}",
                        deallocate_activation=False,
                    )
            # ASPP project layer
            self.config.register_layer_override(
                f"{head_prefix}.decoder.res5.project_conv.project",
                deallocate_activation=False,
            )

    def setup_decoder(self, iteration_index: int = 0):
        """Setup decoder configurations for 110-core devices."""
        # Projection layers: No slicing, preserve backbone outputs for head sharing
        # These are the direct consumers of backbone features, so they must not deallocate them
        projection_layers = [f"decoder.{stage}.project_conv" for stage in ["res5", "res4", "res3", "res2"]]
        self.config._register_multiple_layers(
            projection_layers,
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )

        # Each head has its own decoder, so we need to configure both semantic and instance heads
        for head_prefix in ["semantic_head", "instance_head"]:
            for stage in ["res5", "res4", "res3", "res2"]:
                self.config.register_layer_override(
                    f"{head_prefix}.decoder.{stage}.project_conv",
                    slice_strategy=L1FullSliceStrategyConfiguration(),
                    sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
                    deallocate_activation=True,
                    enable_weights_double_buffer=True,
                )

        # Fusion layers: Two convs per stage (except res5 which only has projection)
        for stage in ["res4", "res3", "res2"]:
            self.setup_decoder_fuse_conv_0(stage, iteration_index)
            self.setup_decoder_fuse_conv_1(stage)

    def setup_decoder_fuse_conv_0(self, stage: str, iteration_index: int):
        """
        Setup fuse_conv.0 (first fusion conv) for a decoder stage.
        """
        path = f"decoder.{stage}.fuse_conv.0"

        self.config.register_layer_override(
            path,
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=32),
            enable_weights_double_buffer=True,
        )

    def setup_decoder_fuse_conv_1(self, stage: str):
        """Setup fuse_conv.1 (second fusion conv) with width slicing."""
        self.config.register_layer_override(
            f"decoder.{stage}.fuse_conv.1",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=32),
            enable_weights_double_buffer=True,
        )

    def setup_semantic_head(self):
        """Setup semantic head configurations for 110-core devices."""
        head_layers = ["semantic_head.head.0", "semantic_head.head.1"]
        self.config._register_multiple_layers(
            head_layers,
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )

        self.config.register_layer_override(
            "semantic_head.predictor",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=320),
            activation=None,  # Raw logits, no ReLU
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )

    def setup_instance_center_head(self):
        """
        Instance center head: 2 intermediate convs + predictor.
        Same configuration as semantic head.
        """
        self.config.register_layer_override(
            "instance_head.center_head.0",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            deallocate_activation=False,
            enable_weights_double_buffer=True,
        )

        self.config.register_layer_override(
            "instance_head.center_head.1",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )

        self.config.register_layer_override(
            "instance_head.center_predictor",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            activation=None,  # Raw logits, no ReLU
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )

    def setup_instance_offset_head(self):
        """
        Instance offset head: 2 intermediate convs + predictor.
        Same configuration as semantic head.
        """
        head_layers = ["instance_head.offset_head.0", "instance_head.offset_head.1"]
        self.config._register_multiple_layers(
            head_layers,
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )

        self.config.register_layer_override(
            "instance_head.offset_predictor",
            slice_strategy=L1FullSliceStrategyConfiguration(),
            sharding_strategy=HeightShardedStrategyConfiguration(act_block_h_override=64),
            activation=None,  # Raw logits, no ReLU
            deallocate_activation=True,
            enable_weights_double_buffer=True,
        )


class AnyGridOptimiser(TwentyCoreOptimiser):
    """
    Optimization strategy for core grids without a tuned profile (e.g. Quasar's 8x4, or the
    2-core grid of the Quasar emulator).

    Keeps every per-layer setting the 20-core profile makes for correctness — which convs fuse
    ReLU, which keep their input alive for a residual add or a second head, the maxpool's output
    dtype and layout — but none of its memory-layout tuning: ``ModelOptimisations`` gives every
    conv auto sharding and no spatial slice strategy (input-channel slicing is kept: the op cannot
    do it itself, and ASPP's dilated convs need it on a 2-core grid), and every maxpool no slice
    strategy, so the op
    chooses its own sharding and DRAM slicing for the grid it runs on
    (``determine_slice_config`` in ``sliding_window/op_slicing/op_slicing.cpp``). The final
    upsample matmuls get no program config either (``_setup_matmul_configs``).
    """
