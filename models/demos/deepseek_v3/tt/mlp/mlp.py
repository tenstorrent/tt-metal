# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from pathlib import Path
from typing import Any, final

import torch
from transformers.configuration_utils import PretrainedConfig

import ttnn
from models.demos.deepseek_v3.tt.ccl import CCL
from models.demos.deepseek_v3.utils.abstract_module import AbstractModule
from models.demos.deepseek_v3.utils.config_dataclass import (
    AllGatherAsyncConfig,
    FromWeightConfig,
    LinearConfig,
    MeshDeviceStub,
    MulConfig,
    OpConfigBase,
    ReduceScatterAsyncMinimalConfig,
)
from models.demos.deepseek_v3.utils.config_helpers import (
    COMPUTE_KERNEL_CONFIG_HIFI2,
    SEQ_LEN_CHUNK_SIZE,
    dram_sharded_weight_config,
    even_int_div,
    find_largest_divisor,
    get_activation_sharding_core_counts_for_dram_matmul,
    get_dram_sharded_matmul_config,
    get_state_dicts,
    shard_and_save,
)
from models.demos.deepseek_v3.utils.run_config import (
    MESH_DEVICE_STATE_DICT_KEY,
    ModelDecodeConfig,
    ModelPrefillConfig,
    ModelState,
    RunDecodeConfig,
    RunPrefillConfig,
    WeightConfig,
)


class MLP(AbstractModule):
    """MLP module with 1D tensor parallelism based on TTT code.
    See the `AbstractModule` docstring for usage info.
    NOTE: This is not the MLP we will use for DeepSeek-R1, but we do use it as a base class for the other MLPs.
    """

    WEIGHT_TORCH_DTYPE = torch.bfloat16
    WEIGHT_DTYPE = ttnn.bfloat8_b

    @dataclass
    class ProgramConfigData(OpConfigBase):
        """Data class for the data for generating the PC for ttnn.linear."""

        dim: int
        hidden_dim: int
        num_devices: int
        core_grid_size: ttnn.CoreCoord

    @classmethod
    def convert_weights(
        cls,
        hf_config: PretrainedConfig,
        state_dicts: tuple[dict[str, torch.Tensor] | None, ...],
        output_path: Path,
        mesh_device: ttnn.Device,
    ) -> WeightConfig:
        return {
            models_name: {
                "input_tensor_b": cls.convert_metaweight(
                    output_path / f"{models_name}.input_tensor_b",
                    get_state_dicts(
                        state_dicts,
                        f"{hf_name}.weight",
                        shape=(out_features, in_features),
                        dtype=cls.WEIGHT_TORCH_DTYPE,
                    ),
                    mesh_device,
                    is_w2,
                ),
            }
            for hf_name, models_name, is_w2 in [
                ("gate_proj", "w1", False),
                ("down_proj", "w2", True),
                ("up_proj", "w3", False),
            ]
            for in_features, out_features in [cls.get_weight_shape(hf_config, is_w2)]
        }

    @final
    @classmethod
    def convert_metaweight(
        cls,
        path: Path,
        torch_metaweight_tensor: torch.Tensor,
        mesh_device: ttnn.Device,
        is_w2: bool,
    ) -> ttnn.Tensor:
        """
        Convert a normal (non-quantized) weight tensor to a format suitable for TTNN.

        Args:
            metaweight_tensor: The weight tensor.
            mesh_device: The mesh device to use for the conversion.

        Returns:
            The converted TTNN tensor.
        """
        torch_metaweight_tensor = torch_metaweight_tensor.transpose(
            2, 1
        ).contiguous()  # In torch the weights are in (out_features, in_features) format

        # Calculate the expected weight dimensions
        num_shards, per_device_in_features, per_device_out_features = torch_metaweight_tensor.shape
        mp, tp = mesh_device.shape
        assert num_shards == mp, "Number of mesh rows does not match weight shards"

        if is_w2:
            per_device_in_features = even_int_div(per_device_in_features, tp)
            mesh_sharded_dim = 1
        else:
            per_device_out_features = even_int_div(per_device_out_features, tp)
            mesh_sharded_dim = 2

        # Convert the torch tensor to a TTNN tensor
        return shard_and_save(
            path,
            torch_metaweight_tensor,
            shard_dims=(0, mesh_sharded_dim),
            mesh_device=mesh_device,
            remove_dims=(True, False),
            dtype=cls.WEIGHT_DTYPE,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dram_sharded_weight_config(
                per_device_in_features,
                per_device_out_features,
                mesh_device.dram_grid_size(),
            ),
        )

    @final
    @classmethod
    def get_weight_shape(cls, hf_config: PretrainedConfig, is_w2: bool) -> tuple[int, int]:
        """Get the shape of the weight tensor for the MLP."""
        dim, hidden_dim = cls._get_model_dims_from_cfg(hf_config)
        if is_w2:
            return hidden_dim, dim
        else:
            return dim, hidden_dim

    @classmethod
    def prefill_model_config(
        cls, hf_config: PretrainedConfig, mesh_device: ttnn.Device, fabric_config: ttnn.FabricConfig
    ) -> ModelPrefillConfig:
        """Generate prefill configuration for this module.

        Args:
            hf_config: HuggingFace model configuration object
            mesh_device: TTNN mesh device the model will be placed later on

        Returns:
            ModelPrefillConfig containing operator configurations for prefill mode
        """
        grid_size = mesh_device.compute_with_storage_grid_size()
        matmul_core_grid_size = ttnn.CoreCoord(
            grid_size.x,
            grid_size.y,
        )  # NOTE: we might modify this later during optimization stage

        # Calculate device metrics
        _, mesh_width = mesh_device.shape

        # Extract dimensions from HF config
        dim, hidden_dim = cls._get_model_dims_from_cfg(hf_config)

        # Compute the program config for the linear layers
        linear_op_config = LinearConfig(
            input_tensor_b=FromWeightConfig(MeshDeviceStub(mesh_device.shape)),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=COMPUTE_KERNEL_CONFIG_HIFI2,
        )

        # Construct the config
        return {
            "all_gather": AllGatherAsyncConfig(
                mesh_device=MeshDeviceStub(mesh_device.shape),
                cluster_axis=1,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "max_rows": SEQ_LEN_CHUNK_SIZE,  # NOTE: should be 512 for blackhole (in case of future bring-up)
            "linear_pc_gen": MLP.ProgramConfigData(
                dim=dim, hidden_dim=hidden_dim, num_devices=mesh_width, core_grid_size=matmul_core_grid_size
            ),
            "w1": linear_op_config,
            "w2": linear_op_config,
            "w3": linear_op_config,
            "mul": MulConfig(
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
            ),
            "reduce_scatter_async": ReduceScatterAsyncMinimalConfig(
                dim=3,  # We are scattering across the feature dimension (last one)
                cluster_axis=1,  # Reduce-scatter across the mesh rows
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            "output_memory_config": ttnn.DRAM_MEMORY_CONFIG,
            "input_memory_config": ttnn.DRAM_MEMORY_CONFIG,
        }

    @classmethod
    def decode_model_config(
        cls,
        hf_config: PretrainedConfig,
        mesh_device: ttnn.Device,
        fabric_config: ttnn.FabricConfig,
        batch_size_per_row: int,
        input_num_cores: int | None = None,
        output_num_cores: int | None = None,
    ) -> ModelDecodeConfig:
        """Generate decode configuration for this module.

        Args:
            hf_config: HuggingFace model configuration object
            mesh_device: TTNN mesh device the model will be placed later on
            input_num_cores (optional): Number of cores the input tensor is sharded on.
                Must be a divisor of the tile width of the input tensor (i.e. sharding cannot be padded)
            output_num_cores (optional): Number of cores the output tensor is sharded on.
                Must be a divisor of the tile width of the output tensor (i.e. sharding cannot be padded)

        Returns:
            ModelDecodeConfig containing operator configurations for decode mode
        """
        # Extract dimensions from HF config
        dim, hidden_dim = cls._get_model_dims_from_cfg(hf_config)

        # Calculate device metrics
        _, mesh_width = mesh_device.shape
        grid_size = mesh_device.compute_with_storage_grid_size()
        max_num_cores = grid_size.x * grid_size.y
        input_num_cores = input_num_cores or max(
            get_activation_sharding_core_counts_for_dram_matmul(dim, max_num_cores)
        )
        inner_num_cores = max(
            get_activation_sharding_core_counts_for_dram_matmul(even_int_div(hidden_dim, mesh_width), max_num_cores)
        )
        output_num_cores = output_num_cores or max(
            get_activation_sharding_core_counts_for_dram_matmul(even_int_div(dim, mesh_width), max_num_cores)
        )
        assert (
            input_num_cores <= max_num_cores
        ), "input_num_cores must be less than or equal to the maximum number of cores"
        assert (
            output_num_cores <= max_num_cores
        ), "output_num_cores must be less than or equal to the maximum number of cores"
        assert dim % input_num_cores == 0, "input_num_cores must divide the input tensor width evenly"
        assert (
            even_int_div(dim, mesh_width) % output_num_cores == 0
        ), "output_num_cores must divide the output tensor width evenly"

        # Calculate input and output memory configurations

        input_memory_config = cls._get_decode_activation_memory_config(
            dim,
            input_num_cores,
            mesh_device,
            batch_size_per_row=batch_size_per_row,
        )
        output_memory_config = cls._get_decode_activation_memory_config(
            even_int_div(dim, mesh_width),
            output_num_cores,
            mesh_device,
            batch_size_per_row=batch_size_per_row,
        )

        # Construct the config
        return {
            "all_gather": AllGatherAsyncConfig(
                mesh_device=MeshDeviceStub(mesh_device.shape),
                cluster_axis=1,
                dim=-1,
                memory_config=input_memory_config,
            ),
            "w1": LinearConfig(
                input_tensor_b=FromWeightConfig(MeshDeviceStub(mesh_device.shape)),
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=get_dram_sharded_matmul_config(
                    batch_size_per_row,
                    dim,
                    even_int_div(hidden_dim, mesh_width),
                    input_num_cores,
                    inner_num_cores,
                ),
                compute_kernel_config=COMPUTE_KERNEL_CONFIG_HIFI2,
            ),
            "w2": LinearConfig(
                input_tensor_b=FromWeightConfig(MeshDeviceStub(mesh_device.shape)),
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=get_dram_sharded_matmul_config(
                    batch_size_per_row,
                    even_int_div(hidden_dim, mesh_width),
                    dim,
                    inner_num_cores,
                    output_num_cores,
                ),
                compute_kernel_config=COMPUTE_KERNEL_CONFIG_HIFI2,
            ),
            "w3": LinearConfig(
                input_tensor_b=FromWeightConfig(MeshDeviceStub(mesh_device.shape)),
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=get_dram_sharded_matmul_config(
                    batch_size_per_row,
                    dim,
                    even_int_div(hidden_dim, mesh_width),
                    input_num_cores,
                    inner_num_cores,
                ),
                compute_kernel_config=COMPUTE_KERNEL_CONFIG_HIFI2,
            ),
            "mul": MulConfig(
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
            ),
            "reduce_scatter_async": ReduceScatterAsyncMinimalConfig(
                cluster_axis=1,  # Reduce-scatter across the mesh rows
                dim=3,  # We are scattering across the feature dimension (last one)
                memory_config=output_memory_config,
            ),
            "output_memory_config": output_memory_config,  # For asserting the output of the MLP
            "input_memory_config": input_memory_config,
        }

    @classmethod
    def _get_model_dims_from_cfg(cls, hf_config: PretrainedConfig) -> tuple[int, int]:
        """Get the dimensions of the model from the HuggingFace config.

        Args:
            hf_config: HuggingFace model configuration object.

        Returns:
            Tuple containing the input dimension and hidden dimension of the MLP.
        """
        dim = hf_config.hidden_size
        hidden_dim = hf_config.intermediate_size
        return dim, hidden_dim

    @final
    @classmethod
    def _get_decode_activation_memory_config(
        cls,
        per_device_width: int,
        activation_sharding_num_cores: int,
        mesh_device: ttnn.Device,
        batch_size_per_row: int,
    ) -> ttnn.MemoryConfig:
        """Get the memory config for an activation tensor in decode mode."""
        return ttnn.create_sharded_memory_config_(
            shape=(
                ttnn.core.roundup(batch_size_per_row, ttnn.TILE_SIZE),
                ttnn.core.roundup(even_int_div(per_device_width, activation_sharding_num_cores), ttnn.TILE_SIZE),
            ),
            core_grid=ttnn.num_cores_to_corerangeset(
                activation_sharding_num_cores,
                mesh_device.compute_with_storage_grid_size(),
                row_wise=True,
            ),
            strategy=ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            tile_layout=True,
            use_height_and_width_as_shard_shape=True,
        )

    @classmethod
    def create_state(cls, hf_config: PretrainedConfig, mesh_device: ttnn.Device, ccl: CCL) -> ModelState:
        """Create the model state for this module.

        Args:
            hf_config: HuggingFace model configuration object
            mesh_device: TTNN mesh device the model will be placed later on
            ccl: CCL instance for async CCLs

        Returns:
            ModelState containing the state information for this module
        """
        # Store CCL object for runtime semaphore initialization
        return {
            MESH_DEVICE_STATE_DICT_KEY: mesh_device,
            "ccl": ccl,
        }

    @staticmethod
    def _get_prefill_pc(
        seq_len: int,
        dim: int,
        hidden_dim: int,
        num_devices: int,
        core_grid_size: ttnn.CoreCoord,
        is_w2: bool,
        device: ttnn.MeshDevice,
    ) -> Any:
        """Get the program config for linear layers in prefill mode based on sequence length."""
        if is_w2:
            per_device_in_features, per_device_out_features = even_int_div(hidden_dim, num_devices), dim
        else:
            per_device_in_features, per_device_out_features = dim, even_int_div(hidden_dim, num_devices)

        per_core_M_tiles = ttnn.core.divup(seq_len, ttnn.TILE_SIZE * core_grid_size.y)
        K_tiles = ttnn.core.divup(per_device_in_features, ttnn.TILE_SIZE)
        per_core_N_tiles = ttnn.core.divup(per_device_out_features, ttnn.TILE_SIZE * core_grid_size.x)

        # not to OOM on L1 for seq_len>=16k
        bf16_tile_bytes = 2 * ttnn.TILE_SIZE * ttnn.TILE_SIZE
        fp32_tile_bytes = 4 * ttnn.TILE_SIZE * ttnn.TILE_SIZE  # fp32_dest_acc_en=True
        max_l1 = ttnn.get_max_worker_l1_unreserved_size(device)
        out_cb_bytes = per_core_M_tiles * per_core_N_tiles * bf16_tile_bytes
        interm_cb_bytes = per_core_M_tiles * per_core_N_tiles * fp32_tile_bytes
        available_for_in_cbs = max_l1 - out_cb_bytes - interm_cb_bytes
        # in0 and in1 are each double-buffered BF16; solve for in0_block_w:
        max_in0_block_w = max(1, available_for_in_cbs // (2 * bf16_tile_bytes * (per_core_M_tiles + per_core_N_tiles)))

        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=core_grid_size,
            in0_block_w=find_largest_divisor(K_tiles, min(8, max_in0_block_w)),
            out_subblock_h=1,
            out_subblock_w=find_largest_divisor(
                per_core_N_tiles,
                4,  # out_subblock_h * out_subblock_w <= 4
            ),
            per_core_M=per_core_M_tiles,
            per_core_N=per_core_N_tiles,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=False,
        )

    @staticmethod
    def _fwd_all_gather_preff1_3(x: ttnn.Tensor, cfg: dict, ccl) -> ttnn.Tensor:
        """Wrapper for all-gather before FF1/3 projections."""
        return ttnn.experimental.all_gather_async(x, **ccl.populate_all_gather_runtime_args(cfg["all_gather"]))

    @staticmethod
    def _fwd_ff1_3(
        x: ttnn.Tensor, w1_cfg: dict, w3_cfg: dict, program_config: Any = None
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Wrapper for FF1 (gate) and FF3 (up) projections.

        Args:
            x: Input tensor
            w1_cfg: Config for w1 linear (cfg["w1"])
            w3_cfg: Config for w3 linear (cfg["w3"])
            program_config: Optional program config (required for prefill, None for decode)
        """
        if program_config is not None:  # prefill
            w1_out = ttnn.linear(x, program_config=program_config, **w1_cfg)
            w3_out = ttnn.linear(x, program_config=program_config, **w3_cfg)
        else:  # decode
            w1_out = ttnn.linear(x, **w1_cfg)
            w3_out = ttnn.linear(x, **w3_cfg)
        return w1_out, w3_out

    @staticmethod
    def _fwd_mul(w1_out: ttnn.Tensor, w3_out: ttnn.Tensor, mul_cfg: dict) -> ttnn.Tensor:
        """Wrapper for element-wise multiply.

        Args:
            w1_out: First input
            w3_out: Second input
            mul_cfg: Config for mul operation (cfg["mul"])

        Note: mul_cfg should contain input_tensor_a_activations=[SILU] for fused activation.
        """
        return ttnn.mul(w1_out, w3_out, **mul_cfg)

    @staticmethod
    def _fwd_ff2(x: ttnn.Tensor, w2_cfg: dict, program_config: Any = None) -> ttnn.Tensor:
        """Wrapper for FF2 (down) projection.

        Args:
            x: Input tensor
            w2_cfg: Config for w2 linear (cfg["w2"])
            program_config: Optional program config (required for prefill, None for decode)
        """
        if program_config is not None:  # prefill
            return ttnn.linear(x, program_config=program_config, **w2_cfg)
        else:  # decode
            return ttnn.linear(x, **w2_cfg)

    @staticmethod
    def _fwd_reduce_scatter_post_ff2(x: ttnn.Tensor, cfg: dict, ccl) -> ttnn.Tensor:
        """Wrapper for reduce-scatter after FF2.
        Matches: forward_prefill lines 473-475, forward_decode lines 511-513
        """
        return ttnn.experimental.reduce_scatter_minimal_async(
            x, **ccl.populate_reduce_scatter_runtime_args(cfg["reduce_scatter_async"])
        )

    @classmethod
    def _forward_compute_only(cls, x: ttnn.Tensor, cfg: RunPrefillConfig | RunDecodeConfig, mode: str) -> ttnn.Tensor:
        """
        Core MLP computation without CCL operations.
        Used by SharedExpert since MoEDecoderBlock2D handles CCLs externally.

        Args:
            x: Input tensor (already gathered if needed)
            cfg: Configuration for prefill or decode mode
            mode: Either "prefill" or "decode"

        Returns:
            Output tensor without reduce_scatter applied
        """
        if mode == "prefill":
            # For SharedExpert, we handle de-chunking here since no reduce_scatter follows
            output, (original_seq_len, pad_rows) = cls._forward_prefill_compute_only(x, cfg)

            # De-chunk the output if needed (for SharedExpert usage)
            num_layers = x.shape[0]
            _, _, _, output_dim = output.shape
            if original_seq_len > cfg["max_rows"]:
                output = ttnn.reshape(output, [num_layers, 1, -1, output_dim])
                if pad_rows > 0:
                    output = ttnn.slice(output, [0, 0, 0, 0], [num_layers, 1, original_seq_len, output_dim])

            return output
        elif mode == "decode":
            return cls._forward_decode_compute_only(x, cfg)
        else:
            raise ValueError(f"Invalid mode: {mode}")

    @classmethod
    def _forward_prefill_compute_only(
        cls, x: ttnn.Tensor, cfg: RunPrefillConfig
    ) -> tuple[ttnn.Tensor, tuple[int, int]]:
        """
        Prefill computation without CCL operations.

        Returns:
            Tuple of (output tensor, (original_seq_len, pad_rows))
        """
        num_layers, _, seq_len, _ = x.shape
        original_seq_len = seq_len

        # Chunk the input if needed
        pad_rows = 0
        if seq_len > cfg["max_rows"]:  # For large sequence lengths, process the input in chunks
            if seq_len % cfg["max_rows"] != 0:
                pad_rows = cfg["max_rows"] - (seq_len % cfg["max_rows"])
                x_padded = ttnn.pad(x, padding=((0, 0), (0, 0), (0, pad_rows), (0, 0)), value=0.0)
                ttnn.deallocate(x)
                x = x_padded
                seq_len += pad_rows
            x = ttnn.reshape(x, [num_layers, even_int_div(seq_len, cfg["max_rows"]), cfg["max_rows"], -1])
            seq_len = cfg["max_rows"]

        # Gate and up projections with dynamic program configs
        w1_out, w3_out = cls._fwd_ff1_3(
            x,
            cfg["w1"],
            cfg["w3"],
            program_config=cls._get_prefill_pc(seq_len=seq_len, is_w2=False, device=x.device(), **cfg["linear_pc_gen"]),
        )

        # Apply activation and multiply
        activated = cls._fwd_mul(w1_out, w3_out, cfg["mul"])
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)

        # Down projection with dynamic program configs
        output = cls._fwd_ff2(
            activated,
            cfg["w2"],
            program_config=cls._get_prefill_pc(
                seq_len=seq_len, is_w2=True, device=activated.device(), **cfg["linear_pc_gen"]
            ),
        )
        ttnn.deallocate(activated)

        # Return output and chunking info for de-chunking after reduce_scatter
        return output, (original_seq_len, pad_rows)

    @classmethod
    def _forward_decode_compute_only(cls, x: ttnn.Tensor, cfg: RunDecodeConfig) -> ttnn.Tensor:
        """Decode computation without CCL operations."""
        # Gate and up projections
        w1_out, w3_out = cls._fwd_ff1_3(x, cfg["w1"], cfg["w3"])

        # Apply activation and multiply
        activated = cls._fwd_mul(w1_out, w3_out, cfg["mul"])
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)

        # Down projection
        output = cls._fwd_ff2(activated, cfg["w2"])
        ttnn.deallocate(activated)

        return output

    @classmethod
    def forward_prefill(cls, x: ttnn.Tensor, cfg: RunPrefillConfig) -> ttnn.Tensor:
        num_layers = x.shape[0]

        # CCL runtime initialization in execution order
        ccl = cfg["ccl"]

        # All gather for efficient matmuls
        x = cls._fwd_all_gather_preff1_3(x, cfg, ccl)

        # Perform the core computation
        output, (original_seq_len, pad_rows) = cls._forward_prefill_compute_only(x, cfg)

        # Reduce-scatter across devices to sum partial results
        output = cls._fwd_reduce_scatter_post_ff2(output, cfg, ccl)

        # De-chunk the output if the input was chunked
        _, _, _, output_dim = output.shape
        if original_seq_len > cfg["max_rows"]:
            output = ttnn.reshape(output, [num_layers, 1, -1, output_dim])
            if pad_rows > 0:
                output = ttnn.slice(output, [0, 0, 0, 0], [num_layers, 1, original_seq_len, output_dim])

        assert output.memory_config() == cfg["output_memory_config"]
        return output

    @classmethod
    def forward_decode(cls, x: ttnn.Tensor, cfg: RunDecodeConfig) -> ttnn.Tensor:
        # CCL runtime initialization in execution order
        ccl = cfg["ccl"]

        # All gather
        x = cls._fwd_all_gather_preff1_3(x, cfg, ccl)

        # Perform the core computation
        w2_out = cls._forward_decode_compute_only(x, cfg)

        # Add reduce-scatter
        output = cls._fwd_reduce_scatter_post_ff2(w2_out, cfg, ccl)
        ttnn.deallocate(w2_out)

        assert output.memory_config() == cfg["output_memory_config"]
        return output
