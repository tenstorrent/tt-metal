# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Generic MoE Experts Module.

This module provides a model-agnostic implementation of MoE experts.
Models provide their own ProgramConfig implementations for customization.

Usage:
    from models.experimental.ops.quasar.gpt_oss.tt.experts import Experts, ExpertConfig
    from models.experimental.ops.quasar.gpt_oss.tt.expert_configs import GPTOSSProgramConfig

    config = ExpertConfig(...)
    program_config = GPTOSSProgramConfig()

    experts = Experts(
        mesh_device=mesh_device,
        config=config,
        state_dict=state_dict,
        ccl_manager=ccl_manager,
        mesh_config=mesh_config,
        program_config=program_config,
    )

    output = experts(hidden_states, routing_weights)
"""

import ttnn

from models.experimental.ops.quasar.gpt_oss.config import MeshConfig, ModeConfig

from models.experimental.ops.quasar.gpt_oss.tt import prefetch

from .config import ExpertConfig, ProgramConfig
from .decode import decode_forward
from .prefill import prefill_forward
from .weights import load_expert_weights

__all__ = ["Experts", "ExpertConfig", "ProgramConfig"]


class Experts:
    """
    Generic MoE Expert implementation with automatic decode/prefill dispatch.

    This class provides a clean interface for expert layers. Models provide
    their own ProgramConfig implementations to customize behavior.
    """

    def __init__(
        self,
        mesh_device,
        config: ExpertConfig,
        state_dict,
        ccl_manager,
        mesh_config: MeshConfig,
        program_config: ProgramConfig,
        weight_dtype=ttnn.bfloat4_b,
        tensor_cache_path=None,
    ):
        """
        Initialize expert layers.

        Args:
            mesh_device: TTNN mesh device
            config: Expert configuration
            state_dict: Expert weights dictionary
            ccl_manager: Communication manager
            mesh_config: Mesh parallelization configuration
            program_config: Model-specific program configurations
            weight_dtype: Data type for weights (default: bfloat4_b)
            tensor_cache_path: Optional path for weight caching
        """
        self.config = config
        self.mesh_config = mesh_config
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.program_config = program_config

        # Load weights
        self.weights = load_expert_weights(
            mesh_device=mesh_device,
            config=config,
            state_dict=state_dict,
            mesh_config=mesh_config,
            weight_dtype=weight_dtype,
            tensor_cache_path=tensor_cache_path,
        )
        self.weights = prefetch.prepare_expert_weights(self.weights)

        # Cache prefill sparsity (created once, reused for all prefill calls)
        self.prefill_sparsity = self._create_prefill_sparsity()

        # For backward compatibility
        self.intermediate_size = config.intermediate_size
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size

    def _create_prefill_sparsity(self):
        """Create prefill sparsity mask once and reuse."""
        import torch
        from models.experimental.ops.quasar.gpt_oss.config import Mode

        prefill_config = self.mesh_config.get_config(Mode.PREFILL)
        prefill_ep = prefill_config.ep
        tokens_per_ep = self.config.num_experts // prefill_ep

        sparsity = torch.zeros(1, 1, prefill_ep, self.config.num_experts)
        for i in range(prefill_ep):
            sparsity[:, :, i, i * tokens_per_ep : (i + 1) * tokens_per_ep] = torch.ones(1, 1, 1, tokens_per_ep)

        # The mask lives in L1, not DRAM. It is created once and read by every prefill sparse_matmul, whose kernels
        # loop exactly nnz times. On the Quasar emulator models DRAM above the 64 MiB each channel stores wraps
        # around, so later DRAM writes can overwrite a DRAM copy; its nonzero count then no longer matches nnz and
        # the kernels deadlock. The mask is 1 x num_experts bfloat16 values.
        return ttnn.from_torch(
            sparsity,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            device=self.mesh_device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                dims=(-2, None) if prefill_ep > 1 else (None, None),
                mesh_shape=self.mesh_device.shape,
                mesh_device=self.mesh_device,
            ),
        )

    def __call__(
        self,
        hidden_states,
        topk_expert_weights: ttnn.Tensor,
        is_decode: bool = True,
        topk_expert_indices: ttnn.Tensor = None,
    ):
        """
        Forward pass - automatically dispatches to decode or prefill.

        Args:
            hidden_states: Input tensor [batch, seq_len, hidden_size]
            topk_expert_weights: Sparse router scores output [seq_len, num_experts]
            is_decode: Decode mode
            topk_expert_indices: Top-k expert indices per token (unused in this version of experts)

        Returns:
            Expert output tensor [1, batch, seq_len, hidden_size]
        """
        # Determine mode based on sequence length
        if is_decode:
            return decode_forward(
                hidden_states=hidden_states,
                routing_weights=topk_expert_weights,
                weights=self.weights,
                config=self.config,
                mesh_config=self.mesh_config,
                mesh_device=self.mesh_device,
                ccl_manager=self.ccl_manager,
                program_config=self.program_config,
            )
        else:
            return prefill_forward(
                hidden_states=hidden_states,
                routing_weights=topk_expert_weights,
                weights=self.weights,
                config=self.config,
                mesh_config=self.mesh_config,
                mesh_device=self.mesh_device,
                ccl_manager=self.ccl_manager,
                program_config=self.program_config,
                prefill_sparsity=self.prefill_sparsity,
            )
