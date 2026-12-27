# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Top-K Router implementation for Mixture of Experts (MoE) in GPT-OSS.

This module implements the routing mechanism that selects which experts should
process each token in the MoE architecture. The router uses a learned linear
transformation followed by top-k selection to assign tokens to experts.

"""

import torch

import ttnn
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_cache_file_name


def topk_router(
    g,
    experts_per_token,
    use_throughput_experts,
    softmax_compute_config=None,
    *,
    prefetcher_signal_id=None,
    return_compact_weights=False,
):
    typecast_needed = False
    if g.dtype != ttnn.bfloat16:
        g_og = g
        typecast_needed = True
        g = ttnn.typecast(g, dtype=ttnn.bfloat16)

    if prefetcher_signal_id is not None:
        expert_weights, expert_indices = ttnn.topk(
            g, k=experts_per_token, dim=-1, sorted=True, prefetcher_signal_id=prefetcher_signal_id
        )
        prefetch.mark_indices_signaled(g.device(), expert_indices, signal_id=prefetcher_signal_id)
    else:
        expert_weights, expert_indices = ttnn.topk(g, k=experts_per_token, dim=-1, sorted=True)
    # ttnn.scatter needs input and src in one dtype and the weights are bfloat16, so take the zeros from the bfloat16 g.
    # zeros_like(g, dtype=...) on a bfloat8_b g would fill on host and write to device, which trace capture rejects.
    need_dense_scatter = not (use_throughput_experts or return_compact_weights)
    dense_zeros = ttnn.zeros_like(g) if need_dense_scatter else None
    if typecast_needed:
        g.deallocate(True)
        g = g_og
    if softmax_compute_config is None:
        softmax_compute_config = ttnn.init_device_compute_kernel_config(
            g.device().arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
    expert_weights = ttnn.softmax(
        expert_weights, dim=1, numeric_stable=True, compute_kernel_config=softmax_compute_config
    )
    if not need_dense_scatter:
        return expert_indices, expert_weights
    else:
        return expert_indices, ttnn.scatter(dense_zeros, dim=1, index=expert_indices, src=expert_weights)


class TopKRouter:
    def __init__(self, mesh_device, hf_config, state_dict, tensor_cache_path=None):
        self.top_k = hf_config.num_experts_per_tok
        self.num_experts = hf_config.num_local_experts
        self.hidden_dim = hf_config.hidden_size
        self.tensor_cache_path = tensor_cache_path
        # Fused op support: matmul + topk + softmax in one kernel
        # The fused kernel uses 4 groups of 3 cores, one per N-tile (32 experts
        # each), so it requires exactly 128 experts and 12 DRAM-aligned cores.
        # Blackhole has only 8 DRAM banks; use the generic router on that architecture.
        # Issue for native 8 bank BH support: https://github.com/tenstorrent/tt-metal/issues/57186
        self.use_fused_op = self.num_experts == 128 and not ttnn.device.is_blackhole(mesh_device)
        torch_weight = state_dict["weight"].transpose(0, 1) if state_dict else None
        torch_bias = state_dict["bias"].unsqueeze(0) if state_dict else None
        # Keep the router weight DRAM-interleaved when the fused op is enabled, because
        # topk_router_gpt reads self.weight directly and expects an interleaved tensor.
        router_weight_mem_cfg = (
            ttnn.DRAM_MEMORY_CONFIG
            if self.use_fused_op
            else prefetch.weight_memory_config_for_load(
                mesh_device, (self.hidden_dim, self.num_experts), ttnn.bfloat16, grouped=False
            )
        )
        self.weight = ttnn.as_tensor(
            torch_weight,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            cache_file_name=get_cache_file_name(tensor_cache_path, "weight"),
            memory_config=router_weight_mem_cfg,
        )
        self.bias = ttnn.as_tensor(
            torch_bias,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16,
            cache_file_name=get_cache_file_name(tensor_cache_path, "bias"),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        # Keep compute_config=None for linear (known quality-safe default)
        # Custom compute configs were previously found to cause quality degradation
        self.compute_config = None

        # Cache softmax compute config (same as what topk_router creates per-call)
        self.softmax_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

        self._fused_bias = None
        # Keep the original unsharded bias for fused op initialization
        # (ttnn.as_tensor shards self.bias across the mesh, but the fused op
        # needs the full [1, num_experts] bias replicated on every device)
        if self.use_fused_op and state_dict:
            self._bias_torch = state_dict["bias"].unsqueeze(0).to(torch.bfloat16)
        else:
            self._bias_torch = None

        # Move the weight to the prefetch layout once, here, so no forward call moves it, and so its ring is
        # reserved before the pipes are made. The fused router reads the original weight, which then stays too.
        self.prefetched_weight = prefetch.prepare_dense_weight(self.weight)
        if self.prefetched_weight is not self.weight and not self.use_fused_op:
            self.weight.deallocate(True)
            self.weight = self.prefetched_weight

    def _init_fused_op(self, device, B):
        """Lazily initialize fused op tensors (bias broadcast + output pre-alloc)."""
        mesh_mapper = ttnn.ReplicateTensorToMesh(device) if isinstance(device, ttnn.MeshDevice) else None

        if self._fused_bias is None:
            if self._bias_torch is not None:
                # Use the original unsharded bias (self._bias_torch is [1, num_experts])
                # and broadcast to [B, num_experts] so every tile row has the bias vector.
                bias_bcast = self._bias_torch.expand(B, -1).contiguous()
            else:
                bias_bcast = None
            self._fused_bias = ttnn.as_tensor(
                bias_bcast,
                dtype=ttnn.bfloat16,
                device=device,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mesh_mapper,
                cache_file_name=get_cache_file_name(self.tensor_cache_path, f"fused_bias_B{B}"),
            )

    def __call__(self, hidden_states, use_throughput_experts, *, indexed_decode: bool = False):
        # Compute actual token count from the tensor volume before reshape,
        # since shape[0] after reshape returns the tile-padded dimension
        # (e.g. 8 tokens padded to 32 in TILE_LAYOUT).
        actual_tokens = hidden_states.volume() // self.hidden_dim
        logical_tokens = hidden_states.logical_volume() // self.hidden_dim
        hidden_states = ttnn.reshape(hidden_states, (-1, self.hidden_dim))

        # Fused op only supports decode mode (B=32, seq_len=1 → shape [32, hidden_dim])
        if self.use_fused_op and actual_tokens == 32 and use_throughput_experts:
            return self._fused_call(hidden_states, use_throughput_experts)

        # Use L1 for decode (small tensors), DRAM for prefill (large sequences)
        is_decode = actual_tokens <= 128
        mem_config = ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG
        router_logits = prefetch.experimental_linear(
            hidden_states,
            self.prefetched_weight,
            bias=self.bias,
            memory_config=mem_config,
            compute_kernel_config=self.compute_config,
        )

        signal_id = None
        if indexed_decode and logical_tokens == 1 and not use_throughput_experts:
            prefetch.ensure_started(router_logits.device())
            signal_id = prefetch.index_signal_id()

        expert_indices, expert_weights = topk_router(
            router_logits,
            self.top_k,
            use_throughput_experts,
            self.softmax_compute_config,
            prefetcher_signal_id=signal_id,
            return_compact_weights=signal_id is not None,
        )
        ttnn.deallocate(router_logits)
        return expert_indices, expert_weights

    def _fused_call(self, hidden_states, use_throughput_experts):
        """Forward pass using fused matmul+topk+softmax kernel.

        Note: Fused op only supports throughput experts (sparse [B,k] output).
        """
        if not use_throughput_experts:
            raise ValueError("Fused topk_router_gpt requires use_throughput_experts=True")

        # Typecast to bf16 if needed (fused op requires bf16 input)
        needs_typecast = hidden_states.dtype != ttnn.bfloat16
        if needs_typecast:
            hidden_states_bf16 = ttnn.typecast(hidden_states, dtype=ttnn.bfloat16)
        else:
            hidden_states_bf16 = hidden_states

        B = hidden_states_bf16.shape[0]
        device = hidden_states_bf16.device()

        # Initialize fused op buffers (once)
        self._init_fused_op(device, B)

        # Run fused matmul + topk + softmax
        indices_rm, weights_rm = ttnn.experimental.topk_router_gpt(
            hidden_states_bf16,
            weight_tensor=self.weight,
            bias_tensor=self._fused_bias,
            k=self.top_k,
            num_experts=self.num_experts,
        )

        if needs_typecast:
            ttnn.deallocate(hidden_states_bf16)

        # The op already reports uint16 / bf16 RM [B, top_k] (32 physical rows), so return its outputs as they are;
        # fused_decode.py handles RM input natively (zero-cost reshape to 4D). Do not slice + deallocate here: a slice
        # that covers the whole logical shape is a no-op that aliases its input, and ttnn.deallocate (force=True)
        # would then free the tensors returned to the caller.
        return indices_rm, weights_rm
