# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Decode forward pass for experts (seq_len=1)."""

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.config import Mode

from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.quasar_dtype import resolve_quasar_activation_dtype

from .config import ExpertConfig, ProgramConfig
from .operations import apply_expert_parallel_allreduce, apply_swiglu, apply_tensor_parallel_allreduce
from .weights import ExpertWeights


def down_output_memory_config(down_input, output_width, mesh_device):
    """Memory config for `down`, the output of the down projection: SRAM, unless `down` and its input `down_input`
    do not fit there together.

    `down_input` and `down` are interleaved over every core's SRAM bank, and `down_input` stays allocated while
    the op runs. On a small device (for example 2 cores), `down_input` and `down` together need more than a bank
    holds, so `down` goes to DRAM. Half a bank is the limit, which leaves the other half for the op's circular
    buffers and other live tensors.
    """
    grid = mesh_device.compute_with_storage_grid_size()
    num_banks = grid.x * grid.y
    # The packed buffer size also covers the block float formats, which have no per-element size.
    input_bytes = down_input.spec.compute_packed_buffer_size_bytes()
    output_bytes = input_bytes // down_input.padded_shape[-1] * output_width
    l1_bank_size = ttnn._ttnn.reports.get_device_info(mesh_device).l1_bank_size
    if (input_bytes + output_bytes) / num_banks > l1_bank_size / 2:
        return ttnn.DRAM_MEMORY_CONFIG
    return ttnn.L1_MEMORY_CONFIG


def gate_up_output_memory_config(num_experts, width, mesh_device, dtype=ttnn.bfloat8_b):
    """Memory config for the gate and up projection outputs: SRAM, unless they do not fit there.

    Each output is `[1, num_experts, 32, width]`, interleaved over every core's SRAM bank. `gate` and
    `up` are live together, and SwiGLU adds two more temporaries of the same size (`gate_alpha`, `gate_sigmoid`), so
    four such tensors must fit. On a small device (for example Saturn's 1x3 3 MiB L1 grid) they take more than a bank
    holds and push the SRAM allocations down into the region the next op's circular buffers need, so they go to DRAM.
    Half a bank is the limit, which leaves the other half for the op's circular buffers and other live tensors.
    """
    grid = mesh_device.compute_with_storage_grid_size()
    num_banks = grid.x * grid.y
    tile_w = 32
    # On Quasar, gate/up outputs are activations feeding SwiGLU, so block-float requests stay in bfloat16.
    effective_dtype = resolve_quasar_activation_dtype(dtype) if is_quasar() else dtype
    tile_bytes = prefetch._tile_bytes(effective_dtype)
    tiles = num_experts * (-(-width // tile_w))
    tensor_bytes = tiles * tile_bytes
    l1_bank_size = ttnn._ttnn.reports.get_device_info(mesh_device).l1_bank_size
    if 4 * tensor_bytes / num_banks > l1_bank_size / 2:
        return ttnn.DRAM_MEMORY_CONFIG
    return ttnn.L1_MEMORY_CONFIG


def _decode_forward_indexed(
    hidden_states,
    routing_weights,
    topk_expert_indices,
    dummy_sparsity,
    id_lut_rm,
    bias_rm: dict,
    weights: ExpertWeights,
    config: ExpertConfig,
    mesh_config,
    mesh_device,
    ccl_manager,
    program_config: ProgramConfig,
    tp: int,
    activation_dtype,
):
    """Compact B=1, EP=1 decode via ``INDEX_LIST`` sparse_matmul (k active slots instead of E)."""
    k = config.num_experts_per_tok
    output_tile = ttnn.Tile([32, 32])
    gate_up_memory_config = gate_up_output_memory_config(
        k, weights.intermediate_size_per_device, mesh_device, dtype=activation_dtype
    )

    # Convert UINT16 TILE topk indices to ROW_MAJOR BFLOAT16 without calling typecast(UINT16),
    # which Quasar rejects because UInt16 is not a supported DFB format:
    # 1. to_layout(ROW_MAJOR) uses untilize_with_unpadding (declares Int16 DFB, bit-exact for 16-bit);
    # 2. gather(ROW_MAJOR bf16 LUT [1, E], dim=-1, index=ids_rm_u16) stages UINT16 indices in a
    #    scratchpad and emits [1, k] ROW_MAJOR BFLOAT16 exact expert IDs (0..256) for ttnn.embedding.
    ids_rm_u16 = ttnn.to_layout(topk_expert_indices, ttnn.ROW_MAJOR_LAYOUT)
    ids_rm_u16 = ttnn.reshape(ids_rm_u16, (1, k))
    ids_bf16_rm = ttnn.gather(id_lut_rm, dim=-1, index=ids_rm_u16)
    ids_rm_u16.deallocate(True)

    try:
        # Gate projection: [1, 1, 1, H] x [1, E, H, I] (indexed by k ids) -> compact [1, k, 1, I]
        gate = prefetch.sparse_matmul(
            hidden_states,
            weights.gate_proj,
            sparsity=dummy_sparsity,
            indices=topk_expert_indices,
            nnz=None,
            memory_config=gate_up_memory_config,
            output_tile=output_tile,
            program_config=program_config.get_decode_gate_up_config(
                hidden_states.shape[2], weights.gate_proj.shape[3], k=hidden_states.shape[-1]
            ),
            dtype=activation_dtype,
        )
        gate = ttnn.reshape(gate, (1, k, 1, weights.intermediate_size_per_device))
        gate = ttnn.transpose(gate, 1, 2)
        gate = ttnn.reshape(gate, (1, k, weights.intermediate_size_per_device))
        gate_bias = ttnn.embedding(ids_bf16_rm, bias_rm["gate"], layout=ttnn.TILE_LAYOUT)
        gate = ttnn.add(gate, gate_bias, output_tensor=gate)
        gate_bias.deallocate(True)

        # Up projection -> compact [1, k, 1, I]
        up = prefetch.sparse_matmul(
            hidden_states,
            weights.up_proj,
            sparsity=dummy_sparsity,
            indices=topk_expert_indices,
            nnz=None,
            memory_config=gate_up_memory_config,
            output_tile=output_tile,
            program_config=program_config.get_decode_gate_up_config(
                hidden_states.shape[2], weights.up_proj.shape[3], k=hidden_states.shape[-1]
            ),
            dtype=activation_dtype,
        )
        hidden_states.deallocate(True)
        up = ttnn.reshape(up, (1, k, 1, weights.intermediate_size_per_device))
        up = ttnn.transpose(up, 1, 2)
        up = ttnn.reshape(up, (1, k, weights.intermediate_size_per_device))
        up_bias = ttnn.embedding(ids_bf16_rm, bias_rm["up"], layout=ttnn.TILE_LAYOUT)
        up = ttnn.add(up, up_bias, output_tensor=up)
        up_bias.deallocate(True)

        # SwiGLU on compact [1, k, I] (k slots instead of E)
        down_input = apply_swiglu(gate, up, config)
        down_input = ttnn.transpose(down_input, 1, 0)
        down_input = ttnn.reshape(down_input, (1, k, 1, weights.intermediate_size_per_device))

        # Down projection: compact A [1, k, 1, I] x B [1, E, I, H] (indexed by k ids) -> [1, k, 1, H]
        down = prefetch.sparse_matmul(
            down_input,
            weights.down_proj,
            sparsity=dummy_sparsity,
            indices=topk_expert_indices,
            nnz=None,
            memory_config=down_output_memory_config(down_input, weights.down_proj.shape[-1], mesh_device),
            output_tile=output_tile,
            is_input_a_sparse=True,
            program_config=program_config.get_decode_down_config(
                down_input.shape[2], weights.down_proj.shape[-1], k=down_input.shape[-1]
            ),
            dtype=activation_dtype,
        )
        down_input.deallocate(True)

        next_states = ttnn.permute(down, (0, 2, 1, 3))
        next_states = ttnn.reshape(next_states, (1, k, config.hidden_size))
        down_bias = ttnn.embedding(ids_bf16_rm, bias_rm["down"], layout=ttnn.TILE_LAYOUT)
        next_states = ttnn.add(next_states, down_bias, output_tensor=next_states)
        down_bias.deallocate(True)
    finally:
        ids_bf16_rm.deallocate(True)
        prefetch.clear_indices_state(mesh_device, topk_expert_indices)

    rw = ttnn.permute(routing_weights, (1, 0))
    rw = ttnn.reshape(rw, (1, k, 1))
    next_states = ttnn.mul(next_states, rw, output_tensor=next_states)
    routing_weights.deallocate(True)

    # Reduce across the k active experts -> [1, H] -> [1, 1, 1, H]
    next_states = ttnn.sum(next_states, dim=1)
    next_states = ttnn.unsqueeze_to_4D(next_states)
    if tp > 1:
        next_states = apply_tensor_parallel_allreduce(
            next_states,
            mesh_config,
            mesh_device,
            1,
            ccl_manager,
        )
    return ttnn.reshape(
        next_states,
        (1, 1, 1, config.hidden_size),
        (1, 1, 32, config.hidden_size),
    )


def decode_forward(
    hidden_states,
    routing_weights,
    weights: ExpertWeights,
    config: ExpertConfig,
    mesh_config,
    mesh_device,
    ccl_manager,
    program_config: ProgramConfig,
    topk_expert_indices=None,
    dummy_sparsity=None,
    id_lut_rm=None,
    bias_rm: dict | None = None,
):
    """
    Decode forward pass - optimized for single token (seq_len=1).

    Args:
        hidden_states: Input tensor [batch, 1, hidden_size]
        routing_weights: Router output [batch, num_experts] (or compact [1, k] in indexed decode)
        weights: Expert weights
        config: Expert configuration
        mesh_config: Mesh parallelization config
        mesh_device: TTNN mesh device
        ccl_manager: Communication manager
        program_config: Model-specific program configs
        topk_expert_indices: Optional compact UINT16 expert id list [1, k] from ttnn.topk
        dummy_sparsity: Optional pre-allocated [1, 1, 1, E] ROW_MAJOR dummy mask for indexed mode
        id_lut_rm: Optional pre-allocated [1, E] ROW_MAJOR BFLOAT16 expert-id LUT for indexed mode
        bias_rm: Optional dict of ROW_MAJOR [1, 1, E, width] bias tables for indexed mode

    Returns:
        Expert output [1, batch, 1, hidden_size]
    """
    activation_dtype = ttnn.bfloat8_b
    _, seq_len, batch_size, hidden_size = hidden_states.shape

    if seq_len != 1:
        raise ValueError(f"Decode mode requires seq_len=1, got {seq_len}")
    if batch_size < 1 or batch_size > ttnn.TILE_SIZE:
        raise NotImplementedError(f"Low-latency decode supports batch_size in [1, 32], got {batch_size}")

    # Get parallelization config
    mode_config = mesh_config.get_config(Mode.DECODE)
    ep, tp = mode_config.ep, mode_config.tp
    if batch_size > 1 and ep > 1:
        raise NotImplementedError(f"Low-latency decode with batch_size={batch_size} requires ep=1, got ep={ep}")

    if (
        batch_size == 1
        and ep == 1
        and topk_expert_indices is not None
        and dummy_sparsity is not None
        and id_lut_rm is not None
        and bias_rm is not None
        and int(routing_weights.shape[-1]) == config.num_experts_per_tok
    ):
        return _decode_forward_indexed(
            hidden_states=hidden_states,
            routing_weights=routing_weights,
            topk_expert_indices=topk_expert_indices,
            dummy_sparsity=dummy_sparsity,
            id_lut_rm=id_lut_rm,
            bias_rm=bias_rm,
            weights=weights,
            config=config,
            mesh_config=mesh_config,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            program_config=program_config,
            tp=tp,
            activation_dtype=activation_dtype,
        )

    output_tile = ttnn.Tile([32, 32])
    gate_up_memory_config = gate_up_output_memory_config(
        config.num_experts, weights.intermediate_size_per_device, mesh_device, dtype=activation_dtype
    )

    if batch_size > 1:
        # Multi-user decode (1 < B <= 32, e.g. B=4 on Saturn): all B users fit inside one 32-row tile.
        # Take the union of active experts across the B users so prefetch.sparse_matmul streams each
        # active expert weight once for all B users, then weight each user row by its own router scores.
        rw_4d = ttnn.unsqueeze_to_4D(routing_weights)  # [1, 1, B, E] TILE
        union_sum = ttnn.sum(rw_4d, dim=2, keepdim=True)  # [1, 1, 1, E] TILE
        sparsity = ttnn.to_layout(union_sum, ttnn.ROW_MAJOR_LAYOUT)  # [1, 1, 1, E] RM bf16
        union_sum.deallocate(True)

        gate = prefetch.sparse_matmul(
            hidden_states,
            weights.gate_proj,
            sparsity=sparsity,
            nnz=None,
            memory_config=gate_up_memory_config,
            output_tile=output_tile,
            program_config=program_config.get_decode_gate_up_config(
                batch_size, weights.gate_proj.shape[3], k=hidden_states.shape[-1]
            ),
            dtype=activation_dtype,
        )
        gate = ttnn.reshape(gate, (1, config.num_experts, batch_size, weights.intermediate_size_per_device))
        gate_bias_t = ttnn.transpose(weights.gate_proj_bias, 1, 0)
        gate = ttnn.add(gate, gate_bias_t, output_tensor=gate)

        up = prefetch.sparse_matmul(
            hidden_states,
            weights.up_proj,
            sparsity=sparsity,
            nnz=None,
            memory_config=gate_up_memory_config,
            output_tile=output_tile,
            program_config=program_config.get_decode_gate_up_config(
                batch_size, weights.up_proj.shape[3], k=hidden_states.shape[-1]
            ),
            dtype=activation_dtype,
        )
        hidden_states.deallocate(True)
        up = ttnn.reshape(up, (1, config.num_experts, batch_size, weights.intermediate_size_per_device))
        up_bias_t = ttnn.transpose(weights.up_proj_bias, 1, 0)
        up = ttnn.add(up, up_bias_t, output_tensor=up)

        down_input = apply_swiglu(gate, up, config)
        down = prefetch.sparse_matmul(
            down_input,
            weights.down_proj,
            sparsity=sparsity,
            nnz=None,
            memory_config=down_output_memory_config(down_input, weights.down_proj.shape[-1], mesh_device),
            output_tile=output_tile,
            is_input_a_sparse=True,
            program_config=program_config.get_decode_down_config(
                batch_size, weights.down_proj.shape[-1], k=down_input.shape[-1]
            ),
            dtype=activation_dtype,
        )
        down_input.deallocate(True)
        sparsity.deallocate(True)

        next_states = ttnn.reshape(down, (1, config.num_experts, batch_size, config.hidden_size))
        down_bias_t = ttnn.transpose(weights.down_proj_bias, 1, 0)
        next_states = ttnn.add(next_states, down_bias_t, output_tensor=next_states)

        rw_t = ttnn.permute(routing_weights, (1, 0))  # [E, B]
        rw_t = ttnn.reshape(rw_t, (1, config.num_experts, batch_size, 1))
        next_states = ttnn.mul(next_states, rw_t, output_tensor=next_states)
        routing_weights.deallocate(True)

        # Reduce across experts while preserving logical [1, 1, B, H] shape.
        next_states = ttnn.sum(next_states, dim=1, keepdim=True)
        if tp > 1:
            next_states = apply_tensor_parallel_allreduce(
                next_states,
                mesh_config,
                mesh_device,
                seq_len,
                ccl_manager,
            )
        return next_states

    # Prepare inputs for sparse matmul (batch_size == 1)
    sparsity = ttnn.to_layout(ttnn.unsqueeze_to_4D(routing_weights), ttnn.ROW_MAJOR_LAYOUT)

    # EP-specific routing remap for sparsity
    if ep > 1:
        sparsity = ttnn.moe_routing_remap(
            ttnn.reshape(sparsity, (1, sparsity.shape[-1])),
            config.num_experts_per_tok,
            ep,
            mesh_config.ep_axis,
        )
        routing_weights = ttnn.tilize_with_zero_padding(sparsity, use_multicore=True)

    num_experts_per_tok = config.num_experts_per_tok // ep

    # Gate projection
    gate = prefetch.sparse_matmul(
        hidden_states,
        weights.gate_proj,
        sparsity=sparsity,
        # nnz intentionally omitted (None -> inferred at runtime). Passing a static
        # nnz makes the sparse_matmul in0-mcast receivers loop a fixed count while the
        # sender only mcasts for the *actual* non-zero `sparsity` entries. The decode
        # routing weights (softmax over top-k, scattered) frequently have <k non-zeros
        # on Blackhole (small weights flush to 0), so a static nnz != actual count and
        # the receivers deadlock in noc_semaphore_wait. Inferring the count is robust.
        # See tenstorrent/tt-metal#45943 (op deadlock) / #45052 (gpt-oss hang).
        nnz=None,
        memory_config=gate_up_memory_config,
        output_tile=output_tile,
        program_config=program_config.get_decode_gate_up_config(
            hidden_states.shape[2], weights.gate_proj.shape[3], k=hidden_states.shape[-1]
        ),
        dtype=activation_dtype,
    )
    # Note: reshape/transpose operations return views - do not deallocate originals
    gate = ttnn.reshape(gate, (batch_size, config.num_experts, 1, weights.intermediate_size_per_device))
    gate = ttnn.transpose(gate, 1, 2)
    gate = ttnn.reshape(gate, (batch_size, config.num_experts, weights.intermediate_size_per_device))
    gate = ttnn.add(gate, weights.gate_proj_bias, output_tensor=gate)

    # Up projection
    up = prefetch.sparse_matmul(
        hidden_states,
        weights.up_proj,
        sparsity=sparsity,
        # nnz intentionally omitted (None -> inferred at runtime). Passing a static
        # nnz makes the sparse_matmul in0-mcast receivers loop a fixed count while the
        # sender only mcasts for the *actual* non-zero `sparsity` entries. The decode
        # routing weights (softmax over top-k, scattered) frequently have <k non-zeros
        # on Blackhole (small weights flush to 0), so a static nnz != actual count and
        # the receivers deadlock in noc_semaphore_wait. Inferring the count is robust.
        # See tenstorrent/tt-metal#45943 (op deadlock) / #45052 (gpt-oss hang).
        nnz=None,
        memory_config=gate_up_memory_config,
        output_tile=output_tile,
        program_config=program_config.get_decode_gate_up_config(
            hidden_states.shape[2], weights.up_proj.shape[3], k=hidden_states.shape[-1]
        ),
        dtype=activation_dtype,
    )
    hidden_states.deallocate(True)
    # Note: reshape/transpose operations return views - do not deallocate originals
    up = ttnn.reshape(up, (batch_size, config.num_experts, 1, weights.intermediate_size_per_device))
    up = ttnn.transpose(up, 1, 2)
    up = ttnn.reshape(up, (batch_size, config.num_experts, weights.intermediate_size_per_device))
    up = ttnn.add(up, weights.up_proj_bias, output_tensor=up)

    # Apply SwiGLU activation (consumes gate and up internally)
    down_input = apply_swiglu(gate, up, config)
    # Note: transpose/reshape operations return views - do not deallocate originals
    down_input = ttnn.transpose(down_input, 1, 0)
    down_input = ttnn.reshape(down_input, (1, config.num_experts, seq_len, weights.intermediate_size_per_device))
    # Down projection
    down = prefetch.sparse_matmul(
        down_input,
        weights.down_proj,
        sparsity=sparsity,
        # nnz intentionally omitted (None -> inferred at runtime). Passing a static
        # nnz makes the sparse_matmul in0-mcast receivers loop a fixed count while the
        # sender only mcasts for the *actual* non-zero `sparsity` entries. The decode
        # routing weights (softmax over top-k, scattered) frequently have <k non-zeros
        # on Blackhole (small weights flush to 0), so a static nnz != actual count and
        # the receivers deadlock in noc_semaphore_wait. Inferring the count is robust.
        # See tenstorrent/tt-metal#45943 (op deadlock) / #45052 (gpt-oss hang).
        nnz=None,
        memory_config=down_output_memory_config(down_input, weights.down_proj.shape[-1], mesh_device),
        output_tile=output_tile,
        is_input_a_sparse=True,
        program_config=program_config.get_decode_down_config(
            down_input.shape[2], weights.down_proj.shape[-1], k=down_input.shape[-1]
        ),
        dtype=activation_dtype,
    )

    down_input.deallocate(True)
    sparsity.deallocate(True)
    # Apply bias and routing weights
    # Note: permute/reshape operations return views - do not deallocate originals
    next_states = ttnn.permute(down, (0, 2, 1, 3))
    next_states = ttnn.reshape(next_states, (batch_size, config.num_experts, config.hidden_size))
    next_states = ttnn.add(next_states, weights.down_proj_bias, output_tensor=next_states)
    routing_weights = ttnn.permute(routing_weights, (1, 0))
    routing_weights = ttnn.reshape(routing_weights, (batch_size, config.num_experts, 1))

    next_states = ttnn.mul(next_states, routing_weights, output_tensor=next_states)
    routing_weights.deallocate(True)

    # Reduce across experts
    next_states = ttnn.sum(next_states, dim=1)
    # Note: unsqueeze_to_4D typically returns a view, so we don't deallocate the sum result
    next_states = ttnn.unsqueeze_to_4D(next_states)

    # Expert parallel communication
    if ep > 1:
        next_states = apply_expert_parallel_allreduce(next_states, mesh_config, ccl_manager)

    # Note: unsqueeze_to_4D typically returns a view
    next_states = ttnn.unsqueeze_to_4D(next_states)

    # Tensor parallel communication
    if tp > 1:
        # Note: apply_tensor_parallel_allreduce already handles deallocating the input tensor
        next_states = apply_tensor_parallel_allreduce(
            next_states,
            mesh_config,
            mesh_device,
            seq_len,
            ccl_manager,
        )

    # Final reshape
    # Note: reshape typically returns a view, so we don't deallocate the original
    next_states = ttnn.reshape(
        next_states,
        (1, batch_size, seq_len, config.hidden_size),
        (1, batch_size, max(32, seq_len), config.hidden_size),
    )

    return next_states
