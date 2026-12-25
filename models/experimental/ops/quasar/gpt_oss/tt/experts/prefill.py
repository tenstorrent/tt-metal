# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill forward pass for experts (seq_len>1)."""

import os

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.config import Mode

from models.experimental.ops.quasar.gpt_oss.tt import prefetch

from .config import ExpertConfig, ProgramConfig
from .operations import (
    apply_expert_parallel_allreduce,
    apply_routing_weights,
    apply_sequence_parallel_allgather,
    apply_tensor_parallel_allreduce,
    reduce_experts,
)
from .weights import ExpertWeights

ROUTED_PREFILL_ENV = "GPT_OSS_ROUTED_PREFILL"
EXPERT_PREFILL_CHUNK_ENV = "GPT_OSS_EXPERT_PREFILL_CHUNK_SIZE"
EXPERT_DOWN_SPLIT_ENV = "GPT_OSS_EXPERT_DOWN_SPLIT_SIZE"
_QUASAR_DEFAULT_EXPERT_CHUNK_SIZE = 1024
_SATURN_PREFILL_INTERMEDIATE_BUDGET_BYTES = 37 * (1 << 20)


def _tiles(rows: int, cols: int, tile: int = 32) -> int:
    return (-(-rows // tile)) * (-(-cols // tile))


def _activation_tile_bytes(dtype, quasar: bool | None = None) -> int:
    """Return 32x32 tile size in bytes for MoE prefill activation buffers."""
    on_quasar = is_quasar() if quasar is None else quasar
    if on_quasar:
        # On Quasar, block-float activation requests map to bfloat16 (see quasar_dtype.py).
        if dtype in (None, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b):
            return 2048
        if dtype == getattr(ttnn, "mxfp8_e4m3", None) or dtype == getattr(ttnn, "mxfp8_e5m2", None):
            return 1056
        if dtype == getattr(ttnn, "mxfp4", None):
            return 544
    if dtype == ttnn.bfloat8_b:
        return 1088
    if dtype == ttnn.bfloat4_b:
        return 576
    return 2048


def routed_prefill_enabled(quasar: bool | None = None) -> bool:
    """Whether prefill builds dynamic per-32-token-group sparsity masks from router weights.

    Defaults to enabled on Quasar (skips unrouted experts in sparse_matmul for both 20B and 120B
    when ep == 1); set ``GPT_OSS_ROUTED_PREFILL=0`` to force the dense all-ones mask.
    """
    raw = os.getenv(ROUTED_PREFILL_ENV, "").strip().lower()
    if raw:
        return raw in {"1", "true", "yes"}
    return is_quasar() if quasar is None else quasar


def resolve_expert_prefill_chunk_size(
    program_config: ProgramConfig,
    quasar: bool | None = None,
    *,
    prefill_chunk_tokens: int | None = None,
    num_experts: int | None = None,
    intermediate_per_device: int | None = None,
    hidden_size: int | None = None,
    activation_tile_bytes: int | None = None,
    budget_bytes: int = _SATURN_PREFILL_INTERMEDIATE_BUDGET_BYTES,
) -> int:
    """Resolve the MoE prefill sub-chunk size (positive multiple of 32).

    On Quasar, when layer dimensions and tile bytes are supplied, caps the default to the largest
    multiple of 32 (at least 32) whose retained outer chunk buffers + simultaneous gate/SwiGLU
    intermediates and minimum-split down-projection intermediates stay within ``budget_bytes``
    (Saturn's 37 MiB L1+L3 cap).
    """
    raw = os.getenv(EXPERT_PREFILL_CHUNK_ENV, "").strip()
    if raw:
        chunk = int(raw)
        if chunk <= 0 or chunk % 32 != 0:
            raise ValueError(f"{EXPERT_PREFILL_CHUNK_ENV} must be a positive multiple of 32, got {chunk}")
        return chunk
    on_quasar = is_quasar() if quasar is None else quasar
    if not on_quasar:
        return program_config.sequence_chunk_size

    max_chunk = min(program_config.sequence_chunk_size, _QUASAR_DEFAULT_EXPERT_CHUNK_SIZE)
    outer_tokens = prefill_chunk_tokens if prefill_chunk_tokens is not None else max_chunk
    if (
        num_experts is not None
        and intermediate_per_device is not None
        and hidden_size is not None
        and activation_tile_bytes is not None
    ):
        for candidate in range(min(max_chunk, outer_tokens), 0, -32):
            est = estimate_prefill_peak_intermediate_bytes(
                prefill_chunk_tokens=outer_tokens,
                expert_chunk_tokens=candidate,
                down_split_tokens=32,
                num_experts=num_experts,
                intermediate_per_device=intermediate_per_device,
                hidden_size=hidden_size,
                local_qkv_dim=0,
                activation_tile_bytes=activation_tile_bytes,
            )
            if max(est["moe_gate_up_bytes"], est["moe_down_bytes"]) <= budget_bytes:
                return candidate
        return 32
    return max_chunk


def resolve_expert_down_split_size(
    program_config: ProgramConfig,
    seq_len: int,
    *,
    quasar: bool | None = None,
    prefill_chunk_tokens: int | None = None,
    num_experts: int | None = None,
    intermediate_per_device: int | None = None,
    hidden_size: int | None = None,
    activation_tile_bytes: int | None = None,
    budget_bytes: int = _SATURN_PREFILL_INTERMEDIATE_BUDGET_BYTES,
) -> int:
    """Resolve the MoE prefill down-projection split size (positive multiple of 32).

    On Quasar, when layer dimensions and tile bytes are supplied, caps the default to the largest
    multiple of 32 (at least 32) whose retained outer chunk buffers + live down-input splits +
    active down output stay within ``budget_bytes``.
    """
    raw = os.getenv(EXPERT_DOWN_SPLIT_ENV, "").strip()
    if raw:
        split = int(raw)
        if split <= 0 or split % 32 != 0:
            raise ValueError(f"{EXPERT_DOWN_SPLIT_ENV} must be a positive multiple of 32, got {split}")
        return split
    default_split = program_config.get_down_split_size(seq_len)
    on_quasar = is_quasar() if quasar is None else quasar
    if (
        on_quasar
        and num_experts is not None
        and intermediate_per_device is not None
        and hidden_size is not None
        and activation_tile_bytes is not None
    ):
        outer_tokens = prefill_chunk_tokens if prefill_chunk_tokens is not None else seq_len
        max_split = min(default_split, seq_len)
        max_split = max(32, (max_split // 32) * 32)
        for candidate in range(max_split, 0, -32):
            est = estimate_prefill_peak_intermediate_bytes(
                prefill_chunk_tokens=outer_tokens,
                expert_chunk_tokens=seq_len,
                down_split_tokens=candidate,
                num_experts=num_experts,
                intermediate_per_device=intermediate_per_device,
                hidden_size=hidden_size,
                local_qkv_dim=0,
                activation_tile_bytes=activation_tile_bytes,
            )
            if est["moe_down_bytes"] <= budget_bytes:
                return candidate
        return 32
    return default_split


def estimate_prefill_peak_intermediate_bytes(
    *,
    prefill_chunk_tokens: int,
    expert_chunk_tokens: int,
    down_split_tokens: int,
    num_experts: int,
    intermediate_per_device: int,
    hidden_size: int,
    local_qkv_dim: int,
    activation_tile_bytes: int,
) -> dict[str, int]:
    """Estimate peak prefill intermediate tensor bytes for attention and MoE stages.

    Accounts for simultaneously live buffers across ``DecoderLayer`` + ``prefill_forward`` +
    ``_process_prefill_chunk``:
    - Attention: layer residual + ``hidden_states`` + ``xqkv`` + split ``(q, k, v)`` before K/V fill.
    - Retained outer MoE buffers: layer residual (``[prefill_chunk, H]``) + unprocessed
      ``hidden_states_chunks`` and accumulated ``next_states_acc`` (sum is constant
      ``[prefill_chunk, H]`` across iterations) + ``routing_weights`` (``[prefill_chunk, E]``).
    - MoE gate/SwiGLU: retained outer buffers + ``gate``, ``gate_alpha``, and ``gate_sigmoid``
      coexisting during SwiGLU part 1 (3 expanded ``[E, chunk, I]`` buffers; strictly >= ``glu + up``
      and >= ``down_input + down_input_list`` split overlap).
    - MoE down: retained outer buffers + all ``down_input_list`` splits (``[E, chunk, I]``) +
      active ``down`` output (``[E, eff_split, H]``) + ``next_states_reduced_acc`` when multiple
      down splits are concatenated.
    """
    outer_tokens = max(prefill_chunk_tokens, expert_chunk_tokens)

    # Attention peak: layer residual + input hidden_states + xqkv + split (q, k, v) before K/V fill.
    attn_bytes = (
        2 * _tiles(outer_tokens, hidden_size) + 2 * _tiles(outer_tokens, local_qkv_dim)
    ) * activation_tile_bytes

    # Outer buffers live throughout _process_prefill_chunk:
    # residual ([outer, H]) + unprocessed hidden_states_chunks + next_states_acc ([outer, H])
    # + routing_weights_chunks ([outer, E]).
    retained_outer_tiles = 2 * _tiles(outer_tokens, hidden_size) + _tiles(outer_tokens, num_experts)

    # MoE gate+SwiGLU peak: retained outer buffers + gate + gate_alpha + gate_sigmoid live together.
    moe_gate_up_bytes = (
        retained_outer_tiles + 3 * num_experts * _tiles(expert_chunk_tokens, intermediate_per_device)
    ) * activation_tile_bytes

    # MoE down peak (two sub-stages, both after hidden_states_4D of the current chunk is freed):
    # 1. During down sparse_matmul: remaining outer buffers + all down_input_list splits +
    #    active down output (+ reduced accumulator when expert_chunk_tokens > eff_split).
    #    Routing weights remain compact [seq_len, E] (already counted in retained_outer_tiles).
    # 2. During apply_routing_weights (after down_input_split is freed): remaining down_input_list
    #    splits + active down output + padded [1, E, eff_split, 1] -> [1, E, ceil32(eff_split), 32]
    #    routing buffer.
    eff_split = min(expert_chunk_tokens, down_split_tokens)
    down_retained_outer_tiles = retained_outer_tiles - _tiles(expert_chunk_tokens, hidden_size)
    down_acc_tiles = _tiles(expert_chunk_tokens, hidden_size) if expert_chunk_tokens > eff_split else 0
    down_matmul_tiles = (
        down_retained_outer_tiles
        + down_acc_tiles
        + num_experts * (_tiles(expert_chunk_tokens, intermediate_per_device) + _tiles(eff_split, hidden_size))
    )
    remaining_down_input_tokens = max(0, expert_chunk_tokens - eff_split)
    padded_routing_split_tiles = num_experts * _tiles(eff_split, 1)
    down_routing_tiles = (
        down_retained_outer_tiles
        + down_acc_tiles
        + padded_routing_split_tiles
        + num_experts * (_tiles(remaining_down_input_tokens, intermediate_per_device) + _tiles(eff_split, hidden_size))
    )
    moe_down_bytes = max(down_matmul_tiles, down_routing_tiles) * activation_tile_bytes

    return {
        "attention_bytes": attn_bytes,
        "moe_gate_up_bytes": moe_gate_up_bytes,
        "moe_down_bytes": moe_down_bytes,
        "peak_bytes": max(attn_bytes, moe_gate_up_bytes, moe_down_bytes),
    }


def _build_group_sparsity(routing_weights, group_size: int, num_experts: int):
    """Build per-32-token-group active-expert mask [1, 1, group_size, num_experts] (ROW_MAJOR bf16).

    ``routing_weights`` holds non-negative softmax weights (0 for unrouted experts), so summing across
    each 32-token tile group is strictly positive iff at least one token in the group routed to that expert.
    """
    rw_4d = ttnn.reshape(routing_weights, (1, group_size, 32, num_experts))
    group_sum = ttnn.sum(rw_4d, dim=2, keepdim=True)  # [1, group_size, 1, num_experts] TILE_LAYOUT
    group_mask_rm = ttnn.to_layout(group_sum, ttnn.ROW_MAJOR_LAYOUT)
    group_mask_rm = ttnn.reshape(group_mask_rm, (1, 1, group_size, num_experts))
    return group_sum, group_mask_rm


def _build_down_split_sparsity(group_sum, g_start: int, g_end: int, num_experts: int):
    """Build [1, 1, 1, num_experts] ROW_MAJOR bf16 active-expert mask for one down-projection split."""
    split_groups = ttnn.slice(group_sum, (0, g_start, 0, 0), (1, g_end, 1, num_experts))
    if g_end - g_start > 1:
        # ttnn.sum reduces dim 1 with fast_reduce_nc and trims its padded H back to the logical
        # [1, 1, 1, num_experts]; fast_reduce_nc alone returns [1, 1, 32, num_experts].
        down_sum = ttnn.sum(split_groups, dim=1, keepdim=True)
        split_groups.deallocate(True)
    else:
        down_sum = split_groups
    down_mask_rm = ttnn.to_layout(down_sum, ttnn.ROW_MAJOR_LAYOUT)
    down_sum.deallocate(True)
    return ttnn.reshape(down_mask_rm, (1, 1, 1, num_experts))


def _reshard_for_sequence_parallel(hidden_states, routing_weights, mesh_config, ccl_manager):
    """
    Convert replicated prefill inputs to SP row-sharded tensors using device-side CCL.

    This avoids host reads (`to_torch/get_device_tensors`) so it is trace-capture safe.
    The input tensors are replicated across rows, so reduce-scatter sums identical values.
    We rescale by 1/sp to recover the original values after sharding.
    """
    sp = mesh_config.get_config(Mode.PREFILL).sp
    if sp <= 1:
        return hidden_states, routing_weights

    cluster_axis = mesh_config.sp_axis
    scale = 1.0 / sp

    hidden_states_sharded = ttnn.reduce_scatter(
        hidden_states,
        dim=2,  # sequence dimension for hidden states: [1, B, S, H]
        cluster_axis=cluster_axis,
        memory_config=hidden_states.memory_config(),
        topology=ccl_manager.topology,
        num_links=ccl_manager.num_links,
    )
    routing_weights_sharded = ttnn.reduce_scatter(
        routing_weights,
        dim=0,  # sequence dimension for routing weights: [S, E]
        cluster_axis=cluster_axis,
        memory_config=routing_weights.memory_config(),
        topology=ccl_manager.topology,
        num_links=ccl_manager.num_links,
    )

    hidden_states_sharded = ttnn.mul(hidden_states_sharded, scale, output_tensor=hidden_states_sharded)
    routing_weights_sharded = ttnn.mul(routing_weights_sharded, scale, output_tensor=routing_weights_sharded)

    # Inputs are replaced by sharded outputs; release replicated tensors early.
    hidden_states.deallocate(True)
    routing_weights.deallocate(True)

    return hidden_states_sharded, routing_weights_sharded


def _process_prefill_chunk(
    hidden_states,
    routing_weights,
    weights: ExpertWeights,
    config: ExpertConfig,
    prefill_sparsity,
    program_config: ProgramConfig,
    ep,
    tp,
    prefill_chunk_tokens: int | None = None,
):
    """Process a single chunk of the sequence in prefill mode."""
    _, batch_size, seq_len, hidden_size = hidden_states.shape
    activation_dtype = ttnn.bfloat8_b
    TILE_SIZE = 32

    # Reshape for prefill (group tokens into tiles)
    # Note: unsqueeze_to_4D/reshape operations return views - do not deallocate originals
    hidden_states_4D = ttnn.unsqueeze_to_4D(hidden_states)
    hidden_states_4D = ttnn.reshape(hidden_states_4D, (1, seq_len // TILE_SIZE, TILE_SIZE, config.hidden_size))
    group_size = seq_len // TILE_SIZE

    # Prepare sparsity: when dynamic routed prefill is active (ep == 1), build a per-32-token-group
    # active-expert mask from routing_weights and let sparse_matmul infer nnz at runtime so unrouted
    # experts are skipped. Otherwise use the static all-local-experts mask.
    use_routed = routed_prefill_enabled() and ep == 1
    group_sum = None
    if use_routed:
        group_sum, sparsity_layout = _build_group_sparsity(routing_weights, group_size, config.num_experts)
        gate_up_nnz = None
    else:
        # Note: prefill_sparsity is cached and reused, don't deallocate it
        # The repeated mask also lives in L1, for the reason given in Experts._create_prefill_sparsity. It holds one row
        # of num_experts bfloat16 values per 32 tokens of this chunk (at most sequence_chunk_size tokens: 8 KiB at 4k).
        sparsity_layout = ttnn.repeat(prefill_sparsity, (1, 1, group_size, 1), memory_config=ttnn.L1_MEMORY_CONFIG)
        gate_up_nnz = (config.num_experts // ep) * group_size

    output_tile = ttnn.Tile([32, 32])
    # Gate projection
    gate = prefetch.sparse_matmul(
        hidden_states_4D,
        weights.gate_proj,
        sparsity=sparsity_layout,
        nnz=gate_up_nnz,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        program_config=program_config.get_prefill_gate_up_config(
            hidden_states_4D.shape[2], weights.gate_proj.shape[3], k=hidden_states_4D.shape[-1]
        ),
        dtype=activation_dtype,
    )
    # Note: transpose/reshape operations return views - do not deallocate originals
    gate = ttnn.transpose(gate, 1, 3)
    gate = ttnn.reshape(gate, (batch_size, config.num_experts, seq_len, weights.intermediate_size_per_device))
    bias_transposed = ttnn.transpose(weights.gate_proj_bias, 1, 0)
    gate = ttnn.add(gate, bias_transposed, output_tensor=gate)

    # # Do partial swiglu before up projection to save memory (fused gate projection + swiglu gate activation)
    # Part 1
    gate = ttnn.clamp(gate, min=None, max=config.swiglu_limit, output_tensor=gate)
    gate_alpha = ttnn.mul(gate, config.alpha)
    gate_sigmoid = ttnn.sigmoid(gate_alpha)
    gate_alpha.deallocate(True)
    glu = ttnn.mul(gate, gate_sigmoid, output_tensor=gate)

    gate_sigmoid.deallocate(True)

    # Up projection
    up = prefetch.sparse_matmul(
        hidden_states_4D,
        weights.up_proj,
        sparsity=sparsity_layout,
        nnz=gate_up_nnz,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        program_config=program_config.get_prefill_gate_up_config(
            hidden_states_4D.shape[2], weights.up_proj.shape[3], k=hidden_states_4D.shape[-1]
        ),
        dtype=activation_dtype,
    )
    hidden_states_4D.deallocate(True)
    if use_routed:
        sparsity_layout.deallocate(True)
    # When not routed, sparsity_layout is created from repeat(prefill_sparsity), and prefill_sparsity
    # is reused later. Don't deallocate as repeat may return a view/alias.

    # Note: transpose/reshape operations return views - do not deallocate originals
    up = ttnn.transpose(up, 1, 3)
    up = ttnn.reshape(up, (batch_size, config.num_experts, seq_len, weights.intermediate_size_per_device))
    bias_transposed = ttnn.transpose(weights.up_proj_bias, 1, 0)
    up = ttnn.add(up, bias_transposed, output_tensor=up)

    # Apply SwiGLU (consumes gate and up internally)

    # partial swiglu part 2
    up = ttnn.clamp(up, min=-config.swiglu_limit, max=config.swiglu_limit, output_tensor=up)
    up = ttnn.add(up, 1, output_tensor=up)
    down_input = ttnn.mul(up, glu, output_tensor=up)
    glu.deallocate(True)

    # Disabled regular swiglu to save memory by deallocating gate early.
    # down_input = apply_swiglu(gate, up, config)

    # Note: reshape returns a view - do not deallocate original
    down_input = ttnn.reshape(down_input, (1, config.num_experts, seq_len, weights.intermediate_size_per_device))

    # Update routing weights and sparsity for down projection (keep compact [seq_len, E] until
    # after down_input_split is freed so the tile-padded [1, E, split, 32] routing tensor never
    # coexists with down_input_split + down output).
    num_experts_per_tok = config.num_experts // ep
    prefill_sparsity_reshaped = ttnn.reshape(prefill_sparsity, (1, config.num_experts))
    routing_weights = ttnn.mul(
        routing_weights,
        prefill_sparsity_reshaped,
        output_tensor=routing_weights,
    )

    # Process down projection in splits if needed
    split_size = resolve_expert_down_split_size(
        program_config,
        seq_len,
        prefill_chunk_tokens=prefill_chunk_tokens if prefill_chunk_tokens is not None else seq_len,
        num_experts=config.num_experts,
        intermediate_per_device=weights.intermediate_size_per_device,
        hidden_size=config.hidden_size,
        activation_tile_bytes=_activation_tile_bytes(activation_dtype),
    )
    if seq_len > split_size:
        down_input_list = ttnn.split(down_input, split_size, dim=2)
        down_input.deallocate(True)
        routing_weights_list = ttnn.split(routing_weights, split_size, dim=0)
        routing_weights.deallocate(True)
    else:
        down_input_list = [down_input]
        routing_weights_list = [routing_weights]

    # Process each split and stream-concatenate to avoid holding all split outputs.
    next_states_reduced_acc = None
    group_offset = 0
    for i, down_input_split in enumerate(down_input_list):
        split_seq_len = down_input_split.shape[2]
        split_groups = split_seq_len // TILE_SIZE
        if use_routed:
            down_sparsity = _build_down_split_sparsity(
                group_sum, group_offset, group_offset + split_groups, config.num_experts
            )
            down_nnz = None
        else:
            down_sparsity = prefill_sparsity
            down_nnz = num_experts_per_tok
        group_offset += split_groups

        down = prefetch.sparse_matmul(
            down_input_split,
            weights.down_proj,
            sparsity=down_sparsity,
            nnz=down_nnz,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=output_tile,
            is_input_a_sparse=True,
            program_config=program_config.get_prefill_down_config(
                down_input_split.shape[2], weights.down_proj.shape[-1], k=down_input_split.shape[-1]
            ),
            dtype=activation_dtype,
        )
        down_input_split.deallocate(True)
        if use_routed:
            down_sparsity.deallocate(True)

        # Apply bias and routing weights (expand [split_seq_len, E] -> [1, E, split_seq_len, 1] only now)
        # Note: reshape returns a view - do not deallocate original
        next_states = ttnn.reshape(down, (batch_size, config.num_experts, split_seq_len, config.hidden_size))
        bias_transposed = ttnn.transpose(weights.down_proj_bias, 1, 0)
        next_states = ttnn.add(next_states, bias_transposed, output_tensor=next_states)
        rw_split = ttnn.permute(routing_weights_list[i], (1, 0))
        routing_weights_list[i].deallocate(True)
        rw_split = ttnn.reshape(rw_split, (batch_size, config.num_experts, split_seq_len, 1))
        next_states = apply_routing_weights(next_states, rw_split)
        rw_split.deallocate(True)

        # Reduce across experts
        next_states_reduced = reduce_experts(next_states)
        down.deallocate(True)
        if next_states_reduced_acc is None:
            next_states_reduced_acc = next_states_reduced
        else:
            # ToDo: Replace with slice_write.
            # Concat re-creates the output_tensor every iteration.
            next_states_concat = ttnn.concat([next_states_reduced_acc, next_states_reduced], dim=2)
            next_states_reduced_acc.deallocate(True)
            next_states_reduced.deallocate(True)
            next_states_reduced_acc = next_states_concat

    if group_sum is not None:
        group_sum.deallocate(True)

    return next_states_reduced_acc


def prefill_forward(
    hidden_states,
    routing_weights,
    weights: ExpertWeights,
    config: ExpertConfig,
    mesh_config,
    mesh_device,
    ccl_manager,
    program_config: ProgramConfig,
    prefill_sparsity,
):
    """
    Prefill forward pass - optimized for sequence processing (seq_len>1).

    Args:
        hidden_states: Input tensor [batch, seq_len, hidden_size]
        routing_weights: Router output [seq_len, num_experts]
        weights: Expert weights
        config: Expert configuration
        mesh_config: Mesh parallelization config
        mesh_device: TTNN mesh device
        ccl_manager: Communication manager
        program_config: Model-specific program configs
        prefill_sparsity: Cached prefill sparsity mask

    Returns:
        Expert output [1, batch, seq_len, hidden_size]
    """
    activation_dtype = ttnn.bfloat8_b
    batch_dim = 1
    seq_dim = 2
    batch_size = hidden_states.shape[batch_dim]
    seq_len_global = hidden_states.shape[seq_dim]

    if batch_size != 1:
        raise NotImplementedError(f"Currently only batch_size=1 supported, got {batch_size}")

    if seq_len_global <= 1:
        raise ValueError(
            f"Prefill mode requires seq_len>1, got {seq_len_global}. " f"Use decode mode for single tokens."
        )

    TILE_SIZE = 32
    if seq_len_global % TILE_SIZE != 0:
        raise ValueError(
            f"Prefill seq_len must be divisible by {TILE_SIZE} (TILE_SIZE), "
            f"got {seq_len_global}. Please pad your sequence."
        )

    # Get parallelization config
    mode_config = mesh_config.get_config(Mode.PREFILL)
    ep, sp, tp = mode_config.ep, mode_config.sp, mode_config.tp

    # Reshard for sequence parallelism if needed
    if sp > 1:
        hidden_states, routing_weights = _reshard_for_sequence_parallel(
            hidden_states, routing_weights, mesh_config, ccl_manager
        )

    # Chunk processing for very long sequences
    outer_seq_len = hidden_states.shape[seq_dim]
    chunk_size = resolve_expert_prefill_chunk_size(
        program_config,
        prefill_chunk_tokens=outer_seq_len,
        num_experts=config.num_experts,
        intermediate_per_device=weights.intermediate_size_per_device,
        hidden_size=config.hidden_size,
        activation_tile_bytes=_activation_tile_bytes(activation_dtype),
    )
    if outer_seq_len > chunk_size:
        hidden_states_chunks = ttnn.split(hidden_states, chunk_size, dim=seq_dim)
        hidden_states.deallocate(True)
        routing_weights_chunks = ttnn.split(routing_weights, chunk_size, dim=0)
        routing_weights.deallocate(True)
    else:
        hidden_states_chunks = [hidden_states]
        routing_weights_chunks = [routing_weights]

    # Process each chunk and stream-concatenate to reduce peak DRAM usage.
    next_states_acc = None
    for hidden_chunk, routing_chunk in zip(hidden_states_chunks, routing_weights_chunks):
        next_states = _process_prefill_chunk(
            hidden_chunk,
            routing_chunk,
            weights,
            config,
            prefill_sparsity,
            program_config,
            ep,
            tp,
            prefill_chunk_tokens=outer_seq_len,
        )
        if next_states_acc is None:
            next_states_acc = next_states
        else:
            next_states_concat = ttnn.concat([next_states_acc, next_states], dim=2)
            next_states_acc.deallocate(True)
            next_states.deallocate(True)
            next_states_acc = next_states_concat
        hidden_chunk.deallocate(True)
        routing_chunk.deallocate(True)
    next_states = next_states_acc

    # Expert parallel communication
    if ep > 1:
        next_states = apply_expert_parallel_allreduce(next_states, mesh_config, ccl_manager)

    # Tensor parallel communication
    if tp > 1:
        next_states = apply_tensor_parallel_allreduce(
            next_states,
            mesh_config,
            mesh_device,
            seq_len_global,
            ccl_manager,
        )

    # Sequence parallel all-gather
    if sp > 1:
        next_states = apply_sequence_parallel_allgather(next_states, mesh_config, ccl_manager)

    # Final reshape
    next_states = ttnn.reshape(
        next_states,
        (1, batch_size, seq_len_global, config.hidden_size),
        (1, batch_size, max(32, seq_len_global), config.hidden_size),
    )

    return next_states
