# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.segmentation.segformer.tt.common import (
    ATTENTION_BLOCK_SHARD_MIN_CHANNELS,
    Conv,
    activation_core_grid,
    activation_memory_config,
    rectangle_core_grid,
    row_and_column_tiles,
    sharded_output_memory_config,
    to_sharded,
)

# Each core of the scores matmul takes this many tile rows of the queries, against every key.
SCORES_ROW_TILES_PER_CORE = 8


def split_heads(tensor, num_heads, memory_config, transpose=False):
    """[batch, 1, tokens, heads * head_size] as [batch, heads, tokens, head_size], or with transpose as
    [batch, heads, head_size, tokens], interleaved in memory_config. tensor is deallocated.

    The channels are moved to the rows first, so that the reshape splits whole rows of tiles: every head
    stays tile aligned whatever the number of heads.
    """
    batch, _, tokens, channels = tensor.shape
    channels_first = ttnn.transpose(tensor, -2, -1, memory_config=memory_config)
    ttnn.deallocate(tensor)
    heads = ttnn.reshape(channels_first, (batch, num_heads, channels // num_heads, tokens))
    if transpose:
        return heads
    tokens_first = ttnn.transpose(heads, -2, -1, memory_config=memory_config)
    ttnn.deallocate(heads)
    return tokens_first


class TtSegformerEfficientSelfAttention:
    def __init__(self, hidden_size, num_attention_heads, parameters, sequence_reduction_ratio, *, dram_plan):
        self.hidden_size = hidden_size
        self.dram_plan = dram_plan
        self.num_attention_heads = num_attention_heads

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"The hidden size ({self.hidden_size}) is not a multiple of the number of attention "
                f"heads ({self.num_attention_heads})"
            )

        self.attention_head_size = int(self.hidden_size / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.sr_ratio = sequence_reduction_ratio
        if sequence_reduction_ratio > 1:
            self.sr = Conv(
                [sequence_reduction_ratio, sequence_reduction_ratio, 0, 0], parameters["sr"], dram_plan=dram_plan
            )

    def __call__(
        self,
        device,
        hidden_states: ttnn.Tensor,
        height: int,
        width: int,
        parameters,
        output_attentions=False,
    ):
        block = hidden_states.shape[-1] >= ATTENTION_BLOCK_SHARD_MIN_CHANNELS
        query_grid = activation_core_grid(device, hidden_states.shape, block)
        memory_config = activation_memory_config(self.dram_plan)

        hidden_states = ttnn.to_layout(hidden_states, ttnn.TILE_LAYOUT)
        hidden_states = to_sharded(hidden_states, query_grid, block, self.dram_plan, dtype=ttnn.bfloat16)
        query = ttnn.linear(
            hidden_states,
            parameters.query.weight,
            bias=parameters.query.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            core_grid=query_grid,
            dtype=ttnn.bfloat16,
        )

        # Split Heads
        if self.num_attention_heads == 1:
            query_layer = query
        else:
            query_layer = split_heads(query, self.num_attention_heads, memory_config)

        if self.sr_ratio > 1:
            batch_size, num_channels = hidden_states.shape[0], hidden_states.shape[-1]
            hidden_states = ttnn.reshape(hidden_states, (batch_size, height, width, num_channels))
            if block:
                hidden_states = ttnn.to_layout(hidden_states, ttnn.TILE_LAYOUT)

            hidden_states, __, __ = self.sr(device, hidden_states)
            hidden_states = ttnn.to_memory_config(hidden_states, memory_config=memory_config)

            hidden_states = ttnn.layer_norm(
                hidden_states,
                weight=parameters.layer_norm.weight,
                bias=parameters.layer_norm.bias,
                memory_config=memory_config,
                compute_kernel_config=ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4),
            )

        key_value_grid = activation_core_grid(device, hidden_states.shape, block)
        hidden_states = to_sharded(hidden_states, key_value_grid, block, self.dram_plan, dtype=ttnn.bfloat8_b)
        key = ttnn.linear(
            hidden_states,
            parameters.key.weight,
            bias=parameters.key.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            core_grid=key_value_grid,
            dtype=ttnn.bfloat8_b,
        )
        # The scores matmul takes the keys transposed and the values interleaved: splitting the heads does both.
        if self.num_attention_heads == 1:
            key_layer = ttnn.to_memory_config(key, memory_config, dtype=ttnn.bfloat8_b)
            key_layer = ttnn.permute(key_layer, (0, 1, 3, 2))
        else:
            key_layer = split_heads(key, self.num_attention_heads, memory_config, transpose=True)

        value = ttnn.linear(
            hidden_states,
            parameters.value.weight,
            bias=parameters.value.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            core_grid=key_value_grid,
            dtype=ttnn.bfloat8_b,
        )
        ttnn.deallocate(hidden_states)
        if self.num_attention_heads == 1:
            value_layer = ttnn.to_memory_config(value, memory_config, dtype=ttnn.bfloat8_b)
        else:
            value_layer = split_heads(value, self.num_attention_heads, memory_config)

        query_layer = ttnn.to_layout(query_layer, ttnn.TILE_LAYOUT)

        query_row_tiles, __ = row_and_column_tiles(query_layer.shape)
        scores_grid = rectangle_core_grid(device, query_row_tiles, query_row_tiles // SCORES_ROW_TILES_PER_CORE)
        query_layer = to_sharded(query_layer, scores_grid, False, self.dram_plan, dtype=ttnn.bfloat8_b)
        attention_scores = ttnn.matmul(
            query_layer,
            key_layer,
            memory_config=sharded_output_memory_config(False, self.dram_plan),
            dtype=ttnn.bfloat8_b,
        )

        ttnn.deallocate(query_layer)
        ttnn.deallocate(key_layer)

        scale_value = self.attention_head_size**-0.5
        attention_scores = ttnn.multiply(attention_scores, scale_value)
        # TODO: remove numeric_stable=False once accuracy issue is resolved
        # See issue: #29132
        attention_probs = ttnn.softmax(attention_scores, dim=-1, numeric_stable=False)
        ttnn.deallocate(attention_scores)
        attention_probs = ttnn.to_layout(attention_probs, ttnn.TILE_LAYOUT)

        attention_probs = to_sharded(attention_probs, scores_grid, False, self.dram_plan, dtype=ttnn.bfloat8_b)
        context_layer = ttnn.matmul(
            attention_probs,
            value_layer,
            memory_config=sharded_output_memory_config(False, self.dram_plan),
            dtype=ttnn.bfloat8_b,
        )
        if self.num_attention_heads == 1:
            ttnn.deallocate(value)
        ttnn.deallocate(value_layer)

        if not output_attentions:
            ttnn.deallocate(attention_probs)
        else:
            attention_probs = ttnn.to_memory_config(attention_probs, memory_config, dtype=ttnn.bfloat8_b)

        if self.num_attention_heads > 1:
            context_layer = ttnn.to_memory_config(context_layer, memory_config, dtype=ttnn.bfloat8_b)
            context_layer = ttnn.experimental.nlp_concat_heads(context_layer, memory_config=memory_config)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

        return outputs
