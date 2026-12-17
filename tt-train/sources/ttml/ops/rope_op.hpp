// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "autograd/tensor.hpp"

// Forward declaration to avoid heavy include in files that only need the pointer type
namespace ttnn::distributed {
class TensorToMesh;
}  // namespace ttnn::distributed

namespace ttml::ops {

struct RopeScalingParams {
    uint32_t original_context_length = 2048U;
    float scaling_factor = 1.0F;
    float high_freq_factor = 1.0F;
    float low_freq_factor = 1.0F;
};

struct RopeRows;
struct RopeRowsCache;

struct RotaryEmbeddingParams {
    ttnn::Tensor cos_cache{};
    ttnn::Tensor sin_cache{};
    ttnn::Tensor neg_cos_cache{};
    ttnn::Tensor neg_sin_cache{};
    // [sequence_length, head_dim] ROW_MAJOR copies of cos_cache / sin_cache, read by gather_rows.
    ttnn::Tensor cos_table{};
    ttnn::Tensor sin_table{};
    ttnn::Tensor trans_mat{};
    // Per-row cos/sin of the last rope_positions passed to rope; shared by copies of these params.
    std::shared_ptr<RopeRowsCache> rows_cache;

    uint32_t sequence_length = 0U;
    uint32_t head_dim = 0U;
    // Set by build_rope_params: channels [0, rotary_dim) of each head rotate, the rest pass through unchanged.
    uint32_t rotary_dim = 0U;
    float theta = 10000.0F;

    RopeScalingParams rope_scaling_params;
};

class RotaryEmbeddingPositions {
public:
    explicit RotaryEmbeddingPositions(autograd::TensorPtr ids);
    void update(autograd::TensorPtr ids);
    [[nodiscard]] const autograd::TensorPtr& get_ids() const;

private:
    friend const RopeRows& get_rope_rows(
        const RotaryEmbeddingParams& params, const RotaryEmbeddingPositions& rope_positions, uint32_t num_heads);

    static uint64_t s_version_counter;
    autograd::TensorPtr m_ids;
    uint64_t m_version = 0;
};

// The input's rows sit at positions token_position, token_position + 1, ...
// Throws if any of them is >= rope_params.sequence_length.
autograd::TensorPtr rope(
    const autograd::TensorPtr& input, const RotaryEmbeddingParams& rope_params, const uint32_t token_position);

// rope_positions: [B, S] UINT32 ROW_MAJOR, the absolute position of every query row.
// Every id must be < rope_params.sequence_length; this is not checked on device.
// cos/sin are reused until rope_positions gets a new version; call update() after changing the ids.
autograd::TensorPtr rope(
    const autograd::TensorPtr& input,
    const RotaryEmbeddingParams& rope_params,
    const RotaryEmbeddingPositions& rope_positions);

std::pair<ttnn::Tensor, ttnn::Tensor> gen_freqs(
    uint32_t head_dim,
    uint32_t sequence_length,
    float theta,
    const RopeScalingParams& rope_scaling_params,
    const ttnn::distributed::TensorToMesh* mesh_mapper = nullptr);

ttnn::Tensor gen_trans_mat();

// Builds the RoPE tables for positions [0, sequence_length). rotary_dim is the number of leading channels of each
// head that rotate, in pairs (2j, 2j + 1) with frequencies spread over rotary_dim; the other channels get cos 1 and
// sin 0, so they pass through unchanged. It defaults to head_dim and must be even, non-zero and at most head_dim.
// Every table in the result (the caches, the per-row tables and their context-parallel shards) follows it.
// inv_freq, when given, holds rotary_dim / 2 finite pair frequencies (for example YaRN's) and replaces the ones derived
// from theta; it can't be combined with rope_scaling_params.scaling_factor != 1. It only sets the rotation angles:
// schemes that also scale attention, such as YaRN's attention_factor or DeepSeek's mscale, leave that to the caller
// (on cos/sin or the softmax scale).
RotaryEmbeddingParams build_rope_params(
    uint32_t sequence_length,
    uint32_t head_dim,
    float theta = 10000.0F,
    RopeScalingParams rope_scaling_params = RopeScalingParams{},
    std::optional<uint32_t> rotary_dim = std::nullopt,
    const std::optional<std::vector<float>>& inv_freq = std::nullopt);

// RoPE parameters for an input whose sequence rows sit at arbitrary positions: row i of the input is rotated by the
// angles of `positions[i]`, so one table serves rows from different sequences or blocks (pass token_position 0 to
// rope). The input's sequence dimension must equal `positions.size()`, a multiple of 32. Every channel rotates. The
// angles are formed in double, so large positions keep their phase, and no table of every position up to the largest
// is built. The tables are replicated over the mesh. The result has no per-row tables (cos_table / sin_table), so it
// is not for the rope_positions overload of rope.
// `inv_freq`, when given, holds the head_dim / 2 pair frequencies to use instead of the ones derived from `theta` and
// `rope_scaling_params` (for scalings computed by the caller, such as YaRN).
RotaryEmbeddingParams build_rope_params_at_positions(
    const std::vector<uint32_t>& positions,
    uint32_t head_dim,
    float theta = 10000.0F,
    RopeScalingParams rope_scaling_params = RopeScalingParams{},
    const std::optional<std::vector<float>>& inv_freq = std::nullopt);

// Throws an exception if the input is bad, parameters are bad, or the two are
// incompatible with one another.
void validate_rope_input_and_params(const autograd::TensorPtr& input, const RotaryEmbeddingParams& rope_params);

}  // namespace ttml::ops
