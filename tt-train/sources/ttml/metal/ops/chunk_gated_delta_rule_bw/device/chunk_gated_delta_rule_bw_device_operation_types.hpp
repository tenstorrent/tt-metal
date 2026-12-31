// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

struct ChunkGatedDeltaRuleBackwardParams {
    uint32_t chunk_size = 64U;
    uint32_t key_head_dim = 0U;  // K; the flat q width is only HK * K, so it cannot be inferred
    float scale = 0.0F;
};

// q, k [B,1,T,HK*K]; v [B,1,T,HV*V]; g, beta [B,1,T,HV].
// d_out is token-major [B,1,T,HV*V] or head-major [B*HV,1,T,V].
// h [B*HV,NC,K,V], v_new [B*HV,1,T,V], a [B*HV,1,T,C]: the FLOAT32 intermediates of
// ttml::ops::chunk_gated_delta_rule_fw_composite.  a is T_inv = (I + N)^-1, so the backward reads the inverse, the
// states and the corrected values and rebuilds none of them.
// initial_state, d_final_state [B,HV,K,V]; initial_state only decides whether dh0 is produced, its values
// are already in h.
struct ChunkGatedDeltaRuleBackwardInputs {
    ttnn::Tensor q;
    ttnn::Tensor k;
    ttnn::Tensor v;
    ttnn::Tensor g;
    ttnn::Tensor beta;
    ttnn::Tensor d_out;
    ttnn::Tensor h;
    ttnn::Tensor v_new;
    ttnn::Tensor a;
    std::optional<ttnn::Tensor> initial_state;
    std::optional<ttnn::Tensor> d_final_state;
};

// d_out is head-major [B*HV,1,T,V] rather than token-major [B,1,T,HV*V].  With HV == 1 the two
// layouts are the same pages, so that case reads as token-major.
inline bool d_out_is_head_major(const ChunkGatedDeltaRuleBackwardInputs& tensor_args) {
    return tensor_args.d_out.logical_shape() != tensor_args.v.logical_shape();
}

using operation_attributes_t = ChunkGatedDeltaRuleBackwardParams;
using tensor_args_t = ChunkGatedDeltaRuleBackwardInputs;

// Output order: kDq, kDk, kDv, kDg, kDbeta, kScratch, then kDh0 iff initial_state is given.
enum OutputIndex : size_t { kDq = 0, kDk, kDv, kDg, kDbeta, kScratch, kDh0 };

using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
using tensor_return_value_t = std::vector<ttnn::Tensor>;

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device
