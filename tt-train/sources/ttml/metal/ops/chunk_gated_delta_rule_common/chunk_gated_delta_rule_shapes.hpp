// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::chunk_gated_delta_rule_common {

// One call's extents: B sequences of T tokens, HK key heads of width K, HV value heads of width V, chunks of C tokens.
struct Dims {
    uint32_t B, T, HK, HV, K, V, C;
};

// The input shapes the forward and the backward both take:
//   q, k [B, 1, T, HK*K]   v [B, 1, T, HV*V]   g, beta [B, 1, T, HV]
// with C = chunk_size 32 or 64, T a positive multiple of C, K and V multiples of 32 and HK dividing HV.  Throws with
// `op` and the first rule broken, before dividing by any extent it has not checked: ttnn builds a device op's outputs
// before validating it, so the backward's geometry runs this first too.
Dims check_input_shapes(
    const char* op,
    const ttnn::Shape& q,
    const ttnn::Shape& k,
    const ttnn::Shape& v,
    const ttnn::Shape& g,
    const ttnn::Shape& beta,
    uint32_t key_head_dim,
    uint32_t chunk_size);

// A recurrent state [B, HV, K, V]: initial_state, or the backward's d_final_state.
void check_state_shape(const char* op, const char* name, const Dims& dims, const ttnn::Shape& shape);

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_common
