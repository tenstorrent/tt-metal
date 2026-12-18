// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "chunk_gated_delta_rule_shapes.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttml::metal::ops::chunk_gated_delta_rule_common {

Dims check_input_shapes(
    const char* op,
    const ttnn::Shape& q,
    const ttnn::Shape& k,
    const ttnn::Shape& v,
    const ttnn::Shape& g,
    const ttnn::Shape& beta,
    uint32_t key_head_dim,
    uint32_t chunk_size) {
    using tt::constants::TILE_WIDTH;
    for (const auto* shape : {&q, &k, &v, &g, &beta}) {
        TT_FATAL(
            shape->rank() == 4U,
            "{}: inputs must be rank 4 [B,1,T,X], got q={} k={} v={} g={} beta={}",
            op,
            q,
            k,
            v,
            g,
            beta);
    }
    const uint32_t C = chunk_size;
    TT_FATAL(C == 32U || C == 64U, "{}: chunk_size must be 32 or 64, got {}", op, C);
    const uint32_t K = key_head_dim;
    TT_FATAL(K > 0U && K % TILE_WIDTH == 0U, "{}: key_head_dim must be a positive multiple of 32, got {}", op, K);

    const uint32_t B = q[0];
    const uint32_t T = q[2];
    TT_FATAL(B >= 1U, "{}: B={} must be at least 1", op, B);
    TT_FATAL(T >= C && T % C == 0U, "{}: T={} must be a multiple of chunk_size={} and >= it", op, T, C);
    TT_FATAL(q[1] == 1U && q[3] >= K && q[3] % K == 0U, "{}: q must be [B,1,T,HK*K] with K={}, got {}", op, K, q);
    TT_FATAL(k == q, "{}: k {} must match q {}", op, k, q);
    const uint32_t HK = q[3] / K;

    const uint32_t HV = g[3];
    TT_FATAL(
        HV >= 1U && g == ttnn::Shape({B, 1U, T, HV}) && beta == g,
        "{}: g and beta must be [B,1,T,HV] with HV >= 1, got {} and {}",
        op,
        g,
        beta);
    TT_FATAL(HV % HK == 0U, "{}: HK={} must divide HV={}", op, HK, HV);
    const uint32_t V = v[3] / HV;
    TT_FATAL(
        v[0] == B && v[1] == 1U && v[2] == T && v[3] == V * HV && V >= TILE_WIDTH && V % TILE_WIDTH == 0U,
        "{}: v must be [B,1,T,HV*V] with V a multiple of 32, got {}",
        op,
        v);
    return {.B = B, .T = T, .HK = HK, .HV = HV, .K = K, .V = V, .C = C};
}

void check_state_shape(const char* op, const char* name, const Dims& dims, const ttnn::Shape& shape) {
    const ttnn::Shape expected({dims.B, dims.HV, dims.K, dims.V});
    TT_FATAL(shape == expected, "{}: {} must be [B,HV,K,V]={}, got {}", op, name, expected, shape);
}

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_common
