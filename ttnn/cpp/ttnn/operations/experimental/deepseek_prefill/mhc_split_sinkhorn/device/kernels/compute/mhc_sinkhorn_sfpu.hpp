// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

namespace mhc_sinkhorn {
using namespace sfpi;

// Each of the two left faces contains eight even and eight odd columns.
// Transpose each parity separately between ordinary DEST tile 0 and
// coefficient-major tile 1, where vector k holds coefficient k of 32 tokens.
// In each 8-lane subvector token group s holds rows 16*(s/4)+4*(s%4)+[0..3].
// The inverse restores the exact lane order. Both directions use bitwise moves.
constexpr int row_slot(int s) { return 16 * (s / 4) + 2 * (s % 4); }
constexpr int coefficient(int c) { return 32 + 2 * c; }

template <bool inverse, int lane>
sfpi_inline void transpose_vector() {
    vInt mask = 0;
    v_if((vConstTileId & 0xe) == 2 * lane) { mask = -1; }
    v_endif;
    vInt y = 0;
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const int source = (lane + 7 - i) % 8;
        vInt x = as<vInt>(vFloat(dst_reg[inverse ? coefficient(source) : row_slot(source)])) & mask;
        y = i == 0 ? x : (vInt(subvec_shflror1(y)) | x);
    }
    dst_reg[inverse ? row_slot(lane) : coefficient(lane)] = as<vFloat>(y);
}

template <bool inverse>
void transpose() {
#pragma GCC unroll 1
    for (int parity = 0; parity < 2; ++parity) {
        transpose_vector<inverse, 0>();
        transpose_vector<inverse, 1>();
        transpose_vector<inverse, 2>();
        transpose_vector<inverse, 3>();
        transpose_vector<inverse, 4>();
        transpose_vector<inverse, 5>();
        transpose_vector<inverse, 6>();
        transpose_vector<inverse, 7>();
        dst_reg++;
    }
}

// Match the interleaved tile pipeline's source register precision. Its FP32
// unpack discards 13 bits. HiFi4 multiplication drops one more on SrcA.
// The matrix is SrcB in matmul and SrcA in the elementwise product.
sfpi_inline vFloat unpack(vFloat value) { return as<vFloat>(as<vUInt>(value) & 0xffffe000u); }
sfpi_inline vFloat product(vFloat value, vFloat scale) {
    return unpack(as<vFloat>(as<vUInt>(value) & 0xffffc000u) * scale);
}

// Same sequence as Blackhole recip_tile's _calculate_reciprocal_fast_24b_5c_.
sfpi_inline vFloat reciprocal(vFloat x) {
    vFloat y = approx_recip(x);
    vFloat e = 1.0f - x * y;
    vFloat t = e * e + e;
    vFloat correction = sfpi::min(t * e + e, vFloat(1.0f));
    return unpack(correction * y + y);
}

template <bool column>
sfpi_inline void normalize(vFloat eps) {
    constexpr int stride = column ? 4 : 1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int base = 32 + (column ? i : i * 4);
        vFloat a = dst_reg[base], b = dst_reg[base + stride];
        vFloat c = dst_reg[base + 2 * stride], d = dst_reg[base + 3 * stride];
        vFloat scale = reciprocal(unpack(((a + b) + c) + d) + eps);
        dst_reg[base] = product(a, scale);
        dst_reg[base + stride] = product(b, scale);
        dst_reg[base + 2 * stride] = product(c, scale);
        dst_reg[base + 3 * stride] = product(d, scale);
    }
}

void sinkhorn() {
    constexpr uint32_t iterations = get_compile_time_arg_val(0);
    const vFloat eps = ckernel::sfpu::Converter::as_float(get_compile_time_arg_val(1));
    // The first iteration, including capped exp and epsilon after the first
    // row normalization, already ran through the original tile operations.
#pragma GCC unroll 1
    for (uint32_t i = 1; i < iterations; ++i) {
        normalize<false>(eps);
        normalize<true>(eps);
    }
}
}  // namespace mhc_sinkhorn
