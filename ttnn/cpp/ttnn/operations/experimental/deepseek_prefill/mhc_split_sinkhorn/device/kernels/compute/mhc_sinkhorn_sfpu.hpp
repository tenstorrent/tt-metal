// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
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

sfpi_inline vFloat reciprocal(vFloat x) {
    vFloat y = approx_recip(x);
    y = y * (2.0f - x * y);
    return y * (2.0f - x * y);
}

template <bool column, bool first = false>
sfpi_inline void normalize(vFloat eps) {
    constexpr int stride = column ? 4 : 1;
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int base = 32 + (column ? i : i * 4);
        vFloat a = dst_reg[base], b = dst_reg[base + stride];
        vFloat c = dst_reg[base + 2 * stride], d = dst_reg[base + 3 * stride];
        vFloat sum = ((a + b) + c) + d;
        if constexpr (!first) {
            sum = sum + eps;
        }
        vFloat scale = reciprocal(sum);
        if constexpr (first) {
            dst_reg[base] = a * scale + eps;
            dst_reg[base + stride] = b * scale + eps;
            dst_reg[base + 2 * stride] = c * scale + eps;
            dst_reg[base + 3 * stride] = d * scale + eps;
        } else {
            dst_reg[base] = a * scale;
            dst_reg[base + stride] = b * scale;
            dst_reg[base + 2 * stride] = c * scale;
            dst_reg[base + 3 * stride] = d * scale;
        }
    }
}

void sinkhorn() {
    constexpr uint32_t iterations = get_compile_time_arg_val(0);
    const vFloat eps = ckernel::sfpu::Converter::as_float(get_compile_time_arg_val(1));
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const int row = 32 + 4 * i;
        vFloat mx = dst_reg[row];
#pragma GCC unroll 3
        for (int j = 1; j < 4; ++j) {
            mx = sfpi::max(mx, vFloat(dst_reg[row + j]));
        }
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            vFloat delta = dst_reg[row + j] - mx;
            dst_reg[row + j] = ckernel::sfpu::_sfpu_exp_fp32_accurate_<false>(delta);
        }
    }
    normalize<false, true>(eps);  // softmax + eps
    normalize<true>(eps);
#pragma GCC unroll 1
    for (uint32_t i = 1; i < iterations; ++i) {
        normalize<false>(eps);
        normalize<true>(eps);
    }
}
}  // namespace mhc_sinkhorn
