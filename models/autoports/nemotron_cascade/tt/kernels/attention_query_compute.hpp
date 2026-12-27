// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_query.hpp"
#ifdef GQA_PAIRED_PV
#include "face_split.hpp"
#if defined(GQA_PV_WIDTH) && defined(TRISC_MATH)
namespace ckernel::sfpu {
// Probabilities are nonnegative. Every vector contains four independent
// rows of odd or even positions within the 16-column tile face.
template <int bits, int width>
inline void split_probability() {
    static_assert((bits == 4 && width == 16) || (bits == 5 && width == 0));
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 2) {
        const sfpi::vFloat a = sfpi::dst_reg[0];
        const sfpi::vFloat b = sfpi::dst_reg[1];
        sfpi::vFloat offset = sfpi::vFloat(393216.0f);  // Constant 1.5 * 2^(23-5) gives spacing 1/32.
        if constexpr (width == 16) {
            const sfpi::vFloat peak = split_maximum(sfpi::max(a, b));
            offset = sfpi::addexp(sfpi::copyexp(sfpi::vFloat(1.5f), peak), 23 - bits);
        }
        const sfpi::vFloat x = (a + offset) - offset;
        const sfpi::vFloat y = (b + offset) - offset;
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg[1] = y;
        sfpi::dst_reg[128] = a - x;
        sfpi::dst_reg[129] = b - y;
        sfpi::dst_reg++;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
#endif

namespace cascade_query {
#ifdef GQA_ROUND_QUERY
#ifndef GQA_KEY_BITS
#error "The rounded query operand requires both K planes"
#endif
constexpr uint32_t combined = 58;
#endif

template <uint32_t rows>
ALWI void wait(uint32_t q) {
    cb_wait_front(q, rows * tiles);
#ifdef GQA_ROUND_QUERY
    // Form one third operand in L1 per query, never per page.
    // It shares the same data format as q, so page matmuls
    // keep their existing unpack configuration.
    cb_reserve_back(combined, 4 * rows);
    pack_reconfig_data_format(combined);
    reconfig_data_format_srca(q);
    copy_init(q);
    for (uint32_t i = 0; i < 4 * rows; i += 2) {
        tile_regs_acquire();
        copy_tile(q, i, 0);
        copy_tile(q, i + 1, 1);
        copy_tile(q, 4 * rows + i, 2);
        copy_tile(q, 4 * rows + i + 1, 3);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, combined);
        pack_tile(1, combined);
        tile_regs_release();
    }
    cb_push_back(combined, 4 * rows);
    cb_wait_front(combined, 4 * rows);
#endif
}

template <uint32_t rows>
ALWI void pop(uint32_t q) {
    cb_pop_front(q, rows * tiles);
#ifdef GQA_ROUND_QUERY
    cb_pop_front(combined, 4 * rows);
#endif
}

// Each row of probabilities has four tiles. Keep the FP32
// numerator live for both halves of V, including the early
// product that issues while the remaining scores are packed.
ALWI void value_product(uint32_t p, uint32_t v, uint32_t offset, uint32_t dst) {
    matmul_block_k<true>(p, v, offset, 0, dst, false, 4, 1, 4, 4, 4);
#ifdef SPLIT_VALUE
    matmul_block_k<true>(p, v, offset, 16, dst, false, 4, 1, 4, 4, 4);
#endif
}

#ifdef GQA_PAIRED_PV
// Each head reuses a single eight-tile circular buffer. Hold all
// unnormalized FP32 probabilities for one head in DEST, keep the
// coarse probability grid in tiles 0..3 and place residuals in 4..7.
// The denominator has already been accumulated from the original
// exponentials. Neither operand needs another DRAM transaction.
ALWI void paired_value(uint32_t p, uint32_t v, uint32_t h, uint32_t out) {
    constexpr uint32_t parts = 59;
    cb_reserve_back(parts, 8);
    reconfig_data_format_srca(p);
    copy_init(p);
    pack_reconfig_data_format(parts);
    tile_regs_acquire();
    mul_binary_tile_init();
    for (uint32_t i = 0; i < 4; ++i) {
        copy_tile(p, h * 4 + i, i);
#ifdef GQA_PV_WIDTH
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_probability, (GQA_PV_BITS, GQA_PV_WIDTH), i, VectorMode::RC));
#else
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (8, 3, 4), i, VectorMode::RC));
#endif
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < 8; ++i) {
        pack_tile(i, parts);
    }
    tile_regs_release();
    cb_push_back(parts, 8);
    cb_wait_front(parts, 8);
    reconfig_data_format(v, parts);
    matmul_block_init<true>(parts, v, false, 4, 1, 4);
    pack_reconfig_data_format(out);
    tile_regs_acquire();
    matmul_block_k<true>(parts, v, 0, 0, 0, false, 4, 1, 4, 4, 4);
    matmul_block_k<true>(parts, v, 4, 0, 0, false, 4, 1, 4, 4, 4);
    matmul_block_k<true>(parts, v, 0, 16, 0, false, 4, 1, 4, 4, 4);
    matmul_block_k<true>(parts, v, 4, 16, 0, false, 4, 1, 4, 4, 4);
    cb_pop_front(parts, 8);
}
#endif

template <uint32_t rows>
ALWI void values(uint32_t p, uint32_t v, uint32_t out) {
#ifdef SPLIT_VALUE
    cb_wait_front(p, rows * 4);
    cb_wait_front(v, value_tiles);
    cb_reserve_back(out, rows * 4);
#ifndef GQA_PAIRED_PV
    matmul_block_init<true>(p, v, false, 4, 1, 4);
#endif
    for (uint32_t h = 0; h < rows; ++h) {
#ifdef GQA_PAIRED_PV
        paired_value(p, v, h, out);
#else
        tile_regs_acquire();
        value_product(p, v, h * 4, 0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, out);
        }
        tile_regs_release();
    }
    cb_pop_front(v, value_tiles);
    cb_push_back(out, rows * 4);
#else
    matmul_blocks(p, v, out, rows, 4, 4, rows, 1, 4, 1, 4, false);
#endif
}

// Four Q tiles and the transposed K page contribute one 1x4 score
// block. Keep the accumulator live for the residual before computing
// maxima. There is no extra K/V read or materialized partial product.
template <uint32_t rows>
ALWI void product(uint32_t q, uint32_t k, uint32_t row, uint32_t dst) {
    matmul_block_k<true>(q, k, row * 4, 0, dst, true, 4, 1, 4, 4, 4);
#ifdef SPLIT_QUERY
    matmul_block_k<true>(q, k, (rows + row) * 4, 0, dst, true, 4, 1, 4, 4, 4);
#ifdef SPLIT_KEY
#ifdef GQA_ROUND_QUERY
    // The learned Q is rounded to BF16 only where multiplied by
    // the small K residual. The high K still sees both Q planes.
    matmul_block_k<true>(combined, k, row * 4, 16, dst, true, 4, 1, 4, 4, 4);
#else
    // Both first-order corrections enter the same FP32 accumulator.
    matmul_block_k<true>(q, k, row * 4, 16, dst, true, 4, 1, 4, 4, 4);
#ifdef GQA_KEY_BITS
    // A shared K grid makes both low components large enough to matter.
    matmul_block_k<true>(q, k, (rows + row) * 4, 16, dst, true, 4, 1, 4, 4, 4);
#endif
#endif
#endif
#endif
}

template <uint32_t rows>
ALWI void materialize(uint32_t q, uint32_t k, uint32_t scores) {
#ifdef SPLIT_QUERY
    cb_wait_front(k, cascade_query::key_tiles);
    cb_reserve_back(scores, rows * 4);
    matmul_block_init<true>(q, k, true, 4, 1, 4);
    for (uint32_t h = 0; h < rows; ++h) {
        tile_regs_acquire();
        product<rows>(q, k, h, 0);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, scores);
        }
        tile_regs_release();
    }
    cb_pop_front(k, cascade_query::key_tiles);
    cb_push_back(scores, rows * 4);
#else
    matmul_blocks(q, k, scores, rows, 4, 4, rows, 1, 4, 1, 4, true);
#endif
}
}  // namespace cascade_query
