// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Attention weights for scores of any size (ROW_MAX): exp((q k^T - m) / 8 - SHIFT) with m = the largest score of the row over the key chunks so far.
// Per chunk, all rows at a time:
//   raw_scores    q k^T as it is, packed to the place of the weights
//   row_max       m' = max(m, the row's maximum in the chunk) and f = exp((m - m') / 8)
//   exp_weights   the weights from the scores and m', in place; the exponential is cut to zero far below m', see exp_bits.h
//   rescale       acc *= f: what was summed up with m so far
// The largest weight of a row so ends up at exp(-SHIFT), whatever the scores are, and no key is visited twice.

#pragma once

#include "api/compute/bcast.h"
#include "api/compute/reduce_custom.h"
#include "../global_attention/phases.h"

constexpr uint32_t max_cb = 6, scale_cb = 7, unit_cb = 26, tok_raw = 27;

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// For tiles j < n, column 0: DEST j = the chunk's maximum, 4 + j = m  ->  m' and f. exp(d) = (1 + y + y^2 / 2)^256, y = d / 256: exact for d = 0.
template <uint32_t dummy>
inline void update_max(uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t d = 0; d < 8; d += 2) {
            sfpi::vFloat a = sfpi::dst_reg[32 * j + d], o = sfpi::dst_reg[32 * (4 + j) + d];
            v_if(a < o) { a = o; }
            v_endif;
            sfpi::dst_reg[32 * j + d] = a;
            sfpi::vFloat y = (o - a) * (1.0f / 2048.0f);
            v_if(y < -1.0f) { y = -1.0f; }
            v_endif;
            y = (y * 0.5f + 1.0f) * y + 1.0f;
            for (uint32_t i = 0; i < 8; ++i) {
                y = y * y;
            }
            sfpi::dst_reg[32 * (4 + j) + d] = y;
        }
    }
}
}  // namespace ckernel::sfpu
#endif

// q k^T of all rows for `keys` key tiles, a token per row
ALWI void raw_scores(uint32_t k_cb, uint32_t rows, uint32_t max_rows, uint32_t keys, uint32_t stride, uint32_t pad) {
    ZONE("SCORES");
    CircularBuffer(w_cb).reserve_back(max_rows * stride + pad);
    CircularBuffer cb_t(tok_raw);
    reconfig_data_format(k_cb, q_cb);
    pack_reconfig_data_format(w_cb);
    for (uint32_t c = 0; c < keys; c += Wk) {
        const uint32_t w = keys - c < Wk ? keys - c : Wk;
        pack_width(w_cb, w);
        lofi_init(q_cb, k_cb, true, w, 1, 2);
        for (uint32_t r = 0; r < rows; ++r) {
            tile_regs_acquire();
            lofi_block(q_cb, k_cb, 2 * r, c, true, w, 1, 2);
            lofi_block(q_cb, k_cb, 2 * r + 1, stride + c, true, w, 1, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_run(0, w_cb, r * stride + c);
            tile_regs_release();
            if (c + w == keys) {
                cb_t.reserve_back(1);
                cb_t.push_back(1);
            }
        }
    }
}

template <uint32_t Keys>
ALWI void row_max(uint32_t rows, uint32_t max_rows, uint32_t stride, bool first) {
    ZONE("MAX");
    CircularBuffer cb_m(max_cb), cb_f(scale_cb), cb_t(tok_raw);
    cb_m.reserve_back(max_rows);
    if (!first) {
        cb_f.reserve_back(max_rows);
    }
    pack_reconfig_data_format(max_cb);
    pack_width(max_cb, 1);
    CircularBuffer(unit_cb).wait_front(1);
    for (uint32_t r = 0; r < rows; r += 4) {
        const uint32_t n = rows - r < 4 ? rows - r : 4;
        cb_t.wait_front(r + n);
        tile_regs_acquire();
        reconfig_data_format(w_cb, unit_cb);
        reduce_block_max_row_init<Keys>(w_cb, unit_cb, max_cb);
        for (uint32_t i = 0; i < n; ++i) {
            reduce_block_max_row<Keys>(w_cb, unit_cb, (r + i) * stride, i);
        }
        reduce_block_max_row_uninit(w_cb);
        if (!first) {
            copy_init(max_cb);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(max_cb, r + i, 4 + i);
            }
            MATH((addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7)));
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, update_max, (0), 0, VectorMode::C, n)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, max_cb, r + i);
            if (!first) {
                pack_tile<true>(4 + i, scale_cb, r + i);
            }
        }
        tile_regs_release();
    }
    cb_t.pop_front(rows);
    if (!first) {
        cb_m.pop_front(max_rows);
        cb_f.push_back(max_rows);
    }
    cb_m.push_back(max_rows);
}

ALWI void exp_weights(uint32_t rows, uint32_t max_rows, uint32_t keys, uint32_t stride, uint32_t pad) {
    ZONE("EXP");
    CircularBuffer cb_w(w_cb);
    CircularBuffer(max_cb).wait_front(max_rows);
    reconfig_data_format(w_cb, max_cb);
    pack_reconfig_data_format(w_bits_cb);
    sub_bcast_cols_init(w_cb, max_cb);
    for (uint32_t c = 0; c < keys; c += Wk) {
        const uint32_t w = keys - c < Wk ? keys - c : Wk;
        pack_width(w_bits_cb, w);
        for (uint32_t r = 0; r < rows; ++r) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < w; ++i) {
                sub_tiles_bcast_cols(w_cb, max_cb, r * stride + c + i, r, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, exp_bits_tiles, (1), 0, VectorMode::None, w)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            pack_run(0, w_bits_cb, r * stride + c);
            tile_regs_release();
            if (c + w == keys) {
                cb_w.push_back(stride);
            }
        }
    }
    if (rows < max_rows || pad) {
        cb_w.push_back((max_rows - rows) * stride + pad);
    }
}

// acc has room for two sets of sums; they change places here
ALWI void rescale(uint32_t rows, uint32_t max_rows) {
    ZONE("RESCALE");
    CircularBuffer cb_acc(acc_cb), cb_f(scale_cb);
    cb_acc.push_back(3 * max_rows);
    cb_acc.wait_front(3 * max_rows);
    cb_acc.reserve_back(3 * max_rows);
    cb_f.wait_front(max_rows);
    reconfig_data_format(acc_cb, scale_cb);
    mul_bcast_cols_init(acc_cb, scale_cb);
    pack_reconfig_data_format(acc_cb);
    pack_width(acc_cb, 3);
    for (uint32_t r = 0; r < rows; r += 2) {
        const uint32_t n = r + 1 < rows ? 2 : 1;
        tile_regs_acquire();
        for (uint32_t i = 0; i < 3 * n; ++i) {
            mul_tiles_bcast_cols(acc_cb, scale_cb, 3 * r + i, r + i / 3, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_run(3 * i, acc_cb, 3 * (r + i));
        }
        tile_regs_release();
    }
    cb_acc.pop_front(3 * max_rows);
    cb_f.pop_front(max_rows);
}
