// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The state, gated readout and exponential factors use the SFPU in FP32.
// Form compensated operands immediately before each small FPU product.
// Each high/low pair occupies two adjacent BF16 circular buffers.
#ifndef SCAN_READOUT
#define SCAN_READOUT 0
#endif
#ifndef SCAN_FAST
#define SCAN_FAST 0
#endif
#ifndef SCAN_FACE
#define SCAN_FACE 0
#endif
#ifndef SCAN_PAIRED_BITS
#define SCAN_PAIRED_BITS FACE_SPLIT_BITS
#endif

template <bool split_rows, bool paired, int dst, bool vertical = false>
inline void prepare_planes() {
#ifdef SCAN_STATE_BITS
    if constexpr (vertical) {
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, carry_column_grid, (SCAN_STATE_BITS), dst, VectorMode::None));
        return;
    }
#endif
#if SCAN_FACE
    if constexpr (split_rows) {
        constexpr int bits = paired ? SCAN_PAIRED_BITS : FACE_SPLIT_BITS;
#if SCAN_FAST & 1
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, scan_grid_face, (bits), dst, VectorMode::RC));
#else
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (8, bits), dst, VectorMode::RC));
#endif
    } else
#endif
    {
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_mamba_row, (8), dst, VectorMode::RC));
    }
}

template <bool split_rows = false, bool paired = false, bool vertical = false, bool readout = false>
inline void split_operand(uint32_t src, uint32_t base, uint32_t high, uint32_t n) {
    // CB55 and CB56 each hold the first residual's rounding error.
    // Only W is split by rows. X must be independent of future rows.
    constexpr bool third = readout && (split_rows || (SCAN_READOUT & 4));
    constexpr uint32_t low = split_rows ? 55 : 56;
    if constexpr (third) {
        cb_reserve_back(low, 1);
    }
    cb_reserve_back(high, n);
    cb_reserve_back(high + 1, n);
    reconfig_data_format_srca(src);
    copy_init(src);
    pack_reconfig_data_format(high);
    const uint32_t batch = ((SCAN_FAST & 2) && n == 4 && !readout) ? 2 : 1;
    for (uint32_t i = 0; i < n; i += batch) {
        tile_regs_acquire();
        copy_tile(src, base + i, 0);
        if (batch == 2) {
            copy_tile(src, base + i + 1, 2);
        }
#if SCAN_READOUT & 1
        if constexpr (readout && !split_rows) {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_readout_x, (8), 0, VectorMode::RC));
        } else
#endif
        {
            prepare_planes<split_rows, paired, 0, vertical>();
        }
        if constexpr (third) {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_mamba_row, (8), 1, VectorMode::RC));
        }
        if (batch == 2) {
            prepare_planes<split_rows, paired, 2, vertical>();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, high);
        if (batch == 2) {
            pack_tile(2, high);
        }
        pack_tile(1, high + 1);
        if constexpr (third) {
            pack_tile(2, low);
        }
        if (batch == 2) {
            pack_tile(3, high + 1);
        }
        tile_regs_release();
    }
    if constexpr (third) {
        cb_push_back(low, 1);
        cb_wait_front(low, 1);
    }
    cb_push_back(high, n);
    cb_push_back(high + 1, n);
    cb_wait_front(high, n);
    cb_wait_front(high + 1, n);
}

inline void retire_operands(uint32_t high, uint32_t n) {
    cb_pop_front(high, n);
    cb_pop_front(high + 1, n);
}

__attribute__((noinline, noclone)) void compensated_product(
    uint32_t a, uint32_t b, uint32_t bi, uint32_t n, bool transpose, uint32_t dst) {
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    matmul_init(a, b, transpose);
    for (uint32_t k = 0; k < n; ++k) {
        matmul_tiles(a, b, k, bi + k, dst);
        matmul_tiles(a + 1, b, k, bi + k, dst);
        matmul_tiles(a, b + 1, k, bi + k, dst);
        matmul_tiles(a + 1, b + 1, k, bi + k, dst);
    }
}

#if SCAN_FACE & 2
// The carry uses time as K. The untransposed operands are still live
// in the readout, so change the grid only after both transposes.
// CB44..45 are free after W @ (dt X). Reuse them for the two planes.
inline void split_transposed_time() {
    cb_wait_front(44, 1);
    cb_wait_front(45, 1);
    cb_reserve_back(48, 1);
    cb_reserve_back(49, 1);
    tile_regs_acquire();
    copy_from(44, 0, 0);
    copy_from(45, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
#ifdef SCAN_STATE_BITS
#if SCAN_FAST & 1
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, scan_grid_face, (SCAN_STATE_BITS), 0, VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (8, SCAN_STATE_BITS), 0, VectorMode::RC));
#endif
#else
    prepare_planes<true, false, 0>();
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(48);
    pack_tile(0, 48);
    pack_tile(1, 49);
    tile_regs_release();
    cb_push_back(48, 1);
    cb_push_back(49, 1);
    retire_operands(44, 1);
}
#endif
