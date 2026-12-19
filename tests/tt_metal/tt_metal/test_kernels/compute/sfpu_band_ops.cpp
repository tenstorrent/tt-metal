// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Test kernel of sfpu_row_sum_band, sfpu_row_sum_band_pair and the band form of addcmul_tile, for
// tests/tt_metal/tt_metal/llk/test_sfpu_band_ops.cpp. Inputs c_0 (tile A) and c_1 (tile B), one tile each, never
// popped; output c_16, drained tile by tile by the writer.
//   MODE 0  row sums: A packed untouched; then for every band A into slot 0, sfpu_row_sum_band<band>(0), slot 0
//           packed; then for every pair of the host test's list A into slot 0, sfpu_row_sum_band_pair<a, b>(0), slot
//           0 packed.
//   MODE 1  addcmul: A and B packed untouched, then for every case A into slot 0 and B into slot 1, slot 0 <-
//           A + v * B * B in place with the case's ITERATIONS, vector mode and value v, slot 0 packed.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/pack.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t MODE = get_compile_time_arg_val(0);

constexpr uint32_t cb_a = tt::CBIndex::c_0;
constexpr uint32_t cb_b = tt::CBIndex::c_1;
constexpr uint32_t cb_out = tt::CBIndex::c_16;

constexpr DataFormat kDestFormat = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
constexpr uint32_t kHalf = 0x3F000000u;  // 0.5f
constexpr uint32_t kOne = 0x3F800000u;   // 1.0f

inline void load(uint32_t cb, uint32_t slot) {
    copy_init(cb);
    copy_tile(cb, 0, slot);
}

// The addcmul cases, in the order the host test lists them.
inline void addcmul_case(uint32_t k) {
    addcmul_tile_init();
    switch (k) {
        case 0: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 2>(0, 1, 1, 0, kHalf, VectorMode::R); break;
        case 1: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 2>(0, 1, 1, 0, kOne, VectorMode::R); break;
        case 2: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 4>(0, 1, 1, 0, kHalf, VectorMode::R); break;
        case 3: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 8>(0, 1, 1, 0, kHalf, VectorMode::R); break;
        case 4: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 2>(0, 1, 1, 0, kHalf, VectorMode::C); break;
        case 5: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 2>(0, 1, 1, 0, kHalf, VectorMode::RC); break;
        default: addcmul_tile<kDestFormat, DST_ACCUM_MODE, 8>(0, 1, 1, 0, kOne, VectorMode::RC); break;
    }
}
constexpr uint32_t kAddcmulCases = 7;

inline void pack_slot0() {
    CircularBuffer out(cb_out);
    tile_regs_commit();
    tile_regs_wait();
    out.reserve_back(1);
    pack_tile(0, cb_out);
    out.push_back(1);
    tile_regs_release();
}

template <uint32_t BAND>
inline void row_sum_case() {
    tile_regs_acquire();
    load(cb_a, 0);
    sfpu_row_sum_init();
    sfpu_row_sum_band<BAND>(0);
    pack_slot0();
}

template <uint32_t BAND_A, uint32_t BAND_B>
inline void row_sum_pair_case() {
    tile_regs_acquire();
    load(cb_a, 0);
    sfpu_row_sum_init();
    sfpu_row_sum_band_pair<BAND_A, BAND_B>(0);
    pack_slot0();
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_a, cb_out);
    CircularBuffer a(cb_a), b(cb_b);
    a.wait_front(1);
    b.wait_front(1);

    // The reference tiles: the inputs as the device holds them in DEST, packed untouched.
    tile_regs_acquire();
    load(cb_a, 0);
    pack_slot0();
    if constexpr (MODE == 1) {
        tile_regs_acquire();
        load(cb_b, 0);
        pack_slot0();
    }

    if constexpr (MODE == 0) {
        row_sum_case<0>();
        row_sum_case<1>();
        row_sum_case<2>();
        row_sum_case<3>();
        row_sum_case<4>();
        row_sum_case<5>();
        row_sum_case<6>();
        row_sum_case<7>();
        // The pairs, in the host test's order (kRowSumPairs).
        row_sum_pair_case<0, 1>();
        row_sum_pair_case<2, 3>();
        row_sum_pair_case<4, 5>();
        row_sum_pair_case<6, 7>();
        row_sum_pair_case<5, 2>();
    } else {
        for (uint32_t k = 0; k < kAddcmulCases; k++) {
            tile_regs_acquire();
            load(cb_a, 0);
            load(cb_b, 1);
            addcmul_case(k);
            pack_slot0();
        }
    }
}
