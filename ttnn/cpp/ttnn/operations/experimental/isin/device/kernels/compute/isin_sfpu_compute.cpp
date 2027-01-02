// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#if defined(TRISC_MATH)
namespace ckernel::sfpu {

// Dest tile 0 holds the 1024 element keys, Dest tile 1 one found flag per element.
constexpr uint32_t dst_tile_size_sfpi = 32;

template <int ITERATIONS = 8>
inline void calculate_isin_clear() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[dst_tile_size_sfpi].mode<sfpi::DataLayout::I32>() = sfpi::vInt(0);
        sfpi::dst_reg++;
    }
}

// Each test key is loaded once per face; rows are addressed by offset, and the row pointer is stepped at the end.
template <int ITERATIONS = 8>
inline void calculate_isin_keys(uint32_t keys_address, uint32_t count) {
    const volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(keys_address);
    const sfpi::vInt one = 1;
#pragma GCC unroll 0
    for (uint32_t j = 0; j < count; ++j) {
        const sfpi::vInt key = static_cast<int>(keys[j]);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            const sfpi::vInt value = sfpi::dst_reg[d].mode<sfpi::DataLayout::I32>();
            v_if(value == key) { sfpi::dst_reg[dst_tile_size_sfpi + d].mode<sfpi::DataLayout::I32>() = one; }
            v_endif;
        }
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg++;
    }
}

template <int YES, int NO, int ITERATIONS = 8>
inline void calculate_isin_mask() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vInt found = sfpi::dst_reg[dst_tile_size_sfpi].mode<sfpi::DataLayout::I32>();
        sfpi::vInt mask = NO;
        v_if(found != 0) { mask = YES; }
        v_endif;
        sfpi::dst_reg[dst_tile_size_sfpi].mode<sfpi::DataLayout::I32>() = mask;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu

inline void isin_clear_tile() {
    SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_isin_clear, (8), 0, VectorMode::RC);
}

inline void isin_keys_tile(uint32_t keys_address, uint32_t count) {
    SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_isin_keys, (8), 0, VectorMode::RC, keys_address, count);
}

template <int YES, int NO>
inline void isin_mask_tile() {
    SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_isin_mask, (YES, NO, 8), 0, VectorMode::RC);
}
#endif

void kernel_main() {
    constexpr uint32_t test_piece_size = get_arg(args::test_piece_size);
    constexpr bool invert = get_arg(args::invert) != 0;
    [[maybe_unused]] constexpr int yes = invert ? 0 : -1;
    [[maybe_unused]] constexpr int no = invert ? -1 : 0;
    const uint32_t tiles = get_arg(args::tiles_per_core);
    const uint32_t test_elements_size = get_arg(args::test_elements_size);
    const uint32_t pieces = (test_elements_size + test_piece_size - 1) / test_piece_size;

    DataflowBuffer keys_dfb(dfb::keys);
    DataflowBuffer test_keys_dfb(dfb::test_keys);
    DataflowBuffer output_dfb(dfb::output);
    const uint32_t keys_id = keys_dfb.get_id();
    const uint32_t output_id = output_dfb.get_id();

    compute_kernel_hw_startup(keys_id, output_id);
    copy_init(keys_id);
    MATH((SFPU_UNARY_INIT(unused)));

    for (uint32_t tile = 0; tile < tiles; ++tile) {
        keys_dfb.wait_front(1);
        output_dfb.reserve_back(1);

        tile_regs_acquire();
        copy_tile(keys_id, 0, 0);
        MATH((isin_clear_tile()));
        for (uint32_t piece = 0; piece < pieces; ++piece) {
            const uint32_t count = piece + 1 < pieces ? test_piece_size : test_elements_size - piece * test_piece_size;
            test_keys_dfb.wait_front(1);
            [[maybe_unused]] const uint32_t keys_address = test_keys_dfb.get_tile_address(0);
            MATH((isin_keys_tile(keys_address, count)));
            // MATH reads the test keys from the page in L1, so UNPACK frees it only after MATH is done.
            MATH((ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, 1)));
            UNPACK(((void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId)));
            test_keys_dfb.pop_front(1);
        }
        MATH((isin_mask_tile<yes, no>()));
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(1, output_id);
        tile_regs_release();

        output_dfb.push_back(1);
        keys_dfb.pop_front(1);
    }
}
