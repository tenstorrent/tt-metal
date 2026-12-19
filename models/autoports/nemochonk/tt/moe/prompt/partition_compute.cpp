// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"

#ifdef MOE_PAYLOAD
#include "projection.hpp"
#ifdef NEMO_OVERLAP_SUM
#include "weighted.hpp"
#endif
#endif

#include "activation.hpp"
#include "partition_probe.hpp"
#include "assignment.hpp"
#ifdef NEMO_GROUP_BATCH
#include "group_batch.hpp"
static_assert(get_compile_time_arg_val(0) == 32 && NEMO_TILIZE_LATENT);
#endif
#ifndef NEMO_INPUT_GROUPS
#define NEMO_INPUT_GROUPS 0
#endif

// MXFP4 E2M1 weights have at most one nonzero fraction bit after
// unpacking the original input groups. Test omitting low products
// only in routed matmuls. Gate and latent projections keep HiFi4.
#ifdef NEMO_EXPERT_PHASES
static_assert(NEMO_INPUT_GROUPS && !MOE_BLOCK);
#include "dual_math.hpp"
#if (defined(TRISC_MATH) && NEMO_DOT_ROWS) || (defined(TRISC_UNPACK) && NEMO_DOT_ROWS == 2)
#include "active_dot.hpp"
#endif
#endif

void kernel_main() {
#ifdef MOE_PAYLOAD
    projection::run();
    if (get_arg_val<uint32_t>(1)) {
#ifdef NEMO_OVERLAP_SUM
        const uint32_t count = get_arg_val<uint32_t>(2);
        for (uint32_t row = 0; row < count; ++row) {
            sum_projections();
        }
#endif
        return;
    }
#endif
    constexpr uint32_t k = get_compile_time_arg_val(0);
#ifdef NEMO_TRIPLE_QUEUE
    static_assert(get_compile_time_arg_val(2) == 4096 && MOE_GROUP == 32 && NEMO_DUAL_EXPERT);
    constexpr uint32_t high_pages = 96;
#elif defined(NEMO_COMPACT_DMA)
    static_assert(get_compile_time_arg_val(2) == 128 && MOE_GROUP == 32);
    constexpr uint32_t high_pages = 96;
#elif defined(NEMO_DUAL_EXPERT)
    constexpr uint32_t high_pages = 128;
#endif
    constexpr uint32_t y = k == 24 ? 16 : 17, cols = 96 / k;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, y);
#ifdef MOE_PAYLOAD
    pack_reconfig_data_format(y);
#endif
    uint32_t count;
    UNPACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#ifdef NEMO_DOT_ROWS
#ifdef NEMO_PANEL_DOT
    static_assert(get_compile_time_arg_val(2) == 4096 && MOE_GROUP == 32 && NEMO_EXPERT_PHASES == 2);
    static_assert(!MOE_BLOCK && !MOE_PAIRS && !NEMO_TIMING_MASK && NEMO_FAST_DUAL && NEMO_DOT_ROWS == 2);
#else
    static_assert(get_compile_time_arg_val(2) == 128 && MOE_GROUP == 32 && NEMO_EXPERT_PHASES == 2);
    static_assert(!MOE_BLOCK && !MOE_PAIRS && !NEMO_TIMING_MASK && NEMO_FAST_DUAL && NEMO_COMPACT_DMA == 1);
#endif
    static_assert(DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE);
#if defined(NEMO_DUAL_ROWS) || defined(NEMO_TILIZE_LATENT)
#error "Short dot products require the standard dual-plane per-tile matmul"
#endif
#if defined(TRISC_MATH) || (defined(TRISC_UNPACK) && NEMO_DOT_ROWS == 2)
    active_dot::Stream shapes{count >> 16};
    count &= 65535;
#endif
#endif
#if defined(NEMO_ACTIVE_ROWS) && defined(TRISC_PACK)
    static_assert(NEMO_PACK_ACT == 2 && k == 24 && get_compile_time_arg_val(2) == 128);
    uint32_t active_rows = count >> 16;
    count &= 65535;
#endif
    [[maybe_unused]] constexpr bool blocked =
        (MOE_BLOCK & (k == 24 ? 1 : 2)) && MOE_GROUP == 32 && !(NEMO_TIMING_MASK & 4);
    [[maybe_unused]] constexpr bool strided =
        (MOE_BLOCK & (k == 24 ? 4 : 8)) && MOE_GROUP == 32 && !(NEMO_TIMING_MASK & 4);
    auto init = [](uint32_t activation) {
#ifdef NEMO_DUAL_ROWS
        static_assert(!MOE_BLOCK && !MOE_PAIRS && !NEMO_TIMING_MASK);
        dual_math::row_init<k>(activation);
#else
        if constexpr (strided) {
            // The bank layout is [output column][K]. The replay buffer
            // advances by K tiles for each column sharing the same input.
            matmul_block_init<true>(activation, 1, NEMO_INPUT_GROUPS, cols, 1, k);
            UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(1, k)));
        } else if constexpr (blocked) {
            matmul_block_init<true>(activation, 1, NEMO_INPUT_GROUPS, 1, 1, k);
        } else {
            matmul_init(activation, 1, NEMO_INPUT_GROUPS);
#ifdef NEMO_EXPERT_PHASES
            dual_math::init<NEMO_EXPERT_PHASES>(activation, 1);
#endif
        }
#endif
    };
    constexpr bool stream_columns = MOE_COLUMN_READS & (k == 24 ? 1 : 2);
    static_assert(!stream_columns || !MOE_BLOCK);
    constexpr bool pack_rows = MOE_PACK_ROWS && k == 32;
    constexpr uint32_t banks = assignment::banks;
#ifdef NEMO_TILIZE_LATENT
    static_assert(k == 32 && pack_rows && MOE_GROUP == 32 && MOE_AHEAD == 8 && banks == 1);
    static_assert(NEMO_EXPERT_PHASES == 2 && !MOE_PAIRS && !NEMO_TIMING_MASK);
    static_assert(DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE);
    if (!count) {
        return;
    }
#else
    init(0);
    if constexpr (pack_rows) {
        static_assert(!pack_rows || MOE_GROUP == 32);
        pack_untilize_dest_init<3>(y);
    }
#endif
#ifdef NEMO_PACK_ACT
    static_assert(k == 24 && cols == 4 && MOE_GROUP == 32 && NEMO_PROMPT_ACTIVATION == 1);
    static_assert(NEMO_EXPERT_PHASES == 2 && !MOE_PAIRS && !NEMO_TIMING_MASK);
    static_assert(DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE);
#endif
    for (uint32_t g = 0; g < count * banks; ++g) {
#ifdef NEMO_TILIZE_LATENT
        // The first eight groups must reach W1 before we can wait on
        // its first result. Then each W1 gather releases one more group.
#ifdef NEMO_GROUP_BATCH
        const uint32_t seed = g ? 0 : (count < MOE_AHEAD ? count : MOE_AHEAD);
        const uint32_t pending = seed + group_batch::take(g + MOE_AHEAD, count);
        if (pending) {
#else
        if (!g || g + MOE_AHEAD < count) {
#endif
            if (g) {
                pack_untilize_uninit(y);
            }
            fast_tilize_init_with_dt<true>(25, 3, 16);
#ifdef NEMO_GROUP_BATCH
            for (uint32_t i = 0; i < pending; ++i) {
#else
            for (uint32_t i = g ? g + MOE_AHEAD : 0; i <= g + MOE_AHEAD && i < count; ++i) {
#endif
                cb_wait_front(25, 4);
                cb_reserve_back(16, 3);
                fast_tilize_block<true>(25, 3, 16);
                cb_push_back(16, 3);
                cb_pop_front(25, 4);
            }
            fast_tilize_uninit<true>(25, 16, 3);
            reconfig_data_format<SrcOrder::Reverse>(0, 1);
            init(0);
            pack_untilize_dest_init<3>(y);
        }
#endif
        constexpr uint32_t x = MOE_PAIRS >= 2 && k == 24 ? 17 : 0;
        if constexpr (x == 17) {
            if (g % banks == 0) {
                cb_wait_front(0, k);
                cb_reserve_back(x, k);
                fast_tilize_init_with_dt<true>(0, k, x);
                fast_tilize_block<true>(0, k, x);
                fast_tilize_uninit<true>(0, x, k);
                cb_pop_front(0, k);
                cb_push_back(x, k);
                reconfig_data_format<SrcOrder::Reverse>(x, 1);
                init(x);
            }
        }
        cb_wait_front(x, k);
#ifdef NEMO_DUAL_EXPERT
        static_assert(NEMO_INPUT_GROUPS && !MOE_BLOCK && !MOE_PAIRS && !stream_columns && MOE_GROUP == 32);
        cb_wait_front(1, high_pages);
#else
        if constexpr (!stream_columns) {
            cb_wait_front(1, 96);
        }
#endif
        tile_regs_acquire();
#if (defined(TRISC_MATH) && NEMO_DOT_ROWS) || (defined(TRISC_UNPACK) && NEMO_DOT_ROWS == 2)
        shapes.next(g);
#endif
#ifdef NEMO_DUAL_ROWS
        dual_math::row_plane<k, 1>(x);
#else
        for (uint32_t j = 0; j < (strided ? 1 : cols); ++j) {
            if constexpr (stream_columns) {
                cb_wait_front(1, k);
            }
            const uint32_t w_offset = stream_columns ? 0 : j * k;
            if constexpr (strided) {
                for (uint32_t i = 0; i < k; i += 8) {
                    matmul_block_k<true>(x, 1, i, i, 0, NEMO_INPUT_GROUPS, cols, 1, k, 8, 1);
                }
            } else if constexpr (blocked) {
                for (uint32_t i = 0; i < k; i += 8) {
                    matmul_block_k<true>(x, 1, i, w_offset + i, j, NEMO_INPUT_GROUPS, 1, 1, k, 8, 1);
                }
            } else {
                for (uint32_t i = 0; i < ((NEMO_TIMING_MASK & 4) ? 1 : k); ++i) {
#ifdef NEMO_EXPERT_PHASES
                    dual_math::tile<NEMO_EXPERT_PHASES>(x, 1, i, w_offset + i, j);
#else
                    matmul_tiles(x, 1, i, w_offset + i, j);
#endif
                }
            }
            if constexpr (stream_columns) {
                cb_pop_front(1, k);
            }
        }
#endif
#ifdef NEMO_DUAL_EXPERT
        // Retain the high products in DST across the source change. All
        // low products contribute before activation or BF16 packing.
        cb_pop_front(1, high_pages);
        cb_wait_front(2, 96);
#ifdef NEMO_FAST_DUAL
        // Transposed matmul routes the weight operand through srcA.
        // Both streams have four 16x16 faces and BF16 exponent range.
        reconfig_data_format_srca_skip_int8(2);
#else
        reconfig_data_format<SrcOrder::Reverse>(x, 2);
        matmul_init(x, 2, 1);
#ifdef NEMO_EXPERT_PHASES
        dual_math::init<NEMO_EXPERT_PHASES>(x, 2);
#endif
#endif
#ifdef NEMO_DUAL_ROWS
        dual_math::row_plane<k, 2>(x);
#else
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < k; ++i) {
#ifdef NEMO_EXPERT_PHASES
                dual_math::tile<NEMO_EXPERT_PHASES>(x, 2, i, j * k + i, j);
#else
                matmul_tiles(x, 2, i, j * k + i, j);
#endif
            }
        }
#endif
        cb_pop_front(2, 96);
        cb_pop_front(x, k);
#else
        if (g % banks == banks - 1) {
            cb_pop_front(x, k);
        }
        if constexpr (!stream_columns) {
            cb_pop_front(1, 96);
        }
#endif
#ifndef NEMO_PACK_ACT
        if constexpr (k == 24 && !(NEMO_TIMING_MASK & 256)) {
#ifdef NEMO_PROMPT_ACTIVATION
            tanh_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                activate_prompt<MOE_GROUP>(j);
            }
#else
            binop_with_scalar_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                mul_unary_tile(j, 0x3d800000);
            }
            tanh_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                tanh_tile(j);
            }
            relu_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                relu_tile(j);
            }
            mul_binary_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                mul_binary_tile(j, j, j);
            }
            binop_with_scalar_tile_init();
            for (uint32_t j = 0; j < cols; ++j) {
                mul_unary_tile(j, 0x43800000);
            }
#endif
        }
#endif
        tile_regs_commit();
        cb_reserve_back(y, cols);
#ifdef NEMO_PACK_ACT
        // Like Gemma4 compute_moe_compute, block both pack and CFG
        // until math commits this half. Only PACK uses SFPU in the loop.
        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        if (g == 0 || NEMO_PACK_ACT == 1) {
            tanh_tile_init_pack();
        }
#if defined(NEMO_ACTIVE_ROWS) && defined(TRISC_PACK)
        // A pair of SFPU iterations covers four rows of a face.
        // R visits the left and right faces of the first sixteen rows.
        if (g && g % 8 == 0) {
            active_rows = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
        }
        const uint32_t code = (active_rows >> (2 * (g % 8))) & 3;
        for (uint32_t j = 0; j < cols; ++j) {
#if NEMO_ACTIVE_ROWS == 2
            if (code == 3) {
                _llk_math_eltwise_unary_sfpu_params_(prompt_face_steps<2>, j, VectorMode::R);
                continue;
            }
            if (code == 2) {
                _llk_math_eltwise_unary_sfpu_params_(prompt_face_steps<4>, j, VectorMode::R);
                continue;
            }
#endif
            _llk_math_eltwise_unary_sfpu_params_(prompt_face, j, code ? VectorMode::R : VectorMode::RC);
        }
#else
        for (uint32_t j = 0; j < cols; ++j) {
            PACK((_llk_math_eltwise_unary_sfpu_params_(prompt_face, j, VectorMode::RC)));
        }
#endif
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#else
        tile_regs_wait();
#endif
        if constexpr (pack_rows) {
            pack_untilize_dest<3>(y);
        } else {
            for (uint32_t j = 0; j < cols; ++j) {
                pack_tile(j, y);
            }
        }
        tile_regs_release();
        cb_push_back(y, cols);
#ifdef NEMO_FAST_DUAL
        reconfig_data_format_srca_skip_int8(1);
#ifndef NEMO_PACK_ACT
        if constexpr (k == 24) {
            // W1 must restore matmul after its SFPU activation.
            init(x);
        }
#endif
#elif defined(NEMO_DUAL_EXPERT)
        reconfig_data_format<SrcOrder::Reverse>(x, 1);
        init(x);
#else
        if constexpr (k == 24 && !(NEMO_TIMING_MASK & 256)) {
            init(x);
        }
#endif
    }
#if (defined(TRISC_MATH) && NEMO_DOT_ROWS) || (defined(TRISC_UNPACK) && NEMO_DOT_ROWS == 2)
    shapes.reset();
#endif
#ifdef NEMO_DUAL_ROWS
    UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(1, 1)));
#else
    if constexpr (strided) {
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(1, 1)));
    }
#endif
    if constexpr (pack_rows) {
        pack_untilize_uninit(y);
    }
}
