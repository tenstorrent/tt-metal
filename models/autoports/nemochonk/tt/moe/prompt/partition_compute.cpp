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
#ifndef NEMO_INPUT_GROUPS
#define NEMO_INPUT_GROUPS 0
#endif

// MXFP4 E2M1 weights have at most one nonzero fraction bit after
// unpacking the original input groups. Test omitting low products
// only in routed matmuls. Gate and latent projections keep HiFi4.
#ifdef NEMO_EXPERT_PHASES
static_assert(NEMO_INPUT_GROUPS && !MOE_BLOCK);
#ifdef NEMO_DUAL_EXPERT
#include "dual_math.hpp"
#elif defined(TRISC_MATH)
constexpr auto expert_fidelity = NEMO_EXPERT_PHASES == 3 ? MathFidelity::HiFi3 : MathFidelity::HiFi2;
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
    constexpr uint32_t y = k == 24 ? 16 : 17, cols = 96 / k;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, y);
#ifdef MOE_PAYLOAD
    pack_reconfig_data_format(y);
#endif
    uint32_t count;
    UNPACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    constexpr bool blocked = (MOE_BLOCK & (k == 24 ? 1 : 2)) && MOE_GROUP == 32 && !(NEMO_TIMING_MASK & 4);
    constexpr bool strided = (MOE_BLOCK & (k == 24 ? 4 : 8)) && MOE_GROUP == 32 && !(NEMO_TIMING_MASK & 4);
    auto init = [](uint32_t activation) {
        if constexpr (strided) {
            // The bank layout is [output column][K]. The replay buffer
            // advances by K tiles for each column sharing the same input.
            matmul_block_init<true>(activation, 1, NEMO_INPUT_GROUPS, cols, 1, k);
            UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(1, k)));
        } else if constexpr (blocked) {
            matmul_block_init<true>(activation, 1, NEMO_INPUT_GROUPS, 1, 1, k);
        } else {
            matmul_init(activation, 1, NEMO_INPUT_GROUPS);
#if defined(NEMO_EXPERT_PHASES) && defined(NEMO_DUAL_EXPERT)
            dual_math::init<NEMO_EXPERT_PHASES>(activation, 1);
#elif defined(NEMO_EXPERT_PHASES)
            MATH((llk_math_matmul_init<expert_fidelity, MM_THROTTLE>(activation, 1, NEMO_INPUT_GROUPS)));
#endif
        }
    };
    init(0);
    constexpr bool stream_columns = MOE_COLUMN_READS & (k == 24 ? 1 : 2);
    static_assert(!stream_columns || !MOE_BLOCK);
    constexpr bool pack_rows = MOE_PACK_ROWS && k == 32;
    if constexpr (pack_rows) {
        static_assert(!pack_rows || MOE_GROUP == 32);
        pack_untilize_dest_init<3>(y);
    }
    constexpr uint32_t banks = assignment::banks;
    for (uint32_t g = 0; g < count * banks; ++g) {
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
        cb_wait_front(1, 128);
#else
        if constexpr (!stream_columns) {
            cb_wait_front(1, 96);
        }
#endif
        tile_regs_acquire();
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
#if defined(NEMO_EXPERT_PHASES) && defined(NEMO_DUAL_EXPERT)
                    dual_math::tile<NEMO_EXPERT_PHASES>(x, 1, i, w_offset + i, j);
#elif defined(NEMO_EXPERT_PHASES)
                    UNPACK((llk_unpack_AB_matmul(x, 1, i, w_offset + i)));
                    MATH((llk_math_matmul<expert_fidelity, MM_THROTTLE>(j)));
#else
                    matmul_tiles(x, 1, i, w_offset + i, j);
#endif
                }
            }
            if constexpr (stream_columns) {
                cb_pop_front(1, k);
            }
        }
#ifdef NEMO_DUAL_EXPERT
        // Retain the high products in DST across the source change. All
        // low products contribute before activation or BF16 packing.
        cb_pop_front(1, 128);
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
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < k; ++i) {
#ifdef NEMO_EXPERT_PHASES
                dual_math::tile<NEMO_EXPERT_PHASES>(x, 2, i, j * k + i, j);
#else
                matmul_tiles(x, 2, i, j * k + i, j);
#endif
            }
        }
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
        tile_regs_commit();
        cb_reserve_back(y, cols);
        tile_regs_wait();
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
        if constexpr (k == 24) {
            // W1 must restore matmul after its SFPU activation.
            init(x);
        }
#elif defined(NEMO_DUAL_EXPERT)
        reconfig_data_format<SrcOrder::Reverse>(x, 1);
        init(x);
#else
        if constexpr (k == 24 && !(NEMO_TIMING_MASK & 256)) {
            init(x);
        }
#endif
    }
    if constexpr (strided) {
        UNPACK((llk_unpack_AB_matmul_set_in1_column_stride(1, 1)));
    }
    if constexpr (pack_rows) {
        pack_untilize_uninit(y);
    }
}
