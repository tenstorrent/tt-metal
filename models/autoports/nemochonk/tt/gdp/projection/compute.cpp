// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), k_down = get_compile_time_arg_val(1);
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t first = get_compile_time_arg_val(4), stop = get_compile_time_arg_val(5);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    for (uint32_t pass = first; pass < stop; ++pass) {
        const uint32_t kt = pass ? k_down : 96;
        const uint32_t cols = pass ? down : up;
#ifdef NEMO_PROTECT_V
        // The 48-tile ring wraps on the last protected up tile. Its first
        // 36 slots then hold all down weights, reused for every panel.
        if (pass) {
            cb_wait_front(19, down * k_down);
        }
#endif
        for (uint32_t start = 0; start < get_arg_val<uint32_t>(0); start += m * 32) {
#ifdef NEMO_TILED_X
            const uint32_t source = pass ? 3 : 2;
            if (pass)
#elif defined(NEMO_L1_GATE)
            const uint32_t source = pass ? 3 : 2;
            if (!pass)
#else
            constexpr uint32_t source = 2;
#endif
            {
#if defined(NEMO_GDP_FAST_TILIZE) && defined(NEMO_BFP_UP)
                // Both unpackers must leave the mixed BF16/BFP8_B matmul
                // formats for the BF16 activation tilize.
                fast_tilize_init_with_dt<true>(0, kt, source);
#elif defined(NEMO_GDP_FAST_TILIZE)
                fast_tilize_init<true>(0, kt, source);
#else
#ifdef NEMO_BFP_UP
                reconfig_data_format(0, 0);
#endif
                tilize_init<true>(0, kt, source);
#endif
                for (uint32_t i = 0; i < m; ++i) {
                    cb_wait_front(0, kt);
                    cb_reserve_back(source, kt);
#ifdef NEMO_GDP_FAST_TILIZE
                    fast_tilize_block<true>(0, kt, source);
#else
                    tilize_block<true>(0, kt, source);
#endif
                    cb_push_back(source, kt);
                    cb_pop_front(0, kt);
                }
#ifdef NEMO_GDP_FAST_TILIZE
                fast_tilize_uninit<true>(0, source, kt);
#else
                tilize_uninit(0, source);
#endif
            }
#ifdef NEMO_BFP_UP
#ifdef NEMO_PROTECT_V
            const uint32_t weight = pass || get_arg_val<uint32_t>(1) ? 19 : 1;
#else
            const uint32_t weight = pass ? 19 : 1;
#endif
            reconfig_data_format<SrcOrder::Reverse>(source, weight);
#else
            constexpr uint32_t weight = 1;
#endif
            cb_wait_front(source, m * kt);
#ifdef NEMO_GDP_ROW_MOP
            matmul_block_init<true>(source, weight, 0, 1, m, kt);
#else
            matmul_init(source, weight);
#endif
            for (uint32_t c = 0; c < cols; ++c) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < kt; k += chunk) {
#ifdef NEMO_PROTECT_V
                    const uint32_t offset = pass ? c * k_down + k : 0;
                    if (!pass)
#else
                    constexpr uint32_t offset = 0;
#endif
                    {
                        cb_wait_front(weight, chunk);
                    }
#ifdef NEMO_GDP_ROW_MOP
                    matmul_block_k<true>(source, weight, k, offset, 0, 0, 1, m, kt, chunk, 1);
#else
                    for (uint32_t n = 0; n < chunk; ++n) {
                        for (uint32_t i = 0; i < m; ++i) {
                            matmul_tiles(source, weight, i * kt + k + n, offset + n, i);
                        }
                    }
#endif
#ifdef NEMO_PROTECT_V
                    if (!pass)
#endif
                    {
                        cb_pop_front(weight, chunk);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(16, m);
                tile_regs_wait();
                for (uint32_t i = 0; i < m; ++i) {
                    pack_tile(i, 16);
                }
                tile_regs_release();
                cb_push_back(16, m);
            }
            cb_pop_front(source, m * kt);
        }
#ifdef NEMO_PROTECT_V
        if (pass) {
            cb_pop_front(19, down * k_down);
        }
#endif
    }
}
