// SPDX-License-Identifier: Apache-2.0
// Retain FP32 destinations over all 96 input tiles, including the
// boundaries between weight reads and any changes of activation buffer.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#ifdef NEMO_GDP_HALF
#include "half_untilize.hpp"
#endif
#include "down.hpp"
#include "cache.hpp"

void kernel_main() {
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    constexpr uint32_t m = NEMO_GDP_K_BLOCK;
#ifdef NEMO_CACHE_X
    static_assert(m == 4 && chunk == 12 && get_compile_time_arg_val(5) == 1);
    constexpr uint32_t kt = chunk;
#else
    static_assert(m == 2 && chunk == 12);
    constexpr uint32_t kt = 96;
#endif
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(2, 1, 16);
#ifdef NEMO_PROTECT_V
    const uint32_t w = get_arg_val<uint32_t>(1) ? 19 : 1;
#else
    constexpr uint32_t w = 1;
#endif
    reconfig_data_format<SrcOrder::Reverse>(2, w);
    matmul_block_init<true>(2, w, 0, 1, m, kt);
    pack_untilize_dest_init<1, up>(16);
#ifdef NEMO_GDP_HALF
    half_untilize<up>();
#endif
#if defined(NEMO_W1_STALLS) && defined(TRISC_UNPACK)
    auto now = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    uint32_t wait[5] = {};
    auto timed_wait = [&](uint32_t q, uint32_t n, uint32_t id) {
        const uint32_t t = now();
        cb_wait_front(q, n);
        wait[id] += now() - t;
    };
#endif
    for (uint32_t start = 0; start < rows; start += 32 * m) {
#ifndef NEMO_CACHE_X
        cb_wait_front(2, m * 96);
#endif
#if !defined(NEMO_OVERLAP_X) && !defined(NEMO_PUBLISH_X)
        cb_reserve_back(16, m * up);
#endif
        for (uint32_t c = 0; c < up; c += columns_per_slice) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 96; k += chunk) {
#if defined(NEMO_W1_STALLS) && defined(TRISC_UNPACK)
                timed_wait(w, chunk, (k || c) ? 1 : 0);
#else
                cb_wait_front(w, chunk);
#endif
#ifdef NEMO_CACHE_X
                const uint32_t position = cache_position(k / chunk, get_arg_val<uint32_t>(2));
                const uint32_t input = activation_slot(position);
                const uint32_t offset = input == 18 ? (position - 1) * m * chunk : 0;
                if (c == 0 || input == 2) {
#if defined(NEMO_W1_STALLS) && defined(TRISC_UNPACK)
                    timed_wait(input, offset + m * chunk, (!k && !c) ? 4 : input == 2 ? 3 : 2);
#else
                    cb_wait_front(input, offset + m * chunk);
#endif
                }
#if defined(NEMO_W1_STALLS) && defined(TRISC_UNPACK)
                // Publish before the last pair of multiplies. BRISC reads
                // this line only after the final panel has been packed.
                // The final even-width panel omits one weight wait.
                if (start + 32 * m >= rows && c + columns_per_slice >= up && k + chunk == 96) {
                    auto p =
                        reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_local_cb_interface(51).fifo_rd_ptr << 4);
                    for (uint32_t j = 0; j < 4; ++j) {
                        p[112 + j] = wait[j];
                    }
                    p[121] = wait[4];
                }
#endif
                matmul_block_k<true>(input, w, offset, 0, 0, 0, 1, m, kt, chunk, 1);
#ifdef NEMO_PAIR_X
                if (c + 1 < up) {
                    cb_pop_front(w, chunk);
#if defined(NEMO_W1_STALLS) && defined(TRISC_UNPACK)
                    timed_wait(w, chunk, 1);
#else
                    cb_wait_front(w, chunk);
#endif
                    matmul_block_k<true>(input, w, offset, 0, m, 0, 1, m, kt, chunk, 1);
                }
#endif
#ifdef NEMO_AHEAD_X
                // A single K slice wraps back to the same CB52 base.
                if (input == 2 || (input == 52 && c + columns_per_slice >= up)) {
#else
                if (input == 2) {
#endif
                    cb_pop_front(input, m * chunk);
                }
#else
                matmul_block_k<true>(2, w, k, 0, 0, 0, 1, m, kt, chunk, 1);
#endif
                cb_pop_front(w, chunk);
            }
#if NEMO_GDP_HALF == 3
            nearest_history(m * (c + 1 < up ? columns_per_slice : 1));
#endif
            tile_regs_commit();
#if defined(NEMO_OVERLAP_X) || defined(NEMO_PUBLISH_X)
            if (!c) {
                cb_reserve_back(16, m * up);
            }
#endif
            tile_regs_wait();
            pack_untilize_dest<1, up>(16, m, c);
#ifdef NEMO_PAIR_X
            if (c + 1 < up) {
                pack_untilize_dest<1, up>(16, m, c + 1, m);
            }
#endif
            tile_regs_release();
        }
        cb_push_back(16, m * up);
#ifdef NEMO_CACHE_X
#ifndef NEMO_AHEAD_X
        cb_pop_front(52, m * chunk);
#endif
        cb_pop_front(18, 3 * m * chunk);
#else
        cb_pop_front(2, m * 96);
#endif
    }
    pack_untilize_uninit(16);
    if constexpr (get_compile_time_arg_val(5) == 2) {
        project_down<3, down, chunk>(rows);
    }
}
