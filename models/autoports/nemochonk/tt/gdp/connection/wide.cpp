// SPDX-License-Identifier: Apache-2.0
#include "wide.hpp"
#ifdef NEMO_MIX_BETWEEN
#include "between.hpp"
#endif
#ifdef NEMO_HELPER_DOWN
#include "api/compute/pack_untilize.h"
#include "../projection/down.hpp"
#endif

#ifndef NEMO_GDP_AHEAD
#define NEMO_GDP_AHEAD 384
#endif

void kernel_main() {
#ifndef NEMO_MIX_BETWEEN
    const uint32_t count = get_arg_val<uint32_t>(9);
#endif
#ifdef NEMO_GDP_STREAM
    // Use the same CB3 for both phases, keeping the mix and combine
    // invocations in lockstep with the rows issued by io.cpp.
#ifndef NEMO_MIX_BETWEEN
    uint32_t entered = 0;
#endif
    cb_wait_front(gamma_w, 3);
    cb_wait_front(scaler, 1);
#else
    if constexpr (get_compile_time_arg_val(0)) {
        cb_wait_front(gamma_w, 3);
        cb_wait_front(scaler, 1);
        for (uint32_t i = 0; i < count; ++i) {
            mix();
        }
        cb_pop_front(gamma_w, 3);
        cb_pop_front(scaler, 1);
    }
#endif
    if constexpr (get_compile_time_arg_val(1)) {
#ifdef NEMO_MIX_BETWEEN
        static_assert(get_compile_time_arg_val(0) && NEMO_GDP_AHEAD == 384);
        mix_between_rows(
            [](uint32_t) {
                for (uint32_t i = 0; i < 2; ++i) {
                    mix();
                }
            },
            [](bool last) {
                compute_kernel_hw_startup<SrcOrder::Reverse>(15, 19, 17);
                project_down<15, 3, 12>(64, last);
            },
            [](uint32_t) {
                compute_kernel_hw_startup(received, res, out);
                combine();
            });
#else
#if defined(NEMO_HELPER_DOWN) || defined(NEMO_GDP_STREAM)
        const uint32_t rows = get_arg_val<uint32_t>(10);
#else
        constexpr uint32_t rows = 64;
#endif
#ifdef NEMO_WAVE128
        constexpr uint32_t wave = 128;
#elif defined(NEMO_LAGGED_OUTPUT)
        constexpr uint32_t wave = 64;
#else
        const uint32_t wave = rows;
#endif
#ifdef DSA_FIRST_256
        // All twelve mixes above belong to the next 384-row window.
        // Only the preceding eight rows per helper have TP arrivals.
        static_assert(get_compile_time_arg_val(0) && get_compile_time_arg_val(2) == 32);
        constexpr uint32_t combines = 256 / 32;
#else
        const auto combines = count;
#endif
        uint32_t consumed = 0;
        for (uint32_t start = 0; start < rows; start += wave) {
            bool last = start + wave >= rows;
#ifdef NEMO_GDP_STREAM
            for (; entered < count && entered < (start + NEMO_GDP_AHEAD + wave) / 32; ++entered) {
                mix();
            }
#endif
#ifdef NEMO_HELPER_DOWN
            compute_kernel_hw_startup<SrcOrder::Reverse>(15, 19, 17);
            project_down<15, 3, 12>(last ? rows - start : wave, last);
#endif
            // Consume the previous panels while fabric sends this one.
            // The last iteration also drains the partial final panel.
#ifdef NEMO_GDP_EXTRA_LAG
            const uint32_t published = start > NEMO_GDP_EXTRA_LAG ? start - NEMO_GDP_EXTRA_LAG : 0;
            const uint32_t end = last ? combines : published / 32;
#else
            const uint32_t end = last ? combines : start / 32;
#endif
            if (consumed < end) {
                compute_kernel_hw_startup(received, res, out);
                for (; consumed < end; ++consumed) {
                    combine();
                }
            }
        }
#endif
    }
#ifdef NEMO_GDP_STREAM
    cb_pop_front(gamma_w, 3);
    cb_pop_front(scaler, 1);
#endif
}
