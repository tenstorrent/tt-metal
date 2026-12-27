// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_read.hpp"

#if defined(PIPE_POST) || (PROMPT_DUAL & 2)
#include "prompt_write.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
#if !defined(PIPE_POST) && !(PROMPT_DUAL & 2)
    if (core >= 84) {
        return;
    }
#endif
#if PROMPT_DUAL & 2
    const uint32_t cb2 = get_write_ptr(2);
#endif
    for (uint32_t group = 0; group < GROUPS; ++group) {
#ifdef POST
#ifdef PARTIAL_ONLY
        column(2, get_arg_val<uint32_t>(3), core + group * 336, 84);
#else
        if (core < 32) {
#ifdef SPLIT_PROMPT
            // Each 32-token block has 32 high columns, then 32 low.
            column(49, get_arg_val<uint32_t>(3), core + group * 256, 32, 8);
#else
            column(49, get_arg_val<uint32_t>(3), core + group * 128, 32);
#endif
        }
#if !(WIDE_PREFETCH & 1)
        if (core < 84 && !group) {
            column(3, get_arg_val<uint32_t>(2), core, 84, DENSE_PLANES * 32);
        }
#endif
#endif
        if (core < 84) {
#if WIDE_PREFETCH & 2
            // The relay uses writes and atomics only. Finish the four
            // residual reads after all workers have their K columns.
            static_assert(PIPE_POST && FP32_INPUT && (WIDE_RETURN == 3 || WIDE_RETURN == 4));
            column<4096, true>(35, get_arg_val<uint32_t>(1), core + group * 336, 84);
#else
            input(35, core, group);
#endif
        }
#ifdef PIPE_POST
        // Gather group g+1 while the writer exchanges group g. All
        // workers participate in the local delivery barriers.
        gather<49, 32>(core);
#if WIDE_PREFETCH & 2
        if (core < 84) {
            noc_async_read_barrier();
            cb_push_back(35, 4);
        }
#endif
#endif
#else
        if (core < 84) {
#if PROMPT_PHASE & 1
            if (!group) {
                // The first residual read barrier also retires gamma.
                const InterleavedAddrGen<true> scale = {
                    .bank_base_address = get_arg_val<uint32_t>(3), .page_size = 2048};
                cb_reserve_back(1, 1);
                noc_async_read_page(core, scale, get_write_ptr(1));
            }
#endif
            input(49, core, group);
            if (!group) {
#if PROMPT_PHASE & 1
                cb_push_back(1, 1);
#else
                column(1, get_arg_val<uint32_t>(3), core, 84, 1);
#endif
                if (core < WIDTH) {
#if PROMPT_PHASE & 2
                    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
                    noc_semaphore_wait(ready, 1);
                    noc_semaphore_set(ready, 0);
#endif
#if PROMPT_PHASE & 4
#ifdef PROMPT_SPAN
                    constexpr uint32_t depth = PROMPT_SPAN;
#else
                    constexpr uint32_t depth = 21;
#endif
                    for (uint32_t k = 0; k < 84; k += depth) {
                        column(3, get_arg_val<uint32_t>(2), core + k * WIDTH, WIDTH, depth);
                    }
#else
                    column(3, get_arg_val<uint32_t>(2), core, WIDTH, DENSE_PLANES * 84);
#endif
                }
            }
        }
#if PROMPT_DUAL & 2
        prompt_relay::gather<true>(core, group, cb2);
#endif
#endif
    }
}
