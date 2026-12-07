// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    auto* word = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(get_arg(args::sem_addr)));
    auto* lock_word = word + 16;
    const uint32_t increment_times = get_arg(args::increment_times);

#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
    if (get_my_thread_id() == 0u) {
        invalidate_l2_cache_line(reinterpret_cast<uintptr_t>(word));
        invalidate_l2_cache_line(reinterpret_cast<uintptr_t>(lock_word));
        __atomic_store_n(lock_word, 0u, __ATOMIC_RELAXED);
    }
    sync_threads();
#endif

    for (uint32_t i = 0; i < increment_times; i++) {
        for (;;) {
            while (__atomic_load_n(word, __ATOMIC_RELAXED) == 0) {
            }
            while (__atomic_exchange_n(lock_word, 1u, __ATOMIC_ACQUIRE) != 0) {
            }
            if (__atomic_load_n(word, __ATOMIC_RELAXED) != 0) {
                __atomic_fetch_add(word, static_cast<uint32_t>(0u - 1u), __ATOMIC_RELEASE);
                __atomic_store_n(lock_word, 0u, __ATOMIC_RELEASE);
                break;
            }
            __atomic_store_n(lock_word, 0u, __ATOMIC_RELEASE);
        }
    }

#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)
    flush_l2_cache_line(reinterpret_cast<uintptr_t>(word));
#endif
}
