// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 host-API version of watcher_asserts.cpp.
// Compiled only for TENSIX cores (BRISC / NCRISC / TRISC / DM). Ethernet and DRAM
// callers continue to use watcher_asserts.cpp via the legacy host API.

#include <cstdint>
#include "api/debug/assert.h"
#include "api/debug/ring_buffer.h"
#include "api/kernel_thread_globals.h"
#include "internal/firmware_common.h"
#include "watcher_test_helpers.h"
#include "experimental/kernel_args.h"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#endif

void kernel_main() {
    uint32_t a = get_arg(args::a);
    uint32_t b = get_arg(args::b);
    uint32_t assert_type = get_arg(args::assert_type);

#if defined(COMPILE_FOR_DM)
    // On Quasar all user DMs are launched; run only the one whose kernel-local
    // thread id matches the host-supplied target.
    constexpr uint32_t target_thread_id = get_arg(args::target_thread_id);
    if (get_my_thread_id() != target_thread_id) {
        return;
    }
#endif

#if (defined(UCK_CHLKC_UNPACK) and defined(TRISC0)) or (defined(UCK_CHLKC_MATH) and defined(TRISC1)) or       \
    (defined(UCK_CHLKC_PACK) and defined(TRISC2)) or (defined(UCK_CHLKC_ISOLATE_SFPU) and defined(TRISC3)) or \
    (defined(COMPILE_FOR_BRISC) or defined(COMPILE_FOR_NCRISC) or defined(COMPILE_FOR_DM))
    WATCHER_RING_BUFFER_PUSH(a);
    WATCHER_RING_BUFFER_PUSH(b);
#if defined(COMPILE_FOR_BRISC) or defined(COMPILE_FOR_NCRISC) or defined(COMPILE_FOR_DM)
    if (a == b) {
        // Signal completion to dispatcher before the assert hangs the kernel so the
        // dispatcher (and Device::close) can still make progress.
        signal_completion_before_hang();
    }
#else
#if defined(COMPILE_FOR_TRISC)
#if defined(ARCH_QUASAR)
    uint32_t hw_idx = internal_::get_hw_thread_idx();
    volatile tt_l1_ptr uint8_t* const trisc_run =
        &((tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE))->subordinate_sync.map[hw_idx];
#else
    volatile tt_l1_ptr uint8_t* const trisc_run =
        &((tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE))
             ->subordinate_sync.map[COMPILE_FOR_TRISC + 1];  // first entry is for NCRISC
#endif
    *trisc_run = RUN_SYNC_MSG_DONE;
#endif
#endif
    ASSERT(a != b, static_cast<debug_assert_type_t>(assert_type));
#endif
}
