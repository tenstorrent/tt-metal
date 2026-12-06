// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/debug/assert.h"
#include "api/debug/ring_buffer.h"
#include "internal/firmware_common.h"
#include "watcher_test_helpers.h"
#include "api/compile_time_args.h"

/*
 * A test for the assert feature.
*/

void kernel_main() {
    uint32_t a = get_arg_val<uint32_t>(0);
    uint32_t b = get_arg_val<uint32_t>(1);
    uint32_t assert_type = get_arg_val<uint32_t>(2);

    WATCHER_RING_BUFFER_PUSH(a);
    WATCHER_RING_BUFFER_PUSH(b);
    //For Erisc do a dummy increment since there is no worker kernel that would increment dispatch message addr to signal compute kernel completion.
    if (a == b) {
        //We will assert later. This kernel will hang.
        //Need to signal completion to dispatcher before hanging so that
        //Dispatcher Kernel is able to finish.
        //Device Close () requires fast dispatch kernels to finish.
        volatile tt_l1_ptr go_msg_t* go_message_in = GET_MAILBOX_ADDRESS_DEV(go_messages[0].slot[0]);

        // Signal completion to dispatcher before assert hangs the kernel
        // SD signaling: IDLE_ERISC, DRISC, and dispatch-engine DMs require RUN_MSG_DONE
#if defined(COMPILE_FOR_IDLE_ERISC) or defined(COMPILE_FOR_DRISC) or defined(COMPILE_FOR_DISPATCH_ENGINE)
        go_message_in->signal = RUN_MSG_DONE;
#else
        // FD: ACTIVE_ETH notifies dispatcher via NOC
        signal_completion_before_hang();
#endif
    }
    ASSERT(a != b, static_cast<debug_assert_type_t>(assert_type));
}
