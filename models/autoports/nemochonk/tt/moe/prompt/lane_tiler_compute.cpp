// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"

void kernel_main() {
    uint32_t n;
    UNPACK(n = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(n = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(n = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    if (n) {
        compute_kernel_hw_startup(25, 25, 16);
        fast_tilize_init_with_dt<true>(25, 24, 16);
        for (uint32_t g = 0; g < n; ++g) {
            cb_wait_front(25, 24);
            cb_reserve_back(16, 24);
            fast_tilize_block<true>(25, 24, 16);
            cb_push_back(16, 24);
            cb_pop_front(25, 24);
        }
        fast_tilize_uninit<true>(25, 16, 24);
    }
}
