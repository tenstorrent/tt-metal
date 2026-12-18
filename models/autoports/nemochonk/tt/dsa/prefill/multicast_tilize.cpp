// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "common.hpp"

void kernel_main() {
    using namespace pf;
    compute_kernel_hw_startup(SOURCE_RM, SOURCE_TILES);
    uint32_t pairs = 0;
    UNPACK(pairs = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(pairs = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(pairs = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    if (pairs) {
        tilize_init(SOURCE_RM, 4, SOURCE_TILES);
        for (uint32_t i = 0; i < pairs; ++i) {
            cb_wait_front(SOURCE_RM, 8);
            cb_reserve_back(SOURCE_TILES, 8);
            tilize_block(SOURCE_RM, 4, SOURCE_TILES, 0, 0);
            tilize_block(SOURCE_RM, 4, SOURCE_TILES, 4, 4);
            cb_push_back(SOURCE_TILES, 8);
            cb_pop_front(SOURCE_RM, 8);
        }
        tilize_uninit(SOURCE_RM, SOURCE_TILES);
    }
}
