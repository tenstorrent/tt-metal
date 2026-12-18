// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "common.hpp"

void kernel_main() {
    using namespace pf;
    compute_kernel_hw_startup(SOURCE_RM, SOURCE_TILES);
    uint32_t count = 0;
    UNPACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    if (count) {
        tilize_init(SOURCE_RM, 4, SOURCE_TILES);
        for (uint32_t i = 0; i < count; ++i) {
#ifdef STRIPED_PAGES
            // The page count on any one port can be odd.
            cb_wait_front(SOURCE_RM, 4);
            cb_reserve_back(SOURCE_TILES, 4);
            tilize_block(SOURCE_RM, 4, SOURCE_TILES, 0, 0);
            cb_push_back(SOURCE_TILES, 4);
            cb_pop_front(SOURCE_RM, 4);
#else
            cb_wait_front(SOURCE_RM, 8);
            cb_reserve_back(SOURCE_TILES, 8);
            tilize_block(SOURCE_RM, 4, SOURCE_TILES, 0, 0);
            tilize_block(SOURCE_RM, 4, SOURCE_TILES, 4, 4);
            cb_push_back(SOURCE_TILES, 8);
            cb_pop_front(SOURCE_RM, 8);
#endif
        }
        tilize_uninit(SOURCE_RM, SOURCE_TILES);
    }
}
