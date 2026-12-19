// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "common.hpp"
#ifdef NEMO_SPLIT_FEED
#include "split_feed.hpp"
#endif
#ifdef DSA_TAIL_SIX
#include "overlay/matrix.hpp"
#endif

void kernel_main() {
    using namespace pf;
#if defined(DUAL_RING) && !defined(STRIPED_PAGES)
    compute_kernel_hw_startup(EVEN_RM, EVEN_TILES);
#elif defined(DSA_TAIL_SIX)
    // Both phases use the same full 32x32 BF16 format on both sources.
    compute_kernel_hw_startup<SrcOrder::Reverse>(48, 49, 50);
#else
    compute_kernel_hw_startup(SOURCE_RM, SOURCE_TILES);
#endif
    uint32_t count = 0;
    UNPACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(count = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    if (count) {
#if defined(DUAL_RING) && !defined(STRIPED_PAGES)
        // All four circular buffers use full BF16 tiles. Both inputs
        // have the same 32 x 128 layout and use the same tilizer.
        tilize_init(EVEN_RM, 4, EVEN_TILES);
        for (uint32_t i = 0; i < count; ++i) {
            const bool odd = (i / RING_PAIRS) % 2;
            const auto src = odd ? ODD_RM : EVEN_RM;
            const auto dst = odd ? ODD_TILES : EVEN_TILES;
            cb_wait_front(src, 8);
            cb_reserve_back(dst, 8);
            tilize_block(src, 4, dst, 0, 0);
            tilize_block(src, 4, dst, 4, 4);
            cb_push_back(dst, 8);
            cb_pop_front(src, 8);
        }
        tilize_uninit(EVEN_RM, EVEN_TILES);
#else
#ifdef NEMO_SPLIT_FEED
        const split_feed::Plan plan(get_arg_val<uint32_t>(0), count * 2);
#endif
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
#ifdef NEMO_SPLIT_FEED
            const auto input = plan.source(i);
#else
            constexpr auto input = SOURCE_RM;
#endif
            cb_wait_front(input, 8);
            cb_reserve_back(SOURCE_TILES, 8);
            tilize_block(input, 4, SOURCE_TILES, 0, 0);
            tilize_block(input, 4, SOURCE_TILES, 4, 4);
            cb_push_back(SOURCE_TILES, 8);
            cb_pop_front(input, 8);
#endif
        }
        tilize_uninit(SOURCE_RM, SOURCE_TILES);
#endif
    }
#ifdef DSA_TAIL_SIX
    side::project<32, 4, 8, 48, 49, 50, 51>();
#endif
}
