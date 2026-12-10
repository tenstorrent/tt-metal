// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 kernel (DataflowBuffer bindings d0..d31, semaphore bindings, named compile-time args, one positional
// runtime arg per DFB with the address of its output buffer).
// Wormhole/Blackhole only: the non-blocking DataflowBuffer calls it checks are not implemented for Quasar.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"

#include <cstddef>
#include <cstdint>
#include <array>

// The DFBs of this kernel, in the order the host declared them.
#define DFB_ID(n) static_cast<uint16_t>(dfb::d##n)
static constexpr std::array<uint16_t, 32> dfb_ids = {
    DFB_ID(0),  DFB_ID(1),  DFB_ID(2),  DFB_ID(3),  DFB_ID(4),  DFB_ID(5),  DFB_ID(6),  DFB_ID(7),
    DFB_ID(8),  DFB_ID(9),  DFB_ID(10), DFB_ID(11), DFB_ID(12), DFB_ID(13), DFB_ID(14), DFB_ID(15),
    DFB_ID(16), DFB_ID(17), DFB_ID(18), DFB_ID(19), DFB_ID(20), DFB_ID(21), DFB_ID(22), DFB_ID(23),
    DFB_ID(24), DFB_ID(25), DFB_ID(26), DFB_ID(27), DFB_ID(28), DFB_ID(29), DFB_ID(30), DFB_ID(31)};
#undef DFB_ID

/*
 * This kernel enumerates over all the DFBs and pushes a page at a time. For every page, it checks to see if the
 * non-blocking call to `pages_reservable_at_back` to get the result. It stores the result for the element
 * corresponding to that iteration index, into the output buffer associated with that DFB. The buffer can
 * later be readback by host for comparison and checking.
 */
void kernel_main() {
    constexpr int32_t n_dfbs = get_arg(args::n_dfbs);
    constexpr int32_t n_pages = get_arg(args::n_pages);
    static_assert(n_dfbs <= static_cast<int32_t>(dfb_ids.size()));

    Semaphore master_sem(sem::master_sem);
    Semaphore subordinate_sem(sem::subordinate_sem);

    std::array<uint32_t, n_dfbs> output_buffer_addrs;
    for (size_t i = 0; i < n_dfbs; i++) {
        output_buffer_addrs[i] = get_vararg(i);
    }

    auto get_idx = [n_pages](size_t i, size_t j) -> size_t { return i * n_pages + j; };

    for (int32_t i = 0; i < n_dfbs; i++) {
        DataflowBuffer dfb(dfb_ids[i]);
        auto* const output_buffer = reinterpret_cast<uint8_t*>(output_buffer_addrs[i]);
        for (int32_t j = 0; j < n_pages; j++) {
            if (j > 0) {
                // Induce some memory load to the DFB, indicating that fewer pages are available
                // for reservation (writer) and that more are available for popping (reader)
                dfb.reserve_back(j);
                dfb.push_back(j);
            }

            master_sem.up(1);
            subordinate_sem.down(1);
            for (int32_t k = 0; k < n_pages; k++) {
                bool result = dfb.pages_reservable_at_back(k);
                output_buffer[get_idx(j, k)] = static_cast<uint8_t>(result);
            }

            // Notify that reader can expect the appropriate number of pages to be available
            master_sem.up(1);
            subordinate_sem.down(1);

            // snap back to alignment
            if (j > 0) {
                dfb.reserve_back(n_pages - j);
                dfb.push_back(n_pages - j);
            }
        }
    }
}
