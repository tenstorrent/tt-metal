// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t target_noc_x = get_arg(args::target_noc_x);
    uint32_t target_noc_y = get_arg(args::target_noc_y);
    uint32_t stream_id = get_arg(args::stream_id);
    uint32_t target_core_value = get_arg(args::target_core_value);
    uint32_t multicast_start_x = get_arg(args::multicast_start_x);
    uint32_t multicast_end_x = get_arg(args::multicast_end_x);
    uint32_t multicast_start_y = get_arg(args::multicast_start_y);
    uint32_t multicast_end_y = get_arg(args::multicast_end_y);
    uint32_t num_dests = get_arg(args::num_dests);

    Noc noc;
    Semaphore go_semaphore(sem::go);
    if (target_core_value) {
        // Clear the stream register and signal the other cores it's safe to send.
        NOC_STREAM_WRITE_REG(stream_id, STREAM_REMOTE_DEST_BUF_SIZE_REG_INDEX, 0);
        go_semaphore.set(1);
        go_semaphore.set_multicast(
            noc, multicast_start_x, multicast_start_y, multicast_end_x, multicast_end_y, num_dests);
    }

    go_semaphore.wait(1);

    // Write to stream register at `reg_addr` on core [target_noc_x, target_noc_y]
    uint32_t reg_addr = STREAM_REG_ADDR(stream_id, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE_REG_INDEX);
    uint64_t dest_addr = NOC_XY_ADDR(target_noc_x, target_noc_y, reg_addr);
    noc_inline_dw_write<InlineWriteDst::REG>(dest_addr, 1 << REMOTE_DEST_BUF_WORDS_FREE_INC);

    if (target_core_value) {
        while (target_core_value != (NOC_STREAM_READ_REG(stream_id, STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_REG_INDEX) &
                                     ((1 << REMOTE_DEST_WORDS_FREE_WIDTH) - 1))) {
        }
    }

    noc_async_writes_flushed();
    if (target_core_value) {
        noc_async_write_barrier();
    }
}
