// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// MEASUREMENT ONLY (mcast_bench.py): a sender multicasts n pieces of `size` bytes from its L1 into a rectangle's L1
// (slot i % slots of CB 1 there), zone "MC" around the whole stream including the final acknowledgement.
// args: 0 n, 1 size, 2 slots, 3 flags (1 posted, 2 linked groups), 4 depth (acked mode: pieces in flight before
// waiting for the oldest's acks; 0 no gating), 5 link group, 6 rectangle NOC corners (x0 << 24 | y0 << 16 | x1 << 8
// | y1, already in this NoC's order), 7 destinations, 8 unicast (1: get_noc_addr of corner 0, no multicast)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0), size = get_arg_val<uint32_t>(1), slots = get_arg_val<uint32_t>(2);
    const uint32_t flags = get_arg_val<uint32_t>(3), depth = get_arg_val<uint32_t>(4), group = get_arg_val<uint32_t>(5);
    const uint32_t c = get_arg_val<uint32_t>(6), ndst = get_arg_val<uint32_t>(7), uni = get_arg_val<uint32_t>(8);
    const bool posted = (flags & 1) != 0, linked = (flags & 2) != 0;
    const uint32_t x0 = c >> 24, y0 = (c >> 16) & 0xFF, x1 = (c >> 8) & 0xFF, y1 = c & 0xFF;
    const uint32_t src = get_write_ptr(tt::CBIndex::c_0), dst = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t word = get_write_ptr(tt::CBIndex::c_2);
    uint32_t target[64] = {0};
    {
        DeviceZoneScopedN("MC");
        for (uint32_t i = 0; i < n; ++i) {
            if (!posted && depth != 0 && i >= depth) {  // (acked: at most `depth` pieces unacknowledged)
                while (int32_t(NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED) - target[(i - depth) % 64]) <
                       0) {
                }
            }
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            }
            const uint32_t d = dst + (i % slots) * size;
            if (uni) {
                ncrisc_noc_fast_write_any_len<noc_mode>(
                    noc_index,
                    write_cmd_buf,
                    src,
                    get_noc_addr(x0, y0, d),
                    size,
                    NOC_UNICAST_WRITE_VC,
                    false,
                    false,
                    1,
                    true,
                    posted);
            } else {
                const bool link = linked && (i + 1) % group != 0 && i + 1 < n;
                ncrisc_noc_fast_write_any_len<noc_mode>(
                    noc_index,
                    write_cmd_buf,
                    src,
                    get_noc_multicast_addr(x0, y0, x1, y1, d),
                    size,
                    NOC_MULTICAST_WRITE_VC,
                    true,
                    link,
                    ndst,
                    true,
                    posted);
            }
            target[i % 64] = noc_nonposted_writes_acked[noc_index];
        }
        // (the end: a non-posted 16 B write behind the stream, same path / VC, and every acknowledgement)
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        if (uni) {
            noc_async_write(word, get_noc_addr(x0, y0, word), 16);
        } else {
            ncrisc_noc_fast_write_any_len<noc_mode>(
                noc_index,
                write_cmd_buf,
                word,
                get_noc_multicast_addr(x0, y0, x1, y1, word),
                16,
                NOC_MULTICAST_WRITE_VC,
                true,
                false,
                ndst,
                true,
                false);
        }
        noc_async_write_barrier();
        if (posted) {
            noc_async_posted_writes_flushed();
        }
    }
}
