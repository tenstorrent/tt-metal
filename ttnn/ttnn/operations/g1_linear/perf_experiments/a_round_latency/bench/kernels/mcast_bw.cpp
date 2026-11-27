// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Stage 1 capability probe (a_round_latency): how fast can ONE core land `nbytes` on every core of the
// 110-core rectangle, by mechanism? Raw NoC (no helper): the knobs below (packet size, posted, linked,
// which NoC, two concurrent senders) are exactly what the helper's SenderPipe::send() fixes.
//
// Each iteration: multicast `nbytes` (in `chunk` packets) + a 4 B flag write (non-posted, so its acks prove
// every destination has the payload: same VC, in order), then a full write barrier. Per-iteration and total
// elapsed cycles are written to this sender's output page.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t nbytes = get_compile_time_arg_val(0);
    constexpr uint32_t iters = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2);
    constexpr bool posted = get_compile_time_arg_val(3) != 0;
    constexpr bool linked = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t num_dests = get_compile_time_arg_val(5);
    constexpr uint32_t offset = get_compile_time_arg_val(6);
    constexpr uint32_t cb = get_compile_time_arg_val(7);
    constexpr uint32_t flag_off = get_compile_time_arg_val(8);
    constexpr uint32_t start_delay = get_compile_time_arg_val(9);
    // split0: this BRISC also carries `split0` bytes of the payload on NoC0 (cmd buf 2, the write-reg buffer),
    // interleaved packet by packet with its NoC1 packets.
    constexpr uint32_t split0 = get_compile_time_arg_val(11);

    const uint32_t sx = get_arg_val<uint32_t>(0);
    const uint32_t sy = get_arg_val<uint32_t>(1);
    const uint32_t ex = get_arg_val<uint32_t>(2);
    const uint32_t ey = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t out_page = get_arg_val<uint32_t>(5);
    const uint32_t sx0 = get_arg_val<uint32_t>(6);
    const uint32_t sy0 = get_arg_val<uint32_t>(7);
    const uint32_t ex0 = get_arg_val<uint32_t>(8);
    const uint32_t ey0 = get_arg_val<uint32_t>(9);

    const uint32_t base = get_write_ptr(cb);
    const uint32_t src = base + offset;
    const uint32_t flag = base + flag_off;
    volatile tt_l1_ptr uint32_t* flagp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag);
    // scratch for the timestamps: the word after the flag
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag + 64);

    riscv_wait(start_delay);
    const uint32_t t0 = get_timestamp_32b();
    for (uint32_t it = 0; it < iters; ++it) {
        const uint32_t a = get_timestamp_32b();
        for (uint32_t off = 0; off < nbytes; off += chunk) {
            const uint32_t len = (nbytes - off) < chunk ? (nbytes - off) : chunk;
            if constexpr (split0 > 0) {
                const uint32_t o0 = nbytes + off;
                if (off < split0) {
                    const uint64_t d0 = get_noc_multicast_addr(sx0, sy0, ex0, ey0, src + o0, 0);
                    while (!noc_cmd_buf_ready(0, BRISC_WR_REG_CMD_BUF));
                    ncrisc_noc_fast_write<DM_DEDICATED_NOC>(
                        0,
                        BRISC_WR_REG_CMD_BUF,
                        src + o0,
                        d0,
                        len,
                        NOC_MULTICAST_WRITE_VC,
                        true,
                        linked,
                        num_dests,
                        true,
                        posted);
                }
            }
            const uint64_t dst = get_noc_multicast_addr(sx, sy, ex, ey, src + off);
            while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
            ncrisc_noc_fast_write<DM_DEDICATED_NOC>(
                noc_index,
                write_cmd_buf,
                src + off,
                dst,
                len,
                NOC_MULTICAST_WRITE_VC,
                true,
                linked,
                num_dests,
                true,
                posted);
        }
        *flagp = it + 1;
        noc_semaphore_set_multicast(flag, get_noc_multicast_addr(sx, sy, ex, ey, flag), num_dests, false);
        if constexpr (split0 > 0) {
            noc_semaphore_set_multicast(flag, get_noc_multicast_addr(sx0, sy0, ex0, ey0, flag, 0), num_dests, false, 0);
            noc_async_write_barrier(0);
            if constexpr (posted) {
                noc_async_posted_writes_flushed(0);
            }
        }
        noc_async_write_barrier();
        if constexpr (posted) {
            noc_async_posted_writes_flushed();
        }
        ts[2 + it] = get_timestamp_32b() - a;
    }
    ts[0] = get_timestamp_32b() - t0;
    ts[1] = t0;
    const auto out = TensorAccessor(TensorAccessorArgs<12>(), out_addr, 128);
    noc_async_write(flag + 64, out.get_noc_addr(out_page), 128);
    noc_async_write_barrier();
}
