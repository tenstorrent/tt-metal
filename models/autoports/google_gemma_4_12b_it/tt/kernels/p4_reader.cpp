// SPDX-License-Identifier: Apache-2.0
// Post-attention worker weight streamer (NCRISC). Streams this worker's O, gate/up and down slices (tiles in
// consumption order, see post_attn.py) from its DRAM bank into one ring CB, several blocks in flight (trids).
// The three stages form one continuous stream: reads of the next stage's weights run while compute waits for
// the all-reduce / norm exchanges, bounded only by the ring size.
//
// Compile-time args: cb_w, block_tiles, tile_bytes, page_bytes, pages_per_block, num_bufs
// Runtime args: bank_id, vc, then nseg, then per segment: addr (byte address inside the bank), num_blocks
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t pages_per_block = get_compile_time_arg_val(4);
    constexpr uint32_t num_bufs = get_compile_time_arg_val(5);
    constexpr uint32_t block_bytes = block_tiles * tile_bytes;
    static_assert(page_bytes * pages_per_block == block_bytes, "block must be whole pages");
    static_assert(num_bufs >= 2 && num_bufs <= 15, "trid range");

    uint32_t a = 0;
    const uint32_t bank_id = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t nseg = get_arg_val<uint32_t>(a++);

    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    auto& iface = get_local_cb_interface(cb_w);
    const uint32_t cb_base = iface.fifo_limit - iface.fifo_size;
    const uint32_t cb_end = cb_base + num_bufs * block_bytes;
    uint32_t wr = get_write_ptr(cb_w);

    // Global block counters across segments so trids and the ring stay continuous.
    uint32_t issued = 0, pushed = 0, total = 0;
    uint32_t seg_addr[4], seg_blocks[4];
    for (uint32_t s = 0; s < nseg; ++s) {
        seg_addr[s] = get_arg_val<uint32_t>(a++);
        seg_blocks[s] = get_arg_val<uint32_t>(a++);
        total += seg_blocks[s];
    }
    uint32_t seg = 0, seg_issued = 0, src_off = 0;
    uint64_t base = get_noc_addr_from_bank_id<true>(bank_id, seg_addr[0]);
    noc_async_read_one_packet_set_state<true>(base, page_bytes, vc);

#ifdef P4_PROF
    constexpr uint32_t cb_prof = get_compile_time_arg_val(6);
    volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_prof));
    prof[32] = get_timestamp_32b();
    uint32_t seg_end_block = seg_blocks[0], pseg = 0;
    uint32_t stall = 0;
#endif
    while (pushed < total) {
        while (issued < total && issued - pushed < num_bufs - 1) {
            if (seg_issued == seg_blocks[seg]) {
                ++seg;
                seg_issued = 0;
                src_off = 0;
                base = get_noc_addr_from_bank_id<true>(bank_id, seg_addr[seg]);
                // all in-flight reads use explicit (base, offset): re-arm the state for the new base
                noc_async_read_one_packet_set_state<true>(base, page_bytes, vc);
            }
#ifdef P4_PROF
            const uint32_t ts = get_timestamp_32b();
            cb_reserve_back(cb_w, block_tiles * (issued - pushed + 1));
            stall += get_timestamp_32b() - ts;
#else
            cb_reserve_back(cb_w, block_tiles * (issued - pushed + 1));
#endif
            const uint32_t trid = (issued % num_bufs) + 1;
            noc_async_read_set_trid(trid);
            for (uint32_t p = 0; p < pages_per_block; ++p) {
                noc_async_read_one_packet_with_state_with_trid(base, src_off, wr, trid);
                src_off += page_bytes;
                wr += page_bytes;
            }
            if (wr >= cb_end) {
                wr = cb_base;
            }
            ++issued;
            ++seg_issued;
        }
        const uint32_t trid = (pushed % num_bufs) + 1;
        noc_async_read_barrier_with_trid(trid);
        cb_push_back(cb_w, block_tiles);
        ++pushed;
#ifdef P4_PROF
        if (pushed == seg_end_block) {
            prof[33 + pseg] = get_timestamp_32b();
            prof[40 + pseg] = stall;
            ++pseg;
            if (pseg < nseg) {
                seg_end_block += seg_blocks[pseg];
            }
        }
#endif
    }
#ifdef P4_PROF
    prof[63] = 0xabcd1234u;
#endif
}
