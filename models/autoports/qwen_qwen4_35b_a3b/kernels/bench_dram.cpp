// SPDX-License-Identifier: Apache-2.0
// DRAM read microbenchmark (tests/bench_dram.py): each enabled DM RISC streams nbytes from one DRAM bank into an L1
// ring, in blocks of blk bytes sent as packets of pkt bytes, with up to depth blocks in flight (one transaction id
// per block, the MoE ReadPipe pattern), or (mode 1) one noc_async_read per block + full read barrier.
// Per-RISC runtime args: [0] core idx, [1] enable, [2] bank, [3] bank offset, [4] nbytes, [5] blk, [6] pkt,
// [7] depth, [8] noc (0, 1; 2 = alternate per block), [9] ring L1 offset from cb_buf, [10] ring bytes, [11] mode.
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_ts = NCT("cb_ts"), cb_buf = NCT("cb_buf");

#if defined(DM)
FORCE_INLINE void q4_exit_barrier() {
    noc_async_full_barrier(0);
    noc_async_full_barrier(1);
}

FORCE_INLINE void stream() {
    const uint32_t en = get_arg_val<uint32_t>(1);
    if (!en) {
        return;
    }
    const uint32_t bank = get_arg_val<uint32_t>(2), off = get_arg_val<uint32_t>(3), nbytes = get_arg_val<uint32_t>(4);
    const uint32_t blk = get_arg_val<uint32_t>(5), pkt = get_arg_val<uint32_t>(6), depth = get_arg_val<uint32_t>(7);
    const uint32_t nsel = get_arg_val<uint32_t>(8), ring0 = get_write_ptr(cb_buf) + get_arg_val<uint32_t>(9);
    const uint32_t ring_end = ring0 + get_arg_val<uint32_t>(10), mode = get_arg_val<uint32_t>(11);
    const uint32_t base = get_common_arg_val<uint32_t>(0);
    uint32_t wr = ring0;
    stamp<cb_ts>(0);
    if (mode == 1) {
        for (uint32_t o = 0; o < nbytes; o += blk) {
            const uint8_t nc = nsel == 2 ? uint8_t((o / blk) & 1) : uint8_t(nsel);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, base + off + o, nc), wr, blk, nc);
            noc_async_read_barrier(nc);
            wr += blk;
            if (wr + blk > ring_end) {
                wr = ring0;
            }
        }
    } else {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, 0);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, 1);
        uint8_t ncs[16];
        uint32_t issued = 0, retired = 0;
        for (uint32_t o = 0; o < nbytes; o += blk) {
            if (issued - retired == depth) {
                noc_async_read_barrier_with_trid((retired % depth) + 1, ncs[retired % depth]);
                retired++;
            }
            const uint8_t nc = nsel == 2 ? uint8_t(issued & 1) : uint8_t(nsel);
            const uint32_t trid = (issued % depth) + 1;
            ncs[issued % depth] = nc;
            const uint64_t src = get_noc_addr_from_bank_id<true>(bank, base + off + o, nc);
            noc_async_read_set_trid(trid, nc);
            noc_async_read_one_packet_set_state(src, pkt, 0, nc);
            for (uint32_t p = 0; p < blk; p += pkt) {
                noc_async_read_one_packet_with_state_with_trid((uint32_t)src, p, wr + p, trid, nc);
            }
            issued++;
            wr += blk;
            if (wr + blk > ring_end) {
                wr = ring0;
            }
        }
        while (retired < issued) {
            noc_async_read_barrier_with_trid((retired % depth) + 1, ncs[retired % depth]);
            retired++;
        }
        noc_async_read_set_trid(0, 0);
        noc_async_read_set_trid(0, 1);
    }
    stamp<cb_ts>(1);
}
#endif

void kernel_main() {
#if defined(DM)
    stream();
    q4_exit_barrier();
    ts_flush<cb_ts>(get_common_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
    q4_exit_barrier();
#endif
}
