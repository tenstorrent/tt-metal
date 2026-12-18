// SPDX-License-Identifier: Apache-2.0
// CAL-1 role probe (DESIGN §2.57 item 5): clk_feed.cpp plus one extra activity per K block, on calibrate.cpp's program
// factory (same compile / runtime args; the role by the defines calibrate.cpp sets from CalibrateOptions::role).
//   ROLE 0: none (= clk_feed.cpp)
//   ROLE 1: DRAM, tile pages: XB bytes per block as RB-byte reads of the activation tensor's pages (banks rotating)
//   ROLE 2: DRAM, strips: XB bytes per block as RB-byte contiguous reads inside one bank of the activation tensor (its
//           8 pages per bank are contiguous: 16 KB of bf16)
//   ROLE 3: NoC, near: XB bytes per block from the L1 of the core one row up in this column (NoC0: the data travel 1 hop)
//   ROLE 4: NoC, far: the same from the core one row down (NoC0: the data travel around the y ring, ~11 hops)
//   ROLE 5: duty: each block is pushed no earlier than DCYC wall cycles after the previous one (the FPU starved)
//   ROLE 6 / 7 (CAL2-6): the first core of each row / column (rt 13 = 1) multicasts XB bytes per block from its activation
//           CB to the scratch area of the rest of its row / column (rt 14..17: the destination rectangle, translated
//           start / end; rt 18: the count), RB-byte commands on NoC0, acked (L1 only), barrier before the next block's
// Reads are NoC0 (this RISC's NoC), <= 16 KB per command, bank-id addressing (tt-metal's NoC0 door table, as the
// fills), landing in a scratch area at SCR (1 MiB: above the probe's CBs; the probe process allocates no L1 buffer).
// They are issued after a block is pushed and completed (barrier) before the next block's reads: the compute is not
// stalled while the reads take less than a block. No DRAM writes (ROLE 6 / 7 write L1 scratch only). Fabric off, single
// die: no response-VC exposure. One RISC per NoC (this one NoC0, the drain NoC1); no linked multicast.
// rt: 0 active 1 npass 2 nb 3 ablk 4 wblk 5 nslot0 6 nslot1 7 a_addr 8 w_addr 9 a_ps 10 w_ps 11 a_ntiles 12 w_ntiles
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

#ifndef ROLE
#define ROLE 0
#endif
#ifndef XB
#define XB 0
#endif
#ifndef RB
#define RB 2048
#endif
#ifndef DCYC
#define DCYC 0
#endif
[[maybe_unused]] constexpr uint32_t SCR = 0x100000;

inline void fill(uint32_t cb, uint32_t n, uint32_t base, uint32_t ps, uint32_t first, uint32_t ntiles) {
    uint32_t l1 = get_write_ptr(cb);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t t = (first + i) % ntiles;
        noc_async_read(get_noc_addr_from_bank_id<true>(t % 8, base + (t / 8) * ps), l1 + i * ps, ps);
    }
    noc_async_read_barrier();
}

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    const uint32_t npass = get_arg_val<uint32_t>(1), nb = get_arg_val<uint32_t>(2);
    const uint32_t ablk = get_arg_val<uint32_t>(3), wblk = get_arg_val<uint32_t>(4);
    const uint32_t nslot0 = get_arg_val<uint32_t>(5), nslot1 = get_arg_val<uint32_t>(6);
    const uint32_t a_addr = get_arg_val<uint32_t>(7), w_addr = get_arg_val<uint32_t>(8);
    const uint32_t a_ps = get_arg_val<uint32_t>(9), w_ps = get_arg_val<uint32_t>(10);
    const uint32_t a_nt = get_arg_val<uint32_t>(11), w_nt = get_arg_val<uint32_t>(12);
    [[maybe_unused]] const uint32_t mx = my_x[noc_index], my = my_y[noc_index];
    [[maybe_unused]] const uint32_t h = mx * 7 + my * 3;  // spreads the cores over the banks / pages
#if ROLE == 3 || ROLE == 4
    // the partner: this column, the row above (3) / below (4), Tensix rows 2..11; the source is its activation CB (the
    // probe's randn data where the partner is a probe core)
    const bool rows_ok = my >= 2 && my <= 11;
    const uint32_t py = ROLE == 3 ? (my == 2 ? 11 : my - 1) : (my == 11 ? 2 : my + 1);
    const uint64_t src = get_noc_addr(mx, py, get_read_ptr(cb_in0));
#endif
#if ROLE == 6 || ROLE == 7
    const bool mc_send = get_arg_val<uint32_t>(13) != 0;
    const uint32_t mx0 = get_arg_val<uint32_t>(14), my0 = get_arg_val<uint32_t>(15);
    const uint32_t mx1 = get_arg_val<uint32_t>(16), my1 = get_arg_val<uint32_t>(17), mcn = get_arg_val<uint32_t>(18);
    const uint64_t mc_base = noc_index == 0 ? get_noc_multicast_addr(mx0, my0, mx1, my1, 0)
                                            : get_noc_multicast_addr(mx1, my1, mx0, my0, 0);
    const uint32_t mc_src = get_read_ptr(cb_in0);
#endif
    uint32_t f0 = 0, f1 = 0;
    [[maybe_unused]] uint32_t blk = 0;
    [[maybe_unused]] uint64_t t_last = get_timestamp();
    for (uint32_t p = 0; p < npass; ++p) {
        for (uint32_t b = 0; b < nb; ++b) {
            cb_reserve_back(cb_in1, wblk);
            if (f1 < nslot1) {
                fill(cb_in1, wblk, w_addr, w_ps, f1 * wblk, w_nt);
                ++f1;
            }
#if ROLE == 5
            while (get_timestamp() - t_last < uint64_t(DCYC)) {
            }
            t_last = get_timestamp();
#endif
            cb_push_back(cb_in1, wblk);
            cb_reserve_back(cb_in0, ablk);
            if (f0 < nslot0) {
                fill(cb_in0, ablk, a_addr, a_ps, f0 * ablk, a_nt);
                ++f0;
            }
            cb_push_back(cb_in0, ablk);
#if ROLE >= 1 && ROLE <= 4
            noc_async_read_barrier();  // the previous block's extra reads
            for (uint32_t off = 0; off < uint32_t(XB); off += uint32_t(RB)) {
                const uint32_t dst = SCR + (off % 0x10000u);
#if ROLE == 1
                // the activation tensor's pages (a_nt pages, page t in bank t % 8 at a_addr + (t / 8) a_ps)
                const uint32_t t = (h + blk * 13 + off / a_ps) % a_nt;
                noc_async_read(get_noc_addr_from_bank_id<true>(t % 8, a_addr + (t / 8) * a_ps), dst, RB);
#elif ROLE == 2
                // one bank's a_nt / 8 contiguous pages of the activation tensor, RB-byte pieces
                const uint32_t bank = (h + blk) % 8;
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, a_addr + (off % (a_nt / 8 * a_ps))), dst, RB);
#else
                if (rows_ok) {
                    noc_async_read(src + (off % 0x10000u), dst, RB);
                }
#endif
            }
            ++blk;
#endif
#if ROLE == 6 || ROLE == 7
            if (mc_send) {
                noc_async_write_barrier();  // the previous block's multicast
                for (uint32_t off = 0; off < uint32_t(XB); off += uint32_t(RB)) {
                    noc_async_write_multicast(mc_src + (off % 0x8000u), mc_base | (SCR + (off % 0x10000u)), RB, mcn);
                }
            }
#endif
        }
    }
    noc_async_read_barrier();
#if ROLE == 6 || ROLE == 7
    noc_async_write_barrier();
#endif
}
