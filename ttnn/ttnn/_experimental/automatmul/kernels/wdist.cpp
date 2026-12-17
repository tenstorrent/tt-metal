// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul ROWS path: weight distribution (RISCV_1). Every core of the program holds the whole weight resident in
// cb_in1 as NB blocks of [KB][NT] tiles (row-major, all N columns), in the strips' stored K order (the activation
// reader uses the same order). The grid is one or two multicast rectangles (two by default, one per side of the DRAM
// column; a rectangle may cross the column, MEAS_dm s7, see DESIGN.md §2.6 for why ROWS keeps two); each
// has one sender, which reads every block's strip rows from DRAM straight into the block's place in its own cb_in1
// and multicasts the block to the rest of its rectangle, followed (linked: same destinations, in order) by the block's
// count (b + 1, from a per-block word that never changes, so nothing waits for a write to leave) into the side's
// count semaphore. One sender per rectangle: several senders multicasting into the same rectangle at once share its
// links and each gets a fraction (8 senders into the two grid rectangles: ~69 us for qsa_kv's 0.7 MB). The weight is
// resident, so no slot is reused: no ready handshake. Receivers push block b into cb_in1 once their side's count
// reaches b + 1.
// Read-ahead (compile arg 8, RA >= 1): block b + RA's reads are issued (transaction id (b + RA) % 15 + 1) before block
// b's multicast opens, so they are in flight while the RISC pushes block b's multicast out; RA = 0 is the old order
// (read b, barrier, multicast b, then read b + 1: reads and multicast in series, MEAS_dm s10.17). Reads are never
// issued inside the open linked run (K2): only before it opens, after the previous run's closing word has left
// (noc_async_writes_flushed).
// Compile-time args: 0 cb_in1, 1 weight tile bytes, 2 NT, 3 KB, 4 NB, 5 count semaphore id of side 0 (side s: + s),
// 6 number of strips NS, 7 cb holding the count words (NB x 16 B), 8 RA. Runtime args: 0 sender (1) or receiver (0),
// 1 side, 2..5 my rectangle (x0, y0, x1, y1, NoC order), 6 its other cores, then 7 + 5 j per strip j: bank, address of
// its first stored row, width w, first column c0, bytes between rows.
// AMM_BIAS (host define, = cb_bias; NAT5 2026-12-17): a fused row bias. After the NB blocks the sender reads the bias's
// NT tiles (pages through AMM_OCOL: the in-place weight's output permutation) into cb_bias (the same L1 address on every
// core) and multicasts them with the count word NB + 1 (cb_cnt holds NB + 1 words), as one more block; every core
// pushes cb_bias once its side's count reaches NB + 1 (the compute adds it after all of K). The bias's reads are issued
// only after the last block's linked run has left (noc_async_writes_flushed: no reads inside an open linked run, K2).
// Compile args 9..: the bias's TensorAccessor args; runtime arg 7 + 5 NS: the bias address (the sender's).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef AMM_RD1
#include "amm_rd1.h"  // FAB: amm_read, NoC1 DRAM reads <= 1 KiB per command under AMM_RD1
#endif
#ifdef AMM_BIAS
#ifdef AMM_OUT_PERM_WB
#define AMM_OCOL(c) ((((c) % AMM_OUT_PERM_WB) << 3) + (c) / AMM_OUT_PERM_WB)
#else
#define AMM_OCOL(c) (c)
#endif
#endif

void kernel_main() {
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(0);
    constexpr uint32_t TB = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t KB = get_compile_time_arg_val(3);
    constexpr uint32_t NB = get_compile_time_arg_val(4);
    constexpr uint32_t sem0 = get_compile_time_arg_val(5);
    constexpr uint32_t NS = get_compile_time_arg_val(6);
    constexpr uint32_t cb_cnt = get_compile_time_arg_val(7);
    constexpr uint32_t RA = get_compile_time_arg_val(8);
    static_assert(RA < 15, "in-flight blocks need unique transaction ids 1..15");
    constexpr uint32_t blk_tiles = KB * NT;
    constexpr uint32_t blk_bytes = blk_tiles * TB;

    const uint32_t is_sender = get_arg_val<uint32_t>(0);
    const uint32_t side = get_arg_val<uint32_t>(1);
    const uint32_t base = get_write_ptr(cb_in1);  // block b at base + b * blk_bytes on every core
    const uint32_t sem_addr = get_semaphore(sem0 + side);
    if (is_sender) {
        DeviceZoneScopedN("W_SEND");
        const uint32_t x0 = get_arg_val<uint32_t>(2), y0 = get_arg_val<uint32_t>(3);
        const uint32_t x1 = get_arg_val<uint32_t>(4), y1 = get_arg_val<uint32_t>(5);
        const uint32_t n = get_arg_val<uint32_t>(6);
        const uint32_t cnt0 = get_write_ptr(cb_cnt);
        const uint64_t mc_sem = get_noc_multicast_addr(x0, y0, x1, y1, sem_addr);
        auto issue = [&](uint32_t b) {
            if constexpr (RA > 0) {
                noc_async_read_set_trid((b % 15) + 1);
            }
            const uint32_t dst0 = base + b * blk_bytes;
            for (uint32_t j = 0; j < NS; ++j) {
                const uint32_t a = 7 + 5 * j;
                const uint32_t bank = get_arg_val<uint32_t>(a);
                const uint32_t w = get_arg_val<uint32_t>(a + 2);
                const uint32_t c0 = get_arg_val<uint32_t>(a + 3);
                const uint32_t row_b = get_arg_val<uint32_t>(a + 4);
                uint32_t src = get_arg_val<uint32_t>(a + 1) + b * KB * row_b;
                uint32_t dst = dst0 + c0 * TB;
                for (uint32_t k = 0; k < KB; ++k) {
#ifdef AMM_RD1
                    amm_read<true>(get_noc_addr_from_bank_id<true>(bank, src), dst, w * TB);  // FAB
#else
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, w * TB);
#endif
                    src += row_b;
                    dst += NT * TB;
                }
            }
        };
        if constexpr (RA > 0) {
            for (uint32_t b = 0; b < RA && b < NB; ++b) {
                issue(b);
            }
        }
        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t dst0 = base + b * blk_bytes;
            if constexpr (RA == 0) {
                issue(b);
                noc_async_read_barrier();
            } else {
                if (b + RA < NB) {
                    noc_async_writes_flushed();  // the previous run's closing word has left: no linked run is open
                    issue(b + RA);
                }
                noc_async_read_barrier_with_trid((b % 15) + 1);
            }
            const uint32_t cnt = cnt0 + b * 16;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt) = b + 1;
            if (n) {
                noc_async_write_multicast(dst0, get_noc_multicast_addr(x0, y0, x1, y1, dst0), blk_bytes, n, true);
                noc_async_write_multicast(cnt, mc_sem, 4, n, false);
            }
            cb_push_back(cb_in1, blk_tiles);  // this core's own compute
        }
        if constexpr (RA > 0) {
            noc_async_read_set_trid(0);
        }
#ifdef AMM_BIAS
        {  // NAT5: the bias as one more block (count NB + 1)
            constexpr uint32_t cb_bias = AMM_BIAS;
            constexpr auto bias_args = TensorAccessorArgs<9>();
            const auto s_bias = TensorAccessor(bias_args, get_arg_val<uint32_t>(7 + 5 * NS));
            const uint32_t btb = get_tile_size(cb_bias);
            const uint32_t l1b = get_write_ptr(cb_bias);
            noc_async_writes_flushed();  // the last block's linked run has left: no linked run is open
            for (uint32_t c = 0; c < NT; ++c) {
#ifdef AMM_RD1
                amm_read_page(AMM_OCOL(c), s_bias, l1b + c * btb);  // FAB
#else
                noc_async_read_page(AMM_OCOL(c), s_bias, l1b + c * btb);
#endif
            }
            noc_async_read_barrier();
            const uint32_t cnt = cnt0 + NB * 16;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt) = NB + 1;
            if (n) {
                noc_async_write_multicast(l1b, get_noc_multicast_addr(x0, y0, x1, y1, l1b), NT * btb, n, true);
                noc_async_write_multicast(cnt, mc_sem, 4, n, false);
            }
            cb_push_back(cb_bias, NT);
        }
#endif
    } else {
        DeviceZoneScopedN("W_RECV");
        volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        for (uint32_t b = 0; b < NB; ++b) {
            noc_semaphore_wait_min(cnt, b + 1);
            cb_push_back(cb_in1, blk_tiles);
        }
#ifdef AMM_BIAS
        noc_semaphore_wait_min(cnt, NB + 1);  // NAT5: the bias block
        cb_push_back(AMM_BIAS, NT);
#endif
    }
    noc_async_write_barrier();
}
