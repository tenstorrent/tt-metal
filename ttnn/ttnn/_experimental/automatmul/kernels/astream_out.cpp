// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul activation stream + output writer (BRISC, NOC1).
// Activation: the cores of one band all compute the same M-slice (m_r row tiles), so they need the same activation
// rows, read from the input tensor (DRAM or L1 interleaved) once per band, in K-blocks of kb tiles (block layout
// [m_r][kb], row-major), G blocks per chunk. Chunk c belongs to sender c % S of the band: it reads the chunk into its
// own ring slot and multicasts it into the band's rectangles (one rectangle across the DRAM column, "onerect", or one
// per side, "aside"; crossing is legal: non-worker columns are not destinations, 0 mismatches in 30 cases, MEAS_dm s7),
// then multicasts its valid word (one per sender, semaphore sem_valid0 + s) = its chunks done.
// Several senders per band share the injection (one sender reached ~15-30 GB/s per rectangle pair, which made the
// activation the critical path at mid M). Every member walks the chunks in order: for a chunk it owns it sends, for
// any other it waits for that sender's valid word.
// Resident (Da >= nb): the whole slice stays (no slot reuse, no credits). Ring: a member credits chunk c to its
// sender (semaphore sem_credit on the sender, a sum over members) when the slot is free; in-order walking means no
// member credits chunk c+S before it has chunk c, so the sum is exact.
// Output: after the activation, a computing core writes its m_r x w result tiles (row-major from the compute).
// Runtime args: 0 role (0 idle, 1 member), 1 in_addr, 2 out_addr, 3 nb, 4 kb, 5 m_r, 6 mt0, 7 S, 8 my sender index
//   (>= S: not a sender), 9..12 sender s (x<<16|y), 13..22 this sender's two rects [x0', y0', x1', y1', ndst] (NOC1
//   order; ndst excludes itself), 23 nrect, 24 nrecv (members - 1), 25 c0 (first output column tile), 26 w,
//   27 has_out (1: write the output; 2: K split, send this core's fp32 partial to its band-0 core), 28 G,
//   29 block offset (K split: band g reads activation blocks from g * nb on), 30 band-0 core (x<<16|y), 31 partial slot,
//   32 partials to receive (band-0 core of a K split), 33 rows of this band inside the tensor (<= m_r: the last of
//   P bands that do not divide the row tiles is short; its missing rows are neither read nor written)
// AMM_OUT_PERM_WB (define, = Wb): the weight is a DRAM-interleaved tensor read in place as a DRAM-sharded one (column
//   n of the tensor sits in bank n % 8 at bank column n / 8): computed column c (bank-major order, c = b * Wb + j) is
//   output column b + 8 j, so every output column index goes through AMM_OCOL.
// AMM_OUT_PAIR (define; the SwiGLU epilogue): the compute packed one output tile per gate / up pair, so this core's
//   output is m_r x w / 2 tiles at output column c0 / 2 (Nt_out is the output's width); the K-split partials keep w.
// The output tile size is cb_out's (bf16 or fp32 output).
// AMM_BIAS (define, = cb_bias; NAT 2026-12-04): a fused bias. Runtime arg 34 is the bias tensor's address, its
//   TensorAccessor args follow the K-split args; an output core (has_out == 1) reads its w bias tiles (output columns
//   c0 .. c0 + w - 1, through AMM_OCOL) into cb_bias before the stream; the compute adds them after all of K.
// AMM_IN_KOFF (define, = koff; NAT5 in0_column_offset): the activation is a K-column window of a wider tensor: compile
//   arg 2 (Kt_in) is that tensor's width in tiles and row r's K tile k is page r Kt_in + koff + k (natural K order only:
//   the host never sets it with KT8 > 0).
// AMM_OUT_WVC (define; DRAM output written on NoC1): pages of banks 4-7 (NoC1 doors at x = 9) go on static VC 3, banks
//   0-3 (x = 0) on NOC_UNICAST_WRITE_VC (1), as amm_out_r1.h: a door row's two NoC1 doors share its westbound links,
//   and on one VC a page blocked at one door holds the other door's pages behind it (wormhole; DESIGN.md 2.18 N15,
//   BSM2). One tile per NoC per bank either way (doors D1-D3 unchanged).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef AMM_RD1
#include "amm_rd1.h"  // FAB: amm_read / amm_read_page, NoC1 DRAM reads <= 1 KiB per command under AMM_RD1
#endif
#ifdef AMM_OUT_PERM_WB
#define AMM_OCOL(c) ((((c) % AMM_OUT_PERM_WB) << 3) + (c) / AMM_OUT_PERM_WB)
#else
#define AMM_OCOL(c) (c)
#endif
#ifdef AMM_OUT_WVC
#define AMM_WVC(page) (((page) % NUM_DRAM_BANKS) >= 4 ? 3 : NOC_UNICAST_WRITE_VC)
#else
#define AMM_WVC(page) NOC_UNICAST_WRITE_VC
#endif
// AMM_OUT_POSTED (KRN, DESIGN.md 2.41; host: a DRAM interleaved output): the output (and ROWS_HALF_ZERO's zero halves)
// goes posted through amm_ow_fence.h, finished before the slots are popped; fence-early: the reads of the banks written
// before the last tile go out while it is computed, the rest behind its writes, one read barrier (close())
#ifdef AMM_OUT_POSTED
#define AMM_OW_ZONES 1  // KRN7: the fence steps' zone stamps (profiler builds only; DESIGN.md 2.41)
#include "amm_ow_fence.h"
#endif

#ifdef AMM_OUT_RM
// NAT17 (NAT13-2): compute.cpp's untilize pass fills the row-major CB AMM_OUT_RM tile row by tile row; the output is
// written as row pages (amm_rm.h), posted through the fence on DRAM
#if defined(ROWS_HALF) || defined(AMM_OUT_PAIR) || defined(AMM_OUT_DSTRIDE) || defined(AMM_FENCE_EARLY)
#error "AMM_OUT_RM: 32-row tiles, no pairs, no fence-early"
#endif
#include "amm_rm.h"
#ifdef AMM_OUT_POSTED
#define FENCEPTR (&fence)
#else
#define FENCEPTR ((int*)nullptr)
#endif
#endif
#include "amm_icpf.h"  // ICACHE: the kernel-scoped I$ prefetcher experiment (off unless AMM_IC_PREFETCH)
void kernel_main() {
    AMM_IC_PREFETCH_SCOPE;
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t Kt_in = get_compile_time_arg_val(2);
    constexpr uint32_t Nt_out = get_compile_time_arg_val(3);
    constexpr uint32_t Da = get_compile_time_arg_val(4);
    constexpr uint32_t sem_valid0 = get_compile_time_arg_val(5);  // S consecutive ids
    constexpr uint32_t sem_credit_id = get_compile_time_arg_val(6);
    constexpr uint32_t act_skip = get_compile_time_arg_val(7);  // experiment: activation already in place
    constexpr uint32_t no_out = get_compile_time_arg_val(8);    // experiment: no output writes
    constexpr uint32_t IN_DRAM = get_compile_time_arg_val(9);   // input interleaved in DRAM (else L1)
    constexpr uint32_t IN_NBANKS = IN_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    // KT8 > 0: the weight strips hold K in bank-major order (row p = K tile 8 * (p % KT8) + p / KT8), so the activation
    // must arrive in that order too. With a DRAM input, tile k of row r is in bank k % 8 at bank offset r * KT8 + k /
    // 8, so a K-block of a row is one contiguous run per bank: one request instead of one per tile.
    constexpr uint32_t KT8 = get_compile_time_arg_val(10);
    constexpr uint32_t KR = get_compile_time_arg_val(11);  // run length: positions r*KR .. r*KR+KR-1 share bank r % 8
#ifdef AMM_IN_KOFF
    static_assert(KT8 == 0, "AMM_IN_KOFF (NAT5): the column window is read in natural K order only");
#endif
#ifndef ACT_RA
// own chunks read ahead before a chunk's barrier (ROWS sets it: _rowsmode.act_ra, DESIGN.md 2.18 L1). 2 since R1
// (DESIGN.md 2.18 R1): the RISC issues every read-ahead chunk before the first barrier, so with 4 a resident activation's
// first multicast waited four chunk issues (mtp_fc M=128 P2 6.3 k cycles); 2 keeps one chunk's reads ahead of each
// multicast. [M] p03t08, 12 BANDS plans: never slower, -0.6..-3.3 %; 1 is slower on multi-chunk resident plans (+9 %)
#define ACT_RA 2
#endif
#ifndef AMM_CT_OFF
#define AMM_CT_OFF 0  // compile-time arg base of this kernel's args (mlp_astream.cpp: one phase of a fused MLP)
#endif
    constexpr auto in_args = TensorAccessorArgs<12 + AMM_CT_OFF>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t ks_ct = out_args.next_compile_time_args_offset() - AMM_CT_OFF;
    constexpr uint32_t cb_part = get_compile_time_arg_val(ks_ct);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(ks_ct + 1);
    constexpr uint32_t sem_red_id = get_compile_time_arg_val(ks_ct + 2);

    const uint32_t role = get_arg_val<uint32_t>(0);
    if (role == 0) {
        return;
    }
    const uint32_t in_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t nb = get_arg_val<uint32_t>(3);
    const uint32_t kb = get_arg_val<uint32_t>(4);
    const uint32_t m_r = get_arg_val<uint32_t>(5);
    const uint32_t mt0 = get_arg_val<uint32_t>(6);
    const uint32_t m_valid = get_arg_val<uint32_t>(33);
    const uint32_t S = get_arg_val<uint32_t>(7);
    const uint32_t me = get_arg_val<uint32_t>(8);
    const uint32_t nrect = get_arg_val<uint32_t>(23);
    const uint32_t nrecv = get_arg_val<uint32_t>(24);
    const uint32_t c0 = get_arg_val<uint32_t>(25);
    const uint32_t w = get_arg_val<uint32_t>(26);
    const uint32_t has_out = get_arg_val<uint32_t>(27);
    const uint32_t G = get_arg_val<uint32_t>(28);
    const uint32_t boff = get_arg_val<uint32_t>(29);
    const uint32_t blk = m_r * kb;
#ifdef AMM_IN_DSTRIDE
    // NAT-4: a block-float tile below 32 rows sits in a 64 B-aligned CB slot (the host's CB page); each read fills it
    constexpr uint32_t act_tb = AMM_IN_DSTRIDE;
#else
    const uint32_t act_tb = get_tile_size(cb_in0);
#endif
#ifdef AMM_IN_PSTRIDE
    // NAT-4 (NAT-5): a block-float input in 16 / 8-row tiles: its pages (544 / 272 B) sit at the buffer's aligned page
    // size in each bank (DRAM: 64 B aligned), so the bank offsets step by that, one read per page
    constexpr uint32_t a_ps = AMM_IN_PSTRIDE;
#else
    const uint32_t a_ps = act_tb;
#endif
    const uint32_t blk_bytes = blk * act_tb;
    const bool resident = nb <= Da;
    const uint32_t credit_addr = get_semaphore(sem_credit_id);
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    const uint32_t ring = get_write_ptr(cb_in0);
    const uint32_t nchunk = (nb + G - 1) / G;
#ifdef AMM_BIAS
    if (has_out == 1) {  // the bias tiles of this core's output columns, before the stream (the compute needs them last)
        constexpr uint32_t cb_bias = AMM_BIAS;
        constexpr auto bias_args = TensorAccessorArgs<out_args.next_compile_time_args_offset() + 3>();
        const auto s_bias = TensorAccessor(bias_args, get_arg_val<uint32_t>(34));
        const uint32_t btb = get_tile_size(cb_bias);
        cb_reserve_back(cb_bias, w);
        const uint32_t l1b = get_write_ptr(cb_bias);
        for (uint32_t n = 0; n < w; ++n) {
#ifdef AMM_RD1
            amm_read_page(AMM_OCOL(c0 + n), s_bias, l1b + n * btb);  // FAB
#else
            noc_async_read_page(AMM_OCOL(c0 + n), s_bias, l1b + n * btb);
#endif
        }
        noc_async_read_barrier();
        cb_push_back(cb_bias, w);
    }
#endif

    if constexpr (act_skip) {
        cb_reserve_back(cb_in0, nb * blk);
        cb_push_back(cb_in0, nb * blk);
    } else {
        // (X5: the device profiler hashes zone name + file + line to 16 bits; at line 103 A_STREAM took wstream.cpp's
        // W_READ hash and every profiled BANDS run threw "Source location hashes are colliding")
        DeviceZoneScopedN("A_STREAM");
        uint64_t credit_noc[4];
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(9 + i);
            credit_noc[i] = get_noc_addr(xy >> 16, xy & 0xFFFF, credit_addr);
        }
        uint32_t rx0[2] = {0, 0}, ry0[2] = {0, 0}, rx1[2] = {0, 0}, ry1[2] = {0, 0}, rnd[2] = {0, 0};
        if (me < S) {
            for (uint32_t r = 0; r < nrect; ++r) {
                rx0[r] = get_arg_val<uint32_t>(13 + 5 * r);
                ry0[r] = get_arg_val<uint32_t>(14 + 5 * r);
                rx1[r] = get_arg_val<uint32_t>(15 + 5 * r);
                ry1[r] = get_arg_val<uint32_t>(16 + 5 * r);
                rnd[r] = get_arg_val<uint32_t>(17 + 5 * r);
            }
        }
        const uint32_t my_valid_addr = get_semaphore(sem_valid0 + (me < S ? me : 0));
        volatile tt_l1_ptr uint32_t* my_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_valid_addr);
        // Own-chunk reads run ahead (up to 4 chunks), each chunk one transaction id. Pages are read with a counter
        // walk over the interleaving (bank = page % banks, offset = page / banks), one division per row and block.
        uint32_t next_issue = me, in_flight = 0;
        auto issue = [&](uint32_t c) {
#ifdef AMM_XZONE
            DeviceZoneScopedN("A_ISSUE");  // diagnostic (fused MLP phase B, debug MLP_XZONE=1): a chunk's read issue
#endif
            const uint32_t b0 = c * G;
            const uint32_t n = b0 + G <= nb ? G : nb - b0;
            noc_async_read_set_trid((c % 15) + 1);
            uint32_t l1 = ring + (resident ? b0 : b0 % Da) * blk_bytes;
            for (uint32_t b = b0; b < b0 + n; ++b) {
                for (uint32_t m = 0; m < m_r; ++m) {
                    if (m >= m_valid) {  // past the tensor: leave the slot as is (its outputs are not written)
                        l1 += kb * act_tb;
                        continue;
                    }
                    if constexpr (KT8 > 0) {
                        uint32_t p = (b + boff) * kb, left = kb;
                        while (left) {
                            const uint32_t r = p / KR, t = p % KR;
                            const uint32_t dbank = r % 8, j = (r / 8) * KR + t;
                            const uint32_t nt = left < KR - t ? left : KR - t;  // tiles k, k+8, ... of this run
                            if constexpr (IN_DRAM == 1 && NUM_DRAM_BANKS == 8) {
#ifdef ROWS_HALF
                                // 16-row units of a 32-row-tile input: faces 0-1 or 2-3 (1 KB at (u % 2) * 1 KB) of each
                                // 2 KB page of the run, one read per tile
                                const uint32_t u = mt0 + m;
                                uint32_t a_ = in_addr + ((u >> 1) * KT8 + j) * 2048 + (u & 1) * 1024;
                                for (uint32_t i = 0; i < nt; ++i, a_ += 2048) {
#ifdef AMM_RD1
                                    amm_read<true>(get_noc_addr_from_bank_id<true>(dbank, a_), l1, 1024);
#else
                                    noc_async_read(get_noc_addr_from_bank_id<true>(dbank, a_), l1, 1024);
#endif
                                    l1 += act_tb;
                                }
#elif defined(AMM_IN_PSTRIDE)
                                uint32_t a_ = in_addr + ((mt0 + m) * KT8 + j) * a_ps;
                                for (uint32_t i = 0; i < nt; ++i, a_ += a_ps) {
#ifdef AMM_RD1
                                    amm_read<true>(get_noc_addr_from_bank_id<true>(dbank, a_), l1, act_tb);
#else
                                    noc_async_read(get_noc_addr_from_bank_id<true>(dbank, a_), l1, act_tb);
#endif
                                    l1 += act_tb;
                                }
#else
#ifdef AMM_RD1
                                amm_read<true>(  // FAB: a KT8 run, <= 1 KiB commands on NoC1 under AMM_RD1
#else
                                noc_async_read(
#endif
                                    get_noc_addr_from_bank_id<true>(dbank, in_addr + ((mt0 + m) * KT8 + j) * act_tb),
                                    l1,
                                    nt * act_tb);
                                l1 += nt * act_tb;
#endif
                            } else {
                                // L1-interleaved input: one page per tile, page += 8 per tile
#ifdef ROWS_HALF
                                constexpr uint32_t pg = 2048;  // 32-row-tile input read in 16-row units (see below)
                                const uint32_t u = mt0 + m;
                                const uint32_t page0 = (u >> 1) * Kt_in + 8 * j + dbank;
                                uint32_t bank = page0 % IN_NBANKS, off = in_addr + (page0 / IN_NBANKS) * pg + (u & 1) * 1024;
#else
                                constexpr uint32_t pg = 0;
                                const uint32_t page0 = (mt0 + m) * Kt_in + 8 * j + dbank;
                                uint32_t bank = page0 % IN_NBANKS, off = in_addr + (page0 / IN_NBANKS) * a_ps;
#endif
                                for (uint32_t i = 0; i < nt; ++i) {
#ifdef AMM_RD1
                                    amm_read<IN_DRAM == 1>(get_noc_addr_from_bank_id < IN_DRAM == 1 > (bank, off), l1,
#else
                                    noc_async_read(get_noc_addr_from_bank_id < IN_DRAM == 1 > (bank, off), l1,
#endif
                                                   pg ? 1024 : act_tb);
                                    l1 += act_tb;
                                    bank += 8;
                                    while (bank >= IN_NBANKS) {
                                        bank -= IN_NBANKS;
                                        off += pg ? pg : a_ps;
                                    }
                                }
                            }
                            p += nt;
                            left -= nt;
                        }
                    } else {
#ifdef ROWS_HALF
                        // ROWS in 16-row units: unit u = 32-row tile row u / 2, top or bottom half (faces 0-1 or 2-3: the
                        // 1 KB at offset (u % 2) * 1024 of the 2 KB page) read as one 16-row tile
                        const uint32_t u = mt0 + m;
#ifdef AMM_IN_KOFF
                        const uint32_t page = (u >> 1) * Kt_in + AMM_IN_KOFF + (b + boff) * kb;  // NAT5
#else
                        const uint32_t page = (u >> 1) * Kt_in + (b + boff) * kb;
#endif
                        uint32_t bank = page % IN_NBANKS;
                        uint32_t off = in_addr + (page / IN_NBANKS) * 2048 + (u & 1) * 1024;
                        for (uint32_t k = 0; k < kb; ++k) {
#ifdef AMM_RD1
                            amm_read<IN_DRAM == 1>(get_noc_addr_from_bank_id < IN_DRAM == 1 > (bank, off), l1, 1024);
#else
                            noc_async_read(get_noc_addr_from_bank_id < IN_DRAM == 1 > (bank, off), l1, 1024);
#endif
                            l1 += act_tb;
                            if (++bank == IN_NBANKS) {
                                bank = 0;
                                off += 2048;
                            }
                        }
#else
#ifdef AMM_IN_KOFF
                        const uint32_t page = (mt0 + m) * Kt_in + AMM_IN_KOFF + (b + boff) * kb;  // NAT5
#else
                        const uint32_t page = (mt0 + m) * Kt_in + (b + boff) * kb;
#endif
                        uint32_t bank = page % IN_NBANKS;
                        uint32_t off = in_addr + (page / IN_NBANKS) * a_ps;
                        for (uint32_t k = 0; k < kb; ++k) {
#ifdef AMM_RD1
                            amm_read<IN_DRAM == 1>(get_noc_addr_from_bank_id < IN_DRAM == 1 > (bank, off), l1, act_tb);
#else
                            noc_async_read(get_noc_addr_from_bank_id < IN_DRAM == 1 > (bank, off), l1, act_tb);
#endif
                            l1 += act_tb;
                            if (++bank == IN_NBANKS) {
                                bank = 0;
                                off += a_ps;
                            }
                        }
#endif
                    }
                }
            }
        };
        if (resident) {
            cb_reserve_back(cb_in0, nb * blk);
        }
        uint32_t o = 0, k = 0;    // owner of chunk c (c % S) and its index among that owner's chunks (c / S)
        uint32_t own_blocks = 0;  // blocks of my chunks sent so far (credit target)
        for (uint32_t c = 0; c < nchunk; ++c) {
            const uint32_t b0 = c * G;
            const uint32_t n = b0 + G <= nb ? G : nb - b0;
            if (me < S) {
                if (!resident) {
                    noc_async_writes_flushed();  // a slot's last multicast must have left before a read refills it
                }
                // read ahead into free slots: every chunk between c and next_issue must fit
                while (next_issue < nchunk && in_flight < ACT_RA &&
                       (resident || cb_pages_reservable_at_back(cb_in0, (next_issue - c + 1) * G * blk))) {
                    issue(next_issue);
                    next_issue += S;
                    ++in_flight;
                }
            }
            if (!resident) {
                cb_reserve_back(cb_in0, n * blk);
            }
            if (o == me) {
                if (next_issue == c) {
                    // its slot was not free when the read-ahead ran: read it now (the slot is reserved above).
                    // Without this the barrier below finds no reads in flight and stale slot data goes out.
                    issue(c);
                    next_issue += S;
                    ++in_flight;
                }
                {
                    DeviceZoneScopedN("A_RDBAR");
                    noc_async_read_barrier_with_trid((c % 15) + 1);
                }
                --in_flight;
                own_blocks += n;
                if (!resident) {
                    noc_semaphore_wait_min(credit, own_blocks * nrecv);
                }
                const uint32_t a = ring + (resident ? b0 : b0 % Da) * blk_bytes;
                noc_async_writes_flushed();  // the previous valid word must be read out before it changes
                *my_valid = k + 1;
                for (uint32_t r = 0; r < nrect; ++r) {
                    noc_async_write_multicast(
                        a, get_noc_multicast_addr(rx0[r], ry0[r], rx1[r], ry1[r], a), n * blk_bytes, rnd[r], true);
                    noc_semaphore_set_multicast(
                        my_valid_addr,
                        get_noc_multicast_addr(rx0[r], ry0[r], rx1[r], ry1[r], my_valid_addr),
                        rnd[r],
                        false);
                }
                // Read ahead again now that this chunk's linked runs are closed (never inside one), not only at the
                // loop top: the slot of chunk c+ring frees while chunk c is multicast, and without this check its
                // reads wait for the next top and then go out two chunks at a time (W9, MEAS_dm s17.7: k16k M=128 P2
                // 83.07 -> 71.30 us, gdn_inproj M=256 cs3 -2 %, the rest +-0.5 %). The slot guard is the loop top's:
                // chunks c..next must be reservable, so no read refills a slot whose multicast may still be leaving.
                if (!resident) {
                    while (next_issue < nchunk && in_flight < ACT_RA &&
                           cb_pages_reservable_at_back(cb_in0, (next_issue - c + 1) * G * blk)) {
                        issue(next_issue);
                        next_issue += S;
                        ++in_flight;
                    }
                }
            } else {
                if (!resident) {
                    noc_semaphore_inc(credit_noc[o], n);
                }
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_valid0 + o)), k + 1);
            }
            cb_push_back(cb_in0, n * blk);
            if (++o == S) {
                o = 0;
                ++k;
            }
        }
        noc_async_read_set_trid(0);
    }

    // ---------------- K split: partials
    if (has_out == 2) {
        DeviceZoneScopedN("P_SEND");
        const uint32_t root = get_arg_val<uint32_t>(30);
        const uint32_t slot = get_arg_val<uint32_t>(31);
        const uint32_t n = m_r * w;
        const uint32_t pb = n * get_tile_size(cb_part);
        cb_wait_front(cb_part, n);
        // cb_recv sits at the same L1 address on every core: the band-0 core's slot `slot`
        noc_async_write(
            get_read_ptr(cb_part), get_noc_addr(root >> 16, root & 0xFFFF, get_write_ptr(cb_recv) + slot * pb), pb);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root >> 16, root & 0xFFFF, get_semaphore(sem_red_id)), 1);
        cb_pop_front(cb_part, n);
    }
    const uint32_t nparts = get_arg_val<uint32_t>(32);
    if (has_out == 1 && nparts) {
        DeviceZoneScopedN("P_RECV");
        const uint32_t n = nparts * m_r * w;
        cb_reserve_back(cb_recv, n);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_red_id)), nparts);
        cb_push_back(cb_recv, n);
    }
    // ---------------- output
#ifdef AMM_OUT_RM
    if (has_out == 1) {
        DeviceZoneScopedN("O_WRITE");
        // row pages: tile row m of this core's band is output tile row mt0 + m; its columns are oc0.. (AMM_OCOL: the
        // permuted weight's output column); a padded core (no_out, or past the output's columns) pops unwritten
        const uint32_t ow = w;
#ifdef AMM_OUT_POSTED
        AmmOwFence fence;
#endif
        amm_rm::block(
            AMM_OUT_RM, mt0 * Nt_out + c0, m_r, ow, Nt_out, !no_out && c0 < Nt_out,
            [](uint32_t p) { return (p / Nt_out) * Nt_out + AMM_OCOL(p % Nt_out); },
            [&](uint32_t src, uint32_t row, uint32_t off, uint32_t bytes) {
                amm_rm::write_row(FENCEPTR, out_addr, src, row, off, bytes, [](uint32_t r) { return AMM_WVC(r); });
            });
#ifdef AMM_OUT_POSTED
        fence.finish(get_write_ptr(AMM_OUT_RM));  // every row popped: the CB's free space takes the fence reads
#endif
        noc_async_write_barrier();
    }
#else
    if (has_out == 1) {
        DeviceZoneScopedN("O_WRITE");
        const auto s_out = TensorAccessor(out_args, out_addr);
#ifdef AMM_OUT_PAIR
        const uint32_t oc0 = c0 >> 1, ow = w >> 1;
#else
        const uint32_t oc0 = c0, ow = w;
#endif
#ifdef AMM_OUT_DSTRIDE
        constexpr uint32_t otb = AMM_OUT_DSTRIDE;  // NAT-4: a block-float tile below 32 rows in a 64 B-aligned slot
#else
        const uint32_t otb = get_tile_size(cb_out);
#endif
        const uint32_t nt = m_r * ow;
        uint32_t t = 0;
#ifdef AMM_OUT_POSTED
        AmmOwFence fence;
#define AMM_OW_W(src, dst, bytes, page) fence.write(src, dst, bytes, (page) % NUM_DRAM_BANKS, AMM_WVC(page))
#define AMM_OW_WZ(src, dst, bytes, page) \
    fence.write_keep_land(src, dst, bytes, (page) % NUM_DRAM_BANKS, AMM_WVC(page))
#else
#define AMM_OW_W(src, dst, bytes, page) noc_async_write(src, dst, bytes, noc_index, AMM_WVC(page))
#define AMM_OW_WZ(src, dst, bytes, page) noc_async_write(src, dst, bytes, noc_index, AMM_WVC(page))
#endif
        for (uint32_t m = 0; m < m_r; ++m) {
            for (uint32_t n = 0; n < ow; ++n) {
#ifdef AMM_FENCE_EARLY
                if (t + 1 == nt) {
                    // fence-early (DESIGN.md 2.41): the banks written so far get their reads while the compute
                    // finishes the last tile (cb_out is popped only after close(): every landing stays held)
                    fence.issue();
                }
#endif
#if defined(PROFILE_KERNEL)
                if (t + 1 == nt) {
                    DeviceZoneScopedN("O_LWAIT");  // KRN7 zone (profiler builds only): the last tile's wait
                    cb_wait_front(cb_out, t + 1);
                } else {
                    cb_wait_front(cb_out, t + 1);
                }
#else
                cb_wait_front(cb_out, t + 1);
#endif
                if (!no_out && m < m_valid && oc0 + n < Nt_out) {  // a DRAM-sharded weight pads N to 8 equal shards
#ifdef ROWS_HALF
                    // a 16-row result tile is the top or bottom half (faces 0-1 or 2-3: otb bytes) of its 32-row
                    // output tile
                    const uint32_t u = mt0 + m;
                    const uint32_t opg = (u >> 1) * Nt_out + AMM_OCOL(oc0 + n);
                    AMM_OW_W(get_read_ptr(cb_out) + t * otb, s_out.get_noc_addr(opg, (u & 1) * otb), otb, opg);
#ifdef ROWS_HALF_ZERO
                    {
                        // BANDS on a 32-row-tile input with M <= 16 (only unit 0): the tile's other half (faces 2-3,
                        // rows 16-31) has no unit; write zeros there so its padding rows are never stale L1 / DRAM
                        constexpr uint32_t zs = MEM_ZEROS_SIZE < 1024 ? MEM_ZEROS_SIZE : 1024;
                        const uint64_t zdst = s_out.get_noc_addr(opg, ((u & 1) ^ 1) * otb);
                        for (uint32_t z = 0; z < otb; z += zs) {
                            AMM_OW_WZ(MEM_ZEROS_BASE, zdst + z, zs, opg);  // the fence never lands on MEM_ZEROS
                        }
                    }
#endif
#else
#ifdef AMM_OUT_WVC
                    {
                        const uint32_t opg = (mt0 + m) * Nt_out + AMM_OCOL(oc0 + n);
                        AMM_OW_W(get_read_ptr(cb_out) + t * otb, s_out.get_noc_addr(opg), otb, opg);
                    }
#elif defined(AMM_OUT_POSTED)
                    {
                        const uint32_t opg = (mt0 + m) * Nt_out + AMM_OCOL(oc0 + n);
                        AMM_OW_W(get_read_ptr(cb_out) + t * otb, s_out.get_noc_addr(opg), otb, opg);
                    }
#else
                    noc_async_write_page((mt0 + m) * Nt_out + AMM_OCOL(oc0 + n), s_out, get_read_ptr(cb_out) + t * otb);
#endif
#endif
                }
                ++t;
            }
        }
#ifdef AMM_OUT_POSTED
#ifdef AMM_FENCE_EARLY
        fence.close();  // the last tile's banks behind its writes, then the one read barrier (fence-early)
#else
        fence.finish(get_read_ptr(cb_out));  // flushed first: the slots' data has left, the fence reads land there
#endif
#endif
#undef AMM_OW_W
#undef AMM_OW_WZ
#if defined(PROFILE_KERNEL)
        {
            DeviceZoneScopedN("O_WBAR");  // KRN7 zone (profiler builds only)
            noc_async_write_barrier();
        }
#else
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_out, nt);
    }
#endif  // AMM_OUT_RM
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
