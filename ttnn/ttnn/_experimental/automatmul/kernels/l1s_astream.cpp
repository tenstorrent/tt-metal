// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul L1-sharded path, gather variant: activation stream + output writer (BRISC, NOC1).
// Same protocol as astream_out.cpp (BANDS): S senders per band, chunk c owned by sender c % S, which reads the chunk
// into its ring slot and multicasts it into the band's rectangles, then multicasts its valid word; resident or a
// credit-controlled ring. What differs is where the activation comes from and where the output goes:
//   IN_MODE 0/1: L1 / DRAM interleaved input (as astream_out); 2: a sharded L1 input (width, height or block
//     sharded). Shard s of a sharded input holds tile rows [r*MH, (r+1)*MH) and tile columns [q*KW, (q+1)*KW) with
//     s = r * NCOL + q, row-major [MH][KW] tiles at the tensor's buffer address on its core; the cores (x<<16|y, in
//     shard order) are a compile-time table. A run of K tiles inside one shard row is contiguous: one read.
//   OUT_MODE 0: interleaved output (TensorAccessor pages); 1: sharded L1 output, same shard geometry rules (OMH,
//     OKW, ONCOL, table): each output row of this core's strip is written as one write per shard it touches, straight
//     into the shard the next op reads.
// Runtime args: identical to astream_out.cpp (34 words; see there).
// AMM_OUT_PERM_WB: an in-place DRAM-interleaved weight; computed column c is output column AMM_OCOL(c) (astream_out.cpp).
// AMM_OUT_PAIR: the SwiGLU epilogue, m_r x w / 2 output tiles at output column c0 / 2 (astream_out.cpp). The output
// tile size is cb_out's (bf16 or fp32).
// AMM_OUT_NOCW (ISR-5, host define = cb_part's id; AMM_OW_SEM = the first of two semaphores): the output writes go out
// on the weight kernel's NoC0 instead of this kernel's NoC1. This kernel still decides every write (source, shard core,
// offset, bytes) and posts it into a mailbox; wstream.cpp (NCRISC, NoC0) issues the posted writes after its weight
// stream (amm_ow_drain) and reports them done. Why: an L1-sharded output's shards sit on one core row (tt-metal's
// decode outputs: logical row 0); NoC1 routes north then west, so every member's writes funnel into that row's westward
// links (130-608 KB on the busiest link for the CMP decode cases), while NoC0 (east, then south down each shard's column)
// spreads them over the shard columns (36-144 KB). Measured on qb2-120-p04t01 (L1 stamps, DESIGN 2.24 ISR-5):
// g31_qkv_full 34.26 -> 32.76 us, l8_o 12.16 -> 10.97, q27_lmh c2 100.97 -> 95.77. Mailbox: entries {src, xy, off,
// bytes} at cb_part's base (dead on an output core once cb_out is complete: compute's last cb_part read precedes its
// last cb_out push), up to AMM_OW_BATCH a post; post word = 0x8000 | last (0x4000) | n, done word set by NCRISC. The
// semaphores start at 0 every launch. A member without an output (K-split partial sender) posts an empty last batch.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#ifdef AMM_RD1
#include "amm_rd1.h"  // FAB: amm_read / amm_read_page under AMM_RD1
#endif
#include "api/debug/kernel_profiler.hpp"
#ifdef AMM_OUT_PERM_WB
#define AMM_OCOL(c) ((((c) % AMM_OUT_PERM_WB) << 3) + (c) / AMM_OUT_PERM_WB)
#else
#define AMM_OCOL(c) (c)
#endif
#ifdef AMM_OUT_NOCW
#ifndef AMM_OW_BATCH
#define AMM_OW_BATCH 32
#endif
#endif

// AMM_OUT_POSTED (KRN, DESIGN.md 2.41; host: an interleaved DRAM output, OUT_MODE 0): the pages go posted through
// amm_ow_fence.h (VC NOC_UNICAST_WRITE_VC, noc_async_write_page's), finished before the slots are popped
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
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
    constexpr uint32_t IN_MODE = get_compile_time_arg_val(7);  // 0 L1 interleaved, 1 DRAM interleaved, 2 sharded
    constexpr uint32_t KT8 = get_compile_time_arg_val(8);      // strips hold K in bank-major order (see astream_out)
    constexpr uint32_t KR = get_compile_time_arg_val(9);
    constexpr uint32_t OUT_MODE = get_compile_time_arg_val(10);  // 0 interleaved, 1 sharded
    constexpr uint32_t cb_part = get_compile_time_arg_val(11);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(12);
    constexpr uint32_t sem_red_id = get_compile_time_arg_val(13);
    constexpr uint32_t IMH = get_compile_time_arg_val(14);
    constexpr uint32_t IKW = get_compile_time_arg_val(15);
    constexpr uint32_t INCOL = get_compile_time_arg_val(16);
    constexpr uint32_t INS = get_compile_time_arg_val(17);
    constexpr uint32_t OMH = get_compile_time_arg_val(18);
    constexpr uint32_t OKW = get_compile_time_arg_val(19);
    constexpr uint32_t ONCOL = get_compile_time_arg_val(20);
    constexpr uint32_t ONS = get_compile_time_arg_val(21);
    constexpr uint32_t IN_NBANKS = IN_MODE == 1 ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    constexpr bool IS_DRAM = IN_MODE == 1;
    constexpr auto in_args = TensorAccessorArgs<22>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
#ifdef AMM_BIAS
    constexpr auto bias_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();  // (NAT)
    constexpr uint32_t IN_TAB = bias_args.next_compile_time_args_offset();
#else
    constexpr uint32_t IN_TAB = out_args.next_compile_time_args_offset();
#endif
    constexpr uint32_t OUT_TAB = IN_TAB + INS;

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
    const uint32_t act_tb = get_tile_size(cb_in0);
    const uint32_t blk_bytes = blk * act_tb;
    const bool resident = nb <= Da;
    const uint32_t credit_addr = get_semaphore(sem_credit_id);
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(credit_addr);
    const uint32_t ring = get_write_ptr(cb_in0);
    const uint32_t nchunk = (nb + G - 1) / G;
#ifdef AMM_BIAS
    if (has_out == 1) {  // NAT: the bias tiles of this core's output columns (as astream_out.cpp)
        constexpr uint32_t cb_bias = AMM_BIAS;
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
#ifdef AMM_OUT_NOCW
    volatile tt_l1_ptr uint32_t* ow_post = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_OW_SEM));
    volatile tt_l1_ptr uint32_t* ow_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_OW_SEM + 1));
    volatile tt_l1_ptr uint32_t* ow_ent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_part));
    uint32_t ow_n = 0;
    auto ow_flush = [&](uint32_t last) {  // post the batch, wait until NCRISC has written it
        *ow_post = 0x8000 | last | ow_n;
        do {
            invalidate_l1_cache();
        } while (*ow_done == 0);
        *ow_done = 0;
        ow_n = 0;
    };
    auto out_write = [&](uint32_t src, uint32_t xy, uint32_t off, uint32_t bytes) {
        volatile tt_l1_ptr uint32_t* e = ow_ent + 4 * ow_n;
        e[0] = src;
        e[1] = xy;
        e[2] = off;
        e[3] = bytes;
        if (++ow_n == AMM_OW_BATCH) {
            ow_flush(0);
        }
    };
#else
    auto out_write = [&](uint32_t src, uint32_t xy, uint32_t off, uint32_t bytes) {
        noc_async_write(src, get_noc_addr(xy >> 16, xy & 0xFFFF, off), bytes);
    };
#endif

    // a run of n K tiles of tile row `row` starting at tile column k, inside one shard (sharded input)
    auto read_run = [&](uint32_t row, uint32_t k, uint32_t n, uint32_t l1) {
        const uint32_t s = (row / IMH) * INCOL + k / IKW;
        const uint32_t xy = kernel_compile_time_args[IN_TAB + s];
        const uint32_t off = in_addr + ((row % IMH) * IKW + k % IKW) * act_tb;
        noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFF, off), l1, n * act_tb);
    };

    {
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
        uint32_t next_issue = me, in_flight = 0;
        auto issue = [&](uint32_t c) {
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
                    const uint32_t row = mt0 + m;
                    if constexpr (KT8 > 0) {
                        uint32_t p = (b + boff) * kb, left = kb;
                        while (left) {
                            const uint32_t r = p / KR, t = p % KR;
                            const uint32_t dbank = r % 8, j = (r / 8) * KR + t;
                            const uint32_t nt = left < KR - t ? left : KR - t;  // tiles k, k+8, ... of this run
                            if constexpr (IN_MODE == 1 && NUM_DRAM_BANKS == 8) {
#ifdef AMM_RD1
                                amm_read<true>(  // FAB
#else
                                noc_async_read(
#endif
                                    get_noc_addr_from_bank_id<true>(dbank, in_addr + (row * KT8 + j) * act_tb),
                                    l1,
                                    nt * act_tb);
                                l1 += nt * act_tb;
                            } else if constexpr (IN_MODE == 2) {
                                for (uint32_t i = 0; i < nt; ++i) {
                                    read_run(row, 8 * (j + i) + dbank, 1, l1);
                                    l1 += act_tb;
                                }
                            } else {
                                const uint32_t page0 = row * Kt_in + 8 * j + dbank;
                                uint32_t bank = page0 % IN_NBANKS, off = in_addr + (page0 / IN_NBANKS) * act_tb;
                                for (uint32_t i = 0; i < nt; ++i) {
#ifdef AMM_RD1
                                    amm_read<IS_DRAM>(get_noc_addr_from_bank_id<IS_DRAM>(bank, off), l1, act_tb);
#else
                                    noc_async_read(get_noc_addr_from_bank_id<IS_DRAM>(bank, off), l1, act_tb);
#endif
                                    l1 += act_tb;
                                    bank += 8;
                                    while (bank >= IN_NBANKS) {
                                        bank -= IN_NBANKS;
                                        off += act_tb;
                                    }
                                }
                            }
                            p += nt;
                            left -= nt;
                        }
                    } else if constexpr (IN_MODE == 2) {
                        uint32_t k = (b + boff) * kb, left = kb;
                        while (left) {
                            const uint32_t room = IKW - k % IKW;
                            const uint32_t nt = left < room ? left : room;
                            read_run(row, k, nt, l1);
                            l1 += nt * act_tb;
                            k += nt;
                            left -= nt;
                        }
                    } else {
                        const uint32_t page = row * Kt_in + (b + boff) * kb;
                        uint32_t bank = page % IN_NBANKS;
                        uint32_t off = in_addr + (page / IN_NBANKS) * act_tb;
                        for (uint32_t k = 0; k < kb; ++k) {
#ifdef AMM_RD1
                            amm_read<IS_DRAM>(get_noc_addr_from_bank_id<IS_DRAM>(bank, off), l1, act_tb);
#else
                            noc_async_read(get_noc_addr_from_bank_id<IS_DRAM>(bank, off), l1, act_tb);
#endif
                            l1 += act_tb;
                            if (++bank == IN_NBANKS) {
                                bank = 0;
                                off += act_tb;
                            }
                        }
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
                while (next_issue < nchunk && in_flight < 4 &&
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
                    issue(c);
                    next_issue += S;
                    ++in_flight;
                }
                noc_async_read_barrier_with_trid((c % 15) + 1);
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
    if (has_out == 1) {
        DeviceZoneScopedN("O_WRITE");
#ifdef AMM_OUT_PAIR
        const uint32_t oc0 = c0 >> 1, ow = w >> 1;  // SwiGLU: one output tile per gate / up pair
#else
        const uint32_t oc0 = c0, ow = w;
#endif
        const uint32_t nt = m_r * ow;
        const uint32_t otb = get_tile_size(cb_out);
#ifdef AMM_OUT_DSTRIDE
        // NAT15 hotfix (DESIGN.md 2.75): a block-float tile below 32 rows (16x32 bf8 / bf4: 544 / 288 B) sits in a 64 B
        // slot of the out CB (AMM_OUT_DSTRIDE = the CB's page size, the packer's step); its bytes stay otb. Before: the
        // slots stepped by otb (every tile after the first read from the wrong place) and the DRAM fence read the last
        // 64 B of a 544 / 288 B write (32 mod 64 against its landing: BH DRAM reads need L1 == DRAM address mod 64).
        // Every other GATHER kernel compiles as before (#else branches)
        constexpr uint32_t ots = AMM_OUT_DSTRIDE;
#endif
        cb_wait_front(cb_out, nt);
        const uint32_t src0 = get_read_ptr(cb_out);
        if constexpr (OUT_MODE == 1) {
            const uint32_t cend = oc0 + ow < Nt_out ? oc0 + ow : Nt_out;  // a DRAM-sharded weight pads N
            for (uint32_t m = 0; m < m_valid; ++m) {
                const uint32_t row = mt0 + m;
#ifdef AMM_OUT_PERM_WB
                // permuted columns: adjacent computed columns are 8 output columns apart, one write per tile
                for (uint32_t n = oc0; n < cend; ++n) {
                    const uint32_t oc = AMM_OCOL(n);
                    const uint32_t s = (row / OMH) * ONCOL + oc / OKW;
                    const uint32_t xy = kernel_compile_time_args[OUT_TAB + s];
                    const uint32_t off = out_addr + ((row % OMH) * OKW + oc % OKW) * otb;
#ifdef AMM_OUT_DSTRIDE
                    out_write(src0 + (m * ow + n - oc0) * ots, xy, off, otb);
#else
                    out_write(src0 + (m * ow + n - oc0) * otb, xy, off, otb);
#endif
                }
#else
                for (uint32_t n = oc0; n < cend;) {
                    const uint32_t room = OKW - n % OKW;
                    const uint32_t run = cend - n < room ? cend - n : room;
                    const uint32_t s = (row / OMH) * ONCOL + n / OKW;
                    const uint32_t xy = kernel_compile_time_args[OUT_TAB + s];
                    const uint32_t off = out_addr + ((row % OMH) * OKW + n % OKW) * otb;
#ifdef AMM_OUT_DSTRIDE
                    for (uint32_t i = 0; i < run; ++i) {  // 64 B slots in the CB, otb-strided pages in the shard
                        out_write(src0 + (m * ow + n + i - oc0) * ots, xy, off + i * otb, otb);
                    }
#else
                    out_write(src0 + (m * ow + n - oc0) * otb, xy, off, run * otb);
#endif
                    n += run;
                }
#endif
            }
        } else {
            const auto s_out = TensorAccessor(out_args, out_addr);
            uint32_t t = 0;
#ifdef AMM_OUT_POSTED
            AmmOwFence fence;
#endif
            for (uint32_t m = 0; m < m_r; ++m) {
                for (uint32_t n = 0; n < ow; ++n) {
                    if (m < m_valid && oc0 + n < Nt_out) {
#ifdef AMM_OUT_POSTED
                        const uint32_t opg = (mt0 + m) * Nt_out + AMM_OCOL(oc0 + n);
#ifdef AMM_OUT_DSTRIDE
                        // the whole 64 B slot into the DRAM page's 64 B-aligned stride, as BANDS (astream_out.cpp)
                        fence.write(src0 + t * ots, s_out.get_noc_addr(opg), ots, opg % NUM_DRAM_BANKS,
                                    NOC_UNICAST_WRITE_VC);
#else
                        fence.write(src0 + t * otb, s_out.get_noc_addr(opg), otb, opg % NUM_DRAM_BANKS,
                                    NOC_UNICAST_WRITE_VC);
#endif
#else
#ifdef AMM_OUT_DSTRIDE
                        noc_async_write_page((mt0 + m) * Nt_out + AMM_OCOL(oc0 + n), s_out, src0 + t * ots);
#else
                        noc_async_write_page((mt0 + m) * Nt_out + AMM_OCOL(oc0 + n), s_out, src0 + t * otb);
#endif
#endif
                    }
                    ++t;
                }
            }
#ifdef AMM_OUT_POSTED
            fence.finish(src0);  // flushed first: the slots' data has left, the fence reads land there
#endif
        }
#ifdef AMM_OUT_NOCW
        ow_flush(0x4000);
#endif
        noc_async_write_barrier();
        cb_pop_front(cb_out, nt);
    }
#ifdef AMM_OUT_NOCW
    if (has_out != 1) {
        ow_flush(0x4000);
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
