// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 2D path: in0 (activation) sender. Same compile-time and runtime arguments and the same handshake with
// tt-metal's reader_bmm_tile_layout_in0_receiver.cpp as tt-metal's reader_bmm_tile_layout_in0_sender_padding.cpp,
// restricted to what automatmul builds (interleaved bf16 input, one batch, one output block per core, no sparsity,
// no fused op, no K padding). What differs: a K-block's reads are issued in page order (spread over the DRAM
// channels) without waiting for the previous block's multicast, and with IN0_NSLOT >= 3 the reads of block k + 1 are
// issued before block k is multicast. tt-metal's sender reads a block, waits, multicasts it, waits, then reads the
// next: read (~60 GB/s with a block's pages in flight) and multicast (~28 GB/s per row) never overlap.
// Runtime args: 0 in0 address, 1 first tile id, 2..5 multicast rectangle (x0, y0, x1, y1), 6 valid rows of the last
// M block. Compile-time args: as tt-metal's (1 Kt, 4 in0_block_w, 5 in0_block_h, 6 block tiles, 12 K-blocks,
// 15 / 16 sender / receiver semaphore ids, 17 destinations, 18 cores), then IN0_DRAM at 28.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#ifdef AMM_SPARSE
#if defined(AMM_RD1) && !defined(AMM_SP_RD_MAX)
#define AMM_SP_RD_MAX 1024  // KRN (DESIGN.md 2.41): under AMM_RD1 the sparsity rows' DRAM reads <= 1 KiB per command too
#endif
#include "amm_sparse.h"
#endif
#ifdef AMM_SP_ROLE
// SPM10 (DESIGN 2.93): sparse_matmul's multicast receivers run this kernel too (rt 9 = 1), so the sparse program has one
// kernel group. tt-metal dispatches every kernel group's binaries once per core range of the group (dispatch.cpp,
// ProgramBinaryCommandGenerator): with several groups a row, the receivers' own kernel split the cores into a sender and a
// receiver group of several rectangles each, and the kernels started 2.4-2.6 k cycles later (Galaxy 297309 / 295762
// zones). The receiver (amm_sp_in0r.cpp's logic, unchanged): the sender's ct (block_tiles 6, nblocks 12, semaphores 15 /
// 16, the mask accessor at AMM_SP_ACC_OFF); rt 2 / 3 its group's sender (NoC coordinates), rt 7 / 8 the mask and group.
static void amm_sp_in0_receiver() {
    constexpr uint32_t block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t nblocks = get_compile_time_arg_val(12);
    constexpr uint32_t sem_s_id = get_compile_time_arg_val(15);
    constexpr uint32_t sem_r_id = get_compile_time_arg_val(16);
    constexpr auto sp_args = TensorAccessorArgs<AMM_SP_ACC_OFF>();
    constexpr uint32_t cb_in0 = 0;
    const uint32_t snd_x = get_arg_val<uint32_t>(2), snd_y = get_arg_val<uint32_t>(3);
    const uint32_t sp_addr = get_arg_val<uint32_t>(7), g = get_arg_val<uint32_t>(8);

    const amm_sp::List lst = amm_sp::build_list<false, false, get_named_compile_time_arg_val("sp_T"),
                                                get_named_compile_time_arg_val("sp_E"),
                                                get_named_compile_time_arg_val("sp_pages"),
                                                get_named_compile_time_arg_val("sp_page_bytes"),
                                                get_named_compile_time_arg_val("sp_stride"),
                                                get_named_compile_time_arg_val("sp_idx"),
                                                get_named_compile_time_arg_val("sp_d0one"),
                                                get_named_compile_time_arg_val("sp_G"),
                                                get_named_compile_time_arg_val("sp_cap")>(
        TensorAccessor(sp_args, sp_addr), get_write_ptr(get_named_compile_time_arg_val("cb_sparsity")), g);
    const uint32_t ntot = lst.n * nblocks;

    const uint32_t sem_r_addr = get_semaphore(sem_r_id);
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
    const uint64_t snd_sem = get_noc_addr(snd_x, snd_y, get_semaphore(sem_s_id));
#ifdef AMM_SP_RES
    // the sender's replay rule (AMM_SP_RES below): item j replays when its in0 batch is item j - 1's
    uint32_t j = 0, kb = 0;
#endif
    for (uint32_t blk = 0; blk < ntot; ++blk) {
        cb_reserve_back(cb_in0, block_tiles);
#ifdef AMM_SP_RES
        const bool rep = j > 0 && lst.aux[j] == lst.aux[j - 1];
        if (++kb == nblocks) {
            kb = 0;
            ++j;
        }
        if (rep) {
            cb_push_back(cb_in0, block_tiles);  // the slot still holds this K block of the same activation rows
            continue;
        }
#endif
        DeviceZoneScopedN("I0R_WAIT");
        noc_semaphore_set(sem_r, INVALID);
        noc_semaphore_inc(snd_sem, 1);
        noc_semaphore_wait(sem_r, VALID);
        cb_push_back(cb_in0, block_tiles);
    }
}
#endif
// KRN (DESIGN.md 2.41): AMM_RD1 (host: the collectives' 2D programs, and any program built under fabric) reads each
// DRAM tile through amm_dram_read: <= 1 KiB per command on NoC1 (the fabric routers write acked on NoC1)
#ifdef AMM_RD1
#include "amm_rd1.h"
#define AMM_IN0_RD(src, dst, n) amm_dram_read(src, dst, n)
#else
#define AMM_IN0_RD(src, dst, n) noc_async_read(src, dst, n)
#endif
// GCL5 (C9, DESIGN.md 2.76): AMM_TERN: the fused addcmul's a / b block of this core (amm_tern.h), read in pieces after
// each K block's flag (outside the linked multicast), completed after the last block
#ifdef AMM_TERN
#include "amm_tern.h"
#endif
// GCL4 (two-tensor input): AMM_IN0_KSPL = KP: the activation is two tensors concatenated over K (tt-metal's two-tensor
// reduce-scatter x): K tiles [0, KP) from the prefix (rt 0, row stride KP), [KP, Kt) from the suffix (rt 8, row stride
// Kt - KP); every K block lies inside one tensor (the host's ibw divides KP). rt 9: this core's first row. Both
// interleaved in one buffer type: read_pages' bank loop (AMM_IN0_RD / the L1 read) with the tensor's base address;
// otherwise (either sharded, L1 / DRAM, or the two in different buffer types) AMM_IN0_ACC: each through its own
// TensorAccessor (the prefix's args at ct 29, the suffix's right after), read by AMM_IN0_RD
#ifdef AMM_IN0_KSPL
#if defined(AMM_SPARSE)
#error "AMM_IN0_KSPL reads one dense activation (no AMM_SPARSE)"
#endif
#define AMM_IN0_BASE kbase
#define AMM_IN0_RSTRIDE krs
#else
#define AMM_IN0_BASE in0_addr
#define AMM_IN0_RSTRIDE Kt
#endif

void kernel_main() {
#ifdef AMM_SP_ROLE
    if (get_arg_val<uint32_t>(9) != 0) {  // SPM10: a multicast receiver (above)
        amm_sp_in0_receiver();
        return;
    }
#endif
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t ibw = get_compile_time_arg_val(4);
    constexpr uint32_t bh = get_compile_time_arg_val(5);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t nblocks = get_compile_time_arg_val(12);
    constexpr uint32_t sem_s_id = get_compile_time_arg_val(15);
    constexpr uint32_t sem_r_id = get_compile_time_arg_val(16);
    constexpr uint32_t ndests = get_compile_time_arg_val(17);
    constexpr uint32_t ncores = get_compile_time_arg_val(18);
    constexpr uint32_t IN0_DRAM = get_compile_time_arg_val(28);
    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t NB = IN0_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t tile0 = get_arg_val<uint32_t>(1);
    const uint32_t x0 = get_arg_val<uint32_t>(2), y0 = get_arg_val<uint32_t>(3);
    const uint32_t x1 = get_arg_val<uint32_t>(4), y1 = get_arg_val<uint32_t>(5);
    const uint32_t rows = get_arg_val<uint32_t>(6);  // rows of this core inside the tensor (<= AMM_NOB x bh)
#ifndef AMM_NOB
#define AMM_NOB 1  // PF: output blocks per core, one after the other (M block j / AMM_NOBW: rows from tile0 + (j / AMM_NOBW) bh Kt)
#endif
#ifndef AMM_NOBW
#define AMM_NOBW 1  // PF: of them along N (the same activation rows for each)
#endif
#ifdef AMM_IN0_KSPL
    constexpr uint32_t KSP_P = AMM_IN0_KSPL, KSP_S = Kt - AMM_IN0_KSPL;
    static_assert(KSP_P > 0 && KSP_P < Kt && KSP_P % ibw == 0, "AMM_IN0_KSPL: a K block inside one tensor");
    const uint32_t in0b_addr = get_arg_val<uint32_t>(8);  // the K suffix
    const uint32_t krow0 = get_arg_val<uint32_t>(9);      // this core's first row (tile row of both tensors)
#endif

#ifdef AMM_IN0_TB
    // SPM2 (sparse, tt-metal's tiny tiles): a block-float th-row tile is read as its whole 64 B-aligned page (the
    // buffer's page stride and the CB slot)
    const uint32_t tb = AMM_IN0_TB;
#else
    const uint32_t tb = get_tile_size(cb_in0);
#endif
#ifdef AMM_IN0_PK
    // PK (DESIGN.md 2.103): an activation in th-row tiles (tt-metal's tiny tiles, th = 32 / AMM_IN0_PK) computed on
    // 32-row tiles. The CB's tiles are 32x32 (tb); each holds AMM_IN0_PK th-row pages of one K column stacked in page
    // order: page row h of K column w lands at 32-row tile (h / PK, w), byte (h % PK) x PB. One read per page as before
    // (rtb = PB bytes, the DRAM page stride); the compute's row MOP reads the stacked layout (mm_fast.h AMM_IN0_PK). The
    // host's bh (ct 5) and rows (rt 6) count th-row pages; block_tiles (ct 6) counts 32-row tiles.
#if defined(AMM_IN0_ACC) || defined(AMM_IN0_KSPL) || defined(AMM_SPARSE) || defined(AMM_IN1_SPLIT)
#error "AMM_IN0_PK: one dense interleaved activation (no accessor, K split, sparse or in1 split)"
#endif
    static_assert(AMM_IN0_PK == 2 || AMM_IN0_PK == 4, "AMM_IN0_PK: 16- or 8-row pages");
    constexpr uint32_t rtb = AMM_IN0_PKPB;
    constexpr uint32_t dstep = AMM_IN0_PK * AMM_IN0_PKPB;  // the next K column's 32-row tile
#else
    const uint32_t rtb = tb;
    const uint32_t dstep = tb;
#endif
#ifdef AMM_IN0_ACC
    // NAT-13 (the batched mode): a sharded activation read in place through its TensorAccessor (args from ct 29)
    constexpr auto in0_acc_args = TensorAccessorArgs<29>();
    const auto s0 = TensorAccessor(in0_acc_args, in0_addr);
#ifdef AMM_IN0_KSPL
    // GCL4 (two-tensor input): the K suffix's own accessor (its args after the prefix's)
    constexpr auto in0b_acc_args = TensorAccessorArgs<decltype(in0_acc_args)::next_compile_time_args_offset()>();
    const auto s0b = TensorAccessor(in0b_acc_args, in0b_addr);
#endif
#endif
#ifdef AMM_SPARSE
    // NWT R1 / SPM (sparse_matmul, DESIGN 2.43 R1): this core's items from the mask (or the index row), built here and,
    // from the same bytes, by the core's in1 reader-writer (kernels/amm_sparse.h). Item j's activation rows start at its
    // in0 batch (bh rows per batch), stored by the scan (no division per block). The core's in1 reader-writer (RISCV_0,
    // BRISC: the compute threads read the BRISC mailbox, as in tt-metal's sparse factory) sends the same count to the
    // compute threads. Mask / index accessor args from ct AMM_SP_ACC_OFF; scratch: cb_sparsity (the rows, the lists).
    constexpr auto sp_args = TensorAccessorArgs<AMM_SP_ACC_OFF>();
    const uint32_t sp_addr = get_arg_val<uint32_t>(7), sp_g = get_arg_val<uint32_t>(8);
    const amm_sp::List sp_list = amm_sp::build_list<false, false, get_named_compile_time_arg_val("sp_T"),
                                                    get_named_compile_time_arg_val("sp_E"),
                                                    get_named_compile_time_arg_val("sp_pages"),
                                                    get_named_compile_time_arg_val("sp_page_bytes"),
                                                    get_named_compile_time_arg_val("sp_stride"),
                                                    get_named_compile_time_arg_val("sp_idx"),
                                                    get_named_compile_time_arg_val("sp_d0one"),
                                                    get_named_compile_time_arg_val("sp_G"),
                                                    get_named_compile_time_arg_val("sp_cap")>(
        TensorAccessor(sp_args, sp_addr), get_write_ptr(get_named_compile_time_arg_val("cb_sparsity")), sp_g);
    const uint32_t sp_n = sp_list.n;
    auto sp_in0_of = [&](uint32_t j) -> uint32_t { return sp_list.aux[j]; };
#endif
    const uint32_t block_bytes = block_tiles * tb;
    const uint32_t sem_s_addr = get_semaphore(sem_s_id);
    const uint32_t sem_r_addr = get_semaphore(sem_r_id);
    volatile tt_l1_ptr uint32_t* sem_s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_s_addr);
    volatile tt_l1_ptr uint32_t* sem_r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_r_addr);
    *sem_r = VALID;
    const uint64_t mc_flag = get_noc_multicast_addr(x0, y0, x1, y1, sem_r_addr);

#ifndef IN0_NSLOT
#define IN0_NSLOT 2
#endif
    // IN0_PFCAP = n > 0 (AMM_IN0_PFCAP): of the prefetched block k + 1, issue only the first n pages before block k's
    // multicast and the rest right after its flag. The host passes 32 by default (_mm2d.py, AMM_IN0_PFCAP; 0 turns
    // the split off and is this kernel's value when the define is absent). With a whole block issued first (n = 0),
    // the issue stalls once the row's responses saturate the path (MEAS_cp s6: 112 pages at 74 cycles each = ~8.3k cycles) and
    // holds block k's multicast, complete in L1, for that long. No read is issued between the first linked data packet
    // and the flag that closes the link (CATALOG NOC-28): the rest goes out after the flag has left.
    // Only blocks of more than IN0_PFMIN DRAM pages are split: below that the issue does not stall (MEAS_dm s10A: one
    // reader never stalls; the row stalls from ~48 requests per reader), and splitting only delays the rest of the
    // block by the multicast (W5, p02t05: qsa_kv M=1024 ibw 4 / 8 with 16 / 32 pages +9 / +3 % when split; L1 input +4 %).
#ifndef IN0_PFCAP
#define IN0_PFCAP 0
#endif
#ifndef IN0_PFMIN
#define IN0_PFMIN 48
#endif
    // IN0_PFWAIT = 1 (the factory's default since INT4; debug hook IN0_PFWAIT=0: absent, 0, the earlier kernel): the
    // prefetch of block k + 1 does not depend on
    // one instant. When the own slot is not free at the check, the sender keeps polling it while it waits for block k's
    // reads (the trid barrier) and for the receivers (sem_s), and issues the prefetch as soon as the slot frees. Both
    // waits come before block k's linked multicast opens (no read inside an open link, CATALOG NOC-28); same RISC, same
    // NoC. If the slot frees only during the multicast, the next iteration reads block k + 1 after the flag, as today.
    // Why (DESIGN.md 2.37): with the sender faster than compute (its stream n tp < t_blk) it drifts ahead until the
    // one-instant check fails by a few cycles; the skipped block is then read after the multicast (read and multicast
    // serial), compute stalls, and the sender settles into a prefetch 1,1,1,0 orbit (+14 % on dt_dn fp32 m1024).
#ifndef IN0_PFWAIT
#define IN0_PFWAIT 0
#endif
    // TINY15 (DESIGN.md 2.97 TINY15, hook TINY_PKK=p): AMM_IN0_PF2: the prefetch of block k + 1 with two slots (PK's
    // two-block calls): the same check as with three (the own slot of block k + 1 free: every earlier block popped by
    // this core's compute, cb_pages_reservable_at_back of both slots), the same flush of that slot's earlier multicast
#ifndef AMM_IN0_PF2
#define AMM_IN0_PF2 0
#endif
    constexpr uint32_t PFCAP = IN0_DRAM == 1 ? IN0_PFCAP : 0;
    constexpr uint32_t PFMIN = IN0_PFMIN;
    // pages of global K block g (output block g / nblocks, K block g % nblocks): rows past the tensor are not read
    auto npages_of = [&](uint32_t g) -> uint32_t {
#ifdef AMM_SPARSE
        (void)g;
        return (rows < bh ? rows : bh) * ibw;  // every item: one row block of `rows` valid rows (rt arg 6)
#else
        const uint32_t r0 = (g / nblocks / AMM_NOBW) * bh;
        return r0 >= rows ? 0 : (rows - r0 < bh ? rows - r0 : bh) * ibw;
#endif
    };
    // reads of pages [p0, p1) of global K-block g (page p = row p / ibw, column p % ibw) into the slot at l1 + p * tb
    auto read_pages = [&](uint32_t g, uint32_t l1, uint32_t p0, uint32_t p1) {
        const uint32_t blk = g % nblocks;
        noc_async_read_set_trid((g % 15) + 1);
        const uint32_t h0 = p0 / ibw, h1 = (p1 + ibw - 1) / ibw;
        // page order (bank and offset by counters, no division per page)
#ifdef AMM_SPARSE
        uint32_t prow = tile0 + sp_in0_of(g / nblocks) * bh * Kt + blk * ibw + h0 * Kt;
#elif defined(AMM_IN0_KSPL)
        // K block blk from the prefix (row stride KP) or the suffix (row stride Kt - KP)
        const bool kpre = blk * ibw < KSP_P;
        const uint32_t krs = kpre ? KSP_P : KSP_S;
        const uint32_t kbase = kpre ? in0_addr : in0b_addr;
        uint32_t prow = (krow0 + (g / nblocks / AMM_NOBW) * bh + h0) * krs + (kpre ? blk * ibw : blk * ibw - KSP_P);
#else
        uint32_t prow = tile0 + (g / nblocks / AMM_NOBW) * bh * Kt + blk * ibw + h0 * Kt;
#endif
        uint32_t dst = l1 + p0 * tb;
#if defined(AMM_IN0_PK) && defined(AMM_IN0_PKST)
        // TINY15 (DESIGN.md 2.97 TINY15, hook TINY_PKK=s): the stacked th-row pages issued bank by bank on the read
        // command buffer's sticky state: per bank the door's NoC coordinate and the page size once (set_state), per
        // page only the source offset, the destination and the send (noc_async_read writes the coordinate and the size
        // on every page). The same requests (address, size, NoC, static VC, transaction id) in a bank-major order;
        // pages of at most 1 KiB, so no AMM_RD1 split applies. Whole rows only (p0 on a row start), else the loop below
        if constexpr (IN0_DRAM == 1 && rtb <= 1024) {
            if (p0 % ibw == 0) {
                const uint32_t trid = (g % 15) + 1;
                for (uint32_t b = 0; b < NB; ++b) {
                    const uint64_t ba = get_noc_addr_from_bank_id<true>(b, 0);
                    noc_async_read_one_packet_set_state(ba, rtb);
                    noc_async_read_set_trid(trid);
                    const uint32_t blo = static_cast<uint32_t>(ba) + AMM_IN0_BASE;
                    uint32_t pr = prow;  // row h's first page
                    for (uint32_t h = h0; h < h1; ++h) {
                        const uint32_t wh = (h + 1) * ibw <= p1 ? ibw : p1 - h * ibw;
                        uint32_t w = (b + NB - pr % NB) % NB;  // the row's first column in bank b
                        uint32_t page = pr + w;
                        uint32_t d = l1 + ((h / AMM_IN0_PK) * ibw * AMM_IN0_PK + w * AMM_IN0_PK + h % AMM_IN0_PK) * rtb;
                        for (; w < wh; w += NB) {
                            noc_async_read_one_packet_with_state<true>(blo + (page / NB) * rtb, d);
                            page += NB;
                            d += NB * dstep;
                        }
                        pr += AMM_IN0_RSTRIDE;
                    }
                }
                noc_async_read_set_trid(0);
                return;
            }
        }
#endif
        for (uint32_t h = h0; h < h1; ++h) {
            const uint32_t wl = h == h0 ? p0 - h0 * ibw : 0;
            const uint32_t wh = (h + 1) * ibw <= p1 ? ibw : p1 - h * ibw;
            const uint32_t page = prow + wl;
#ifdef AMM_IN0_ACC
#ifdef AMM_IN0_KSPL
            if (!kpre) {  // GCL4: a suffix block through the suffix's accessor
                for (uint32_t w = wl; w < wh; ++w) {
                    AMM_IN0_RD(s0b.get_noc_addr(page + (w - wl)), dst, tb);
                    dst += tb;
                }
            } else
#endif
            for (uint32_t w = wl; w < wh; ++w) {
                AMM_IN0_RD(s0.get_noc_addr(page + (w - wl)), dst, tb);
                dst += tb;
            }
#else
#ifdef AMM_IN0_PK
            dst = l1 + ((h / AMM_IN0_PK) * ibw * AMM_IN0_PK + wl * AMM_IN0_PK + h % AMM_IN0_PK) * rtb;  // (PK: shifts)
#endif
            uint32_t bank = page % NB, off = AMM_IN0_BASE + (page / NB) * rtb;
            for (uint32_t w = wl; w < wh; ++w) {
                if constexpr (IN0_DRAM == 1) {
                    AMM_IN0_RD(get_noc_addr_from_bank_id<true>(bank, off), dst, rtb);
                } else {
                    noc_async_read(get_noc_addr_from_bank_id<false>(bank, off), dst, rtb);
                }
                dst += dstep;
                if (++bank == NB) {
                    bank = 0;
                    off += rtb;
                }
            }
#endif
            prow += AMM_IN0_RSTRIDE;
        }
        // rows past the tensor (last M block) keep whatever the slot held: their outputs are not written
        noc_async_read_set_trid(0);
    };
#ifdef AMM_IN1_SPLIT
    // NWT-3 (the batched mode, a weight in L1; mm2d_in1_sender_writer.cpp AMM_IN1_SPLIT): this RISC reads the odd tiles
    // (h pcn + w odd) of every in1 block on NoC1 into the slot the in1 RISC posts (ILNOC1's handshake: sem AMM_IL_SEM =
    // the in1 RISC's block count, + 1 the slot address, + 2 this RISC's count), under the in0 block's transaction id
    // (one barrier covers both). Weight geometry: ct AMM_SPLIT_CT.. (stride_h, stride_w, next block stride, KtNt, ibw,
    // pcn, tile bytes, aligned tile bytes), the weight's accessor args from ct AMM_SPLIT_CT + 8, its address and this
    // core's first weight tile in rt args 7 / 8.
    constexpr uint32_t sp1_sh = get_compile_time_arg_val(AMM_SPLIT_CT), sp1_sw = get_compile_time_arg_val(AMM_SPLIT_CT + 1);
    constexpr uint32_t sp1_nbs = get_compile_time_arg_val(AMM_SPLIT_CT + 2), sp1_ktnt = get_compile_time_arg_val(AMM_SPLIT_CT + 3);
    constexpr uint32_t sp1_bh = get_compile_time_arg_val(AMM_SPLIT_CT + 4), sp1_bw = get_compile_time_arg_val(AMM_SPLIT_CT + 5);
    constexpr uint32_t sp1_tb = get_compile_time_arg_val(AMM_SPLIT_CT + 6), sp1_atb = get_compile_time_arg_val(AMM_SPLIT_CT + 7);
    constexpr auto sp1_args = TensorAccessorArgs<AMM_SPLIT_CT + 8>();
    const auto sp1 = TensorAccessor(sp1_args, get_arg_val<uint32_t>(7));
    const uint32_t sp1_t0 = get_arg_val<uint32_t>(8);
    volatile tt_l1_ptr uint32_t* sp1_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* sp1_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* sp1_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));
    auto sp1_read = [&](uint32_t g) {  // global block g = batch g / nblocks, K block g % nblocks
        while (*sp1_go < g + 1) {
            invalidate_l1_cache();
        }
        const uint32_t l1 = *sp1_addr;
        const uint32_t t0 = sp1_t0 + (g / nblocks) * sp1_ktnt + (g % nblocks) * sp1_nbs;
        noc_async_read_set_trid((g % 15) + 1);
        for (uint32_t h = 0; h < sp1_bh; ++h) {
            for (uint32_t w = (h * sp1_bw) & 1 ? 0 : 1; w < sp1_bw; w += 2) {
                noc_async_read(sp1.get_noc_addr(t0 + h * sp1_sh + w * sp1_sw), l1 + (h * sp1_bw + w) * sp1_atb, sp1_tb);
            }
        }
        noc_async_read_set_trid(0);
    };
#endif
#ifdef AMM_ILS
    // NAT28 ILS (DESIGN.md 2.112; mm2d_in1_sender_writer.cpp AMM_ILS): on the corner core (rt AMM_ILS_RT = 1) this RISC
    // also reads in1 block columns [w1, we) of every K block on its NoC into the slot the in1 RISC posts (ILNOC1's
    // handshake: sem AMM_IL_SEM = the in1 RISC's block count, + 1 the slot address, + 2 this RISC's count), after its own
    // in0 block's issue and before the prefetch, under transaction id ILS_TRID(blk) (no in0 block in flight uses it: in0
    // block g has (g % 15) + 1, at most blocks blk and blk + 1 are in flight, and this block's in1 reads land before
    // iteration blk ends). Event-driven: the reads go out as soon as the slot is posted, the count as soon as they have
    // landed, polled in this sender's waits (both before the linked multicast opens: no read inside an open link); what
    // is left after the block's flag and push completes there (the flag has left first). Other in0 senders: rt 0, none.
    // The count (mm2d_in1_sender_writer.cpp AMM_ILS): 1 once block 0's rows [0, ibw / 2) have landed (id ILS_TRID), the
    // in1 RISC multicasting them ahead (the fill), g + 2 once block g has (block 0's other rows under ILS_TRID2). Block 0
    // has no prefetch of block 1 here (it would hold block 0's multicast behind its issue; block 1 is read at iteration
    // 1's start, one block of compute ahead of its use).
    // Args: ct AMM_ILS_CT.. (row stride, column stride, next block stride, block height, block width, tile bytes, aligned
    // tile bytes), the weight's accessor args from ct AMM_ILS_CT + 7; rt AMM_ILS_RT.. (on, w1, we, address, first tile)
#if defined(AMM_IN1_SPLIT) || defined(AMM_SPARSE) || defined(AMM_SP_RES) || defined(AMM_TERN) || defined(AMM_SP_ROLE)
#error "AMM_ILS: the 2D program's dense in0 sender only"
#endif
#define ILS_TRID(g) ((((g) + 8) % 15) + 1)
#define ILS_TRID2(g) ((((g) + 12) % 15) + 1)
    constexpr uint32_t ils_sh = get_compile_time_arg_val(AMM_ILS_CT), ils_sw = get_compile_time_arg_val(AMM_ILS_CT + 1);
    constexpr uint32_t ils_nbs = get_compile_time_arg_val(AMM_ILS_CT + 2);
    constexpr uint32_t ils_bh = get_compile_time_arg_val(AMM_ILS_CT + 3), ils_bw = get_compile_time_arg_val(AMM_ILS_CT + 4);
    constexpr uint32_t ils_tb = get_compile_time_arg_val(AMM_ILS_CT + 5), ils_atb = get_compile_time_arg_val(AMM_ILS_CT + 6);
    constexpr auto ils_args = TensorAccessorArgs<AMM_ILS_CT + 7>();
    const bool ils_on = get_arg_val<uint32_t>(AMM_ILS_RT) != 0;
    const uint32_t ils_w1 = get_arg_val<uint32_t>(AMM_ILS_RT + 1), ils_we = get_arg_val<uint32_t>(AMM_ILS_RT + 2);
    const auto ils_s1 = TensorAccessor(ils_args, get_arg_val<uint32_t>(AMM_ILS_RT + 3));
    const uint32_t ils_t0 = get_arg_val<uint32_t>(AMM_ILS_RT + 4);
    volatile tt_l1_ptr uint32_t* ils_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM));
    volatile tt_l1_ptr uint32_t* ils_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 1));
    volatile tt_l1_ptr uint32_t* ils_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(AMM_IL_SEM + 2));
    constexpr uint32_t ils_h1 = ils_bh / 2;
    bool ils_iss = true, ils_dn = true, ils_hdn = true;  // this block's in1 reads issued / first rows / all counted
    auto ils_poll = [&](uint32_t g) {
        if (!ils_iss) {
            invalidate_l1_cache();
            if (*ils_go >= g + 1) {
                const uint32_t l1b = *ils_addr;
                noc_async_read_set_trid(ILS_TRID(g));
                uint32_t row = ils_t0 + g * ils_nbs + ils_w1 * ils_sw;
                uint32_t l1r = l1b + ils_w1 * ils_atb;
                ils_hdn = !(g == 0 && ils_h1 > 0);
                for (uint32_t h = 0; h < ils_bh; ++h) {
                    if (!ils_hdn && h == ils_h1) {
                        noc_async_read_set_trid(ILS_TRID2(g));
                    }
                    uint32_t tid = row, d = l1r;
                    for (uint32_t w = ils_w1; w < ils_we; ++w) {
                        AMM_IN0_RD(ils_s1.get_noc_addr(tid), d, ils_tb);
                        tid += ils_sw;
                        d += ils_atb;
                    }
                    row += ils_sh;
                    l1r += ils_bw * ils_atb;
                }
                noc_async_read_set_trid(0);
                ils_iss = true;
            }
        }
        if (ils_iss && !ils_hdn && ncrisc_noc_read_with_transaction_id_flushed(noc_index, ILS_TRID(g))) {
            *ils_done = 1;  // block 0's first rows
            ils_hdn = true;
        }
        if (ils_iss && ils_hdn && !ils_dn && ncrisc_noc_read_with_transaction_id_flushed(noc_index, ILS_TRID(g)) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, ILS_TRID2(g))) {
            *ils_done = g + 2;
            ils_dn = true;
        }
    };
#define AMM_ILS_NOPF(g) (ils_on && (g) == 0)
#define AMM_ILS_POLL(g) ils_poll(g)
#else
#define AMM_ILS_POLL(g)
#define AMM_ILS_NOPF(g) false
#endif
    const uint32_t cb_base = get_write_ptr(cb_in0);  // the CB's first slot (fresh program: write pointer at base)
    uint32_t slot = 0;
    bool prefetched = false;
#ifdef AMM_TERN
    auto tern = amm_tern::make_reader();
#endif
#ifdef AMM_SPARSE
    const uint32_t ntot = sp_n * nblocks;  // NWT R1: the items this core's group got
#else
    constexpr uint32_t ntot = AMM_NOB * nblocks;
#endif
#ifdef AMM_SP_RES
    // SPM (DESIGN 2.43 R1): the resident activation: the CB has one slot per K block (IN0_NSLOT = nblocks), so block k
    // of every item lands in slot k; an item whose in0 batch is the previous item's replays the slots (reserve, push:
    // the data is still there), no read. sp_j: the item of block blk + 1 (counted, no division).
    uint32_t sp_j = 0, sp_kb = 0;
    auto sp_rep = [&](uint32_t j) -> bool { return j > 0 && sp_list.aux[j] == sp_list.aux[j - 1]; };
#define AMM_SP_PF_OK &&!sp_rep(sp_j)
#else
#define AMM_SP_PF_OK
#endif
    for (uint32_t blk = 0; blk < ntot; ++blk) {  // blk: global K block (AMM_NOB output blocks x nblocks)
#ifdef AMM_SP_RES
        const bool sp_this_rep = sp_rep(sp_j);
        if (++sp_kb == nblocks) {
            sp_kb = 0;
            ++sp_j;
        }
        if (sp_this_rep) {
            cb_reserve_back(cb_in0, block_tiles);
            cb_push_back(cb_in0, block_tiles);
            slot = (slot + 1) % IN0_NSLOT;
            prefetched = false;
            continue;
        }
#endif
        cb_reserve_back(cb_in0, block_tiles);
        const uint32_t l1 = cb_base + slot * block_bytes;
        const uint32_t npages = npages_of(blk);
        if (!prefetched) {
            read_pages(blk, l1, 0, npages);
        }
        prefetched = false;
#ifdef AMM_IN1_SPLIT
        sp1_read(blk);
#endif
#ifdef AMM_ILS
        ils_iss = !ils_on;
        ils_dn = !ils_on;
        ils_poll(blk);  // NAT28 ILS: this block's in1 columns right after its in0 issue, if the slot is posted
#endif
        uint32_t rest0 = 0xffffffffu;  // pages of block blk + 1 issued before this block's flag (all: no rest)
        uint32_t next_l1 = 0;
#if IN0_PFWAIT
        // the prefetch of block blk + 1 if the own slot is free now (and not issued yet in this iteration)
        auto try_pf = [&]() {
            if constexpr (IN0_NSLOT > 2 || AMM_IN0_PF2) {
                if (!prefetched && blk + 1 < ntot AMM_SP_PF_OK && !AMM_ILS_NOPF(blk) && cb_pages_reservable_at_back(cb_in0, 2 * block_tiles)) {
                    noc_async_writes_flushed();  // that slot's earlier multicast has left
                    next_l1 = cb_base + ((slot + 1) % IN0_NSLOT) * block_bytes;
                    const uint32_t np1 = npages_of(blk + 1);
                    rest0 = (PFCAP > 0 && np1 > PFMIN && PFCAP < np1) ? PFCAP : np1;
                    read_pages(blk + 1, next_l1, 0, rest0);
                    prefetched = true;
                }
            }
        };
        try_pf();
        {
            DeviceZoneScopedN("I0_READ");
            // noc_async_read_barrier_with_trid, polling the own slot meanwhile
            const uint32_t trid = (blk % 15) + 1;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
            while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                if (!prefetched) {
                    try_pf();
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                }
                AMM_ILS_POLL(blk);
            }
            invalidate_l1_cache();
        }
#ifndef SKIP_MCAST
        {
            DeviceZoneScopedN("I0_RECV");
            // noc_semaphore_wait(sem_s, ndests), polling the own slot meanwhile (the link is not open yet)
            while (true) {
                invalidate_l1_cache();
                if (*sem_s == ndests) {
                    break;
                }
                try_pf();
                AMM_ILS_POLL(blk);
            }
        }
#endif
#else
        if constexpr (IN0_NSLOT > 2 || AMM_IN0_PF2) {
            // only if the next slot is already free (the sender's own compute has released block blk + 1 - IN0_NSLOT):
            // waiting for it here would hold block blk's multicast, which the whole row waits for, on this core
            if (blk + 1 < ntot AMM_SP_PF_OK && !AMM_ILS_NOPF(blk) && cb_pages_reservable_at_back(cb_in0, 2 * block_tiles)) {
                noc_async_writes_flushed();  // that slot's earlier multicast has left
                next_l1 = cb_base + ((slot + 1) % IN0_NSLOT) * block_bytes;
                const uint32_t np1 = npages_of(blk + 1);
                rest0 = (PFCAP > 0 && np1 > PFMIN && PFCAP < np1) ? PFCAP : np1;
                read_pages(blk + 1, next_l1, 0, rest0);
                prefetched = true;
            }
        }
        {
            DeviceZoneScopedN("I0_READ");
#ifdef AMM_ILS
            // (NAT28 ILS: the barrier polled, the in1 columns meanwhile)
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
            while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, (blk % 15) + 1)) {
                ils_poll(blk);
            }
            invalidate_l1_cache();
#else
            noc_async_read_barrier_with_trid((blk % 15) + 1);
#endif
        }
#ifndef SKIP_MCAST
        // every receiver has reserved its slot
        {
            DeviceZoneScopedN("I0_RECV");
#ifdef AMM_ILS
            while (true) {  // (NAT28 ILS: polled, the in1 columns meanwhile)
                invalidate_l1_cache();
                if (*sem_s == ndests) {
                    break;
                }
                ils_poll(blk);
            }
#else
            noc_semaphore_wait(sem_s, ndests);
#endif
        }
#endif
#endif
#ifndef SKIP_MCAST
        noc_semaphore_set(sem_s, 0);
        {
            DeviceZoneScopedN("I0_MCAST");
            noc_async_write_multicast(l1, get_noc_multicast_addr(x0, y0, x1, y1, l1), block_bytes, ncores, true);
            noc_async_writes_flushed();  // BH: the data must leave before the flag is multicast
        }
        noc_semaphore_set_multicast(sem_r_addr, mc_flag, ncores);
#endif
        if constexpr (PFCAP > 0) {
            if (prefetched && rest0 < npages_of(blk + 1)) {
                noc_async_writes_flushed();  // the flag has left: the link is closed before any further read
                read_pages(blk + 1, next_l1, rest0, npages_of(blk + 1));
            }
        }
        cb_push_back(cb_in0, block_tiles);
#ifdef AMM_IN1_SPLIT
        *sp1_done = blk + 1;  // after the trid barrier: this block's odd in1 tiles have landed
#endif
#ifdef AMM_ILS
        if (!ils_iss) {
            noc_async_writes_flushed();  // NAT28 ILS: the flag has left (the link is closed) before these reads
        }
        while (!(ils_iss && ils_dn)) {  // this block's in1 columns issued and landed, the count posted
            ils_poll(blk);
        }
#endif
#ifdef AMM_TERN
        noc_async_writes_flushed();  // the flag has left: the link is closed before these reads
        tern.after_block(blk);
#endif
        slot = (slot + 1) % IN0_NSLOT;
    }
#ifdef AMM_TERN
    tern.finish();
#endif
    noc_async_write_barrier();
}
