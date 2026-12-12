// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GDN decode stage (tt/mk/gdn_stage.py; layouts in gdn_common.hpp, math in gdn_sfpu.hpp).
// Item = (user b, local v-head `head`). SPLIT cores share an item (value-column blocks: core `blk` owns value tiles
// blk * NV .. + NV - 1, NV = 4 / SPLIT); a core runs items b = b0, b0 + bstep, ... (nb of them), one at a time:
//   BRISC  gdn_reader<C>: head constants + scatter table once; per item: its state tiles (trid 1), the conv record and
//          the in_proj row pieces (trid 2: q, k of k-head head / 2; v, z, a, b of the head), scattered into the compact
//          VEC tile while the state lands; the new conv record (old slots 1, 2 + current input) composed in CB_RECW by
//          local DMA.
//   TRISC  gdn_compute<C>: W1 prologue (conv, silu, g, beta) / prep / pass 1 / mid; W2..W5 pass 2 per key tile ->
//          CB_ST; W6 gated norm -> CB_ON (SPLIT > 1: over the four o planes of the item's cores, from CB_PIN).
//   NCRISC gdn_writer<C>: SPLIT > 1: this core's o planes to its peers (CB_PIN slots + semaphore XSEM, cumulative);
//          block 0 writes the new conv record (after the exchange: every peer has read the old one); the state tiles
//          in place; the bf16 output row (NV x 32 values) into row b of the [TR, 1024] output tiles (face-row writes);
//          SIGNAL_SEM += 1 on each consumer at the end.
// Slot selector (C::SEL, speculative decoding, doc/SPEC_DESIGN.md D3): rows and state slots are decoupled. sel (int32
// [1, 32], one 128-B page) holds per row b: bits 0..15 the slot its state / conv record is read from, bits 16..31 the
// slot it writes (rollback = the next step reads the accepted row's slot: no copies; spec on / off buckets share one
// slot layout). Chain mode (C::CH > 1, needs SEL): rows come in chains of CH consecutive rows (one user's committed
// token + CH - 1 drafts); a core runs whole chains (b0 / bstep / nb count chains * CH items in chain units:
// b = (b0 + (j / CH) bstep) CH + j % CH). Row i > 0 of a chain reads the state row i - 1 wrote (this core's own value
// block: the writer bumps the local semaphore CHSEM once each item's state is in DRAM; the read slot bits are ignored)
// and the conv record the reader composed for row i - 1 (CB_CHR, every block).
// Config C: static constexpr members (see gdn_standalone_cfg.hpp for the list); every fp32 CB the compute unpacks
// (VEC, CONV, HC, S, VEC2, DELTA, PIN) must be UnpackToDestFp32; DST full sync (8 fp32 tiles).
#pragma once

#include <cstdint>

#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_common.hpp"

// C::ABL (timing ablations only, results invalid; builder: env QMK_ABL_GDN, tt/mk/abl.py; standalone: define
// GDN_ABL): 1 no SFPU math, 2 no pass1/pass2 (recurrence math), 4 no reader scatter, 8 no state DMA (reader +
// writer), 16 no conv/gate math (gdn_pre: conv, silu, g, beta; gdn_prep; gdn_norm: gated norm). Every CB
// reserve/push/wait/pop, barrier and semaphore stays (sync kept), so a bit removes only that work's time.
#ifndef GDN_ABL
#define GDN_ABL 0
#endif
// GDN_TS (timeline probe): wall-clock stamps into CB_TS (words: reader 0.., compute pack thread 32.., writer 64..)
#if defined(GDN_TS)
#define GDN_CLK() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
#define GDN_STAMP_DM(i) (reinterpret_cast<volatile uint32_t*>(get_write_ptr(C::CB_TS)))[(i)] = GDN_CLK()
#define GDN_STAMP_PK(i) \
    PACK(((reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(C::CB_TS).fifo_wr_ptr << 4))[(i)] = GDN_CLK()))
#elif defined(QMK_PROBE_ADDR)
// builder probe: the first item's phases as qmk marks 104-106 (reader: input in, scatter, state issued), 108-110
// (compute: W1, W2..W5, W6 done), 112 (writer: first row written)
#define GDN_STAMP_DM(i)             \
    {                               \
        const uint32_t gi_ = (i);   \
        if (gi_ >= 1 && gi_ <= 3) { \
            qmk::mark(103 + gi_);   \
        } else if (gi_ == 65) {     \
            qmk::mark(112);         \
        }                           \
    }
#define GDN_STAMP_PK(i)               \
    {                                 \
        const uint32_t gi_ = (i);     \
        if (gi_ >= 33 && gi_ <= 35) { \
            qmk::mark(75 + gi_);      \
        }                             \
    }
#else
#define GDN_STAMP_DM(i)
#define GDN_STAMP_PK(i)
#endif
// math gates (C in scope): M any SFPU math (bit 1), P the recurrence passes (bits 1, 2), G conv/gate (bits 1, 16)
#define GDN_M(x)                    \
    if constexpr (!(C::ABL & 1u)) { \
        x;                          \
    }
#define GDN_P(x)                    \
    if constexpr (!(C::ABL & 3u)) { \
        x;                          \
    }
#define GDN_G(x)                     \
    if constexpr (!(C::ABL & 17u)) { \
        x;                           \
    }

struct GdnRt {
    uint32_t head, blk, b0, bstep, nb;
    uint32_t in_addr, conv_addr, hc_addr, s_addr, out_addr;
    uint32_t wait_target;  // WAIT_SEM: cumulative count to wait for before the first in_proj read
    uint32_t n_cons;       // SIGNAL_SEM: consumers ...
    uint32_t cons_arg0;    // ... their NoC (x, y) pairs from this runtime-arg index
    uint32_t peers_arg0;   // SPLIT > 1: NoC (x, y) of the item's other cores (block order, self skipped)
    uint32_t xbase;        // SPLIT > 1: items exchanged by this core earlier in this launch (cumulative XSEM, PIN slot)
    uint32_t in_x, in_y;   // IN_MODE 1: NoC of the core holding the in_proj tiles (and the WAIT_SEM it waits on)
    uint32_t hold_arg0;    // IN_MODE 2: runtime-arg index of the holders' NoC (x, y) pairs
    uint32_t pos_addr;     // C::POS: int32 [1, 32] positions (one 128-B page; -1 = inactive row: no state write)
    uint32_t out_x, out_y;  // OUT_MODE 1: NoC of the core holding the output tiles
    uint32_t sel_addr;      // C::SEL: int32 [1, 32] per row read slot | write slot << 16 (one 128-B page)
};

namespace gdn {
// a semaphore id, or none (-1 in a hand-written config, 0xFFFFFFFF from the builder)
constexpr bool sem_on(int64_t s) { return s >= 0 && s != 0xFFFFFFFFll; }
// byte offset of row b, column half hf (0: columns 0..15, 1: 16..31) in a [TR, 32] tile of E-byte elements
constexpr uint32_t row_off(uint32_t tr, uint32_t e, uint32_t b, uint32_t hf) {
    const uint32_t fr = tr < 16 ? tr : 16;
    return ((b / fr) * 2 + hf) * fr * 16 * e + (b % fr) * 16 * e;
}
}  // namespace gdn

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#endif

#if defined(COMPILE_FOR_BRISC)
template <class C>
FORCE_INLINE void gdn_reader(const GdnRt& a) {
    using namespace gdn;
    constexpr uint32_t NV = 4 / C::SPLIT;
    if (a.nb == 0) {
        return;
    }
    constexpr uint32_t E = C::IN_FP32 ? 4 : 2;
    constexpr uint32_t IN_TILE = C::IN_TR * 32 * E;
    // IN_MODE 0: interleaved tensor (L1 / DRAM); 1: tiles at in_addr + t * IN_TILE on core (in_x, in_y) (matvec OutL1);
    // 2: split over IN_H holder cores (holder i: tiles [i IN_P, (i + 1) IN_P) at in_addr + (t - i IN_P) * IN_TILE; NoC
    // (x, y) pairs from runtime arg hold_arg0): the GDN cores' small reads spread over the holders (one holder serving
    // every GDN core's ~33 reads was the input bottleneck: arrival spread ~8.5 ns per read in the core count)
    const auto in_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<C::IN_DRAM != 0>(), a.in_addr, IN_TILE);
    auto in_noc = [&](uint32_t page, uint32_t off) -> uint64_t {
        if constexpr (C::IN_MODE == 1) {
            return get_noc_addr(a.in_x, a.in_y, a.in_addr + page * IN_TILE + off);
        } else if constexpr (C::IN_MODE == 2) {
            const uint32_t hi = page / C::IN_P;
            return get_noc_addr(
                get_arg_val<uint32_t>(a.hold_arg0 + 2 * hi),
                get_arg_val<uint32_t>(a.hold_arg0 + 2 * hi + 1),
                a.in_addr + (page - hi * C::IN_P) * IN_TILE + off);  // fmt: skip
        } else {
            return in_acc.get_noc_addr(page, off);
        }
    };
    const auto cv_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.conv_addr, REC_BYTES);
    const auto hc_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.hc_addr, HC_PAGE);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.s_addr, TILE32);
    const uint32_t h = a.head;
    // C::SEL: CB_CHR (no reserve/push) = the record composed for the previous chain row | reader sel | writer sel
    static_assert(C::CH == 1 || C::SEL, "GDN chain mode needs the slot selector");
    [[maybe_unused]] uint32_t chr = 0, ch_base = 0;
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* selv = nullptr;
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* chsem = nullptr;
    if constexpr (C::SEL) {
        chr = get_write_ptr(C::CB_CHR);
        const auto sel_acc =
            TensorAccessor(tensor_accessor::make_interleaved_dspec<C::SEL_DRAM != 0>(), a.sel_addr, 128);
        noc_async_read(sel_acc.get_noc_addr(0), chr + REC_BYTES, 128);
        noc_async_read_barrier();
        selv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chr + REC_BYTES);
    }
    if constexpr (C::CH > 1) {
        chsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(C::CHSEM));
        invalidate_l1_cache();
        ch_base = *chsem;  // the writer bumps it only after this launch's first item (cumulative across launches)
    }

    // trid 2 (covered by the first item's input barrier): head constants, scatter table (host-built,
    // gdn_layout.scatter_table: two 16-bit VEC word offsets per entry, in CB_SCR past the 33 input chunks)
    cb_reserve_back(C::CB_HC, 2);
    noc_async_read_set_trid(2);
    noc_async_read(hc_acc.get_noc_addr(h), get_write_ptr(C::CB_HC), 2 * TILE32);
    const uint32_t scr = get_write_ptr(C::CB_SCR);
    noc_async_read(hc_acc.get_noc_addr(h, 2 * TILE32), scr + SCR_TAB, TAB_BYTES);
    const uint32_t* tab = reinterpret_cast<const uint32_t*>(scr + SCR_TAB);
    // input segments (128 columns each): q, k of k-head h / 2; v, z of head h
    const uint32_t seg_col[4] = {COL_Q + D * (h / 2), COL_K + D * (h / 2), COL_V + D * h, COL_Z + D * h};
    bool pushed_hc = false;
    [[maybe_unused]] bool waited = false;
    const uint64_t self_noc = get_noc_addr(0) & ~static_cast<uint64_t>(0xFFFFFFFFu);  // this core, address 0

    GDN_STAMP_DM(0);
    for (uint32_t j = 0; j < a.nb; j++) {
        const uint32_t ci = j % C::CH;
        const uint32_t b = (a.b0 + (j / C::CH) * a.bstep) * C::CH + ci;
        const uint32_t item = b * NH + h;
        uint32_t src_it = item;  // the slot this row's state / conv record is read from
        if constexpr (C::SEL) {
            if (ci == 0) {
                src_it = (selv[b] & 0xFFFFu) * NH + h;
            } else {
                src_it = (selv[b - 1] >> 16) * NH + h;  // row b - 1's write slot, once the writer has it in DRAM
                noc_semaphore_wait_min(chsem, ch_base + j);
            }
        }
        // trid 1: this core's state tiles (the bulk of the bytes; lands while the inputs are scattered)
        cb_reserve_back(C::CB_S, 4 * NV);
        const uint32_t s_l1 = get_write_ptr(C::CB_S);
        for (uint32_t mi = 0; mi < ((C::ABL & 8) ? 0 : 4); mi++) {
            noc_async_read_set_trid(4 + mi);  // per key-tile group: the compute starts pass 1 as each group lands
            for (uint32_t nl = 0; nl < NV; nl++) {
                noc_async_read(
                    s_acc.get_noc_addr(src_it * ST_TILES + mi * 4 + a.blk * NV + nl),
                    s_l1 + (mi * NV + nl) * TILE32,
                    TILE32);  // fmt: skip
            }
        }
        // trid 2: conv record, in_proj row pieces
        noc_async_read_set_trid(2);
        cb_reserve_back(C::CB_CONV, 2);
        const uint32_t cv = get_write_ptr(C::CB_CONV);
        if (C::CH > 1 && ci != 0) {
            noc_async_read(self_noc | chr, cv, REC_BYTES);  // the record composed for row b - 1
        } else {
            noc_async_read(cv_acc.get_noc_addr(src_it), cv, REC_BYTES);
        }
        if constexpr (sem_on(C::WAIT_SEM)) {
            if (!waited) {
                if constexpr (C::IN_MODE >= 1) {  // the (first) holder's semaphore (OutL1 signals the holder), polled
                                                  // (trid 3)
                    const uint64_t ra = get_noc_addr(a.in_x, a.in_y, get_semaphore(C::WAIT_SEM));
                    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 33 * 64);
                    noc_async_read_set_trid(3);
                    while (true) {
                        noc_async_read(ra, scr + 33 * 64, 4);
                        noc_async_read_barrier_with_trid(3);
                        invalidate_l1_cache();
                        if (*p >= a.wait_target) {
                            break;
                        }
                        for (volatile uint32_t d = 0; d < C::POLL;
                             d++) {  // poll back-off (the holder serves every GDN core)
                        }
                    }
                    noc_async_read_set_trid(2);
                } else {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(C::WAIT_SEM)),
                        a.wait_target);  // fmt: skip
                }
                waited = true;
            }
        }
        // in_proj row b: per segment 4 tiles x 2 face rows (64-B aligned chunks; chunk v / 16 holds values v), then
        // a | b (tile 96, columns 0..15) as chunk 32
        const uint32_t sub = row_off(C::IN_TR, E, b, 0) & 63;  // the row inside its 64-B chunk (same for all chunks)
        // IN_PERM (fp32 input, in_proj columns permuted by gdn_layout.in_proj_perm): chunk j of segment sg is VEC row
        // (plane pair base + 2 (j / 4), lane row j % 4) in word order -> DMA'd straight into the VEC tile (no scatter)
        constexpr uint32_t SEG_PLANE[4] = {VQ, VK, VV, VGO};
        static_assert(!C::IN_PERM || E == 4, "GDN IN_PERM needs fp32 input rows");
        uint32_t vec_l1 = 0;
        if constexpr (C::IN_PERM) {
            cb_reserve_back(C::CB_VEC, 1);
            vec_l1 = get_write_ptr(C::CB_VEC);
        }
        for (uint32_t sg = 0; sg < 4; sg++) {
            for (uint32_t t = 0; t < 4; t++) {
                const uint32_t page = seg_col[sg] / 32 + t;
                for (uint32_t hf = 0; hf < 2; hf++) {
                    const uint32_t jc = t * 2 + hf;
                    // not IN_PERM: the half's values land at offset `sub` of its 64-B scratch slot. A bf16 [1, 32]
                    // tile has 32-B face rows: half 1 sits 32 B into the same chunk -> shift the landing back by 32
                    // (its first 32 B, face 0 data, fall into the previous slot's unused upper half)
                    const uint32_t dst =
                        C::IN_PERM ? vec_l1 + 4 * plane_off(SEG_PLANE[sg] + 2 * (jc / 4), 8 * (jc % 4))
                                   : scr + ((sg * 4 + t) * 2 + hf) * 64 + sub - (row_off(C::IN_TR, E, b, hf) & 63);
                    noc_async_read(in_noc(page, row_off(C::IN_TR, E, b, hf) & ~63u), dst, 64);
                }
            }
        }
        noc_async_read(in_noc(COL_A / 32, row_off(C::IN_TR, E, b, 0) & ~63u), scr + 32 * 64, 64);
        noc_async_read_barrier_with_trid(2);
        noc_async_read_set_trid(0);
        GDN_STAMP_DM(1 + 3 * (j & 7));
        if (!pushed_hc) {
            cb_push_back(C::CB_HC, 2);
            pushed_hc = true;
        }
        if constexpr (!C::IN_PERM) {
            cb_reserve_back(C::CB_VEC, 1);
            vec_l1 = get_write_ptr(C::CB_VEC);
        }
        uint32_t* vec = reinterpret_cast<uint32_t*>(vec_l1);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(scr + sub);
        if constexpr (!(C::ABL & 4) && !C::IN_PERM) {
            if constexpr (E == 2) {
                for (uint32_t c = 0; c < 32; c++) {  // chunk c: 16 bf16 values = 8 words
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; w++) {
                        const uint32_t x = src[c * 16 + w], t = tab[c * 8 + w];
                        vec[t & 0xFFFF] = x << 16;
                        vec[t >> 16] = x & 0xFFFF0000u;
                    }
                }
            } else {
                for (uint32_t c = 0; c < 32; c++) {  // chunk c: 16 fp32 values
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; w++) {
                        const uint32_t t = tab[c * 8 + w];
                        vec[t & 0xFFFF] = src[c * 16 + 2 * w];
                        vec[t >> 16] = src[c * 16 + 2 * w + 1];
                    }
                }
            }
        }
        {
            auto value = [&](uint32_t w) -> uint32_t {
                if constexpr (E == 4) {
                    return src[32 * 16 + w];
                } else {
                    return static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(src + 32 * 16)[w]) << 16;
                }
            };
            const uint32_t av = value((COL_A % 32) + h), bv = value((COL_B % 32) + h);
            for (uint32_t t = 0; t < 32; t++) {
                vec[plane_off(VA, t)] = av;
                vec[plane_off(VB, t)] = bv;
            }
        }
        asm volatile("" ::: "memory");
        if (a.blk == 0) {
            // new conv record = old slots 1, 2 (CONV planes 12..35) + current input (VEC q, k planes 0..7; v 12..15),
            // composed in CB_RECW by local DMA; the writer stores it (after the peers have read the old one)
            cb_reserve_back(C::CB_RECW, 2);
            const uint32_t rw = get_write_ptr(C::CB_RECW);
            noc_async_write(cv + 12 * 128, self_noc | rw, 24 * 128);
            noc_async_write(vec_l1, self_noc | (rw + 24 * 128), 8 * 128);
            noc_async_write(vec_l1 + VV * 128, self_noc | (rw + 32 * 128), 4 * 128);
        }
        if constexpr (C::CH > 1) {
            // every block: the record row b + 1 starts from (the previous one was read into cv above: trid 2 landed)
            noc_async_write(cv + 12 * 128, self_noc | chr, 24 * 128);
            noc_async_write(vec_l1, self_noc | (chr + 24 * 128), 8 * 128);
            noc_async_write(vec_l1 + VV * 128, self_noc | (chr + 32 * 128), 4 * 128);
            noc_async_write_barrier();
        }
        cb_push_back(C::CB_VEC, 1);
        cb_push_back(C::CB_CONV, 2);
        GDN_STAMP_DM(2 + 3 * (j & 7));
        if (a.blk == 0) {
            noc_async_write_barrier();
            cb_push_back(C::CB_RECW, 2);
        }
        for (uint32_t mi = 0; mi < 4; mi++) {
            noc_async_read_barrier_with_trid(4 + mi);
            cb_push_back(C::CB_S, NV);
        }
        GDN_STAMP_DM(3 + 3 * (j & 7));
    }
    noc_async_read_barrier();
}
#endif  // COMPILE_FOR_BRISC

#if defined(COMPILE_FOR_NCRISC)
template <class C>
FORCE_INLINE void gdn_writer(const GdnRt& a) {
    using namespace gdn;
    constexpr uint32_t NV = 4 / C::SPLIT;
    constexpr uint32_t OUT_TILE = C::OUT_TR * 32 * 2;
    if (a.nb != 0) {
        const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.s_addr, TILE32);
        // OUT_MODE 0: interleaved tensor; 1: tiles at out_addr + t * OUT_TILE on core (out_x, out_y) (an XFeed buffer)
        const auto o_acc =
            TensorAccessor(tensor_accessor::make_interleaved_dspec<C::OUT_DRAM != 0>(), a.out_addr, OUT_TILE);
        auto out_noc = [&](uint32_t page, uint32_t off) -> uint64_t {
            if constexpr (C::OUT_MODE == 1) {
                return get_noc_addr(a.out_x, a.out_y, a.out_addr + page * OUT_TILE + off);
            } else {
                return o_acc.get_noc_addr(page, off);
            }
        };
        const auto cv_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), a.conv_addr, REC_BYTES);
        // C::POS: rows whose position is -1 (vLLM: padding / a request not scheduled this step) keep their state and
        // conv record (the compute still runs: its o row is garbage but finite)
        [[maybe_unused]] volatile tt_l1_ptr uint32_t* posv = nullptr;
        if constexpr (C::POS) {
            cb_reserve_back(C::CB_POS, 1);
            const uint32_t pl = get_write_ptr(C::CB_POS);
            const auto p_acc =
                TensorAccessor(tensor_accessor::make_interleaved_dspec<C::POS_DRAM != 0>(), a.pos_addr, 128);
            noc_async_read(p_acc.get_noc_addr(0), pl, 128);
            noc_async_read_barrier();
            posv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl);
        }
        [[maybe_unused]] volatile tt_l1_ptr uint32_t* wsel = nullptr;
        if constexpr (C::SEL) {
            const uint32_t wl = get_write_ptr(C::CB_CHR) + REC_BYTES + 128;  // the writer's own copy
            const auto sel_acc =
                TensorAccessor(tensor_accessor::make_interleaved_dspec<C::SEL_DRAM != 0>(), a.sel_addr, 128);
            noc_async_read(sel_acc.get_noc_addr(0), wl, 128);
            noc_async_read_barrier();
            wsel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wl);
        }
        GDN_STAMP_DM(64);
        for (uint32_t j = 0; j < a.nb; j++) {
            const uint32_t b = (a.b0 + (j / C::CH) * a.bstep) * C::CH + j % C::CH;
            uint32_t item = b * NH + a.head;  // the slot written (state, conv record)
            if constexpr (C::SEL) {
                item = (wsel[b] >> 16) * NH + a.head;
            }
            bool live = true;
            if constexpr (C::POS) {
                live = posv[b] != 0xFFFFFFFFu;
            }
            if constexpr (C::SPLIT > 1) {
                // o exchange: this core's o tile (planes 0..1 = its first 256 B) -> CB_PIN page
                // (g % 2) (SPLIT - 1) + (this block's rank among the peer's peers) of every peer; XSEM += 1 there
                constexpr uint32_t NP = C::SPLIT - 1;
                const uint32_t g = a.xbase + j;
                const uint32_t pin_base = get_local_cb_interface(C::CB_PIN).fifo_limit -
                                          get_local_cb_interface(C::CB_PIN).fifo_size;  // fmt: skip
                const uint32_t sem = get_semaphore(C::XSEM);
                cb_wait_front(C::CB_PSUM, 1);
                const uint32_t ps = get_read_ptr(C::CB_PSUM);
                for (uint32_t i = 0; i < NP; i++) {
                    const uint32_t pb = i < a.blk ? i : i + 1;
                    const uint32_t slot = a.blk < pb ? a.blk : a.blk - 1;
                    const uint32_t px = get_arg_val<uint32_t>(a.peers_arg0 + 2 * i);
                    const uint32_t py = get_arg_val<uint32_t>(a.peers_arg0 + 2 * i + 1);
                    noc_async_write(ps, get_noc_addr(px, py, pin_base + ((g % 2) * NP + slot) * TILE32), 256);
                }
                noc_async_write_barrier();
                for (uint32_t i = 0; i < NP; i++) {
                    const uint32_t px = get_arg_val<uint32_t>(a.peers_arg0 + 2 * i);
                    const uint32_t py = get_arg_val<uint32_t>(a.peers_arg0 + 2 * i + 1);
                    noc_semaphore_inc(get_noc_addr(px, py, sem), 1);
                }
                cb_pop_front(C::CB_PSUM, 1);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), NP * (g + 1));
                cb_reserve_back(C::CB_PIN, NP);
                cb_push_back(C::CB_PIN, NP);
            }
            if (a.blk == 0) {
                cb_wait_front(C::CB_RECW, 2);
                if (live) {
                    noc_async_write(get_read_ptr(C::CB_RECW), cv_acc.get_noc_addr(item), REC_BYTES);
                }
                noc_async_writes_flushed();
                cb_pop_front(C::CB_RECW, 2);
            }
            for (uint32_t mi = 0; mi < 4; mi++) {
                cb_wait_front(C::CB_ST, NV);
                const uint32_t rp = get_read_ptr(C::CB_ST);
                for (uint32_t nl = 0; nl < (((C::ABL & 8) || !live) ? 0 : NV); nl++) {
                    noc_async_write(
                        rp + nl * TILE32,
                        s_acc.get_noc_addr(item * ST_TILES + mi * 4 + a.blk * NV + nl),
                        TILE32);  // fmt: skip
                }
                noc_async_writes_flushed();
                cb_pop_front(C::CB_ST, NV);
            }
            if constexpr (C::CH > 1) {
                // chain: row b + 1 (this core's reader) may now read this row's state from DRAM
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(get_semaphore(C::CHSEM)), 1);
            }
            cb_wait_front(C::CB_ON, NV);
            const uint32_t rp = get_read_ptr(C::CB_ON);
            for (uint32_t nl = 0; nl < NV; nl++) {
                for (uint32_t f = 0; f < 2; f++) {
                    noc_async_write(
                        rp + nl * TILE16 + f * 512,
                        out_noc(a.head * 4 + a.blk * NV + nl, row_off(C::OUT_TR, 2, b, f)),
                        32);  // fmt: skip
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(C::CB_ON, NV);
            GDN_STAMP_DM(65 + (j & 31));
        }
        noc_async_write_barrier();
        if constexpr (C::CH > 1) {
            noc_async_atomic_barrier();
        }
        GDN_STAMP_DM(127);
    }
    if constexpr (sem_on(C::SIGNAL_SEM)) {
        const uint32_t sem = get_semaphore(C::SIGNAL_SEM);
        for (uint32_t i = 0; i < a.n_cons; i++) {
            const uint32_t x = get_arg_val<uint32_t>(a.cons_arg0 + 2 * i);
            const uint32_t y = get_arg_val<uint32_t>(a.cons_arg0 + 2 * i + 1);
            noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
        }
    }
}
#endif  // COMPILE_FOR_NCRISC

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_sfpu.hpp"

namespace gdn_detail {
template <class C, int A, int B>
ALWI void bcast2(uint32_t mi) {
    switch (mi) {
        case 0:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (0, A, B), 0, VectorMode::RC_custom))));
            break;
        case 1:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (1, A, B), 0, VectorMode::RC_custom))));
            break;
        case 2:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (2, A, B), 0, VectorMode::RC_custom))));
            break;
        default:
            GDN_M(
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast, (3, A, B), 0, VectorMode::RC_custom))));
            break;
    }
}
template <class C, int A>
ALWI void bcast1(uint32_t mi) {
    switch (mi) {
        case 0:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (0, A), 0, VectorMode::RC_custom))));
            break;
        case 1:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (1, A), 0, VectorMode::RC_custom))));
            break;
        case 2:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (2, A), 0, VectorMode::RC_custom))));
            break;
        default:
            GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_bcast1, (3, A), 0, VectorMode::RC_custom))));
            break;
    }
}

// the DST slot of value block k's o tile in the norm window (SPLIT > 1)
template <int SPLIT>
constexpr uint32_t oslot(uint32_t k) {
    return SPLIT == 2 ? 2 + k : (k < 3 ? 1 + k : 6);
}

template <class C, int NV, int BLK>
FORCE_INLINE void compute_blk(uint32_t nb) {
    namespace v = ckernel::sfpu::gdnv;
    using namespace ckernel;
    constexpr int SPLIT = 4 / NV;
    constexpr int PT = v::PT;
    // the head's four o planes in global value-tile order
    constexpr int P0 = SPLIT == 1 ? v::OD : (SPLIT == 2 ? 2 * PT : 1 * PT);
    constexpr int P1 = SPLIT == 1 ? v::OD + 1 : (SPLIT == 2 ? 2 * PT + 1 : 2 * PT);
    constexpr int P2 = SPLIT == 1 ? v::OD + 2 : (SPLIT == 2 ? 3 * PT : 3 * PT);
    constexpr int P3 = SPLIT == 1 ? v::OD + 3 : (SPLIT == 2 ? 3 * PT + 1 : 6 * PT);
    cb_wait_front(C::CB_HC, 2);
    GDN_STAMP_PK(32);
    for (uint32_t it = 0; it < nb; it++) {
        // ---- W1: prologue, prep, pass 1, mid
        cb_wait_front(C::CB_VEC, 1);
        cb_wait_front(C::CB_CONV, 2);
        cb_reserve_back(C::CB_VEC2, 1);
        cb_reserve_back(C::CB_DELTA, 1);
        if constexpr (SPLIT > 1) {
            cb_reserve_back(C::CB_PSUM, 1);
        }
        tile_regs_acquire();
        copy_init(C::CB_CONV);
        copy_tile(C::CB_CONV, 0, 0);
        copy_tile(C::CB_CONV, 1, 1);
        copy_init(C::CB_HC);
        copy_tile(C::CB_HC, 0, 2);
        copy_tile(C::CB_HC, 1, 3);
        copy_init(C::CB_VEC);
        copy_tile(C::CB_VEC, 0, 4);
        MATH((SFPU_UNARY_INIT(unused)));
        GDN_G(
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pre, 0, VectorMode::RC_custom))));
        GDN_G(MATH(
            (SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_prep, (C::SCALE_BITS), 0, VectorMode::RC_custom))));
        for (uint32_t mi = 0; mi < 4; mi++) {
            cb_wait_front(C::CB_S, (mi + 1) * NV);  // key-tile group mi landed (the reader pushes per group)
            copy_init(C::CB_S);
            for (uint32_t nl = 0; nl < NV; nl++) {
                copy_tile(C::CB_S, mi * NV + nl, nl);
            }
            MATH((SFPU_UNARY_INIT(unused)));
            bcast2<C, v::VK, v::VQ>(mi);
            if (mi == 0) {
                GDN_P(MATH(
                    (SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pass1, (true, NV), 0, VectorMode::RC_custom))));
            } else {
                GDN_P(MATH((
                    SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pass1, (false, NV), 0, VectorMode::RC_custom))));
            }
        }
        GDN_M(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_mid, (NV, BLK), 0, VectorMode::RC_custom))));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(4, C::CB_VEC2);
        pack_tile(7, C::CB_DELTA);
        if constexpr (SPLIT > 1) {
            pack_tile(7, C::CB_PSUM);
        }
        tile_regs_release();
        GDN_STAMP_PK(33 + 3 * (it & 7));
        cb_push_back(C::CB_VEC2, 1);
        cb_push_back(C::CB_DELTA, 1);
        if constexpr (SPLIT > 1) {
            cb_push_back(C::CB_PSUM, 1);
        }
        cb_pop_front(C::CB_VEC, 1);
        cb_pop_front(C::CB_CONV, 2);

        // ---- W2..W5: pass 2 per key tile -> CB_ST
        cb_wait_front(C::CB_VEC2, 1);
        cb_wait_front(C::CB_DELTA, 1);
        for (uint32_t mi = 0; mi < 4; mi++) {
            cb_reserve_back(C::CB_ST, NV);
            tile_regs_acquire();
            copy_init(C::CB_S);
            for (uint32_t nl = 0; nl < NV; nl++) {
                copy_tile(C::CB_S, mi * NV + nl, nl);
            }
            copy_init(C::CB_VEC2);
            copy_tile(C::CB_VEC2, 0, 4);  // + the delta planes (gdnv::vd): no DELTA tile in pass 2
            MATH((SFPU_UNARY_INIT(unused)));
            GDN_M(MATH((
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_masks, 0, VectorMode::RC_custom))));
            bcast1<C, v::VKN>(mi);
            GDN_P(MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, gdn_pass2, (NV), 0, VectorMode::RC_custom))));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t nl = 0; nl < NV; nl++) {
                pack_tile(nl, C::CB_ST);
            }
            tile_regs_release();
            cb_push_back(C::CB_ST, NV);
        }
        cb_pop_front(C::CB_S, 4 * NV);
        GDN_STAMP_PK(34 + 3 * (it & 7));

        // ---- W6: gated norm -> CB_ON (bf16)
        if constexpr (SPLIT > 1) {
            cb_wait_front(C::CB_PIN, SPLIT - 1);  // the peers' o tiles (planes 0..1 valid)
        }
        cb_reserve_back(C::CB_ON, NV);
        tile_regs_acquire();
        copy_init(C::CB_DELTA);
        copy_tile(C::CB_DELTA, 0, 7);
        if constexpr (SPLIT > 1) {
            copy_tile(C::CB_DELTA, 0, oslot<SPLIT>(BLK));
        }
        copy_init(C::CB_VEC2);
        copy_tile(C::CB_VEC2, 0, 4);
        copy_init(C::CB_HC);
        copy_tile(C::CB_HC, 0, 5);
        if constexpr (SPLIT > 1) {
            copy_init(C::CB_PIN);
            for (uint32_t s = 0; s < SPLIT - 1; s++) {
                copy_tile(C::CB_PIN, s, oslot<SPLIT>(s < BLK ? s : s + 1));
            }
        }
        MATH((SFPU_UNARY_INIT(unused)));
        GDN_G(MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            gdn_norm,
            (C::EPS_BITS, C::INV_V_BITS, NV, BLK, P0, P1, P2, P3),
            0,
            VectorMode::RC_custom))));  // fmt: skip
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::CB_ON);
        for (uint32_t nl = 0; nl < NV; nl++) {
            pack_tile(nl, C::CB_ON);
        }
        pack_reconfig_data_format(C::CB_ST);
        tile_regs_release();
        GDN_STAMP_PK(35 + 3 * (it & 7));
        cb_push_back(C::CB_ON, NV);
        cb_pop_front(C::CB_VEC2, 1);
        cb_pop_front(C::CB_DELTA, 1);
        if constexpr (SPLIT > 1) {
            cb_pop_front(C::CB_PIN, SPLIT - 1);
        }
    }
    cb_pop_front(C::CB_HC, 2);
}
}  // namespace gdn_detail

// nb items of value block blk; the caller ran compute_kernel_hw_startup (any fp32 CBs) before the first stage
template <class C>
FORCE_INLINE void gdn_compute(uint32_t nb, uint32_t blk) {
    if (nb == 0) {
        return;
    }
    if constexpr (C::SPLIT == 1) {
        gdn_detail::compute_blk<C, 4, 0>(nb);
    } else if constexpr (C::SPLIT == 2) {
        if (blk == 0) {
            gdn_detail::compute_blk<C, 2, 0>(nb);
        } else {
            gdn_detail::compute_blk<C, 2, 1>(nb);
        }
    } else {
        static_assert(C::SPLIT == 4, "GDN SPLIT: 1, 2 or 4 cores per item");
        switch (blk) {
            case 0: gdn_detail::compute_blk<C, 1, 0>(nb); break;
            case 1: gdn_detail::compute_blk<C, 1, 1>(nb); break;
            case 2: gdn_detail::compute_blk<C, 1, 2>(nb); break;
            default: gdn_detail::compute_blk<C, 1, 3>(nb); break;
        }
    }
}
#endif  // COMPILE_FOR_TRISC
