// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// QSA decode stage: the data-movement RISCs (design: tt/mk/qsa_stage.py). Every core of the stage runs the same code;
// its roles follow from its index c and the plan (qsa_common.hpp):
//   owner of user u (c == u < B): prologue (inputs -> TRISC norms / RoPE; KV, tail and compressed-key writes),
//                                 top-k coordinator (BRISC), partial combine + output row (NCRISC)
//   every core: score its compressed-key tile rows (BRISC reads, NCRISC keys + radix histograms = top-k contributor),
//               attend its chunks (BRISC gathers, NCRISC sends the partials to the owners)
// Phases: [prologue] barrier 1 [score + top-k] barrier 2 (skipped when no user is sparse) [attention + combine].
// BRISC drives the TRISC with commands (CB_CMD) in the order it feeds it data.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/qsa_cbs.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/qsa_common.hpp"

// (a size-optimized build, pragma Os, saved ~3.6 KB of DM text but cost ~6 µs in the owner's input reads and ~15 µs
// in the top-k rounds at B=1; with the 96 KB kernel config window it is not needed)
#define QSA_HOT __attribute__((noinline))

// QSA_OS (env QSA_OS, bit 2: DM): the stage's code optimized for size (kernel text / config window; the
// GDN -> QSA program boundary waits for the config) instead of the kernel's default level
#if defined(QSA_OS) && (QSA_OS & 2)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
namespace qsa {

// scratch (CB_SCR) byte offsets
constexpr uint32_t SCR_POS_BR = 0;       // 128 B: BRISC's copy of pos
constexpr uint32_t SCR_POS_NC = 128;     // 128 B: NCRISC's copy
constexpr uint32_t SCR_BTW_BR = 256;     // 64 B: BRISC page-table word reads
constexpr uint32_t SCR_BTW_NC = 320;     // 64 B: NCRISC
constexpr uint32_t SCR_KROW = 1024;      // 1 KiB: the new token's cache row
constexpr uint32_t SCR_TSLOT = 2048;     // 512 B: the raw indexer key (tail slot)
constexpr uint32_t SCR_RMW = 2560;       // 8 x 64 B: compressed-key row read-modify-write
constexpr uint32_t SCR_OROW = 3072;      // 2 KiB: output row
constexpr uint32_t SCR_MSG = 5120;       // 64 x 16 B: owner -> contributor messages
constexpr uint32_t SCR_MBOX = 6144;      // MB_BYTES (2 KiB): this core's mailbox
constexpr uint32_t SCR_SEL = 8192;       // owner: 512 selected KV page ids (+ slack)
constexpr uint32_t SCR_SELST = 10368;    // contributor: its final page ids (+ 16 B alignment slack)
constexpr uint32_t SCR_BTS = 12544;      // score: page-table entries of this core's tile rows (MAXTR words)
constexpr uint32_t SCR_BTT = 13632;      // score: page-table read staging (MAXTR words + 64 B)
constexpr uint32_t SCR_SELL = 14784;     // attention: the partial's slice of the owner's selection (8 CHMAX words)
constexpr uint32_t SCR_QRDY = 15296;     // W4: word 0 set (by the q core, after its part 2) when its Q is final;
                                         // word 4: the q core's staging of the value 1
constexpr uint32_t SCR_HIST = 15360;     // contributor histogram: 2048 fine + 64 coarse words
constexpr uint32_t SCR_MISC = 23808;     // 256 B: report / M staging
constexpr uint32_t SCR_PLAN_BR = 24064;  // Plan (BRISC)
constexpr uint32_t SCR_PLAN_NC = 25216;  // Plan (NCRISC)
constexpr uint32_t SCR_SEGS = 26368;     // NCRISC score segments (BMAX x 36 B)
constexpr uint32_t SCR_TS = SCR_TS_OFF;  // debug timestamps: BRISC words 0-31, NCRISC 32-47, TRISC 48-63
constexpr uint32_t SCR_ROFF_BR = 28160;  // QSA_ROFF: 128 B BRISC copy of the per-user RoPE offsets (image input)
constexpr uint32_t SCR_ROFF_NC = 28288;  // 128 B NCRISC copy (free gap between SCR_TS + 256 and SCR_TL)
constexpr uint32_t SCR_TL = 28672;       // contributor: the touched fine bins of the current round (2048 u16)
constexpr uint32_t SCR_BYTES = 32768;
static_assert(sizeof(Plan) <= 1152, "plan scratch");
// score scratch inside CB_KV (dead until the attention phase): keys (u32), candidates and selections (u16 indices),
// the owner's histograms and reports
constexpr uint32_t KV_KEYS = 0;
constexpr uint32_t KV_CAND = MAXK * 4;
constexpr uint32_t KV_SELI = KV_CAND + MAXK * 2;
constexpr uint32_t KV_OWN = KV_SELI + MAXK * 2;
constexpr uint32_t KV_RED = KV_OWN + OWN_WORDS * 4;  // owner: the reducers' pulled bins (NRED x 64 words)
#ifndef QSA_KV_PAGES
#define QSA_KV_PAGES (16 * CHMAX)
#endif
static_assert(QSA_KV_PAGES >= 16 * CHMAX, "CB_KV");
static_assert((QSA_RED_ON ? KV_RED + NRED * 4 * (H1C + 32) : KV_RED) <= QSA_KV_PAGES * 2048, "KV scratch");
// QSA_HLIST: the owner's receive region (one slot of HLR_WORDS / nc words per contributor: count, then entries) and
// the contributor's staging (HLS_WORDS per write, larger lists in pieces), in the KV scratch past the reducer bins
constexpr uint32_t KV_HL = QSA_RED_ON ? KV_RED + NRED * 4 * (H1C + 32) : KV_RED;
constexpr uint32_t HLS_WORDS = 512;
constexpr uint32_t KV_HLS = KV_HL;
constexpr uint32_t KV_HLR = KV_HLS + HLS_WORDS * 4;
constexpr uint32_t HLR_WORDS = QSA_KV_PAGES * 2048 > KV_HLR ? (QSA_KV_PAGES * 2048 - KV_HLR) / 4 : 0;
static_assert(!QSA_HLIST || HLR_WORDS >= 1024, "KV scratch: histogram lists");
static_assert(KV_HLR % 16 == 0, "16-B aligned list slots");
FORCE_INLINE uint32_t hl_slot_words(uint32_t nc) { return (HLR_WORDS / nc) & ~3u; }  // 16-B aligned slots

struct DmArgs {
    uint32_t me, NC, B;
    uint32_t x_addr, kv_addr, kc_addr, tail_addr, bt_addr, pos_addr, rope_addr, cst_addr, out_addr;
    uint32_t bt_row_bytes;  // page-table row (max_blocks x 4 B)
    uint32_t xy_arg0;       // runtime-arg index of the NC (x, y) NoC coordinates (packed 3 per word: qsa_stage.py)
    uint32_t loops;         // timing harness: run the stage this many times (1 = once)
    uint32_t sel_addr;      // debug: the owners' selections (KV page ids) -> DRAM [32, 512] u32 (0 = off)
    // builder mode (0 = standalone: x and out are the DRAM tensors above)
    uint32_t xsrc;  // NoC (x << 16 | y) of the core holding x tiles [x_tr, 32] fp32 at x_addr (L1)
    uint32_t x_tr;
    uint32_t x_tpc;  // 0: x on one core (xsrc); else x tiles split over stage cores 0.. (x_tpc tiles each, at x_addr)
    uint32_t xw_sem, xw_target;  // core 0 waits semaphore xw_sem >= xw_target, then releases the owners (SEM_X)
    uint32_t osrc;               // NoC of the core receiving out tiles [o_tr, 32] bf16 (32 tiles at out_addr, L1)
    uint32_t o_tr, o_sem;        // ... then semaphore o_sem on that core += 1 from every owner core u < B
    uint32_t ts_addr;            // debug: per-core phase timestamps of the last loop -> DRAM [NC, 64] u32 (0 = off)
    // QSA_SPLIT (indexer split over the chips): this chip, the exchange result landing (owner, L1), the 5 exchanges'
    // cumulative result-semaphore targets (qxg; runtime args after the packed core list)
    uint32_t chip, split, xres, xtgt[5];
    uint32_t mc[2];  // the NC cores are exactly these 1-2 NoC rectangles (x0 | y0 << 8 | x1 << 16 | y1 << 24; 0 =
                     // none): multicast; mc[0] == 0: unicast
    uint32_t roff_addr;  // QSA_ROFF: DRAM int32 [1, 32] per-user RoPE position offset (M-RoPE decode delta)
};

FORCE_INLINE DmArgs read_args(uint32_t a0) {
    DmArgs a;
    a.me = get_arg_val<uint32_t>(a0 + 0);
    a.NC = get_arg_val<uint32_t>(a0 + 1);
    a.B = get_arg_val<uint32_t>(a0 + 2);
    a.x_addr = get_arg_val<uint32_t>(a0 + 3);
    a.kv_addr = get_arg_val<uint32_t>(a0 + 4);
    a.kc_addr = get_arg_val<uint32_t>(a0 + 5);
    a.tail_addr = get_arg_val<uint32_t>(a0 + 6);
    a.bt_addr = get_arg_val<uint32_t>(a0 + 7);
    a.pos_addr = get_arg_val<uint32_t>(a0 + 8);
    a.rope_addr = get_arg_val<uint32_t>(a0 + 9);
    a.cst_addr = get_arg_val<uint32_t>(a0 + 10);
    a.out_addr = get_arg_val<uint32_t>(a0 + 11);
    a.bt_row_bytes = get_arg_val<uint32_t>(a0 + 12);
#if defined(QSA_ONE_STEP)
    a.loops = 1;  // builder programs run one step: the timing-loop code compiles out (kernel text)
#else
    a.loops = get_arg_val<uint32_t>(a0 + 13);
#endif
    a.sel_addr = get_arg_val<uint32_t>(a0 + 14);
    a.xsrc = get_arg_val<uint32_t>(a0 + 15);
    a.x_tr = get_arg_val<uint32_t>(a0 + 16) & 0xFFFF;
    a.x_tpc = get_arg_val<uint32_t>(a0 + 16) >> 16;
    a.xw_sem = get_arg_val<uint32_t>(a0 + 17);
    a.xw_target = get_arg_val<uint32_t>(a0 + 18);
    a.osrc = get_arg_val<uint32_t>(a0 + 19);
    a.o_tr = get_arg_val<uint32_t>(a0 + 20);
    a.o_sem = get_arg_val<uint32_t>(a0 + 21);
    a.ts_addr = get_arg_val<uint32_t>(a0 + 22);
    a.mc[0] = get_arg_val<uint32_t>(a0 + 23);
    a.mc[1] = get_arg_val<uint32_t>(a0 + 24);
#if defined(QSA_ROFF)
    a.roff_addr = get_arg_val<uint32_t>(a0 + 25);
    a.xy_arg0 = a0 + 26;
#else
    a.roff_addr = 0;
    a.xy_arg0 = a0 + 25;
#endif
#if defined(QSA_SPLIT)
    const uint32_t sp = a.xy_arg0 + (a.NC + 2) / 3;
    a.chip = get_arg_val<uint32_t>(sp);
    a.xres = get_arg_val<uint32_t>(sp + 1);
    for (uint32_t k = 0; k < 5; ++k) {
        a.xtgt[k] = get_arg_val<uint32_t>(sp + 2 + k);
    }
    a.split = 1;
#else
    a.chip = 0;
    a.split = 0;
#endif
    return a;
}

// out-of-line NoC read / write issue (kernel text budget: one copy of the command-buffer code per RISC)
__attribute__((noinline)) void rd(uint64_t src, uint32_t dst, uint32_t n) { noc_async_read(src, dst, n); }
__attribute__((noinline)) void wr(uint32_t src, uint64_t dst, uint32_t n) { noc_async_write(src, dst, n); }
#if QSA_DUAL
constexpr uint8_t ONOC = 1 - noc_index;
constexpr uint32_t TRID_KC = 15;  // QSA_DUAL score reads on the other NoC
__attribute__((noinline)) void rdo(uint64_t src, uint32_t dst, uint32_t n) { noc_async_read(src, dst, n, ONOC); }
// NCRISC: its read counter after the BRISC's reads on this NoC (none of its own outstanding)
FORCE_INLINE void resync_reads() {
    noc_reads_num_issued[noc_index] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
}
#endif

// out-of-line CB calls (kernel text budget)
__attribute__((noinline)) void ocb_reserve_back(uint32_t cb, uint32_t n) { cb_reserve_back(cb, n); }
__attribute__((noinline)) void ocb_push_back(uint32_t cb, uint32_t n) { cb_push_back(cb, n); }
__attribute__((noinline)) void ocb_wait_front(uint32_t cb, uint32_t n) { cb_wait_front(cb, n); }
__attribute__((noinline)) void ocb_pop_front(uint32_t cb, uint32_t n) { cb_pop_front(cb, n); }

// interleaved DRAM tensor: page p in bank p % NUM_DRAM_BANKS at addr + (p / NUM_DRAM_BANKS) * page (page: a multiple of
// the 64-B DRAM alignment for every tensor of the stage)
struct Acc {
    uint32_t addr = 0, page = 0;
    uint64_t get_noc_addr(uint32_t p, uint32_t off = 0) const {
        return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
    }
#if QSA_DUAL
    uint64_t get_noc_addr_o(uint32_t p) const {  // the other NoC's coordinates (QSA_DUAL)
        return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page, 1 - noc_index);
    }
#endif
};
FORCE_INLINE Acc dram(uint32_t addr, uint32_t page) {
    Acc a;
    a.addr = addr;
    a.page = page;
    return a;
}

// the CB at [region base + off, + bytes): pointers moved by off, the ring limited to its own bytes
FORCE_INLINE void cb_shift(uint32_t cb, uint32_t off, uint32_t bytes) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    const uint32_t base = i.fifo_limit - i.fifo_size + off;
    i.fifo_rd_ptr += off;
    i.fifo_wr_ptr += off;
    i.fifo_limit = base + bytes;
    i.fifo_size = bytes;
    i.fifo_num_pages = bytes / i.fifo_page_size;
}
FORCE_INLINE void qsa_cb_shift() {
#if QSA_KV_BFP8
    {  // the descriptor's page is a 64-B placeholder (a 1088-B page does not divide the 64 KB region)
        LocalCBInterface& i = get_local_cb_interface(CB_KVRM);
        i.fifo_page_size = KV_TB;
        cb_shift(CB_KVRM, 0, 16 * QSA_KVR * KV_TB);
    }
#endif
    if constexpr (QSA_CBOFF_XQK != 0) {
        cb_shift(CB_XQK, QSA_CBOFF_XQK, QSA_CBSZ_XQK);
    }
    if constexpr (QSA_CBOFF_XV != 0) {
        cb_shift(CB_XV, QSA_CBOFF_XV, QSA_CBSZ_XV);
    }
    if constexpr (QSA_CBOFF_ROPE != 0) {
        cb_shift(CB_ROPE, QSA_CBOFF_ROPE, QSA_CBSZ_ROPE);
    }
}
FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    return i.fifo_limit - i.fifo_size;
}
FORCE_INLINE void cb_rewind(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
}
FORCE_INLINE volatile tt_l1_ptr uint32_t* w32(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

struct Ctx {
    DmArgs a;
    Plan* pl;
    uint32_t scr, zero, kvb, kc_wr = 0, nbar = 0, nsig = 0, R_own = 0, npre = 0, qpre = 0;
    uint32_t q_u = 0xFFFFFFFF;   // QSA_KEEPQ: the user whose Q CB_QA holds for the next partial
    uint32_t vg_u = 0xFFFFFFFF;  // QSA_VGEARLY: the user whose v / gate inputs the owner still has to read
    Acc x, kv, kc, tail, bt, posa, rope, cst, out;
#if defined(QSA_ROFF)
    Acc roffa;
    uint32_t roff_l1 = 0;
#endif

    void init(const DmArgs& args) {
        a = args;
        scr = cb_base(CB_SCR);
        zero = cb_base(CB_ZERO);
        kvb = cb_base(CB_KV);
        x = dram(a.x_addr, T32);
        kv = dram(a.kv_addr, KV_PAGE);
        kc = dram(a.kc_addr, T16);
        tail = dram(a.tail_addr, 2048);
        bt = dram(a.bt_addr, a.bt_row_bytes);
        posa = dram(a.pos_addr, 128);
        rope = dram(a.rope_addr, 256);
        cst = dram(a.cst_addr, T32);
        out = dram(a.out_addr, 2048);
#if defined(QSA_ROFF)
        roffa = dram(a.roff_addr, 128);
#endif
    }
    __attribute__((noinline)) uint64_t core(uint32_t c, uint32_t addr) const {
        // three cores per word, 10 bits each: x << 5 | y
        const uint32_t v = (get_arg_val<uint32_t>(a.xy_arg0 + c / 3) >> (10 * (c % 3))) & 0x3FF;
        return get_noc_addr(v >> 5, v & 31, addr);
    }
    // row u, column half h of input tile j
    uint64_t xin(uint32_t j, uint32_t u, uint32_t h) const {
        if (a.xsrc == 0) {
            return x.get_noc_addr(j, row_off32(u, h));
        }
        if (a.x_tpc != 0) {
            const uint32_t c = j / a.x_tpc;
            return core(c, a.x_addr + (j - c * a.x_tpc) * a.x_tr * 128 + row_off_tr(u, h, a.x_tr, 4));
        }
        return get_noc_addr(a.xsrc >> 16, a.xsrc & 0xFFFF, a.x_addr + j * a.x_tr * 128 + row_off_tr(u, h, a.x_tr, 4));
    }
    // multicast to every core of the stage (a.mc[0] != 0), rectangle by rectangle: a write of [src, src + size) to
    // addr (self included), or (sem) a semaphore set from src to addr (self excluded)
    __attribute__((noinline)) void mcast_all(uint32_t src, uint32_t addr, uint32_t size, bool sem) const {
        const uint32_t me_xy = (get_arg_val<uint32_t>(a.xy_arg0 + a.me / 3) >> (10 * (a.me % 3))) & 0x3FF;
        const uint32_t mx = me_xy >> 5, my = me_xy & 31;
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t m = a.mc[i];
            if (m == 0) {
                continue;
            }
            const uint32_t x0 = m & 0xFF, y0 = (m >> 8) & 0xFF, x1 = (m >> 16) & 0xFF, y1 = m >> 24;
            const uint32_t n = (x1 - x0 + 1) * (y1 - y0 + 1);
            const bool in = mx >= x0 && mx <= x1 && my >= y0 && my <= y1;
            const uint64_t dst = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, addr)
                                                : get_noc_multicast_addr(x1, y1, x0, y0, addr);
            if (sem) {
                if (n > (in ? 1u : 0u)) {
                    noc_semaphore_set_multicast(src, dst, in ? n - 1 : n);
                }
            } else if (in) {
                noc_async_write_multicast_loopback_src(src, dst, size, n);
            } else {
                noc_async_write_multicast(src, dst, size, n);
            }
        }
    }
    void load_plan(uint32_t slot, uint32_t plan_off) {
        rd(posa.get_noc_addr(0), scr + slot, 128);
#if defined(QSA_ROFF)
        roff_l1 = scr + (slot == SCR_POS_BR ? SCR_ROFF_BR : SCR_ROFF_NC);
        rd(roffa.get_noc_addr(0), roff_l1, 128);
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        pl = reinterpret_cast<Plan*>(scr + plan_off);
        pl->chip = a.chip;
        pl->split_en = a.split;
        pl->make(reinterpret_cast<volatile tt_l1_ptr int32_t*>(scr + slot), a.B, a.NC);
    }
    // page-table entry bt[u][blk] (DRAM read of its 64-B aligned word block into slot)
    __attribute__((noinline)) uint32_t bt_entry(uint32_t u, uint32_t blk, uint32_t slot) const {
        const uint32_t off = blk * 4;
        rd(bt.get_noc_addr(u, off & ~63u), scr + slot, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        return w32(scr + slot)[(off & 63) / 4];
    }
    // dst [addr, addr + bytes) = 0 (local NoC copies of the zero tile; caller barriers)
    __attribute__((noinline)) void zero_fill(uint32_t addr, uint32_t bytes) const {
        const uint64_t z = get_noc_addr(zero);
        while (bytes > 0) {
            const uint32_t n = bytes < T32 ? bytes : T32;
            rd(z, addr, n);
            addr += n;
            bytes -= n;
        }
    }
};

// debug timestamps (risc 0 = BRISC, 1 = NCRISC); compiled in only with QSA_DEBUG_TS (kernel text budget)
#if defined(QSA_DEBUG_TS)
// this RISC's 32 timestamp words in the scratch (always written in a QSA_DEBUG_TS build, flushed only if ts_addr)
volatile uint32_t* g_ts;
__attribute__((noinline)) void ts_mark(uint32_t i) { g_ts[i] = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L); }
FORCE_INLINE void ts_init(const Ctx& x, uint32_t risc) { g_ts = w32(x.scr + SCR_TS) + 32 * risc; }
__attribute__((noinline)) void ts_flush(const Ctx& x, uint32_t risc) {
    if (x.a.ts_addr != 0) {
        wr(x.scr + SCR_TS + 128 * risc, dram(x.a.ts_addr, 256).get_noc_addr(x.a.me, 128 * risc), 128);
        noc_async_write_barrier();
    }
}
#else
FORCE_INLINE void ts_mark(uint32_t) {}
FORCE_INLINE void ts_init(const Ctx&, uint32_t) {}
FORCE_INLINE void ts_flush(const Ctx&, uint32_t) {}
#endif

// local semaphore helpers
FORCE_INLINE volatile tt_l1_ptr uint32_t* sem(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}
__attribute__((noinline)) void sem_inc(uint64_t addr, uint32_t v) { noc_semaphore_inc(addr, v); }
__attribute__((noinline)) void sem_inc_local(uint32_t id) {
    sem_inc(get_noc_addr(get_semaphore(id)), 1);
    noc_async_atomic_barrier();
}
__attribute__((noinline)) void sem_wait_ge(uint32_t id, uint32_t v) {
    noc_semaphore_wait_min(sem(id), v);
    invalidate_l1_cache();
}

// order-preserving uint key of an fp32 bit pattern
FORCE_INLINE uint32_t fkey(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }

// radix scan: the digit (fine bin) holding the krem-th largest key; krem -> the rank within that bin
FORCE_INLINE uint32_t
radix_pick(volatile tt_l1_ptr uint32_t* fine, volatile tt_l1_ptr uint32_t* coarse, uint32_t ncoarse, uint32_t& krem) {
    uint32_t cum = 0, cb = ncoarse - 1;
    for (;; --cb) {
        const uint32_t v = coarse[cb];
        if (cum + v >= krem || cb == 0) {
            break;
        }
        cum += v;
    }
    uint32_t f = cb * 32 + 31;
    for (;; --f) {
        const uint32_t v = fine[f];
        if (cum + v >= krem || f == cb * 32) {
            break;
        }
        cum += v;
    }
    krem -= cum;
    return f;
}

// one 64-B row piece of input tile j (user row u, column half) -> local tile row r
QSA_HOT void xrow(const Ctx& x, uint32_t j, uint32_t u, uint32_t dst_tile, uint32_t r) {
    for (uint32_t h = 0; h < 2; ++h) {
        rd(x.xin(j, u, h), dst_tile + row_off32(r, h), 64);
    }
}
// RoPE position of user u's token at cache index pos: pos + the user's offset (QSA_ROFF, image input: the M-RoPE decode
// delta; positions >= 0 by construction), else pos
FORCE_INLINE uint32_t rope_pos(const Ctx& x, uint32_t u, uint32_t pos) {
#if defined(QSA_ROFF)
    return pos + static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr int32_t*>(x.roff_l1)[u]);
#else
    return pos;
#endif
}
// cos / sin of position q (table row: cos 32 | sin 32 fp32) -> rows [r0, r1) of tiles ct, st
QSA_HOT void rope_rows(const Ctx& x, uint32_t q, uint32_t ct, uint32_t st, uint32_t r0, uint32_t r1) {
    for (uint32_t r = r0; r < r1; ++r) {
        for (uint32_t h = 0; h < 2; ++h) {
            rd(x.rope.get_noc_addr(q, 64 * h), ct + row_off32(r, h), 64);
            rd(x.rope.get_noc_addr(q, 128 + 64 * h), st + row_off32(r, h), 64);
        }
    }
}
// prologue part 2 inputs of user u (the owner, or the helper core: then also CB_ROPE); on the NCRISC, or (sparse
// steps without helpers) on the owner's BRISC after the score is issued: off the prologue's critical path; the page of
// the new token (rows other than the valid ones stay as they are: only row-wise math reads them, and the masked /
// unused rows never reach an output row)
void in2_vg(const Ctx& x, uint32_t u);
QSA_HOT void in2(const Ctx& x, uint32_t u, bool rope, uint32_t mask) {
    const uint32_t pos = x.pl->u[u].n - 1;
    const bool qk = mask & 1, vg = mask & 2;
    if (QSA_DIET2 && qk && vg) {  // XV / XG share the XQK / WQK regions: q / k first, v / gates once those are popped
        in2(x, u, rope, 1);
        in2_vg(x, u);
        return;
    }
    if (qk) {
        ocb_reserve_back(CB_XQK, 8);
        ocb_reserve_back(CB_WQK, 8);
        ocb_reserve_back(CB_M4, 1);
    }
    if (vg) {
        ocb_reserve_back(CB_XG, 8);
        ocb_reserve_back(CB_XV, 8);
    }
    const uint32_t xqk = get_write_ptr(CB_XQK), xg = get_write_ptr(CB_XG), xv = get_write_ptr(CB_XV);
    uint32_t ro = 0;
    if (rope && qk) {
        ocb_reserve_back(CB_ROPE, 4);
        ro = get_write_ptr(CB_ROPE);
        x.zero_fill(ro, 4 * T32);
        noc_async_read_barrier();
        rope_rows(x, rope_pos(x, u, pos), ro, ro + T32, 0, 5);
    }
    for (uint32_t d = 0; d < 8; ++d) {
        for (uint32_t h = 0; h < 4; ++h) {
            if (qk) {
                xrow(x, X_Q + h * 16 + d, u, xqk + d * T32, h);
            }
            if (vg) {
                xrow(x, X_G + h * 16 + d, u, xg + d * T32, h);
            }
        }
        if (qk) {
            xrow(x, X_K + d, u, xqk + d * T32, 4);
            rd(x.cst.get_noc_addr(C_WQK + d), get_write_ptr(CB_WQK) + d * T32, T32);
        }
        if (vg) {
            xrow(x, X_V + d, u, xv + d * T32, 0);
        }
    }
    if (qk) {
        rd(x.cst.get_noc_addr(C_MASK4), get_write_ptr(CB_M4), T32);
    }
    noc_async_read_barrier();
    if (qk) {
        ocb_push_back(CB_XQK, 8);
        ocb_push_back(CB_WQK, 8);
        ocb_push_back(CB_M4, 1);
        if (rope) {
            ocb_push_back(CB_ROPE, 4);
        }
    }
    if (vg) {
        ocb_push_back(CB_XG, 8);
        ocb_push_back(CB_XV, 8);
    }
}

// DIET2: the v / gate inputs into the XQK / WQK regions once the TRISC has popped those (its PREST order: q / k,
// then v, then gates)
__attribute__((noinline)) void in2_vg(const Ctx& x, uint32_t u) {
    ocb_reserve_back(CB_XQK, 8);
    ocb_reserve_back(CB_WQK, 8);
    in2(x, u, false, 2);
}

#if defined(COMPILE_FOR_BRISC)
// ------------------------------------------------------------------------------------------------------------- BRISC
__attribute__((noinline)) void push_cmd(uint32_t op, uint32_t a0, uint32_t a1 = 0, uint32_t a2 = 0) {
    ocb_reserve_back(CB_CMD, 1);
    volatile tt_l1_ptr uint32_t* p = w32(get_write_ptr(CB_CMD));
    p[0] = op;
    p[1] = a0;
    p[2] = a1;
    p[3] = a2;
    ocb_push_back(CB_CMD, 1);
}

// global barrier k (1-based) over the NC cores: core 0 collects, then releases everyone
FORCE_INLINE void global_barrier(const Ctx& x, uint32_t k) {
    if (x.a.me == 0) {
        sem_wait_ge(SEM_BAR, k * (x.a.NC - 1));
        if (x.a.mc[0] != 0) {  // release = the barrier count, multicast
            w32(x.scr + SCR_MISC + 192)[0] = k;
            x.mcast_all(x.scr + SCR_MISC + 192, get_semaphore(SEM_REL), 4, true);
            noc_async_write_barrier();
        } else {
            for (uint32_t c = 1; c < x.a.NC; ++c) {
                sem_inc(x.core(c, get_semaphore(SEM_REL)), 1);
            }
            noc_async_atomic_barrier();
        }
    } else {
        sem_inc(x.core(0, get_semaphore(SEM_BAR)), 1);
        noc_async_atomic_barrier();
        sem_wait_ge(SEM_REL, k);
    }
}

// score phase, before barrier 1: the page-table entries of this core's compressed-key tile rows, and the first tile
// rows themselves (as many as CB_KC holds; not the row a completing group is being written into: it stops there)
// timing ablation (QSA_DBG_NOKC, wrong output): the compressed-key tile reads skipped, their CB pushes and barriers
// kept (the score runs on whatever CB_KC holds)
#if defined(QSA_DBG_NOKC)
#define KC_RD(r)
#else
#define KC_RD(r) r
#endif
__attribute__((noinline)) void br_prefetch(Ctx& x) {
    const Plan& p = *x.pl;
    const uint32_t lo = p.tr_lo(x.a.me), hi = p.tr_lo(x.a.me + 1);
    volatile tt_l1_ptr uint32_t* bts = w32(x.scr + SCR_BTS);
    uint32_t t = lo, trl = 0;
    while (t < hi) {
        const uint32_t u = p.user_of_tr(t);
        const UserPlan& up = p.u[u];
        const uint32_t tb = p.trb(u);  // (split: the chip's first global tile row of this user)
        const uint32_t t0 = t - up.tr0 + tb;
        const uint32_t t1 = (hi < up.tr0 + up.ntr ? hi : up.tr0 + up.ntr) - up.tr0 + tb;
        const uint32_t b0 = (t0 * 4) & ~63u, b1 = (t1 * 4 + 63) & ~63u;
        rd(x.bt.get_noc_addr(u, b0), x.scr + SCR_BTT, b1 - b0);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* btt = w32(x.scr + SCR_BTT + (t0 * 4 - b0));
        for (uint32_t i = 0; i < t1 - t0; ++i) {
            bts[trl + i] = btt[i];
        }
        trl += t1 - t0;
        t += t1 - t0;
    }
    // prefetch tile rows [0, npre) (core-local order)
    uint32_t n = 0;
    const uint32_t room = (KC_PAGES - x.kc_wr) / 4;  // never straddle the ring end (loops: kc_wr carries over)
    for (t = lo; t < hi && n < room; ++t, ++n) {
        const uint32_t u = p.user_of_tr(t);
        const UserPlan& up = p.u[u];
        // stop before a tile row a completing group is being written into (nc_pro1, before barrier 1). Chain mode:
        // also one completed by an earlier row of the chain (positions pos - ci .. pos; with K <= 3 its group is in
        // this row's last tile row too)
        const uint32_t r4 = (up.n - 1) % 4, ci = u % QSA_CHAIN;
        if ((r4 == 3 || ci > r4) && t == up.tr0 + up.ntr - 1 && p.last_tr(u)) {
            break;
        }
    }
    x.npre = n;
    if (n > 0) {
        ocb_reserve_back(CB_KC, 4 * n);
        const uint32_t w = get_write_ptr(CB_KC);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t R = bts[j];
            for (uint32_t d = 0; d < 4; ++d) {
                KC_RD(rd(x.kc.get_noc_addr(R * 4 + d), w + (4 * j + d) * T16, T16));
            }
        }
        noc_async_read_barrier();
        ocb_push_back(CB_KC, 4 * n);
        x.kc_wr = (x.kc_wr + 4 * n) % KC_PAGES;
    }
}

// score phase: this core's compressed-key tile rows, one segment (OP_SCORE) per user
__attribute__((noinline)) void br_score(Ctx& x) {
    const Plan& p = *x.pl;
    const uint32_t lo = p.tr_lo(x.a.me), hi = p.tr_lo(x.a.me + 1);
    volatile tt_l1_ptr uint32_t* bts = w32(x.scr + SCR_BTS);
    uint32_t t = lo, trl = 0;  // trl: core-local tile-row index; x.kc_wr: CB_KC write offset (pages)
    while (t < hi) {
        const uint32_t u = p.user_of_tr(t);
        const UserPlan& up = p.u[u];
        const uint32_t n = (hi < up.tr0 + up.ntr ? hi : up.tr0 + up.ntr) - t;
        push_cmd(OP_SCORE, n);
        // the user's indexer q from its owner
        ocb_reserve_back(CB_QIS, 4);
        for (uint32_t d = 0; d < 4; ++d) {  // rows 0-3 only (rows 4-31 of CB_QIS are zero: the column sums)
            for (uint32_t h = 0; h < 2; ++h) {
                rd(x.core(u, cb_base(CB_QI) + d * T32 + 1024 * h), get_write_ptr(CB_QIS) + d * T32 + 1024 * h, 256);
            }
        }
        noc_async_read_barrier();
        ocb_push_back(CB_QIS, 4);
        // the remaining compressed-key tiles, up to 4 tile rows per read barrier, never straddling the ring end
        uint32_t i = trl < x.npre ? (x.npre - trl < n ? x.npre - trl : n) : 0;
        while (i < n) {
            uint32_t nb = n - i;
            if (nb > 4) {
                nb = 4;
            }
            const uint32_t room = (KC_PAGES - x.kc_wr) / 4;
            if (nb > room) {
                nb = room;
            }
            ocb_reserve_back(CB_KC, 4 * nb);
            const uint32_t w = get_write_ptr(CB_KC);
#if QSA_DUAL
            noc_async_read_set_trid(TRID_KC, ONOC);
            for (uint32_t j = 0; j < nb; ++j) {
                const uint32_t R = bts[trl + i + j];
                for (uint32_t d = 0; d < 4; ++d) {
                    if (d < QSA_DUAL / 2) {
                        rdo(x.kc.get_noc_addr_o(R * 4 + d), w + (4 * j + d) * T16, T16);
                    } else {
                        KC_RD(rd(x.kc.get_noc_addr(R * 4 + d), w + (4 * j + d) * T16, T16));
                    }
                }
            }
            noc_async_read_set_trid(0, ONOC);
            noc_async_read_barrier_with_trid(TRID_KC, ONOC);
#else
            for (uint32_t j = 0; j < nb; ++j) {
                const uint32_t R = bts[trl + i + j];
                for (uint32_t d = 0; d < 4; ++d) {
                    KC_RD(rd(x.kc.get_noc_addr(R * 4 + d), w + (4 * j + d) * T16, T16));
                }
            }
#endif
            noc_async_read_barrier();
            ocb_push_back(CB_KC, 4 * nb);
            x.kc_wr = (x.kc_wr + 4 * nb) % KC_PAGES;
            i += nb;
        }
        trl += n;
        t += n;
    }
}

// top-k coordinator of the owner's user (exact radix select: 10 + 10 + 11 bits, then the tie quotas in core order)
// owner, reducer mode: own[off, off + n) = the sum of the NRED reducers' words [off, off + n) (n <= 64)
QSA_HOT void red_pull(const Ctx& x, uint32_t off, uint32_t n) {
    volatile tt_l1_ptr uint32_t* own = w32(x.kvb + KV_OWN);
    const uint32_t* rb = reinterpret_cast<const uint32_t*>(x.kvb + KV_RED);  // read after the barrier + invalidate
    for (uint32_t k = 0; k < NRED; ++k) {
        rd(x.core(1 + k, x.kvb + KV_OWN + 4 * off), x.kvb + KV_RED + 256 * k, 4 * n);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t v = 0;
        for (uint32_t k = 0; k < NRED; ++k) {
            v += rb[64 * k + i];
        }
        own[off + i] = v;
    }
}

#if QSA_RED_MODE == 2 || QSA_RED_MODE == 3
// owner, one-pull reducer mode (push mode: the reducers already wrote KV_RED): each reducer's round-1 words [H1F, H1C +
// 32) in one read; the coarse sums, then the fine sums of the threshold's coarse block only (radix_pick reads no other
// fine bin)
QSA_HOT void red_pull_all(const Ctx& x, uint32_t krem) {
    constexpr uint32_t W = H1C + 32;
    volatile tt_l1_ptr uint32_t* own = w32(x.kvb + KV_OWN);
    const uint32_t* rb = reinterpret_cast<const uint32_t*>(x.kvb + KV_RED);
#if QSA_RED_MODE == 2
    for (uint32_t k = 0; k < NRED; ++k) {
        rd(x.core(1 + k, x.kvb + KV_OWN + 4 * H1F), x.kvb + KV_RED + 4 * W * k, 4 * W);
    }
    noc_async_read_barrier();
#endif
    invalidate_l1_cache();
    uint32_t cum = 0, cb = 31;
    for (uint32_t i = 0; i < 32; ++i) {
        uint32_t v = 0;
        for (uint32_t k = 0; k < NRED; ++k) {
            v += rb[W * k + H1C + i];
        }
        own[H1C + i] = v;
    }
    for (; cb > 0 && cum + own[H1C + cb] < krem; --cb) {
        cum += own[H1C + cb];
    }
    for (uint32_t i = 32 * cb; i < 32 * cb + 32; ++i) {
        uint32_t v = 0;
        for (uint32_t k = 0; k < NRED; ++k) {
            v += rb[W * k + H1F + i];
        }
        own[H1F + i] = v;
    }
}
#endif

#if QSA_VGEARLY
// owner, DIET2 without helpers: while waiting on SEM_OWN, read prologue part 2's v / gate inputs (user vg_u) as soon as
// the TRISC has popped the q / k inputs whose regions they reuse (else they waited for the whole top-k)
__attribute__((noinline)) void own_wait(Ctx& x, uint32_t v) {
    volatile tt_l1_ptr uint32_t* sm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem(SEM_OWN));
    while (true) {
        invalidate_l1_cache();
        if (sm[0] >= v) {
            break;
        }
        if (x.vg_u != 0xFFFFFFFF && cb_pages_reservable_at_back(CB_XQK, 8) && cb_pages_reservable_at_back(CB_WQK, 8)) {
            in2(x, x.vg_u, false, 2);
            x.vg_u = 0xFFFFFFFF;
        }
    }
    invalidate_l1_cache();
}
#define OWN_WAIT(v) own_wait(x, v)
#else
#define OWN_WAIT(v) sem_wait_ge(SEM_OWN, v)
#endif

#if defined(QSA_SPLIT)
// ---- indexer split over the chips: the owner's exchanges (qxg.hpp; lanes = the program's fabric all-reduce lanes,
// integer sums). Exchange k of a step: 0..2 the round histograms, 3 the tie counts, 4 the selection. Every owner core
// (u < B) runs all 5 every step (dummies when it has nothing to merge): the lanes wait for every producer.
struct XgC {
    static constexpr uint32_t X_S = QSA_X_S, X_QT = QSA_X_QT, X_V = QSA_X_V, X_SEG = QSA_X_SEG;
    static constexpr uint32_t X_ADDR_SEM = QSA_X_ADDR_SEM, X_OWN_SEM = QSA_X_OWN_SEM, X_LANES = QSA_X_LANES;
    static constexpr uint32_t X_LX0 = QSA_X_LX0, X_LY0 = QSA_X_LY0, X_LX1 = QSA_X_LX1, X_LY1 = QSA_X_LY1;
    static constexpr uint32_t X_SKIP_SEM = QSA_X_SKIP_SEM;
};
// words [0, 32 nt) at L1 src (bias-encoded) -> exchange k; returns once its result (every chip's sum) is at x.a.xres
__attribute__((noinline)) void xg_run(const Ctx& x, uint32_t u, uint32_t src, uint32_t nt, uint32_t k) {
    qxg::put_row<XgC>(src, u, nt);
    sem_wait_ge(QSA_X_CSEM, x.a.xtgt[k]);
    invalidate_l1_cache();
}
FORCE_INLINE uint32_t xg_get(const Ctx& x, uint32_t u, uint32_t w) { return qxg::get<XgC>(x.a.xres, u, w); }
// round r's histogram words own[hf, hf + n) (fine then coarse, contiguous) -> the sum over the chips, decoded back
// into own[] for the words the radix pick reads: the ncw coarse words, then the fine block it picks (pick_split)
__attribute__((noinline)) void xg_hist(const Ctx& x, uint32_t u, uint32_t hf, uint32_t n, uint32_t r) {
    volatile tt_l1_ptr uint32_t* own = w32(x.kvb + KV_OWN);
    for (uint32_t i = 0; i < n; ++i) {
        own[hf + i] += qxg::BIAS;
    }
    xg_run(x, u, x.kvb + KV_OWN + 4 * hf, n / 32, r);
}
// radix_pick over the decoded global histogram (res words: fine [0, nf), coarse [nf, nf + ncoarse)); decodes the words
// it reads into own[] (fine at hf, coarse at hcw) so the caller's own[hf + b] checks see the global counts
__attribute__((noinline)) uint32_t
pick_split(const Ctx& x, uint32_t u, uint32_t hf, uint32_t hcw, uint32_t ncoarse, uint32_t& krem) {
    volatile tt_l1_ptr uint32_t* own = w32(x.kvb + KV_OWN);
    const uint32_t nf = 32 * ncoarse;
    for (uint32_t i = 0; i < ncoarse; ++i) {
        own[hcw + i] = xg_get(x, u, nf + i);
    }
    uint32_t cum = 0, cb = ncoarse - 1;
    for (;; --cb) {
        const uint32_t v = own[hcw + cb];
        if (cum + v >= krem || cb == 0) {
            break;
        }
        cum += v;
    }
    for (uint32_t i = 32 * cb; i < 32 * cb + 32; ++i) {
        own[hf + i] = xg_get(x, u, i);
    }
    uint32_t f = cb * 32 + 31;
    for (;; --f) {
        const uint32_t v = own[hf + f];
        if (cum + v >= krem || f == cb * 32) {
            break;
        }
        cum += v;
    }
    krem -= cum;
    return f;
}
// an exchange with nothing to merge (keeps the lanes' count): one tile of whatever SCR_SEL holds
__attribute__((noinline)) void xg_dummy(const Ctx& x, uint32_t u, uint32_t k0, uint32_t k1) {
    for (uint32_t k = k0; k < k1; ++k) {
        xg_run(x, u, x.scr + SCR_SEL, 1, k);
    }
}
#endif

__attribute__((noinline)) void br_coordinate(Ctx& x, uint32_t u) {
    const Plan& p = *x.pl;
    uint32_t first, nc;
    p.contributors(u, first, nc);
    volatile tt_l1_ptr uint32_t* own = w32(x.kvb + KV_OWN);
    volatile tt_l1_ptr uint32_t* msg = w32(x.scr + SCR_MSG);
    uint32_t krem = TOPK_G;
    auto bcast = [&](uint32_t r, uint32_t a0, uint32_t a1, uint32_t fin) {
        msg[0] = a0;
        msg[1] = a1;
        msg[2] = fin;
        msg[3] = r + 1;
        if (x.a.mc[0] != 0 && nc >= 16) {  // many contributors: every core's mailbox slot (u, r), one multicast per
                                           // rectangle (at large B, concurrent multicasts of all owners cost more)
            x.mcast_all(x.scr + SCR_MSG, x.scr + SCR_MBOX + (u * 4 + r) * 16, 16, false);
        } else {
            for (uint32_t k = 0; k < nc; ++k) {
                wr(x.scr + SCR_MSG, x.core(first + k, x.scr + SCR_MBOX + (u * 4 + r) * 16), 16);
            }
        }
        noc_async_write_barrier();
    };
    // digit rounds; FINAL (fin = 1) when the threshold bin is needed whole (v == krem: no ties to break) or after the
    // last digit: the contributors then select digit > b, keep digit == b as tie candidates and report
    uint32_t cnt = (QSA_RED_MODE == 3 && p.red()) ? NRED : nc;  // (push mode: round 1 counts the reducers)
    OWN_WAIT(cnt);
    for (uint32_t r = 0; r < 3; ++r) {
        ts_mark(8 + r);
        const uint32_t hf = r == 0 ? H1F : (r == 1 ? H2F : H3F), hcw = r == 0 ? H1C : (r == 1 ? H2C : H3C);
        if (p.red() && r == 0) {  // round 1: the coarse bins, then the fine bins of the threshold's coarse bin
#if QSA_RED_MODE == 2 || QSA_RED_MODE == 3
            red_pull_all(x, krem);
#else
            red_pull(x, hcw, 32);
            uint32_t cum = 0, cb = 31;
            for (; cb > 0 && cum + own[hcw + cb] < krem; --cb) {
                cum += own[hcw + cb];
            }
            red_pull(x, hf + 32 * cb, 32);
#endif
        }
#if QSA_HLIST
        if (!(p.red() && r == 0)) {  // the contributors' lists (count 0: that one sent atomics)
            invalidate_l1_cache();
            const uint32_t slotw = hl_slot_words(nc);
            for (uint32_t k = 0; k < nc; ++k) {
                const uint32_t* sl = reinterpret_cast<const uint32_t*>(x.kvb + KV_HLR + 4 * slotw * k);
                const uint32_t n = sl[0];
                for (uint32_t i = 1; i <= n; ++i) {
                    const uint32_t w = sl[i], d = w >> 21, c = w & 0x1FFFFFu;
                    own[hf + d] += c;
                    own[hcw + (d >> 5)] += c;
                }
            }
        }
#endif
#if defined(QSA_SPLIT)
        uint32_t b;
        if (p.split) {
            xg_hist(x, u, hf, r == 2 ? 2112 : 1056, r);
            b = pick_split(x, u, hf, hcw, r == 2 ? 64 : 32, krem);
        } else {
            b = radix_pick(own + hf, own + hcw, r == 2 ? 64 : 32, krem);
        }
#else
        const uint32_t b = radix_pick(own + hf, own + hcw, r == 2 ? 64 : 32, krem);
#endif
        const uint32_t fin = (r == 2 || own[hf + b] == krem) ? 1 : 0;
        bcast(r, b, krem, fin);
        cnt += nc;
        OWN_WAIT(cnt);
        if (fin) {
#if defined(QSA_SPLIT)
            if (p.split) {
                xg_dummy(x, u, r + 1, 3);  // the rounds this step skips (every chip skips the same: global counts)
            }
#endif
            break;
        }
    }
    // tie round: krem keys equal to the threshold are taken, lowest group first (= contributor order)
    ts_mark(11);
    uint32_t off = 0, rem = krem;
#if defined(QSA_SPLIT)
    // the chips' (above, equal) counts -> this chip's tie quota and list offset: ties are taken lowest group first =
    // chip order (contiguous key ranges), then contributor order inside the chip
    uint32_t off0 = 0, nme = 0;
    if (p.split) {
        uint32_t ngt_l = 0, neq_l = 0;
        for (uint32_t k = 0; k < nc; ++k) {
            ngt_l += own[HREP + 4 * k];
            neq_l += own[HREP + 4 * k + 1];
        }
        volatile tt_l1_ptr uint32_t* st = w32(x.scr + SCR_SEL);
        for (uint32_t i = 0; i < 32; ++i) {
            st[i] = qxg::BIAS + (i == 2 * x.a.chip ? ngt_l : (i == 2 * x.a.chip + 1 ? neq_l : 0));
        }
        xg_run(x, u, x.scr + SCR_SEL, 1, 3);
        uint32_t left = krem;
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t ngt_c = xg_get(x, u, 2 * c), neq_c = xg_get(x, u, 2 * c + 1);
            const uint32_t qt_c = neq_c < left ? neq_c : left;
            left -= qt_c;
            if (c < x.a.chip) {
                off0 += ngt_c + qt_c;
            } else if (c == x.a.chip) {
                rem = qt_c;
                nme = ngt_c + qt_c;
            }
        }
        off = off0;
    }
#endif
    for (uint32_t k = 0; k < nc; ++k) {
        const uint32_t ngt = own[HREP + 4 * k], neq = own[HREP + 4 * k + 1];
        const uint32_t qt = neq < rem ? neq : rem;
        rem -= qt;
        volatile tt_l1_ptr uint32_t* m = msg + 4 * k;
        m[0] = qt;
        m[1] = off;
        m[2] = 0;
        m[3] = 4;
        off += ngt + qt;
        wr(x.scr + SCR_MSG + 16 * k, x.core(first + k, x.scr + SCR_MBOX + (u * 4 + 3) * 16), 16);
    }
    noc_async_write_barrier();
    OWN_WAIT(cnt + nc);
#if defined(QSA_SPLIT)
    if (p.split) {  // the chips' parts of the selection list [off0, off0 + nme) -> the whole list on every chip
        volatile tt_l1_ptr uint32_t* sl = w32(x.scr + SCR_SEL);
        for (uint32_t i = 0; i < TOPK_G; ++i) {
            sl[i] = qxg::BIAS + ((i >= off0 && i < off0 + nme) ? sl[i] : 0);
        }
        xg_run(x, u, x.scr + SCR_SEL, TOPK_G / 32, 4);
        for (uint32_t i = 0; i < TOPK_G; ++i) {
            sl[i] = xg_get(x, u, i);
        }
    }
#endif
    ts_mark(12);
#if defined(QSA_DEBUG_SEL)
    if (x.a.sel_addr != 0) {
        wr(x.scr + SCR_SEL, dram(x.a.sel_addr, 2048).get_noc_addr(u), 2048);
        noc_async_write_barrier();
    }
#endif
}

// a partial's Q (rows 0-3 of the 8 fp32 tiles of the q core's CB_Q32) -> CB_QA (reserved; pushed after the read
// barrier by the caller)
__attribute__((noinline)) void br_read_q(const Ctx& x, uint32_t qc) {
    ocb_reserve_back(CB_QA, 8);
    for (uint32_t d = 0; d < 8; ++d) {  // rows 0-3 only (the q heads; other rows never reach an output row)
        for (uint32_t h = 0; h < 2; ++h) {
            rd(x.core(qc, cb_base(CB_Q32) + d * T32 + 1024 * h), get_write_ptr(CB_QA) + d * T32 + 1024 * h, 256);
        }
    }
}

// attention gathers of this core's chunks; one OP_ATT per partial
#if QSA_POISON
__attribute__((noinline)) void poison_step(const Ctx& x, bool own) {
    auto fill = [](uint32_t addr, uint32_t bytes, uint32_t v) {
        volatile tt_l1_ptr uint32_t* w = w32(addr);
        for (uint32_t i = 0; i < bytes / 4; ++i) {
            w[i] = v;
        }
    };
    fill(x.scr + SCR_SEL, SCR_SELST - SCR_SEL, 0);
    fill(x.scr + SCR_SELL, SCR_QRDY - SCR_SELL, 0);
    if (own) {  // (OST / MST alias the score's KC / SR: this precedes the KC prefetch and the score)
        fill(cb_base(CB_OST), 8 * MAXSTACK * 4096, 0x7F7F7F7Fu);
        fill(cb_base(CB_MST), MAXSTACK * 4096, 0x7F7F7F7Fu);
    }
}
#endif

#ifndef QSA_K1DBG
#define QSA_K1DBG \
    0  // K1 timing experiments only (wrong output): 1 no mantissa reads, 2 no exponent copies, 4 no raw DRAM reads
#endif
#if QSA_KV_BFP8
// K1-3: raw group pages (slot j at raw + j KV_GP; the filler group at slot 8) -> the 16 bfp8_b tiles of a chunk at w
// (tt/kvfmt.py chunk_tiles). Slot j fills tile rows 4 j .. 4 j + 3: faces (j >= 4) * 2 + h, face rows 4 (j % 4) ..;
// vv: 3 bits per slot, its valid rows (rows >= them take the filler group's row fr). Full slots: 64-B local NoC
// reads (one per tile half; the caller waits for them) + exponent words; partial slots: RISC-V copies per row
// rows r0 .. 3 of the raw group page at d <- row fr of the raw group page at f (16-B mantissa rows, exponent bytes)
FORCE_INLINE void kv_rows_from(uint32_t d, uint32_t f, uint32_t r0, uint32_t fr) {
    volatile tt_l1_ptr uint8_t* de = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(d);
    volatile tt_l1_ptr uint8_t* fe = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(f);
    uint32_t dm = d + 128, fm = f + 128 + fr * 16;
    for (uint32_t b = 0; b < 32; ++b, dm += 64, fm += 64) {
        const uint32_t e = fe[b * 4 + fr];
        volatile tt_l1_ptr uint32_t* ms = w32(fm);
        const uint32_t m0 = ms[0], m1 = ms[1], m2 = ms[2], m3 = ms[3];
        for (uint32_t r = r0; r < 4; ++r) {
            volatile tt_l1_ptr uint32_t* md = w32(dm + r * 16);
            md[0] = m0;
            md[1] = m1;
            md[2] = m2;
            md[3] = m3;
            de[b * 4 + r] = e;
        }
    }
}
__attribute__((noinline)) void kv_shuffle(uint32_t w, uint32_t raw, uint32_t vv, uint32_t fr) {
    const uint32_t fg = raw + 8 * KV_GP;
    if (vv != 0x924924) {  // invalid rows: the filler group page becomes 4 copies of row fr, partial pages take it
        kv_rows_from(fg, fg, 0, fr);  // (row fr onto itself is a no-op copy)
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t vj = (vv >> (3 * j)) & 7;
            if (vj > 0 && vj < 4) {
                kv_rows_from(raw + j * KV_GP, fg, vj, fr);
            }
        }
    }
    // every slot is now a whole group page (its own, or the filler's when empty): 64-B local reads with the read
    // command buffer's state set once, addresses advanced by addition only (K1-5: index arithmetic and per-row
    // RISC-V copies, not the NoC, were the step cost)
    noc_async_read_one_packet_set_state(get_noc_addr(raw), 64);
    for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t g = ((vv >> (3 * j)) & 7) ? raw + j * KV_GP : fg;
        const uint32_t off = (j < 4 ? 0 : 2) * 256 + (j % 4) * 64, eoff = (j < 4 ? 0 : 2) * 16 + (j % 4) * 4;
        uint32_t md = w + 64 + off, ed = w + eoff, gm = g + 128;
        volatile tt_l1_ptr uint32_t* ge = w32(g);
        for (uint32_t t = 0; t < 16; ++t, gm += 128, md += KV_TB, ed += KV_TB, ge += 2) {
#if !(QSA_K1DBG & 1)
            noc_async_read_one_packet_with_state(gm, md);
            noc_async_read_one_packet_with_state(gm + 64, md + 256);
#endif
#if !(QSA_K1DBG & 2)
            const uint32_t e0 = ge[0], e1 = ge[1];
            *w32(ed) = e0;
            *w32(ed + 16) = e1;
#endif
        }
    }
}
#endif

__attribute__((noinline)) void br_attend(Ctx& x) {
    const Plan& p = *x.pl;
    const uint32_t lo = p.ch_lo(x.a.me), hi = p.ch_lo(x.a.me + 1);
    uint32_t k = lo;
    uint32_t bt_u = 0xFFFFFFFF, bt_blk = 0, bt_val = 0;
    auto bt_of = [&](uint32_t u, uint32_t blk) {
        if (u != bt_u || blk != bt_blk) {
            bt_val = x.bt_entry(u, blk, SCR_BTW_BR);
            bt_u = u;
            bt_blk = blk;
        }
        return bt_val;
    };
    while (k < hi) {
        const uint32_t u = p.user_of_ch(k);
        const UserPlan& up = p.u[u];
        const uint32_t k0 = k - up.ch0;  // (a multiple of cp: core ranges start at partials)
        uint32_t k1 = (hi < up.ch0 + up.nch ? hi : up.ch0 + up.nch) - up.ch0;
        if (k1 - k0 > p.cp) {
            k1 = k0 + p.cp;
        }
        const uint32_t nch = k1 - k0;
        const uint32_t pos = up.n - 1;
        // the user's last chunk is masked when it holds fewer than 32 valid rows
        const uint32_t vlast = up.sparse() ? ((up.n % 4) ? up.n % 4 : 32) : (up.n - 32 * (up.nch - 1));
        const bool masked = (k1 == up.nch) && vlast < 32;
        // QSA_KEEPQ: consecutive partials of one user on this core share one Q in CB_QA (read once, popped by the
        // TRISC after the user's last partial here), so the next partial's gathers start while this one computes
        const bool keepq = QSA_KEEPQ && k1 < up.nch && up.ch0 + k1 < hi;
        const bool newq = !QSA_KEEPQ || u != x.q_u;
        x.q_u = keepq ? u : 0xFFFFFFFF;
        push_cmd(OP_ATT, nch, (masked ? 1 : 0) | (keepq ? 2 : 0));
        if (x.qpre) {  // W4: Q read before barrier 2 (its barrier below)
            x.qpre = 0;
        } else if (newq) {
            br_read_q(x, p.qcore(u));
        }
        const uint32_t ks1 = k1 < 64 ? k1 : 64;
        const uint32_t nsel = (up.sparse() && ks1 > k0 && !p.w4()) ? ks1 - k0 : 0;  // W4: already in SCR_SELL
        if (nsel > 0) {
            rd(x.core(u, x.scr + SCR_SEL + 32 * k0), x.scr + SCR_SELL, 32 * nsel);
        }
        noc_async_read_barrier();
        if (newq) {
            ocb_push_back(CB_QA, 8);
        }
        invalidate_l1_cache();
        // up to QSA_KVR chunks of the partial in flight (CB_KVRM ring; chunk j: transaction id 1 + j), each pushed
        // as soon as its reads land; chunk j + QSA_KVR is issued once the TRISC has tilized chunk j
        const uint32_t kvb = cb_base(CB_KVRM), kvo = get_write_ptr(CB_KVRM) - kvb;
        if (masked) {
            ocb_reserve_back(CB_MASK, 1);
            rd(x.cst.get_noc_addr(C_MASKV + vlast), get_write_ptr(CB_MASK), T32);
        }
#if QSA_KV_BFP8
        // K1-3: per chunk, the 8 group pages (+ the filler group) land raw past the tile ring, then become the 16
        // bfp8_b tiles of the chunk (kv_shuffle); pushed whole, the TRISC unpacks chunk j while chunk j + 1 gathers
        (void)kvo;
        const uint32_t raw = kvb + 16 * QSA_KVR * KV_TB;
        // chunk kk's raw group pages (+ the filler group); returns the valid rows per slot (3 bits each)
        auto issue_raw = [&](uint32_t kk) -> uint32_t {
            uint32_t vv = 0x924924;  // all 4
            if (up.sparse() && kk < 64) {
                volatile tt_l1_ptr uint32_t* sl = w32(x.scr + SCR_SELL);
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint32_t g = sl[8 * (kk - k0) + j];
#if !(QSA_K1DBG & 4)
                    rd(x.kv.get_noc_addr(g >> 1, (g & 1) * KV_GP), raw + j * KV_GP, KV_GP);
#endif
                }
                return vv;
            }
            const uint32_t g0 = up.sparse() ? up.cg : 8 * kk;
            const uint32_t t0 = 4 * g0;
            const uint32_t v = up.n - t0 < 32 ? up.n - t0 : 32;
            bool fill = false;
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t tj = t0 + 4 * j;
                const uint32_t vj = v > 4 * j ? (v - 4 * j < 4 ? v - 4 * j : 4) : 0;
                vv = (vv & ~(7u << (3 * j))) | (vj << (3 * j));
                fill = fill || vj < 4;
                if (vj > 0) {
                    const uint32_t g = bt_of(u, tj / BLOCK_TOK) * PAGES_PER_BLOCK + (tj % BLOCK_TOK) / 4;
                    rd(x.kv.get_noc_addr(g >> 1, (g & 1) * KV_GP), raw + j * KV_GP, KV_GP);
                }
            }
            if (fill) {  // the current token's group (valid, finite rows for the invalid ones)
                const uint32_t g = bt_of(u, pos / BLOCK_TOK) * PAGES_PER_BLOCK + (pos % BLOCK_TOK) / 4;
                rd(x.kv.get_noc_addr(g >> 1, (g & 1) * KV_GP), raw + 8 * KV_GP, KV_GP);
            }
            return vv;
        };
        // chunk kk + 1's DRAM reads are issued as soon as chunk kk is pushed, before waiting for a free ring slot
        uint32_t vv = k0 < k1 ? issue_raw(k0) : 0;
        for (uint32_t kk = k0; kk < k1; ++kk) {
            ocb_reserve_back(CB_KVRM, 16);
            noc_async_read_barrier();
#if defined(QSA_DBG_NOGATHER)
            ocb_push_back(CB_KVRM, 16);  // timing experiment only: whatever L1 holds
            if (kk + 1 < k1) {
                vv = issue_raw(kk + 1);
            }
            continue;
#endif
#if !(QSA_K1DBG & 16)
            invalidate_l1_cache();
#endif
#if !(QSA_K1DBG & 8)
            kv_shuffle(get_write_ptr(CB_KVRM), raw, vv, pos % 4);
#endif
            noc_async_read_barrier();
            ocb_push_back(CB_KVRM, 16);
            if (kk + 1 < k1) {
                vv = issue_raw(kk + 1);
            }
        }
#else
        uint32_t kk = k0;
        for (uint32_t jp = 0;; ++jp) {
            for (; kk < k1 && kk - k0 < jp + QSA_KVR; ++kk) {
                ocb_reserve_back(CB_KVRM, 16 * (kk - k0 + 1 - jp));
#if defined(QSA_DBG_NOGATHER)
                continue;  // timing experiment only: the chunks are pushed with whatever L1 holds
#endif
                noc_async_read_set_trid(1 + kk - k0);
#if QSA_DUAL
                noc_async_read_set_trid(1 + kk - k0, ONOC);
#endif
                const uint32_t w = kvb + (kvo + (kk - k0) * 16 * T16) % (16 * QSA_KVR * T16);
                uint32_t v = 32;
                if (up.sparse() && kk < 64) {
                    volatile tt_l1_ptr uint32_t* sl = w32(x.scr + SCR_SELL);
                    for (uint32_t j = 0; j < 8; ++j) {
#if QSA_DUAL
                        if (j < QSA_DUAL) {
                            rdo(x.kv.get_noc_addr_o(sl[8 * (kk - k0) + j]), w + j * KV_PAGE, KV_PAGE);
                            continue;
                        }
#endif
                        rd(x.kv.get_noc_addr(sl[8 * (kk - k0) + j]), w + j * KV_PAGE, KV_PAGE);
                    }
                } else {
                    // dense chunk kk (tokens 32 kk ..) or the sparse tail chunk (tokens 4 cg .. pos)
                    const uint32_t g0 = up.sparse() ? up.cg : 8 * kk;
                    const uint32_t t0 = 4 * g0;
                    v = up.n - t0 < 32 ? up.n - t0 : 32;
                    for (uint32_t j = 0; j < 8; ++j) {
                        const uint32_t tj = t0 + 4 * j;
                        const uint32_t vj = v > 4 * j ? (v - 4 * j < 4 ? v - 4 * j : 4) : 0;
                        if (vj == 4) {
                            const uint32_t pg = bt_of(u, tj / BLOCK_TOK) * PAGES_PER_BLOCK + (tj % BLOCK_TOK) / 4;
#if QSA_DUAL
                            if (j < QSA_DUAL) {
                                rdo(x.kv.get_noc_addr_o(pg), w + j * KV_PAGE, KV_PAGE);
                                continue;
                            }
#endif
                            rd(x.kv.get_noc_addr(pg), w + j * KV_PAGE, KV_PAGE);
                        } else {
                            uint32_t pg = 0;
                            // filler row for invalid rows: the current token (valid, finite); only partial groups need
                            // it (a block-table read: not on the selected chunks' path)
                            const uint32_t fpage = bt_of(u, pos / BLOCK_TOK) * PAGES_PER_BLOCK + (pos % BLOCK_TOK) / 4;
                            const uint64_t frow = x.kv.get_noc_addr(fpage, (pos % 4) * ROW);
                            if (vj > 0) {
                                pg = bt_of(u, tj / BLOCK_TOK) * PAGES_PER_BLOCK + (tj % BLOCK_TOK) / 4;
                            }
                            for (uint32_t r = 0; r < 4; ++r) {
                                const uint64_t src = r < vj ? x.kv.get_noc_addr(pg, r * ROW) : frow;
                                rd(src, w + j * KV_PAGE + r * ROW, ROW);
                            }
                        }
                    }
                }
            }
            noc_async_read_set_trid(0);
#if QSA_DUAL
            noc_async_read_set_trid(0, ONOC);
#endif
            if (jp == nch) {
                break;
            }
            noc_async_read_barrier_with_trid(1 + jp);
#if QSA_DUAL
            noc_async_read_barrier_with_trid(1 + jp, ONOC);
#endif
            ocb_push_back(CB_KVRM, 16);
        }
#endif
        if (masked) {
            noc_async_read_barrier();
            ocb_push_back(CB_MASK, 1);
        }
        k = up.ch0 + k1;
    }
}

FORCE_INLINE void qsa_brisc(const DmArgs& args) {
    Ctx x;
    qsa_cb_shift();
    x.init(args);
    ts_init(x, 0);
    uint32_t nnc = 0;
    for (uint32_t it = 0; it < args.loops; ++it) {
        ts_mark(0);
        x.load_plan(SCR_POS_BR, SCR_PLAN_BR);
        const Plan& p = *x.pl;
#if defined(QSA_SPLIT)
        if (x.a.me == 0) {  // the lanes: this step's exchanges run (1) or are skipped (2) (far_mk.hpp C::SKIP)
            qxg::signal<XgC>(p.split ? 1 : 2);
        }
#endif
        const bool own = x.a.me < p.B && p.u[x.a.me].active();
        uint32_t m2;
        const bool p2 = p.p2_user(x.a.me, m2) < p.B;  // this core runs (parts m2 of) a user's prologue part 2
#if QSA_POISON
        // test only: garbage in what barrier 2 orders, before this step's writers: the owner's selection list and the
        // attention slice (page 0: wrong rows), and the owner's full stacks (fp32 3.4e38). A read before its writer,
        // or a lost partial, shows in the outputs
        poison_step(x, own);
#endif
        if (own) {
            push_cmd(OP_PIX, (p.u[x.a.me].n - 1) % 4 == 3 ? 1 : 0, p.hlp);
        }
        if (p2 && (p.hlp || !p.any_sparse)) {
            push_cmd(OP_PREST, m2);
        }
        if (p.w4()) {  // cleared before barrier 1; the q core sets it after barrier 1
            w32(x.scr + SCR_QRDY)[0] = 0;
        }
        if (p.any_sparse) {
            br_prefetch(x);
        }
        ts_mark(1);
        sem_wait_ge(SEM_NC, ++nnc);
        ts_mark(2);
        global_barrier(x, ++x.nbar);
        sem_inc_local(SEM_BR);
        ts_mark(3);
        if (p.any_sparse) {
            br_score(x);
            const bool vg_late = QSA_DIET2 && p2 && !p.hlp && m2 == 3;  // (DIET2: v / gates after the top-k)
            if (p2 && !p.hlp) {
                push_cmd(OP_PREST, m2);
                in2(x, p.p2_user(x.a.me, m2), false, vg_late ? 1 : m2);
            }
            ts_mark(4);
#if QSA_VGEARLY
            x.vg_u = vg_late ? p.p2_user(x.a.me, m2) : 0xFFFFFFFF;
#endif
            if (own && p.u[x.a.me].sparse()) {
                br_coordinate(x, x.a.me);
            }
#if defined(QSA_SPLIT)
            else if (p.split && x.a.me < p.B) {
                xg_dummy(x, x.a.me, 0, 5);
            }
#endif
#if QSA_VGEARLY
            if (vg_late && x.vg_u != 0xFFFFFFFF) {  // (not read during the rounds)
                in2_vg(x, x.vg_u);
            }
            x.vg_u = 0xFFFFFFFF;
#else
            if (vg_late) {
                in2_vg(x, p.p2_user(x.a.me, m2));
            }
#endif
            ts_mark(5);
            sem_wait_ge(SEM_NC, ++nnc);            // (this core's score and prologue TRISC work is done: CB_QA is free)
            if (p.w4() && x.a.me == p.qcore(0)) {  // Q (prologue part 2, overlapping the score) is final: tell
                volatile tt_l1_ptr uint32_t* one = w32(x.scr + SCR_QRDY + 16);  // the attention cores
                one[0] = 1;
                for (uint32_t c = 0; c < p.NC; ++c) {
                    if (!p.has_ch(c)) {
                        continue;
                    }
                    wr(x.scr + SCR_QRDY + 16, x.core(c, x.scr + SCR_QRDY), 4);
                }
                noc_async_writes_flushed();
            }
            if (p.w4() && p.has_ch(x.a.me)) {
                volatile tt_l1_ptr uint32_t* rdy = w32(x.scr + SCR_QRDY);
                while (rdy[0] == 0) {
                    invalidate_l1_cache();
                }
                br_read_q(x, p.qcore(0));  // overlaps barrier 2 (Q is read only once the q core says it is final)
                x.qpre = 1;
            }
            global_barrier(x, ++x.nbar);
            sem_inc_local(SEM_BR);
            ts_mark(6);
        }
        br_attend(x);
        ts_mark(7);
        if (own) {
            push_cmd(OP_COMB, (p.nparts(x.a.me) + 7) / 8);
        }
        if (it + 1 < args.loops) {  // timing loops: counters reset, then everyone in step
            sem_wait_ge(SEM_NC, ++nnc);
            noc_semaphore_set(sem(SEM_OWN), 0);
            noc_semaphore_set(sem(SEM_PART), 0);
            global_barrier(x, ++x.nbar);
            sem_inc_local(SEM_BR);
        }
    }
    push_cmd(OP_END, 0);
    ts_flush(x, 0);
}
#endif  // COMPILE_FOR_BRISC

#if defined(COMPILE_FOR_NCRISC)
// ------------------------------------------------------------------------------------------------------------ NCRISC
__attribute__((noinline)) void copy_words(uint32_t dst, uint32_t src, uint32_t n) {
    volatile tt_l1_ptr uint32_t* d = w32(dst);
    volatile tt_l1_ptr uint32_t* s = w32(src);
    for (uint32_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
}

// owner prologue part 1: the inputs (indexer q and the compression inputs first: part 1 of the TRISC prologue starts
// on them; then the part-2 inputs), the tail slot, on a group completion the compressed-key row; returns when q_idx
// (CB_QI) is packed (the score cores read it after barrier 1)
QSA_HOT void nc_pro1(Ctx& x, uint32_t u) {
    const UserPlan& up = x.pl->u[u];
    const uint32_t pos = up.n - 1;
    const bool comp = pos % 4 == 3;
    ocb_reserve_back(CB_XIX, 4);
    ocb_reserve_back(CB_ROPE, 4);
    ocb_reserve_back(CB_WIX, 4);
    const uint32_t xix = get_write_ptr(CB_XIX), ro = get_write_ptr(CB_ROPE);
    uint32_t xcm = 0;
    if (comp) {
        ocb_reserve_back(CB_XCM, 4);
        ocb_reserve_back(CB_WKC, 4);
        xcm = get_write_ptr(CB_XCM);
    }
    // rows outside the valid ones must be finite zeros where a TRISC reduction crosses rows (score column sums of
    // q_idx, the group mean): XIX, XCM; ROPE for good measure
    x.zero_fill(xix, 4 * T32);
    x.zero_fill(ro, 4 * T32);
    if (comp) {
        x.zero_fill(xcm, 4 * T32);
    }
    noc_async_read_barrier();
    for (uint32_t d = 0; d < 4; ++d) {
        for (uint32_t h = 0; h < 4; ++h) {
            xrow(x, X_IQ + h * 4 + d, u, xix + d * T32, h);
        }
        // raw indexer key -> tail slot staging (128 fp32 contiguous) and, completing, row 3 of the group
        for (uint32_t h = 0; h < 2; ++h) {
            rd(x.xin(X_IK + d, u, h), x.scr + SCR_TSLOT + d * 128 + 64 * h, 64);
        }
        if (comp) {
            xrow(x, X_IK + d, u, xcm + d * T32, 3);
        }
        rd(x.cst.get_noc_addr(C_WIX + d), get_write_ptr(CB_WIX) + d * T32, T32);
    }
    rope_rows(x, rope_pos(x, u, pos), ro, ro + T32, 0, 5);
    if (comp) {
        rope_rows(x, rope_pos(x, u, pos - 3), ro + 2 * T32, ro + 3 * T32, 0, 1);
        const uint32_t ci = u % QSA_CHAIN;  // chain mode: row ci of its chain (positions pos - ci .. pos this step)
        for (uint32_t d = 0; d < 4; ++d) {
            rd(x.cst.get_noc_addr(C_WKC + d), get_write_ptr(CB_WKC) + d * T32, T32);
            for (uint32_t s = 0; s < 3; ++s) {  // tail slots 0-2: cols 32 d .. 32 d + 31 = 128 B
                if (QSA_CHAIN > 1 && 3 - s <= ci) {  // position pos - 3 + s is this step's row u - (3 - s)
                    xrow(x, X_IK + d, u - (3 - s), xcm + d * T32, s);
                    continue;
                }
                for (uint32_t h = 0; h < 2; ++h) {
                    rd(x.tail.get_noc_addr(u / QSA_CHAIN, ((pos - 3 + s) % QSA_TAIL_SLOTS) * 512 + d * 128 + 64 * h),
                       xcm + d * T32 + row_off32(s, h),
                       64);  // fmt: skip
                }
            }
        }
    }
    noc_async_read_barrier();
    ocb_push_back(CB_XIX, 4);
    ocb_push_back(CB_ROPE, 4);
    ocb_push_back(CB_WIX, 4);
    // the per-step zeroing (mailbox, histogram, the owner's histograms) behind the input reads
    x.zero_fill(x.scr + SCR_MBOX, MB_BYTES);
    x.zero_fill(x.scr + SCR_HIST, (2048 + 64) * 4);
    x.zero_fill(x.kvb + KV_OWN, OWN_WORDS * 4);
    x.zero_fill(cb_base(CB_QIS), 4 * T32);
    if (comp) {
        ocb_push_back(CB_XCM, 4);
        ocb_push_back(CB_WKC, 4);
    }
    ts_mark(8);
    if (!x.pl->hlp && !x.pl->any_sparse) {  // (sparse: the BRISC reads them after the score is issued)
        in2(x, u, false, 3);
    }
    if (!x.pl->hlp) {
        x.R_own = x.bt_entry(u, pos / BLOCK_TOK, SCR_BTW_NC);
    }
    // tail slot write (raw fp32 key); chain mode: after barrier 1 (NC main loop), into the user's row u / QSA_CHAIN
    if constexpr (QSA_CHAIN == 1) {
        wr(x.scr + SCR_TSLOT, x.tail.get_noc_addr(u, (pos % QSA_TAIL_SLOTS) * 512), 512);
    }
    if (comp) {
        // compressed key of group g = pos / 4 -> row g % 32 of tile row R (read-modify-write of 64-B blocks)
        const uint32_t R = x.bt_entry(u, pos / BLOCK_TOK, SCR_BTW_NC);
        ocb_wait_front(CB_KC16, 4);
        const uint32_t kc16 = get_read_ptr(CB_KC16);
        const uint32_t r = (pos / 4) % 32;
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t off = row_off16(r, h);
                rd(x.kc.get_noc_addr(R * 4 + d, off & ~63u), x.scr + SCR_RMW + (2 * d + h) * 64, 64);
            }
        }
        noc_async_read_barrier();
        for (uint32_t d = 0; d < 4; ++d) {
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t off = row_off16(r, h);
                const uint32_t blk = x.scr + SCR_RMW + (2 * d + h) * 64;
                copy_words(blk + (off & 63), kc16 + d * T16 + row_off16(0, h), 8);
                wr(blk, x.kc.get_noc_addr(R * 4 + d, off & ~63u), 64);
            }
        }
        ocb_pop_front(CB_KC16, 4);
    }
    ocb_wait_front(CB_QI, 4);
    noc_async_write_barrier();
    noc_async_read_barrier();
    ts_mark(9);
}

// owner prologue part 2: the k | v cache row; returns when q and the gates are packed (read by the attention cores /
// the combine)
__attribute__((noinline)) void nc_pro2(Ctx& x, uint32_t u, uint32_t mask) {
    const uint32_t pos = x.pl->u[u].n - 1;
    ts_mark(10);
    // cache row halves: k = row 4 of QK16 (part 2a), v = row 0 of V16 (part 2b) (bf16; 32-B local NoC copies)
    for (uint32_t part = 0; part < 2; ++part) {
        if (!(mask & (1 << part))) {
            continue;
        }
        const uint32_t cb = part ? CB_V16 : CB_QK16, row = part ? 0 : 4;
        ocb_wait_front(cb, 8);
        const uint32_t src = get_read_ptr(cb), dst = x.scr + SCR_KROW + 512 * part;
        for (uint32_t d = 0; d < 8; ++d) {
            for (uint32_t h = 0; h < 2; ++h) {
                rd(get_noc_addr(src + d * T16 + row_off16(row, h)), dst + d * 64 + 32 * h, 32);
            }
        }
        noc_async_read_barrier();
        ocb_pop_front(cb, 8);
#if QSA_KV_BFP8
        {  // read-modify-write of this half's spans of the group page: exponents [64 part, + 64), mantissas
           // [128 + 1024 part, + 1024) (4 tokens interleaved; the other half's bytes are not touched)
            if constexpr (QSA_CHAIN > 1) {  // the previous row of the chain may share the group page: after it
                if (u % QSA_CHAIN != 0) {
                    sem_wait_ge(SEM_CH, x.pl->hlp == 2 ? 1 : part + 1);
                }
            }
            invalidate_l1_cache();
            const uint32_t g = x.R_own * PAGES_PER_BLOCK + (pos % BLOCK_TOK) / 4, r = pos % 4, st = x.scr + SCR_OROW;
            const uint32_t pg = g >> 1, go = (g & 1) * KV_GP;
            rd(x.kv.get_noc_addr(pg, go + 64 * part), st, 64);
            rd(x.kv.get_noc_addr(pg, go + 128 + 1024 * part), st + 64, 1024);
            // encode while the page reads fly: mantissa words and exponents into scratch past the page span
            const uint32_t enc = st + 1088;  // 16 x 16 B mantissas + 16 exponent words (SCR_OROW has 2 KiB)
            for (uint32_t bb = 0; bb < 16; ++bb) {
                w32(enc + 256)[bb] = bfp8_enc16w(w32(dst) + bb * 8, w32(enc + bb * 16));
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint8_t* s8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(st);
            for (uint32_t bb = 0; bb < 16; ++bb) {
                volatile tt_l1_ptr uint32_t* ms = w32(enc + bb * 16);
                volatile tt_l1_ptr uint32_t* md = w32(st + 64 + bb * 64 + r * 16);
                md[0] = ms[0];
                md[1] = ms[1];
                md[2] = ms[2];
                md[3] = ms[3];
                s8[bb * 4 + r] = w32(enc + 256)[bb];
            }
            wr(st, x.kv.get_noc_addr(pg, go + 64 * part), 64);
            wr(st + 64, x.kv.get_noc_addr(pg, go + 128 + 1024 * part), 1024);
            noc_async_write_barrier();  // st is reused by the next half
            if constexpr (QSA_CHAIN > 1) {  // hand the page on to the next row of the chain (if it runs this step)
                const Plan& p = *x.pl;
                if ((u + 1) % QSA_CHAIN != 0 && u + 1 < p.B && p.u[u + 1].active()) {
                    sem_inc(x.core(part == 0 ? p.qcore(u + 1) : p.gcore(u + 1), get_semaphore(SEM_CH)), 1);
                    noc_async_atomic_barrier();
                }
            }
        }
#else
#if QSA_KV_FQ
        invalidate_l1_cache();
        fq_row(w32(dst));
#endif
        wr(dst,
           x.kv.get_noc_addr(x.R_own * PAGES_PER_BLOCK + (pos % BLOCK_TOK) / 4, (pos % 4) * ROW + 512 * part),
           512);  // fmt: skip
#endif
        ocb_wait_front(part ? CB_G : CB_Q32, 8);
    }
#if QSA_KV_BFP8
    if constexpr (QSA_CHAIN > 1) {
        if (u % QSA_CHAIN != 0) {
            noc_semaphore_set(sem(SEM_CH), 0);  // every hand-off of this step has arrived (waited for above)
        }
    }
#endif
    noc_async_write_barrier();
    noc_async_read_barrier();  // the stack initialization (issued after part 1)
    ts_mark(11);
}

// owner: the combine stacks of this step's nst stacks: m = -1e30 (unused partial slots), l = O = 0 (finite)
// (the stacks alias score-phase CBs, qsa_stage.py CB_GROUPS: at sparse steps this runs after the score, before
// barrier 2. O rows of the full stacks are all written by the partials: only the last, partly used stack is zeroed)
FORCE_INLINE void init_stacks(const Ctx& x, uint32_t nst, uint32_t nparts) {
    for (uint32_t s = 0; s < nst; ++s) {
        rd(x.cst.get_noc_addr(C_MASKV), cb_base(CB_MST) + s * T32, T32);  // all -1e30
    }
    x.zero_fill(cb_base(CB_LST), nst * T32);
    if (nparts % 8 != 0) {
        x.zero_fill(cb_base(CB_OST) + 8 * (nst - 1) * T32, 8 * T32);
    }
}

// segment of this core's score range
struct Seg {
    uint32_t u, t0, n, koff, nkeys, nsel, ncand, trl, done;
};

// send the touched bins of the local histogram (fine digits tl[0, nt); coarse = digit / 32) to the owner's at
// (fine_w, coarse_w) with NoC atomic increments, clearing them (the histogram is all zero between rounds)
// (QSA_BUCKET keep: the fine bins stay for bk_prefix, the sent coarse bins get bit 31 instead of 0)
QSA_HOT void send_hist(
    const Ctx& x, uint32_t owner, uint32_t fine_w, uint32_t coarse_w, uint32_t nt, bool keep = false) {
    // reducer mode (Plan::red), round 1 only (its counts pile on few bins; later rounds: the pulls cost more)
    const uint32_t dst = (x.pl->red() && fine_w == H1F) ? 1 + x.a.me % NRED : owner;
    uint32_t* h = reinterpret_cast<uint32_t*>(x.scr + SCR_HIST);
    uint32_t* hc = h + 2048;
    const uint16_t* tl = reinterpret_cast<const uint16_t*>(x.scr + SCR_TL);
    const uint32_t own = x.kvb + KV_OWN;
#if QSA_HLIST
    if (dst == owner) {  // the list path (or, below the threshold / too long for the slot, count 0 + the atomics)
        uint32_t first, nc;
        x.pl->contributors(owner, first, nc);  // (the owner of user u is core u)
        const uint32_t slotw = hl_slot_words(nc);
        const uint32_t slot = x.kvb + KV_HLR + 4 * slotw * (x.a.me - first);
        const bool lst = nt >= QSA_HLIST && nt + 1 <= slotw;
        uint32_t* st = reinterpret_cast<uint32_t*>(x.kvb + KV_HLS);
        st[0] = lst ? nt : 0;
        uint32_t n = 1, off = 0;  // n: staged words; off: the slot word of st[0]
        for (uint32_t i = 0; lst && i < nt; ++i) {
            const uint32_t d = tl[i];
            st[n++] = d << 21 | h[d];
            h[d] = 0;
            hc[d >> 5] = 0;
            if (n == HLS_WORDS) {
                wr(x.kvb + KV_HLS, x.core(dst, slot + 4 * off), 4 * n);
                noc_async_writes_flushed();
                off += n;
                n = 0;
            }
        }
        if (n > 0) {
            wr(x.kvb + KV_HLS, x.core(dst, slot + 4 * off), 4 * n);
        }
        noc_async_write_barrier();
        if (lst) {
            sem_inc(x.core(owner, get_semaphore(SEM_OWN)), 1);
            return;
        }
    }
#endif
#if QSA_BUCKET
    if (keep) {
        for (uint32_t i = 0; i < nt; ++i) {
            const uint32_t d = tl[i];
            sem_inc(x.core(dst, own + 4 * (fine_w + d)), h[d]);
            const uint32_t c = d >> 5;
            const uint32_t vc = hc[c];
            if (vc && !(vc >> 31)) {
                sem_inc(x.core(dst, own + 4 * (coarse_w + c)), vc);
                hc[c] = vc | 0x80000000u;
            }
        }
        nt = 0;
    }
#endif
    for (uint32_t i = 0; i < nt; ++i) {
        const uint32_t d = tl[i];
        sem_inc(x.core(dst, own + 4 * (fine_w + d)), h[d]);
        h[d] = 0;
        const uint32_t c = d >> 5;
        const uint32_t vc = hc[c];
        if (vc) {
            sem_inc(x.core(dst, own + 4 * (coarse_w + c)), vc);
            hc[c] = 0;
        }
    }
    noc_async_atomic_barrier();
    // (reducer push mode, round 1: the reducer counts its contributors and pushes the sums to the owner)
    const bool push = QSA_RED_MODE == 3 && dst != owner;
    sem_inc(push ? x.core(dst, get_semaphore(SEM_PART)) : x.core(owner, get_semaphore(SEM_OWN)), 1);
}

#if QSA_RED_MODE == 3
// reducer core 1 + k (push mode; Plan::red: one active user, owner core 0): once its contributors (cores c with
// 1 + c % NRED == me) have added their round-1 counts, write the round-1 words [H1F, H1C + 32) into the owner's KV_RED
// slot k and count on the owner's SEM_OWN (SEM_PART is free on a non-owner core until the attention: reset here)
__attribute__((noinline)) void red_push(const Ctx& x) {
    const Plan& p = *x.pl;
    constexpr uint32_t W = H1C + 32;
    uint32_t first, nc, mine = 0;
    p.contributors(0, first, nc);
    for (uint32_t c = first; c < first + nc; ++c) {
        mine += (1 + c % NRED == x.a.me) ? 1 : 0;
    }
    sem_wait_ge(SEM_PART, mine);
    noc_semaphore_set(sem(SEM_PART), 0);
    invalidate_l1_cache();
    wr(x.kvb + KV_OWN + 4 * H1F, x.core(0, x.kvb + KV_RED + 4 * W * (x.a.me - 1)), 4 * W);
    noc_async_write_barrier();
    sem_inc(x.core(0, get_semaphore(SEM_OWN)), 1);
    noc_async_atomic_barrier();
}
#endif

__attribute__((noinline)) uint32_t wait_msg(const Ctx& x, uint32_t u, uint32_t r, uint32_t& a0, uint32_t& a1) {
    volatile tt_l1_ptr uint32_t* m = w32(x.scr + SCR_MBOX + (u * 4 + r) * 16);
    do {
        invalidate_l1_cache();
    } while (m[3] != r + 1);
    a0 = m[0];
    a1 = m[1];
    return m[2];
}

#if QSA_BUCKET
static_assert(!QSA_HLIST, "QSA_BUCKET keeps the round-1 bins: atomics path only");
constexpr uint32_t BK_SEGS = 2;  // bucket starts of segment i: u16 x 1024 in the histogram's upper half (bins >= 1024
                                 // are used by round 3 only, after every segment's round-1 pass has zeroed them)
FORCE_INLINE uint16_t* bk_starts(uint32_t* h, uint32_t i) { return reinterpret_cast<uint16_t*>(h + 1024) + 1024 * i; }
// the segment's round-1 bins (h fine < 1024, kept by send_hist) -> bucket starts in descending digit order (every
// digit, empty ones too: the end of bucket d is the start of bucket d - 1); clears h and hc
QSA_HOT void bk_prefix(uint32_t* h, uint16_t* bo) {
    uint32_t* hc = h + 2048;
    uint32_t run = 0;
    for (int32_t c = 31; c >= 0; --c) {
        const uint32_t vc = hc[c] & 0x7FFFFFFFu;
        hc[c] = 0;
        uint16_t* o = bo + 32 * c;
        uint32_t* hh = h + 32 * c;
        if (vc == 0) {
            for (uint32_t k = 0; k < 32; ++k) {
                o[k] = run;
            }
            continue;
        }
        for (int32_t k = 31; k >= 0; --k) {
            o[k] = run;
            run += hh[k];
            hh[k] = 0;
        }
    }
}
#endif

QSA_HOT void nc_score(Ctx& x) {
    const Plan& p = *x.pl;
    const uint32_t lo = p.tr_lo(x.a.me), hi = p.tr_lo(x.a.me + 1);
    Seg* seg = reinterpret_cast<Seg*>(x.scr + SCR_SEGS);
    uint32_t nseg = 0, koff = 0, trl = 0;
    uint32_t* keys = reinterpret_cast<uint32_t*>(x.kvb + KV_KEYS);  // NCRISC-private: plain (cacheable) accesses
    uint16_t* cand = reinterpret_cast<uint16_t*>(x.kvb + KV_CAND);
    uint16_t* seli = reinterpret_cast<uint16_t*>(x.kvb + KV_SELI);
    uint32_t* h = reinterpret_cast<uint32_t*>(x.scr + SCR_HIST);
    uint32_t* hc = h + 2048;
    uint16_t* tl = reinterpret_cast<uint16_t*>(x.scr + SCR_TL);
    // extraction: keys of each segment, round-1 histogram (digit = bits 30..21), sent per segment
    for (uint32_t t = lo; t < hi;) {
        const uint32_t u = p.user_of_tr(t);
        const UserPlan& up = p.u[u];
        Seg& s = seg[nseg++];
        s.u = u;
        s.t0 = t - up.tr0;
        s.n = (hi < up.tr0 + up.ntr ? hi : up.tr0 + up.ntr) - t;
        s.koff = koff;
        s.trl = trl;
        uint32_t nk = 0, nt = 0;
        for (uint32_t i = 0; i < s.n; ++i) {
            ocb_wait_front(CB_SC, 1);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* row = w32(get_read_ptr(CB_SC));
            const uint32_t g0 = (s.t0 + p.trb(u) + i) * 32;  // (split: global group index)
            const uint32_t nv = up.cg - g0 < 32 ? up.cg - g0 : 32;
            for (uint32_t j = 0; j < nv; ++j) {
                const uint32_t k = row[(j < 16) ? j : (256 + j - 16)];
                keys[koff + nk++] = k;
                const uint32_t d = k >> 21;
                if (h[d]++ == 0) {
                    tl[nt++] = d;
                }
                hc[d >> 5]++;
            }
            ocb_pop_front(CB_SC, 1);
        }
        s.nkeys = nk;
        s.nsel = 0;
        s.ncand = 0;
        s.done = 0;
        ts_mark(10);  // (scoring cores; owners reuse 10-13 later) extraction done
#if QSA_BUCKET
        if (nseg <= BK_SEGS) {  // (s.done: 2 = bucket starts written, 4 = keys sorted)
            send_hist(x, u, H1F, H1C, nt, true);
            bk_prefix(h, bk_starts(h, nseg - 1));
            s.done = 2;
        } else
#endif
            send_hist(x, u, H1F, H1C, nt);
        ts_mark(11);
        koff += nk;
        trl += s.n;
        t += s.n;
    }
#if QSA_RED_MODE == 3
    if (p.red() && x.a.me >= 1 && x.a.me <= NRED) {  // a reducer: its contributors' sums -> the owner
        red_push(x);
    }
#endif
#if QSA_BUCKET
    // while the owners gather round 1: each bucketed segment's key indices into seli by digit (descending; within a
    // digit in key order), unless its round-1 digit is already here (then the plain pass)
    for (uint32_t i = 0; i < nseg && i < BK_SEGS; ++i) {
        Seg& s = seg[i];
        volatile tt_l1_ptr uint32_t* m = w32(x.scr + SCR_MBOX + (s.u * 4) * 16);
        invalidate_l1_cache();
        if (m[3] == 1) {
            continue;
        }
        uint16_t* bo = bk_starts(h, i);
        const uint32_t* kp = keys + s.koff;
        uint16_t* sp = seli + s.koff;
        for (uint32_t j = 0; j < s.nkeys; ++j) {
            sp[bo[(kp[j] >> 21) & 1023]++] = j;  // -> bo[d] = the end of bucket d
        }
        s.done = 6;
    }
    ts_mark(14);
#endif
    // rounds r = 1, 2, 3: the digit b of round r - 1 -> definite selections (digit > b) / candidates (digit == b),
    // then (not final) the round-r histogram of the candidates' next digit, or (final: the owner's flag, always after
    // the last digit) the report (selected, ties) to the owner
    for (uint32_t r = 1; r <= 3; ++r) {
        const uint32_t sh0 = r == 1 ? 21 : (r == 2 ? 11 : 0), m0 = r == 3 ? 2047 : 1023;
        const uint32_t sh1 = r == 1 ? 11 : 0, m1 = r == 1 ? 1023 : 2047;
        for (uint32_t i = 0; i < nseg; ++i) {
            Seg& s = seg[i];
            if (s.done & 1) {
                continue;
            }
            uint32_t b, krem;
            const bool fin = wait_msg(x, s.u, r - 1, b, krem) != 0;
            uint32_t nt = 0, nc = 0;
            const uint32_t n = r == 1 ? s.nkeys : s.ncand;
            bool plain = r == 1;  // the round-1 pass over every key (else: candidates, or the bucket)
#if QSA_BUCKET
            if (r == 1 && (s.done & 4)) {  // the digit's bucket only; the keys above it are seli[0, start)
                plain = false;
                const uint16_t* bo = bk_starts(h, i);
                const uint32_t st = b == 1023 ? 0 : bo[b + 1], en = bo[b];
                const uint32_t* kp = keys + s.koff;
                const uint16_t* sp = seli + s.koff;
                uint16_t* cp = cand + s.koff;
                for (uint32_t q = st; q < en; ++q) {
                    const uint32_t j = sp[q];
                    cp[nc++] = j;
                    if (!fin) {
                        const uint32_t d2 = (kp[j] >> 11) & 1023;
                        if (h[d2]++ == 0) {
                            tl[nt++] = d2;
                        }
                        hc[d2 >> 5]++;
                    }
                }
                s.nsel = st;
            }
#endif
            if (plain) {  // every key: a tight pass (most keys are below the digit; locals, no Seg / generic shifts)
                const uint32_t klo = b << 21, khi = (b + 1) << 21;  // digit = bits 30..21: compare the masked key
                const uint32_t* kp = keys + s.koff;
                uint16_t* sp = seli + s.koff;
                uint16_t* cp = cand + s.koff;
                uint32_t ns = s.nsel;
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t kk = kp[j] & 0x7FFFFFFFu;
                    if (kk < klo) {
                        continue;
                    }
                    if (kk >= khi) {
                        sp[ns++] = j;
                    } else {
                        cp[nc++] = j;
                        if (!fin) {
                            const uint32_t d2 = (kk >> 11) & 1023;
                            if (h[d2]++ == 0) {
                                tl[nt++] = d2;
                            }
                            hc[d2 >> 5]++;
                        }
                    }
                }
                s.nsel = ns;
            }
            for (uint32_t j = 0; r != 1 && j < n; ++j) {
                const uint32_t idx = r == 1 ? j : cand[s.koff + j];
                const uint32_t k = keys[s.koff + idx];
                const uint32_t d = (k >> sh0) & m0;
                if (d > b) {
                    seli[s.koff + s.nsel++] = idx;
                } else if (d == b) {
                    cand[s.koff + nc++] = idx;
                    if (!fin) {
                        const uint32_t d2 = (k >> sh1) & m1;
                        if (h[d2]++ == 0) {
                            tl[nt++] = d2;
                        }
                        hc[d2 >> 5]++;
                    }
                }
            }
            s.ncand = nc;
#if QSA_BUCKET
            if (r == 1 && (s.done & 2)) {  // bins >= 1024 zero again before round 3's 11-bit histogram
                uint32_t* z = h + 1024 + 512 * i;
                for (uint32_t w = 0; w < 512; ++w) {
                    z[w] = 0;
                }
                s.done = 0;
            }
#endif
            if (!fin) {
                ts_mark(12);
                send_hist(x, s.u, r == 1 ? H2F : H3F, r == 1 ? H2C : H3C, nt);
                ts_mark(13);
            } else {
                uint32_t first, ncon;
                p.contributors(s.u, first, ncon);
                volatile tt_l1_ptr uint32_t* rep = w32(x.scr + SCR_MISC);
                rep[0] = s.nsel;
                rep[1] = s.ncand;
                rep[2] = 0;
                rep[3] = 0;
                wr(x.scr + SCR_MISC, x.core(s.u, x.kvb + KV_OWN + 4 * (HREP + 4 * (x.a.me - first))), 16);
                noc_async_write_barrier();
                sem_inc(x.core(s.u, get_semaphore(SEM_OWN)), 1);
                s.done = 1;
            }
        }
    }
    // tie quotas -> the final page ids into the owner's selection
    for (uint32_t i = 0; i < nseg; ++i) {
        Seg& s = seg[i];
        uint32_t quota, off;
        wait_msg(x, s.u, 3, quota, off);
        const uint32_t ntot = s.nsel + quota;
        if (ntot > 0) {
            // staging aligned like the destination (16-B NoC alignment)
            const uint32_t dst = x.scr + SCR_SEL + 4 * off;
            const uint32_t st = x.scr + SCR_SELST + (dst & 15);
            volatile tt_l1_ptr uint32_t* o = w32(st);
            volatile tt_l1_ptr uint32_t* bts = w32(x.scr + SCR_BTS);
            // in key order (a bitmap over the segment's keys in SCR_TL, free after the rounds): the owner's list is
            // then in group order whatever the contributor split (seli holds the rounds' picks round by round, the
            // tie quota comes last), so a user's chunks hold the same groups in every slot (batch invariance)
#if QSA_SELORD
            uint32_t* bm = reinterpret_cast<uint32_t*>(x.scr + SCR_TL);
            const uint32_t nw = (s.nkeys + 31) / 32;
            for (uint32_t w = 0; w < nw; ++w) {
                bm[w] = 0;
            }
            for (uint32_t j = 0; j < ntot; ++j) {
                const uint32_t idx = j < s.nsel ? seli[s.koff + j] : cand[s.koff + (j - s.nsel)];
                bm[idx / 32] |= 1u << (idx % 32);
            }
            uint32_t j = 0;
            for (uint32_t w = 0; w < nw; ++w) {  // w: the segment's tile row (segments start at a tile row)
                uint32_t b = bm[w];
                for (uint32_t t = 0; b != 0; ++t, b >>= 1) {
                    if (b & 1) {
                        o[j++] = bts[s.trl + w] * PAGES_PER_BLOCK + t;
                    }
                }
            }
#else
            for (uint32_t j = 0; j < ntot; ++j) {
                const uint32_t idx = j < s.nsel ? seli[s.koff + j] : cand[s.koff + (j - s.nsel)];
                o[j] = bts[s.trl + idx / 32] * PAGES_PER_BLOCK + (idx % 32);
            }
#endif
            wr(st, x.core(s.u, dst), 4 * ntot);
            if (p.w4()) {  // ... and straight into the attention cores' SCR_SELL (chunk kk = i / 8 on core kk / cp)
                for (uint32_t i = off; i < off + ntot;) {
                    const uint32_t kk = i / 8, c = kk / p.cp;  // (W4: one partial per core)
                    uint32_t e = 8 * p.cp * (c + 1);
                    if (e > off + ntot) {
                        e = off + ntot;
                    }
                    wr(st + 4 * (i - off),
                       x.core(c, x.scr + SCR_SELL + 32 * (kk - p.cp * c) + 4 * (i % 8)),
                       4 * (e - i));
                    i = e;
                }
            }
            noc_async_write_barrier();
        }
        sem_inc(x.core(s.u, get_semaphore(SEM_OWN)), 1);
    }
    noc_async_atomic_barrier();
}

// send this core's partials to the owners' stacks
__attribute__((noinline)) void nc_attend(Ctx& x) {
    const Plan& p = *x.pl;
    const uint32_t lo = p.ch_lo(x.a.me), hi = p.ch_lo(x.a.me + 1);
    uint32_t k = lo;
    uint32_t last_u = 0xFFFFFFFF, pidx = 0;
    while (k < hi) {
        const uint32_t u = p.user_of_ch(k);
        const UserPlan& up = p.u[u];
        const uint32_t k0 = k - up.ch0;  // (a multiple of cp: core ranges start at partials)
        uint32_t k1 = (hi < up.ch0 + up.nch ? hi : up.ch0 + up.nch) - up.ch0;
        if (k1 - k0 > p.cp) {
            k1 = k0 + p.cp;
        }
        if (u != last_u) {
            pidx = p.parts_before(u, x.a.me);
            last_u = u;
        }
        const uint32_t s = pidx / 8, r0 = 4 * (pidx % 8);
        ocb_wait_front(CB_MX, 1);
        ocb_wait_front(CB_L, 1);
        ocb_wait_front(CB_O, 8);
        invalidate_l1_cache();
        // m rows 0-3 (column 0) -> stack s row 0, columns r0 .. r0 + 3
        volatile tt_l1_ptr uint32_t* mx = w32(get_read_ptr(CB_MX));
        volatile tt_l1_ptr uint32_t* st = w32(x.scr + SCR_MISC + 64);
        for (uint32_t hh = 0; hh < 4; ++hh) {
            st[hh] = mx[hh * 16];
        }
        const uint32_t mst = cb_base(CB_MST) + s * T32 + (r0 / 16) * 1024 + (r0 % 16) * 4;
        wr(x.scr + SCR_MISC + 64, x.core(u, mst), 16);
        wr(get_read_ptr(CB_L), x.core(u, cb_base(CB_LST) + s * T32 + row_off32(r0, 0)), 256);
        for (uint32_t d = 0; d < 8; ++d) {
            for (uint32_t hh = 0; hh < 2; ++hh) {
                wr(get_read_ptr(CB_O) + d * T32 + row_off32(0, hh),
                   x.core(u, cb_base(CB_OST) + (s * 8 + d) * T32 + row_off32(r0, hh)),
                   256);  // fmt: skip
            }
        }
        noc_async_write_barrier();
        sem_inc(x.core(u, get_semaphore(SEM_PART)), 1);
        ocb_pop_front(CB_MX, 1);
        ocb_pop_front(CB_L, 1);
        ocb_pop_front(CB_O, 8);
        ++pidx;
        k = up.ch0 + k1;
    }
    noc_async_atomic_barrier();
}

// owner: the per-head max over the partials -> CB_MB; hand the stacks to the TRISC; write the output row
__attribute__((noinline)) void nc_combine(Ctx& x, uint32_t u) {
    const Plan& p = *x.pl;
    const uint32_t P = p.nparts(u);
    if (p.hlp) {  // the gates from the helper core
        ocb_reserve_back(CB_G, 8);
        rd(x.core(p.gcore(u), cb_base(CB_G)), get_write_ptr(CB_G), 8 * T32);
        noc_async_read_barrier();
        ocb_push_back(CB_G, 8);
    }
    sem_wait_ge(SEM_PART, P);
    ts_mark(12);
    volatile tt_l1_ptr uint32_t* mst = w32(cb_base(CB_MST));
    uint32_t best[4] = {0, 0, 0, 0};
    for (uint32_t q = 0; q < P; ++q) {
        const uint32_t s = q / 8, c0 = 4 * (q % 8);
        for (uint32_t hh = 0; hh < 4; ++hh) {
            const uint32_t c = c0 + hh;
            const uint32_t b = mst[s * 1024 + (c / 16) * 256 + (c % 16)];
            if (q == 0 || fkey(b) > fkey(best[hh])) {
                best[hh] = b;
            }
        }
    }
    ocb_reserve_back(CB_MB, 1);
    const uint32_t mb = get_write_ptr(CB_MB);
    x.zero_fill(mb, T32);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* m = w32(mb);
    for (uint32_t c = 0; c < 32; ++c) {
        m[(c / 16) * 256 + (c % 16)] = best[c % 4];
    }
    ocb_push_back(CB_MB, 1);
    ocb_push_back(CB_MST, MAXSTACK);
    ocb_push_back(CB_LST, MAXSTACK);
    ocb_push_back(CB_OST, 8 * MAXSTACK);
    // output row u: [head h | 256] bf16 from rows 0-3 of the 8 output tiles
    ocb_wait_front(CB_OUT, 8);
    ts_mark(13);
    const uint32_t o = get_read_ptr(CB_OUT);
    for (uint32_t hh = 0; hh < 4; ++hh) {  // 32-B local NoC copies
        for (uint32_t d = 0; d < 8; ++d) {
            for (uint32_t half = 0; half < 2; ++half) {
                rd(get_noc_addr(o + d * T16 + row_off16(hh, half)),
                   x.scr + SCR_OROW + (hh * 256 + d * 32 + 16 * half) * 2,
                   32);  // fmt: skip
            }
        }
    }
    noc_async_read_barrier();
    ocb_pop_front(CB_OUT, 8);
    if (x.pl->err) {  // tile-row overflow (Plan::make): NaN rows, not a silently wrong selection
        volatile tt_l1_ptr uint32_t* r = w32(x.scr + SCR_OROW);
        for (uint32_t w = 0; w < 512; ++w) {
            r[w] = 0x7FC07FC0u;
        }
    }
    if (x.a.osrc == 0) {
        wr(x.scr + SCR_OROW, x.out.get_noc_addr(u), 2048);
    } else {
        const uint32_t otb = x.a.o_tr * 64;
        for (uint32_t t = 0; t < 32; ++t) {
            for (uint32_t half = 0; half < 2; ++half) {
                wr(x.scr + SCR_OROW + 64 * t + 32 * half,
                   get_noc_addr(
                       x.a.osrc >> 16, x.a.osrc & 0xFFFF, x.a.out_addr + t * otb + row_off_tr(u, half, x.a.o_tr, 2)),
                   32);  // fmt: skip
            }
        }
    }
    noc_async_write_barrier();
}

FORCE_INLINE void qsa_ncrisc(const DmArgs& args) {
    Ctx x;
    qsa_cb_shift();
    x.init(args);
    ts_init(x, 1);
    // the zero tile
    rd(x.cst.get_noc_addr(C_ZERO), x.zero, T32);
    noc_async_read_barrier();
    uint32_t nbr = 0;
    for (uint32_t it = 0; it < args.loops; ++it) {
        ts_mark(0);
        x.load_plan(SCR_POS_NC, SCR_PLAN_NC);
        const Plan& p = *x.pl;
        const bool own = x.a.me < p.B && p.u[x.a.me].active();
        uint32_t m2;
        const uint32_t u2 = p.p2_user(x.a.me, m2);  // the user whose prologue part 2 (parts m2) runs here (or B)
        const bool p2 = u2 < p.B;
        // per-step zeroing: this core's mailbox and histogram (the owner: in nc_pro1, behind its input reads, with its
        // histograms; the stacks: init_stacks)
        const uint32_t nst = own ? (p.nparts(x.a.me) + 7) / 8 : 0;
        if (own) {
            // the stacks are pushed at full capacity (every loop starts at the CB base)
            // rewound every step (as the TRISC in op_combine): MST / LST hold MAXSTACK pages of a larger region
            // (SR / QIS: capacity 4), so the next step's push would otherwise start at page 3 and run past it
            cb_rewind(CB_MST);
            cb_rewind(CB_LST);
            cb_rewind(CB_OST);
            ocb_reserve_back(CB_MST, MAXSTACK);
            ocb_reserve_back(CB_LST, MAXSTACK);
            ocb_reserve_back(CB_OST, 8 * MAXSTACK);
            ocb_reserve_back(CB_W01, 1);
            rd(x.cst.get_noc_addr(C_W01), get_write_ptr(CB_W01), T32);
        } else {
            x.zero_fill(x.scr + SCR_MBOX, MB_BYTES);
            x.zero_fill(x.scr + SCR_HIST, (2048 + 64) * 4);
            x.zero_fill(cb_base(CB_QIS), 4 * T32);
            if (p.red() && x.a.me >= 1 && x.a.me <= NRED) {  // a histogram reducer
                x.zero_fill(x.kvb + KV_OWN, HREP * 4);
            }
            noc_async_read_barrier();
        }
        if (x.a.xw_target != 0) {  // builder mode: x produced in this program (core 0 holds the producer's signal)
            if (x.a.me == 0) {
                sem_wait_ge(x.a.xw_sem, x.a.xw_target);
                for (uint32_t c = 0; c < p.B; ++c) {
                    sem_inc(x.core(c, get_semaphore(SEM_X)), 1);
                    if (p.hlp && c < p.Bh) {
                        sem_inc(x.core(p.qcore(c), get_semaphore(SEM_X)), 1);
                    }
                    if (p.hlp == 2 && c < p.Bh) {
                        sem_inc(x.core(p.gcore(c), get_semaphore(SEM_X)), 1);
                    }
                }
                noc_async_atomic_barrier();
            }
            if (own || p2) {
                sem_wait_ge(SEM_X, it + 1);
            }
        }
        ts_mark(1);
        if (own) {
            nc_pro1(x, x.a.me);  // returns with the zero fills and W01 landed
            ocb_push_back(CB_W01, 1);
            if (!p.any_sparse) {
                init_stacks(x, nst, p.nparts(x.a.me));
            }
        }
        if (p2 && p.hlp) {
            in2(x, u2, true, m2);
            x.R_own = x.bt_entry(u2, (x.pl->u[u2].n - 1) / BLOCK_TOK, SCR_BTW_NC);
        }
        if (!p.any_sparse) {
            if (p2) {
                nc_pro2(x, u2, m2);
            }
            noc_async_read_barrier();  // dense: the stacks initialized before the attention partials arrive
        }
        ts_mark(2);
#if QSA_DUAL
        noc_async_read_barrier();  // none of this RISC's reads in flight while the BRISC reads on this NoC
#endif
        sem_inc_local(SEM_NC);
        sem_wait_ge(SEM_BR, ++nbr);
        ts_mark(3);
        if constexpr (QSA_CHAIN > 1) {  // barrier 1 passed: every completing row has read the tails
            if (own) {
                const uint32_t me = x.a.me, pos = p.u[me].n - 1;
                wr(x.scr + SCR_TSLOT, x.tail.get_noc_addr(me / QSA_CHAIN, (pos % QSA_TAIL_SLOTS) * 512), 512);
            }
        }
        if (p.any_sparse) {
            nc_score(x);
#if QSA_DUAL
            resync_reads();  // the BRISC's score reads all landed (their scores are consumed)
#endif
            ts_mark(4);
            if (p2) {
                nc_pro2(x, u2, m2);
            }
            if (own) {  // the score's CBs (KC, SC, SR, QIS) are dead: their regions become the stacks
                init_stacks(x, nst, p.nparts(x.a.me));
                noc_async_read_barrier();
            }
#if QSA_DUAL
            noc_async_read_barrier();
#endif
            sem_inc_local(SEM_NC);
            sem_wait_ge(SEM_BR, ++nbr);
        }
        ts_mark(5);
        nc_attend(x);
#if QSA_DUAL
        resync_reads();  // the BRISC's gathers all landed (their partials are written)
#endif
        ts_mark(6);
        if (own) {
            nc_combine(x, x.a.me);
            ts_mark(7);
            ocb_pop_front(CB_QI, 4);
        }
        if (p2 && (m2 & 1)) {
            ocb_pop_front(CB_Q32, 8);
        }
        if (p2 && p.hlp && (m2 & 2)) {  // the owner copied the gates
            ocb_pop_front(CB_G, 8);
        }
        if (x.a.osrc != 0 && x.a.me < p.B) {  // builder mode: every owner slot signals (inactive users too)
            sem_inc(get_noc_addr(x.a.osrc >> 16, x.a.osrc & 0xFFFF, get_semaphore(x.a.o_sem)), 1);
            noc_async_atomic_barrier();
        }
        if (it + 1 < args.loops) {
            sem_inc_local(SEM_NC);
            sem_wait_ge(SEM_BR, ++nbr);
        }
    }
    ts_flush(x, 1);
}
#endif  // COMPILE_FOR_NCRISC

}  // namespace qsa
#if defined(QSA_OS) && (QSA_OS & 2)
#pragma GCC pop_options
#endif
