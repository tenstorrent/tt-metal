// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch worker core: W(f, l, k) on both DM RISCs (BRISC the even classes, NCRISC the odd) and planner
// pi of this chip's own rows (kvd3_origin.hpp).
// Forwarding: take the packets the neighbour in direction f sends this worker on link l (they move in f ^ 1) out of
// the per-class landing pools in the order the TRISCs planned them (kvd3_worker_trisc.cpp), and for each row:
//   - write it to its output page if this chip needs it (DRAM);
//   - copy it, with its onward entry, into the open staging slot of each out port, class c + 1, in this core's L1.
// A landing slot is taken only if every copy fits its (port, class + 1) staging (the open slot plus the full ones the
// copies make, next to those still waiting for TX, at most stage_depth); else that class is skipped this round, never
// waited on: classes are served independently, deepest first (tools/kvd3_model.py). After a slot: one write barrier,
// then the filled staging slots are published to their TX and the landing slot's credit is owed to TX(f, l), which
// forwards it to the neighbour. END(c) at a pool head: publish the class-c + 1 partial slots, then tell every TX of
// this link that this producer is done with class c + 1.
// Own rows, between forwarded slots: BRISC first reads the slices' headers, summaries and lines (planner 0 also the
// chip barrier's release and the slice exchange) for the TRISCs; then each DM RISC places its rings' rows into this
// core's class-0 staging (DRAM reads), publishes them, and sends done(0) once its rings are drained.
// Done once END(c) came for every class, the own rows are placed and TX has pulled every published slot.

#include "api/dataflow/dataflow_api.h"
#ifndef KVD_LSTREAM
#define KVD_LSTREAM 1  // SCRATCH knob: 0 reads every unit's lines before the TRISCs start
#endif
#ifdef KVD_OBUDGET
#define KVD_OBUDGET_V KVD_OBUDGET  // SCRATCH: own-row entries a pass after forwarded slots moved
#else
#define KVD_OBUDGET_V 12
#endif
#include "api/debug/assert.h"
#include "kvd3_common.hpp"
#include "kvd_stats.hpp"
#ifndef KVD_FAST_PROLOGUE
#define KVD_FAST_PROLOGUE 1
#endif
#include "kvd3_origin.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/common/kernels/sparse_push_constants.hpp"

#include <cstdint>

using namespace kvd;
using namespace kvd3;

namespace {
constexpr uint8_t kXRing[] = {KVD_XRING};
constexpr uint8_t kYRing[] = {KVD_YRING};
}  // namespace

#ifdef KVD_SEQ
// zero a landing slot's stamps: header word 3, END's trailer word (in a data packet an entry word, which could look
// like a stamp to a later END), and the stamp word of rows 0..n-1
FORCE_INLINE void seq_clear(uint32_t slot_l1, uint32_t rows_off, uint32_t row_bytes, uint32_t n) {
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1)[kHdrSeq] = 0;
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1 + 48)[0] = 0;
    for (uint32_t i = 1; i <= n; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1 + rows_off + i * row_bytes - 16)[0] = 0;
    }
}
#endif

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr bool WX = get_compile_time_arg_val(3) != 0;
    constexpr bool WY = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t K = get_compile_time_arg_val(5);
    constexpr uint32_t P = get_compile_time_arg_val(6);
    constexpr uint32_t G = get_compile_time_arg_val(7);
    constexpr uint32_t B = get_compile_time_arg_val(8);
    constexpr uint32_t pool = get_compile_time_arg_val(9);
    constexpr uint32_t stage = get_compile_time_arg_val(10);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t stripe = get_compile_time_arg_val(12);
    constexpr uint32_t owner_slot_rows = get_compile_time_arg_val(13);
    constexpr uint32_t cb_ctrl = get_compile_time_arg_val(14);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(15);
    constexpr uint32_t cb_pool = get_compile_time_arg_val(16);
    constexpr uint32_t idle_flush = get_compile_time_arg_val(17);  // idle spins before partial slots are published
    constexpr uint32_t wpar = get_compile_time_arg_val(18);        // the class parity this RISC serves
    constexpr uint32_t sem_wgo = get_compile_time_arg_val(19);     // BRISC releases NCRISC after the chip barrier
    constexpr auto output_args = TensorAccessorArgs<20>();
    // compact landing: sparse_push_plan's rank table (page 0 the owners' run bases, page 1 + b block b's word ranks and
    // bitmap words); a row lands at run_base[owner] + its rank within its owner's run (sparse_push_plan plan_page)
    constexpr auto rank_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr auto input_args = TensorAccessorArgs<rank_args.next_compile_time_args_offset()>();
    constexpr auto inbox_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto table_args = TensorAccessorArgs<inbox_args.next_compile_time_args_offset()>();
    constexpr auto batch_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    (void)batch_args;
#if KVD_REPLAY != 0
    constexpr auto rec_args = TensorAccessorArgs<batch_args.next_compile_time_args_offset()>();
#endif
#ifdef KVD_COMPACT
    constexpr uint32_t rank_page_bytes = KVD_RANK_PAGE_WORDS * 4;
#endif
    // classes this RISC serves (lands, routes, signals done for c + 1, owes credits for): c % 2 == wpar; the staging of
    // class c + 1 is written only by the RISC serving c (one writer a slot)
    auto own = [](uint32_t c) { return (c % 2) == wpar; };
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
    constexpr uint32_t rows_off = slot_rows_offset(B);

    const uint32_t output_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t go_addr = get_common_arg_val<uint32_t>(8);
    const uint32_t barrier_addr = get_common_arg_val<uint32_t>(9);

    uint32_t a = 0;
    const uint32_t present = get_arg_val<uint32_t>(a++);
    const uint32_t bar_x = get_arg_val<uint32_t>(a++);
    const uint32_t bar_y = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    auto* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl);
    auto* wgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_wgo));
#ifdef KVD_STATS
    uint32_t kt[10] = {0};
    uint32_t ke[16] = {0}, kl[16] = {0}, kn[16] = {0};
    // partial slots published by END (class c) / by the idle flush, the last such publish; origin: ready, first
    // entry, first class-0 publish
    uint32_t kpe[16] = {0}, kpi[16] = {0}, kpt[16] = {0}, kr[3] = {0}, kpr[16] = {0};  // (+ rows in them)
    // prologue: table read + inbox write, exchange wait, go, headers + summaries, lines (BRISC of a planner)
    uint32_t kq[5] = {0};
    uint32_t ks[4] = {0, 0, 0, 0};  // landing: slots with rows here, rows, banks touched, same-bank page runs
    uint32_t kb_slot = 0, kb_orig = 0, kb_iter = 0, kb_copy = 0, kb_rank = 0, kb_wbar = 0, kb_pre = 0, kb_land = 0,
             kb_post = 0;  // cycles in slot processing, in own-row placing; loop rounds
#endif
#ifdef KVD_WRATE
#define KVD_NOW_() (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L))
    uint64_t w_bytes = 0;
    const uint32_t w_t0 = KVD_NOW_();
#endif
    KVD_T(kt, 0);
    if (wpar == 0) {  // one barrier member a core
        zero_ctrl(ctrl);
#ifdef KVD_SEQ
        {  // no stale stamp in the landing pool (before the barrier: nothing lands before every chip passed it)
            const uint32_t pb = align64(get_write_ptr(cb_pool));
            for (uint32_t c = 0; c < G; ++c) {
                for (uint32_t s = 0; s < pool; ++s) {
                    seq_clear(pb + pool_offset(c, s, pool, sbytes), rows_off, row_bytes, B);
                }
            }
        }
#endif
        noc_semaphore_inc(get_noc_addr(bar_x, bar_y, barrier_addr), 1);
        noc_async_atomic_barrier();
        if (present && get_arg_val<uint32_t>(kWArgPi) == 0) {  // planner 0 (this core): every core is in: release all
            auto* count_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_addr);
            noc_semaphore_wait_min(count_in, KVD3_PT_NCORES);
            noc_semaphore_set(count_in, 0);
            for (uint32_t i = 0; i < KVD3_PT_NCORES; ++i) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * P + 2 * i),
                        get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * P + 2 * i + 1),
                        go_addr),
                    1);
            }
            noc_async_atomic_barrier();
        }
        auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
        noc_semaphore_wait_min(go, 1);
        noc_semaphore_set(go, 0);
        if (present) {  // the TRISCs' release: no plan of an earlier call may read as this call's
            const uint32_t pl0 = align64(get_write_ptr(KVD3_CB_WPLAN));
            for (uint32_t i = 0; i < KVD3_WPLAN_SLOTS; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl0 + i * plan_slot_bytes(B))[0] = 0;
            }
            {  // the origin params and rings (kvd3_origin.hpp): not ready, empty
                auto* ob = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl0 + KVD3_ORIGIN_OFF);
                ob[kOpReady] = 0;
                for (uint32_t r = 0; r < kOrRings; ++r) {
                    for (uint32_t w = 0; w < kOrRingHdr / 4; ++w) {
                        ob[(kOrParamsBytes + r * kOrRingBytes) / 4 + w] = 0;
                    }
                }
            }
            cb_reserve_back(KVD3_CB_WPLAN, 1);
            cb_push_back(KVD3_CB_WPLAN, 1);
        }
        *wgo = 1;
    } else {
        while (*wgo == 0) {
        }
    }
    KVD_T(kt, 1);
    if (!present) {
        return;
    }
    const uint32_t f = get_arg_val<uint32_t>(a++);
    const uint32_t l = get_arg_val<uint32_t>(a++);
    const uint32_t k = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t pidx = get_arg_val<uint32_t>(a++);        // this worker's producer index on the TX cores
    const uint32_t tx_present = get_arg_val<uint32_t>(a++);  // bit td: TX(td, l) exists
    uint32_t tx_x[4], tx_y[4];
    for (uint32_t td = 0; td < 4; ++td) {
        tx_x[td] = get_arg_val<uint32_t>(a++);
        tx_y[td] = get_arg_val<uint32_t>(a++);
    }
    (void)l;

    const auto output = TensorAccessor(output_args, output_addr, row_bytes);
    const uint32_t stage_base = align64(get_write_ptr(cb_stage));
    const uint32_t pool_base = align64(get_write_ptr(cb_pool));
    // (the plan CB's base: its write pointer moved one page with the release, which BRISC pushed)
    const uint32_t plan_base = align64(get_write_ptr(KVD3_CB_WPLAN)) - (wpar == 0 ? 64 : 0);
#ifdef KVD_COMPACT
    const uint32_t me_bit = 1u << me;
    const auto rank_table = TensorAccessor(rank_args, get_common_arg_val<uint32_t>(12), rank_page_bytes);
    // this RISC's region of the rank CB: the run bases, then one rank page a row of a landing slot
    const uint32_t rank_l1 = align64(get_write_ptr(KVD_CB_RANK)) + wpar * (1 + (B > 8 ? B : 8)) * rank_page_bytes;
    noc_async_read(rank_table.get_noc_addr(0), rank_l1, rank_page_bytes);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint32_t* run_bases = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rank_l1);
#endif

    uint32_t processed[G], pub[4][G], openn[4][G];
#ifdef KVD_COUNT_END
#ifndef KVD_FLUSH_AGE
#define KVD_FLUSH_AGE 2700
#endif
    uint32_t open_t[4][G];
#endif
    bool end_in[G];
    for (uint32_t c = 0; c < G; ++c) {
        processed[c] = 0;
        end_in[c] = c >= KVD_GEFF_V;
        for (uint32_t td = 0; td < 4; ++td) {
            pub[td][c] = 0;
            openn[td][c] = 0;
        }
    }
    auto open_slot = [&](uint32_t td, uint32_t c) {
        return stage_base + stage_offset(td, c, pub[td][c] % stage_depth(c, stage), G, stage, sbytes);
    };
    // publish n slots of producer p, class c to TX at (x, y): its slot word, class word, then the total
    auto publish_to = [&](uint32_t x, uint32_t y, uint32_t p, uint32_t c, uint32_t n) {
        noc_semaphore_inc(get_noc_addr(x, y, ctrl + tx_pub(p, c) * 4), n);
        noc_semaphore_inc(get_noc_addr(x, y, ctrl + tx_cls_pub(c) * 4), n);
        noc_semaphore_inc(get_noc_addr(x, y, ctrl + kTxPubTotal * 4), n);
    };
    auto publish_signal = [&](uint32_t td, uint32_t c, uint32_t n) { publish_to(tx_x[td], tx_y[td], pidx, c, n); };
    // close the open slot of (td, c) (its rows and entries must already be visible)
    auto close_slot = [&](uint32_t td, uint32_t c) {
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(open_slot(td, c));
        h[kHdrEntries] = openn[td][c];
        h[kHdrClass] = c;
        h[kHdrEnd] = 0;
        openn[td][c] = 0;
        ++pub[td][c];
    };
    auto publish_partials = [&](uint32_t c_only) {  // c_only = G: every class
        bool any = false;
        for (uint32_t td = 0; td < 4; ++td) {
            for (uint32_t c = 1; c < G; ++c) {
                if (own(c - 1) && (c_only == G || c == c_only) && openn[td][c] != 0) {
#ifdef KVD_STATS
                    kpr[c] += openn[td][c];
#endif
                    close_slot(td, c);
                    publish_signal(td, c, 1);
                    any = true;
#ifdef KVD_STATS
                    ++(c_only == G ? kpi : kpe)[c];
                    kpt[c] = KVD_NOW();
#endif
                }
            }
        }
        return any;
    };
    auto owe_credit = [&](uint32_t c) {
        noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + tx_owed(k, c) * 4), 1);
        noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + kTxOwedTotal * 4), 1);
    };

    // ---- origin (kvd3_origin.hpp): this core is planner pi; its TRISCs route, BRISC and NCRISC place
    constexpr uint32_t kQ = 4 * kMaxLinks;
    constexpr uint32_t pstage = KVD3_PT_PSTAGE;
    const uint32_t pi = get_arg_val<uint32_t>(kWArgPi);
    const uint32_t pports = get_arg_val<uint32_t>(kWArgPi + 1);  // bit q = d * L + l: TX(d, l) exists
    uint32_t prd_x[kQ], prd_y[kQ];                               // the TX core of each port
    for (uint32_t q = 0; q < kQ; ++q) {
        prd_x[q] = get_arg_val<uint32_t>(kWArgPi + 2 + 2 * q);
        prd_y[q] = get_arg_val<uint32_t>(kWArgPi + 3 + 2 * q);
    }
    const uint32_t or_base = plan_base + KVD3_ORIGIN_OFF;
    auto* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base);
    const auto input = TensorAccessor(input_args, get_common_arg_val<uint32_t>(0), row_bytes);
    uint32_t slot_base = 0, me_o = 0;  // (the cache slot's first page, this chip as owner: from the params)
    uint32_t pubq[kQ], openq[kQ];
    for (uint32_t q = 0; q < kQ; ++q) {
        pubq[q] = openq[q] = 0;
    }
    auto qslot = [&](uint32_t q) {
        return stage_base + origin_slot_off(q, pubq[q] % pstage, G, stage, pstage, sbytes);
    };
    auto opublish = [&](uint32_t q) {  // close q's open slot and publish it (its reads must have landed)
        KVD_T1(kr, 2);
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qslot(q));
        h[kHdrEntries] = openq[q];
        h[kHdrClass] = 0;
        h[kHdrEnd] = 0;
        openq[q] = 0;
        ++pubq[q];
        publish_to(prd_x[q], prd_y[q], pi, 0, 1);
    };
    // a row for port q into its open class-0 slot (entry words e1, e2; local row `local`); false: no free slot
    auto place = [&](uint32_t q, uint32_t e1, uint32_t e2, uint32_t local) {
        if (openq[q] == 0 && pubq[q] - cw[p_freed(q)] >= pstage) {
            return false;  // (head of line: this port's slots wait for TX)
        }
        const uint32_t dst = qslot(q);
        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
        de[2 * openq[q]] = e1;
        de[2 * openq[q] + 1] = e2;
#ifndef KVD_ABL_NOREAD
        noc_async_read(input.get_noc_addr(slot_base + local), dst + rows_off + openq[q] * row_bytes, row_bytes);
#endif
        if (++openq[q] == B) {
            noc_async_read_barrier();
            opublish(q);
        }
        return true;
    };
#ifdef KVD_COUNT_END
    uint32_t landed = 0, landed_sent = 0, cnt_expect = 0;
#endif
    // local copies (BRISC): kCopyBatch rows through the row CB, DRAM -> L1 -> DRAM over the NoC
    constexpr uint32_t kCopyBatch = 8;
    const uint32_t prow_l1 = align64(get_write_ptr(KVD3_PT_CB_ROW));
    uint32_t copy_rows[kCopyBatch];
    uint32_t copies = 0;
    auto flush_copies = [&]() {
#ifdef KVD_COMPACT
        uint32_t c_pg[kCopyBatch];
        uint32_t last_lb = ~0u, pages = 0;
#endif
        for (uint32_t i = 0; i < copies; ++i) {
#ifndef KVD_ABL_NOREAD
            noc_async_read(input.get_noc_addr(slot_base + copy_rows[i]), prow_l1 + i * row_bytes, row_bytes);
#endif
#ifdef KVD_COMPACT
            // (local row lb * stripe + r is global row (me_o + lb * N) * stripe + r; one rank page read a block)
            if (copy_rows[i] / stripe != last_lb) {
                last_lb = copy_rows[i] / stripe;
                ++pages;
                noc_async_read(
                    rank_table.get_noc_addr(1 + me_o + last_lb * N),
                    rank_l1 + pages * rank_page_bytes,
                    rank_page_bytes);
            }
            c_pg[i] = pages;
#endif
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < copies; ++i) {
#ifdef KVD_COMPACT
            const auto* rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rank_l1 + c_pg[i] * rank_page_bytes);
            const uint32_t r = copy_rows[i] % stripe, w = r / 32;
            const uint32_t page =
                run_bases[me_o] + rp[w] + __builtin_popcount(rp[stripe / 32 + w] & ((1u << (r % 32)) - 1u));
#else
            const uint32_t page = me_o * owner_slot_rows + copy_rows[i];
#endif
#ifndef KVD_ABL_NOLAND
            noc_async_write(prow_l1 + i * row_bytes, output.get_noc_addr(page), row_bytes);
#else
            (void)page;
#endif
        }
        noc_async_writes_flushed();  // (the buffers are reused next)
#ifdef KVD_COUNT_END
        landed += copies;
#endif
        copies = 0;
    };
    auto copy = [&](uint32_t local) {
        copy_rows[copies++] = local;
        if (copies == kCopyBatch) {
            flush_copies();
        }
    };
    // an origin entry's row is in this call's part (a record's entries carry kOrRest; others were routed for it)
    auto in_part = [](uint32_t e0) { return KVD_PART == 0 || ((e0 & kOrRest) != 0) == (KVD_PART == 2); };
    bool or_ready = false, or_done = false;
    bool rec_bad = false;  // (core 0's BRISC, which writes the record's header: this call's batch user is out of range)
    (void)rec_bad;
    uint32_t cons[3] = {0, 0, 0};
#if KVD_REPLAY != 0
    // record / replay of this RISC's stream (kvd3_origin.hpp): recorder 2 pi + wpar
    constexpr uint32_t kRecPage = 4096, kRecEntriesPage = kRecPage / 16, kRecBatch = 64;
    constexpr uint32_t kRecLandingPT = owner_slot_rows;
    const auto rec = TensorAccessor(rec_args, get_common_arg_val<uint32_t>(13), kRecPage);
    const uint32_t rec_l1 = align64(get_write_ptr(KVD_CB_REC));
    const uint32_t rbatch = rec_l1 + kRecPage + wpar * kRecBatch * 16;  // this RISC's batch of entries
    // (a recording's REST entries: their own batch, filled from its end; the stream runs down from the recorder's
    // end, so a replay of one part reads only that part's entries)
    const uint32_t rbatch_r = rec_l1 + kRecPage + (2 + wpar) * kRecBatch * 16;
    const uint32_t rr = 2 * pi + wpar;
    constexpr uint32_t rcap = rec_cap(KVD3_PT_OWNER_BLOCKS * stripe, 2 * P);
    const uint32_t rbase = kRecEntriesPage + rr * rcap;
    auto rec_noc = [&](uint32_t e) { return rec.get_noc_addr(e / kRecEntriesPage) + (e % kRecEntriesPage) * 16; };
    auto rec_xfer = [&](bool write, uint32_t e, uint32_t l1, uint32_t n) {  // n entries at entry e <-> L1, by page
        while (n != 0) {
            const uint32_t k = n < kRecEntriesPage - e % kRecEntriesPage ? n : kRecEntriesPage - e % kRecEntriesPage;
            if (write) {
                noc_async_write(l1, rec_noc(e), k * 16);
            } else {
                noc_async_read(rec_noc(e), l1, k * 16);
            }
            e += k;
            l1 += k * 16;
            n -= k;
        }
    };
#endif
#if KVD_REPLAY == 1
    uint32_t rec_n = 0, rec_inb = 0, rec_rn = 0, rec_rinb = 0;  // prefix (ALL: non-REST) and REST streams
    bool rec_over = false;
    auto rec_entry = [&](const volatile tt_l1_ptr uint32_t* e) {  // (a consumed ring entry)
        if (rec_n + rec_rn >= rcap) {
            rec_over = true;
            return;
        }
        const bool rest = (e[0] & kOrRest) != 0;
        auto* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            rest ? rbatch_r + (kRecBatch - 1 - rec_rinb) * 16 : rbatch + rec_inb * 16);
        b[0] = e[0];
        b[1] = e[1];
        b[2] = e[2];
        b[3] = e[3];
        if (rest) {
            ++rec_rn;
            if (++rec_rinb == kRecBatch) {
                rec_xfer(true, rbase + rcap - rec_rn, rbatch_r, rec_rinb);
#ifdef KVD_REC_FLUSHED
                noc_async_writes_flushed();  // (the batch is reused: it has left L1; the acks need not be in)
#else
                noc_async_write_barrier();
#endif
                rec_rinb = 0;
            }
            return;
        }
        ++rec_n;
        if (++rec_inb == kRecBatch) {
            rec_xfer(true, rbase + rec_n - rec_inb, rbatch, rec_inb);
#ifdef KVD_REC_FLUSHED
            noc_async_writes_flushed();  // (the batch is reused: it has left L1; the acks need not be in)
#else
            noc_async_write_barrier();  // (the batch is reused)
#endif
            rec_inb = 0;
        }
    };
#else
    auto rec_entry = [](const volatile tt_l1_ptr uint32_t*) {};
#endif
#if KVD_REPLAY == 2
    bool rp_on = false;
    uint32_t rp_i = 0, rp_n = 0, rp_lo = 0, rp_hi = 0;
    uint32_t rp_pn = 0, rp_rn = 0,
             rp_skew = 0;  // the record's prefix and REST streams; this part replays [rp_s0, +rp_n0) then REST
    auto rp_idx = [&](uint32_t i) {  // replay position i -> entry index
        const uint32_t pn = KVD_PART == 2 ? 0 : rp_pn;
        return i < pn ? rbase + i : rbase + rcap - rp_rn + (i - pn);
    };
#endif
    // one round of this RISC's rings: rows while their ports have a free class-0 slot (a full port stops its ring
    // until TX frees one: never wait here, forwarding comes first); true if anything moved
    auto origin_step = [&](uint32_t budget) {
        if (or_done) {
            return false;
        }
        if (!or_ready) {
            if (op[kOpReady] == 0) {
                return false;
            }
            asm volatile("fence" ::: "memory");
            slot_base = op[kOpSlotBase];
            me_o = op[kOpMeO];
            or_ready = true;
            KVD_T1(kr, 0);
        }
        bool moved = false, all_fin = true;
#if KVD_REPLAY == 2
        if (!rp_on && op[kOpReplay] != 0) {
            rp_on = true;
            const auto* line = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_l1 + 64 * (1 + rr));
            rp_pn = line[0];
            rp_rn = line[1];
            rp_n = (KVD_PART == 2 ? 0 : rp_pn) + (KVD_PART == 1 ? 0 : rp_rn);
        }
        if (rp_on) {  // the recorded stream instead of the rings (the TRISCs route nothing)
            while (budget != 0 && rp_i != rp_n) {
                if (rp_i == rp_hi) {
                    // a DRAM read lands at the same offset within 64 B as its source: the REST stream starts at any
                    // entry, so read from the 64 B-aligned entry below and skip the first `skew` entries
                    const uint32_t first = rp_idx(rp_i), skew = first & 3;
                    uint32_t nb = rp_n - rp_i < kRecBatch - skew ? rp_n - rp_i : kRecBatch - skew;
                    const uint32_t pn = KVD_PART == 2 ? 0 : rp_pn;
                    if (rp_i < pn && rp_i + nb > pn) {
                        nb = pn - rp_i;  // (a batch stays inside one stream: contiguous entries)
                    }
                    rec_xfer(false, first - skew, rbatch, nb + skew);
                    noc_async_read_barrier();
                    rp_skew = skew;
                    rp_lo = rp_i;
                    rp_hi = rp_i + nb;
                }
                const auto* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbatch + (rp_skew + rp_i - rp_lo) * 16);
                const uint32_t e0 = e[0];
                KVD_T1(kr, 1);
                if (in_part(e0)) {
                    if (e0 & kOrKindCopy) {
                        copy(e[3]);
                    } else if (!place(e0 & 0xFF, e[1], e[2], e[3])) {
                        break;
                    }
                }
                ++rp_i;
                --budget;
                moved = true;
            }
            all_fin = rp_i == rp_n;
        }
#endif
        for (uint32_t t = 0; t < 3; ++t) {
            auto* rh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base + or_ring_off(t, wpar));
            const bool fin = rh[kOrFin] != 0;
            asm volatile("fence" ::: "memory");
            const uint32_t prod = rh[kOrProduced];
            asm volatile("fence" ::: "memory");
            while (cons[t] != prod && budget != 0) {
                const auto* e = rh + kOrRingHdr / 4 + (cons[t] % kOrRingN) * 4;
                const uint32_t e0 = e[0];
                KVD_T1(kr, 1);
                if (KVD_REPLAY != 1 || in_part(e0)) {  // (a recording routes every part: it sends its own)
                    if (e0 & kOrKindCopy) {
                        copy(e[3]);
                    } else if (!place(e0 & 0xFF, e[1], e[2], e[3])) {
                        break;
                    }
                }
                rec_entry(e);
                ++cons[t];
                --budget;
                moved = true;
            }
            rh[kOrConsumed] = cons[t];
            all_fin = all_fin && fin && cons[t] == prod;
        }
        if (all_fin) {  // every row of this RISC's ports placed: the partial slots, then done(0) to those ports
            flush_copies();
            noc_async_read_barrier();
            for (uint32_t q = 0; q < kQ; ++q) {
                if ((pports >> q & 1) && or_risc(q, pi) == wpar && openq[q] != 0) {
                    opublish(q);
                }
            }
            noc_async_atomic_barrier();  // every publish is in before done(0)
            for (uint32_t q = 0; q < kQ; ++q) {
                if ((pports >> q & 1) && or_risc(q, pi) == wpar) {
                    noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_done(0) * 4), 1);
                }
            }
            noc_async_atomic_barrier();
#if KVD_REPLAY == 1
            {  // the rest of the stream, its count, and (core 0's BRISC) the header
                if (rec_inb != 0) {
                    rec_xfer(true, rbase + rec_n - rec_inb, rbatch, rec_inb);
                    noc_async_write_barrier();
                }
                if (rec_rinb != 0) {
                    rec_xfer(true, rbase + rcap - rec_rn, rbatch_r + (kRecBatch - rec_rinb) * 16, rec_rinb);
                    noc_async_write_barrier();
                }
                auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbatch);
                for (uint32_t w = 0; w < 16; ++w) {
                    h[w] = 0;
                }
                h[0] = rec_over ? ~0u : rec_n;  // (word 0: the prefix stream, ~0 overflowed; word 1: the REST stream)
                h[1] = rec_over ? 0u : rec_rn;
                noc_async_write(rbatch, rec.get_noc_addr(0) + 64 * (1 + rr), 64);
                noc_async_write_barrier();
                if (pi == 0 && wpar == 0) {
                    h[0] = 2 * P;
                    h[1] = KVD3_PT_L;
                    h[2] = pports;
                    h[3] = rec_bad ? 0u : kRecMagicPT;  // (a batch user out of range routed nothing: no record)
                    h[4] = kRecLandingPT;
                    h[5] = get_common_arg_val<uint32_t>(14);
                    noc_async_write(rbatch, rec.get_noc_addr(0), 64);
                    noc_async_write_barrier();
                }
            }
#elif KVD_REPLAY == 2
            {  // this recorder's line, word 2: 1 replayed, 2 routed (the record kept: a later call may replay it)
                const auto* line = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_l1 + 64 * (1 + rr));
                auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbatch);
                for (uint32_t w = 0; w < 16; ++w) {
                    h[w] = line[w];
                }
                h[2] = rp_on ? 1 : 2;
                noc_async_write(rbatch, rec.get_noc_addr(0) + 64 * (1 + rr), 64);
                noc_async_write_barrier();
            }
#endif
            or_done = true;
            moved = true;
        }
        return moved;
    };
    auto origin_pulled = [&]() {  // every published class-0 slot of this RISC's ports pulled by TX
        for (uint32_t q = 0; q < kQ; ++q) {
            if ((pports >> q & 1) && or_risc(q, pi) == wpar && cw[p_freed(q)] != pubq[q]) {
                return false;
            }
        }
        return true;
    };
    // BRISC, before forwarding: the planner's start, for the 3 walkers of this core. Core 0 (planner 0) copies this
    // chip's own slice into the inbox and waits for the other chips' (the slice exchange), then releases every planner
    // core; each reads the slices' headers and summaries, deals the units over 3 P walkers, reads its walkers' lines,
    // and hands the TRISCs the params.
    auto origin_prologue = [&]() {
        constexpr uint32_t P3 = 3 * P;
        auto walker_of = [&](uint32_t t) { return 3 * pi + t; };
        constexpr uint32_t inbox_slot_bytes = KVD3_PT_INBOX_SLOT;
        constexpr uint32_t owner_blocks_max = KVD3_PT_OWNER_BLOCKS;
        constexpr uint32_t wpb = stripe / 32;
        constexpr uint32_t bitmap_off = ::sparse_push::plan_table::kBitmapOff;
        constexpr uint32_t kSW = ::sparse_push::plan_table::kSummaryWords;
        const auto inbox = TensorAccessor(inbox_args, get_common_arg_val<uint32_t>(2), inbox_slot_bytes);
        const uint32_t num_layers = get_common_arg_val<uint32_t>(4);
        const uint32_t layer_idx = get_common_arg_val<uint32_t>(5);
        uint32_t slot = get_common_arg_val<uint32_t>(6);
        bool bad_user = false;
#if KVD3_PT_HAS_BATCH
        {
            const auto batch = TensorAccessor(batch_args, get_common_arg_val<uint32_t>(3));
            noc_async_read(batch.get_noc_addr(0), prow_l1, sizeof(uint32_t));
            noc_async_read_barrier();
            const uint32_t user = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prow_l1);
            bad_user = user >= KVD3_PT_NUM_SLOTS / num_layers;
            rec_bad = bad_user;
            slot = bad_user ? 0 : user * num_layers + layer_idx;
        }
#else
        (void)num_layers;
        (void)layer_idx;
#endif
        const uint32_t mo = chip_owner(me);
        const uint32_t inbox_l0 = align64(get_write_ptr(KVD3_PT_CB_INBOX));
        auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KVD3_PT_SEM_GO));
        if (pi == 0) {
#ifdef KVD_COUNT_END
            {  // this chip's rows of this part: its plan header's per-owner counts (totals, rows before the split)
                const auto tbl = TensorAccessor(table_args, get_common_arg_val<uint32_t>(11), inbox_slot_bytes);
                constexpr uint32_t kHdrBytes = (::sparse_push::plan_table::kOwnerPrefixOff + 32) * 4;
                noc_async_read(tbl.get_noc_addr(0), inbox_l0, kHdrBytes);
                noc_async_read_barrier();
                const auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_l0);
                uint32_t e = 0;
                for (uint32_t o = 0; o < N; ++o) {
                    const uint32_t tot = h[::sparse_push::plan_table::kOwnerOff + o];
                    const uint32_t pre = h[::sparse_push::plan_table::kOwnerPrefixOff + o];
                    e += KVD_PART == 0 ? tot : (KVD_PART == 1 ? pre : tot - pre);
                }
                cnt_expect = e;
            }
#endif
#if !KVD_SKIP_XCHG
            const auto table = TensorAccessor(table_args, get_common_arg_val<uint32_t>(11), inbox_slot_bytes);
            noc_async_read(table.get_noc_addr(0), inbox_l0, 64);  // slot 0's header holds this call's extent
            noc_async_read_barrier();
            const auto* h0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_l0);
            const uint32_t active = h0[::sparse_push::plan_table::kWordActiveBlocks];
            const uint32_t has_split = h0[::sparse_push::plan_table::kWordHasSplit];
            const uint32_t split_block = h0[::sparse_push::plan_table::kWordSplitBlock];
            noc_async_read(table.get_noc_addr(mo), inbox_l0, inbox_slot_bytes);
            noc_async_read_barrier();
            auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_l0);
            h[::sparse_push::plan_table::kWordActiveBlocks] = active;
            h[::sparse_push::plan_table::kWordHasSplit] = has_split;
            h[::sparse_push::plan_table::kWordSplitBlock] = split_block;
            noc_async_write(inbox_l0, inbox.get_noc_addr(me), inbox_slot_bytes);
            noc_async_write_barrier();
            KVD_T(kq, 0);
            const uint32_t inbox_sem_addr = get_common_arg_val<uint32_t>(10);
#ifdef KVD_COUNT_END  // (other chips' done counts may already sit in the high half)
            {
                auto* isem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_sem_addr);
                while ((*isem & ((1u << kDoneShift) - 1)) < N - 1) {
                }
            }
#else
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_sem_addr), N - 1);
#endif
            noc_semaphore_inc(get_noc_addr(inbox_sem_addr), 0u - (N - 1));
            KVD_T(kq, 1);
#endif
            for (uint32_t p = 0; p < P; ++p) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * p),
                        get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * p + 1),
                        reinterpret_cast<uint32_t>(go)),
                    1);
            }
            noc_async_atomic_barrier();
        }
        noc_semaphore_wait_min(go, 1);
        noc_semaphore_set(go, 0);
        KVD_T(kq, 2);
#if KVD_REPLAY == 2 && KVD_FAST_PROLOGUE
        {  // a valid record of this plan build: replay it, without the slices' headers, summaries or lines
            auto* rh0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_l1);
            noc_async_read(rec.get_noc_addr(0), rec_l1, kRecPage);
            noc_async_read_barrier();
            bool ok = !bad_user && rh0[3] == kRecMagicPT && rh0[0] == 2 * P && rh0[1] == KVD3_PT_L &&
                      rh0[2] == pports && rh0[4] == kRecLandingPT && rh0[5] == get_common_arg_val<uint32_t>(14);
            for (uint32_t r = 0; ok && r < 2 * P; ++r) {
                ok = rh0[16 * (1 + r)] <= rcap;  // (~0: overflowed)
            }
            if (ok) {
                op[kOpReplay] = 1;
                for (uint32_t t = 0; t < 3; ++t) {
                    op[kOpJjBase + t] = 0;
                    op[kOpJjCount + t] = 0;
                }
                op[kOpNUnits] = 0;
                op[kOpVFirst] = 0;
                op[kOpNCold] = 0;
                op[kOpColdSplit] = 1;
                op[kOpHotSplit] = 1;
                op[kOpGLo] = 0;
                op[kOpGHot] = 0;
                op[kOpALo] = 0;
                op[kOpAHi] = 0;
                op[kOpUseSum] = 0;
                op[kOpMeO] = mo;
                op[kOpHasSplit] = 0;
                op[kOpSplitBlock] = 0;
                op[kOpPortsPresent] = pports;
                op[kOpLines] = inbox_l0 + N * 64;
                op[kOpWm] = align64(ctrl + 1024) + N * kSW * 4;
                op[kOpSlotBase] = slot * KVD3_PT_PAGES_PER_SLOT;
                op[kOpLinesRank] = ~0u;
                asm volatile("fence" ::: "memory");
                op[kOpReady] = 1;
                return;
            }
        }
#endif

        // the slices' headers and nonzero-word summaries
        const uint32_t hdr_l1 = inbox_l0;
        const uint32_t sum_l1 = align64(ctrl + 1024);  // (control words 256..: no remote writes on a worker core)
        const uint32_t wm_l1 = sum_l1 + N * kSW * 4;
        constexpr uint32_t kMaxMaskWords = 512;
        static_assert(1024 + 63 + 32 * kSW * 4 + kMaxMaskWords * 4 <= 2048 * 4);
        for (uint32_t i = 0; i < N; ++i) {
            noc_async_read(inbox.get_noc_addr(i), hdr_l1 + i * 64, 64);
            noc_async_read(
                inbox.get_noc_addr(i) + ::sparse_push::plan_table::kSummaryOff * 4, sum_l1 + i * kSW * 4, kSW * 4);
        }
        noc_async_read_barrier();
        KVD_T(kq, 3);
        uint32_t owned = 0;
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                hdr_l1 + i * 64)[::sparse_push::plan_table::kWordActiveBlocks];
            uint32_t o = act > mo ? (act - mo + N - 1) / N : 0;
            o = o < owner_blocks_max ? o : owner_blocks_max;
            o = bad_user ? 0 : o;
            op[kOpOwnedWords + i] = o * wpb;
            owned = o > owned ? o : owned;
        }
        bool use_sum = true;
        for (uint32_t i = 0; i < N; ++i) {
            use_sum = use_sum &&
                      (op[kOpOwnedWords + i] == 0 || reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                                         hdr_l1 + i * 64)[::sparse_push::plan_table::kWordHasSummary] ==
                                                         ::sparse_push::plan_table::kSummaryMagic);
        }
        // the dealing (as the planner's, over 3 P walkers)
        constexpr uint32_t kGW = 2;
        constexpr uint32_t kHSplitMax = 8;
        const uint32_t a_lo = bitmap_off, a_hi = bitmap_off + owned * wpb;
        const uint32_t g_lo = a_lo / kGW, g_hi = (a_hi + kGW - 1) / kGW;
        uint32_t g_hot = g_hi;
        bool hot_straddles = false;
        const auto* hme = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_l1 + me * 64);
        const uint32_t has_split = hme[::sparse_push::plan_table::kWordHasSplit];
        const uint32_t split_block = hme[::sparse_push::plan_table::kWordSplitBlock];
        if (has_split != 0) {
            const uint32_t lb_hot = split_block > mo ? (split_block - mo + N - 1) / N : 0;
            const uint32_t a_hot = a_lo + lb_hot * wpb;
            g_hot = a_hot / kGW < g_lo ? g_lo : (a_hot / kGW > g_hi ? g_hi : a_hot / kGW);
            hot_straddles = a_hot % kGW != 0 && a_hot / kGW >= g_lo && a_hot / kGW < g_hi;
        }
        uint32_t cold_split = 0, hot_split = kHSplitMax;
        {
            const uint32_t cold = g_hot - g_lo;
            cold_split = cold * 4 <= 2 * P3 ? 4 : (cold * 2 <= 2 * P3 ? 2 : 1);
        }
        {  // (the core's line sets: 3 walkers' share at most KVD3_PLANNER_UNITS)
            const uint32_t n_all0 = (g_hot - g_lo) * cold_split + (g_hi - g_hot) * hot_split;
            if (3 * ((n_all0 + P3 - 1) / P3) > KVD3_PLANNER_UNITS) {
                cold_split = hot_split = 1;
            }
        }
        const uint32_t n_cold = (g_hot - g_lo) * cold_split;
        const uint32_t n_all = n_cold + (g_hi - g_hot) * hot_split;
        (void)hot_straddles;
#if KVD_PART == 2 && KVD_REPLAY != 1
        const uint32_t v_first = n_cold, n_units = n_all - n_cold;
#elif KVD_PART == 1 && KVD_REPLAY != 1
        const uint32_t v_first = 0, n_units = n_cold + (hot_straddles ? hot_split : 0);
#else  // (every part: a recording routes them all)
        const uint32_t v_first = 0, n_units = n_all;
#endif
        const Deal deal{v_first, n_cold, cold_split, hot_split, g_lo, g_hot};
        uint32_t jj_total = 0;
        for (uint32_t t = 0; t < 3; ++t) {
            const uint32_t w = walker_of(t);
            const uint32_t cnt = n_units > w ? (n_units - 1 - w) / P3 + 1 : 0;
            op[kOpJjBase + t] = jj_total;
            op[kOpJjCount + t] = cnt;
            jj_total += cnt;
        }
        if (jj_total * kGW > kMaxMaskWords) {
            use_sum = false;  // (more words than the mask scratch: all lines)
        }
        op[kOpReplay] = 0;
#if KVD_REPLAY == 2
        {  // a valid record of this plan build: replay it (no lines, no routing)
            auto* rh0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_l1);
            noc_async_read(rec.get_noc_addr(0), rec_l1, kRecPage);
            noc_async_read_barrier();
            bool ok = !bad_user && rh0[3] == kRecMagicPT && rh0[0] == 2 * P && rh0[1] == KVD3_PT_L &&
                      rh0[2] == pports && rh0[4] == kRecLandingPT && rh0[5] == get_common_arg_val<uint32_t>(14);
            for (uint32_t r = 0; ok && r < 2 * P; ++r) {
                ok = rh0[16 * (1 + r)] <= rcap;  // (~0: overflowed)
            }
            if (ok) {
                op[kOpRepN0] = rh0[16 * (1 + 2 * pi)];
                op[kOpRepN1] = rh0[16 * (1 + 2 * pi + 1)];
                op[kOpReplay] = 1;
                for (uint32_t t = 0; t < 3; ++t) {
                    op[kOpJjCount + t] = 0;
                }
                jj_total = 0;
            }
        }
#endif
        // the core's lines: unit jj's slice i at lines + (jj * N + i) * 64
        const uint32_t lines = hdr_l1 + N * 64;
        // (jj, v) in the core's order (TRISC 0's units, then 1's, then 2's), only the units of rank (index within their
        // TRISC) in [rank_lo, rank_hi): each TRISC's first unit is read first, so the TRISCs start on it (kOpLinesRank)
        uint32_t rank_lo = 0, rank_hi = KVD_LSTREAM ? 1 : ~0u;
        auto each_unit = [&](auto&& fn) {
            uint32_t jj = 0;
            for (uint32_t t = 0; t < 3; ++t) {
                uint32_t j = 0;
                for (uint32_t v = walker_of(t); v < n_units; v += P3, ++jj, ++j) {
                    if (j >= rank_lo && j < rank_hi) {
                        fn(jj, v);
                    }
                }
            }
        };
        op[kOpNUnits] = n_units;
        op[kOpVFirst] = v_first;
        op[kOpNCold] = n_cold;
        op[kOpColdSplit] = cold_split;
        op[kOpHotSplit] = hot_split;
        op[kOpGLo] = g_lo;
        op[kOpGHot] = g_hot;
        op[kOpALo] = a_lo;
        op[kOpAHi] = a_hi;
        op[kOpUseSum] = use_sum ? 1 : 0;
        op[kOpMeO] = mo;
        op[kOpHasSplit] = has_split;
        op[kOpSplitBlock] = split_block;
        op[kOpPortsPresent] = pports;
        op[kOpLines] = lines;
        op[kOpWm] = wm_l1;
        op[kOpSlotBase] = slot * KVD3_PT_PAGES_PER_SLOT;
        op[kOpLinesRank] = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            if (op[kOpReplay] == 0) {  // (replaying: no lines)
                if (use_sum) {
                    uint64_t page[32];
                    for (uint32_t i = 0; i < N; ++i) {
                        page[i] = inbox.get_noc_addr(i);
                    }
                    const tt_l1_ptr uint32_t* sums = reinterpret_cast<const tt_l1_ptr uint32_t*>(sum_l1);
                    auto* wm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wm_l1);
                    constexpr uint32_t kGMask = (1u << kGW) - 1;
                    each_unit([&](uint32_t jj, uint32_t v) {
                        const uint32_t g = deal.group(v);
                        const uint32_t first_u = g * kGW - a_lo;
                        const uint32_t w32 = first_u / 32, sh = first_u % 32;
                        uint32_t m[kGW] = {0, 0};
                        for (uint32_t i = 0; i < N; ++i) {
                            const uint32_t own = op[kOpOwnedWords + i];
                            const uint32_t valid =
                                own > first_u ? (own - first_u >= kGW ? kGMask : (1u << (own - first_u)) - 1) : 0;
                            const uint32_t bits = (sums[i * kSW + w32] >> sh) & valid;
                            for (uint32_t b = 0; b < kGW; ++b) {
                                m[b] |= ((bits >> b) & 1) << i;
                            }
                        }
                        uint32_t any = 0;
                        for (uint32_t b = 0; b < kGW; ++b) {
                            wm[jj * kGW + b] = m[b];
                            any |= m[b];
                        }
                        for (; any != 0; any &= any - 1) {
                            const uint32_t i = __builtin_ctz(any);
                            noc_async_read(page[i] + ((g * kGW * 4) & ~63u), lines + (jj * N + i) * 64, 64);
                        }
                    });
                } else {
                    for (uint32_t i = 0; i < N; ++i) {
                        const uint64_t page = inbox.get_noc_addr(i);
                        each_unit([&](uint32_t jj, uint32_t v) {
                            const uint32_t g = deal.group(v);
                            const uint32_t first_u = (g * kGW > a_lo ? g * kGW : a_lo) - a_lo;
                            if (op[kOpOwnedWords + i] > first_u) {
                                noc_async_read(page + ((g * kGW * 4) & ~63u), lines + (jj * N + i) * 64, 64);
                            }
                        });
                    }
                }
            }
            noc_async_read_barrier();
            if (pass == 0) {
                op[kOpLinesRank] = 1;
                asm volatile("fence" ::: "memory");
                op[kOpReady] = 1;  // (the TRISCs start on their first unit while the rest is read)
                rank_lo = 1;
                rank_hi = ~0u;
            }
        }
        asm volatile("fence" ::: "memory");
        op[kOpLinesRank] = ~0u;
        KVD_T(kq, 4);
    };
    if (wpar == 0) {
        origin_prologue();  // the slices' headers, summaries and lines, then the params for the TRISCs
    }
    KVD_T(kt, 2);
#ifdef KVD_COUNT_END
    // Count-based termination: every worker RISC adds the rows it landed here to planner 0's count; planner 0, once
    // the count reaches this chip's rows of this part, has its TX cores tell every other chip (the high half of their
    // inbox semaphore) and, once every other chip has told it, sets every core's stop: then no row is in flight
    // anywhere (each was landed where it was needed), so every loop may end once its own traffic is drained.
    const uint64_t cnt_noc = get_noc_addr(bar_x, bar_y, ctrl + kCntRows * 4);
    const uint32_t isem_addr = get_common_arg_val<uint32_t>(10);
    bool chip_done = false, stop_sent = false;
    auto broadcast = [&](uint32_t word) {
        for (uint32_t i = 0; i < KVD3_PT_NCORES; ++i) {
            noc_semaphore_inc(
                get_noc_addr(
                    get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * P + 2 * i),
                    get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * P + 2 * i + 1),
                    ctrl + word * 4),
                1);
        }
        noc_async_atomic_barrier();
    };
    auto count_step = [&]() -> bool {
        if (landed != landed_sent) {
            noc_async_write_barrier();  // (the rows are in DRAM before they count)
            noc_semaphore_inc(cnt_noc, landed - landed_sent);
            landed_sent = landed;
        }
        if (pi == 0 && wpar == 0) {
            if (!chip_done && or_ready && cw[kCntRows] >= cnt_expect) {
                chip_done = true;
                KVD_T(kt, 9);
                broadcast(kSendDone);
            }
            auto* isem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(isem_addr);
            if (chip_done && !stop_sent && (*isem >> kDoneShift) >= N - 1) {
                noc_semaphore_inc(get_noc_addr(isem_addr), 0u - ((N - 1) << kDoneShift));
                stop_sent = true;
                KVD_T(kt, 8);
                broadcast(kStop);
            }
        }
        return cw[kStop] != 0;
    };
#endif
    uint32_t idle = 0;
    while (true) {
        bool progress = false;
        for (uint32_t cj = 0; cj < G; ++cj) {
            const uint32_t c = G - 1 - cj;
            if (!own(c)) {
                continue;
            }
            auto* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                plan_base + pool_offset(c, processed[c] % pool, pool, 1) * plan_slot_bytes(B));
            if (pl[0] != processed[c] + 1) {  // (the TRISC has seen the packet land and planned it)
                continue;
            }
            asm volatile("fence" ::: "memory");
#ifdef KVD_STATS
            const uint32_t kb0 = KVD_NOW();
#endif
            const uint32_t slot_l1 = pool_base + pool_offset(c, processed[c] % pool, pool, sbytes);
            auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
            KVD_T1(kt, 3);
#ifdef KVD_STATS
            if (kl[c] == 0) {
                kl[c] = KVD_NOW();
            }
            ++kn[c];
#endif
            if (h[kHdrEnd]) {
                KVD_T(kt, 8);
#ifdef KVD_STATS
                ke[c] = KVD_NOW();
#endif
                if (c + 1 < G) {
                    publish_partials(c + 1);  // (rows already visible: every slot ends with a barrier)
                    noc_async_atomic_barrier();
                    for (uint32_t td = 0; td < 4; ++td) {
                        if (tx_present >> td & 1) {
                            noc_semaphore_inc(get_noc_addr(tx_x[td], tx_y[td], ctrl + tx_done(c + 1) * 4), 1);
                        }
                    }
                }
                end_in[c] = true;
#ifdef KVD_SEQ
                seq_clear(slot_l1, rows_off, row_bytes, 0);
#endif
                ++processed[c];
                owe_credit(c);
                progress = true;
                continue;
            }
            const uint32_t n = h[kHdrEntries];
            ASSERT(n <= B);  // (producers close a slot at B entries; the arrays below hold B)
            auto* ents = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1 + kSlotHeaderBytes);
            // capacity: copies a port gets from this slot (the TRISC's plan)
            bool fits = true;
            for (uint32_t td = 0; td < 4 && fits; ++td) {
                const uint32_t need = pl[4 + td];
                if (need == 0) {
                    continue;
                }
                if (c + 1 >= G) {
                    fits = false;  // (cannot happen: G bounds every generation + 1; the host sizes it from the span
                                   // tables)
                    break;
                }
                const uint32_t waiting = pub[td][c + 1] - cw[w_freed(td, c + 1)];
                const uint32_t total = openn[td][c + 1] + need;
                const uint32_t slots_needed = waiting + total / B + (total % B ? 1 : 0);
                fits = slots_needed <= stage_depth(c + 1, stage);
            }
            if (!fits) {
                continue;  // skip this class this round; never wait on it
            }
#ifdef KVD_COMPACT
            uint32_t e_w0[B], e_m[B];
            for (uint32_t i = 0; i < n; ++i) {
                e_w0[i] = ents[2 * i];
                e_m[i] = ents[2 * i + 1];
            }
            // the rank pages of the rows this chip needs: issued now, waited for after the onward copies (below), so
            // the DRAM round trip overlaps them
            // (one read a block: a slot's rows mostly come from a few blocks; e_pg[i]: row i's page in the CB)
            uint32_t e_pg[B];
            {
                uint32_t last_blk = ~0u, pages = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    if (e_m[i] & me_bit) {
                        const uint32_t blk = entry_row(e_w0[i]) / stripe;
                        if (blk != last_blk) {
                            noc_async_read(
                                rank_table.get_noc_addr(1 + blk),
                                rank_l1 + (1 + pages) * rank_page_bytes,
                                rank_page_bytes);
                            last_blk = blk;
                            ++pages;
                        }
                        e_pg[i] = pages;  // (1-based: page 0 holds the run bases)
                    }
                }
            }
#endif
            // the rows
#ifdef KVD_STATS
            const uint32_t kc0 = KVD_NOW();
            kb_pre += kc0 - kb0;
#endif
            uint32_t to_publish[4] = {0, 0, 0, 0};
#ifdef KVD_FASTCOPY
            // onward copies merged into runs (consecutive rows of this slot to consecutive rows of one staging slot),
            // each one NoC packet (a run is at most a slot: B rows <= one burst)
            uint32_t run_src[4], run_dst[4], run_len[4] = {0, 0, 0, 0};  // a run a port
            auto run_flush = [&](uint32_t t) {
                if (run_len[t]) {
                    noc_async_write<NOC_MAX_BURST_SIZE>(run_src[t], get_noc_addr(run_dst[t]), run_len[t] * row_bytes);
                    run_len[t] = 0;
                }
            };
#endif
            for (uint32_t i = 0; i < n; ++i) {  // (the TRISC's plan: the NoC writes and the onward entries only)
                const auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                const uint32_t meta = pr[0], m = ents[2 * i + 1];
                const uint32_t src = slot_l1 + rows_off + i * row_bytes;
#ifndef KVD_COMPACT  // (compact: after the onward copies, once the rank pages are in)
                if (meta >> 8 & 1) {
                    noc_async_write(src, output.get_noc_addr(pr[4]), row_bytes);
#ifdef KVD_COUNT_END
                    ++landed;
#endif
                }
#endif
                const uint32_t no = meta & 3, cc = c + 1;
                for (uint32_t o = 0; o < no; ++o) {
                    const uint32_t td = (meta >> (2 + 2 * o)) & 3;
                    const uint32_t dst = open_slot(td, cc);
                    const uint32_t j = openn[td][cc];
                    auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                    de[2 * j] = pr[1 + o];
                    de[2 * j + 1] = m;
#ifdef KVD_FASTCOPY
                    {
                        const uint32_t d_l1 = dst + rows_off + j * row_bytes;
                        if (run_len[td] && src == run_src[td] + run_len[td] * row_bytes &&
                            d_l1 == run_dst[td] + run_len[td] * row_bytes) {
                            ++run_len[td];
                        } else {
                            run_flush(td);
                            run_src[td] = src;
                            run_dst[td] = d_l1;
                            run_len[td] = 1;
                        }
                    }
#else
                    noc_async_write(src, get_noc_addr(dst + rows_off + j * row_bytes), row_bytes);
#endif
#ifdef KVD_COUNT_END
                    if (j == 0) {
                        open_t[td][cc] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
                    }
#endif
                    if (++openn[td][cc] == B) {
#ifdef KVD_FASTCOPY
                        run_flush(td);  // (the slot's rows are all issued before it closes)
#endif
                        close_slot(td, cc);
                        ++to_publish[td];
                    }
                }
            }
#ifdef KVD_FASTCOPY
            for (uint32_t t = 0; t < 4; ++t) {
                run_flush(t);
            }
#endif
#ifdef KVD_COMPACT
#ifdef KVD_STATS
            const uint32_t kc1 = KVD_NOW();
            kb_copy += kc1 - kc0;
#endif
            noc_async_read_barrier();  // the rank pages
#ifdef KVD_STATS
            const uint32_t kb_mid = KVD_NOW();
            kb_rank += kb_mid - kc1;
#endif
            {
                uint32_t lp[B], li[B], m = 0;  // this chip's rows of the slot: compact page, row in the slot
                for (uint32_t i = 0; i < n; ++i) {
                    if (e_m[i] & me_bit) {
                        const uint32_t g = entry_row(e_w0[i]);
                        const auto* rp =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rank_l1 + e_pg[i] * rank_page_bytes);
                        const uint32_t w = (g % stripe) / 32;
                        const uint32_t rank = rp[w] + __builtin_popcount(rp[stripe / 32 + w] & ((1u << (g % 32)) - 1u));
                        lp[m] = run_bases[(g / stripe) % N] + rank;
                        li[m] = i;
                        ++m;
                    }
                }
#if defined(KVD_WSORT)
                // (SCRATCH) by DRAM bank, then page: back-to-back writes to one bank's open page
                for (uint32_t x = 1; x < m; ++x) {
                    const uint32_t pk = lp[x], ik = li[x];
                    const uint32_t key = (pk % NUM_DRAM_BANKS) * 0x01000000u + pk / NUM_DRAM_BANKS;
                    uint32_t y = x;
                    while (y > 0 && (lp[y - 1] % NUM_DRAM_BANKS) * 0x01000000u + lp[y - 1] / NUM_DRAM_BANKS > key) {
                        lp[y] = lp[y - 1];
                        li[y] = li[y - 1];
                        --y;
                    }
                    lp[y] = pk;
                    li[y] = ik;
                }
#endif
#ifdef KVD_STATS
                if (m) {
                    ++ks[0];
                    ks[1] += m;
                    uint32_t banks = 0, runs = 0;
                    for (uint32_t x = 0; x < m; ++x) {
                        banks |= 1u << (lp[x] % NUM_DRAM_BANKS);
                        runs += (x == 0 || lp[x] != lp[x - 1] + NUM_DRAM_BANKS) ? 1 : 0;  // same bank, next page
                    }
                    ks[2] += __builtin_popcount(banks);
                    ks[3] += runs;
                }
#endif
#ifdef KVD_WRATE
                {  // (SCRATCH) at most KVD_WRATE landing bytes per 1000 cycles on this RISC
                    w_bytes += m * row_bytes;
                    while (w_bytes * 1000ull > (uint64_t)(KVD_NOW_() - w_t0) * KVD_WRATE) {
                    }
                }
#endif
#ifdef KVD_COUNT_END
                landed += m;
#endif
#ifndef KVD_ABL_NOLAND
                for (uint32_t x = 0; x < m; ++x) {
#ifdef KVD_WPOSTED  // (SCRATCH) posted landing writes: no acks back over the NoC
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                        slot_l1 + rows_off + li[x] * row_bytes, output.get_noc_addr(lp[x]), row_bytes);
#else
#ifdef KVD_FASTCOPY
                    noc_async_write<NOC_MAX_BURST_SIZE>(
                        slot_l1 + rows_off + li[x] * row_bytes, output.get_noc_addr(lp[x]), row_bytes);
#else
                    noc_async_write(slot_l1 + rows_off + li[x] * row_bytes, output.get_noc_addr(lp[x]), row_bytes);
#endif
#endif
                }
#endif
            }
#endif
#ifdef KVD_STATS
            const uint32_t kc2 = KVD_NOW();
#endif
            noc_async_write_barrier();  // copies and gather writes landed: the slots may be published, this one freed
#ifdef KVD_STATS
            const uint32_t kc3 = KVD_NOW();
            kb_wbar += kc3 - kc2;
            kb_land += kc2 - kb_mid;
#endif
#ifdef KVD_WPOSTED
            noc_async_posted_writes_flushed();  // (the posted landing writes have left this slot)
#endif
            for (uint32_t td = 0; td < 4; ++td) {
                if (to_publish[td]) {
                    publish_signal(td, c + 1, to_publish[td]);
                }
            }
#ifdef KVD_SEQ
            seq_clear(
                slot_l1, rows_off, row_bytes, n);  // (after the write barrier: every copy out of the slot is done)
#endif
            ++processed[c];
            owe_credit(c);
            progress = true;
#ifdef KVD_STATS
            kb_post += KVD_NOW() - kc3;
            kb_slot += KVD_NOW() - kb0;
#endif
        }
        // this core's own rows (class 0): a few between forwarded slots, more when nothing landed
#ifdef KVD_STATS
        ++kb_iter;
        const uint32_t ko0 = KVD_NOW();
        const bool omoved = origin_step(progress ? KVD_OBUDGET_V : 32);
        if (omoved) {
            kb_orig += KVD_NOW() - ko0;
        }
        if (omoved && !progress) {
#else
        if (origin_step(progress ? KVD_OBUDGET_V : 32) && !progress) {
#endif
            idle = 0;
            continue;
        }
#ifdef KVD_COUNT_END
        {  // no END flushes the partial slots: a slot open longer than KVD_FLUSH_AGE cycles goes as it is
            const uint32_t now = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
            for (uint32_t td = 0; td < 4; ++td) {
                for (uint32_t c = 1; c < G; ++c) {
                    if (own(c - 1) && openn[td][c] != 0 && now - open_t[td][c] > KVD_FLUSH_AGE) {
#ifdef KVD_STATS
                        ++kpe[c];  // (count mode: the age flush, in the END column)
                        kpr[c] += openn[td][c];
                        kpt[c] = now;
#endif
                        close_slot(td, c);
                        publish_signal(td, c, 1);
                    }
                }
            }
        }
#endif
        if (progress) {
            idle = 0;
            continue;
        }
        if (++idle == idle_flush) {
            publish_partials(G);  // nothing arrived for a while: let the open slots go
        }
        bool all_end = true;
        for (uint32_t c = 0; c < G; ++c) {
            all_end = all_end && (end_in[c] || !own(c));
        }
#ifdef KVD_COUNT_END
        all_end = count_step();
#endif
        if (or_done) {
            KVD_T1(kt, 4);
        }
        if (all_end) {
            KVD_T1(kt, 5);
            bool all_pulled = true;
            for (uint32_t td = 0; td < 4 && all_pulled; ++td) {
                for (uint32_t c = 1; c < G; ++c) {
                    if (!own(c - 1)) {
                        continue;
                    }
                    if (openn[td][c] != 0 || pub[td][c] != cw[w_freed(td, c)]) {
                        all_pulled = false;
                        break;
                    }
                }
            }
            all_pulled = all_pulled && or_done && origin_pulled();
            if (all_pulled) {
                break;
            }
        }
    }
    KVD_T(kt, 6);
#ifdef KVD_COUNT_END
    noc_async_write_barrier();  // (every landed row is in DRAM before this worker reports done)
#endif
#ifdef KVD_WPOSTED
    noc_async_posted_writes_flushed();
#endif
    noc_async_atomic_barrier();  // every credit owed is in TX(f, l)'s word before it hears this worker is done
    noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + kTxWorkersDone * 4), 1);
    noc_async_atomic_barrier();
#ifdef KVD_STATS
    KVD_T(kt, 7);
    DPRINT("KVC {} {} {} {} {} {} {}\n", wpar, f, k, ks[0], ks[1], ks[2], ks[3]);
    DPRINT("KVX {} {} {} {}\n", wpar, kt[0], kt[9], kt[8]);
    DPRINT("KVO {} {} {} {} {} {} {} {}\n", wpar, f, k, kt[0], kt[2], kr[0], kr[1], kr[2]);
    DPRINT("KVG {} {} {} {} {} {} {}\n", wpar, kt[0], kq[0], kq[1], kq[2], kq[3], kq[4]);
    for (uint32_t c = 1; c < G; ++c) {
        if (kpe[c] + kpi[c] != 0) {
            DPRINT("KVF {} {} {} {} {} {} {} {} {}\n", wpar, f, k, c, kpe[c], kpi[c], kt[0], kpt[c], kpr[c]);
        }
    }
    DPRINT(
        "KVB {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        wpar,
        f,
        k,
        kt[0],
        kt[6],
        kb_slot,
        kb_orig,
        kb_iter,
        kb_copy,
        kb_rank,
        kb_wbar,
        kb_pre,
        kb_land,
        kb_post);
    DPRINT(
        "KVW {} {} {} {} {} {} {} {} {} {} {} {}\n",
        wpar,
        f,
        k,
        kt[0],
        kt[1],
        kt[2],
        kt[3],
        kt[4],
        kt[5],
        kt[6],
        kt[7],
        kt[8]);
    DPRINT(
        "KVE {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        wpar,
        f,
        k,
        kt[0],
        ke[0],
        ke[1],
        ke[2],
        ke[3],
        ke[4],
        ke[5],
        ke[6],
        ke[7],
        ke[8]);
    DPRINT(
        "KVL {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        wpar,
        f,
        k,
        kt[0],
        kl[0],
        kl[1],
        kl[2],
        kl[3],
        kl[4],
        kl[5],
        kl[6],
        kl[7],
        kl[8]);
    DPRINT(
        "KVN {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        wpar,
        f,
        k,
        kt[0],
        kn[0],
        kn[1],
        kn[2],
        kn[3],
        kn[4],
        kn[5],
        kn[6],
        kn[7],
        kn[8]);
#endif
}
