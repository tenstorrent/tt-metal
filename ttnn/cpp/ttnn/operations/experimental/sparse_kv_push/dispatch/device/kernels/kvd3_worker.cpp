// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch v3 worker W(f, l, k) (BRISC): takes the packets the neighbour in direction f sends this worker on
// link l (they move in f ^ 1) out of its per-class landing pools, and for each row:
//   - writes it to its owner-major page of `output` if this chip needs it (DRAM);
//   - copies it, with its onward entry, into the open staging slot of each out port (continue in f ^ 1; on a first leg
//     the turns into the other axis), class c + 1, in this core's L1.
// A landing slot is taken only if every copy fits its (port, class + 1) staging (the open slot plus the full ones the
// copies make, next to those still waiting for TX, at most `stage`); else that class is skipped this round, never
// waited on: classes are served independently, deepest first (tools/kvd3_model.py). After a slot: one write barrier,
// then the filled staging slots are published to their TX (pub word, class word) and the landing slot's credit is owed
// to TX(f, l), which forwards it to the neighbour. END(c) at a pool head: publish the class-c + 1 partial slots, then
// tell every TX of this link that this producer is done with class c + 1. Done once END(c) came for every class and TX
// has pulled every published slot; then TX(f, l) is told.

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/debug/dprint.h"
#include "api/debug/assert.h"
#include "kvd3_common.hpp"
#include "kvd3_origin.hpp"
#if defined(KVD_COMPACT) || defined(KVD3_PTRISC)
#include "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/common/kernels/sparse_push_constants.hpp"
#endif

#include <cstdint>

using namespace kvd;
using namespace kvd3;

namespace {
constexpr uint8_t kXRing[] = {KVD_XRING};
constexpr uint8_t kYRing[] = {KVD_YRING};
}  // namespace

#ifdef KVD_FUSED_PLAN
// the fused plan (kvd4): this kernel runs the chip's dispatch-only plan first (sparse_push_plan.cpp, PLAN_FUSED)
#include "ttnn/cpp/ttnn/operations/experimental/sparse_kv_push/plan/device/kernels/sparse_push_plan.cpp"
#endif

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
    const uint32_t t_ks = stats_clock();  // (KVD_STATS timeline: this kernel's start)
    uint32_t t_lastfwd = 0;
#ifdef KVD_FUSED_PLAN
    plan_prologue();
#endif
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
    constexpr uint32_t lanes3 = get_compile_time_arg_val(18);      // 1, or 2: producers split by index parity
    constexpr uint32_t wsplit =
        get_compile_time_arg_val(19);                        // 1, or 2: this core's BRISC and NCRISC split the classes
    constexpr uint32_t wpar = get_compile_time_arg_val(20);  // the class parity this RISC serves (wsplit 2)
    constexpr uint32_t sem_wgo = get_compile_time_arg_val(21);  // parity 0 releases parity 1 after the chip barrier
    constexpr auto output_args = TensorAccessorArgs<22>();
#ifdef KVD_COMPACT
    // compact landing: sparse_push_plan's rank table (page 0 the owners' run bases, page 1 + b block b's word ranks and
    // bitmap words); a row lands at run_base[owner] + its rank within its owner's run (sparse_push_plan plan_page)
    constexpr auto rank_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr uint32_t rank_page_bytes = KVD_RANK_PAGE_WORDS * 4;
    constexpr uint32_t words_per_block = stripe / 32;
#endif
#ifdef KVD3_PTRISC
    // the planner's tensors (PTRISC), after the rank table's accessor
    constexpr auto pt_rank_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
    constexpr auto pt_input_args = TensorAccessorArgs<pt_rank_args.next_compile_time_args_offset()>();
    constexpr auto pt_inbox_args = TensorAccessorArgs<pt_input_args.next_compile_time_args_offset()>();
    constexpr auto pt_table_args = TensorAccessorArgs<pt_inbox_args.next_compile_time_args_offset()>();
    constexpr auto pt_batch_args = TensorAccessorArgs<pt_table_args.next_compile_time_args_offset()>();
    (void)pt_batch_args;
#if KVD_REPLAY != 0
    constexpr auto pt_rec_args = TensorAccessorArgs<pt_batch_args.next_compile_time_args_offset()>();
#endif
#endif
    // classes this RISC serves (lands, routes, signals done for c + 1, owes credits for): c % wsplit == wpar; the
    // staging of class c + 1 is written only by the RISC serving c (one writer a slot)
#if defined(KVD_ABL_W_SPLIT_ROLE) && defined(KVD_ABL_W_ROLE_MIX)
    // (split roles, mixed) the pickup RISC (KVD_ABL_W_SPLIT_ROLE) serves class 0 and the odd classes, the other RISC
    // the even classes from 2 on and the own rows
    auto own = [](uint32_t c) {
        return wsplit == 1 || ((c == 0 || c % 2 == 1) ? wpar == KVD_ABL_W_SPLIT_ROLE : wpar != KVD_ABL_W_SPLIT_ROLE);
    };
#elif defined(KVD_ABL_W_SPLIT_ROLE)
    // (split roles) one RISC (KVD_ABL_W_SPLIT_ROLE: 0 BRISC, 1 NCRISC) serves every landed class, the other the own
    // rows and the setup
    auto own = [](uint32_t c) { return wsplit == 1 || wpar == KVD_ABL_W_SPLIT_ROLE; };
#elif defined(KVD_ABL_W_SWAP)
    // (the class parities swapped: NCRISC serves the even classes, the heavier ones, BRISC the odd)
    auto own = [](uint32_t c) { return wsplit == 1 || (c % 2) != wpar; };
#else
    auto own = [](uint32_t c) { return wsplit == 1 || (c % 2) == wpar; };
#endif
    constexpr uint32_t sbytes = slot_bytes(B, row_bytes);
    constexpr uint32_t rows_off = slot_rows_offset(B);

    const uint32_t output_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t go_addr = get_common_arg_val<uint32_t>(9);
    const uint32_t barrier_addr = get_common_arg_val<uint32_t>(10);

    uint32_t a = 0;
    const uint32_t present = get_arg_val<uint32_t>(a++);
    const uint32_t bar_x = get_arg_val<uint32_t>(a++);
    const uint32_t bar_y = get_arg_val<uint32_t>(a++);
    const uint32_t ctrl = get_write_ptr(cb_ctrl);
    auto* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctrl);
    auto* wgo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_wgo));
    if (wpar == 0) {  // one barrier member a core
#ifdef KVD_ABL_ZERO_LOOP
        for (uint32_t i = 0; i < kCtrlWords; ++i) {
            cw[i] = 0;
        }
#else
        zero_ctrl(ctrl);
#endif
#ifdef KVD_SEQ
        {  // no stale stamp in the landing pool (before the barrier: nothing lands before every chip passed it)
            const uint32_t pb = align64(get_write_ptr(cb_pool));
            for (uint32_t c = 0; c < G; ++c) {
                for (uint32_t s = 0; s < pool_depth(c, pool); ++s) {
                    seq_clear(pb + pool_offset(c, s, pool, sbytes), rows_off, row_bytes, B);
                }
            }
        }
#endif
#ifdef KVD3_PT_FH
        if (present) {  // (before the barrier: no source writes an inbound ring before every core passed it)
            const uint32_t ob = align64(get_write_ptr(KVD3_CB_WPLAN)) + KVD3_ORIGIN_OFF;
            for (uint32_t i = 0; i < P * kInN; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + or_in_off(0))[i * 4] = 0;
            }
            for (uint32_t i = 0; i < P; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob + or_cons_off(P))[i] = 0;
            }
        }
#endif
        noc_semaphore_inc(get_noc_addr(bar_x, bar_y, barrier_addr), 1);
        noc_async_atomic_barrier();
#ifdef KVD3_PTRISC
        if (get_arg_val<uint32_t>(25) == 0) {  // planner 0 (this core): every core is in: release them all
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
#endif
        auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
        noc_semaphore_wait_min(go, 1);
        noc_semaphore_set(go, 0);
#ifdef KVD3_WTRISC
        if (present) {  // the TRISCs' release: no plan of an earlier call may read as this call's
            const uint32_t pl0 = align64(get_write_ptr(KVD3_CB_WPLAN));
            for (uint32_t i = 0; i < KVD3_WPLAN_SLOTS; ++i) {
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl0 + i * plan_slot_bytes(B))[0] = 0;
            }
#ifdef KVD3_PTRISC
            {  // the origin params and rings (kvd3_origin.hpp): not ready, empty
                auto* ob = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl0 + KVD3_ORIGIN_OFF);
                ob[kOpReady] = 0;
                for (uint32_t r = 0; r < kOrRings; ++r) {
                    for (uint32_t w = 0; w < kOrRingHdr / 4; ++w) {
                        ob[(kOrParamsBytes + r * kOrRingBytes) / 4 + w] = 0;
                    }
                }
            }
#endif
            cb_reserve_back(KVD3_CB_WPLAN, 1);
            cb_push_back(KVD3_CB_WPLAN, 1);
        }
#endif
        if (wsplit == 2) {
            *wgo = 1;
        }
    } else {
        while (*wgo == 0) {
        }
    }
    if (!present) {
        return;
    }
    const uint32_t f = get_arg_val<uint32_t>(a++);
    const uint32_t l = get_arg_val<uint32_t>(a++);
    const uint32_t k = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t pidx = get_arg_val<uint32_t>(a++);
    const uint32_t lane3 = lanes3 == 2 ? (pidx & 1) : 0;     // this worker's producer index on the TX cores
    const uint32_t tx_present = get_arg_val<uint32_t>(a++);  // bit td: TX(td, l) exists
    uint32_t tx_x[4], tx_y[4];
    for (uint32_t td = 0; td < 4; ++td) {
        tx_x[td] = get_arg_val<uint32_t>(a++);
        tx_y[td] = get_arg_val<uint32_t>(a++);
    }
    uint32_t rd_x[4], rd_y[4];  // this worker's lane reader of TX(td, l): the TX core (lane 0) or its helper (lane 1)
    for (uint32_t td = 0; td < 4; ++td) {
        rd_x[td] = get_arg_val<uint32_t>(a++);
        rd_y[td] = get_arg_val<uint32_t>(a++);
    }
    (void)l;

    const auto output = TensorAccessor(output_args, output_addr, row_bytes);
    const uint32_t stage_base = align64(get_write_ptr(cb_stage));
    const uint32_t pool_base = align64(get_write_ptr(cb_pool));
#ifdef KVD3_WTRISC
    // (the plan CB's base: its write pointer moved one page with the release, which BRISC pushed)
    const uint32_t plan_base = align64(get_write_ptr(KVD3_CB_WPLAN)) - (wpar == 0 ? 64 : 0);
#endif
    const Routing<R, C, WX, WY> rt{kXRing, kYRing};
    const uint32_t my_r = me / C, my_c = me % C;
    const uint32_t mv = f ^ 1;  // the packets here move in f ^ 1
    const bool mv_x = mv < 2;
    const uint32_t me_bit = 1u << me;
#ifdef KVD3_WTRISC
    (void)rt;  // (the TRISCs route)
    (void)mv_x;
    (void)my_r;
    (void)my_c;
    (void)me_bit;
#endif
#ifdef KVD_COMPACT
    const auto rank_table = TensorAccessor(rank_args, get_common_arg_val<uint32_t>(13), rank_page_bytes);
    // this RISC's region of the rank CB: the run bases, then one rank page a row of a landing slot
    const uint32_t rank_l1 = align64(get_write_ptr(KVD_CB_RANK)) + wpar * (1 + (B > 8 ? B : 8)) * rank_page_bytes;
    noc_async_read(rank_table.get_noc_addr(0), rank_l1, rank_page_bytes);
    noc_async_read_barrier();
    const volatile tt_l1_ptr uint32_t* run_bases = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rank_l1);
#endif

    uint32_t processed[G], pub[4][G], openn[4][G];
    bool end_in[G];
    for (uint32_t c = 0; c < G; ++c) {
        processed[c] = 0;
        end_in[c] = false;
        for (uint32_t td = 0; td < 4; ++td) {
            pub[td][c] = 0;
            openn[td][c] = 0;
        }
    }
    auto open_slot = [&](uint32_t td, uint32_t c) {
        return stage_base + stage_offset(td, c, pub[td][c] % stage_depth(c, stage), G, stage, sbytes);
    };
    auto publish_signal = [&](uint32_t td, uint32_t c, uint32_t n) {
        noc_semaphore_inc(get_noc_addr(rd_x[td], rd_y[td], ctrl + tx_pub(pidx, c) * 4), n);
        noc_semaphore_inc(get_noc_addr(rd_x[td], rd_y[td], ctrl + tx_cls_pub(lane3, c) * 4), n);
        noc_semaphore_inc(get_noc_addr(rd_x[td], rd_y[td], ctrl + tx_pub_total(lane3) * 4), n);
    };
    // close the open slot of (td, c) (its rows and entries must already be visible)
    auto close_slot = [&](uint32_t td, uint32_t c) {
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(open_slot(td, c));
#ifdef KVD_LAT
        h[credit_area_offset(B) / 4] = stats_clock();
#endif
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
                    close_slot(td, c);
                    publish_signal(td, c, 1);
                    any = true;
                }
            }
        }
        return any;
    };
    auto owe_credit = [&](uint32_t c) {
        noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + tx_owed(k, c) * 4), 1);
#ifdef KVD_ABL_PIGGY
        noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + tx_owed_k(k) * 4), 1);
#endif
        noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + kTxOwedTotal * 4), 1);
    };

#ifdef KVD3_LEAF
    // leaf rows (kvd3_common.hpp KVD3=LEAF): this RISC's leaf slots of each out port, pseudo-class lc
    static_assert(G + kLeafWs <= kMaxClasses && lanes3 == 1);
    constexpr uint32_t lbytes = leaf_slot_bytes(row_bytes);
    const uint32_t lc = G + wpar;
    uint32_t lpub[4] = {0, 0, 0, 0}, lopen[4] = {0, 0, 0, 0};
    bool lread = false;  // (an own row's read into a leaf slot may be in flight)
    auto leaf_slot = [&](uint32_t td) {
        return stage_base + leaf_slot_off(td, wpar, lpub[td] % kLeafStage, G, stage, sbytes, row_bytes);
    };
    auto leaf_close = [&](uint32_t td) {  // (its rows must be in before it is published)
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(leaf_slot(td));
        h[kHdrEntries] = lopen[td];
        h[kHdrClass] = lc;
        h[kHdrEnd] = 0;
        lopen[td] = 0;
        ++lpub[td];
    };
    // the leaf slots holding at least `min` rows: closed and published now
    auto leaf_partials = [&](uint32_t min) {
        bool any = false;
        for (uint32_t td = 0; td < 4; ++td) {
            if (lopen[td] != 0 && lopen[td] >= min) {
                if (!any) {
                    if (lread) {
                        noc_async_read_barrier();
                        lread = false;
                    }
                    noc_async_write_barrier();
                }
                leaf_close(td);
                publish_signal(td, lc, 1);
                any = true;
            }
        }
        return any;
    };
    auto leaf_fits = [&](uint32_t td, uint32_t n) {  // (n more rows fit this RISC's leaf slots of td)
        const uint32_t total = lopen[td] + n;
        return lpub[td] - cw[w_freed(td, lc)] + total / kLeafB + (total % kLeafB ? 1 : 0) <= kLeafStage;
    };
    (void)lbytes;
#endif
    // a row's onward copies: up to 3 (out port, hops)
    struct Out {
        uint32_t td, hops;
    };
#ifdef KVD_ABL_W_AGE
    // a partial slot older than KVD_ABL_W_AGE cycles leaves without waiting for B rows or END (thin deep classes)
    uint32_t opened[4][G];
    auto wall = []() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    auto age_out = [&]() {  // (every open slot's rows are visible: each processed slot ends with a barrier)
        const uint32_t now = wall();
        for (uint32_t td = 0; td < 4; ++td) {
            for (uint32_t c = 1; c < G; ++c) {
                if (own(c - 1) && openn[td][c] != 0 && now - opened[td][c] > KVD_ABL_W_AGE) {
                    close_slot(td, c);
                    publish_signal(td, c, 1);
                }
            }
        }
    };
#endif
#ifdef KVD3_PTRISC
    // ---- origin (KVD3=PTRISC=1, kvd3_origin.hpp): this core is planner pi; its TRISCs route, BRISC and NCRISC place
    constexpr uint32_t kQ = 4 * kMaxLinks;
    constexpr uint32_t pstage = KVD3_PT_PSTAGE;
    const uint32_t pi = get_arg_val<uint32_t>(25);
    const uint32_t pports = get_arg_val<uint32_t>(26);  // bit q = d * L + l: TX(d, l) exists
    uint32_t prd_x[kQ], prd_y[kQ];                      // this planner's lane reader of each port
    for (uint32_t q = 0; q < kQ; ++q) {
        prd_x[q] = get_arg_val<uint32_t>(27 + 2 * q);
        prd_y[q] = get_arg_val<uint32_t>(28 + 2 * q);
    }
    const uint32_t plane3 = lanes3 == 2 ? (pi & 1) : 0;
    const uint32_t or_base = plan_base + KVD3_ORIGIN_OFF;
    auto* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base);
    const auto input = TensorAccessor(pt_input_args, get_common_arg_val<uint32_t>(0), row_bytes);
    uint32_t pubq[kQ], openq[kQ];
    for (uint32_t q = 0; q < kQ; ++q) {
        pubq[q] = openq[q] = 0;
    }
#ifdef KVD_ABL_ODEFER
    uint32_t dh[kQ], dt[kQ];  // deferred rows of each port (head, tail)
    for (uint32_t q = 0; q < kQ; ++q) {
        dh[q] = dt[q] = 0;
    }
#endif
    auto qslot = [&](uint32_t q) { return stage_base + planner_slot_off(pi, q, pubq[q] % pstage, pstage, sbytes); };
    auto opublish = [&](uint32_t q) {  // close q's open slot and publish it (its reads must have landed)
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qslot(q));
#ifdef KVD_LAT
        h[credit_area_offset(B) / 4] = stats_clock();
#endif
        h[kHdrEntries] = openq[q];
        h[kHdrClass] = 0;
        h[kHdrEnd] = 0;
        openq[q] = 0;
        ++pubq[q];
        noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_pub(pi, 0) * 4), 1);
        noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_cls_pub(plane3, 0) * 4), 1);
        noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_pub_total(plane3) * 4), 1);
    };
    // local copies (BRISC): kCopyBatch rows through the row CB, DRAM -> L1 -> DRAM over the NoC
    constexpr uint32_t kCopyBatch = 8;
    const uint32_t prow_l1 = align64(get_write_ptr(KVD3_PT_CB_ROW));
    uint32_t copy_rows[kCopyBatch];
    uint32_t copies = 0;
    uint32_t slot_base = 0, me_o = 0;
    auto flush_copies = [&]() {
        for (uint32_t i = 0; i < copies; ++i) {
            noc_async_read(input.get_noc_addr(slot_base + copy_rows[i]), prow_l1 + i * row_bytes, row_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < copies; ++i) {
            noc_async_write(
                prow_l1 + i * row_bytes, output.get_noc_addr(me_o * owner_slot_rows + copy_rows[i]), row_bytes);
        }
        noc_async_writes_flushed();  // (the buffers are reused next)
        copies = 0;
    };
    bool or_ready = false, or_done = false;
    uint32_t cons[3] = {0, 0, 0};
#if defined(KVD3_LEAF) && KVD3_LEAF == 1
    // an own row's first-hop leaf (kOrKindLeaf, port q: direction q / L) into this RISC's leaf slot; false: no room
    auto place_leaf = [&](uint32_t q, uint32_t page, uint32_t local) {
        const uint32_t td = q / KVD3_PT_L;
        if (!leaf_fits(td, 1)) {
            return false;
        }
        const uint32_t dst = leaf_slot(td);
        const uint32_t j = lopen[td];
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes)[2 * j] = page;
        noc_async_read(
            input.get_noc_addr(slot_base + local), dst + slot_rows_offset(kLeafB) + j * row_bytes, row_bytes);
        lread = true;
        if (++lopen[td] == kLeafB) {
            noc_async_read_barrier();
            lread = false;
            leaf_close(td);
            publish_signal(td, lc, 1);
        }
        return true;
    };
#endif
#if KVD_REPLAY != 0
    // record / replay of this RISC's stream (kvd3_origin.hpp): recorder 2 pi + wpar
    constexpr uint32_t kRecPage = 4096, kRecEntriesPage = kRecPage / 16, kRecBatch = 64;
    constexpr uint32_t kRecLandingPT = owner_slot_rows;
    const auto rec = TensorAccessor(pt_rec_args, get_common_arg_val<uint32_t>(14), kRecPage);
    const uint32_t rec_l1 = align64(get_write_ptr(KVD_CB_REC));
    const uint32_t rbatch = rec_l1 + kRecPage + wpar * kRecBatch * 16;  // this RISC's batch of entries
    const uint32_t rr = 2 * pi + wpar;
    constexpr uint32_t rcap =
        (2 * ((5 * KVD3_PT_OWNER_BLOCKS * stripe + 2 * P - 1) / (2 * P)) + 64 + 3) & ~3u;  // (rec_cap(2 P))
    const uint32_t rbase = kRecEntriesPage + 2 * rr * rcap;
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
    uint32_t rec_n = 0, rec_inb = 0;
    bool rec_over = false;
    auto rec_entry = [&](const volatile tt_l1_ptr uint32_t* e) {  // (a consumed ring entry)
        if (rec_n >= rcap) {
            rec_over = true;
            return;
        }
        auto* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbatch + rec_inb * 16);
        b[0] = e[0];
        b[1] = e[1];
        b[2] = e[2];
        b[3] = e[3];
        ++rec_n;
        if (++rec_inb == kRecBatch) {
            rec_xfer(true, rbase + rec_n - rec_inb, rbatch, rec_inb);
            noc_async_write_barrier();  // (the batch is reused)
            rec_inb = 0;
        }
    };
#else
    auto rec_entry = [](const volatile tt_l1_ptr uint32_t*) {};
#endif
#if KVD_REPLAY == 2
    bool rp_on = false;
    uint32_t rp_i = 0, rp_n = 0, rp_lo = 0, rp_hi = 0;
#endif
    uint32_t cy_or = 0, n_or = 0, n_hol = 0, t_ordone = 0, t_or1 = 0, t_pro = 0;  // (KVD_STATS)
    uint32_t cy_rdbar = 0,
             n_empty = 0;  // (KVD_STATS: read-barrier wait at full own-row slots; rounds with the rings empty)
    const uint32_t t_or0 = stats_clock();
#ifdef KVD_ABL_OR_TRID
    // own-row slots without a read barrier each (KVD_ABL=OR_TRID): port q's row reads carry NoC transaction id 1 + q;
    // a full slot waits (pend) until that id's reads have landed, then is published, while the RISC fills on
    static_assert(kQ < 15, "transaction ids 1..kQ");
    uint32_t fq[kQ], pend[kQ];  // slots filled (closed) a port, and of those not yet published
    for (uint32_t q = 0; q < kQ; ++q) {
        fq[q] = pend[q] = 0;
    }
    auto tslot = [&](uint32_t q) { return stage_base + planner_slot_off(pi, q, fq[q] % pstage, pstage, sbytes); };
    auto pub_incs = [&](uint32_t q, uint32_t n) {
        noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_pub(pi, 0) * 4), n);
        noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_cls_pub(plane3, 0) * 4), n);
        noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_pub_total(plane3) * 4), n);
    };
    auto publish_landed = [&](bool all) {  // the pending slots whose reads have landed (all: after a full barrier)
        for (uint32_t q = 0; q < kQ; ++q) {
            if (pend[q] != 0 && (all || ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + q))) {
                pub_incs(q, pend[q]);
                pubq[q] += pend[q];
                pend[q] = 0;
            }
        }
    };
    auto close_t = [&](uint32_t q) {  // the open slot of q: header, closed, pending
        auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tslot(q));
#ifdef KVD_LAT
        h[credit_area_offset(B) / 4] = stats_clock();
#endif
        h[kHdrEntries] = openq[q];
        h[kHdrClass] = 0;
        h[kHdrEnd] = 0;
        openq[q] = 0;
        ++fq[q];
        ++pend[q];
    };
    auto place_t = [&](uint32_t q, uint32_t w0, uint32_t m, uint32_t local) -> bool {
        if (openq[q] == 0 && fq[q] - cw[p_freed_of(pi, q)] >= pstage) {
            ++n_hol;
            return false;  // (head of line: this port's slots wait for TX)
        }
        ++n_or;
        const uint32_t dst = tslot(q);
        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
        de[2 * openq[q]] = w0;
        de[2 * openq[q] + 1] = m;
#ifndef KVD_ABL_SYNTH_NOREAD
        noc_async_read_set_trid(1 + q);
        noc_async_read(input.get_noc_addr(slot_base + local), dst + rows_off + openq[q] * row_bytes, row_bytes);
        noc_async_read_set_trid(0);
#endif
        if (++openq[q] == B) {
            close_t(q);
        }
        return true;
    };
#endif
#ifdef KVD3_PT_FH
    // first-hop dealing (kvd3_origin.hpp): this core places port q_me's rows only (the RISC of its parity, the
    // placer); this RISC's other rows go to their port's core (k by row)
    const uint32_t q_me = get_arg_val<uint32_t>(43);
    const bool placer = q_me % 2 == wpar;
    auto owner_arg = [&](uint32_t q, uint32_t k, uint32_t w) {
        return get_arg_val<uint32_t>(44 + (q * K + k) * 3 + w);
    };
    uint32_t sent[P], in_cons[P], cred[P];
    for (uint32_t i = 0; i < P; ++i) {
        sent[i] = in_cons[i] = cred[i] = 0;
    }
    auto* cons_out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base + or_cons_off(P));
    uint32_t fin_from = 0, fin_sent = 0;  // (fin_sent: targets this RISC has closed, by planner index)
    bool out_fin = false, place_done = false;
    // a row for port q_me into its class-0 staging; false: no free slot (head of line)
    auto place_own = [&](uint32_t w0, uint32_t m, uint32_t local) {
        const uint32_t q = q_me;
        if (openq[q] == 0 && pubq[q] - cw[p_freed_of(pi, q)] >= pstage) {
            ++n_hol;
            return false;
        }
        ++n_or;
        const uint32_t dst = qslot(q);
        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
        de[2 * openq[q]] = w0;
        de[2 * openq[q] + 1] = m;
        noc_async_read(input.get_noc_addr(slot_base + local), dst + rows_off + openq[q] * row_bytes, row_bytes);
        if (++openq[q] == B) {
            noc_async_read_barrier();
            opublish(q);
        }
        return true;
    };
    // an entry (or FIN) into target planner dpi's inbound ring for this core; false: no credit
    auto send_to = [&](uint32_t dpi, uint32_t dx, uint32_t dy, uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
        if (sent[dpi] - cons_out[dpi] >= kInN) {
            return false;
        }
        const uint32_t slot = (sent[dpi] % kInN) * 16;
        auto* mo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base + or_out_off(P, dpi) + slot);
        mo[0] = (((sent[dpi] + 1) & 0xFFFF) << 16) | e0;
        mo[1] = e1;
        mo[2] = e2;
        mo[3] = e3;
        noc_async_write(or_base + or_out_off(P, dpi) + slot, get_noc_addr(dx, dy, or_base + or_in_off(pi) + slot), 16);
        ++sent[dpi];
        return true;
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
        }
        bool moved = false, all_fin = true;
        const uint32_t to = stats_clock();
#ifdef KVD_ABL_OR_TRID
        publish_landed(false);
#endif
#ifdef KVD_ABL_ODEFER
        // the deferred rows first, a port at a time while it has a free slot
        for (uint32_t q = 0; q < kQ; ++q) {
            while (dh[q] != dt[q] && (openq[q] != 0 || pubq[q] - cw[p_freed_of(pi, q)] < pstage)) {
                const auto* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    or_base + or_def_off(P, wpar, q) + (dh[q] % kDefN) * 16);
                const uint32_t dst = qslot(q);
                auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                de[2 * openq[q]] = e[1];
                de[2 * openq[q] + 1] = e[2];
                noc_async_read(input.get_noc_addr(slot_base + e[3]), dst + rows_off + openq[q] * row_bytes, row_bytes);
                ++dh[q];
                ++n_or;
                if (++openq[q] == B) {
                    noc_async_read_barrier();
                    opublish(q);
                }
                moved = true;
            }
        }
#endif
#if KVD_REPLAY == 2
        if (!rp_on && op[kOpReplay] != 0) {
            rp_on = true;
            rp_n = op[wpar == 0 ? kOpRepN0 : kOpRepN1];
        }
        if (rp_on) {  // the recorded stream instead of the rings (the TRISCs route nothing)
            while (budget != 0 && rp_i != rp_n) {
                if (rp_i == rp_hi) {
                    const uint32_t nb = rp_n - rp_i < kRecBatch ? rp_n - rp_i : kRecBatch;
                    rec_xfer(false, rbase + rp_i, rbatch, nb);
                    noc_async_read_barrier();
                    rp_lo = rp_i;
                    rp_hi = rp_i + nb;
                }
                const auto* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbatch + (rp_i - rp_lo) * 16);
                const uint32_t e0 = e[0];
                if (e0 & kOrKindCopy) {
                    copy_rows[copies++] = e[3];
                    if (copies == kCopyBatch) {
                        flush_copies();
                    }
#if defined(KVD3_LEAF) && KVD3_LEAF == 1
                } else if (e0 & kOrKindLeaf) {
                    if (!place_leaf(e0 & 0xFF, e[1], e[3])) {
                        ++n_hol;
                        break;
                    }
#endif
                } else {
                    const uint32_t q = e0 & 0xFF;
#ifdef KVD_ABL_OR_TRID
                    if (!place_t(q, e[1], e[2], e[3])) {
                        break;
                    }
                    if (false) {
#else
                    if (openq[q] == 0 && pubq[q] - cw[p_freed_of(pi, q)] >= pstage) {
                        ++n_hol;
                        break;
                    }
                    {
#endif
                        ++n_or;
                        const uint32_t dst = qslot(q);
                        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                        de[2 * openq[q]] = e[1];
                        de[2 * openq[q] + 1] = e[2];
                        noc_async_read(
                            input.get_noc_addr(slot_base + e[3]), dst + rows_off + openq[q] * row_bytes, row_bytes);
                        if (++openq[q] == B) {
                            const uint32_t tb = stats_clock();
                            noc_async_read_barrier();
                            cy_rdbar += stats_clock() - tb;
                            opublish(q);
                        }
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
                if (e0 & kOrKindCopy) {
                    copy_rows[copies++] = e[3];
                    if (copies == kCopyBatch) {
                        flush_copies();
                    }
#if defined(KVD3_LEAF) && KVD3_LEAF == 1
                } else if (e0 & kOrKindLeaf) {
                    if (!place_leaf(e0 & 0xFF, e[1], e[3])) {
                        ++n_hol;
                        break;
                    }
#endif
                } else {
                    const uint32_t q = e0 & 0xFF;
#ifdef KVD3_PT_FH
                    {
                        const uint32_t k = entry_row(e[1]) % K;
                        const uint32_t dpi = owner_arg(q, k, 2);
                        if (dpi == pi ? !place_own(e[1], e[2], e[3])
                                      : !send_to(dpi, owner_arg(q, k, 0), owner_arg(q, k, 1), q, e[1], e[2], e[3])) {
                            ++n_hol;
                            break;  // (head of line: the port's slots or the target's ring are full)
                        }
                        rec_entry(e);
                        ++cons[t];
                        --budget;
                        moved = true;
                        continue;
                    }
#endif
#ifdef KVD_ABL_ODEFER
                    if (dh[q] != dt[q] || (openq[q] == 0 && pubq[q] - cw[p_freed_of(pi, q)] >= pstage)) {
                        if (dt[q] - dh[q] >= kDefN) {
                            ++n_hol;
                            break;  // (this port's list is full too)
                        }
                        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            or_base + or_def_off(P, wpar, q) + (dt[q] % kDefN) * 16);
                        de[1] = e[1];
                        de[2] = e[2];
                        de[3] = e[3];
                        ++dt[q];
                        rec_entry(e);
                        ++cons[t];
                        --budget;
                        moved = true;
                        continue;
                    }
#endif
#ifdef KVD_ABL_OR_TRID
                    if (!place_t(q, e[1], e[2], e[3])) {
                        break;
                    }
                    if (false) {
#else
                    if (openq[q] == 0 && pubq[q] - cw[p_freed_of(pi, q)] >= pstage) {
                        ++n_hol;
                        break;  // (head of line: this port's slots wait for TX)
                    }
                    if (n_or++ == 0) {
                        t_or1 = stats_clock() - t_or0;
                    }
                    {
#endif
                        const uint32_t dst = qslot(q);
                        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                        de[2 * openq[q]] = e[1];
                        de[2 * openq[q] + 1] = e[2];
#ifndef KVD_ABL_SYNTH_NOREAD  // (test only: own rows' bytes not read from DRAM, the slot's stale bytes go)
                        noc_async_read(
                            input.get_noc_addr(slot_base + e[3]), dst + rows_off + openq[q] * row_bytes, row_bytes);
#endif
                        if (++openq[q] == B) {
                            const uint32_t tb = stats_clock();
                            noc_async_read_barrier();
                            cy_rdbar += stats_clock() - tb;
                            opublish(q);
                        }
                    }
                }
                rec_entry(e);
                ++cons[t];
                --budget;
                moved = true;
            }
            rh[kOrConsumed] = cons[t];
            n_empty += !fin && cons[t] == prod;
            all_fin = all_fin && fin && cons[t] == prod;
        }
#ifdef KVD_ABL_ODEFER
        for (uint32_t q = 0; q < kQ; ++q) {
            all_fin = all_fin && dh[q] == dt[q];
        }
#endif
#ifdef KVD3_PT_FH
        if (placer) {  // the other cores' rows for q_me
            for (uint32_t s = 0; s < P; ++s) {
                if (s == pi) {
                    continue;
                }
                const uint32_t ib = or_base + or_in_off(s);
                while (budget != 0) {
                    auto* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib + (in_cons[s] % kInN) * 16);
                    const uint32_t e0 = e[0];
                    if ((e0 >> 16) != ((in_cons[s] + 1) & 0xFFFF)) {
                        break;
                    }
                    asm volatile("fence" ::: "memory");
                    if (e0 & kOrKindFin) {
                        ++fin_from;
                    } else if (!place_own(e[1], e[2], e[3])) {
                        break;
                    }
                    ++in_cons[s];
                    ++cred[s];
                    --budget;
                    moved = true;
                }
                if (cred[s] != 0) {
                    noc_semaphore_inc(
                        get_noc_addr(
                            get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * s),
                            get_common_arg_val<uint32_t>(KVD_XY_COMMON_BASE + 2 * s + 1),
                            or_base + or_cons_off(P) + pi * 4),
                        cred[s]);
                    cred[s] = 0;
                }
            }
        }
        if (all_fin && !out_fin) {  // this RISC's routed rows are all handed out: close every target's stream
            flush_copies();
            out_fin = true;
            for (uint32_t q = 0; q < kQ; ++q) {
                if (!(pports >> q & 1) || q % 2 != wpar) {
                    continue;
                }
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t dpi = owner_arg(q, k, 2);
                    if (dpi == pi || (fin_sent >> dpi & 1)) {
                        continue;
                    }
                    if (send_to(dpi, owner_arg(q, k, 0), owner_arg(q, k, 1), kOrKindFin, 0, 0, 0)) {
                        fin_sent |= 1u << dpi;
                    } else {
                        out_fin = false;  // (no credit yet: again next round)
                    }
                }
            }
        }
        if (placer && out_fin && !place_done && fin_from == P - 1) {
            bool drained = true;  // (every stream ends with its FIN: all counted means all placed)
            if (drained) {
                noc_async_read_barrier();
                if (openq[q_me] != 0) {
                    opublish(q_me);
                }
                place_done = true;
            }
        }
        all_fin = out_fin && (!placer || place_done);
#endif
        if (all_fin) {  // every row of this RISC's ports placed: the partial slots, then done(0) to those ports
            flush_copies();
            noc_async_read_barrier();
#ifdef KVD_ABL_OR_TRID
            for (uint32_t q = 0; q < kQ; ++q) {
                if ((pports >> q & 1) && or_risc(q, pi) == wpar && openq[q] != 0) {
                    close_t(q);
                }
            }
            publish_landed(true);
#else
            for (uint32_t q = 0; q < kQ; ++q) {
                if ((pports >> q & 1) && or_risc(q, pi) == wpar && openq[q] != 0) {
                    opublish(q);
                }
            }
#endif
            noc_async_atomic_barrier();  // every publish is in before done(0)
            for (uint32_t q = 0; q < kQ; ++q) {
                if ((pports >> q & 1) && or_risc(q, pi) == wpar) {
                    noc_semaphore_inc(get_noc_addr(prd_x[q], prd_y[q], ctrl + tx_done(plane3, 0) * 4), 1);
                }
            }
            noc_async_atomic_barrier();
#if KVD_REPLAY == 1
            {  // the rest of the stream, its count, and (core 0's BRISC) the header
                if (rec_inb != 0) {
                    rec_xfer(true, rbase + rec_n - rec_inb, rbatch, rec_inb);
                    noc_async_write_barrier();
                }
                auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rbatch);
                for (uint32_t w = 0; w < 16; ++w) {
                    h[w] = 0;
                }
                h[0] = rec_over ? ~0u : rec_n;
                noc_async_write(rbatch, rec.get_noc_addr(0) + 64 * (1 + rr), 64);
                noc_async_write_barrier();
                if (pi == 0 && wpar == 0) {
                    h[0] = 2 * P;
                    h[1] = KVD3_PT_L;
                    h[2] = pports;
                    h[3] = kRecMagicPT;
                    h[4] = kRecLandingPT;
                    h[5] = get_common_arg_val<uint32_t>(15);
                    noc_async_write(rbatch, rec.get_noc_addr(0), 64);
                    noc_async_write_barrier();
                }
            }
#endif
            or_done = true;
            t_ordone = stats_clock() - t_or0;
            moved = true;
        }
        cy_or += stats_clock() - to;
        return moved;
    };
    auto origin_pulled = [&]() {  // every published class-0 slot of this RISC's ports pulled by TX
        for (uint32_t q = 0; q < kQ; ++q) {
            if ((pports >> q & 1) && or_risc(q, pi) == wpar && cw[p_freed_of(pi, q)] != pubq[q]) {
                return false;
            }
        }
        return true;
    };
    // BRISC, before forwarding: the planner's start (kvd3_planner.cpp), for the 3 walkers of this core. Core 0 (planner
    // 0) copies this chip's own slice into the inbox and waits for the other chips' (the slice exchange), then releases
    // every planner core; each reads the slices' headers and summaries, deals the units over 3 P walkers, reads its
    // walkers' lines, and hands the TRISCs the params.
    auto origin_prologue = [&]() {
#ifdef KVD_ABL_RT_ONE
        constexpr uint32_t P3 = P;  // (one walker a core: TRISC 2)
        auto walker_of = [&](uint32_t t) { return t == 2 ? pi : 0xFFFFFFFFu; };
#else
        constexpr uint32_t P3 = 3 * P;
        auto walker_of = [&](uint32_t t) { return 3 * pi + t; };
#endif
        constexpr uint32_t inbox_slot_bytes = KVD3_PT_INBOX_SLOT;
        constexpr uint32_t owner_blocks_max = KVD3_PT_OWNER_BLOCKS;
        constexpr uint32_t wpb = stripe / 32;
        constexpr uint32_t bitmap_off = ::sparse_push::plan_table::kBitmapOff;
        constexpr uint32_t kSW = ::sparse_push::plan_table::kSummaryWords;
        const auto inbox = TensorAccessor(pt_inbox_args, get_common_arg_val<uint32_t>(2), inbox_slot_bytes);
        const uint32_t num_layers = get_common_arg_val<uint32_t>(5);
        const uint32_t layer_idx = get_common_arg_val<uint32_t>(6);
        uint32_t slot = get_common_arg_val<uint32_t>(7);
        bool bad_user = false;
#if KVD3_PT_HAS_BATCH
        {
            const auto batch = TensorAccessor(pt_batch_args, get_common_arg_val<uint32_t>(4));
            noc_async_read(batch.get_noc_addr(0), prow_l1, sizeof(uint32_t));
            noc_async_read_barrier();
            const uint32_t user = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prow_l1);
            bad_user = user >= KVD3_PT_NUM_SLOTS / num_layers;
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
#if !KVD_SKIP_XCHG
            const auto table = TensorAccessor(pt_table_args, get_common_arg_val<uint32_t>(12), inbox_slot_bytes);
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
            const uint32_t inbox_sem_addr = get_common_arg_val<uint32_t>(11);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(inbox_sem_addr), N - 1);
            noc_semaphore_inc(get_noc_addr(inbox_sem_addr), 0u - (N - 1));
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

        // the slices' headers and nonzero-word summaries
        const uint32_t hdr_l1 = inbox_l0;
        const uint32_t sum_l1 = align64(ctrl + 1024);  // (control words 256..: no remote writes on a worker core)
        const uint32_t wm_l1 = sum_l1 + N * kSW * 4;
        constexpr uint32_t kMaxMaskWords = 512;
        static_assert(1024 + 63 + 32 * kSW * 4 + kMaxMaskWords * 4 <= 2048 * 4);
        for (uint32_t i = 0; i < N; ++i) {
            noc_async_read(inbox.get_noc_addr(i), hdr_l1 + i * 64, 64);
#ifndef KVD_ABL_NO_SUMMARY
            noc_async_read(
                inbox.get_noc_addr(i) + ::sparse_push::plan_table::kSummaryOff * 4, sum_l1 + i * kSW * 4, kSW * 4);
#endif
        }
        noc_async_read_barrier();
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
#ifdef KVD_ABL_NO_SUMMARY
        bool use_sum = false;
#else
        bool use_sum = true;
        for (uint32_t i = 0; i < N; ++i) {
            use_sum = use_sum &&
                      (op[kOpOwnedWords + i] == 0 || reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                                         hdr_l1 + i * 64)[::sparse_push::plan_table::kWordHasSummary] ==
                                                         ::sparse_push::plan_table::kSummaryMagic);
        }
#endif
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
            if ((3 * P / P3) * ((n_all0 + P3 - 1) / P3) > KVD3_PLANNER_UNITS) {
                cold_split = hot_split = 1;
            }
        }
        const uint32_t n_cold = (g_hot - g_lo) * cold_split;
        const uint32_t n_all = n_cold + (g_hi - g_hot) * hot_split;
#if KVD_PART == 2
        const uint32_t v_first = n_cold, n_units = n_all - n_cold;
#elif KVD_PART == 1
        const uint32_t v_first = 0, n_units = n_cold + (hot_straddles ? hot_split : 0);
#else
    const uint32_t v_first = 0, n_units = n_all;
    (void)hot_straddles;
#endif
        const Deal deal{v_first, n_cold, cold_split, hot_split, g_lo, g_hot};
        uint32_t jj_total = 0;
        for (uint32_t t = 0; t < 3; ++t) {
            const uint32_t w = walker_of(t);
            const uint32_t cnt = w != 0xFFFFFFFFu && n_units > w ? (n_units - 1 - w) / P3 + 1 : 0;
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
                      rh0[2] == pports && rh0[4] == kRecLandingPT && rh0[5] == get_common_arg_val<uint32_t>(15);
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
        auto each_unit = [&](auto&& fn) {  // (jj, v) in the core's order: TRISC 0's units, then 1's, then 2's
            uint32_t jj = 0;
            for (uint32_t t = 0; t < 3; ++t) {
                for (uint32_t v = walker_of(t); v < n_units; v += P3, ++jj) {
                    fn(jj, v);
                }
            }
        };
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
        asm volatile("fence" ::: "memory");
        op[kOpReady] = 1;
    };
#if defined(KVD_ABL_W_SPLIT_ROLE)
    if (wpar == (wsplit == 2 ? 1u - KVD_ABL_W_SPLIT_ROLE : 0u)) {  // (the setup on the own-row RISC)
#elif defined(KVD_ABL_OR_PRO_NC)
    if (wpar == (wsplit == 2 ? 1u : 0u)) {  // (the setup and line reads on NCRISC: BRISC forwards meanwhile)
#else
if (wpar == 0) {
#endif
        origin_prologue();  // the slices' headers, summaries and lines, then the params for the TRISCs
        t_pro = stats_clock() - t_or0;
    }
#endif
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
    // per landed slot, class 0 / onward classes: legs 0 TRISC seen -> planned, 1 planned -> taken (never skipped),
    // 2 planned -> taken (skipped: onward staging full), 3 rows' writes issued, 4 write barrier (gather + onward copies
    // landed), 5 taken -> done, 6 hold (seen -> credit owed)
    uint32_t hl[2][7][11] = {};
    // (class-0 wait attribution) per landed slot: 0 waiting behind an earlier slot of its class, 1 the RISC elsewhere
    // before it looked, 2 onward staging full, 3 the TRISC's decode; per class group (0, 1-3, 4+); and the staging
    // wait by the (out port, class) that was full; occupancy samples a 24 us bucket
    uint32_t hq[3][4][11] = {}, sq[3][4] = {}, stw[4][8] = {};
    uint32_t q_first[16] = {}, q_prev[16] = {}, q_blk[16] = {};
    uint32_t oc_s1[24] = {}, oc_sall[24] = {}, oc_l0[24] = {}, oc_n[24] = {}, oc_i = 0;
    uint32_t blk_seen = 0;  // bit c: class c's current slot was skipped (its onward staging full)
#endif
    uint32_t idle = 0;
    uint32_t flush_seen[4] = {0, 0, 0, 0};
    (void)flush_seen;
    uint32_t n_slots = 0, n_rows = 0, n_blocked = 0, n_end_rows = 0, n_stamp_wait = 0;
    uint32_t n_cut = 0, n_cut_local = 0, n_cut_full = 0;  // (KVD_STATS: cut-through candidates)
    (void)n_cut;
    (void)n_cut_local;
    (void)n_cut_full;
    const uint32_t t0 = stats_clock();
    uint32_t cy_work = 0, cy_cap = 0, cy_rows = 0, cy_wbar = 0, cy_sig = 0, n_writes = 0;
    while (true) {
        bool progress = false;
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
        if ((++oc_i & 15) == 0) {
            const uint32_t b = (stats_clock() - t0) >> 15;
            if (b < 24) {
                uint32_t s1 = 0, sall = 0;
                for (uint32_t td = 0; td < 4; ++td) {
                    for (uint32_t c = 1; c < G; ++c) {
                        if (own(c - 1)) {
                            const uint32_t used = pub[td][c] - cw[w_freed(td, c)] + (openn[td][c] != 0 ? 1 : 0);
                            sall += used;
                            s1 += c == 1 ? used : 0;
                        }
                    }
                }
                oc_s1[b] += s1;
                oc_sall[b] += sall;
                oc_l0[b] += own(0) ? cw[w_arrived(0)] - processed[0] : 0;
                ++oc_n[b];
            }
        }
#endif
#ifdef KVD_ABL_DRAIN
        uint32_t drain_n = 0, drain_cj = ~0u;  // (slots of the current class taken this pass)
#endif
        for (uint32_t cj = 0; cj < G; ++cj) {
#ifdef KVD_ABL_DRAIN
            if (cj != drain_cj) {
                drain_n = 0;
                drain_cj = cj;
            }
#endif
#ifdef KVD_ABL_W_SHALLOW_FIRST
            const uint32_t c = cj;  // (any order is deadlock-free while a blocked class is skipped, never waited on)
#elif defined(KVD_ABL_W_C0_FIRST)
            const uint32_t c = cj == 0 ? 0 : G - cj;  // landed own rows (class 0) first: their credits go back sooner
#else
            const uint32_t c = G - 1 - cj;
#endif
#ifdef KVD3_WTRISC
            if (!own(c)) {
                continue;
            }
            auto* pl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                plan_base + pool_offset(c, processed[c] % pool_depth(c, pool), pool, 1) * plan_slot_bytes(B));
            if (pl[0] != processed[c] + 1) {  // (the TRISC has seen the packet land and planned it)
                continue;
            }
            asm volatile("fence" ::: "memory");
#if defined(KVD_LAT)
            const uint32_t t_dm0 = stats_clock();
            const uint32_t lat_a = pl[9] - pl[8], lat_b = t_dm0 - pl[9];  // (counted once taken, below)
            if (q_first[c] == 0) {
                q_first[c] = t_dm0;
            }
#endif
#else
            if (!own(c) || cw[w_arrived(c)] == processed[c]) {
                continue;
            }
#endif
            const uint32_t tw = stats_clock();
            const uint32_t slot_l1 = pool_base + pool_offset(c, processed[c] % pool_depth(c, pool), pool, sbytes);
            auto* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1);
#if defined(KVD_SEQ) && !defined(KVD3_WTRISC)
            {
                const uint32_t want = kSeqMagic | (processed[c] + 1);
                bool waited = false;
                while (h[kHdrSeq] != want) {  // the header is this packet's
                    waited = true;
                }
                auto* tr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    slot_l1 + seq_trailer(B, row_bytes, h[kHdrEntries], h[kHdrEnd] != 0));
                while (tr[0] != want) {  // the whole packet has landed
                    waited = true;
                }
                n_stamp_wait += waited;
            }
#endif
#ifdef KVD_ABL_PIGGY
            // credits the neighbour piggybacked for TX(f, l) of this chip (its packets to the neighbour's workers):
            // taken once per slot (a blocked slot is seen again: clear the count once applied)
#ifdef KVD3_PIGGY_AREA
            auto* pc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1 + credit_area_offset(B));  // [0] count
            auto* pw = pc + 1;
#else
            auto* pc = h + kHdrCredits;
            auto* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1 + credit_area_offset(B));
#endif
            if (pc[0] != 0) {
                for (uint32_t j = 0; j < pc[0]; ++j) {
                    const uint32_t v = pw[j];
                    noc_semaphore_inc(
                        get_noc_addr(tx_x[f], tx_y[f], ctrl + tx_credit(v & 7, (v >> 3) & 15) * 4), v >> 7);
                }
                pc[0] = 0;
            }
#endif
            if (h[kHdrEnd]) {
                if (c + 1 < G) {
                    for (uint32_t td = 0; td < 4; ++td) {
                        n_end_rows += openn[td][c + 1];  // rows that leave only because END(c) closed their slot
                    }
                    publish_partials(c + 1);  // (rows already visible: every slot ends with a barrier)
                    noc_async_atomic_barrier();
                    for (uint32_t td = 0; td < 4; ++td) {
                        if (tx_present >> td & 1) {
                            noc_semaphore_inc(get_noc_addr(rd_x[td], rd_y[td], ctrl + tx_done(lane3, c + 1) * 4), 1);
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
                cy_work += stats_clock() - tw;
                continue;
            }
            const uint32_t n = h[kHdrEntries];
            ASSERT(n <= B);  // (producers close a slot at B entries; the arrays below hold B)
            auto* ents = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_l1 + kSlotHeaderBytes);
            // capacity: copies a port gets from this slot (each entry decoded once: the row loop reuses it)
            uint32_t need[4] = {0, 0, 0, 0};
            uint32_t e_w0[B], e_m[B], e_sp[B];
#ifdef KVD3_WTRISC
            for (uint32_t td = 0; td < 4; ++td) {
                need[td] = pl[4 + td];
            }
#if defined(KVD_COMPACT)
            for (uint32_t i = 0; i < n; ++i) {  // (the compact gather below)
                e_w0[i] = ents[2 * i];
                e_m[i] = ents[2 * i + 1];
            }
#endif
            (void)e_sp;
            (void)e_w0;
            (void)e_m;
#else
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t w0 = ents[2 * i], m = ents[2 * i + 1];
                const uint32_t g = entry_row(w0), hops = entry_hops(w0), order = entry_order(w0);
                e_w0[i] = w0;
                e_m[i] = m;
                e_sp[i] = 0;
                if (hops > 1) {
                    ++need[mv];
                }
                if (mv_x == (order == 0)) {
                    const uint32_t sp = rt.turn(!mv_x, my_r, my_c, m, hbit(g, kTieBit));
                    e_sp[i] = sp;
                    const uint32_t tp = mv_x ? 2u : 0u;
                    need[tp] += span_fwd(sp) ? 1 : 0;
                    need[tp + 1] += span_bwd(sp) ? 1 : 0;
                }
            }
#endif
            bool fits = true;
#ifdef KVD3_LEAF
            // (a leaf with no room in the leaf slots goes the normal way: staging room for it too)
            for (uint32_t td = 0; td < 4; ++td) {
                need[td] += pl[kPlanLeafNeed + td];
            }
#endif
            for (uint32_t td = 0; td < 4 && fits; ++td) {
                if (need[td] == 0) {
                    continue;
                }
                if (c + 1 >= G) {
                    fits = false;  // (cannot happen: G bounds every generation + 1; the host sizes it from the span
                                   // tables)
                    break;
                }
                const uint32_t waiting = pub[td][c + 1] - cw[w_freed(td, c + 1)];
                const uint32_t total = openn[td][c + 1] + need[td];
                const uint32_t slots_needed = waiting + total / B + (total % B ? 1 : 0);
                fits = slots_needed <= stage_depth(c + 1, stage);
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
                if (!fits) {
                    q_blk[c] |= 1u << td;
                }
#endif
            }
            if (!fits) {
                ++n_blocked;
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
                blk_seen |= 1u << c;
#endif
                cy_work += stats_clock() - tw;
                continue;  // skip this class this round; never wait on it
            }
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
            if (!h[kHdrEnd]) {
                {
                    const uint32_t g = c == 0 ? 0 : (c <= 3 ? 1 : 2);
                    const uint32_t start =
                        static_cast<int32_t>(q_prev[c] - pl[9]) > 0 ? q_prev[c] : pl[9];  // (behind the previous slot)
                    const uint32_t looked = static_cast<int32_t>(q_first[c] - start) > 0 ? q_first[c] : start;
                    const uint32_t cy[4] = {start - pl[9], looked - start, t_dm0 - looked, lat_a};
                    for (uint32_t k = 0; k < 4; ++k) {
                        ++hq[g][k][lat_bucket(cy[k])];
                        sq[g][k] += cy[k] / 16;
                    }
                    for (uint32_t td = 0; td < 4; ++td) {
                        if ((q_blk[c] >> td & 1) && c + 1 < 8) {
                            stw[td][c + 1] += (t_dm0 - looked) / 16;
                        }
                    }
                }
                ++hl[c != 0][0][lat_bucket(lat_a)];
                ++hl[c != 0][blk_seen >> c & 1 ? 2 : 1][lat_bucket(lat_b)];
                blk_seen &= ~(1u << c);
            }
            q_prev[c] = stats_clock();
            q_first[c] = 0;
            q_blk[c] = 0;
#endif
#if defined(KVD_STATS) && !defined(KVD3_WTRISC)
            {  // cut-through candidates: every row continues straight (one copy, port mv), none ends or turns here
                bool straight = n != 0;
                uint32_t local = 0;
                for (uint32_t i = 0; i < n && straight; ++i) {
                    const uint32_t hops = entry_hops(e_w0[i]);
                    straight = hops > 1 && e_sp[i] == 0;
                    local += (e_m[i] & me_bit) ? 1 : 0;
                }
                n_cut += straight ? 1 : 0;
                n_cut_local += (straight && local == 0) ? 1 : 0;
                n_cut_full += (straight && n == B) ? 1 : 0;
            }
#endif
            const uint32_t trows = stats_clock();
            cy_cap += trows - tw;
#ifdef KVD_COMPACT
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
            uint32_t to_publish[4] = {0, 0, 0, 0};
#ifdef KVD3_LEAF
            uint32_t to_publish_l[4] = {0, 0, 0, 0};
#endif
#ifdef KVD3_WTRISC
#ifdef KVD_ABL_W_STATEFUL
            // (KVD_ABL=W_STATEFUL) the slot's gather writes first, one-packet writes (a row is one NoC packet); then
            // the onward copies, all to this core's own staging: the write command buffer's destination core and size
            // set once, each copy only its source and destination addresses
#if !defined(KVD_ABL_W_NOGATHER) && !defined(KVD_COMPACT)
            for (uint32_t i = 0; i < n; ++i) {
                const auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                if (pr[0] >> 8 & 1) {
                    noc_async_write_one_packet(
                        slot_l1 + rows_off + i * row_bytes, output.get_noc_addr(pr[4]), row_bytes);
                }
            }
#endif
            noc_async_write_one_packet_set_state(get_noc_addr(stage_base), row_bytes);
            for (uint32_t i = 0; i < n; ++i) {
                const auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                const uint32_t meta = pr[0], m = ents[2 * i + 1];
                const uint32_t src = slot_l1 + rows_off + i * row_bytes;
                const uint32_t no = meta & 3, cc = c + 1;
                for (uint32_t o = 0; o < no; ++o) {
                    const uint32_t td = (meta >> (2 + 2 * o)) & 3;
                    const uint32_t dst = open_slot(td, cc);
                    const uint32_t j = openn[td][cc];
                    auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                    de[2 * j] = pr[1 + o];
                    de[2 * j + 1] = m;
                    noc_async_write_one_packet_with_state(src, dst + rows_off + j * row_bytes);
                    ++n_writes;
                    if (++openn[td][cc] == B) {
                        close_slot(td, cc);
                        ++to_publish[td];
                    }
                }
                ++n_rows;
            }
            if (false)
#endif
                for (uint32_t i = 0; i < n; ++i) {  // (the TRISC's plan: the NoC writes and the onward entries only)
                    const auto* pr = pl + kPlanHdrWords + i * kPlanRowWords;
                    const uint32_t meta = pr[0], m = ents[2 * i + 1];
                    const uint32_t src = slot_l1 + rows_off + i * row_bytes;
#if !defined(KVD_ABL_W_NOGATHER) && !defined(KVD_COMPACT)
                    if (meta >> 8 & 1) {
#ifdef KVD_ABL_POSTED_GATHER
                        // posted (no ack): the slot waits only for the data to leave L1 (below)
                        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(src, output.get_noc_addr(pr[4]), row_bytes);
#else
                        noc_async_write(src, output.get_noc_addr(pr[4]), row_bytes);
#endif
                    }
#endif
                    const uint32_t no = meta & 3, cc = c + 1;
                    for (uint32_t o = 0; o < no; ++o) {
                        const uint32_t td = (meta >> (2 + 2 * o)) & 3;
#ifdef KVD3_LEAF
                        // a leaf: its page, into this RISC's leaf slot of td while one has room (else the normal way)
                        if ((meta >> (9 + o) & 1) && (lopen[td] != 0 || lpub[td] - cw[w_freed(td, lc)] < kLeafStage)) {
                            const uint32_t dst = leaf_slot(td);
                            const uint32_t j = lopen[td];
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes)[2 * j] = pr[1 + o];
                            noc_async_write(
                                src, get_noc_addr(dst + slot_rows_offset(kLeafB) + j * row_bytes), row_bytes);
                            ++n_writes;
                            if (++lopen[td] == kLeafB) {
                                leaf_close(td);
                                ++to_publish_l[td];
                            }
                            continue;
                        }
#endif
                        const uint32_t dst = open_slot(td, cc);
                        const uint32_t j = openn[td][cc];
                        auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
#ifdef KVD3_LEAF
                        if (meta >> (9 + o) & 1) {  // (a leaf without leaf room: its entry, one hop left)
                            const uint32_t w0 = ents[2 * i];
                            de[2 * j] = entry_word0(entry_row(w0), 1, entry_gen(w0) + 1, entry_order(w0));
                        } else {
                            de[2 * j] = pr[1 + o];
                        }
#else
                    de[2 * j] = pr[1 + o];
#endif
                        de[2 * j + 1] = m;
#ifndef KVD_ABL_W_NOCOPY
                        noc_async_write(src, get_noc_addr(dst + rows_off + j * row_bytes), row_bytes);
                        ++n_writes;
#endif
                        if (++openn[td][cc] == B) {
                            close_slot(td, cc);
                            ++to_publish[td];
                        }
                    }
                    ++n_rows;
                }
#else
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t w0 = e_w0[i], m = e_m[i];
                const uint32_t g = entry_row(w0), hops = entry_hops(w0), gen = entry_gen(w0), order = entry_order(w0);
                const uint32_t src = slot_l1 + rows_off + i * row_bytes;
#ifndef KVD_ABL_W_NOGATHER
#ifndef KVD_COMPACT  // (compact: after the onward copies, once the rank pages are in)
                if (m & me_bit) {
                    const uint32_t owner = (g / stripe) % N;
                    noc_async_write(
                        src,
                        output.get_noc_addr(owner * owner_slot_rows + (g / stripe / N) * stripe + g % stripe),
                        row_bytes);
                }
#endif
#endif
                Out outs[3];
                uint32_t no = 0;
                if (hops > 1) {
                    outs[no++] = {mv, hops - 1};
                }
                if (mv_x == (order == 0)) {
                    const uint32_t sp = e_sp[i];
                    const uint32_t tp = mv_x ? 2u : 0u;
                    if (span_fwd(sp)) {
                        outs[no++] = {tp, span_fwd(sp)};
                    }
                    if (span_bwd(sp)) {
                        outs[no++] = {tp + 1, span_bwd(sp)};
                    }
                }
                for (uint32_t o = 0; o < no; ++o) {
                    const uint32_t td = outs[o].td, cc = c + 1;
                    const uint32_t dst = open_slot(td, cc);
                    const uint32_t j = openn[td][cc];
#ifdef KVD_ABL_W_AGE
                    if (j == 0) {
                        opened[td][cc] = wall();
                    }
#endif
                    auto* de = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kSlotHeaderBytes);
                    de[2 * j] = entry_word0(g, outs[o].hops, gen + 1, order);
                    de[2 * j + 1] = m;
#ifndef KVD_ABL_W_NOCOPY
                    noc_async_write(src, get_noc_addr(dst + rows_off + j * row_bytes), row_bytes);
                    ++n_writes;
#endif
                    if (++openn[td][cc] == B) {
                        close_slot(td, cc);  // (published after the barrier below)
                        ++to_publish[td];
                    }
                }
                ++n_rows;
            }
#endif
#if defined(KVD_COMPACT) && !defined(KVD_ABL_W_NOGATHER)
            noc_async_read_barrier();  // the rank pages
            for (uint32_t i = 0; i < n; ++i) {
                if (e_m[i] & me_bit) {
                    const uint32_t g = entry_row(e_w0[i]);
                    const auto* rp =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rank_l1 + e_pg[i] * rank_page_bytes);
                    const uint32_t w = (g % stripe) / 32;
                    const uint32_t rank = rp[w] + __builtin_popcount(rp[words_per_block + w] & ((1u << (g % 32)) - 1u));
                    noc_async_write(
                        slot_l1 + rows_off + i * row_bytes,
                        output.get_noc_addr(run_bases[(g / stripe) % N] + rank),
                        row_bytes);
                }
            }
#endif
            const uint32_t tbar = stats_clock();
            cy_rows += tbar - trows;
            noc_async_write_barrier();  // copies and gather writes landed: the slots may be published, this one freed
#ifdef KVD_ABL_POSTED_GATHER
            noc_async_posted_writes_flushed();  // (the posted gather rows have left the landing slot)
#endif
            const uint32_t tsig = stats_clock();
            cy_wbar += tsig - tbar;
            for (uint32_t td = 0; td < 4; ++td) {
                if (to_publish[td]) {
                    publish_signal(td, c + 1, to_publish[td]);
                }
            }
#ifdef KVD3_LEAF
            {
                bool any = false;
                for (uint32_t td = 0; td < 4; ++td) {
                    if (to_publish_l[td]) {
                        if (!any && lread) {  // (own rows read into these slots earlier)
                            noc_async_read_barrier();
                            lread = false;
                        }
                        any = true;
                        publish_signal(td, lc, to_publish_l[td]);
                    }
                }
            }
#endif
#ifdef KVD_SEQ
            seq_clear(
                slot_l1, rows_off, row_bytes, n);  // (after the write barrier: every copy out of the slot is done)
#endif
            ++processed[c];
            owe_credit(c);
            cy_sig += stats_clock() - tsig;
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
            {
                const uint32_t tnow = stats_clock();
                ++hl[c != 0][3][lat_bucket(tbar - trows)];
                ++hl[c != 0][4][lat_bucket(tsig - tbar)];
                ++hl[c != 0][5][lat_bucket(tnow - t_dm0)];
                ++hl[c != 0][6][lat_bucket(tnow - pl[8])];
            }
#endif
#ifdef KVD_ABL_W_AGE
            age_out();
#endif
            ++n_slots;
            t_lastfwd = stats_clock();
            progress = true;
            cy_work += stats_clock() - tw;
#ifdef KVD_ABL_DRAIN
            // (KVD_ABL=DRAIN=N) the same class again, up to N slots this pass while its plans are ready and staging
            // fits (a slot not ready or blocked moves the pass to the next class)
            if (++drain_n < KVD_ABL_DRAIN) {
                --cj;
                continue;
            }
#endif
        }
#ifdef KVD3_PTRISC
        // this core's own rows (class 0): a few between forwarded slots, more when nothing landed
#ifdef KVD_ABL_OR_BUSY
        if (origin_step(progress ? KVD_ABL_OR_BUSY : 32) && !progress) {  // (own rows a round while forwarding)
#else
        if (origin_step(progress ? 4 : 32) && !progress) {
#endif
            idle = 0;
            continue;
        }
#endif
        if (progress) {
            idle = 0;
            continue;
        }
#ifdef KVD_ABL_W_AGE
        age_out();
#endif
        if (++idle == idle_flush) {
            publish_partials(G);  // nothing arrived for a while: let the open slots go
#ifdef KVD3_LEAF
            leaf_partials(kLeafMin);
#endif
        }
#ifdef KVD_ABL_HUNGRY
        // a TX reader with nothing to send asked for the open slots of its port: publish them now
        for (uint32_t td = 0; td < 4; ++td) {
            if (cw[w_flush_req(td)] != flush_seen[td]) {
                flush_seen[td] = cw[w_flush_req(td)];
                for (uint32_t c = 1; c < G; ++c) {
                    if (own(c - 1) && openn[td][c] != 0) {
                        close_slot(td, c);
                        publish_signal(td, c, 1);
                    }
                }
            }
        }
#endif
        bool all_end = true;
        for (uint32_t c = 0; c < G; ++c) {
            all_end = all_end && (end_in[c] || !own(c));
        }
        if (all_end) {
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
#ifdef KVD3_PTRISC
            all_pulled = all_pulled && or_done && origin_pulled();
#endif
#ifdef KVD3_LEAF
            if (all_pulled) {  // nothing more comes: the last leaves go, then every leaf slot must be pulled
                leaf_partials(1);
                for (uint32_t td = 0; td < 4; ++td) {
                    all_pulled = all_pulled && lpub[td] == cw[w_freed(td, lc)];
                }
            }
#endif
            if (all_pulled) {
                break;
            }
        }
    }
#ifdef KVD_ABL_POSTED_GATHER
    // (the posted gather writes have left this core; they have no acks to wait for. TODO before production: a
    // non-posted write per DRAM bank behind them, acked, as the op's end fence)
    noc_async_full_barrier();
#endif
    noc_async_atomic_barrier();  // every credit owed is in TX(f, l)'s word before it hears this worker is done
#ifdef KVD3_LEAF
    for (uint32_t td = 0; td < 4; ++td) {  // (every leaf publish is in: the atomic barrier above)
        if (tx_present >> td & 1) {
            noc_semaphore_inc(get_noc_addr(rd_x[td], rd_y[td], ctrl + tx_done(lane3, lc) * 4), 1);
        }
    }
#endif
    noc_semaphore_inc(get_noc_addr(tx_x[f], tx_y[f], ctrl + kTxWorkersDone * 4), 1);
    noc_async_atomic_barrier();
#ifdef KVD3_LEAF
    if (k == 0 && wpar == 0) {  // the neighbour TX's leaf rows are all in this chip's output
        while (cw[kWLeafIn] == 0) {
        }
    }
#endif
#ifdef KVD_STATS
    DPRINT(
        "KVD3W f={} k={} total={} work={} slots={} rows={} blocked={}\n",
        f,
        k,
        stats_clock() - t0,
        cy_work,
        n_slots,
        n_rows,
        n_blocked);
    DPRINT("KVD3E f={} k={} end_rows={} exit={}\n", f, k, n_end_rows, (stats_clock() - t0) / 135);
    DPRINT(
        "KVD3WX f={} slots={} straight={} straight_nolocal={} straight_full={}\n",
        f,
        n_slots,
        n_cut,
        n_cut_local,
        n_cut_full);
    DPRINT(
        "KVD3WC cap={} rows={} wbar={} sig={} writes={} stampw={}\n",
        cy_cap,
        cy_rows,
        cy_wbar,
        cy_sig,
        n_writes,
        n_stamp_wait);
#endif
#if defined(KVD_LAT) && defined(KVD3_WTRISC)
    for (uint32_t g = 0; g < 3; ++g) {
        for (uint32_t k = 0; k < 4; ++k) {
            DPRINT("KVDQW g={} k={} sum={}", g, k, sq[g][k]);
            for (uint32_t b = 0; b < 11; ++b) {
                DPRINT(" {}", hq[g][k][b]);
            }
            DPRINT("\n");
        }
    }
    for (uint32_t td = 0; td < 4; ++td) {
        DPRINT(
            "KVDQS td={} {} {} {} {} {} {} {} {}\n",
            td,
            stw[td][0],
            stw[td][1],
            stw[td][2],
            stw[td][3],
            stw[td][4],
            stw[td][5],
            stw[td][6],
            stw[td][7]);
    }
    DPRINT("KVDOC wpar={}", wpar);
    for (uint32_t b = 0; b < 24; ++b) {
        DPRINT(" {}/{}/{}/{}", oc_s1[b], oc_sall[b], oc_l0[b], oc_n[b]);
    }
    DPRINT("\n");
    for (uint32_t h = 0; h < 14; ++h) {
        const uint32_t* v = hl[h / 7][h % 7];
        DPRINT(
            "KVDLATW l={} f={} {} {} {} {} {} {} {} {} {} {} {} {}\n",
            l,
            f,
            h,
            v[0],
            v[1],
            v[2],
            v[3],
            v[4],
            v[5],
            v[6],
            v[7],
            v[8],
            v[9],
            v[10]);
    }
#endif
#ifdef KVD3_PTRISC
    (void)cy_or;
    (void)n_hol;
    (void)t_or1;
    (void)t_ordone;
    (void)t_pro;
    (void)cy_rdbar;
    (void)n_empty;
#endif
#ifdef KVD_STATS
#ifdef KVD3_PTRISC
    DPRINT(
        "KVDTLW wpar={} lastfwd={} end={} or0={}\n",
        wpar,
        (t_lastfwd - t_ks) / 135,
        (stats_clock() - t_ks) / 135,
        (t_or0 - t_ks) / 135);
#else
    DPRINT("KVDTLW wpar={} lastfwd={} end={}\n", wpar, (t_lastfwd - t_ks) / 135, (stats_clock() - t_ks) / 135);
#endif
#endif
    (void)t_ks;
    (void)t_lastfwd;
#if defined(KVD_STATS) && defined(KVD3_PTRISC)
    DPRINT(
        "KVD3O wpar={} pi={} pro={} or={} rows={} hol={} first={} ordone={} end={} rdbar={} empty={}\n",
        wpar,
        pi,
        t_pro,
        cy_or,
        n_or,
        n_hol,
        t_or1,
        t_ordone,
        stats_clock() - t_or0,
        cy_rdbar,
        n_empty);
    if (wpar == 0) {
        for (uint32_t t = 0; t < 3; ++t) {
            auto* rh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(or_base + or_ring_off(t, 0));
            DPRINT("KVD3T t={} dec={} route={} full={} rdone={} ready={}\n", t, rh[8], rh[9], rh[10], rh[11], rh[12]);
        }
    }
#endif
    (void)t0;
    (void)cy_work;
    (void)n_slots;
    (void)n_rows;
    (void)n_blocked;
    (void)n_stamp_wait;
    (void)n_end_rows;
    (void)cy_cap;
    (void)cy_rows;
    (void)cy_wbar;
    (void)cy_sig;
    (void)n_writes;
}
