// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch (KV_DISPATCH_2D_PLAN.md 10.4-10.6, model tools/kvd3_model.py): full L1 packets relayed through
// worker cores, one fabric (TX) core per (direction, link), no DRAM queues, no mux. Plain constexpr / inline only: the
// host includes it too.
//
// Roles: TX(d, l) owns the fabric connection to the neighbour in direction d on link l (BRISC writer, NCRISC reader,
// a TRISC choosing what the reader reads); W(f, l, k) is worker k of the packets that arrive from the neighbour in
// direction f on link l (they move in f ^ 1). Worker core i is also planner i of this chip's own rows (class 0): its
// TRISCs route them and decode the landed packets, its BRISC and NCRISC move rows (kvd3_origin.hpp).
// Classes: a packet's class is its rows' hop generation c (0 at the owner). Every class has its own landing pool and
// credits end to end, staging is bounded per (out port, class), and a worker serves its classes independently (deepest
// first, a blocked class is skipped): the dependency graph is then acyclic (a class-c resource waits only on class c +
// 1).
#pragma once

#ifndef KVD_SP_AXIS
#define KVD_SP_AXIS 0
#define KVD_ROWS 1
#define KVD_COLS 1
#endif
// The cache's owner index of a chip and back (sp_axis as sparse_kv_push): with sp_axis 0 the owner of block b
// (b % N) is the row-major chip b % N; with sp_axis 1 owner o is the chip in column o / rows, row o % rows.
inline uint32_t owner_chip(uint32_t o) { return KVD_SP_AXIS == 0 ? o : (o % KVD_ROWS) * KVD_COLS + o / KVD_ROWS; }
inline uint32_t chip_owner(uint32_t chip) {
    return KVD_SP_AXIS == 0 ? chip : (chip % KVD_COLS) * KVD_ROWS + chip / KVD_COLS;
}

#include <cstdint>

#include "kvd_common.hpp"

#ifndef KVD_REPLAY
#define KVD_REPLAY 0  // (the host defines it with replay: 1 record, 2 replay)
#endif

namespace kvd3 {

// ---- A packet slot (landing pools, staging, send buffers): header, B entries (kvd entry words), rows at align64.
// header word 0: entries, word 1: class, word 2: END flag (an END(class) packet has no entries).
constexpr uint32_t kHdrEntries = 0, kHdrClass = 1, kHdrEnd = 2;
// KVD_SEQ: data lands without the router's per-packet write flush. The TX reader stamps the packet's sequence
// number (per landing worker and class) in header word 3 and in the packet's last 16 B: the padding of its last row
// (rows are aligned pages), or bytes 48-63 of a header-only END. The worker trusts the header once its stamp is there,
// then reads the slot once the trailer stamp is there too (the write landed: a packet's bytes land in address order).
// Before the credit goes back (and at start) it zeroes the header stamp, END's trailer word and every row's stamp word,
// so a trailer not yet written reads 0. Stamps also reach the output's row padding (never its logical bytes).
constexpr uint32_t kHdrSeq = 3;
constexpr uint32_t seq_trailer(uint32_t B, uint32_t row_bytes, uint32_t n, bool end) {
    return end ? 48 : kvd::slot_rows_offset(B) + n * row_bytes - 16;
}
constexpr uint32_t kSeqMagic = 0x5E000000;

// ---- Control block: one CB (index 0, on every core of the program: the same L1 address everywhere), zeroed by its
// core at the start of a call before the chip barrier; nothing writes it before that barrier.
constexpr uint32_t kCtrlWords = 2304;

#if defined(KERNEL_BUILD) && !defined(COMPILE_FOR_TRISC)
// zero a control block with NoC reads of the hardware zero region (a store loop over the 2304 words cost ~5 us of
// the chip barrier)
inline void zero_ctrl(uint32_t ctrl) {
    static_assert((kCtrlWords * 4) % MEM_ZEROS_SIZE == 0, "the control block is a whole number of zero chunks");
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < kCtrlWords * 4; off += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, ctrl + off, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
}
#endif
constexpr uint32_t kMaxClasses = 16;
#ifdef KVD_GEFF
#define KVD_GEFF_V KVD_GEFF
#else
#define KVD_GEFF_V G
#endif
constexpr uint32_t kMaxK = 8;
constexpr uint32_t kMaxProducers = 112;  // planners + 4 x K workers
// TX(d, l)
constexpr uint32_t tx_credit(uint32_t k, uint32_t c) { return k * kMaxClasses + c; }      // returned by nbr's W
constexpr uint32_t tx_owed(uint32_t k, uint32_t c) { return 128 + k * kMaxClasses + c; }  // freed by my W(d, l, k)
constexpr uint32_t kTxWorkersDone = 288;                                                  // my W(d, l, *) finished
constexpr uint32_t kTxOwedTotal = 289;  // sum of tx_owed (incremented after them)
constexpr uint32_t tx_pub(uint32_t p, uint32_t c) { return 320 + p * kMaxClasses + c; }  // producer p, class c
static_assert(320 + kMaxProducers * kMaxClasses <= 2120);
// slots published of a class, producers done with a class, all published (incremented after the class word)
constexpr uint32_t tx_cls_pub(uint32_t c) { return 2120 + c; }
constexpr uint32_t tx_done(uint32_t c) { return 2152 + c; }
constexpr uint32_t kTxPubTotal = 2184;
// KVD_COUNT_END (count-based termination instead of the per-class END chain): planner 0's count of this chip's landed
// rows; every core's stop (the global done) and send-done (TX cores: tell the other chips this chip is done)
constexpr uint32_t kCntRows = 2190, kStop = 2191, kSendDone = 2192;
// the global done count rides in the high half of the persistent inbox semaphore (the slice exchange's in the low)
constexpr uint32_t kDoneShift = 16;
// W(f, l, k)
constexpr uint32_t w_arrived(uint32_t c) { return c; }                                     // landed packets
constexpr uint32_t w_freed(uint32_t td, uint32_t c) { return 64 + td * kMaxClasses + c; }  // staging pulled by TX(td)
// its planner's class-0 staging of port q = d * L + l pulled by TX(d, l) (words 256.. are the prologue's scratch)
constexpr uint32_t p_freed(uint32_t q) { return 224 + q; }
static_assert(224 + 4 * kvd::kMaxLinks <= 256);

// TX send CB: kRing packet buffers (the reader fills, the writer sends), the credit snapshot, then kRing descriptors
// (worker, class, landing slot address, payload bytes).
constexpr uint32_t kRing = 8;
constexpr uint32_t kCreditBytes = kMaxK * kMaxClasses * 4;
constexpr uint32_t cred_l1(uint32_t send_l1, uint32_t sbytes) { return send_l1 + kRing * sbytes; }
constexpr uint32_t desc_l1(uint32_t send_l1, uint32_t sbytes) { return cred_l1(send_l1, sbytes) + kCreditBytes; }
constexpr uint32_t send_cb_bytes(uint32_t sbytes) {
    return kRing * sbytes + kCreditBytes + kRing * 16 + 64;  // (+64: the kernels align the base up)
}

// Staging (the stage CB, the same address on every core): first the worker's onward slots, per out direction q
// (0..3) the classes 1..G-1 (class 1, fed by every class-0 landing, kStage1 slots; the others `stage`); then the
// planner's class-0 slots, pstage a port q = d * L + l.
constexpr uint32_t kStage1 = 4;
constexpr uint32_t stage_depth(uint32_t c, uint32_t stage) { return c == 1 ? kStage1 : stage; }
constexpr uint32_t stage_prefix(uint32_t c, uint32_t stage) {  // slots of classes 1..c-1 a port
    uint32_t n = 0;
    for (uint32_t j = 1; j < c; ++j) {
        n += stage_depth(j, stage);
    }
    return n;
}
constexpr uint32_t worker_stage_slots(uint32_t G, uint32_t stage) { return 4 * stage_prefix(G, stage); }
constexpr uint32_t stage_offset(uint32_t q, uint32_t c, uint32_t s, uint32_t G, uint32_t stage, uint32_t sbytes) {
    return (q * stage_prefix(G, stage) + stage_prefix(c, stage) + s) * sbytes;
}
constexpr uint32_t origin_slot_off(
    uint32_t q, uint32_t s, uint32_t G, uint32_t stage, uint32_t pstage, uint32_t sbytes) {
    return (worker_stage_slots(G, stage) + q * pstage + s) * sbytes;
}
// Landing pools (workers): `pool` slots a class, class 0 first.
constexpr uint32_t pool_offset(uint32_t c, uint32_t s, uint32_t pool, uint32_t sbytes) {
    return (c * pool + s) * sbytes;
}

// The worker's CPU work on a landed slot (entry decode, turn / span routing, onward entry words, the gather page) runs
// on the core's TRISCs (kvd3_worker_trisc.cpp; class c on TRISC c % 3), which write a plan a landing slot (index
// pool_offset(c, s, pool, 1)) in the plan CB; the worker (BRISC / NCRISC) only moves rows over the NoC.
// Plan: header words [0] = the slot's packet number + 1 (written last; the worker zeroes it before the TRISCs'
// release), [1] END, [2] entries, [4..7] rows a port gets (capacity); then per row: meta (outs | out port o << (2 + 2
// o) | gather
// << 8), the outs' entry words 0 (up to 3), the gather page.
constexpr uint32_t kPlanHdrWords = 8, kPlanRowWords = 5;
constexpr uint32_t plan_slot_bytes(uint32_t B) { return ((kPlanHdrWords + B * kPlanRowWords) * 4 + 15) & ~15u; }

// The TX reader's command queue (kvd3_txr_trisc.cpp) in L1
constexpr uint32_t kRqN = 16, kRqWords = 8, kRqHdrWords = 32, kRqProduced = 0, kRqConsumed = 16;
constexpr uint32_t rq_bytes() { return (kRqHdrWords + kRqN * kRqWords) * 4; }
// The TX chooser's (kvd3_txr_trisc.cpp) counters, in L1: sent[K][G], pulled[P + 4 K][G], cls_pulled, rr, cursor (G
// each); with KVD_STATS, then the timeline (2 x kTxrBins) and c_first, c_last, c_wait, c_done, c_close (G each). Not in
// the TRISC's 4 KB local memory: they grow with the mesh and the links, and the stack shares that memory.
constexpr uint32_t kTxrBins = 64;
constexpr uint32_t txr_scratch_words(uint32_t K, uint32_t P, uint32_t G, bool stats) {
    return (K + P + 4 * K + 3) * G + (stats ? 2 * kTxrBins + 5 * G : 0);
}

// A worker core's runtime args: present, barrier core (2), f, l, k, me, producer index, TX present, TX(td, l) (4 x 2),
// then (at kWArgPi) planner index, ports present, the TX core of each port q = d * L + l (4 kMaxLinks x 2)
constexpr uint32_t kWArgPi = 17;

// Producers of TX(d, l): planners 0..P-1, then W(f, l, k) at P + f * K + k.
constexpr uint32_t worker_producer(uint32_t P, uint32_t K, uint32_t f, uint32_t k) { return P + f * K + k; }

// A needed row's uncompacted output page (owner-major, the same on every chip)
inline uint32_t out_page(uint32_t g, uint32_t N, uint32_t stripe, uint32_t owner_slot_rows) {
    return ((g / stripe) % N) * owner_slot_rows + (g / stripe / N) * stripe + g % stripe;
}

}  // namespace kvd3
