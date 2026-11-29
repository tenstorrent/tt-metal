// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch v3 (KV_DISPATCH_2D_PLAN.md 10.4-10.6, model tools/kvd3_model.py): full L1 packets relayed through
// worker cores, one fabric (TX) core per (direction, link), no DRAM queues, no mux. Plain constexpr / inline only: the
// host includes it too.
//
// Roles (each core one): TX(d, l) owns the fabric connection to the neighbour in direction d on link l; W(f, l, k) is
// worker k of the packets that arrive from the neighbour in direction f on link l (they move in f ^ 1); planners build
// the class-0 packets of this chip's own rows.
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

namespace kvd3 {

// ---- A packet slot (landing pools, staging, send buffers): header, B entries (kvd entry words), rows at align64.
// header word 0: entries, word 1: class, word 2: END flag (an END(class) packet has no entries).
constexpr uint32_t kHdrEntries = 0, kHdrClass = 1, kHdrEnd = 2;
// Piggybacked credits (KVD_ABL_PIGGY): header word 3 counts packed deltas in the slot's spare bytes between the entries
// and the rows; each word: worker k (3 bits) | class c << 3 (4 bits) | delta << 7. The landing worker adds them to its
// own chip's TX facing back (whose packets they credit). Deltas: order-independent across packets and workers.
constexpr uint32_t kHdrCredits = 3;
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
// KVD_ABL=PIGGY2: as PIGGY, but the count is the credit area's first word (the packed deltas follow it), so the
// header's word 3 stays KVD_SEQ's stamp and packets keep landing without the per-packet flush
#ifdef KVD_ABL_PIGGY2
#ifndef KVD_ABL_PIGGY
#define KVD_ABL_PIGGY 1
#endif
#define KVD3_PIGGY_AREA 1
#endif
#if defined(KVD_SEQ) && defined(KVD_ABL_PIGGY) && !defined(KVD3_PIGGY_AREA)
#error "KVD_SEQ uses header word 3 (PIGGY's credit count)"
#endif
constexpr uint32_t credit_area_offset(uint32_t B) { return kvd::kSlotHeaderBytes + B * kvd::kEntryBytes; }
constexpr uint32_t credit_area_words(uint32_t B) { return (kvd::slot_rows_offset(B) - credit_area_offset(B)) / 4; }
constexpr uint32_t pack_credit(uint32_t k, uint32_t c, uint32_t delta) { return k | (c << 3) | (delta << 7); }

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
constexpr uint32_t kMaxK = 8;
constexpr uint32_t kMaxProducers = 112;  // planners + 4 x K workers
// TX(d, l)
constexpr uint32_t tx_credit(uint32_t k, uint32_t c) { return k * kMaxClasses + c; }      // returned by nbr's W
constexpr uint32_t tx_owed(uint32_t k, uint32_t c) { return 128 + k * kMaxClasses + c; }  // freed by my W(d, l, k)
constexpr uint32_t kTxWorkersDone = 288;                                                  // my W(d, l, *) finished
constexpr uint32_t kTxOwedTotal = 289;  // sum of tx_owed (incremented after them)
constexpr uint32_t tx_pub(uint32_t p, uint32_t c) { return 320 + p * kMaxClasses + c; }  // producer p, class c
static_assert(320 + kMaxProducers * kMaxClasses <= 2120);
// Lanes of a link: the TX's producers and the neighbour's K workers split in two halves (producer index parity, worker
// k < K / 2): lane 0 is read by the TX core's NCRISC, lane 1 by a helper core that pushes its packets into ring B.
// Per lane s: slots published a class, producers done with a class, all published (incremented after the class word).
constexpr uint32_t kMaxLanes3 = 2;
constexpr uint32_t tx_cls_pub(uint32_t s, uint32_t c) { return 2120 + s * kMaxClasses + c; }
constexpr uint32_t tx_done(uint32_t s, uint32_t c) { return 2152 + s * kMaxClasses + c; }
constexpr uint32_t tx_pub_total(uint32_t s) { return 2184 + s; }
constexpr uint32_t kTxFilledB = 2188;                          // ring B buffers handed over by the helper
constexpr uint32_t kTxRdoneB = 2189;                           // the helper has finished
constexpr uint32_t kHDrained = 2190;                           // (on the helper) ring B buffers the writer has sent
constexpr uint32_t tx_owed_k(uint32_t k) { return 2192 + k; }  // sum of tx_owed(k, *) (incremented after them)
static_assert(kHDrained < kCtrlWords);
// W(f, l, k)
constexpr uint32_t w_arrived(uint32_t c) { return c; }                                     // landed packets
constexpr uint32_t w_freed(uint32_t td, uint32_t c) { return 64 + td * kMaxClasses + c; }  // staging pulled by TX(td)
constexpr uint32_t w_flush_req(uint32_t td) { return 200 + td; }  // TX(td)'s reader is starving (KVD_ABL_HUNGRY)
// planner
constexpr uint32_t p_freed(uint32_t port) { return 64 + port; }  // staging pulled, port d*L+l
// Planners a core (KVD3=PPC=2): planner p on planner core p / 2, the BRISC (p even) or the NCRISC (p odd). The two
// share the core's control block and stage CB: the odd one's freed words follow the even one's, its staging slots
// follow the even one's 4 kMaxLinks ports (TX readers address a producer's by its index).
#ifndef KVD3_PPC
#define KVD3_PPC 1
#endif
constexpr uint32_t kPpc = KVD3_PPC;
static_assert(kPpc == 1 || kPpc == 2);
constexpr bool planner_second(uint32_t p) { return kPpc == 2 && (p & 1) != 0; }
#ifdef KVD3_PONW
// Planners on workers (KVD3=PONW=1): planner i on the NCRISC of worker core i (the worker on its BRISC, every class).
// The worker's control words are 0..15, 64..127 and 200..203, so the planner's freed words go at 224 and its scratch
// stays at words 256.. as on a planner core; its staging follows the worker's 4 G stage slots in the stage CB
// (KVD3_PONW_STAGE_OFF bytes, from the host).
static_assert(kPpc == 1, "PONW: one planner a core");
constexpr uint32_t kPonwFreed = 224;
constexpr uint32_t p_freed_of(uint32_t, uint32_t port) { return kPonwFreed + port; }
static_assert(kPonwFreed + 4 * kvd::kMaxLinks <= 256);
constexpr uint32_t planner_stage_off(uint32_t, uint32_t, uint32_t) { return KVD3_PONW_STAGE_OFF; }
#ifdef KVD3_PONW_SHARE
// (PONW=1: the planner's class-0 slots are the worker's own class-0 staging, unused by the worker, which stages classes
// >= 1 only: port q = d * L + l's slot s at the worker layout's (out direction d, class 0) slot l * pstage + s;
// L * pstage <= the workers' stage depth, from the host)
static_assert(KVD3_PONW_L * KVD3_PONW_PSTAGE <= KVD3_PONW_WSTAGE);
#endif
#else
constexpr uint32_t p_freed_of(uint32_t p, uint32_t port) {
    return p_freed(port) + (planner_second(p) ? 4 * kvd::kMaxLinks : 0);
}
static_assert(p_freed(4 * kvd::kMaxLinks) + 4 * kvd::kMaxLinks <= 128);  // (words 256.. are planner scratch)
constexpr uint32_t planner_stage_off(uint32_t p, uint32_t pstage, uint32_t sbytes) {
    return planner_second(p) ? 4 * kvd::kMaxLinks * pstage * sbytes : 0;
}
#endif

// TX send CB: kRing packet buffers (the reader fills, the writer sends), the credit snapshot, then kRing descriptors
// (worker, class, landing slot address, payload bytes).
#ifdef KVD_ABL_RING
constexpr uint32_t kRing = KVD_ABL_RING;
#else
constexpr uint32_t kRing = 8;
#endif
constexpr uint32_t kCreditBytes = kMaxK * kMaxClasses * 4;
// ring A buffers 0..kRing-1, ring B (LANES=2: the host defines KVD3_RINGS 2) kRing..2kRing-1; descriptors likewise
#ifndef KVD3_RINGS
#define KVD3_RINGS 2
#endif
constexpr uint32_t kRings = KVD3_RINGS;
constexpr uint32_t cred_l1(uint32_t send_l1, uint32_t sbytes) { return send_l1 + kRings * kRing * sbytes; }
constexpr uint32_t desc_l1(uint32_t send_l1, uint32_t sbytes) { return cred_l1(send_l1, sbytes) + kCreditBytes; }
constexpr uint32_t kMaxRing = 15;  // KVD_ABL_RING may set the ring up to this (streaming reads: transaction ids 1..15)
static_assert(kRing >= 1 && kRing <= kMaxRing);
// the send CB for `rings` rings of `ring` buffers (the host passes the ring depth and lane count it compiles with)
constexpr uint32_t send_cb_bytes(uint32_t sbytes, uint32_t ring, uint32_t rings) {
    return rings * ring * sbytes + kCreditBytes + rings * ring * 16 + 64;  // (+64: the kernels align the base up)
}

// planner p's class-0 staging slot s of port q = d * L + l, from the stage CB's base (TX readers and the planner)
#if defined(KVD3_PT_FH)
// (first-hop dealing: a producer core publishes to its own port only: pstage slots after the workers')
constexpr uint32_t planner_slot_off(uint32_t, uint32_t, uint32_t s, uint32_t, uint32_t sbytes) {
    return KVD3_PONW_STAGE_OFF + s * sbytes;
}
#elif defined(KVD3_PONW_SHARE)
constexpr uint32_t planner_slot_off(uint32_t, uint32_t q, uint32_t s, uint32_t pstage, uint32_t sbytes) {
    return ((q / KVD3_PONW_L) * KVD3_PONW_G * KVD3_PONW_WSTAGE + (q % KVD3_PONW_L) * pstage + s) * sbytes;
}
#else
constexpr uint32_t planner_slot_off(uint32_t p, uint32_t q, uint32_t s, uint32_t pstage, uint32_t sbytes) {
    return planner_stage_off(p, pstage, sbytes) + (q * pstage + s) * sbytes;  // (stage_offset(q, 0, s, 1, pstage))
}
#endif

// KVD3=WTRISC=1: the worker's CPU work on a landed slot (entry decode, turn / span routing, onward entry words, the
// gather page) runs on the core's TRISCs (kvd3_worker_trisc.cpp; class c on TRISC c % 3), which write a plan a landing
// slot (index pool_offset(c, s, pool, 1)) in the plan CB; the worker (BRISC / NCRISC) only moves rows over the NoC.
// Plan: header words [0] = the slot's packet number + 1 (written last; the worker zeroes it before the TRISCs'
// release), [1] END, [2] entries, [4..7] rows a port gets (capacity); then per row: meta (outs | out port o << (2 + 2
// o) | gather
// << 8), the outs' entry words 0 (up to 3), the gather page.
// KVD3=LEAF: [12..15] leaf rows a port gets; a row's meta bit 9 + o marks out o a leaf (its word: the page)
constexpr uint32_t kPlanHdrWords = 16, kPlanRowWords = 5;  // (KVD_STATS: [8] the TRISC saw it, [9] planned)
constexpr uint32_t kPlanLeafNeed = 12;
constexpr uint32_t plan_slot_bytes(uint32_t B) { return ((kPlanHdrWords + B * kPlanRowWords) * 4 + 15) & ~15u; }

// KVD3=RTRISC=1: the TX reader's choice on the TX core's TRISC (kvd3_txr_trisc.cpp): a command queue in L1
constexpr uint32_t kRqN = 16, kRqWords = 8, kRqHdrWords = 32, kRqProduced = 0, kRqConsumed = 16;
constexpr uint32_t rq_bytes() { return (kRqHdrWords + kRqN * kRqWords) * 4; }

// KVD_STATS latency stamps: a staging slot's publish time in its first spare word after the entries (the credit area,
// unused without KVD_ABL_PIGGY); histograms of cycles in 11 buckets, edges 0.25, 0.5, 1, ..., 128 us
#if defined(KVD_STATS) && !defined(KVD_ABL_PIGGY) && !defined(KVD_ABL_NOLAT)  // (NOLAT: smaller stats kernels)
#define KVD_LAT 1
#endif
inline uint32_t lat_bucket(uint32_t cy) {
    uint32_t b = 0;
    for (uint32_t edge = 337; b < 10 && cy >= edge; edge *= 2) {  // (0.25 us at 1.35 GHz)
        ++b;
    }
    return b;
}

// Producers of TX(d, l): planners 0..P-1, then W(f, l, k) at P + f * K + k.
constexpr uint32_t worker_producer(uint32_t P, uint32_t K, uint32_t f, uint32_t k) { return P + f * K + k; }

// Staging layout (workers and planners share one CB, the same address on both): slot s of (port q, class c) at
// ((q * G + c) * stage + s) * sbytes. Workers: q = out direction (0..3); planners: q = d * L + l, class 0.
// Per-class worker staging depth (KVD_ABL=STAGE1=n: class 1, fed by the class-0 landings; STAGE_HI=n: classes >= 5,
// little traffic); every other class `stage`. The host sizes the stage CB from the same rule.
#ifndef KVD_ABL_STAGE1
#define KVD3_STAGE1 0
#else
#define KVD3_STAGE1 KVD_ABL_STAGE1
#endif
#ifndef KVD_ABL_STAGE_HI
#define KVD3_STAGE_HI 0
#else
#define KVD3_STAGE_HI KVD_ABL_STAGE_HI
#endif
constexpr uint32_t stage_depth(uint32_t c, uint32_t stage) {
    return c == 1 && KVD3_STAGE1 != 0 ? KVD3_STAGE1 : (c >= 5 && KVD3_STAGE_HI != 0 ? KVD3_STAGE_HI : stage);
}
constexpr uint32_t stage_prefix(uint32_t c, uint32_t stage) {  // slots of classes 0..c-1 a port
    uint32_t n = 0;
    for (uint32_t j = 0; j < c; ++j) {
        n += stage_depth(j, stage);
    }
    return n;
}
constexpr uint32_t stage_offset(uint32_t q, uint32_t c, uint32_t s, uint32_t G, uint32_t stage, uint32_t sbytes) {
    if (KVD3_STAGE1 != 0 || KVD3_STAGE_HI != 0) {
        return (q * stage_prefix(G, stage) + stage_prefix(c, stage) + s) * sbytes;
    }
    return ((q * G + c) * stage + s) * sbytes;
}
// Landing pool layout (workers): class c has pool_depth(c) slots, class 0 first. KVD_ABL=POOL0=n: class 0 (the
// planners' traffic, most of a busy port's backlog) gets n slots, the other classes `pool`.
#ifdef KVD_ABL_POOL0
constexpr uint32_t kPool0 = KVD_ABL_POOL0;
#endif
constexpr uint32_t pool_depth(uint32_t c, uint32_t pool) {
#ifdef KVD_ABL_POOL0
    return c == 0 ? kPool0 : pool;
#else
    (void)c;
    return pool;
#endif
}
constexpr uint32_t pool_offset(uint32_t c, uint32_t s, uint32_t pool, uint32_t sbytes) {
#ifdef KVD_ABL_POOL0
    return (c == 0 ? s : kPool0 + (c - 1) * pool + s) * sbytes;
#else
    return (c * pool + s) * sbytes;
#endif
}

// KVD3=LEAF=1|2 (leaf rows): an onward copy whose next chip needs the row and forwards it nowhere (one hop left, no
// turn there) skips that chip's landing, pickup and gather: the sender's TX writes it straight into the chip's output
// page (fabric scatter writes, up to 4 rows a packet, no landing credit). The sending RISC stages leaves per out port
// in leaf slots (kLeafB rows: entry word 0 the destination page) in the workers' unused class-0 staging (PTRISC:
// planners stage their own); they publish them as pseudo-class G + wpar (tx_pub / tx_cls_pub / tx_done / w_freed as a
// class). After its last leaf packet a TX sends one flushed increment to the neighbour's W(f, l, 0) (kWLeafIn), which
// waits for it before it ends: the router's flush puts every earlier scatter write in the output first. LEAF=1: the own
// rows' first-hop leaves too (the origin routing); LEAF=2: relayed leaves only (depth >= 2).
#ifdef KVD3_LEAF
constexpr uint32_t kLeafB = KVD3_LEAF_B, kLeafStage = KVD3_LEAF_STAGE, kLeafMin = KVD3_LEAF_MIN;
constexpr uint32_t kLeafWs = KVD3_LEAF_WS;  // worker RISCs a core: pseudo-classes G .. G + kLeafWs - 1
constexpr uint32_t kWLeafIn = 208;          // (worker control word) the neighbour TX's leaf done
constexpr uint32_t kLeafRows = 4;           // rows a scatter packet (NOC_SCATTER_WRITE_MAX_CHUNKS)
constexpr uint32_t leaf_slot_bytes(uint32_t row_bytes) { return kvd::slot_bytes(kLeafB, row_bytes); }
// RISC r's leaf slot s of out port td: in the worker's class-0 staging of td (unused: workers stage classes >= 1)
constexpr uint32_t leaf_slot_off(
    uint32_t td, uint32_t r, uint32_t s, uint32_t G, uint32_t stage, uint32_t sbytes, uint32_t row_bytes) {
    return stage_offset(td, 0, 0, G, stage, sbytes) + (r * kLeafStage + s) * leaf_slot_bytes(row_bytes);
}
#endif
// A needed row's output page on any chip (uncompacted layout: the same page on every chip). One function: a compact
// layout (per-chip run bases and ranks) drops in here.
inline uint32_t out_page(uint32_t g, uint32_t N, uint32_t stripe, uint32_t owner_slot_rows) {
    return ((g / stripe) % N) * owner_slot_rows + (g / stripe / N) * stripe + g % stripe;
}

}  // namespace kvd3
