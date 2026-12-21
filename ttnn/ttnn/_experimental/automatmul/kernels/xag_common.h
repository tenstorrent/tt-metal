// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X1/X2 ring all-gather over the 1D fabric (QB2 1x4 ring, L links per neighbour pair), one worker core per (direction,
// link). Shared by xag_rd.cpp (NCRISC: DRAM reads into an L1 ring, `depth` packets in flight) and xag_wr.cpp (BRISC:
// fabric sends, gates).
//
// Data layout (die r): X = local slice [Mt, Ktl] tiles (DRAM interleaved), G = gathered [Mt, 4 Ktl] tiles in this die's
// K order: block 0 = own slice, 1 = slice r-1 (arrives from the backward neighbour's forward worker), 2 = slice r+1
// (from the forward neighbour's backward worker), 3 = slice r+2 (first half of each chunk's packets forwarded by r-1,
// second half by r+1). Weights are K-permuted per die to match (xag.permute_k).
//
// Tile order of a slice (X2): row chunks c = 0..NCH-1 (rows [R_c, R_c+1): the M chunks of a multi-program matmul, one
// chunk otherwise), inside a chunk K block by K block (W tiles wide), inside a K block row by row. Packets p of 2
// consecutive tiles; link l carries p = l (mod L). A worker's sequence is, chunk by chunk: A_c = its own-slice packets
// of chunk c (fwd: to block 1 of r+1, bwd: to block 2 of r-1), then B_c = its forwarded share of chunk c (fwd: the
// first half of the chunk's packets it received into block 1, to block 3 of r+1; bwd: the second half of block 2, to
// block 3 of r-1). Chunk 0 (the first program's rows) is therefore complete in G before any later chunk's packet is
// sent. Every packet is one (scatter) write; every CH-th, and the last of each segment, carries the atomic increment of
// the receiving worker's arrival counter (same core, same address, next die) by the packets since the previous one, so
// a worker's arrival count orders its link's packets in the neighbour's sequence (same structure on every die).
//
// Addressing (X2): a division-free cursor over (row, K block, column) advanced by the packet stride 2L per packet
// (the X1 form computed row / column with integer divisions by Mt W and W per tile, ~6 per tile with W = 12; the BH
// RISC-V divide is iterative). Slot and transaction-id counters wrap by compare, not modulo.
#pragma once
#include <stdint.h>
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"  // edm_to_local_chip_noc (X7 FAB_NOC)

namespace xag {

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr uint32_t Ktl = get_compile_time_arg_val(1);
constexpr uint32_t L = get_compile_time_arg_val(2);
constexpr uint32_t LINK = get_compile_time_arg_val(3);
constexpr uint32_t DIR = get_compile_time_arg_val(4);  // 0 forward (rank + 1), 1 backward (rank - 1)
constexpr uint32_t NSLOT = get_compile_time_arg_val(5);
constexpr uint32_t DEPTH = get_compile_time_arg_val(6);  // packets of reads in flight (<= 15: one trid each)
constexpr uint32_t MODE = get_compile_time_arg_val(7);  // bit0 local copy of X into G block 0, bit1 gates, bit2 L1 probe
constexpr uint32_t TB = get_compile_time_arg_val(8);  // tile bytes
constexpr uint32_t SEM_FILLED = get_compile_time_arg_val(9);  // program semaphore ids (this core's L1 words)
constexpr uint32_t SEM_FREED = get_compile_time_arg_val(10);
constexpr uint32_t NGATE = get_compile_time_arg_val(11);  // consumer cores (gates), mode bit1
constexpr uint32_t GATE_SEM_A = get_compile_time_arg_val(12);  // consumer semaphore id raised per K block of block 1/2
constexpr uint32_t GATE_SEM_B = get_compile_time_arg_val(13);  // ... when this worker's share of block 3 (chunk 0) lands
constexpr uint32_t PROBE_PKTS = get_compile_time_arg_val(14);  // mode bit2: packets per worker (L1 -> L1, no DRAM)
constexpr uint32_t RING_CB = get_compile_time_arg_val(15);  // the L1 ring (NSLOT x 2 tiles)
// packets per arrival increment: the router flushes its write pipeline before an increment (flush_write_to_noc_pipeline,
// ~0.25 us per flush measured, x1/CCL.md s3)
constexpr uint32_t CH = get_compile_time_arg_val(16);
// K block width of the tile order; with ILV the K blocks of slices 1 and 2 are interleaved in G
// ([own, s1 b0, s2 b0, s1 b1, ...], s3), the consumer's K order. Gate A is raised once per K block of chunk 0.
constexpr uint32_t W = get_compile_time_arg_val(17);
constexpr uint32_t ILV = get_compile_time_arg_val(18);
constexpr uint32_t NCH = get_compile_time_arg_val(19);  // row chunks (1..4)
constexpr uint32_t RE[5] = {0, get_compile_time_arg_val(20), get_compile_time_arg_val(21), get_compile_time_arg_val(22),
                            get_compile_time_arg_val(23)};  // chunk c = rows [RE[c], RE[c + 1]); RE[NCH] = Mt
// row strides and column offsets (tiles) of the source X and the destination G (AG: Ktl, 0, 4 Ktl, 0). RS mode (bit
// 12): X = this die's partial P (rows of XS tiles), the worker's half block at column XC0; G = the neighbour's receive
// buffer R (rows of GS tiles), the same half at column GC0; one segment (no forwarding), gate A raised once when all of
// this link's packets have landed (the step's matmul adds R at the end of its K loop: X2, xfused.py FusedRS).
constexpr uint32_t XS = get_compile_time_arg_val(24);
constexpr uint32_t XC0 = get_compile_time_arg_val(25);
constexpr uint32_t GS = get_compile_time_arg_val(26);
constexpr uint32_t GC0 = get_compile_time_arg_val(27);
constexpr bool RS = (get_compile_time_arg_val(7) & 4096) != 0;
constexpr uint32_t NKB = Ktl / W;
static_assert(Ktl % W == 0, "K blocks tile the slice");
static_assert(NCH >= 1 && NCH <= 4, "1..4 row chunks");

constexpr bool LOCAL_COPY = (MODE & 1) != 0;
constexpr bool GATES = (MODE & 2) != 0;
constexpr bool PROBE = (MODE & 4) != 0;
constexpr uint32_t T = Mt * Ktl;
// GCL3 (DESIGN.md 2.55): tiles per packet. 2 (default, every path before GCL3); XAG_TPP 1 for a float32 x (4096 B tiles:
// two exceed the payload; a 1-tile packet is a plain write, every CH-th fused with the increment); XAG_TPP 4 for an x of
// <= 1088 B tiles
// (bf8_b / bf4_b: 4 x 1088 = 4352 B, the fabric's payload): the packet count, which the workers' and routers' per-packet
// loops pay, halves with the bytes. The 4-tile packet is a plain 4-chunk scatter (the fused scatter + increment header
// carries 2 chunks: NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS); its arrival increment, when due, follows as its own
// flushed atomic-increment packet on the same channel (the sender ships it right after the data packet: the router
// processes a channel's packets in order and flushes its writes before the increment, as for the fused header).
#ifdef XAG_TPP
constexpr uint32_t TPP = XAG_TPP;
#else
constexpr uint32_t TPP = 2;
#endif
static_assert(TPP == 1 || TPP == 2 || TPP == 4, "1-, 2- or 4-tile packets");
static_assert(TPP == 2 || (!RS && !PROBE), "GCL3: the RS and probe modes keep 2-tile packets");
constexpr uint32_t PKT = TPP * TB;
// Ring slot (X2): [local-copy pages (4 TPP B) | destination pages (4 TPP B) | (TPP 4: the separate increment, 4 B) | pad
// | fabric packet header | payload (TPP tiles)]: the reader builds each packet's header in its slot, so the sender ships
// header and payload as one NoC write to the router's buffer slot (header first: the router's layout). POFF: payload
// offset (64 B aligned for the DRAM reads into it).
#ifdef XAG_F2D
// GCL9 (DESIGN.md 2.89): a 2D fabric's header (HybridMeshPacketHeader, 80-128 B by the mesh's route-map size) does not
// fit the 1D slot's 64 / 128 B; the host sizes the payload offset from the fabric's header size (64 B aligned)
constexpr uint32_t POFF = XAG_POFF;
static_assert(POFF % 64 == 0 && POFF >= sizeof(PACKET_HEADER_TYPE) + 4 * (2 * TPP + 1), "GCL9: 2D slot offset");
#else
constexpr uint32_t POFF = TPP <= 2 ? 64 : 128;
#endif
constexpr uint32_t SLOT = POFF + PKT;
constexpr uint32_t LC_DST = TPP;      // slot word of the first destination page
constexpr uint32_t LC_INC = 2 * TPP;  // TPP 4: slot word of the separate increment (0: none)
constexpr uint32_t BLK_OUT = DIR == 0 ? 1 : 2;  // own slice lands in this block at the neighbour
constexpr uint32_t BLK_FWD_SRC = DIR == 0 ? 1 : 2;  // block forwarded from (this die)
constexpr uint32_t BLK_FWD_DST = 3;

// this link's packets among slice packets p < bound
constexpr uint32_t link_count(uint32_t bound) { return bound > LINK ? (bound - LINK + L - 1) / L : 0; }
// Sub-blocks: the unit of the A / B alternation. ILV <= 1: a whole chunk (all its K blocks: A_c, then B_c); ILV = 2
// (X2 full interleave: slice 3 interleaved too, G = [own | s1 b0, s2 b0, s3 b0, s1 b1, ...]): one K block of a chunk,
// so each K block's forwarded share follows it at once and slice 3 lands K block by K block, like slices 1 and 2.
// Sub-block i = chunk i / SEGK, K blocks [(i % SEGK) NKB / SEGK, ...): consecutive in the tile order (chunk tile counts
// even: Ktl even and, for ILV = 2, chunk rows x W even, asserted by the host).
// The host may keep one sub-block per chunk under the ILV = 2 layout (CT arg 28 = 1: small S, where a wait for the
// neighbour's first forwarded packet per K block costs more than the early slice 3 gains); 0 = one per K block.
constexpr uint32_t SEGK_ARG = get_compile_time_arg_val(28);
constexpr uint32_t SEGK = ILV == 2 ? (SEGK_ARG ? SEGK_ARG : NKB) : 1;
static_assert(SEGK == 1 || SEGK == NKB, "one sub-block per chunk or per K block");
// RS mode, multi-phase program (X2): NPH_RS sub-blocks = phases, each the whole [Mt, Ktl] half block of that phase's
// partial, PHP pages further on in both the stacked source and the stacked R; before reading phase i the reader waits
// until the matmul's NWR writer cores have each raised SEM_WRITTEN i + 1 times (that phase's partial is in DRAM)
constexpr uint32_t NPH_RS = get_compile_time_arg_val(29);
constexpr uint32_t PHP = get_compile_time_arg_val(30);
constexpr uint32_t NWR = get_compile_time_arg_val(31);
constexpr uint32_t SEM_WRITTEN = SEM_FREED + 1;
// X3: RS mode, M-chunked plan: this program's rows start RS_OFF pages into both the stacked source and the stacked R
// (chunk c's phase k sits at rows mt0_c + k Mt_c, the writers' own layout: program_2d out rows mt0 + ..., batch stride
// Mt_c Nt)
constexpr uint32_t RS_OFF = get_compile_time_arg_val(32);
constexpr uint32_t NSUB = RS ? NPH_RS : NCH * SEGK;
constexpr uint32_t s_ch(uint32_t i) { return RS ? 0 : i / SEGK; }
constexpr uint32_t s_np(uint32_t i) { return RS ? Mt * Ktl / 2 : (RE[s_ch(i) + 1] - RE[s_ch(i)]) * (Ktl / SEGK) / TPP; }
constexpr uint32_t s_p0(uint32_t i) { return RS ? 0 : RE[s_ch(i)] * Ktl / TPP + (i % SEGK) * s_np(i); }
constexpr uint32_t s_na(uint32_t i) { return link_count(s_p0(i) + s_np(i)) - link_count(s_p0(i)); }
// received packets of sub-block i (in the A order) in its first half (forwarded by the forward worker)
#ifdef XAG_FSPLIT
// GCL13 (DESIGN.md 2.109, debug hook CCL_FSPLIT, the 4-die ring only): the forward chain carries XAG_FSPLIT / 256 of each
// sub-block's far-slice packets, the backward chain the rest (a slower direction forwards less)
#if defined(XAG_GEN) || defined(XAG_MC)
#error "XAG_FSPLIT: the 4-die ring's store-and-forward gather only"
#endif
static_assert(XAG_FSPLIT >= 1 && XAG_FSPLIT <= 255 && !RS && !PROBE, "GCL13: the 4-die ring's far split");
constexpr uint32_t s_split(uint32_t np) { return (np * XAG_FSPLIT + 255) / 256; }
#else
constexpr uint32_t s_split(uint32_t np) { return (np + 1) / 2; }
#endif
constexpr uint32_t s_nlow(uint32_t i) { return link_count(s_p0(i) + s_split(s_np(i))) - link_count(s_p0(i)); }
// this direction's half of sub-block i (ring: the last forward segment carries the forward half or the backward half)
constexpr uint32_t s_nh(uint32_t i) { return DIR == 0 ? s_nlow(i) : s_na(i) - s_nlow(i); }
constexpr uint32_t s_qb0(uint32_t i) { return DIR == 0 ? 0 : s_nlow(i); }  // first forwarded index into A_i

// GCL (2026-12-01): the segment structure of a worker, general in the group size and topology (XAG_GEN, set by the
// host for every group but the 4-die ring, whose values below are the defaults). Per sub-block a worker sends NSS
// segments: segment 0 (A) its own slice's packets of this link into the neighbour's G block DSTB[0], segment k >= 1
// (forward) the packets of its upstream neighbour's segment k - 1 (they landed in this die's G block SRCB[k]) into
// the neighbour's block DSTB[k]. On a ring of n dies NSS = n / 2 and the last forward segment carries half a
// sub-block (HALF: the forward worker the first half, the backward worker the second, so slice r + n / 2 arrives half
// from each side); on a line die r's forward worker sends r + 1 segments (r < n - 1; die n - 1 none) and its backward
// worker n - r (r > 0), no halves. NSR: the segments this worker receives per sub-block (its upstream neighbour's NSS).
#ifdef XAG_GEN
constexpr uint32_t NG = XAG_NG;
constexpr uint32_t NSS = XAG_NSS;
constexpr uint32_t NSR = XAG_NSR;
constexpr bool HALF = XAG_HALF != 0;
constexpr uint32_t DSTB[] = {XAG_DST};
constexpr uint32_t SRCB[] = {XAG_SRC};
static_assert(ILV == 2 && !RS && !PROBE, "the general gather runs the X2 full interleave");
#else
constexpr uint32_t NG = 4;
constexpr uint32_t NSS = (PROBE || RS) ? 1 : 2;
constexpr uint32_t NSR = NSS;
constexpr bool HALF = true;
constexpr uint32_t DSTB[] = {BLK_OUT, BLK_FWD_DST};
constexpr uint32_t SRCB[] = {0xff, BLK_FWD_SRC};
#endif
#ifdef XAG_NAT
// GCL2 (DESIGN.md 2.52): G in natural K order (slice s at columns [s Ktl, (s + 1) Ktl) of every row, the same pages on
// every die), for a weight read in place in its natural K order (the matmul's in0 / in1 readers map the ring K order
// onto it). Segment k of a worker's sequence carries one slice: the forward worker (DIR 0) its own slice, then the
// slices its upstream neighbours sent (rank - k); the backward worker rank + k. Source (this die's G) and destination
// (the neighbour's G) pages of a forwarded tile are therefore the same page.
static_assert(!RS && ILV == 2, "the natural G layout is the all-gather's, with the full interleave");
constexpr uint32_t NAT_RANK = XAG_RANK;
constexpr uint32_t nat_slice(uint32_t k) { return DIR == 0 ? (NAT_RANK + NG - k % NG) % NG : (NAT_RANK + k) % NG; }
#endif
// packets of segment k of sub-block i in a sequence of nseg segments, and of the whole sequence of sub-block i
constexpr uint32_t seg_np(uint32_t i, uint32_t k, uint32_t nseg) {
    return (HALF && k > 0 && k + 1 == nseg) ? s_nh(i) : s_na(i);
}
constexpr uint32_t s_cnt(uint32_t i, uint32_t nseg) {
    return nseg == 0 ? 0 : (HALF && nseg > 1 ? (nseg - 1) * s_na(i) + s_nh(i) : nseg * s_na(i));
}
// first sequence index of sub-block i's segments: sent (s_seq0) and received (r_seq0)
constexpr uint32_t s_seq0(uint32_t i) { return i == 0 ? 0 : s_seq0(i - 1) + s_cnt(i - 1, NSS); }
constexpr uint32_t r_seq0(uint32_t i) { return i == 0 ? 0 : r_seq0(i - 1) + s_cnt(i - 1, NSR); }
constexpr uint32_t NSEQ = PROBE ? PROBE_PKTS : s_seq0(NSUB);
#ifdef XAG_PEXP
constexpr uint32_t EXPECT = XAG_PEXP;  // X3 Ethernet probe: arrivals differ from sends (asymmetric per-die streams)
#else
constexpr uint32_t EXPECT = PROBE ? PROBE_PKTS : r_seq0(NSUB);  // arrivals on this worker (its neighbour's sends)
#endif
constexpr uint32_t SEQ1 = PROBE ? PROBE_PKTS : s_seq0(SEGK);  // end of chunk 0's segments (gate B, ILV <= 1)
constexpr uint32_t SEQ_PHB = PROBE ? PROBE_PKTS : s_na(0);  // first forwarded packet (profiler mark)
constexpr uint32_t PPB0 = (RE[1] - RE[0]) * W / TPP;  // chunk 0 packets per K block (Mt_0 W a multiple of TPP)
// GCL: the gate events of a general worker, in its arrival order: chunk 0's received segments, per K block (SEGK =
// NKB: sub-block i = K block i, its NSR segments in turn) or per segment (SEGK = 1: a full segment once per K block of
// it, the half segment NKB times when it has landed whole). Event e completes when the arrival count reaches ev_thr(e).
constexpr uint32_t NEV = NKB * NSR;
constexpr uint32_t NSR1 = NSR ? NSR : 1;  // (no event when NSR = 0)
constexpr uint32_t ev_thr(uint32_t e) {
    if (SEGK == NKB) {
        const uint32_t i = e / NSR1, k = e % NSR1;
        return r_seq0(i) + ((HALF && k > 0 && k + 1 == NSR) ? k * s_na(i) + s_nh(i) : (k + 1) * s_na(i));
    }
    const uint32_t k = e / NKB, kb = e % NKB;
    if (HALF && k > 0 && k + 1 == NSR) {
        return s_cnt(0, NSR);
    }
    return k * s_na(0) + link_count((kb + 1) * PPB0);
}

#ifdef XAG_MC
// GCL multicast gather (XAG_MC, with XAG_GEN; FusedAG on a group other than the 4-die ring): no store-and-forward. A
// worker sends only its own slice's link packets (NSS = 1), each as one fabric multicast to the next hops of its
// direction: the routers write it on every die in range (the same G address everywhere: G in absolute slice order,
// Cur::ga) and increment the same counter there, one global semaphore per source rank (MC_CNT[rank]: the arrivals of
// different sources never share a count). Ring of n: range n / 2 for the forward worker's first half of each
// sub-block's packets and n / 2 - 1 for the rest (backward: the other way round), so rank r + n / 2 gets one half from
// each side; line: range n - 1 - r forward, r backward. The receiver of direction d counts its NSR sources
// (distance 1..NSR upstream; MC_SRC their ranks), the farthest one a half on a ring (MC_FARHALF). Ready: one multicast
// increment to the opposite-direction worker of every die in range (MC_RR), which writes into this die.
constexpr uint32_t MC_RANK = XAG_RANK;
constexpr uint32_t MC_RA = XAG_RA, MC_RB = XAG_RB, MC_RR = XAG_RR;
constexpr uint32_t MC_SRC[] = {XAG_SRCR};
constexpr uint32_t MC_CNT[] = {XAG_CNT};
constexpr bool MC_FARHALF = XAG_FARHALF != 0;
static_assert(NSS <= 1, "a multicast worker sends its own slice only");
#ifdef XAG_F2D
// GCL9 (DESIGN.md 2.89): under a 2D fabric the multicast gather runs on lines only (one range per worker, its ready
// range the same): every header's map is built once, never per packet
static_assert(MC_RA == MC_RB && MC_RR == MC_RA, "GCL9: the 2D multicast gather is a line's");
#endif
#ifdef XAG_PACE
// GCL11 (DESIGN.md 2.90): the paced line multicast (xag_wr.cpp): a worker's own packet j waits until its farthest
// upstream source has landed j - PACE packets on this core's counter (one range per worker: a line)
constexpr uint32_t PACE = XAG_PACE;
static_assert(PACE >= 2 * CH, "GCL11: the lag covers two increment strides (an increment every CH packets)");
static_assert(MC_RA == MC_RB && MC_RR == MC_RA && !MC_FARHALF, "GCL11: pacing is a line's");
#endif
// GCL7 (DESIGN.md 2.83): 2- or 4-tile packets. A 2-tile packet's increment rides its fused header; a 4-tile packet's,
// when due, is its own multicast atomic-increment packet behind it on the same channel, with the data packet's range
// (xag_wr.cpp): every router on the path processes the channel in order and flushes its writes before the increment
static_assert(TPP == 2 || TPP == 4, "the multicast gather: 2- or 4-tile packets");
// packets of source k (0-based, by distance) per sub-block i on this link, and cumulative through sub-block i
constexpr uint32_t mc_cnt(uint32_t i, uint32_t k) { return (MC_FARHALF && k + 1 == NSR) ? s_nh(i) : s_na(i); }
constexpr uint32_t mc_cum(uint32_t i, uint32_t k) { return (i == 0 ? 0 : mc_cum(i - 1, k)) + mc_cnt(i, k); }
constexpr uint32_t mc_total(uint32_t k) { return NSUB == 0 ? 0 : mc_cum(NSUB - 1, k); }
// gate event e (the same order as ev_thr): (source, count on its counter that completes it)
struct McEv {
    uint32_t k, thr;
};
constexpr McEv mc_ev(uint32_t e) {
    if (SEGK == NKB) {
        return {e % NSR1, mc_cum(e / NSR1, e % NSR1)};
    }
    const uint32_t k = e / NKB, kb = e % NKB;
    if (MC_FARHALF && k + 1 == NSR) {
        return {k, mc_cnt(0, k)};
    }
    return {k, link_count((kb + 1) * PPB0)};
}
#endif

// DRAM-interleaved page address (8 banks), NoC `noc` coordinates
FORCE_INLINE uint64_t page_noc(uint32_t base, uint32_t page, uint8_t noc) {
    return get_noc_addr_from_bank_id<true>(page & 7u, base + (page >> 3) * TB, noc);
}

// X7: every NoC address carried in a fabric packet header is built for FAB_NOC, the NoC on which the receiving die's
// router issues that packet's writes and increments (tt-metal's edm_to_local_chip_noc = 1; the router itself
// static_asserts receiver_channel_local_write_noc_ids[0] == it). A DRAM page then resolves to its bank's NoC1 door
// (dram_bank_to_noc_xy[1], translated coordinates, the same table on every die), so remote writes enter each bank
// through the tile the die's own NoC1 traffic uses. With NoC 0 here (X1-X6) they entered on NoC1 through the NoC0
// door, the tile the die's NoC0 readers use: BH-100 (D2) and BH-76 (D1) (DESIGN.md §1.1, §2.17.X7). L1 targets
// (translated worker coordinates) give the same address on either NoC. Local traffic keeps noc_index.
constexpr uint8_t FAB_NOC = tt::tt_fabric::edm_to_local_chip_noc;
FORCE_INLINE uint64_t fab_page_noc(uint32_t base, uint32_t page) { return page_noc(base, page, FAB_NOC); }
#if defined(XAG_PK4) || defined(XAG_PK2)
// GCL11 (DESIGN.md 2.100): G in 4-tile super-pages (the host allocates it interleaved with 4 TB pages): page p is tile
// p & 3 of super-page p >> 2 (bank (p >> 2) & 7, offset (p >> 5) 4 TB), so a 4-tile packet's 4 consecutive pages are one
// contiguous write to one bank: the routers deliver it as one NoC write, not a 4-chunk scatter (a 2D hop's receiver
// pays ~30 cycles per packet for the scatter's chunks, test_tt_fabric 297328).
// GCL12 (DESIGN.md 2.100): XAG_PK2, G in 2-tile pages (2 TB): page p is tile p & 1 of page p >> 1 (bank (p >> 1) & 7,
// offset (p >> 4) 2 TB). Where a 4-tile packet's tiles are not consecutive pages of one row (K block % 4 != 0: the
// packet wraps to the next row), they are two page-aligned pairs: the K block, the slice width and the row width even,
// every packet starts at an even column, so tiles (0, 1) and (2, 3) each sit in one row at an even page: a 2-chunk
// scatter, which a 2D hop delivers at a plain write's cost (297328: 2 x 2048 B 229.6 / 232.1 vs 4096 B 230.0 / 232.4)
#ifdef XAG_PK4
constexpr uint32_t PKG = 4;
#else
constexpr uint32_t PKG = 2;
static_assert(W % 2 == 0 && Ktl % 2 == 0 && GS % 2 == 0 && XS % 2 == 0, "XAG_PK2: pairs never straddle a row");
#endif
static_assert(TPP == 4, "XAG_PK4 / XAG_PK2: 4-tile packets");
constexpr uint32_t PKG_SH = PKG == 4 ? 2 : 1;
FORCE_INLINE uint32_t pk_bank(uint32_t page) { return (page >> PKG_SH) & 7u; }
FORCE_INLINE uint32_t pk_off(uint32_t base, uint32_t page) {
    return base + (page >> (PKG_SH + 3)) * (PKG * TB) + (page & (PKG - 1)) * TB;
}
FORCE_INLINE uint64_t pk_page_noc(uint32_t base, uint32_t page, uint8_t noc) {
    return get_noc_addr_from_bank_id<true>(pk_bank(page), pk_off(base, page), noc);
}
#endif

#ifdef XAG_F2D
// GCL9 (DESIGN.md 2.89): the 2D fabric (FABRIC_2D, the 2D tori). Its packet header carries a [Y | X] action map, not
// a hop count: to_chip_unicast / to_chip_multicast are no-ops there, so every header this worker sends gets its route
// here once (the per-packet code rewrites only the NoC command fields, which the map does not overlap). XAG_F2D_DIR:
// the eth direction (0 E, 1 W, 2 N, 3 S) of this worker's neighbour (the fabric connection's direction); f2d_chip /
// f2d_mesh: that neighbour's fabric node (runtime args: the same binary on every group of the axis). range 0: one hop
// to the neighbour (the routing table's widen); range > 0: a multicast of `range` hops in that direction from this
// chip (the line multicast gather: every chip of a group lies on one axis, so the route has one dimension and the
// dimension order is trivial)
constexpr uint32_t F2D_DIR = XAG_F2D_DIR;
static_assert(F2D_DIR < 4, "GCL9: a cardinal direction");
FORCE_INLINE void f2d_route(volatile PACKET_HEADER_TYPE* h, uint32_t chip, uint32_t mesh, uint32_t range) {
    auto* hh = reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::HybridMeshPacketHeader*>(h);
    if (range == 0) {
        tt::tt_fabric::fabric_set_unicast_route(hh, static_cast<uint16_t>(chip), static_cast<uint16_t>(mesh));
    } else {
        const uint16_t r = static_cast<uint16_t>(range);
        tt::tt_fabric::fabric_set_mcast_route(hh, static_cast<uint16_t>(chip), static_cast<uint16_t>(mesh),
                                              F2D_DIR == 0 ? r : 0, F2D_DIR == 1 ? r : 0, F2D_DIR == 2 ? r : 0,
                                              F2D_DIR == 3 ? r : 0);
    }
}
// a routed header copied whole (the map encode, a table walk, runs once per worker, not once per header)
FORCE_INLINE void f2d_copy(volatile PACKET_HEADER_TYPE* dst, const volatile PACKET_HEADER_TYPE* src) {
    static_assert(sizeof(PACKET_HEADER_TYPE) % 4 == 0, "GCL9: whole words");
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    auto* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src);
    for (uint32_t i = 0; i < sizeof(PACKET_HEADER_TYPE) / 4; ++i) {
        d[i] = s[i];
    }
}
#endif

// position in the tile order, kept as (row, K block, column) with row offsets in X and G; advanced without division
struct Cur {
    uint32_t c, r, rk, r4, kbw, rlo, rhi;
    // tile t of chunk ch (divisions: once per segment)
    FORCE_INLINE void set(uint32_t ch, uint32_t t) {
        rlo = RE[ch];
        rhi = RE[ch + 1];
        const uint32_t mc = rhi - rlo;
        const uint32_t tt = t - rlo * Ktl;
        const uint32_t kb = tt / (mc * W), w = tt % (mc * W);
        r = rlo + w / W;
        c = w % W;
        rk = r * XS;
        r4 = r * GS;
        kbw = kb * W;
    }
    FORCE_INLINE void adv(uint32_t n) {
        c += n;
        while (c >= W) {
            c -= W;
            ++r;
            rk += XS;
            r4 += GS;
            if (r == rhi) {
                r = rlo;
                rk = rlo * XS;
                r4 = rlo * GS;
                kbw += W;
            }
        }
    }
    FORCE_INLINE uint32_t xp() const { return rk + XC0 + kbw + c; }
    // GCL multicast: slice s's page in G's absolute order (row of NG slices, gather K blocks of all slices in turn)
    FORCE_INLINE uint32_t ga(uint32_t s) const { return r4 + NG * kbw + s * W + c; }
    // GCL2 natural G (XAG_NAT): slice s's page in natural K order
    FORCE_INLINE uint32_t gn(uint32_t s) const { return r4 + s * Ktl + kbw + c; }
    FORCE_INLINE uint32_t gp(uint32_t b) const {
        if constexpr (RS) {
            return r4 + GC0 + kbw + c;
        }
        if constexpr (ILV == 2) {
            return b == 0 ? r4 + kbw + c : r4 + Ktl + (NG - 1) * kbw + (b - 1) * W + c;
        }
        return (ILV && (b == 1 || b == 2)) ? r4 + Ktl + 2 * kbw + (b - 1) * W + c : r4 + b * Ktl + kbw + c;
    }
};

#ifdef XAG_MC
// GCL7 (DESIGN.md 2.83): a multicast packet's G page, the same on every die in range: the natural G (XAG_NAT, a weight
// read in place in its natural K order) holds slice s at columns [s Ktl, (s + 1) Ktl); the absolute G (a prepared
// weight) interleaves the slices' K blocks
FORCE_INLINE uint32_t mc_page(const Cur& c) {
#ifdef XAG_NAT
    return c.gn(MC_RANK);
#else
    return c.ga(MC_RANK);
#endif
}
#endif

// segment k of sub-block i in this worker's sequence (k = 0: A, own slice; k >= 1: forward)
struct Seg {
    uint32_t n;       // packets
    uint32_t p0;      // first slice packet
    uint32_t src;     // 0xff: X, else G block
    uint32_t dst;     // G block at the receiver
    uint32_t need0;   // forward: arrivals needed before its first packet can be read (+1 per packet); 0 for A
};
FORCE_INLINE Seg segment(uint32_t i, uint32_t k) {
    // first slice packet of this link in sub-block i
    const uint32_t p0 = s_p0(i);
    const uint32_t pa = p0 + ((LINK + L - p0 % L) % L);
    if (k == 0) {
        return {s_na(i), pa, 0xff, DSTB[0], 0};
    }
    // the upstream neighbour's segment k - 1 (full: only a sequence's last segment is a half) landed in SRCB[k]
    const bool h = HALF && k + 1 == NSS;
    const uint32_t q0 = h ? s_qb0(i) : 0;
    return {h ? s_nh(i) : s_na(i), pa + q0 * L, SRCB[k], DSTB[k], r_seq0(i) + (k - 1) * s_na(i) + q0 + 1};
}

}  // namespace xag
