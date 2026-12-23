// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// GDDR6 page locality at one DRAM door (GDDR1, DESIGN §2.85): the time a BH GDDR controller loses when the request it
// serves next opens another row of a bank the request just served still holds. One function for reads and posted
// writes; shared by cost1d / cost2d / cost_bands / cost_rows / plan_sparse.
//
// What it prices: the penalty, in ns of GDDR time per request, on top of the channel's byte time (noc::door_read_cycles
// / wr_door_cyc keep the bytes, the per-request floor and the flits). Callers add penalty_ns x f (AICLK cycles).
// STATUS (probe 296529, 2026-12-19): the in-order adjacency charge below is REFUTED for cross-stream conflicts and is
// no longer charged; only the periodic own-stream bank-rate bound (b) remains (GDDR 291878 E). See DESIGN §2.85.
// Structure (as derived): requests leave the controller in door-arrival order (the reorder queue holds QUEUE_DEPTH 64 B words, so a
// request of >= 16 words has no other request to pick instead); the door interleaves its streams round robin, so the
// service k places back is another stream's head (k % s != 0) or the same stream k / s requests back. A service that
// hits a bank the previous k-th service left open on another row waits for precharge + activate:
//   T_conf = ACT -> ACT of the bank across the two requests
//          = max(tRC, tRCD + (t_bus - tBURST) + tRTP + tRP)                  (read: last RD -> PRE -> ACT)
//          = max(tRC, tRCDWR + (t_bus - tBURST) + WL + tBURST + tWR + tRP)   (write: last data + write recovery)
//   bubble_k = max(0, T_conf - k t_bus);   penalty = sum_k bubble_k p_k prod_{j<k} (1 - p_j)   (the nearest conflict
//   sets the wait). p_k is the probability the two requests k apart conflict (share a bank, differ in row), computed
//   exactly from the in-flight addresses: heads of two streams are independent and uniform over each stream's in-flight
//   window; a stream with itself, from its own sequence. With W = QUEUE_DEPTH / words >= 2 requests in the queue the
//   scheduler takes a non-conflicting one unless all W conflict: p -> p^W.
// Address map (bank-local byte address A, controller l_addr = A / 64, one BL16 word on the x32 channel): Rambus GDDR6
// Controller V2 UG 1.03 §8.7.2 (bank-group interleave: BG0 at l_addr[2]) with BH's clamshell x8 devices (SOC MAS Table
// 4: 16 Gbps, 2 x 16, clamshell -> 7 column bits, an 8 KB row per bank):
//   b6-7 col[1:0] | b8 BG0 | b9-13 col[6:2] | b14 BA0 | b15 BA1 | b16 BG1 | b17+ row.
// So the 16 banks repeat every 128 KB of bank-local address, a 2 KiB-aligned request touches the bank pair BG0 = 0 / 1
// of one row, and 16 KB of consecutive address is one row of one bank pair. Confirmed by GDDR 291878 E: a 64 B stream
// advancing 128 / 256 / 512 KB runs at 68 AICLK cycles a request at 1.35 GHz (50 ns ~ tRC 49), 64 KB at 34.6 (2 banks).
// Units: ns (GDDR time), bytes; door_locality_cycles converts with the AICLK f (GHz).
// Provenance of every constant: below. Nothing here is fitted.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace ttnn::experimental::prim::automatmul::noc::gddr {

// Samsung K4ZAF325BC (16 Gb GDDR6) datasheet rev 1.4 Table 101, 14 / 16 Gbps (SharePoint SOC / Vendor Docs / Samsung /
// Memory / GDDR6), ns. tCK 0.5 ns at 16 Gbps (CK = data rate / 8); a BL16 burst is 2 tCK = 1 ns on the x32 channel
// (64 B per ns = 64 GB/s, SOC MAS: 512 GB/s for 8 controllers).
inline constexpr double T_CK = 0.5;
inline constexpr double T_BURST = 2 * T_CK;  // tCCDS = tCCDL = 2 tCK at <= 16 Gbps
inline constexpr double T_RC = 49.0, T_RAS = 32.0, T_RCD_RD = 17.0, T_RCD_WR = 17.0, T_RP = 17.0, T_WR = 17.0;
inline constexpr double T_RTP = 2 * T_CK;   // tRTPL / tRTPS 2 tCK
inline constexpr double T_WTR = 9.0;        // tWTRL / tWTRS (write -> read turnaround; see door_mix_ns)
// WL: the write latency the controller programs (MR0 WLmrs). JESD250 allows 4..7 tCK; the BH MRISC value is not in any
// document found (bh-mrisc is NDA-only). 4 tCK, the smallest legal value, so the write penalty is a lower bound.
inline constexpr double WL_NS = 4 * T_CK;
// One controller word: a BL16 on the x32 channel (Rambus UG §8.7: every l_addr is one burst-aligned BL16).
inline constexpr int WORD_B = 64;
// The reorder queue's depth in words: Rambus GDDR6 regspec (sdram_regspec_top_customer, SOC / Vendor Docs / RAMBUS /
// GDDR6), AM_CTRLR_QUEUE_MIN resets to 0x1f, the queue's full level (the min tracker starts at the maximum). The BH
// configuration sheet itself was not found; this is the documented reset value.
inline constexpr int QUEUE_DEPTH = 31;

// The banks one request touches and the row it opens in each (bank index = BG1 BA1 BA0 BG0, bits 3..0).
struct BankRows {
    uint16_t mask = 0;
    std::array<uint32_t, 16> row{};
};
BankRows touched(uint64_t addr, uint32_t bytes);
// true when the two requests share a bank and open different rows in it
bool conflict(const BankRows& a, const BankRows& b);

// One stream at the door: the bank-local byte addresses of its requests in flight, in the order the door serves them
// (a reader's requests to this bank in issue order). Its head is uniform over this window.
struct DoorStream {
    std::vector<uint64_t> addr;
};

struct Locality {
    double t_bus_ns = 0;     // the request's words on the channel
    double t_conf_ns = 0;    // ACT -> ACT of one bank across two conflicting requests
    double p_other = 0;      // conflict probability, heads of two different streams
    double p_self1 = 0;      // conflict probability, a stream's consecutive requests
    int window = 1;          // requests the reorder queue holds (QUEUE_DEPTH / words, >= 1)
    double penalty_ns = 0;   // expected wait per request beyond t_bus
};
// The locality penalty of a door serving these streams round robin (requests of `bytes`, reads or posted writes).
// Exact and deterministic: an enumeration of the finite in-flight sets (O(K^2) in the distinct (banks, rows) keys).
Locality door_locality(const std::vector<DoorStream>& streams, uint32_t bytes, bool write);
// penalty in AICLK cycles at f GHz (the GDDR runs on its own clock)
double door_locality_cycles(const std::vector<DoorStream>& streams, uint32_t bytes, bool write, double f_ghz);

// The 1D interleaved weight read (il) at one bank: tt-metal's interleaved page p = kt Nt + nt sits in bank p % 8 at
// bank-local base + (p / 8) page_bytes. Each column nt with pages in `bank` is one stream (its reader issues the block's
// pages in kt order); `depth` = pages of one column in flight at the door (the block depth ibw: the reader issues its
// whole block at once and the door's unequal shares spread the heads over it, TINY9 295973).
std::vector<DoorStream> il_door_streams(uint32_t page_bytes, int Nt, int bank, int depth, uint64_t base = 0);
// Writes or reads spread evenly over n_rows distinct DRAM rows (e.g. NAT20's row-major block rows), one stream per
// row, the rows dealt round robin over the banks a request of `bytes` can start in (16 banks below 512 B, else the 8
// BG0 pairs) with the next 128 KB row set after each round. Cycles at f GHz.
double rows_locality_cycles(uint32_t bytes, int n_rows, bool write, double f_ghz);
// rows_locality_cycles by enumeration of its streams (the reference the closed form above must equal; offline checks)
double rows_locality_ref(uint32_t bytes, int n_rows, bool write, double f_ghz);
// NAT21: one request's words on the channel (ns) and the ACT -> ACT of one bank across two conflicting requests (ns),
// the T_conf above (exported for the row-major writes' busiest-bank term, cost2d::rm_bank_conflict_ns)
double t_bus_ns(uint32_t bytes);
double t_conf_ns(uint32_t bytes, bool write);
// Read <-> write turnaround when a fraction mix of a door's consecutive services change direction, ns per request:
// write -> read waits WL + tBURST + tWTR after the last write burst (datasheet); read -> write is bounded below by 0
// (tRTW needs the controller's CL, not documented). Not part of door_locality (the Rambus queue batches by direction).
double door_mix_ns(double mix);

}  // namespace ttnn::experimental::prim::automatmul::noc::gddr
