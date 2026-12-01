// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X4 decoupled reduce-scatter (FusedRSD, _ccl.py): the matmul computes the 4 ring steps' partials as phases and writes
// every one (stacked P [4 S, Nb] in DRAM) without waiting for anything; the RS workers do the reduction.
// Packets are bank pairs: tiles g and g + 8 of a phase block's row-major tile order (interleaved pages: the same DRAM
// bank, adjacent 2 KB pages), so every packet is ONE 4 KB read of P, one of R, one 4 KB fabric write and (stage 3)
// one 4 KB output write. Index g = 16 m + i (i < 8) pairs with g + 8; i < 4 is the forward direction's (the block's
// columns c with c % 8 < 4: _ccl.rsd_runs computes those positions from block a and the others from block b, so the
// forward chain carries one block's c % 8 < 4 columns and the backward chain the other's c % 8 >= 4), and the
// direction's 4 values of i are dealt to its L links in turn. Needs NBT % 8 == 0 and Mt NBT % 16 == 0.
// Stage k of worker (d, l) on die r:
//   k = 0      read P_0's pair, copy (TRISC), send to the neighbour's R_0
//   k = 1, 2   wait for the neighbour's stage k - 1 packet (arrival counter), read R_{k-1} and P_k, add (TRISC), send
//              to the neighbour's R_k
//   k = 3      read R_2 and P_3, add, write the output (this die's own block: the sum of all 4 dies' partials)
// The neighbour's stage-k packet i lands in R_k at the same position as this die's pair i (the step order of
// _ccl.step_blocks makes block (r, k)'s part the neighbour's block (r + 1, k + 1)'s), so each worker's arrivals are
// exactly the packets its next stage needs, in order: stage k packet i waits for (k - 1) n + i + 1 arrivals.
// Nothing waits on the matmul except a stage's first read (the phase's writers have raised WRITTEN), and the matmul
// waits on nothing: the reduction runs beside it (DESIGN.md §2.17.X4).
// Compile-time args (all three kernels):
//   0 Mt (rows of this program), 1 HW (unused: Nbt / 2), 2 L, 3 LINK, 4 DIR, 5 NBT (row stride of P / R / out),
//   6 PHP (pages per phase of the stacked P / R), 7 RS_OFF (first page of this program's rows), 8 NWR (writer cores),
//   9 CH (packets per arrival increment), 10 DEPTH (packets of reads in flight), 11 SEM_WRITTEN (program semaphore),
//   12 cb_p, 13 cb_r, 14 cb_o, 15 TB, 16 NSP (cb_p / cb_r slots, packets), 17 NSO (cb_o slots, packets), 18 NST (stages)
#pragma once
#include <stdint.h>

namespace xrd {

constexpr uint32_t Mt = get_compile_time_arg_val(0);
constexpr uint32_t HW = get_compile_time_arg_val(1);
constexpr uint32_t L = get_compile_time_arg_val(2);
constexpr uint32_t LINK = get_compile_time_arg_val(3);
constexpr uint32_t DIR = get_compile_time_arg_val(4);
constexpr uint32_t NBT = get_compile_time_arg_val(5);
constexpr uint32_t PHP = get_compile_time_arg_val(6);
constexpr uint32_t RS_OFF = get_compile_time_arg_val(7);
constexpr uint32_t NWR = get_compile_time_arg_val(8);
constexpr uint32_t CH = get_compile_time_arg_val(9);
constexpr uint32_t DEPTH = get_compile_time_arg_val(10);
constexpr uint32_t SEM_WRITTEN = get_compile_time_arg_val(11);
constexpr uint32_t CB_P = get_compile_time_arg_val(12);
constexpr uint32_t CB_R = get_compile_time_arg_val(13);
constexpr uint32_t CB_O = get_compile_time_arg_val(14);
constexpr uint32_t TB = get_compile_time_arg_val(15);
constexpr uint32_t NSP = get_compile_time_arg_val(16);
constexpr uint32_t NSO = get_compile_time_arg_val(17);
constexpr uint32_t NST = get_compile_time_arg_val(18);
// X4 finisher split: this core runs stages [K0, K1). Worker cores: [0, 3) (every stage sends; stage 2's arrivals go
// to the neighbour's finisher), finisher cores: [3, 4) (read R_2 + P_3, add, write the output; no fabric). ARR0: the
// first stage whose input arrives on this core's counter (worker 1, finisher 3). Without finishers: [0, 4), ARR0 1.
constexpr uint32_t K0 = get_compile_time_arg_val(19);
constexpr uint32_t K1 = get_compile_time_arg_val(20);
constexpr bool FIN = get_compile_time_arg_val(21) != 0;  // this core writes the output (its last stage)
constexpr uint32_t ARR0 = get_compile_time_arg_val(22);
constexpr bool SPLIT = get_compile_time_arg_val(23) != 0;  // finishers exist: stage NST - 2 sends to them
constexpr uint32_t PKT = 2 * TB;
constexpr uint32_t NB16 = Mt * NBT / 16;  // blocks of 16 tiles (8 pairs) per phase
constexpr uint32_t N = NB16 * (4 / L);   // this link's pairs per stage
static_assert(NBT % 8 == 0 && (Mt * NBT) % 16 == 0, "bank pairs tile the phase block");
// packets per group: the reader's reads / pushes and the compute's Dst calls go B packets at a time (X4 slack probes:
// with one packet per step the reader's loop bound at ~0.16 us per packet, its CB and trid bookkeeping per packet)
#ifndef XRD_B
#define XRD_B 4
#endif
constexpr uint32_t B = (N % XRD_B == 0) ? XRD_B : ((N % 2 == 0) ? 2 : 1);
static_assert(L == 1 || L == 2 || L == 4, "a direction's 4 pair lanes over L links");
static_assert(DEPTH >= 1 && DEPTH <= NSP, "packets of reads in flight fit the CB (one trid per group of B: <= 15 groups)");
static_assert(NST >= 1 && NST <= 8, "1..8 stages (GCL: one per die of the ring)");
static_assert(K0 < K1 && K1 <= NST, "stage range");

#ifdef XRD_DATAFLOW
// X4 wait accounting (host AMM_XRD_ACCT=1 -> XRD_ACCT): cycles each RISC spends blocked per stage, emitted as profiler
// data at the stage end, so a stage's per-packet time splits into this RISC's own work and its waits on the others
#ifdef XRD_ACCT
FORCE_INLINE uint32_t xclk() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#define XWAIT(acc, stmt)               \
    {                                  \
        const uint32_t t0_ = xclk();   \
        stmt;                          \
        acc += xclk() - t0_;           \
    }
#else
#define XWAIT(acc, stmt) stmt;
#endif
#endif
#ifdef XRD_DATAFLOW  // the reader / sender (the compute kernel shares only the constants)
// DRAM-interleaved page (8 banks), NoC `noc` coordinates
FORCE_INLINE uint64_t page_noc(uint32_t base, uint32_t page, uint8_t noc) {
    return get_noc_addr_from_bank_id<true>(page & 7u, base + (page >> 3) * TB, noc);
}

// this link's pairs in order: index g = 16 m + 4 DIR + j of the pair's first tile (the second is g + 8). In block m the
// link takes the lanes j = (LINK + m) mod L, + L, ... (< 4): the lane fixes the DRAM bank (g mod 8), so rotating the
// lanes over the links block by block spreads each worker's reads over its direction's 4 banks instead of 4 / L
// (X4: with fixed lanes a worker read 2 banks only, and its read stream capped at ~41 GB/s)
struct Cur {
    uint32_t g, j, m0;  // pair index, lane, first lane of the current block
    FORCE_INLINE void set() {
        j = LINK;
        m0 = LINK;
        g = 4 * DIR + j;
    }
    FORCE_INLINE void adv() {
        j += L;
        g += L;
        if (j >= 4) {
            // next block of 16: its first lane is (LINK + m + 1) mod L
            m0 = m0 + 1 == L ? 0 : m0 + 1;
            g += 16 - j + m0;
            j = m0;
        }
    }
    FORCE_INLINE uint32_t pg() const { return g; }  // page of the pair's first tile within one phase
};
#endif

}  // namespace xrd
