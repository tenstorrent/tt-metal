// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_cumsum compute — block operation `scan_block` of the three regimes (op "sum"; float32 / bfloat16 / int32 / bool
// x into a float32 / bfloat16 / integer result, Refinements 4-5: see Numerics), selected by the compile-time arg
// `regime` (op_design.md -> Blocking Model -> Regimes):
//   kRegimeRows    `stream_rows`    dim last:        rows of tiles, the scan along tile rows (transposed, below);
//   kRegimeColumns `stream_columns` dim second-last: columns of tiles, the scan down tile columns (Refinement 2);
//   kRegimeOuter   `stream_outer`   an earlier dim:  tile positions, an elementwise scan over whole tiles (Refinement
//   2);
//   kRegimeRowSplit `row_split_exchange` dim last: one resident W chunk of a row of tiles per core, local scan +
//   cross-core offset (Refinement 3).
// Each regime is its own compute build (if constexpr): adding one never touches another's code.
//
// ---- stream_rows ----
// Per tile (all in the fp32 DEST, nothing through srcA/srcB):
//   unpack-to-dest (cb_input_tiles is tagged UnpackToDestFp32: exact fp32)
//   -> transpose_dest<32-bit, faces=false>: each 16x16 face transposed in place, the faces NOT swapped (perf round 1:
//      x column c of x rows 0-15 / 16-31 then sits in face 0 / 2 (c < 16) or 1 / 3 (c >= 16), row c % 16, and the scan
//      loads it from there: the same 32 values into the same lanes as a full transpose, so every lane runs the same
//      adds in the same order; bfloat16 x gets this transpose from the unpacker instead, see RowScanStage)
//   -> compensated row scan on the SFPU (per lane: p += T[c]; T[c] = hi + (lo + p); tile end: two-sum (hi, lo) += p)
//   -> [W-edge tile only] zero T rows >= w_tail      (x's padding columns, while the tile is still transposed)
//   -> transpose_dest<32-bit, faces=false>   (back to x's layout)
//   -> [H-edge tile only] zero x rows >= h_tail      (x's padding rows, i.e. SFPU lanes >= h_tail)
//   -> pack fp32 into cb_output_tiles.
//
// Non-aligned x (Refinement 1). x's tile padding never reaches a valid result without any input masking: along the
// scan the padding columns come after the valid ones (and the carry restarts at the next row of tiles), and across
// it each padding row is its own SFPU lane. Only the OUTPUT padding needs work, and it is written as zeros by
// selection (stores of 0 / a lane-masked move of 0, never a 0/1 multiply: NaN x 0 = NaN): see zero_rows_from. Both
// passes are compile-time variants (w_tail / h_tail < 32) that touch edge tiles only, so the tile-aligned variant
// compiles to the Phase 0 code.
//
// Realization (op_design.md -> Block Operation Realization, row 2): eltwise_chain with CopyTile + one custom DEST
// element (TransposeScanTranspose: the design's TransposeDest32 / ScanRowsCompensated / TransposeDest32 fused, see
// its comment) + PackTile. The chain owns the DEST windows (<= DEST_AUTO_LIMIT
// tiles per acquire), the per-element inits and the copy/pack calls; the block's CB lifecycle is caller-managed
// (WaitPolicy/PopPolicy/ReservePolicy/PushPolicy::None): one wait/pop and one reserve/push of the NOMINAL block_tiles
// per block, as the design's ring-closure cap requires.
//
// Raw-LLK pieces and why (design "Helpers considered and rejected"):
//  - transpose: no kernel_lib helper wraps transpose_dest; transpose-on-unpack (copy_init(cb, transpose)) goes
//    through srcA and truncates fp32 to tf32. Wrapped as a custom UnaryOp chain element.
//  - row scan: cumsum_tile carries ONE plain float32 running sum (fails the flat top-p rows: 11.5 units vs a bound
//    of 2) and its first=true clears LREG4-7, so a compensated carry cannot survive it. Written here as TTI SFPU code
//    on fixed registers (template: ckernel_sfpu_cumsum.h), wrapped as a custom UnaryOp chain element.
//  - row split fold, float sums (perf round 2, measured): the band step is recorded once into the SFPU replay buffer
//    (load_replay_buf, slots 0-10) with ADDR_MOD_6 (dest += 4) stepping the bands, and replayed once per band
//    (fold_fast_bands, inside the FoldBands chain element): no kernel_lib helper records or replays SFPU instruction
//    sequences (capability). Measured bit-identical; (32, 4096) float32 7.92 -> 7.08 us, (96, 1024) bfloat16 5.38 ->
//    5.19 (~19 instead of ~28 cycles per band). Do not replace it with the per-band TTI stream (fold_slot).
//
// Scan state lives in SFPU LREG4-7 across tiles, DEST windows, chain calls and blocks of the same row of tiles:
//   row form (between a pair of SFPTRANSPs): LREG4 = p (in-tile prefix), LREG5 = hi, LREG6 = lo, LREG7 = scratch.
//   An integer result (Refinement 5) scans with wrapping int32 adds: p (LREG4) is the whole carry, kept across tiles
//   (no tile-end step), LREG5-7 stay 0; the offset of the row split is H (LREG5) alone.
// The only other SFPU code between a row's scan calls is the padding pass (zero_rows_from), pinned to LREG0-2 with
// no init of its own (mechanism cap); the transposes are FPU MOVs; copy/pack do not touch LREGs.
// The SFPU init (config reg, ADDR_MOD_7, counters) does not touch LREG4-7.
//
// Init ownership: the kernel emits the chain's whole setup once (copy_init, then the fused element's
// transpose_dest_init + SFPU init) and calls the chain with InitReconfigOwner::Caller, so no chain call (one per
// block) re-emits it. transpose_dest_init reprograms the math MOP / ADDR_MOD_0..3 after copy_init; that is safe here
// because a 32-bit unpack-to-dest copy_tile runs no math MOP (llk_math_eltwise_unary_datacopy.h: the unpack_to_dest &&
// 32-bit path only sets the dest address and clears zero flags). bfloat16 x (Refinement 4) copies through srcA on the
// datacopy MOP, so its row-scan stages re-own both inits per tile instead (RowScanStage, kReownInits).
//
// ---- stream_columns (Refinement 2) ----
// The same scan primitive with no transposes: at rest, the SFPU's row form already walks DEST rows (x rows) with one
// lane per x column, so the scan runs down the tile's 32 rows and the (hi, lo) carry of the 32 columns of the current
// column of tiles stays in LREG4-7 from tile to tile (reset at the first tile of each column of tiles). The block is
// whole columns of tiles when a column fits BLOCK_TILES_MAX, else an H-segment of one column; compute walks it one
// column at a time (the reader lands it column-major). Padding: x rows >= h_tail come after the valid rows along the
// scan (the carry restarts at the next column), x columns >= w_tail are their own lanes; the OUTPUT padding is zeroed
// by selection: rows >= h_tail on a column's last tile (zero_rows_from), columns >= w_tail on every tile of a matrix's
// last column of tiles (zero_cols_from). Same init ownership as stream_rows, minus transpose_dest_init.
//
// ---- row_split_exchange (Refinement 3) ----
// The row of tiles is split into K chunks over K cores (op_design.md, "Tensix-to-Tensix contract of
// row_split_exchange"); this core holds chunk k. The same per-tile scan contract, split in two passes around the
// exchange, with the chunk resident in L1 (cb_local_prefix) between them:
//   pass A (RowStage::LocalScan): unpack -> transpose_dest -> compensated scan from (hi, lo) = (0, 0); the local prefix
//     is packed still transposed (T form) into cb_local_prefix, so the offset add needs no transposes of its own.
//   export (k < K - 1): the chunk's final carry (hi, lo) leaves as a 256 B band: the state is brought to row form and
//     HI / LO are stored to SFPU addresses 0 / 2 of a DEST tile (bytes [0, 256) of the packed tile in cb_state_band);
//     the reader sends it to slot k of the row root's gather buffer (the writer until Refinement 6).
//   fold (k > 0): the row's bands arrive in cb_totals_gather (16 per tile, slot j at SFPU address 4j, row form). Bands
//     0..k-1 fold into the offset (H, L), kept in LREG5 / LREG6, with the compensated step (two-sum of H and hi_j, L +=
//     lo_j + e; L = 0 where H is not finite, once after the last band), then the state is brought to rest form. Perf
//     round 2: the float sum's band step is a software-pipelined 11-instruction body issued from the replay buffer
//     (fold_fast_bands; bit-identical to the per-band fold_slot).
//   pass B (RowStage::OffsetAdd): unpack the local prefix (T form) -> out = H + (L + t) per element, by the same
//   row-form
//     walk as the scan (the offset is one LREG per x row there) -> W padding zeroed (T rows >= w_tail) ->
//     transpose_dest back -> H padding zeroed (lanes >= h_tail) -> pack into cb_output_tiles. Chunk 0 adds nothing.
// The offset lives in LREG4-7 for the whole of pass B; the edge passes keep to LREG0-2 (mechanism cap), and every
// init between the passes (copy_init, transpose_dest_init, the SFPU init) leaves LREG4-7 alone.

// ---- stream_outer (Refinement 2) ----
// Tile position (o, i) of x viewed as (outer_lead, D, inner) tiles is its own elementwise scan along d: 1024
// independent compensated sums. A block is block_units tile positions x block_scan steps of d, landed step-major
// (slot s * units_valid + r); compute walks it step by step, one chain call per step over the block's positions
// (TileAddressing::Offset into the block window). The per-element carry (hi, lo) lives in L1: cb_carry_hi /
// cb_carry_lo, one tile per position, compute -> compute, streamed per tile in FIFO order (each step pops a position's
// carry tile before it pushes the next one, so a capacity of block_units tiles each closes the ring). Per tile, in
// DEST: x (D0), hi (D1), lo (D2) -> SFPU two-sum (outer_two_sum_face: s = hi + x, e = two-sum error, lo += e, lo = 0
// where s is not finite, out = s + lo) -> pack out (D0), hi (D1), lo (D2). Step 0 has no carry in (out = x, hi = x, lo
// = 0) and the last step no carry out. x's padding positions scan among themselves into the output's padding, which is
// zeroed by selection on edge positions (zero_rows_from / zero_cols_from on D0). No register state survives a tile
// here, so this regime is free of the LREG4-7 cap; its chain is InitReconfigOwner::Chain (two srcA CBs: x and the
// carry).
//
// ---- Stage zones (MaybeDeviceZoneScope, permanent; ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp) ----
// Phases (recorded on all three TRISCs): cmp_scan (stream_rows / stream_columns), cmp_outer (stream_outer), and for the
// row split cmp_passA, cmp_lane_offsets (row0_compact), cmp_export, cmp_fold, cmp_lane_fold (row0_compact), cmp_passB.
// Waits are zoned only on the thread that can block on them, so they do not burn markers elsewhere: cmp_wait_in
// (unpack: the block's input has not arrived = starved by the reader), cmp_reserve_out (pack: no room in the output =
// back-pressure from the writer), cmp_wait_gather (unpack: the row's bands have not arrived = the exchange). A phase
// zone minus its wait zones is the phase's payload (plus, on math and pack, hardware stalls behind unpack).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common_globals.h"
#include "api/compute/transpose_dest.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_cumsum_alt_noc.hpp"
#include "aten_cumsum_args.hpp"

#ifdef TRISC_MATH
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t kTileExtent = 32;  // rows / columns of a tile; an edge tail of kTileExtent means "no padding"
// row_split_exchange: 256 B (hi, lo) bands per fp32 gather tile; slot j at SFPU address 4j (bytes [256j, 256j + 256)).
constexpr uint32_t kBandsPerTile = 16;

// Regime ids (compile-time arg `regime`; aten_cumsum_args.hpp, shared with the program factory).
constexpr uint32_t kRegimeRows = aten_cumsum::regime::ROWS;
constexpr uint32_t kRegimeColumns = aten_cumsum::regime::COLUMNS;
constexpr uint32_t kRegimeOuter = aten_cumsum::regime::OUTER;
constexpr uint32_t kRegimeRowSplit = aten_cumsum::regime::ROW_SPLIT;

// Narrow integer results (compile-time arg `narrow`; aten_cumsum_args.hpp, Refinement 5).
constexpr uint32_t kNarrowNone = aten_cumsum::narrow::NONE;
constexpr uint32_t kNarrowInt16 = aten_cumsum::narrow::INT16;
constexpr uint32_t kNarrowInt8 = aten_cumsum::narrow::INT8;
constexpr uint32_t kNarrowUint8 = aten_cumsum::narrow::UINT8;

#ifdef TRISC_MATH
namespace aten_cumsum_sfpu {

using namespace ckernel;

// p_sfpu register names, shortened.
constexpr uint32_t L0 = p_sfpu::LREG0;
constexpr uint32_t L1 = p_sfpu::LREG1;
constexpr uint32_t L2 = p_sfpu::LREG2;
constexpr uint32_t L3 = p_sfpu::LREG3;
constexpr uint32_t P = p_sfpu::LREG4;    // in-tile prefix p (row form)
constexpr uint32_t HI = p_sfpu::LREG5;   // carry hi (row form)
constexpr uint32_t LO = p_sfpu::LREG6;   // carry lo (row form)
constexpr uint32_t TMP = p_sfpu::LREG7;  // scratch (row form)
// stream_outer has no register state across calls: LREG4-6 are plain temporaries there.
constexpr uint32_t L4 = p_sfpu::LREG4;
constexpr uint32_t L5 = p_sfpu::LREG5;
constexpr uint32_t L6 = p_sfpu::LREG6;
constexpr uint32_t ONE = p_sfpu::LCONST_1;
constexpr uint32_t NEG1 = p_sfpu::LCONST_neg1;
constexpr uint32_t ZERO = p_sfpu::LCONST_0;

// All lanes enabled, lane flags true (CC enable on, result on).
#define ACS_ALL_LANES_ON() TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI)

// d = 1.0 * a + c (one rounding: an IEEE add)
#define ACS_ADD(a, c, d) TTI_SFPMAD(ONE, (a), (c), (d), 0)
// d = -1.0 * a + c = c - a (one rounding: an IEEE subtract)
#define ACS_SUB_FROM(a, c, d) TTI_SFPMAD(NEG1, (a), (c), (d), 0)
// d = a * b + 0 (one rounding: an IEEE multiply; NaN / inf as IEEE, 0 * inf = NaN; a -0 product comes out +0, equal as
// a value). Refinement 7.
#define ACS_MUL(a, b, d) TTI_SFPMAD((a), (b), ZERO, (d), 0)

// SFPLOAD / SFPSTORE mode of the data in DEST (Refinement 5): float32 bits (DEFAULT, the Refinement 1-4 code) or
// int32 bits (INT32: on Blackhole the raw 2's complement bits, no conversion). Every pass that moves a value through an
// LREG and back (scan, edges, offset add, narrow wrap) uses the mode of the data it carries.
template <bool INT>
constexpr InstrModLoadStore data_mode = INT ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT;

// ---- Cumulative products (Refinement 7) ----
// Every pass below takes <INT, PROD>: INT = int32 data (the data mode, wrapping arithmetic), PROD = op "prod" (the step
// is x, the identity 1). A product's carry is ONE value per lane, p (LREG4), as an integer sum's is (Refinement 5): a
// plain float32 running product needs no compensation (the prompt emulated 0.89 units at worst), so no tile-end step,
// the band / outer carry is p alone, and the row split's offset is H (LREG5) alone.
//
// T1 = A * B modulo 2^32 (two's complement), A and B kept, T2 clobbered: the wrapping low-32 product of
// ckernel_sfpu_mul_int32.h (its non-LOADMACRO path) on two temporaries instead of six, so it fits beside a live carry
// (mechanism cap: the callers pass registers that are free at that point). With a = ah 2^23 + al, b = bh 2^23 + bl
// (al, bl the low 23 bits): a b = al bl + 2^23 (ah bl + al bh) (mod 2^32), and SFPMUL24 gives the low / high 23 bits of
// the 46-bit product of its operands' low 23 bits, so a b = ((hi23(a, b) + lo23(ah, b) + lo23(a, bh)) << 23) +
// lo23(a, b), the cross terms needed only modulo 2^9. SFPMUL24 runs on the MAD unit: its result is read no earlier
// than 2 issue slots later, as every MAD's here.
template <uint32_t A, uint32_t B, uint32_t T1, uint32_t T2>
inline void int_mul() {
    TTI_SFPSHFT((-23) & 0xFFF, A, T1, 5);                      // [0]  T1 = a >> 23
    TTI_SFPSHFT((-23) & 0xFFF, B, T2, 5);                      // [1]  T2 = b >> 23
    TTI_SFPMUL24(T1, B, ZERO, T1, sfpi::SFPMUL24_MOD1_LOWER);  // [2]  T1 = lo23(ah, b)
    TTI_SFPMUL24(A, T2, ZERO, T2, sfpi::SFPMUL24_MOD1_LOWER);  // [3]  T2 = lo23(a, bh)
    TTI_SFPNOP;                                                // [4]
    TTI_SFPIADD(0, T2, T1, sfpi::SFPIADD_MOD1_CC_NONE);        // [5]  T1 += T2
    TTI_SFPMUL24(B, A, ZERO, T2, sfpi::SFPMUL24_MOD1_UPPER);   // [6]  T2 = hi23(a, b)
    TTI_SFPNOP;                                                // [7]
    TTI_SFPIADD(0, T2, T1, sfpi::SFPIADD_MOD1_CC_NONE);        // [8]  T1 += T2
    TTI_SFPMUL24(A, B, ZERO, T2, sfpi::SFPMUL24_MOD1_LOWER);   // [9]  T2 = lo23(a, b)
    TTI_SFPSHFT(23, T1, T1, 5);                                // [10] T1 <<= 23
    TTI_SFPIADD(0, T2, T1, sfpi::SFPIADD_MOD1_CC_NONE);        // [11] T1 += T2: a b mod 2^32
}

// The scan state reset: all of LREG4-7 set to the identity (0 for a sum, 1.0 / int 1 for a product), a constant in
// every lane of every register, so it holds in either form (SFPTRANSP permutes lane groups among LREG4-7).
template <bool INT, bool PROD>
inline void reset_state() {
    if constexpr (!PROD) {
        TTI_SFPMOV(0, ZERO, P, 0);
        TTI_SFPMOV(0, ZERO, HI, 0);
        TTI_SFPMOV(0, ZERO, LO, 0);
        TTI_SFPMOV(0, ZERO, TMP, 0);
    } else if constexpr (INT) {
        TTI_SFPLOADI(P, sfpi::SFPLOADI_MOD0_USHORT, 1);
        TTI_SFPLOADI(HI, sfpi::SFPLOADI_MOD0_USHORT, 1);
        TTI_SFPLOADI(LO, sfpi::SFPLOADI_MOD0_USHORT, 1);
        TTI_SFPLOADI(TMP, sfpi::SFPLOADI_MOD0_USHORT, 1);
    } else {
        TTI_SFPMOV(0, ONE, P, 0);
        TTI_SFPMOV(0, ONE, HI, 0);
        TTI_SFPMOV(0, ONE, LO, 0);
        TTI_SFPMOV(0, ONE, TMP, 0);
    }
}

// One group of 4 T rows (c .. c+3) of faces (f, f+1): load at rest, SFPTRANSP to row form, scan, back, store.
// Float (compensated): per row k (LREGk = T row c+k):  A_k: p = x_k + p;  B_k: x_k = lo + p;  C_k: x_k = hi + x_k.
// MAD results are read no earlier than 2 issue slots later (SFPADD/SFPMAD 2-cycle latency on Blackhole).
// INT (Refinement 5): exact wrapping 32-bit adds (SFPIADD, the add_int_sfpu.h step); p is the whole carry and is not
// reset at a tile end: per row k: p = x_k + p; x_k = p.
// PROD (Refinement 7): the running product, p the whole carry as INT's: per row k: x_k = x_k * p; p = x_k, in torch's
// left-to-right order. Float: one IEEE multiply per element (x_k * x_{k-1}: each row waits for the previous product).
// INT: the wrapping int_mul, with TMP / LO as its temporaries (a product's state is p alone: HI / LO / TMP are free).
// OFF / A1: SFPU addresses of the group's x rows 0-15 / 16-31 halves (even columns; +2 the odd ones): (OFF, OFF + 16)
// for a tile at rest or fully transposed (stream_columns), (c, 32 + c) / (16 + c, 48 + c) for the face-only transposed
// row tile (scan_tile).
template <uint32_t OFF, bool INT = false, bool PROD = false, uint32_t A1 = OFF + 16>
inline void scan_group() {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    TTI_SFPLOAD(L0, mode, ADDR_MOD_7, OFF + 0);
    TTI_SFPLOAD(L1, mode, ADDR_MOD_7, OFF + 2);
    TTI_SFPLOAD(L2, mode, ADDR_MOD_7, A1 + 0);
    TTI_SFPLOAD(L3, mode, ADDR_MOD_7, A1 + 2);

    TTI_SFPTRANSP(0, 0, 0, 0);

    if constexpr (PROD) {
        if constexpr (INT) {
            int_mul<L0, P, TMP, LO>();  // TMP = x_0 * p
            TTI_SFPMOV(0, TMP, P, 0);   // p = x_0 = TMP
            TTI_SFPMOV(0, TMP, L0, 0);
            int_mul<L1, P, TMP, LO>();
            TTI_SFPMOV(0, TMP, P, 0);
            TTI_SFPMOV(0, TMP, L1, 0);
            int_mul<L2, P, TMP, LO>();
            TTI_SFPMOV(0, TMP, P, 0);
            TTI_SFPMOV(0, TMP, L2, 0);
            int_mul<L3, P, TMP, LO>();
            TTI_SFPMOV(0, TMP, P, 0);
            TTI_SFPMOV(0, TMP, L3, 0);
        } else {
            ACS_MUL(L0, P, L0);       // [0] x_0 = x_0 * p
            TTI_SFPNOP;               // [1]
            ACS_MUL(L1, L0, L1);      // [2] x_1 = x_1 * x_0
            TTI_SFPNOP;               // [3]
            ACS_MUL(L2, L1, L2);      // [4]
            TTI_SFPNOP;               // [5]
            ACS_MUL(L3, L2, L3);      // [6]
            TTI_SFPNOP;               // [7]
            TTI_SFPMOV(0, L3, P, 0);  // [8] p = x_3
        }
        TTI_SFPNOP;

        TTI_SFPTRANSP(0, 0, 0, 0);

        TTI_SFPSTORE(L0, mode, ADDR_MOD_7, OFF + 0);
        TTI_SFPSTORE(L1, mode, ADDR_MOD_7, OFF + 2);
        TTI_SFPSTORE(L2, mode, ADDR_MOD_7, A1 + 0);
        TTI_SFPSTORE(L3, mode, ADDR_MOD_7, A1 + 2);
        return;
    }

    if constexpr (INT) {
        TTI_SFPIADD(0, L0, P, sfpi::SFPIADD_MOD1_CC_NONE);  // p += x_0 (wrapping)
        TTI_SFPMOV(0, P, L0, 0);                            // x_0 = p
        TTI_SFPIADD(0, L1, P, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, P, L1, 0);
        TTI_SFPIADD(0, L2, P, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, P, L2, 0);
        TTI_SFPIADD(0, L3, P, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, P, L3, 0);
        TTI_SFPNOP;

        TTI_SFPTRANSP(0, 0, 0, 0);

        TTI_SFPSTORE(L0, mode, ADDR_MOD_7, OFF + 0);
        TTI_SFPSTORE(L1, mode, ADDR_MOD_7, OFF + 2);
        TTI_SFPSTORE(L2, mode, ADDR_MOD_7, A1 + 0);
        TTI_SFPSTORE(L3, mode, ADDR_MOD_7, A1 + 2);
        return;
    }

    ACS_ADD(L0, P, P);    // A0
    TTI_SFPNOP;           //
    ACS_ADD(LO, P, L0);   // B0
    ACS_ADD(L1, P, P);    // A1
    ACS_ADD(HI, L0, L0);  // C0
    ACS_ADD(LO, P, L1);   // B1
    ACS_ADD(L2, P, P);    // A2
    ACS_ADD(HI, L1, L1);  // C1
    ACS_ADD(LO, P, L2);   // B2
    ACS_ADD(L3, P, P);    // A3
    ACS_ADD(HI, L2, L2);  // C2
    ACS_ADD(LO, P, L3);   // B3
    TTI_SFPNOP;           //
    ACS_ADD(HI, L3, L3);  // C3
    TTI_SFPNOP;           // C3's result before SFPTRANSP reads it

    TTI_SFPTRANSP(0, 0, 0, 0);

    TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, OFF + 0);
    TTI_SFPSTORE(L1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, OFF + 2);
    TTI_SFPSTORE(L2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, A1 + 0);
    TTI_SFPSTORE(L3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, A1 + 2);
}

// Tile end (contract step 3), in row form with LREG0-3 as temporaries:
//   s = hi + p; b = s - hi; e = (hi - (s - b)) + (p - b); hi = s; lo = lo + e; where s is not finite: lo = 0;
//   p = 0 (step 1 for the next tile).
inline void tile_end_two_sum() {
    TTI_SFPTRANSP(0, 0, 0, 0);

    ACS_ADD(HI, P, L0);                                      // [0]  s = hi + p
    TTI_SFPNOP;                                              // [1]
    ACS_SUB_FROM(HI, L0, L1);                                // [2]  b = s - hi
    TTI_SFPEXEXP(0, L0, TMP, sfpi::SFPEXEXP_MOD1_NODEBIAS);  // [3]  TMP = biased exponent of s
    ACS_SUB_FROM(L1, L0, L2);                                // [4]  t1 = s - b
    ACS_SUB_FROM(L1, P, L3);                                 // [5]  t3 = p - b
    ACS_SUB_FROM(L2, HI, L2);                                // [6]  t2 = hi - t1
    TTI_SFPMOV(0, L0, HI, 0);                                // [7]  hi = s
    ACS_ADD(L2, L3, L2);                                     // [8]  e = t2 + t3
    TTI_SFPMOV(0, ZERO, P, 0);                               // [9]  p = 0
    ACS_ADD(LO, L2, LO);                                     // [10] lo = lo + e
    ACS_ALL_LANES_ON();                                      // [11]
    // TMP = exp - 255; lane flag = (TMP >= 0), i.e. s is +-inf or NaN.
    TTI_SFPIADD((-255) & 0xFFF, TMP, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);  // [12]
    TTI_SFPMOV(0, ZERO, LO, 0);  // [13] lo = 0 on the flagged lanes only
    ACS_ALL_LANES_ON();          // [14]
    TTI_SFPNOP;

    TTI_SFPTRANSP(0, 0, 0, 0);
}

// One tile at the current DEST base (set by _llk_math_eltwise_sfpu_start_). reset: first tile of a
// (row of tiles, W range) unit -> hi = lo = p = 0 (all of LREG4-7 zero; valid in either form).
// Float: the compensated scan (the tile end folds p into (hi, lo)). INT: the wrapping scan, p carried from tile to
// tile (LREG5-7 stay 0).
// PROD (Refinement 7): the running product p carried from tile to tile (no tile end), reset to 1 (reset_state).
// FO: the tile is the face-only transposed row tile (RowScanStage); else a tile at rest (stream_columns: the scan runs
// down its rows).
template <bool INT = false, bool PROD = false, bool FO = false>
inline void scan_tile(const bool reset) {
    ACS_ALL_LANES_ON();
    if (reset) {
        reset_state<INT, PROD>();
    }
    if constexpr (FO) {
        // Face-only transposed tile: x columns c..c+3 (T rows) of x rows 0-15 in face 0 (c < 16) / 1 (c >= 16), of x
        // rows 16-31 in face 2 / 3, DEST rows c % 16 .. +3; 4 columns per group, in order.
        scan_group<0, INT, PROD, 32 + 0>();
        scan_group<4, INT, PROD, 32 + 4>();
        scan_group<8, INT, PROD, 32 + 8>();
        scan_group<12, INT, PROD, 32 + 12>();
        scan_group<16 + 0, INT, PROD, 48 + 0>();
        scan_group<16 + 4, INT, PROD, 48 + 4>();
        scan_group<16 + 8, INT, PROD, 48 + 8>();
        scan_group<16 + 12, INT, PROD, 48 + 12>();
    } else {
        // At rest: tile rows 0..15 (faces 0, 1), then 16..31 (faces 2, 3); 4 rows per group, in order.
        scan_group<0, INT, PROD>();
        scan_group<4, INT, PROD>();
        scan_group<8, INT, PROD>();
        scan_group<12, INT, PROD>();
        scan_group<32 + 0, INT, PROD>();
        scan_group<32 + 4, INT, PROD>();
        scan_group<32 + 8, INT, PROD>();
        scan_group<32 + 12, INT, PROD>();
    }
    if constexpr (!INT && !PROD) {
        tile_end_two_sum();
    }
}

// ---- Output padding: zero tile rows [N, 32) of the 32-bit tile at the current DEST base, by selection ----
// At rest, tile row r lives in DEST row r % 16 of faces (0, 1) for r < 16 and (2, 3) for r >= 16 (face k at SFPU
// address 16k). An SFPLOAD/SFPSTORE at address a moves rows (a & ~3) .. +3 of one face, the even (a & 2 == 0) or odd
// columns; lane l holds row (a & ~3) + l / 8, and LTILEID = 2 * l. So a 4-row group wholly at or past N is four plain
// stores of 0, and the one group that straddles N gets a lane-masked move of 0 on the lanes with LTILEID >= 16 * keep.
// Used twice: transposed (T rows = x columns) for the W padding and at rest (x rows) for the H padding.
// Mechanism cap: LREG0-2 only (LREG4-7 hold a live carry between scan calls of a row), no SFPU init, and the lane
// flags left all-on, as the scan leaves them. Load and store run with all lanes on, so the result does not depend on
// whether SFPLOAD / SFPSTORE honour the lane flags.
// L2 = LTILEID - 16 * keep (set by the caller): >= 0 exactly on the lanes of rows >= keep of the group.
// INT (Refinement 5): the tile holds int32 bits, moved through L1 in INT32 mode (the stored 0 is 0 in either).
template <uint32_t ADDR, bool INT = false>
inline void zero_lanes_from_row() {
    TTI_SFPLOAD(L1, data_mode<INT>, ADDR_MOD_7, ADDR);
    TTI_SFPSETCC(0, L2, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);  // lanes of rows >= keep in the group
    TTI_SFPMOV(0, ZERO, L1, 0);                             // 0 on those lanes only (selection)
    ACS_ALL_LANES_ON();
    TTI_SFPSTORE(L1, data_mode<INT>, ADDR_MOD_7, ADDR);
}

// FO: the tile is the face-only transposed row tile (scan_tile): T row r = x column r lives in face 0 / 1 (x rows
// 0-15) row r % 16 for r < 16 / r >= 16, the x rows 16-31 half 32 addresses further (face 2 / 3).
template <uint32_t N, uint32_t G, bool INT, bool FO = false>
inline void zero_rows_group() {
    constexpr uint32_t first_row = 4 * G;
    constexpr uint32_t addr = FO ? ((G < 4) ? 4 * G : 16 + 4 * (G - 4))
                                 : ((G < 4) ? 4 * G : 32 + 4 * (G - 4));  // face 0 / 2; +16 is face 1 / 3
    constexpr uint32_t addr2 = FO ? addr + 32 : addr + 16;                // the row's other half
    if constexpr (first_row >= N) {
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, addr + 0);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, addr + 2);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, addr2 + 0);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, addr2 + 2);
    } else if constexpr (first_row + 4 > N) {
        constexpr uint32_t keep = N - first_row;  // 1..3 valid rows in this group
        TTI_SFPMOV(0, p_sfpu::LTILEID, L2, 0);
        TTI_SFPIADD(  // L2 = LTILEID - 16 * keep; CC_NONE: the lane flags stay all-on for the loads
            (-static_cast<int32_t>(16 * keep)) & 0xFFF,
            L2,
            L2,
            sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        zero_lanes_from_row<addr + 0, INT>();
        zero_lanes_from_row<addr + 2, INT>();
        zero_lanes_from_row<addr2 + 0, INT>();
        zero_lanes_from_row<addr2 + 2, INT>();
    }
    if constexpr (G < 7) {
        zero_rows_group<N, G + 1, INT, FO>();
    }
}

template <uint32_t N, bool INT = false, bool FO = false>
inline void zero_rows_from() {
    static_assert(N >= 1 && N < 32, "zero_rows_from: N valid rows, 1 <= N < 32");
    ACS_ALL_LANES_ON();
    TTI_SFPMOV(0, ZERO, L0, 0);
    zero_rows_group<N, 0, INT, FO>();
}

// ---- Output padding: zero tile columns [N, 32) of the 32-bit tile at the current DEST base (at rest), by selection
// ---- Lane l of an SFPLOAD/SFPSTORE at address a holds tile column 16 * side + 2 * (l % 8) + parity (side 1 = faces 1
// / 3, address bit 4; parity = address bit 1, the odd columns), whatever its row; LTILEID = 2 * l, so LTILEID & 14 = 2
// * (l % 8). Per (side, parity) the padding lanes are l % 8 >= m: none (m >= 8: skipped), all (m = 0: plain stores of
// 0) or a lane-masked move of 0 (L2 = (LTILEID & 14) - 2m >= 0), the same rows-group loop as zero_rows_from. Same
// mechanism cap: LREG0-3 only, no SFPU init, lane flags left all-on.
template <uint32_t N, uint32_t SIDE, uint32_t PARITY, bool INT>
inline void zero_cols_vectors() {
    constexpr int32_t first = static_cast<int32_t>(N) - static_cast<int32_t>(16 * SIDE + PARITY);
    constexpr int32_t m = first <= 0 ? 0 : (first + 1) / 2;  // first padding lane (l % 8) of these vectors
    constexpr uint32_t a = 16 * SIDE + 2 * PARITY;           // face 0 / 1 address; +32 is face 2 / 3
    if constexpr (m == 0) {
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 0);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 4);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 8);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 12);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 32 + 0);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 32 + 4);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 32 + 8);
        TTI_SFPSTORE(L0, data_mode<INT>, ADDR_MOD_7, a + 32 + 12);
    } else if constexpr (m < 8) {
        TTI_SFPMOV(0, p_sfpu::LTILEID, L2, 0);
        TTI_SFPAND(0, L3, L2, 0);  // L2 = 2 * (l % 8)
        TTI_SFPIADD(               // L2 = 2 * (l % 8 - m); CC_NONE: the lane flags stay all-on for the loads
            (-2 * m) & 0xFFF,
            L2,
            L2,
            sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        zero_lanes_from_row<a + 0, INT>();
        zero_lanes_from_row<a + 4, INT>();
        zero_lanes_from_row<a + 8, INT>();
        zero_lanes_from_row<a + 12, INT>();
        zero_lanes_from_row<a + 32 + 0, INT>();
        zero_lanes_from_row<a + 32 + 4, INT>();
        zero_lanes_from_row<a + 32 + 8, INT>();
        zero_lanes_from_row<a + 32 + 12, INT>();
    }
}

template <uint32_t N, bool INT = false>
inline void zero_cols_from() {
    static_assert(N >= 1 && N < 32, "zero_cols_from: N valid columns, 1 <= N < 32");
    ACS_ALL_LANES_ON();
    TTI_SFPMOV(0, ZERO, L0, 0);
    TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_USHORT, 14);  // the (l % 8) bits of LTILEID
    zero_cols_vectors<N, 0, 0, INT>();
    zero_cols_vectors<N, 0, 1, INT>();
    zero_cols_vectors<N, 1, 0, INT>();
    zero_cols_vectors<N, 1, 1, INT>();
}

// ---- row_split_exchange: band export, band fold, offset add ----
// Export the state of the chunk just scanned (at rest after tile_end_two_sum): to row form, then HI / LO into the 4-row
// group at SFPU addresses 0 / 2 of the DEST tile (even / odd columns of rows 0-3 of face 0 = bytes [0, 256) of the
// packed tile). A slot is reloaded at the same lanes, so its vectors come back in row form.
// The export's DEST section starts with a copy (Refinement 8, see scan_row_split); this clear is kept so the band
// tile holds zeros past the band. History: as an SFPU-first section (Refinement 5), with the packer clearing DEST on
// release (ZEROACC CLR_HALF, then a semaphore get with no stall), math can
// acquire the half while that clear is still in flight, and an SFPU store overtakes it: the band is then packed as
// zeros (measured, Refinement 5: bool -> int64 on the K = 110 row split lost a 10-tile chunk's band in 21 / 80 runs;
// 0 / 80 with the stores delayed). So the section is cleared once more from the math thread and the SFPU stalls on
// MATH behind it -- the ordering _llk_math_clear_dest_section_ uses ("do not let SFPU writes overtake the clear").
// ADDR_MOD_7 (zero increments, set by the SFPU init) leaves the address counters alone. Once per chunk.
inline void order_sfpu_after_dest_clear() {
    TT_ZEROACC(p_zeroacc::CLR_HALF, DST_ACCUM_MODE, 0, ADDR_MOD_7, dest_offset_id % 2);
    TTI_STALLWAIT(p_stall::STALL_SFPU | p_stall::STALL_SYNC, p_stall::MATH);
}

// INT (Refinement 5): the chunk's carry is p alone (int32 bits): stored at address 0; the lo slot is unused.
// PROD (Refinement 7): the chunk's product p alone, in the data's mode, as INT's.
template <bool INT = false, bool PROD = false>
inline void export_band() {
    TTI_SFPTRANSP(0, 0, 0, 0);
    if constexpr (INT || PROD) {
        TTI_SFPSTORE(P, data_mode<INT>, ADDR_MOD_7, 0);
    } else {
        TTI_SFPSTORE(HI, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPSTORE(LO, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
    }
}

// Fold band (hi_j, lo_j) at SFPU address ADDR / ADDR + 2 into the offset (H, L) = (LREG5, LREG6), row form, with the
// per-tile contract's step 3 along the chunk axis: s = H + hi_j; b = s - H; e = (H - (s - b)) + (hi_j - b); H = s;
// L = L + lo_j + e; where s is not finite: L = 0. LREG0-3, LREG4 (p) and LREG7 (scratch) are temporaries here.
// INT (Refinement 5): H = H + p_j, a wrapping add of slot j's int32 carry (L stays 0).
// PROD (Refinement 7): H = H * p_j (float: one IEEE multiply; INT: int_mul, L1 / L2 its temporaries).
template <uint32_t ADDR, bool INT = false, bool PROD = false>
inline void fold_slot() {
    if constexpr (PROD) {
        TTI_SFPLOAD(L0, data_mode<INT>, ADDR_MOD_7, ADDR);  // p_j
        if constexpr (INT) {
            int_mul<HI, L0, L1, L2>();  // L1 = H * p_j
            TTI_SFPMOV(0, L1, HI, 0);
        } else {
            ACS_MUL(HI, L0, HI);  // H = H * p_j
            TTI_SFPNOP;           // H before the next slot's multiply (or the transpose) reads it
        }
        return;
    }
    if constexpr (INT) {
        TTI_SFPLOAD(L0, InstrModLoadStore::INT32, ADDR_MOD_7, ADDR);  // p_j
        TTI_SFPIADD(0, L0, HI, sfpi::SFPIADD_MOD1_CC_NONE);           // H += p_j (wrapping)
        return;
    }
    TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, ADDR);      // hi_j
    TTI_SFPLOAD(L1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, ADDR + 2);  // lo_j
    ACS_ADD(HI, L0, L2);                                                // [0]  s = H + hi_j
    ACS_ADD(L1, LO, LO);                                                // [1]  L = L + lo_j
    ACS_SUB_FROM(HI, L2, L3);                                           // [2]  b = s - H
    TTI_SFPEXEXP(0, L2, TMP, sfpi::SFPEXEXP_MOD1_NODEBIAS);             // [3]  TMP = biased exponent of s
    ACS_SUB_FROM(L3, L2, P);                                            // [4]  t1 = s - b
    ACS_SUB_FROM(L3, L0, L0);                                           // [5]  t3 = hi_j - b
    ACS_SUB_FROM(P, HI, P);                                             // [6]  t2 = H - t1
    TTI_SFPMOV(0, L2, HI, 0);                                           // [7]  H = s
    ACS_ADD(P, L0, P);                                                  // [8]  e = t2 + t3
    TTI_SFPNOP;                                                         // [9]
    ACS_ADD(LO, P, LO);                                                 // [10] L = L + e
    ACS_ALL_LANES_ON();                                                 // [11]
    // TMP = exp - 255; lane flag = (TMP >= 0), i.e. s is +-inf or NaN.
    TTI_SFPIADD((-255) & 0xFFF, TMP, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);  // [12]
    TTI_SFPMOV(0, ZERO, LO, 0);  // [13] L = 0 on the flagged lanes only
    ACS_ALL_LANES_ON();          // [14]
}

template <uint32_t J, bool INT, bool PROD>
inline void fold_slots(const uint32_t count) {
    if (J >= count) {
        return;
    }
    fold_slot<4 * J, INT, PROD>();
    if constexpr (J + 1 < kBandsPerTile) {
        fold_slots<J + 1, INT, PROD>(count);
    }
}

// ---- The float sum's fast fold (perf round 2, perf_experiments/row_split_exchange_latency) ----
// fold_slot's compensated step per band, in the same operand order (bit-identical output, measured on every row split
// cell of the bench), with three changes:
//  1. The finite guard (L = 0 where s is not finite) runs ONCE, after the last band, on the final H (fold_fast_guard).
//     Exact: H only grows non-finite (inf + x is inf or NaN, NaN + x is NaN), so the per-band guard's last firing is on
//     the last band, after every L update, and leaves L = 0 exactly when the final H is not finite -- what the single
//     guard does; when the final H is finite no band's s was non-finite and neither form zeroes L. 5 of fold_slot's 17
//     instructions per band.
//  2. Software-pipelined over two bands (a modulo schedule of initiation interval 11 = the band's 11 instructions: 2
//     loads, 8 MADs, 1 MOV, no NOP): band n+1's loads, S, Bb and L += lo run between band n's error-term MADs, every
//     MAD result read >= 2 issue slots later. The bands are walked with the DEST address counter: hi / lo at RWC_D + 0
//     / + 2, the lo load advancing RWC_D by 4 rows (ADDR_MOD_6, programmed by FoldBands::init) to the next band's 4-row
//     group, so the steady-state body is position-independent.
//  3. That 11-instruction body is recorded once (FoldBands::init) in the SFPU half of the math replay buffer (slots
//     0-10; the FPU's transpose records at replay_buf_offset = 16) and each band is ONE replay instruction: as a TTI
//     stream fold_slot cost the math RISC-V ~28 cycles per band.
// Measured (Blackhole p150b): ~19 cycles per band instead of ~28 (a step of ~0.21 us per gather tile of 16 bands, the
// SFPU issuing ~1.5 cycles per instruction); (32, 4096) float32 7.87 -> 7.19 us, (96, 1024) bfloat16 5.44 -> 5.19.
// Registers: A = L0 (hi), B = L1 (lo), S = L2, Bb = L3, T1 / T2 = LREG4, T3 / E = LREG7; H = LREG5, L = LREG6.
constexpr uint32_t kFoldStepAddrMod = ADDR_MOD_6;  // dest += 4 rows (FoldBands::init)
constexpr uint32_t kFoldReplaySlot = 0;
constexpr uint32_t kFoldBodyLen = 11;

// Prologue: band 0's loads, S, Bb and L += lo, ordered (c, -, e, d) as the body's tail so that the body (or the
// epilogue) that follows reads Bb and L >= 2 slots later.
inline void fold_fast_head() {
    TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);        // a: A = hi_0
    TTI_SFPLOAD(L1, InstrModLoadStore::DEFAULT, kFoldStepAddrMod, 2);  // b: B = lo_0; RWC_D += 4
    ACS_ADD(HI, L0, L2);                                               // c: S = H + A
    TTI_SFPNOP;                                                        //
    ACS_SUB_FROM(HI, L2, L3);                                          // e: Bb = S - H
    ACS_ADD(L1, LO, LO);                                               // d: L = L + B
}

// Steady state: finish band n (f g h i j k) interleaved with band n+1's head (a b c e d).
inline void fold_fast_body() {
    ACS_SUB_FROM(L3, L2, P);                                           // 1  f: T1 = S - Bb
    ACS_SUB_FROM(L3, L0, TMP);                                         // 2  g: T3 = A - Bb
    ACS_SUB_FROM(P, HI, P);                                            // 3  h: T2 = H - T1
    TTI_SFPMOV(0, L2, HI, 0);                                          // 4  i: H = S
    TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);        // 5  a: A = hi_{n+1}
    ACS_ADD(P, TMP, TMP);                                              // 6  j: E = T2 + T3
    TTI_SFPLOAD(L1, InstrModLoadStore::DEFAULT, kFoldStepAddrMod, 2);  // 7  b: B = lo_{n+1}; RWC_D += 4
    ACS_ADD(HI, L0, L2);                                               // 8  c: S = H + A
    ACS_ADD(LO, TMP, LO);                                              // 9  k: L = L + E      (band n)
    ACS_SUB_FROM(HI, L2, L3);                                          // 10 e: Bb = S - H
    ACS_ADD(L1, LO, LO);                                               // 11 d: L = L + B      (band n+1)
}

// Epilogue: finish the last band.
inline void fold_fast_tail() {
    ACS_SUB_FROM(L3, L2, P);    // f: T1 = S - Bb
    ACS_SUB_FROM(L3, L0, TMP);  // g: T3 = A - Bb
    ACS_SUB_FROM(P, HI, P);     // h: T2 = H - T1
    TTI_SFPMOV(0, L2, HI, 0);   // i: H = S
    ACS_ADD(P, TMP, TMP);       // j: E = T2 + T3
    TTI_SFPNOP;                 //
    ACS_ADD(LO, TMP, LO);       // k: L = L + E
}

// The single finite guard on the final H (see 1. above): L = 0 where H is +-inf or NaN.
inline void fold_fast_guard() {
    TTI_SFPEXEXP(0, HI, TMP, sfpi::SFPEXEXP_MOD1_NODEBIAS);  // TMP = biased exponent of H
    TTI_SFPNOP;
    ACS_ALL_LANES_ON();
    TTI_SFPIADD((-255) & 0xFFF, TMP, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
    TTI_SFPMOV(0, ZERO, LO, 0);  // L = 0 on the flagged lanes only
    ACS_ALL_LANES_ON();
}

// Recorded once per fold phase (FoldBands::init), replayed once per band after the first.
inline void fold_fast_record() {
    load_replay_buf(kFoldReplaySlot, kFoldBodyLen, [] { fold_fast_body(); });
}

inline void fold_fast_bands(const uint32_t count) {
    fold_fast_head();
    for (uint32_t n = 1; n < count; ++n) {
        lltt::replay(kFoldReplaySlot, kFoldBodyLen);
    }
    fold_fast_tail();
}

// One gather tile's share of the fold: `count` bands from slot 0. first: the offset starts at (0, 0) (all of LREG4-7
// zero: valid in either form; a product's at 1, reset_state); last: the offset goes to rest form, where pass B's
// row-form walk expects it (a float sum's single finite guard first).
template <bool INT = false, bool PROD = false>
inline void fold_bands(const uint32_t count, const uint32_t first, const uint32_t last) {
    ACS_ALL_LANES_ON();
    if (first) {
        reset_state<INT, PROD>();
    }
    if constexpr (!INT && !PROD) {
        fold_fast_bands(count);
        if (last) {
            fold_fast_guard();
        }
    } else {
        fold_slots<0, INT, PROD>(count);
    }
    if (last) {
        TTI_SFPNOP;
        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

// Pass B on one 4-row group of the transposed local prefix: to row form (each LREG0-3 = one T row, lane r = x row r,
// the lanes of the offset), out = H + (L + t), back, store. The offset (H, L) rides in LREG5 / LREG6 between the pair
// of SFPTRANSPs exactly as the scan's carry does.
// INT (Refinement 5): out = H + t, a wrapping add.
// PROD (Refinement 7): out = H * t (float: one IEEE multiply; INT: int_mul, P / TMP its temporaries: free in pass B).
template <uint32_t OFF, bool INT = false, bool PROD = false, uint32_t A1 = OFF + 16>  // A1: as scan_group's
inline void offset_group() {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    TTI_SFPLOAD(L0, mode, ADDR_MOD_7, OFF + 0);
    TTI_SFPLOAD(L1, mode, ADDR_MOD_7, OFF + 2);
    TTI_SFPLOAD(L2, mode, ADDR_MOD_7, A1 + 0);
    TTI_SFPLOAD(L3, mode, ADDR_MOD_7, A1 + 2);

    TTI_SFPTRANSP(0, 0, 0, 0);

    if constexpr (PROD && INT) {
        int_mul<L0, HI, P, TMP>();  // P = t * H
        TTI_SFPMOV(0, P, L0, 0);
        int_mul<L1, HI, P, TMP>();
        TTI_SFPMOV(0, P, L1, 0);
        int_mul<L2, HI, P, TMP>();
        TTI_SFPMOV(0, P, L2, 0);
        int_mul<L3, HI, P, TMP>();
        TTI_SFPMOV(0, P, L3, 0);
    } else if constexpr (PROD) {
        ACS_MUL(HI, L0, L0);  // H * t
        ACS_MUL(HI, L1, L1);
        ACS_MUL(HI, L2, L2);
        ACS_MUL(HI, L3, L3);
    } else if constexpr (INT) {
        TTI_SFPIADD(0, HI, L0, sfpi::SFPIADD_MOD1_CC_NONE);  // H + t
        TTI_SFPIADD(0, HI, L1, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, HI, L2, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, HI, L3, sfpi::SFPIADD_MOD1_CC_NONE);
    } else {
        ACS_ADD(LO, L0, L0);  // L + t
        ACS_ADD(LO, L1, L1);
        ACS_ADD(LO, L2, L2);
        ACS_ADD(LO, L3, L3);
        ACS_ADD(HI, L0, L0);  // H + (L + t)
        ACS_ADD(HI, L1, L1);
        ACS_ADD(HI, L2, L2);
        ACS_ADD(HI, L3, L3);
    }
    TTI_SFPNOP;  // L3's result before SFPTRANSP reads it

    TTI_SFPTRANSP(0, 0, 0, 0);

    TTI_SFPSTORE(L0, mode, ADDR_MOD_7, OFF + 0);
    TTI_SFPSTORE(L1, mode, ADDR_MOD_7, OFF + 2);
    TTI_SFPSTORE(L2, mode, ADDR_MOD_7, A1 + 0);
    TTI_SFPSTORE(L3, mode, ADDR_MOD_7, A1 + 2);
}

template <bool INT = false, bool PROD = false>
inline void offset_tile() {
    ACS_ALL_LANES_ON();
    // The face-only T form pass A packed (scan_tile's addresses).
    offset_group<0, INT, PROD, 32 + 0>();
    offset_group<4, INT, PROD, 32 + 4>();
    offset_group<8, INT, PROD, 32 + 8>();
    offset_group<12, INT, PROD, 32 + 12>();
    offset_group<16 + 0, INT, PROD, 48 + 0>();
    offset_group<16 + 4, INT, PROD, 48 + 4>();
    offset_group<16 + 8, INT, PROD, 48 + 8>();
    offset_group<16 + 12, INT, PROD, 48 + 12>();
}

// ---- row0_compact (Refinement 6): the cross-lane exclusive prefix of the 32 segment totals ----
// After pass A over the compacted pages, lane l (row form) holds the carry of ONE segment of the chunk: x row sigma(l)
// of the compacted pages, sigma the lane -> tile-column map of the row form (lane l <-> column 16 (l / 16) + 2 (l % 8)
// + (l / 8) % 2, the same in every load / SFPTRANSP pair). Its offset is the sum of the segments before it: a scan
// ACROSS lanes, which the SFPU has no direct step for. It is the down-rows scan on a transposed totals band instead
// (the design's realization), in one DEST tile:
//   1. lane_totals_to_rows: v = hi + lo per lane (the int32 carry p for INT), stored into EVERY row of the tile at rest
//      (row form L0-L3 all = v, SFPTRANSP, the four vectors stored at all 8 row groups): X[j][c] = total of segment c.
//   2. transpose_dest: T[c][j] = total of segment c, the same in every column j.
//   3. exclusive_scan_tile: the row-form walk down T's rows (lanes = columns, all identical): T[c] = sum of rows < c
//      (the in-tile p before adding row c), then the tile end folds the whole into (hi, lo): the chunk total, in every
//      lane -- exactly the band export_band sends (a broadcast for free, as every column scanned the same rows).
//   4. transpose_dest: X[j][c] = E_c, the exclusive prefix of segment c.
//   5. lane_offsets_to_band: X row 0 loaded to row form (lane l = E_sigma(l), its own segment's offset), dumped as a
//      band (E at SFPU address 0, 0 at address 2): folded after the gather's bands into the offset (fold_slot), it
//      adds each segment's offset to the chunk's in the compensated pair.
// The state (LREG4-7) is at rest before and after each routine (every SFPTRANSP is paired). Once per chunk.
// PROD (Refinement 7): the same steps with x for +: v = p (the lane's segment product), the exclusive scan multiplies
// from 1 (no tile end: p is the chunk product, in every lane), E_c = the product of the segments before c, folded into
// H by fold_slot<PROD>. The reader fills slots past the chunk with 1 (not 0) for a product, so a partial last segment
// keeps its product and the chunk's product is the product of its tiles.
// Precision: each lane total is rounded once (hi + lo), the 32 are summed plainly in the in-tile p, as any tile's 32
// columns are (contract step 2); the chunk total then joins the compensated fold. NaN / inf flow as torch's (the tile
// end's finite guard; every segment offset is a plain sum of the segments before it).
// L0-L3 (four rest-form vectors of one 4-row group) stored at row group G (rows 4G..4G+3) and every later group.
template <uint32_t G, bool INT>
inline void store_rows_from_group() {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    constexpr uint32_t addr = (G < 4) ? 4 * G : 32 + 4 * (G - 4);  // faces 0 / 1, then 2 / 3
    TTI_SFPSTORE(L0, mode, ADDR_MOD_7, addr + 0);
    TTI_SFPSTORE(L1, mode, ADDR_MOD_7, addr + 2);
    TTI_SFPSTORE(L2, mode, ADDR_MOD_7, addr + 16);
    TTI_SFPSTORE(L3, mode, ADDR_MOD_7, addr + 18);
    if constexpr (G < 7) {
        store_rows_from_group<G + 1, INT>();
    }
}

template <bool INT, bool PROD = false>
inline void lane_totals_to_rows() {
    ACS_ALL_LANES_ON();
    TTI_SFPTRANSP(0, 0, 0, 0);  // the state to row form: per lane p, hi, lo
    if constexpr (INT || PROD) {
        TTI_SFPMOV(0, P, L0, 0);  // v = p (the whole int32 carry)
    } else {
        ACS_ADD(HI, LO, L0);  // v = hi + lo
        TTI_SFPNOP;
    }
    TTI_SFPMOV(0, L0, L1, 0);
    TTI_SFPMOV(0, L0, L2, 0);
    TTI_SFPMOV(0, L0, L3, 0);
    TTI_SFPNOP;
    TTI_SFPTRANSP(0, 0, 0, 0);  // L0-3: four rows of v at rest (the state back to rest form)
    store_rows_from_group<0, INT>();
}

// One group of 4 T rows, exclusive: per row k: out_k = p (before), p = p + x_k. Float: hi = lo = 0 here (the scan is
// reset and runs one tile), so the contract's out = hi + (lo + p) is p itself. TMP holds p across the add.
// PROD: out_k = p (before), p = p * x_k (INT: int_mul into HI, LO its temporary; both free here).
template <uint32_t OFF, bool INT, bool PROD = false>
inline void exclusive_scan_group() {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    TTI_SFPLOAD(L0, mode, ADDR_MOD_7, OFF + 0);
    TTI_SFPLOAD(L1, mode, ADDR_MOD_7, OFF + 2);
    TTI_SFPLOAD(L2, mode, ADDR_MOD_7, OFF + 16);
    TTI_SFPLOAD(L3, mode, ADDR_MOD_7, OFF + 18);

    TTI_SFPTRANSP(0, 0, 0, 0);

    if constexpr (PROD && INT) {
        int_mul<L0, P, HI, LO>();  // HI = p * x_0
        TTI_SFPMOV(0, P, L0, 0);   // x_0 = p before
        TTI_SFPMOV(0, HI, P, 0);   // p = p * x_0
        int_mul<L1, P, HI, LO>();
        TTI_SFPMOV(0, P, L1, 0);
        TTI_SFPMOV(0, HI, P, 0);
        int_mul<L2, P, HI, LO>();
        TTI_SFPMOV(0, P, L2, 0);
        TTI_SFPMOV(0, HI, P, 0);
        int_mul<L3, P, HI, LO>();
        TTI_SFPMOV(0, P, L3, 0);
        TTI_SFPMOV(0, HI, P, 0);
        TTI_SFPNOP;
    } else if constexpr (PROD) {
        // The float sum's schedule with x for +.
        TTI_SFPMOV(0, P, TMP, 0);   // [0]
        ACS_MUL(L0, P, P);          // [1] p *= x_0
        TTI_SFPMOV(0, TMP, L0, 0);  // [2] x_0 = p before
        TTI_SFPMOV(0, P, TMP, 0);   // [3] (p from [1])
        ACS_MUL(L1, P, P);          // [4]
        TTI_SFPMOV(0, TMP, L1, 0);  // [5]
        TTI_SFPMOV(0, P, TMP, 0);   // [6]
        ACS_MUL(L2, P, P);          // [7]
        TTI_SFPMOV(0, TMP, L2, 0);  // [8]
        TTI_SFPMOV(0, P, TMP, 0);   // [9]
        ACS_MUL(L3, P, P);          // [10]
        TTI_SFPMOV(0, TMP, L3, 0);  // [11]
        TTI_SFPNOP;                 // [12] p (from [10]) before the next group reads it
    } else if constexpr (INT) {
        TTI_SFPMOV(0, P, TMP, 0);
        TTI_SFPIADD(0, L0, P, sfpi::SFPIADD_MOD1_CC_NONE);  // p += x_0 (wrapping)
        TTI_SFPMOV(0, TMP, L0, 0);                          // x_0 = p before
        TTI_SFPMOV(0, P, TMP, 0);
        TTI_SFPIADD(0, L1, P, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, TMP, L1, 0);
        TTI_SFPMOV(0, P, TMP, 0);
        TTI_SFPIADD(0, L2, P, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, TMP, L2, 0);
        TTI_SFPMOV(0, P, TMP, 0);
        TTI_SFPIADD(0, L3, P, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, TMP, L3, 0);
        TTI_SFPNOP;
    } else {
        // MAD results are read no earlier than 2 issue slots later.
        TTI_SFPMOV(0, P, TMP, 0);   // [0]
        ACS_ADD(L0, P, P);          // [1] p += x_0
        TTI_SFPMOV(0, TMP, L0, 0);  // [2] x_0 = p before
        TTI_SFPMOV(0, P, TMP, 0);   // [3] (p from [1])
        ACS_ADD(L1, P, P);          // [4]
        TTI_SFPMOV(0, TMP, L1, 0);  // [5]
        TTI_SFPMOV(0, P, TMP, 0);   // [6]
        ACS_ADD(L2, P, P);          // [7]
        TTI_SFPMOV(0, TMP, L2, 0);  // [8]
        TTI_SFPMOV(0, P, TMP, 0);   // [9]
        ACS_ADD(L3, P, P);          // [10]
        TTI_SFPMOV(0, TMP, L3, 0);  // [11]
        TTI_SFPNOP;                 // [12] p (from [10]) before the tile end / next group reads it
    }

    TTI_SFPTRANSP(0, 0, 0, 0);

    TTI_SFPSTORE(L0, mode, ADDR_MOD_7, OFF + 0);
    TTI_SFPSTORE(L1, mode, ADDR_MOD_7, OFF + 2);
    TTI_SFPSTORE(L2, mode, ADDR_MOD_7, OFF + 16);
    TTI_SFPSTORE(L3, mode, ADDR_MOD_7, OFF + 18);
}

// Step 3 above: reset, the 32 T rows exclusive in order, then (float) the tile end: (hi, lo) = the chunk total, p = 0.
// INT: p = the chunk total (no tile end), as after an integer pass A. PROD: from 1, p = the chunk product.
template <bool INT, bool PROD = false>
inline void exclusive_scan_tile() {
    ACS_ALL_LANES_ON();
    reset_state<INT, PROD>();
    exclusive_scan_group<0, INT, PROD>();
    exclusive_scan_group<4, INT, PROD>();
    exclusive_scan_group<8, INT, PROD>();
    exclusive_scan_group<12, INT, PROD>();
    exclusive_scan_group<32 + 0, INT, PROD>();
    exclusive_scan_group<32 + 4, INT, PROD>();
    exclusive_scan_group<32 + 8, INT, PROD>();
    exclusive_scan_group<32 + 12, INT, PROD>();
    if constexpr (!INT && !PROD) {
        tile_end_two_sum();
    }
}

// Step 5 above: X row 0 (rows 0-3 of faces 0 / 1 at rest) to row form, where L0 = E per lane, dumped as a band (E at
// address 0, 0 at address 2, the slot layout export_band / fold_slot use). The state rides the SFPTRANSP pair.
template <bool INT>
inline void lane_offsets_to_band() {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    ACS_ALL_LANES_ON();
    TTI_SFPLOAD(L0, mode, ADDR_MOD_7, 0);
    TTI_SFPLOAD(L1, mode, ADDR_MOD_7, 2);
    TTI_SFPLOAD(L2, mode, ADDR_MOD_7, 16);
    TTI_SFPLOAD(L3, mode, ADDR_MOD_7, 18);
    TTI_SFPTRANSP(0, 0, 0, 0);  // L0 = X row 0 per lane: E of the lane's segment
    TTI_SFPMOV(0, ZERO, L1, 0);
    TTI_SFPSTORE(L0, mode, ADDR_MOD_7, 0);
    TTI_SFPSTORE(L1, mode, ADDR_MOD_7, 2);
    TTI_SFPTRANSP(0, 0, 0, 0);  // the state back to rest form
}

// ---- stream_outer: the elementwise compensated step over three DEST tiles ----
// One 32-bit tile is 64 SFPU address units, so with the DEST base at x's tile (D0), hi (D1) is at +64 and lo (D2) at
// +128. Called per face (VectorMode::RC: the LLK advances the base 16 rows per face from its carriage register); each
// call walks the face's 8 vectors with INCRWC, as sfpi's dst_reg++ does.
constexpr uint32_t kDestTile = 64;  // SFPU address units per 32-bit DEST tile

// Per element (the per-tile contract's step 3 with p = x, then the output):
//   s = hi + x; b = s - hi; e = (hi - (s - b)) + (x - b); hi = s; lo = lo + e; where s is not finite: lo = 0;
//   out = s + lo.
// No register state outlives a call, so every LREG is a temporary: L0 x / out, L1 hi, L2 lo, L3 s, L4 b, L5 t1 / t2 /
// e, L6 t3, L7 exponent. MAD results are read no earlier than 2 issue slots later.
inline void outer_two_sum_face() {
    ACS_ALL_LANES_ON();
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);              // x
        TTI_SFPLOAD(L1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kDestTile);      // hi
        TTI_SFPLOAD(L2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * kDestTile);  // lo
        ACS_ADD(L1, L0, L3);                                                     // [0]  s = hi + x
        TTI_SFPNOP;                                                              // [1]
        ACS_SUB_FROM(L1, L3, L4);                                                // [2]  b = s - hi
        TTI_SFPEXEXP(0, L3, TMP, sfpi::SFPEXEXP_MOD1_NODEBIAS);                  // [3]  biased exponent of s
        ACS_SUB_FROM(L4, L3, L5);                                                // [4]  t1 = s - b
        ACS_SUB_FROM(L4, L0, L6);                                                // [5]  t3 = x - b
        ACS_SUB_FROM(L5, L1, L5);                                                // [6]  t2 = hi - t1
        TTI_SFPSTORE(L3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kDestTile);     // [7]  hi = s (fills the t2 slot)
        ACS_ADD(L5, L6, L5);                                                     // [8]  e = t2 + t3
        TTI_SFPNOP;                                                              // [9]
        ACS_ADD(L2, L5, L2);                                                     // [10] lo = lo + e
        // TMP = exp - 255; lane flag = (TMP >= 0), i.e. s is +-inf or NaN.
        TTI_SFPIADD((-255) & 0xFFF, TMP, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);  // [11]
        TTI_SFPMOV(0, ZERO, L2, 0);  // [12] lo = 0 on the flagged lanes only
        ACS_ALL_LANES_ON();          // [13]
        ACS_ADD(L3, L2, L0);         // [14] out = s + lo
        TTI_SFPSTORE(L2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * kDestTile);  // [15] lo (fills out's slot)
        TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);              // [16] out
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// Step 0 of an outer scan: lo = 0 in the tile after x's (D1); out = x and hi = x need no SFPU work.
inline void outer_zero_next_tile_face() {
    TTI_SFPMOV(0, ZERO, L0, 0);
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kDestTile);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// ---- bfloat16 rounding (Refinement 4): one face of the fp32 tile at the current DEST base rounded to bfloat16, to
// nearest with ties to EVEN, in place. The value stays an fp32 bit pattern whose low 16 bits are zero, so the packer's
// own fp32 -> Float16_b conversion (ties away from zero) is exact on it. Called per face (VectorMode::RC), walking the
// face's 8 vectors with INCRWC like outer_two_sum_face.
// Per element, on the bits u (integer ops; the template is calculate_typecast_fp32_to_fp16b):
//   u += 0x7FFF + ((u >> 16) & 1);  u &= 0xFFFF0000.
// A carry out of the mantissa bumps the exponent (up to the next binade, or to +-inf past the largest finite bfloat16),
// which is RNE; +-inf is unchanged. NaN is outside the bfloat16 contract (the packer turns a bfloat16 NaN into +-inf);
// the canonical NaN 0x7FC00000 rounds to itself.
// Mechanism cap: LREG0-3 only (L2 = the mask, L3 = 0x7FFF, loaded here by SFPLOADI rather than through the programmable
// constant registers, whose init runs through LREG0), no SFPU init; it runs between scan calls of a row, where LREG4-7
// hold the carry.
inline void round_bf16_rne_face() {
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);   // L2 = 0xFFFF0000
    TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_USHORT, 0x7FFF);  // L3 = 0x00007FFF
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPSHFT(15, L0, L1, 5);                          // L1 = u << 15: bfloat16's lsb (bit 16) at bit 31
        TTI_SFPSHFT((-31) & 0xFFF, 0, L1, 1);                // L1 = that lsb (logical >> 31)
        TTI_SFPIADD(0, L3, L1, sfpi::SFPIADD_MOD1_CC_NONE);  // L1 = 0x7FFF + lsb
        TTI_SFPIADD(0, L1, L0, sfpi::SFPIADD_MOD1_CC_NONE);  // u += 0x7FFF + lsb
        TTI_SFPAND(0, L2, L0, 0);                            // u &= 0xFFFF0000
        TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// ---- Integer results and conversions (Refinement 5) ----
// Every pass below is init-free and pinned to LREG0-3 (+ the fixed constant registers), so it may run between a row's
// scan calls, where LREG4-7 hold the carry (mechanism cap). Called per face (VectorMode::RC), walking the face's 8
// vectors with INCRWC like round_bf16_rne_face. MAD results (SFPADDI) are read no earlier than 2 issue slots later.

// stream_outer, an integer result: hi (D1) += x (D0), wrapping; out (D0) = hi. Step 0 needs no SFPU work (out = hi =
// x, packed from D0), and an integer carry has no lo.
inline void outer_int_add_face() {
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);          // x
        TTI_SFPLOAD(L1, InstrModLoadStore::INT32, ADDR_MOD_7, kDestTile);  // hi
        TTI_SFPIADD(0, L0, L1, sfpi::SFPIADD_MOD1_CC_NONE);                // hi += x
        TTI_SFPSTORE(L1, InstrModLoadStore::INT32, ADDR_MOD_7, kDestTile);
        TTI_SFPSTORE(L1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// stream_outer, a product (Refinement 7): hi (D1) = hi * x (D0); out (D0) = hi. Step 0 needs no SFPU work (out = hi =
// x, packed from D0), and a product's carry has no lo. Float: one IEEE multiply; INT: int_mul (no register state
// outlives a call in this regime, so any LREG is a temporary).
template <bool INT>
inline void outer_mul_face() {
    constexpr InstrModLoadStore mode = data_mode<INT>;
    ACS_ALL_LANES_ON();
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, mode, ADDR_MOD_7, 0);          // x
        TTI_SFPLOAD(L1, mode, ADDR_MOD_7, kDestTile);  // hi
        if constexpr (INT) {
            int_mul<L1, L0, L2, L3>();  // L2 = hi * x (wrapping)
        } else {
            ACS_MUL(L1, L0, L2);  // L2 = hi * x
            TTI_SFPNOP;
        }
        TTI_SFPSTORE(L2, mode, ADDR_MOD_7, kDestTile);
        TTI_SFPSTORE(L2, mode, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// int32 x into a float result: converted first, to the nearest float32 (ties to even), in place. The structure of
// calculate_typecast_int32_to_fp32 (its non-macro path): SFPCAST converts a sign-magnitude integer, so it is fed |x|,
// the sign is put back, and INT_MIN (whose |x| overflows to itself) gets -2^31 added on top of the -0 it casts to.
inline void int32_to_fp32_face() {
    ACS_ALL_LANES_ON();
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPABS(0, L0, L1, 0);                                  // L1 = |x| (2's complement abs)
        TTI_SFPCAST(L1, L2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);  // L2 = float(|x|), round to nearest even
        TTI_SFPSETSGN(0, L2, L0, 0);                               // L0 = sign(x) | exp_man(L2)
        TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);      // lanes of x = INT_MIN
        TTI_SFPADDI(0xcf00, L0, 0);                                // -0 + -2^31 on those lanes
        ACS_ALL_LANES_ON();
        TTI_SFPSTORE(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// float x (float32 / bfloat16 / bool's 0.0 and 1.0) into an integer result: converted first, truncated toward zero, in
// place. calculate_typecast_fp32_to_int32's structure: |x| < 1 -> 0; otherwise mantissa (implicit one) shifted by
// exp - 23; negated for x < 0. Out of int32's range it saturates (INT_MAX / INT_MIN), which torch leaves undefined.
inline void fp32_to_int32_face() {
    ACS_ALL_LANES_ON();
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOADI(L1, sfpi::SFPLOADI_MOD0_USHORT, 0);  // result = 0
        // lanes with exp >= 0 (|x| >= 1)
        TTI_SFPEXEXP(0, L0, L2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
        TTI_SFPLOADI(L1, sfpi::SFPLOADI_MOD0_FLOATB, 0x8000);  // result = INT_MIN (saturation)
        // lanes with exp < 31
        TTI_SFPIADD((-31) & 0xFFF, L2, L2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPIADD(8, L2, L2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);  // exp - 23
        TTI_SFPEXMAN(0, L0, L1, 0);  // mantissa with the implicit one
        TTI_SFPSHFT(0, L2, L1, 0);   // << (exp - 23) (a right shift when negative)
        ACS_ALL_LANES_ON();
        TTI_SFPSETCC(0, L0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // x < 0: result = -result
        TTI_SFPIADD(0, ZERO, L1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPCOMPC(0, 0, 0, 0);                              // x >= 0 ...
        TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // ... saturated to INT_MIN: INT_MAX instead
        TTI_SFPIADD((-1) & 0xFFF, L1, L1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        ACS_ALL_LANES_ON();
        TTI_SFPSTORE(L1, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

// A narrow integer result (dtype=int16 / int8 / uint8): each int32 output wrapped to its width at the end (wrapping is
// a ring homomorphism, so converting x first and wrapping every partial sum gives the same value). int16 / int8: the
// low bits sign-extended; uint8: the low 8 bits. KIND: kNarrow* (file scope).
template <uint32_t KIND>
inline void narrow_int_face() {
    constexpr bool kSigned = KIND != kNarrowUint8;
    constexpr uint32_t kBits = KIND == kNarrowInt16 ? 16 : 8;
    constexpr uint32_t kLowMask = (1u << kBits) - 1;
    ACS_ALL_LANES_ON();
    TTI_SFPLOADI(L2, sfpi::SFPLOADI_MOD0_USHORT, kLowMask);  // L2 = the low bits
    if constexpr (kSigned) {                                 // L3 = ~L2 (the sign extension)
        TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_LOWER, (~kLowMask) & 0xFFFF);
        TTI_SFPLOADI(L3, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);
    }
#pragma GCC unroll 8
    for (int v = 0; v < 8; ++v) {
        TTI_SFPLOAD(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        if constexpr (kSigned) {
            TTI_SFPSHFT(32 - kBits, L0, L1, 5);  // L1 = v << (32 - bits): the narrow sign bit at bit 31
        }
        TTI_SFPAND(0, L2, L0, 0);  // v &= low bits
        if constexpr (kSigned) {
            TTI_SFPSETCC(0, L1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // negative in the narrow width
            TTI_SFPOR(0, L3, L0, 0);                               // sign-extend
            ACS_ALL_LANES_ON();
        }
        TTI_SFPSTORE(L0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);
    }
}

#undef ACS_ALL_LANES_ON
#undef ACS_ADD
#undef ACS_SUB_FROM
#undef ACS_MUL

}  // namespace aten_cumsum_sfpu
#endif  // TRISC_MATH

// ---------------------------------------------------------------------------------------------------------------
// Numeric variant (Refinement 4)
// ---------------------------------------------------------------------------------------------------------------

// The (x dtype, result dtype) pair of a build, compile-time; every pair is its own compute build, and the float32 ->
// float32 one is Numerics<cb, false, false, false>, which compiles to the Refinement 3 code.
//   X_VIA_SRCA:   bfloat16 x. Blackhole unpacks only 32-bit formats straight to DEST, so x goes through srcA (exact:
//                 bfloat16 is a subset of srcA's tf32) by the datacopy MOP into the fp32 DEST.
//   ROUND_INPUT:  float32 x into a bfloat16 result: x is rounded to bfloat16 (RNE) first, then summed in float32, as
//                 torch converts first (x.to(bfloat16)).
//   ROUND_OUTPUT: a bfloat16 result: each output is rounded once, to nearest even, from its float32 value in DEST
//                 before the pack (the packer alone would round ties away from zero).
// Refinement 5 (integer results and conversions):
//   INT_SCAN:       an integer result: every scan, offset, fold and outer step is a wrapping int32 add (SFPIADD) on
//                   int32 bits in DEST; the carry is one int32 per lane (no compensation).
//   X_INT_TO_FLOAT: int32 x into a float result: x is converted to float32 first (RNE; then to bfloat16 by ROUND_INPUT
//                   for a bfloat16 result, as torch's int -> bfloat16 goes through float).
//   X_FLOAT_TO_INT: float x (float32, bfloat16, bool's 0 / 1) into an integer result: truncated toward zero first.
//   NARROW:         an int16 / int8 / uint8 result (kNarrow*): each output wrapped to its width before the pack.
// Intermediates (the stream_outer carry, the row split's local prefix and bands) are in the accumulator's format:
// float32 for a float result, int32 for an integer one.
// Refinement 7:
//   PROD:           op "prod": every scan, offset, fold and outer step multiplies (identity 1); float: a plain float32
//                   running product, int: the wrapping int_mul. Its carry is one value per lane (single_carry), as an
//                   integer sum's.
template <
    uint32_t CB_IN,
    bool X_VIA_SRCA,
    bool ROUND_INPUT,
    bool ROUND_OUTPUT,
    bool INT_SCAN = false,
    bool X_INT_TO_FLOAT = false,
    bool X_FLOAT_TO_INT = false,
    uint32_t NARROW = 0,
    bool PROD = false>
struct Numerics {
    static constexpr uint32_t cb_in = CB_IN;
    static constexpr bool x_via_srca = X_VIA_SRCA;
    static constexpr bool round_input = ROUND_INPUT;
    static constexpr bool round_output = ROUND_OUTPUT;
    static constexpr bool int_scan = INT_SCAN;
    static constexpr bool x_int_to_float = X_INT_TO_FLOAT;
    static constexpr bool x_float_to_int = X_FLOAT_TO_INT;
    static constexpr uint32_t narrow = NARROW;
    static constexpr bool prod = PROD;
    // The carry is one value per lane / element (an integer sum, any product); else the compensated (hi, lo) pair.
    static constexpr bool single_carry = INT_SCAN || PROD;
    // x's CB format differs from the accumulator's (the intermediates'): the srcA side switches at phase boundaries.
    static constexpr bool x_differs_from_acc = X_VIA_SRCA || X_INT_TO_FLOAT || X_FLOAT_TO_INT;
    static_assert(!(X_INT_TO_FLOAT && X_FLOAT_TO_INT), "one input conversion at most");
    static_assert(INT_SCAN || NARROW == 0, "a narrow result is an integer result");
    static_assert(!INT_SCAN || (!ROUND_INPUT && !ROUND_OUTPUT && !X_INT_TO_FLOAT), "no float rounding on ints");
};

// The tile at DEST slot `slot` rounded to bfloat16 in place (compiled out when not ENABLED).
template <bool ENABLED>
ALWI void round_tile_to_bf16([[maybe_unused]] uint32_t slot) {
    if constexpr (ENABLED) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::round_bf16_rne_face, slot, ckernel::VectorMode::RC)));
    }
}

// x's tile at DEST slot `slot` converted to the result's dtype first, as torch converts x first (x.to(dtype)):
// int32 -> float32 (RNE), float -> int32 (truncation), then float32 -> bfloat16 (RNE) for a bfloat16 result.
template <class NUM>
ALWI void convert_input_tile([[maybe_unused]] uint32_t slot) {
    if constexpr (NUM::x_int_to_float) {
        MATH((
            _llk_math_eltwise_unary_sfpu_params_(aten_cumsum_sfpu::int32_to_fp32_face, slot, ckernel::VectorMode::RC)));
    }
    if constexpr (NUM::x_float_to_int) {
        MATH((
            _llk_math_eltwise_unary_sfpu_params_(aten_cumsum_sfpu::fp32_to_int32_face, slot, ckernel::VectorMode::RC)));
    }
    round_tile_to_bf16<NUM::round_input>(slot);
}

// A narrow integer result: the output tile at DEST slot `slot` wrapped to its width (compiled out otherwise).
template <class NUM>
ALWI void narrow_output_tile([[maybe_unused]] uint32_t slot) {
    if constexpr (NUM::narrow != kNarrowNone) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::narrow_int_face<NUM::narrow>, slot, ckernel::VectorMode::RC)));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Custom chain elements
// ---------------------------------------------------------------------------------------------------------------

// Position of the next tile in a line-scan regime (stream_rows / stream_columns); drives the state reset and the edge
// passes. A "unit" is one scan line of tiles (a row of tiles / a column of tiles), the scan axis runs along it.
// Kernel-owned so it persists across DEST windows and blocks; updated identically on all three TRISCs (only MATH acts
// on it).
struct ScanCursor {
    uint32_t s_pos;          // position of the next tile in the core's scan range [0, core_scan_tiles)
    uint32_t s_block_begin;  // the current block's first scan position (each unit of a multi-unit block restarts here)
    uint32_t s_block_end;    // one past the current block's last scan position
    uint32_t s_last;         // core_scan_tiles - 1: a unit ends after this position
    uint32_t s_edge_pos;     // scan position of x's last tile along the scan (~0u: not in this core's range)
    uint32_t unit_period;    // units per edge cycle: rows of tiles per matrix (rows) / tiles per row of tiles (columns)
    uint32_t unit_phase;     // the next tile's unit index mod unit_period; unit_period - 1 = the edge unit
    bool apply_offset;       // row split pass B: add the offset (H, L) held in LREG4-7 (false on chunk 0)
};

// What one row-scan element does per tile (dim last). stream_rows runs the whole contract per tile (Full); the row
// split runs it in two passes around the exchange (LocalScan, then OffsetAdd), the local prefix held transposed
// between.
enum class RowStage : uint32_t {
    Full,       // transpose -> scan -> [W edge] -> transpose -> [H edge]            (stream_rows)
    LocalScan,  // transpose -> scan; leaves the tile transposed (T form)            (row split, pass A)
    OffsetAdd,  // [offset add, T form] -> [W edge] -> transpose -> [H edge]          (row split, pass B)
};

// One DEST-only chain element per tile: 32-bit transpose_dest -> compensated row scan (SFPU) -> 32-bit
// transpose_dest, plus the compile-time edge passes (W_TAIL / H_TAIL valid columns / rows of the last tile, 32 when
// that dim is tile-aligned), or the row split's halves of it (RowStage). The transpose moves the hi / lo 16-bit halves
// separately (exact for fp32); the compute-API template order is <is_32bit, transpose_of_faces>. The scan edge is W,
// the unit edge is H.
//
// Why one element rather than three (TransposeDest32, ScanRowsCompensated, TransposeDest32): the chain treats its
// setup as boot-hoistable (and so allows InitReconfigOwner::Caller) only when the DEST-only cohort has a single
// element type. Fused, every init runs once per kernel instead of transpose_dest_init twice + the SFPU init once per
// DEST window. The two inits program disjoint
// state (math MOP + ADDR_MOD_0..3 vs SFPU config + ADDR_MOD_7), so one init serves the whole T -> S -> T sequence
// (the edge passes and the offset add use the same ADDR_MOD_7 and no init of their own).
//
// bfloat16 x (NUM::x_via_srca, Refinement 4) breaks the once-per-kernel init: its copy runs the datacopy MOP through
// srcA, which transpose_dest_init overwrites (and the chain walks a DEST window as all copies, then all elements). So
// the stages that take x (Full, LocalScan) re-own the inits per tile: transpose_dest_init before the first transpose,
// the datacopy init of cb_in restored after the last one, so the next window's copies run on their own MOP. Both are
// math-thread MOP / ADDR_MOD_0..3 programming only: LREG4-7 (the carry) and the SFPU state are untouched. OffsetAdd
// takes the float32 local prefix (unpack-to-dest, no MOP) and keeps the once-per-pass init.
template <RowStage STAGE, uint32_t W_TAIL, uint32_t H_TAIL, class NUM>
struct RowScanStage : ckl::UnaryOp<RowScanStage<STAGE, W_TAIL, H_TAIL, NUM>, ckl::Dst::D0> {
    static constexpr bool kWPad = W_TAIL < kTileExtent;
    static constexpr bool kHPad = H_TAIL < kTileExtent;
    static constexpr bool kTakesX = STAGE != RowStage::OffsetAdd;
    static constexpr bool kReownInits = kTakesX && NUM::x_via_srca;
    static constexpr bool kRoundOutput = STAGE != RowStage::LocalScan && NUM::round_output;
    static constexpr bool kInt = NUM::int_scan;
    static constexpr bool kProd = NUM::prod;
    // bfloat16 x (srcA path): the unpacker does the first (face-only) transpose on the copy (scan_lines'
    // copy_init(cb, 0, transpose_within_16x16_face = 1); exact: srcA holds bfloat16 exactly). Perf round 1: (4096, 64)
    // bf16 5.67 -> 5.13 us. Not for 32-bit x: the unpack-to-dest copy ignores the within-face transpose (measured:
    // 30000 of 43008 words wrong), so float32 / int32 x keep transpose_dest.
    static constexpr bool kCopyTransposes = kTakesX && NUM::x_via_srca;
    static_assert(STAGE != RowStage::LocalScan || (!kWPad && !kHPad), "the local scan leaves the padding to pass B");
    ScanCursor* cursor;
    ALWI explicit RowScanStage(ScanCursor* c) : cursor(c) {}

    static ALWI void init() {
        if constexpr (!kReownInits) {
            ckernel::transpose_dest_init<true, false>();
        }
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));
    }

    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        const uint32_t w = cursor->s_pos;
        const bool reset = (w == 0);  // first tile of a (row of tiles, W range) unit
        if (++cursor->s_pos == cursor->s_block_end) {
            cursor->s_pos = cursor->s_block_begin;
        }
        bool h_edge = false;
        if constexpr (kHPad) {
            h_edge = (cursor->unit_phase + 1 == cursor->unit_period);
            if (w == cursor->s_last && ++cursor->unit_phase == cursor->unit_period) {
                cursor->unit_phase = 0;
            }
        }
        if constexpr (STAGE != RowStage::OffsetAdd) {
            convert_input_tile<NUM>(slot_offset);  // x converted to the result's dtype first (Refinements 4-5)
            if constexpr (kReownInits) {
                ckernel::transpose_dest_init<true, false>();
            }
            if constexpr (!kCopyTransposes) {
                ckernel::transpose_dest<true, false>(slot_offset);
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_cumsum_sfpu::scan_tile<kInt, kProd, true>,  // the face-only transposed tile
                slot_offset,
                ckernel::VectorMode::RC_custom,
                reset)));
        } else {
            if (cursor->apply_offset) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_cumsum_sfpu::offset_tile<kInt, kProd>, slot_offset, ckernel::VectorMode::RC_custom)));
            }
        }
        if constexpr (STAGE != RowStage::LocalScan) {
            if constexpr (kWPad) {
                if (w == cursor->s_edge_pos) {  // x columns >= W_TAIL are T rows >= W_TAIL here (face-only T form)
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_cumsum_sfpu::zero_rows_from<W_TAIL, kInt, true>,
                        slot_offset,
                        ckernel::VectorMode::RC_custom)));
                }
            }
            ckernel::transpose_dest<true, false>(slot_offset);
            if constexpr (kHPad) {
                if (h_edge) {  // x rows >= H_TAIL (the padding lanes)
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_cumsum_sfpu::zero_rows_from<H_TAIL, kInt>, slot_offset, ckernel::VectorMode::RC_custom)));
                }
            }
            round_tile_to_bf16<kRoundOutput>(slot_offset);  // a bfloat16 result: rounded once, ties to even
            narrow_output_tile<NUM>(slot_offset);           // a narrow integer result: wrapped to its width
        }
        if constexpr (kReownInits) {  // the next window's copies run on the datacopy MOP again
            MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(
                NUM::cb_in)));
        }
    }
};

template <uint32_t W_TAIL, uint32_t H_TAIL, class NUM>
using TransposeScanTranspose = RowScanStage<RowStage::Full, W_TAIL, H_TAIL, NUM>;

// Row split export: the chunk's final carry into slot 0 of one DEST tile (packed to cb_state_band). No input.
// INT: the int32 carry (Refinement 5). PROD: the chunk's product (Refinement 7).
template <bool INT, bool PROD = false>
struct ExportBand : ckl::UnaryOp<ExportBand<INT, PROD>, ckl::Dst::D0> {
    static ALWI void init() {
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));
    }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        MATH((aten_cumsum_sfpu::order_sfpu_after_dest_clear()));  // an SFPU-first section: see its comment
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::export_band<INT, PROD>, slot_offset, ckernel::VectorMode::RC_custom)));
    }
};

// Row split fold: walks the gather tiles in order, folding bands 0..k-1 (kBandsPerTile per tile) into the offset.
struct FoldCursor {
    uint32_t remaining;  // bands still to fold
    uint32_t first;      // the next fold call starts the offset at (0, 0)
    uint32_t hold_open;  // more bands follow from another CB (row0_compact's segment offsets): stay in row form
};

template <bool INT, bool PROD = false>
struct FoldBands : ckl::UnaryOp<FoldBands<INT, PROD>, ckl::Dst::D0> {
    FoldCursor* cursor;
    ALWI explicit FoldBands(FoldCursor* c) : cursor(c) {}
    static ALWI void init() {
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));
        if constexpr (!INT && !PROD) {
            // The fast fold (aten_cumsum_sfpu::fold_fast_bands): its band step (RWC_D += 4 rows after the lo load) and
            // its 11-instruction body in replay slots 0-10. Raw LLK: no kernel_lib helper records SFPU replay
            // sequences (capability). Nothing else in this kernel uses ADDR_MOD_6; the transposes record their own
            // replay slots (16-31) in every init that needs them.
            MATH((ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(
                aten_cumsum_sfpu::kFoldStepAddrMod)));
            MATH((aten_cumsum_sfpu::fold_fast_record()));
        }
    }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        const uint32_t count = cursor->remaining < kBandsPerTile ? cursor->remaining : kBandsPerTile;
        const uint32_t first = cursor->first;
        cursor->remaining -= count;
        cursor->first = 0;
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::fold_bands<INT, PROD>,
            slot_offset,
            ckernel::VectorMode::RC_custom,
            count,
            first,
            static_cast<uint32_t>(cursor->remaining == 0 && !cursor->hold_open))));
    }
};

// row0_compact: the 32 segments' exclusive prefix as a band (row form, slot 0), from the chunk's carry after pass A;
// leaves the chunk total in the state, at rest, for the band export. No input: an SFPU-first DEST section, ordered
// behind the packer's clear as ExportBand's. See lane_totals_to_rows for the steps.
template <bool INT, bool PROD = false>
struct LaneOffsets : ckl::UnaryOp<LaneOffsets<INT, PROD>, ckl::Dst::D0> {
    static ALWI void init() {
        ckernel::transpose_dest_init<true, true>();
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));
    }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        MATH((aten_cumsum_sfpu::order_sfpu_after_dest_clear()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::lane_totals_to_rows<INT, PROD>, slot_offset, ckernel::VectorMode::RC_custom)));
        ckernel::transpose_dest<true, true>(slot_offset);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::exclusive_scan_tile<INT, PROD>, slot_offset, ckernel::VectorMode::RC_custom)));
        ckernel::transpose_dest<true, true>(slot_offset);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::lane_offsets_to_band<INT>, slot_offset, ckernel::VectorMode::RC_custom)));
    }
};

// stream_columns: the same compensated scan at rest (down the tile's rows, one lane per x column; no transposes).
// The scan edge is H (rows >= H_TAIL of a column's last tile), the unit edge is W (columns >= W_TAIL of every tile of
// a matrix's last column of tiles). Both edge passes run at rest after the scan, pinned to LREG0-3 (the carry of the
// column of tiles is live in LREG4-7 until its last tile).
// Refinement 4: no transposes here, so bfloat16 x (datacopy MOP through srcA) keeps the once-per-kernel init (the scan
// init is SFPU-only); a float32 x into a bfloat16 result is rounded first, a bfloat16 result last.
template <uint32_t W_TAIL, uint32_t H_TAIL, class NUM>
struct ScanColumns : ckl::UnaryOp<ScanColumns<W_TAIL, H_TAIL, NUM>, ckl::Dst::D0> {
    static constexpr bool kWPad = W_TAIL < kTileExtent;
    static constexpr bool kHPad = H_TAIL < kTileExtent;
    static constexpr bool kCopyTransposes = false;  // no transposes at all (scan_lines' copy_init)
    ScanCursor* cursor;
    ALWI explicit ScanColumns(ScanCursor* c) : cursor(c) {}

    static ALWI void init() {
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));
    }

    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        const uint32_t h = cursor->s_pos;
        const bool reset = (h == 0);  // first tile of a column of tiles
        if (++cursor->s_pos == cursor->s_block_end) {
            cursor->s_pos = cursor->s_block_begin;
        }
        bool w_edge = false;
        if constexpr (kWPad) {
            w_edge = (cursor->unit_phase + 1 == cursor->unit_period);
            if (h == cursor->s_last && ++cursor->unit_phase == cursor->unit_period) {
                cursor->unit_phase = 0;
            }
        }
        convert_input_tile<NUM>(slot_offset);  // x converted to the result's dtype first (Refinements 4-5)
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_cumsum_sfpu::scan_tile<NUM::int_scan, NUM::prod>,
            slot_offset,
            ckernel::VectorMode::RC_custom,
            reset)));
        if constexpr (kHPad) {
            if (h == cursor->s_edge_pos) {  // x rows >= H_TAIL: after the valid rows along the scan
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_cumsum_sfpu::zero_rows_from<H_TAIL, NUM::int_scan>,
                    slot_offset,
                    ckernel::VectorMode::RC_custom)));
            }
        }
        if constexpr (kWPad) {
            if (w_edge) {  // x columns >= W_TAIL (the padding lanes)
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_cumsum_sfpu::zero_cols_from<W_TAIL, NUM::int_scan>,
                    slot_offset,
                    ckernel::VectorMode::RC_custom)));
            }
        }
        round_tile_to_bf16<NUM::round_output>(slot_offset);  // a bfloat16 result: rounded once, ties to even
        narrow_output_tile<NUM>(slot_offset);                // a narrow integer result: wrapped to its width
    }
};

// stream_outer: where the next tile position sits in its matrix (edge passes only). Phases of the position index
// modulo the matrix's tiles: w_phase = tile column, h_phase = row of tiles. Each step of a position block re-walks the
// block from its first position's phases (block_w / block_h).
struct OuterCursor {
    uint32_t w_tiles;
    uint32_t h_tiles;
    uint32_t w_phase;
    uint32_t h_phase;
    uint32_t block_w;
    uint32_t block_h;
};

// One elementwise step of the outer scan per tile position. CARRY_IN: hi / lo arrive in D1 / D2 (steps 1..D-1);
// CARRY_OUT: hi / lo leave for the next step (steps 0..D-2). Step 0 (no carry in) needs only lo = 0 in D1 (out = hi = x
// in D0). Edge positions zero the output's padding in D0 after the step (by selection).
// Refinement 4: a float32 x into a bfloat16 result is rounded to bfloat16 in D0 first (step 0 then packs that rounded x
// as both the output and hi); a bfloat16 result rounds D0 (out = s + lo) once after a two-sum. Step 0's output is x
// itself, already exact in bfloat16 for every bfloat16-result variant, so it needs no output rounding. hi / lo (D1 /
// D2) stay float32.
// Refinement 5: an integer result's carry is one int32 tile (hi, D1), no lo: a step with a carry in is hi += x (D0),
// out = hi; step 0 needs no SFPU work (out = hi = x in D0). x is converted first (int -> float, float -> int); a narrow
// result wraps D0 after the step (step 0's hi is D0 too, which wrapping leaves equivalent: it is a ring homomorphism).
// Refinement 7: a product's carry is one tile (hi, D1), as an integer sum's: a step with a carry in is hi *= x (D0),
// out = hi (outer_mul_face; a bfloat16 result rounds D0 once after it); step 0 needs no SFPU work.
template <bool CARRY_IN, bool CARRY_OUT, uint32_t W_TAIL, uint32_t H_TAIL, class NUM>
struct OuterStep : ckl::UnaryOp<OuterStep<CARRY_IN, CARRY_OUT, W_TAIL, H_TAIL, NUM>, ckl::Dst::D0> {
    static constexpr bool kWPad = W_TAIL < kTileExtent;
    static constexpr bool kHPad = H_TAIL < kTileExtent;
    static constexpr bool kInt = NUM::int_scan;
    static constexpr bool kSingle = NUM::single_carry;
    // DEST footprint per position: x, hi, lo with a carry in; x, lo with only a carry out; x alone otherwise. A single
    // carry (integer sum, product) has no lo: x, hi with a carry in; x alone otherwise.
    static constexpr uint32_t lane_width = kSingle ? (CARRY_IN ? 2 : 1) : (CARRY_IN ? 3 : (CARRY_OUT ? 2 : 1));
    OuterCursor* cursor;
    ALWI explicit OuterStep(OuterCursor* c) : cursor(c) {}

    static ALWI void init() {
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::unused_init)));
    }

    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        bool w_edge = false;
        bool h_edge = false;
        if constexpr (kWPad || kHPad) {
            w_edge = (cursor->w_phase + 1 == cursor->w_tiles);
            h_edge = (cursor->h_phase + 1 == cursor->h_tiles);
            if (++cursor->w_phase == cursor->w_tiles) {
                cursor->w_phase = 0;
                if (++cursor->h_phase == cursor->h_tiles) {
                    cursor->h_phase = 0;
                }
            }
        }
        convert_input_tile<NUM>(slot_offset);  // x (D0) converted first
        if constexpr (CARRY_IN && NUM::prod) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_cumsum_sfpu::outer_mul_face<kInt>, slot_offset, ckernel::VectorMode::RC)));
            round_tile_to_bf16<NUM::round_output>(slot_offset);  // out (D0) rounded once, ties to even
        } else if constexpr (CARRY_IN && kInt) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_cumsum_sfpu::outer_int_add_face, slot_offset, ckernel::VectorMode::RC)));
        } else if constexpr (CARRY_IN) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_cumsum_sfpu::outer_two_sum_face, slot_offset, ckernel::VectorMode::RC)));
            round_tile_to_bf16<NUM::round_output>(slot_offset);  // out (D0) rounded once, ties to even
        } else if constexpr (CARRY_OUT && !kSingle) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_cumsum_sfpu::outer_zero_next_tile_face, slot_offset, ckernel::VectorMode::RC)));
        }
        narrow_output_tile<NUM>(slot_offset);  // a narrow integer result: out (D0) wrapped to its width
        if constexpr (kHPad) {
            if (h_edge) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_cumsum_sfpu::zero_rows_from<H_TAIL, kInt>, slot_offset, ckernel::VectorMode::RC_custom)));
            }
        }
        if constexpr (kWPad) {
            if (w_edge) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_cumsum_sfpu::zero_cols_from<W_TAIL, kInt>, slot_offset, ckernel::VectorMode::RC_custom)));
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Block schedules
// ---------------------------------------------------------------------------------------------------------------

// The block's CB waits, zoned on the one thread that blocks on each (unpack waits for tiles, pack for space; the call
// compiles to nothing on the other threads, so a zone there would only burn profiler markers).
ALWI void wait_in_zoned(DataflowBuffer& buf, const uint32_t tiles) {
#ifdef TRISC_UNPACK
    MaybeDeviceZoneScope("cmp_wait_in");
#endif
    buf.wait_front(tiles);
}
ALWI void reserve_out_zoned(DataflowBuffer& buf, const uint32_t tiles) {
#ifdef TRISC_PACK
    MaybeDeviceZoneScope("cmp_reserve_out");
#endif
    buf.reserve_back(tiles);
}

// One block of a line scan: wait the block's input window, reserve its output window (both the NOMINAL block_tiles),
// run the chain on its valid tiles, push / pop. cb_in / cb_out pick the block's CB pair (the whole-tile row split moves
// some blocks through the alt CBs, aten_cumsum_alt_noc.hpp: same formats, so the once-per-pass setup serves them too).
template <class ScanElement, uint32_t cb_in, uint32_t cb_out>
ALWI void scan_block(
    DataflowBuffer& in_buf,
    DataflowBuffer& out_buf,
    ScanCursor* cursor,
    const uint32_t valid_tiles,
    const uint32_t block_tiles) {
    wait_in_zoned(in_buf, block_tiles);
    reserve_out_zoned(out_buf, block_tiles);
    ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
        ckl::IterationShape::tiles(valid_tiles).block_size(block_tiles),
        ckl::CopyTile<ckl::input(
            cb_in,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Block,
            ckl::DataFormatReconfig::Disabled)>{in_buf},
        ScanElement{cursor},
        ckl::PackTile<ckl::output(
            cb_out, ckl::ReservePolicy::None, ckl::PushPolicy::None, ckl::DataFormatReconfig::Disabled)>{out_buf});
    out_buf.push_back(block_tiles);
    in_buf.pop_front(block_tiles);
}

// stream_rows / stream_columns: blocks of block_units scan lines x block_scan tiles, walked unit by unit with the carry
// in LREG4-7. The chain's whole one-time setup is emitted ONCE per kernel (InitReconfigOwner::Caller): the boot
// already programs srcA (cb_in) and the packer (cb_out), so the chain's data-format transitions are no-ops; what
// remains is CopyTile's init and the scan element's init. Nothing between chain calls touches this state (only CB
// handshakes), so no chain call re-emits it.
// Both-NoC dataflow (whole-tile row split, Refinement 8): block b takes its input from cb_in_alt when
// alt_noc_block(in_alt_period, b) and packs into cb_out_alt when alt_noc_block(out_alt_period, b); both periods 0 (the
// default, every other caller) compile to the single-pair walk.
template <
    class ScanElement,
    uint32_t cb_in,
    uint32_t cb_out,
    uint32_t block_units,
    uint32_t block_scan,
    uint32_t cb_in_alt = cb_in,
    uint32_t in_alt_period = 0,
    uint32_t cb_out_alt = cb_out,
    uint32_t out_alt_period = 0>
ALWI void scan_lines(DataflowBuffer& in_buf, DataflowBuffer& out_buf, const bool apply_offset = false) {
    static_assert(in_alt_period == 0 || out_alt_period == 0, "a pass alternates one side only");
    constexpr uint32_t block_tiles = block_units * block_scan;
    const uint32_t core_units = get_arg_val<uint32_t>(aten_cumsum::compute_rt::CORE_UNITS);
    const uint32_t core_scan_tiles = get_arg_val<uint32_t>(aten_cumsum::compute_rt::CORE_S);
    const uint32_t s_edge_pos = get_arg_val<uint32_t>(aten_cumsum::compute_rt::S_EDGE_POS);
    const uint32_t unit_period = get_common_arg_val<uint32_t>(aten_cumsum::compute_common::UNIT_PERIOD);
    const uint32_t first_unit_phase = get_arg_val<uint32_t>(aten_cumsum::compute_rt::UNIT_PHASE0);

    copy_init(cb_in, 0, ScanElement::kCopyTransposes ? 1 : 0);  // bfloat16 x of a row stage: transposed on the copy
    ScanElement::init();

    ScanCursor cursor{0, 0, 0, core_scan_tiles - 1, s_edge_pos, unit_period, first_unit_phase, apply_offset};
    [[maybe_unused]] DataflowBuffer in_alt_buf(cb_in_alt);
    [[maybe_unused]] DataflowBuffer out_alt_buf(cb_out_alt);
    uint32_t block_index = 0;

    for (uint32_t u0 = 0; u0 < core_units; u0 += block_units) {
        const uint32_t units_valid = (core_units - u0) < block_units ? (core_units - u0) : block_units;
        for (uint32_t s0 = 0; s0 < core_scan_tiles; s0 += block_scan) {
            const uint32_t s_valid = (core_scan_tiles - s0) < block_scan ? (core_scan_tiles - s0) : block_scan;
            const uint32_t valid_tiles = units_valid * s_valid;

            cursor.s_block_begin = s0;
            cursor.s_block_end = s0 + s_valid;
            cursor.s_pos = s0;

            const uint32_t b = block_index++;
            if constexpr (in_alt_period != 0) {
                if (alt_noc_block(in_alt_period, b)) {
                    scan_block<ScanElement, cb_in_alt, cb_out>(in_alt_buf, out_buf, &cursor, valid_tiles, block_tiles);
                    continue;
                }
            }
            if constexpr (out_alt_period != 0) {
                if (alt_noc_block(out_alt_period, b)) {
                    scan_block<ScanElement, cb_in, cb_out_alt>(in_buf, out_alt_buf, &cursor, valid_tiles, block_tiles);
                    continue;
                }
            }
            scan_block<ScanElement, cb_in, cb_out>(in_buf, out_buf, &cursor, valid_tiles, block_tiles);
        }
    }
}

// row_split_exchange schedule (this core = chunk k of one row of tiles; block_units = 1, block_scan W tiles per
// block). Pass A and pass B are the stream_rows block walk (scan_lines) with the halves of the row-scan element: A
// streams x blocks from the reader into the resident cb_local_prefix (each block pushed at its nominal size; the CB
// holds every block of the chunk), B streams them out of it into cb_output_tiles. Between them, the band export and
// the fold. Each phase emits its own inits once (copy_init of its input CB, then its element's init): the passes'
// transpose_dest_init follows their copy_init, as stream_rows requires; LREG4-7 survive every init.
// Formats (Refinements 4-5): cb_local_prefix, cb_state_band and cb_totals_gather are in the accumulator's format
// (float32 for a float result, int32 for an integer one). When x's format differs from it (bfloat16 x; int32 x into a
// float result; float x into an integer one) the srcA side switches from x to the gather / local prefix (fold, pass B);
// with a bfloat16 result the pack side switches from the boot's cb_out to the float32 local prefix / band (pass A,
// export) and back (pass B). An integer result's cb_out is int32, the accumulator's format: no pack switch.
// Each switch is a 2-arg reconfig at the phase boundary, compiled in only for the variant that needs it, so the
// float32 -> float32 build is the Refinement 3 code.
// row0_compact (COMPACT, Refinement 6): the same schedule over compacted pages (each lane one segment of the chunk, the
// carry per lane across the pages as in stream_rows), plus, after pass A, LaneOffsets (the segments' exclusive prefix
// into cb_lane, the chunk total left in the state for the export) and, after the gather's fold, the fold of that band
// (every chunk, the root included: segment offsets are not 0). The build has no edge passes (tails = 32, host). x and
// the result are 32-bit holders (host predicate), so cb_lane is the accumulator's format like the gather.
template <
    uint32_t cb_in,
    uint32_t cb_out,
    uint32_t cb_local,
    uint32_t cb_band,
    uint32_t cb_gather,
    uint32_t block_scan,
    uint32_t w_tail,
    uint32_t h_tail,
    class NUM,
    bool COMPACT = false,
    uint32_t cb_lane = 0,
    uint32_t cb_in_alt = cb_in,
    uint32_t alt_read_period = 0,
    uint32_t cb_out_alt = cb_out,
    uint32_t alt_write_period = 0>
ALWI void scan_row_split(DataflowBuffer& in_buf, DataflowBuffer& out_buf) {
    const uint32_t chunk_index = get_arg_val<uint32_t>(aten_cumsum::compute_rt::CHUNK_INDEX);
    const uint32_t gather_tiles = get_arg_val<uint32_t>(aten_cumsum::compute_rt::GATHER_TILES);  // bands 0..k-1
    const uint32_t exports_band = get_arg_val<uint32_t>(aten_cumsum::compute_rt::EXPORTS_BAND);  // k < K - 1
    constexpr bool bf16_out = NUM::round_output;  // the boot programmed the packer for a bfloat16 cb_out

    DataflowBuffer local_buf(cb_local);

    // Pass A: local scan from (hi, lo) = (0, 0); the local prefix stays resident, transposed.
    if constexpr (bf16_out) {
        pack_reconfig_data_format(cb_out, cb_local);
    }
    {
        MaybeDeviceZoneScope("cmp_passA");
        scan_lines<
            RowScanStage<RowStage::LocalScan, kTileExtent, kTileExtent, NUM>,
            cb_in,
            cb_local,
            1,
            block_scan,
            cb_in_alt,
            alt_read_period>(in_buf, local_buf);
    }

    // row0_compact: the segments' exclusive prefix (a band for the fold below); the state becomes the chunk total.
    [[maybe_unused]] DataflowBuffer lane_buf(cb_lane);
    if constexpr (COMPACT) {
        static_assert(!bf16_out && !NUM::x_via_srca, "row0_compact moves 32-bit holders only (host predicate)");
        MaybeDeviceZoneScope("cmp_lane_offsets");
        LaneOffsets<NUM::int_scan, NUM::prod>::init();
        lane_buf.reserve_back(1);
        ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
            ckl::IterationShape::tiles(1),
            LaneOffsets<NUM::int_scan, NUM::prod>{},
            ckl::PackTile<ckl::output(
                cb_lane, ckl::ReservePolicy::None, ckl::PushPolicy::None, ckl::DataFormatReconfig::Disabled)>{
                lane_buf});
        lane_buf.push_back(1);
    }

    // Export the chunk's final carry (the scan state is still in LREG4-7). The section starts with a copy, as every
    // other section does: the chunk's first local-prefix tile (resident in cb_local, not popped; its value is
    // irrelevant, ExportBand clears the section before its stores), so the section's first DEST write takes the
    // standard ordering behind the packer's clear of that half. An SFPU-first export section lost whole bands
    // (Refinement 8: bool -> int64 on the row split, ~1 in 2 full-file runs once the both-NoC dataflow ran pass A's
    // last section, the packer's clear of its half and the export back to back; order_sfpu_after_dest_clear alone, the
    // Refinement 5 fix, does not order the stores behind the packer thread's ZEROACC).
    if (exports_band) {
        MaybeDeviceZoneScope("cmp_export");
        DataflowBuffer band_buf(cb_band);
        if constexpr (NUM::x_differs_from_acc) {
            reconfig_data_format_srca(cb_in, cb_local);  // srcA: from x's format to the accumulator's (the copy below)
        }
        copy_init(cb_local);
        ExportBand<NUM::int_scan, NUM::prod>::init();
        local_buf.wait_front(1);  // pushed by pass A (this thread's own output): returns at once
        band_buf.reserve_back(1);
        ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
            ckl::IterationShape::tiles(1),
            ckl::CopyTile<ckl::input(
                cb_local,
                ckl::WaitPolicy::None,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Block,
                ckl::DataFormatReconfig::Disabled)>{local_buf},
            ExportBand<NUM::int_scan, NUM::prod>{},
            ckl::PackTile<ckl::output(
                cb_band, ckl::ReservePolicy::None, ckl::PushPolicy::None, ckl::DataFormatReconfig::Disabled)>{
                band_buf});
        band_buf.push_back(1);
    }

    // Fold bands 0..k-1 into the offset (H, L), left in LREG4-7 at rest. Chunk 0's offset is 0: nothing to fold or add
    // (row0_compact: nothing from the gather; its segment offsets follow).
    if constexpr (COMPACT && NUM::x_differs_from_acc) {
        reconfig_data_format_srca(cb_in, cb_gather);  // every chunk unpacks cb_lane (the gather's format) below
    }
    if (chunk_index > 0) {
        MaybeDeviceZoneScope("cmp_fold");
        DataflowBuffer gather_buf(cb_gather);
        if constexpr (!COMPACT && NUM::x_differs_from_acc) {
            reconfig_data_format_srca(cb_in, cb_gather);
        }
        copy_init(cb_gather);
        FoldBands<NUM::int_scan, NUM::prod>::init();
        FoldCursor fold{chunk_index, 1, COMPACT};  // row0_compact: the segment band follows, stay in row form
        {
#ifdef TRISC_UNPACK
            MaybeDeviceZoneScope("cmp_wait_gather");
#endif
            gather_buf.wait_front(gather_tiles);
        }
        ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
            ckl::IterationShape::tiles(gather_tiles).block_size(gather_tiles),
            ckl::CopyTile<ckl::input(
                cb_gather,
                ckl::WaitPolicy::None,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Block,
                ckl::DataFormatReconfig::Disabled)>{gather_buf},
            FoldBands<NUM::int_scan, NUM::prod>{&fold});
        gather_buf.pop_front(gather_tiles);
    }

    // row0_compact: each lane's segment offset folded into the chunk's (H, L) (the gather's offset, or (0, 0) on the
    // root), compensated as a band (E, 0); the offset leaves in rest form for pass B.
    if constexpr (COMPACT) {
        MaybeDeviceZoneScope("cmp_lane_fold");
        copy_init(cb_lane);
        FoldBands<NUM::int_scan, NUM::prod>::init();
        FoldCursor lane_fold{1, static_cast<uint32_t>(chunk_index == 0), 0};
        lane_buf.wait_front(1);
        ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
            ckl::IterationShape::tiles(1).block_size(1),
            ckl::CopyTile<ckl::input(
                cb_lane,
                ckl::WaitPolicy::None,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Block,
                ckl::DataFormatReconfig::Disabled)>{lane_buf},
            FoldBands<NUM::int_scan, NUM::prod>{&lane_fold});
        lane_buf.pop_front(1);
    }

    // Pass B: offset add on the resident local prefix, then the stream_rows back-transpose and edges. srcA: from x (or
    // the gather, the same float32 format as the local prefix) to the local prefix; pack: back to cb_out.
    if constexpr (NUM::x_differs_from_acc) {
        reconfig_data_format_srca(cb_in, cb_local);
    }
    if constexpr (bf16_out) {
        pack_reconfig_data_format(cb_local, cb_out);
    }
    MaybeDeviceZoneScope("cmp_passB");
    scan_lines<
        RowScanStage<RowStage::OffsetAdd, w_tail, h_tail, NUM>,
        cb_local,
        cb_out,
        1,
        block_scan,
        cb_local,
        0,
        cb_out_alt,
        alt_write_period>(local_buf, out_buf, COMPACT || chunk_index > 0);
}

// stream_outer, one step k of one block: the block's valid positions at step k, which sit at slots
// [slot_base, slot_base + valid_tiles) of the caller-managed x / out windows (step-major layout), x in D0; the carry is
// streamed per tile through cb_carry_hi / cb_carry_lo (each popped before it is re-pushed, so the FIFO of block_units
// tiles closes).
// Two srcA CBs (x and the carry) make the chain's setup per-window (InitReconfigOwner::Chain): correct, with the
// inits once per DEST window of one position.
// Formats (Refinement 4): the carry CBs are float32 in every variant. When x or the result is bfloat16, the srcA side
// (x vs the carry) and the pack side (out vs the carry) change format inside a window, so every CopyTile / PackTile of
// the chain enables its data-format reconfig (the chain emits it per element transition). The float32 -> float32 build
// keeps them disabled and compiles to the Refinement 2 code.
template <
    bool CARRY_IN,
    bool CARRY_OUT,
    uint32_t W_TAIL,
    uint32_t H_TAIL,
    class NUM,
    uint32_t cb_in,
    uint32_t cb_out,
    uint32_t cb_hi,
    uint32_t cb_lo,
    uint32_t block_tiles>
ALWI void outer_step_block(
    uint32_t valid_tiles,
    uint32_t slot_base,
    DataflowBuffer& in_buf,
    DataflowBuffer& hi_buf,
    DataflowBuffer& lo_buf,
    DataflowBuffer& out_buf,
    OuterCursor* cursor) {
    // Where the step leaves hi / lo: D1 / D2 after a two-sum; x itself (D0) and the zeroed D1 at step 0. An integer
    // carry (Refinement 5) or a product's (Refinement 7) is hi alone: D1 after the step, x itself (D0) at step 0; its
    // lo CB is neither read nor written (nor allocated).
    constexpr ckl::Dst hi_slot = CARRY_IN ? ckl::Dst::D1 : ckl::Dst::D0;
    constexpr ckl::Dst lo_slot = CARRY_IN ? ckl::Dst::D2 : ckl::Dst::D1;
    constexpr bool kLoCarry = !NUM::single_carry;
    // x's format differs from the carry's (bfloat16 x; int32 x into a float result; float x into an integer one), or
    // the result's does (a bfloat16 result).
    constexpr ckl::DataFormatReconfig reconfig = (NUM::x_differs_from_acc || NUM::round_output)
                                                     ? ckl::DataFormatReconfig::Enabled
                                                     : ckl::DataFormatReconfig::Disabled;
    constexpr auto carry_input = [](uint32_t cb) {
        return ckl::input(
            cb, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, ckl::InputTileMapping::Scalar, reconfig);
    };
    constexpr auto carry_output = [](uint32_t cb) {
        return ckl::output(cb, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, reconfig);
    };
    ckl::eltwise_chain<ckl::InitReconfigOwner::Chain>(
        ckl::IterationShape::tiles(valid_tiles).block_size(block_tiles),
        ckl::CopyTile<ckl::input(
            cb_in,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Block,
            reconfig,
            ckl::TileAddressing::Offset)>{in_buf, slot_base},
        ckl::Optional<CARRY_IN, ckl::CopyTile<carry_input(cb_hi), ckl::Dst::D1>>{hi_buf},
        ckl::Optional < CARRY_IN && kLoCarry,
        ckl::CopyTile < carry_input(cb_lo),
        ckl::Dst::D2 >> {lo_buf},
        OuterStep<CARRY_IN, CARRY_OUT, W_TAIL, H_TAIL, NUM>{cursor},
        ckl::PackTile<ckl::output(
            cb_out, ckl::ReservePolicy::None, ckl::PushPolicy::None, reconfig, ckl::TileAddressing::Offset)>{
            out_buf, slot_base},
        ckl::Optional<CARRY_OUT, ckl::PackTile<carry_output(cb_hi), hi_slot>>{hi_buf},
        ckl::Optional < CARRY_OUT && kLoCarry,
        ckl::PackTile < carry_output(cb_lo),
        lo_slot >> {lo_buf});
}

// stream_outer schedule: for each run of block_units tile positions, the D steps k = 0..D-1 in blocks of block_scan
// steps (one CB block each, step-major); compute walks a block step by step, every step a chain over its positions.
template <
    uint32_t cb_in,
    uint32_t cb_out,
    uint32_t cb_hi,
    uint32_t cb_lo,
    uint32_t block_units,
    uint32_t block_scan,
    uint32_t w_tail,
    uint32_t h_tail,
    class NUM>
ALWI void scan_outer(DataflowBuffer& in_buf, DataflowBuffer& out_buf) {
    constexpr uint32_t block_tiles = block_units * block_scan;
    const uint32_t core_units = get_arg_val<uint32_t>(aten_cumsum::compute_outer_rt::CORE_UNITS);
    const uint32_t scan_tiles = get_common_arg_val<uint32_t>(aten_cumsum::compute_outer_common::SCAN_TILES);  // D
    const uint32_t w_tiles = get_common_arg_val<uint32_t>(aten_cumsum::compute_outer_common::W_TILES);
    const uint32_t h_tiles = get_common_arg_val<uint32_t>(aten_cumsum::compute_outer_common::H_TILES);
    const uint32_t first_matrix_tile = get_arg_val<uint32_t>(
        aten_cumsum::compute_outer_rt::FIRST_MATRIX_TILE);  // first position's tile index in its matrix

    DataflowBuffer hi_buf(cb_hi);
    DataflowBuffer lo_buf(cb_lo);

    OuterCursor cursor{w_tiles, h_tiles, 0, 0, first_matrix_tile % w_tiles, first_matrix_tile / w_tiles};

    for (uint32_t u0 = 0; u0 < core_units; u0 += block_units) {
        const uint32_t units_valid = (core_units - u0) < block_units ? (core_units - u0) : block_units;
        for (uint32_t s0 = 0; s0 < scan_tiles; s0 += block_scan) {
            const uint32_t s_valid = (scan_tiles - s0) < block_scan ? (scan_tiles - s0) : block_scan;
            wait_in_zoned(in_buf, block_tiles);
            reserve_out_zoned(out_buf, block_tiles);
            for (uint32_t s = 0; s < s_valid; ++s) {
                const uint32_t k = s0 + s;
                const uint32_t slot_base = s * units_valid;
                cursor.w_phase = cursor.block_w;
                cursor.h_phase = cursor.block_h;
                if (scan_tiles == 1) {
                    outer_step_block<false, false, w_tail, h_tail, NUM, cb_in, cb_out, cb_hi, cb_lo, block_tiles>(
                        units_valid, slot_base, in_buf, hi_buf, lo_buf, out_buf, &cursor);
                } else if (k == 0) {
                    outer_step_block<false, true, w_tail, h_tail, NUM, cb_in, cb_out, cb_hi, cb_lo, block_tiles>(
                        units_valid, slot_base, in_buf, hi_buf, lo_buf, out_buf, &cursor);
                } else if (k + 1 == scan_tiles) {
                    outer_step_block<true, false, w_tail, h_tail, NUM, cb_in, cb_out, cb_hi, cb_lo, block_tiles>(
                        units_valid, slot_base, in_buf, hi_buf, lo_buf, out_buf, &cursor);
                } else {
                    outer_step_block<true, true, w_tail, h_tail, NUM, cb_in, cb_out, cb_hi, cb_lo, block_tiles>(
                        units_valid, slot_base, in_buf, hi_buf, lo_buf, out_buf, &cursor);
                }
            }
            out_buf.push_back(block_tiles);
            in_buf.pop_front(block_tiles);
        }
        // Each step walked units_valid positions: the cursor now sits at the next run's first position.
        cursor.block_w = cursor.w_phase;
        cursor.block_h = cursor.h_phase;
    }
}

void kernel_main() {
    namespace ct = aten_cumsum::compute_ct;
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(ct::CB_IN);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t block_units = get_compile_time_arg_val(ct::BLOCK_UNITS);  // scan lines / positions per block
    constexpr uint32_t block_scan = get_compile_time_arg_val(ct::BLOCK_SCAN);    // tiles per block along the scan
    constexpr uint32_t w_tail = get_compile_time_arg_val(ct::W_TAIL);  // valid columns of x's last W tile (32: aligned)
    constexpr uint32_t h_tail =
        get_compile_time_arg_val(ct::H_TAIL);  // valid rows of a matrix's last row of tiles (32: aligned)
    constexpr uint32_t regime = get_compile_time_arg_val(ct::REGIME);
    constexpr uint32_t cb_carry_hi = get_compile_time_arg_val(ct::CB_CARRY_HI);            // stream_outer only
    constexpr uint32_t cb_carry_lo = get_compile_time_arg_val(ct::CB_CARRY_LO);            // stream_outer only
    constexpr uint32_t cb_local_prefix = get_compile_time_arg_val(ct::CB_LOCAL_PREFIX);    // row split only
    constexpr uint32_t cb_state_band = get_compile_time_arg_val(ct::CB_STATE_BAND);        // row split only
    constexpr uint32_t cb_totals_gather = get_compile_time_arg_val(ct::CB_TOTALS_GATHER);  // row split only
    constexpr uint32_t bands_per_tile = get_compile_time_arg_val(ct::BANDS_PER_TILE);      // row split: bands per tile
    // Numeric variant (Refinement 4; see Numerics): bfloat16 x through srcA, float32 x rounded to a bfloat16 result
    // first, a bfloat16 result rounded once before the pack.
    constexpr bool x_via_srca = get_compile_time_arg_val(ct::X_VIA_SRCA) != 0;
    constexpr bool round_input = get_compile_time_arg_val(ct::ROUND_INPUT) != 0;
    constexpr bool round_output = get_compile_time_arg_val(ct::ROUND_OUTPUT) != 0;
    // Refinement 5 (see Numerics): an integer result (wrapping int32 scans), x converted int -> float or float -> int
    // first, a narrow result (int16 / int8 / uint8) wrapped at the output.
    constexpr bool int_scan = get_compile_time_arg_val(ct::INT_SCAN) != 0;
    constexpr bool x_int_to_float = get_compile_time_arg_val(ct::X_INT_TO_FLOAT) != 0;
    constexpr bool x_float_to_int = get_compile_time_arg_val(ct::X_FLOAT_TO_INT) != 0;
    constexpr uint32_t narrow = get_compile_time_arg_val(ct::NARROW);
    // Refinement 6: row0_compact (the row split over compacted pages of row-0 segments), its segment-offset band CB.
    constexpr bool row0_compact = get_compile_time_arg_val(ct::ROW0_COMPACT_ON) != 0;
    constexpr uint32_t cb_lane_offsets = get_compile_time_arg_val(ct::CB_LANE_OFFSETS);
    // Refinement 7: op "prod" (cumulative products; see Numerics).
    constexpr bool op_prod = get_compile_time_arg_val(ct::OP_PROD) != 0;
    // Refinement 8: the whole-tile row split's both-NoC dataflow (aten_cumsum_alt_noc.hpp): x blocks read by the writer
    // into cb_input_alt (every alt_read_period-th), result blocks written by the reader from cb_output_alt.
    constexpr uint32_t cb_input_alt = get_compile_time_arg_val(ct::CB_INPUT_ALT);
    constexpr uint32_t alt_read_period = get_compile_time_arg_val(ct::ALT_READ_PERIOD);
    constexpr uint32_t cb_output_alt = get_compile_time_arg_val(ct::CB_OUTPUT_ALT);
    constexpr uint32_t alt_write_period = get_compile_time_arg_val(ct::ALT_WRITE_PERIOD);
    using NUM = Numerics<
        cb_input_tiles,
        x_via_srca,
        round_input,
        round_output,
        int_scan,
        x_int_to_float,
        x_float_to_int,
        narrow,
        op_prod>;
    static_assert(
        regime == kRegimeRows || regime == kRegimeColumns || regime == kRegimeOuter || regime == kRegimeRowSplit,
        "unknown regime");
    static_assert(bands_per_tile == kBandsPerTile, "the fold's slot addressing assumes 16 bands per fp32 tile");

    compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles);

    DataflowBuffer in_buf(cb_input_tiles);
    DataflowBuffer out_buf(cb_output_tiles);

    // One stage zone per line / position regime (cmp_scan, cmp_outer); the row split zones its own passes.
    if constexpr (regime == kRegimeRows) {
        MaybeDeviceZoneScope("cmp_scan");
        scan_lines<
            TransposeScanTranspose<w_tail, h_tail, NUM>,
            cb_input_tiles,
            cb_output_tiles,
            block_units,
            block_scan>(in_buf, out_buf);
    } else if constexpr (regime == kRegimeColumns) {
        MaybeDeviceZoneScope("cmp_scan");
        scan_lines<ScanColumns<w_tail, h_tail, NUM>, cb_input_tiles, cb_output_tiles, block_units, block_scan>(
            in_buf, out_buf);
    } else if constexpr (regime == kRegimeOuter) {
        MaybeDeviceZoneScope("cmp_outer");
        scan_outer<
            cb_input_tiles,
            cb_output_tiles,
            cb_carry_hi,
            cb_carry_lo,
            block_units,
            block_scan,
            w_tail,
            h_tail,
            NUM>(in_buf, out_buf);
    } else if constexpr (regime == kRegimeRowSplit) {
        // A row split core holds one chunk of one row of tiles: its walk is block_units = 1 (the host's assignment).
        scan_row_split<
            cb_input_tiles,
            cb_output_tiles,
            cb_local_prefix,
            cb_state_band,
            cb_totals_gather,
            block_scan,
            w_tail,
            h_tail,
            NUM,
            row0_compact,
            cb_lane_offsets,
            cb_input_alt,
            alt_read_period,
            cb_output_alt,
            alt_write_period>(in_buf, out_buf);
    }
}
