// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm compute — regime `fp32_sfpu_rank1` (float32 to float32 accuracy). Block operation
// `sfpu_fp32_matmul_block` (op_design.md → API Mapping, row R2). Per output block (bm x bn tiles, whole core K):
//
//   The bm*bn fp32 accumulators live in DEST for the whole K range (one tile_regs_acquire / pack per block;
//   bn*(bm+1) <= dest_tiles, mechanism cap C10; the host runs this regime full-sync: 8 fp32 tiles, bn <= 4).
//   For every K tile kk of a window:
//     stage_b      the bn B tiles (kk, 0..bn-1) are unpacked straight into DEST (UnpackToDestFp32 on cb_b_chunk:
//                  never through the 19-bit SrcA/SrcB) by ONE unpack-to-dest call: they are consecutive cb_b_chunk
//                  pages and consecutive DEST tiles, so one UNPACK MOP of 4 * bn faces and one UNPACK <-> MATH
//                  handshake (drain, mailbox, semaphore) per K tile instead of bn; transposed in DEST when
//                  transpose_b (32-bit transpose_dest, whole tile), then rearranged "row-oriented" by the SFPU (one
//                  LREG = one tile row) in the K-sweep layout (B row slots consecutive in sweep order). The
//                  rearrangement's group-pair body is DEST-RWC-relative and replayed from the replay buffer (one RISC
//                  push per 16 SFPU instructions; the pair's last store carries the step to the next pair).
//     rank1        for each of the bm A tiles (i, kk): C(i, j)[r, :] += A[r, k] * B_j[k, :] for k = 0..31 —
//                  A[r, k] is read from L1 by the math RISC and splatted across the 32 lanes (two SFPLOADI); with
//                  transpose_a the window holds the STORED (k, m) tiles and A[r, k] = S[k, r] is read at the
//                  swapped address (AAddr: row and K offsets exchange roles; no data movement). The
//                  splat is the RISC's cost (one L1 load + two built instruction words), so it is reused across as many
//                  staged tiles as the block has: tile quad (bn = 4), tile pair (bn = 2; bn = 3 = pair + single) or
//                  single (bn = 1, row groups of four reuse each staged B row). The loop-invariant rest of a k-step
//                  (B row loads, whose DEST address advances by itself through ADDR_MOD_6, and the MADs) is replayed
//                  from the replay buffer: one RISC push instead of 6-8.
//                  The 32 products of one K tile are summed in LREGs and folded into the DEST accumulator once
//                  (two-level summation: fp32 rounding grows with sqrt(K / 32) instead of sqrt(K)).
//                  Math-RISC issue (perf, bit-identical SFPU stream): the 32-step k sweep of a row (row pair, row
//                  group) is fully unrolled at compile time, so every A element is ONE lw with an immediate offset
//                  (no per-run K_RUN_START lookup / address arithmetic), and each element is loaded several k-steps
//                  ahead of its splat (look-ahead: the in-order RISC never waits on an L1 load). The single kernel
//                  splats its four rows into LREG5 / LREG6 / LREG7 and replays [B load, 3 MADs] (10 Tensix pushes per
//                  k-step instead of 13). The three rank-1 tile kernels are noinline: their register allocation does
//                  not depend on the caller (an inlined copy spilled the splat constants: +38% sweep time).
//                  Tile quad, SFPU co-issue (bit-identical): the B row loads of tiles 0 / 1 are SFPLOADMACROs whose
//                  MAD runs on the MAD sub-unit in the shadow of the next load-unit instruction. A scheduled MAD can
//                  only write the LReg its SFPLOADMACRO loaded, so those two tiles' K-tile partials ping-pong between
//                  two LRegs (even k-step P = S * B + Q, odd k-step Q = S * B + P: the same fused MAD chain on the
//                  same values); tiles 2 / 3 keep plain LOAD + MAD. 8 SFPU issue slots per k-step instead of 10.
//   Valid rows: every rank-1 tile kernel sweeps only the A tile's VALID rows (32; M % 32 on the last M tile of each
//                  image; 0 on a ragged block's tile past the tensor), derived per block from the block grid exactly as
//                  the reader / writer decode it. Padding rows of the accumulators keep their zero (they feed only
//                  output tile padding). Exact tails, same per-row instruction stream (bit-identical valid outputs):
//                  quad is row-granular; pair runs an odd last row alone (the first REPLAY_PAIR_ONE_ROW_LEN words of
//                  its body); single runs a 1-3 row tail group (the first 1 + rows words of its body). The tail size
//                  is M % 32 mod 2 / mod 4, a compile-time constant: only that tail is instantiated.
//   After the K stream the accumulators are rearranged back to the standard tile layout and packed straight into
//   the Float32 cb_out_block (no cb_partial_acc: pattern "pack into the destination").
//   Row bias (Refinement 7, bias_epilogue): on a block this core finishes (unsplit, the combine-tree root, a stream-K
//   segment that starts at k = 0 — never a peer's partial), the bn float32 bias tiles are staged into the free B stage
//   slots by the same one-call unpack-to-dest as a K tile's B (UnpackToDestFp32: exact), and the SFPU adds row 0 of
//   bias tile j to every row of each accumulator C(i, j) (sfpu_add_bcast_row, fp32) before the block's single pack;
//   a tree root's children's partials then fold on top as before. Bias rows 1..31 are padding and never read.
//   The math RISC's L1 data cache (off at boot) is switched on for each window's A reads and restored after.
//
//   Split-K (fp32_split_k, under-filled grids): the core's K range is one K slice of its block (window count / last
//   window are runtime args when split, compile-time otherwise). Every core packs its fp32 sum into cb_out_block
//   exactly as an unsplit core packs its output; the writer then stores it (combine-tree root / unsplit) or sends it
//   into its parent's cb_partial_gather (send_partial). A node with children (runtime arg: its child count) first runs
//   combine_partials: the reader pushes the children's gathered fp32 partials once they have all landed, and each is
//   reloaded losslessly (UnpackToDestFp32, never through the 19-bit SrcA/SrcB) and packer-L1-accumulated onto the
//   still-reserved output block in child order (a fixed summation order) — the bf16 root's combine_block, through the
//   same eltwise_chain (CopyTile -> PackTile, L1Accumulation::AddToExisting, row stride 0).
//   Stream-K (Perf 2, fp32_stream_k): the (block, K tile) units of the whole output run over the full grid in
//   contiguous runs; a core's run is cut at block boundaries into one segment per block. The first segment may start
//   past k = 0 (its windows are runtime args 1 / 2; a block's K tail: the writer sends it to the block's root), the
//   last may end before Kt (runtime arg k_tile_end; a block's K head: the block's root, it runs combine_partials on
//   that block), every other segment is a whole block; later segments derive their windows here, and every segment
//   starts at window k_rotation % (its window count).
//   Row slabs (Perf 2, fp32_row_split, under-filled grids with short K): the core sweeps only padded block rows
//   [row_begin, row_end) (runtime args, at most 32 rows) and every A tile's rows fold into ONE 1 x bn accumulator set
//   (compile-time row_slabs: C(i, j) row r lives at accumulator j row r for every i — the slab's rows are disjoint mod
//   32), which is packed as one 1 x bn tile row; the writer places each row in its output tile. The per-row instruction
//   stream is unchanged (row_lo / row_hi only move the loop bounds: quad any row, pair even row_lo, single row_lo % 4
//   == 0 — the host aligns slab boundaries so): every output row is bit-identical to an unsplit sweep of it. The splat
//   words carry over unchanged: they are indexed by the A tile's own row (row r at r * WORDS_PER_ROW, pair register by
//   r's parity, and slab boundaries are even on pairs), so UNPACK builds exactly the slab's rows of each A tile it
//   touches and MATH pushes them over the same [row_lo, row_hi) bounds.
//
// Raw-LLK justification (helper-first policy): no kernel_lib helper performs a contraction on the SFPU — the
// matmul_block helper is FPU-only (19-bit sources: float32 accuracy is unreachable, regimes fp32_fpu_bf16x3 /
// fp32_fpu_passthrough measured and rejected), and the eltwise chain is elementwise only (no per-row scalar splat of
// one operand against another's rows). Gap: an SFPU rank-1 / tile-matmul block helper. The DEST lifecycle
// (tile_regs_*) is held across many CB windows, which the copy helper cannot express either, so B staging uses the
// public copy_tile / transpose_tile calls. Precedent: tt_metal/hw/inc/api/compute/triangle_solve.h.
// The tile-quad k-step also programs SFPLOADMACRO (LoadMacroConfig: 4 SFPMAD templates + 4 sequences, once per kernel
// in math_sfpu_matmul_init): no helper or LLK exposes SFPU co-issue for a register-resident rank-1 update, and the
// sweep is math-RISC / SFPU-issue bound (measured: 10 -> 8 SFPU slots per k-step, sweep -16%, bit-identical).
// Mechanism: a scheduled MAD runs on the MAD sub-unit while the load sub-unit issues the next instruction (BH
// SFPLOADMACRO.md).
// Valid-row tails add no new raw mechanism: they replay a prefix of the same recorded k-step bodies (lltt::replay with
// a shorter length) under the justification above; measured bit-identical to the full sweep on every valid element.
// Row slabs (fp32_row_split) add none either: the same kernels (and splat words) with moved row bounds and a
// different accumulator base; measured bit-identical to the unsplit sweep on every row (<= 2 K windows).
// Row bias (bias_epilogue) adds no new raw mechanism: the bias tiles are staged with the existing unpack_b_to_dest /
// math_b_unpacked pair, and the add is the public compute API sfpu_add_bcast_row on the block's DEST (no helper adds a
// row-broadcast operand to fp32 DEST values in place; the bias helper reads its operand through the 19-bit SrcA).
// The split-K combine is helper-expressed (ckl::eltwise_chain, as the bf16 root's combine_block): the kernel's own DEST
// lifecycle is released before it, so the helper owns its acquire / pack / release and the L1-accumulate state.
//
// B staging (Perf 2, fp32_b_staging): the per-tile copy_tile / transpose_tile calls are replaced by one raw
// unpack-to-dest call per K tile (_llk_unpack_A_ with a 4 * bn-face MOP on UNPACK; the datacopy's unpack-to-dest
// handshake + zero-flag clears for the whole run on MATH) and transpose_b's per-tile llk_math_transpose_dest. Bypassed:
// copy_tile / transpose_tile (and copy_block / transpose_block, which loop the per-tile handshake): no API unpacks
// several tiles to DEST under one handshake. Mechanism: each copy_tile drains the SFPU, mailboxes the DEST address,
// and waits for UNPACK (~140 cycles a tile serial with the sweep); one handshake per K tile (measured: prefill -6.2 us,
// bit-identical). The stage rearrangement is replayed: the math RISC built every SFPLOAD / SFPSTORE word from a runtime
// address (~3 RISC cycles per SFPU instruction); RWC-relative words recorded once per K tile issue at the SFPU's own
// rate (measured: prefill -14 us, bit-identical).
//
// Splat words (Perf 2, fp32_splat_words): on plans whose block is a tile quad (bn = 4) or a tile pair (bn = 2), the
// UNPACK RISC builds the next K tile's SFPLOADI word pairs (the two instruction words splat_fp32 issues per A element,
// in sweep order) into an L1 ring (cb_splat_words: 2 slots x bm A tiles x 8 KiB) while MATH sweeps the current K tile;
// MATH loads the ready words and pushes them (quad k-step: 2 lw + 2 sw + 1 replay instead of 1 lw + 3 ALU + 2 sw +
// 1 replay). Same words, same order: the SFPU stream is unchanged, the result bit-identical. Bypassed: no helper or LLK
// builds SFPU instruction words on another thread (gap: a cross-thread instruction-word producer). Mechanism: the
// in-order math RISC's issue cost (the quad k-step at ~8.35 RISC cycles against an 8-slot SFPU stream).
// Cross-thread contract (C11 extended): per K tile g that is not the block's last, UNPACK posts READY (K tile g + 1's
// words built and fenced) or SKIP (g + 1 opens a K window whose A has not landed: UNPACK never waits for A, and MATH
// reads that K tile's A itself, the plain path) on the UNPACK -> MATH mailbox after its unpack_b_to_dest(g); MATH reads
// it right after issuing rank-1(g), i.e. before the next window's address message, in both threads' program order.
// Slot (g + 1) % 2 is free: UNPACK writes it only after its unpack_b_to_dest(g) returned, which waited for MATH's DEST
// address of K tile g (math_b_unpacked, mailbox), sent after every word of K tile g - 1 (same slot) was loaded and
// pushed. The block's first K tile always runs the plain path. Without the A multicast cb_a_chunk keeps
// FP32_SPLAT_WORDS_A_CHUNK_DEPTH = 3 K windows (2 leaves the next window in flight at the check).
// Not on bn = 1 (the single sweep is faster than the builder: measured 0.93x) nor bn = 3 (pair + single splat
// different registers per row: inexpressible), nor on tile quads of split-K combine-tree plans (short slices in 1-tile
// windows: the next K tile's A has rarely landed, measured +3.5%); the host decides (CT splat_words).
//
// Thread contract (mechanism cap C11): the MATH RISC reads A from L1 itself, so the UNPACK thread must not pop
// cb_a_chunk before the math thread's last load of the window has returned. The math thread posts a tagged release on
// the MATH -> UNPACK mailbox once per window; the unpack thread consumes it before cb_pop_front. The mailbox is shared
// with the unpack-to-dest address handshake of copy_tile and pairs by program order, which is identical on both.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/debug/assert.h"
#include "aten_mm_split_k.hpp"
#include "aten_mm_args.hpp"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#ifdef TRISC_MATH
#include "internal/tt-1xx/cache.h"
#include "internal/tt-1xx/risc_common.h"
#include "llk_math_eltwise_binary_sfpu_init.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#endif
#ifdef TRISC_UNPACK
#include "internal/tt-1xx/cache.h"
#include "internal/tt-1xx/risc_common.h"
#endif

namespace ckl = compute_kernel_lib;

namespace {

// ---- Splat words (UNPACK builds them, MATH pushes them; every thread sees the layout) ----
namespace sw {
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t K_RUN_START[8] = {0, 8, 4, 12, 16, 24, 20, 28};
constexpr uint32_t sweep_k(uint32_t p) { return K_RUN_START[p / 4] + p % 4; }
constexpr uint32_t a_row_offset(uint32_t r) { return (r / FACE_DIM) * 2 * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM; }
constexpr uint32_t a_k_offset(uint32_t k) { return (k / FACE_DIM) * FACE_ELEMS + k % FACE_DIM; }
template <bool ta>
constexpr uint32_t row_off(uint32_t r) {
    return ta ? a_k_offset(r) : a_row_offset(r);
}
template <bool ta>
constexpr uint32_t k_off(uint32_t k) {
    return ta ? a_row_offset(k) : a_k_offset(k);
}
constexpr uint32_t A_HI_BASE = 2 * FACE_ELEMS;
// Words of one A tile: row r at r * WORDS_PER_ROW, sweep position p at [2p] (SFPLOADI upper) / [2p + 1] (lower).
constexpr uint32_t WORDS_PER_ROW = 2 * TILE_DIM;
constexpr uint32_t WORDS_TILE_BYTES =
    TILE_DIM * WORDS_PER_ROW * sizeof(uint32_t);  // 8 KiB (host: SPLAT_WORDS_TILE_BYTES)
constexpr uint32_t WORDS_READY = 0x53504C57;      // 'SPLW' (UNPACK -> MATH): K tile g + 1's words are in L1
constexpr uint32_t WORDS_SKIP = 0x53504C30;       // 'SPL0': K tile g + 1's A had not landed — MATH reads A itself
// Splat register of row r's words: quad LREG6 (QUAD_S); pair LREG6 / LREG7 for the even / odd row of a row pair
// (L_SPLAT0 / L_SPLAT1).
template <uint32_t bn>
constexpr uint32_t row_lreg(uint32_t r) {
    return bn == 2 ? 6 + (r & 1) : 6;
}
static_assert(row_lreg<2>(4) == 6 && row_lreg<2>(5) == 7 && row_lreg<4>(5) == 6, "pair / quad");
}  // namespace sw

// L1 data cache of a TRISC (off at boot unless ENABLE_L1_DATA_CACHE): switched on around the RISC's own L1 reads.
#if defined(ENABLE_L1_DATA_CACHE)
constexpr bool L1_DATA_CACHE_AT_BOOT = true;
#else
constexpr bool L1_DATA_CACHE_AT_BOOT = false;
#endif

#ifdef TRISC_UNPACK
template <bool ta, uint32_t P>
ALWI uint32_t sw_load(const volatile tt_l1_ptr uint32_t* a_lo, const volatile tt_l1_ptr uint32_t* a_hi) {
    constexpr uint32_t o = sw::k_off<ta>(sw::sweep_k(P));
    if constexpr (o >= sw::A_HI_BASE) {
        return a_hi[o - sw::A_HI_BASE];
    } else {
        return a_lo[o];
    }
}

ALWI uint32_t sw_lower(uint32_t x, uint32_t op_lower_hi) {
#if defined(__riscv_xttzbkb) || defined(__riscv_zbkb)
    uint32_t word;
    __asm__("pack %0, %1, %2" : "=r"(word) : "r"(x), "r"(op_lower_hi));
    return word;
#else
    return (op_lower_hi << 16) | (x & 0xFFFF);
#endif
}

// Sweep position P of one row: store its two SFPLOADI words; the element of P + 2 is loaded first (look-ahead).
template <bool ta, uint32_t P>
ALWI void sw_build_step(
    const volatile tt_l1_ptr uint32_t* a_lo,
    const volatile tt_l1_ptr uint32_t* a_hi,
    volatile tt_l1_ptr uint32_t* w,
    uint32_t op_upper,
    uint32_t op_lower_hi,
    uint32_t x0,
    uint32_t x1) {
    uint32_t x2 = 0;
    if constexpr (P + 2 < sw::TILE_DIM) {
        x2 = sw_load<ta, P + 2>(a_lo, a_hi);
    }
    w[2 * P] = op_upper | (x0 >> 16);
    w[2 * P + 1] = sw_lower(x0, op_lower_hi);
    if constexpr (P + 1 < sw::TILE_DIM) {
        sw_build_step<ta, P + 1>(a_lo, a_hi, w, op_upper, op_lower_hi, x1, x2);
    }
}

// The splat words of one A tile's rows [row_lo, row_hi) (its valid rows, cut to the core's row slab; row r's 32 sweep
// positions in sweep order at r * WORDS_PER_ROW).
template <bool ta, uint32_t bn>
__attribute__((noinline)) void sw_build_tile(uint32_t a_tile_l1, uint32_t words_l1, uint32_t row_lo, uint32_t row_hi) {
#pragma GCC unroll 0
    for (uint32_t r = row_lo; r < row_hi; ++r) {
        const volatile tt_l1_ptr uint32_t* a_lo =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(a_tile_l1) + sw::row_off<ta>(r);
        const volatile tt_l1_ptr uint32_t* a_hi = a_lo + sw::A_HI_BASE;
        volatile tt_l1_ptr uint32_t* w =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words_l1) + r * sw::WORDS_PER_ROW;
        const uint32_t x0 = sw_load<ta, 0>(a_lo, a_hi);
        const uint32_t x1 = sw_load<ta, 1>(a_lo, a_hi);
        const uint32_t lreg = sw::row_lreg<bn>(r);
        const uint32_t op_upper = TT_OP_SFPLOADI(lreg, 8, 0);            // SFPLOADI_MOD0_UPPER
        const uint32_t op_lower_hi = TT_OP_SFPLOADI(lreg, 10, 0) >> 16;  // SFPLOADI_MOD0_LOWER
        sw_build_step<ta, 0>(a_lo, a_hi, w, op_upper, op_lower_hi, x0, x1);
    }
}

// UNPACK, after its unpack_b_to_dest(g): build K tile g + 1's words into ring slot `slot_l1` and post READY, or post
// SKIP when K tile g + 1 opens a K window whose A has not landed yet (never waits for A). `a_next`: K tile g + 1's
// first A tile when it is in the current window; else the next window is located from cb_a_chunk's front:
// `next_front_tiles` tiles on (resident panel: the window's index; ring: the window after this one).
template <bool ta, uint32_t bm, uint32_t bn, uint32_t k_chunk_tiles, uint32_t a_tile_bytes, uint32_t a_window_tiles>
ALWI void sw_unpack_next(
    uint32_t cb_a_chunk,
    bool next_window,
    uint32_t a_next,
    uint32_t next_front_tiles,
    uint32_t slot_l1,
    const uint32_t* a_row_lo,
    const uint32_t* a_row_hi) {
    bool ready = true;
    if (next_window) {
        auto& cbi = get_local_cb_interface(cb_a_chunk);
        const uint16_t avail =
            static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb_a_chunk)))) -
            cbi.tiles_acked;
        ready = avail >= next_front_tiles + a_window_tiles;
        uint32_t rd = cbi.fifo_rd_ptr + next_front_tiles * cbi.fifo_page_size;
        if (rd >= cbi.fifo_limit) {
            rd -= cbi.fifo_size;
        }
        a_next = rd << 4;
    }
    if (ready) {
        if constexpr (!L1_DATA_CACHE_AT_BOOT) {
            set_l1_data_cache<true>();
        }
        invalidate_l1_cache();  // the reader rewrote these A lines
        for (uint32_t i = 0; i < bm; ++i) {
            sw_build_tile<ta, bn>(
                a_next + i * k_chunk_tiles * a_tile_bytes,
                slot_l1 + i * sw::WORDS_TILE_BYTES,
                a_row_lo[i],
                a_row_hi[i]);
        }
        if constexpr (!L1_DATA_CACHE_AT_BOOT) {
            set_l1_data_cache<false>();
        }
        asm volatile("fence" ::: "memory");  // the words are in L1 before the token
    }
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, ready ? sw::WORDS_READY : sw::WORDS_SKIP);
}
#endif  // TRISC_UNPACK

// MATH -> UNPACK: "every L1 load of this window's A tiles has returned".
constexpr uint32_t A_WINDOW_RELEASED = 0x414D4D52;  // 'AMMR'
constexpr uint32_t TILE_ROWS = 32;                  // rows of a full A tile (valid rows: 0..TILE_ROWS)

#ifdef TRISC_MATH
using namespace ckernel;

// ---- DEST / tile geometry (32-bit DEST) ----
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t ROWS_PER_GROUP = 4;                                               // tile rows per SFPU load group
constexpr uint32_t GROUPS = TILE_DIM / ROWS_PER_GROUP;                               // 8
constexpr uint32_t GROUPS_PER_FACE = FACE_DIM / ROWS_PER_GROUP;                      // 4
constexpr uint32_t DEST_TILE_ROWS = 1u << DstTileSizeLog2[DstTileShape::Tile32x32];  // SFPU address span of a tile
static_assert(DEST_TILE_ROWS == 64, "four 16-row faces per 32x32 tile");
// One SFPLOAD/SFPSTORE moves four tile rows by eight columns of one face (even columns at an even address, odd at
// +2). The four blocks of tile rows 4g..4g+3 sit at group_base(g) + BLOCK_OFF[*]: face 0 even, face 0 odd, face 1
// even, face 1 odd. After SFPTRANSP of those four blocks, LREG q holds tile row 4g+q (all 32 columns, in a fixed
// lane permutation common to every row, undone by the transpose back). A row-oriented tile stores one row per
// block slot:
//   accumulators C: row r = 4g+q at group_base(g) + BLOCK_OFF[q] (rearranged in place one group at a time);
//   staged B:       rows of the group pair (2h, 2h+1) rearranged together in place: row 8h+q at
//                   group_base(2h) + 2q and row 8h+4+q at group_base(2h) + 16 + 2q (q < 4), so that walking K in the
//                   sweep order K_SWEEP below reads B rows at consecutive slots 0, 2, 4, ..., 62: the B loads of a
//                   k-step are loop-invariant instructions and the DEST address counter advances by 2 per step.
constexpr uint32_t ODD_COLUMNS = 2;
constexpr uint32_t BLOCK_OFF[ROWS_PER_GROUP] = {0, ODD_COLUMNS, FACE_DIM, FACE_DIM + ODD_COLUMNS};
constexpr uint32_t group_base(uint32_t g) {
    return (g % GROUPS_PER_FACE) * ROWS_PER_GROUP + (g / GROUPS_PER_FACE) * 2 * FACE_DIM;
}
constexpr uint32_t row_slot(uint32_t r) { return group_base(r / ROWS_PER_GROUP) + BLOCK_OFF[r % ROWS_PER_GROUP]; }
constexpr uint32_t B_SLOT_STEP = ODD_COLUMNS;  // DEST address step between consecutive k-steps of the sweep

// ---- K sweep order: runs of 4 consecutive k, run starts below; B slot of step p = p * B_SLOT_STEP ----
constexpr uint32_t K_RUNS = TILE_DIM / ROWS_PER_GROUP;  // 8
constexpr uint32_t K_RUN_START[K_RUNS] = {0, 8, 4, 12, 16, 24, 20, 28};
// A tile in L1 (standard TILE layout, fp32): element (r, k) at a_row_offset(r) + a_k_offset(k).
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t a_row_offset(uint32_t r) { return (r / FACE_DIM) * 2 * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM; }
constexpr uint32_t a_k_offset(uint32_t k) { return (k / FACE_DIM) * FACE_ELEMS + k % FACE_DIM; }
// A(r, k) of the logical tile in L1 at AAddr::row(r) + AAddr::k(k): the logical tile itself, or with transpose_a
// the stored tile S = A^T (A(r, k) = S(k, r): the row / column offsets swap). Inside a face the next row of A is
// ROW_STEP words on and the next k is K_STEP words on (every access below stays inside one face along both: row
// pairs / quads start at multiples of 2 / 4, k runs of 4 start at multiples of 4).
template <bool transpose_a>
struct AAddr {
    static constexpr uint32_t row(uint32_t r) { return transpose_a ? a_k_offset(r) : a_row_offset(r); }
    static constexpr uint32_t k(uint32_t k) { return transpose_a ? a_row_offset(k) : a_k_offset(k); }
    static constexpr uint32_t ROW_STEP = transpose_a ? 1 : FACE_DIM;
    static constexpr uint32_t K_STEP = transpose_a ? FACE_DIM : 1;
};
static_assert(AAddr<false>::row(5) + AAddr<false>::k(17) == a_row_offset(5) + a_k_offset(17), "logical A");
static_assert(AAddr<true>::row(5) + AAddr<true>::k(17) == a_row_offset(17) + a_k_offset(5), "stored A^T");
static_assert(AAddr<true>::row(6) + AAddr<true>::ROW_STEP == AAddr<true>::row(7), "row step inside a face");
static_assert(AAddr<true>::k(20) + 3 * AAddr<true>::K_STEP == AAddr<true>::k(23), "k step inside a face");
static_assert(AAddr<false>::row(6) + AAddr<false>::ROW_STEP == AAddr<false>::row(7), "row step inside a face");

constexpr uint32_t b_sweep_slot(uint32_t k) {
    return group_base(2 * (k / 8)) + ((k % 8) < 4 ? 2 * (k % 8) : FACE_DIM + 2 * (k % 8 - 4));
}
static_assert(b_sweep_slot(K_RUN_START[2] + 1) == (2 * ROWS_PER_GROUP + 1) * B_SLOT_STEP, "B sweep slots are linear");
static_assert(b_sweep_slot(K_RUN_START[7] + 3) == (TILE_DIM - 1) * B_SLOT_STEP, "B sweep slots are linear");

// ---- SFPU registers of the rank-1 update ----
// Pair / single: C partial rows LREG0..3, staged B rows LREG4..5 (single: LREG4), splats LREG6..7 (single: LREG5..7).
// Quad (see QUAD_* below): tile 0 partial ping-pongs LREG0 / LREG1, tile 1 LREG2 / LREG3, tiles 2 / 3 in LREG4 / LREG5,
// splat LREG6, B row of tiles 2 / 3 LREG7.
constexpr uint32_t L_B0 = p_sfpu::LREG4;
constexpr uint32_t L_B1 = p_sfpu::LREG5;
constexpr uint32_t L_SPLAT0 = p_sfpu::LREG6;
constexpr uint32_t L_SPLAT1 = p_sfpu::LREG7;
// ADDR_MOD_7: no auto-increment (absolute addressing). ADDR_MOD_6: DEST address counter += B_SLOT_STEP, carried by the
// last B load of a k-step.
constexpr uint32_t AM_FIXED = ADDR_MOD_7;
constexpr uint32_t AM_NEXT_K = ADDR_MOD_6;

// Replay buffer (SFPU half: slots [0, replay_buf_offset)): the loop-invariant body of one k-step.
constexpr uint32_t REPLAY_PAIR = 0;  // tile pair, row pair: 2 B loads + 4 MADs
constexpr uint32_t REPLAY_PAIR_LEN = 6;
constexpr uint32_t REPLAY_PAIR_ONE_ROW_LEN = 4;  // its prefix: 2 B loads + the two L_SPLAT0 MADs (row r0 only)
constexpr uint32_t REPLAY_QUAD_EVEN = 0;  // tile quad, one row, even k-step: 2 SFPLOADMACROs + 2 x (B load + MAD)
constexpr uint32_t REPLAY_QUAD_LEN = 6;
constexpr uint32_t REPLAY_QUAD_ODD = REPLAY_QUAD_EVEN + REPLAY_QUAD_LEN;  // same, odd k-step (ping-pong partners)
static_assert(REPLAY_QUAD_ODD + REPLAY_QUAD_LEN <= ckernel::math::replay_buf_offset, "SFPU replay slots overflow");
constexpr uint32_t REPLAY_SINGLE = 8;  // single, row group: B load + 3 MADs (pair uses [0, 6); quad never with single)
constexpr uint32_t REPLAY_SINGLE_LEN = 4;
static_assert(REPLAY_PAIR + REPLAY_PAIR_LEN <= REPLAY_SINGLE, "pair + single (bn = 3) replay slots overlap");
static_assert(REPLAY_SINGLE + REPLAY_SINGLE_LEN <= ckernel::math::replay_buf_offset, "SFPU replay slots overflow");
constexpr uint32_t L_SPLAT2 = p_sfpu::LREG5;  // single: third splat register (L_B1 is unused during a single sweep)

ALWI void sfpu_load(uint32_t lreg, uint32_t addr) { TT_SFPLOAD(lreg, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, addr); }
ALWI void sfpu_store(uint32_t lreg, uint32_t addr) { TT_SFPSTORE(lreg, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, addr); }
ALWI void reset_dest_counter() { TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D); }
ALWI void mad(uint32_t a, uint32_t b, uint32_t c) { TT_SFPMAD(a, b, c, c, sfpi::SFPMAD_MOD1_OFFSET_NONE); }

// Splat the fp32 element `bits` across the 32 lanes of LREG: upper then lower immediate half.
template <uint32_t LREG>
ALWI void splat_fp32(uint32_t bits) {
    constexpr uint32_t OP_UPPER = TT_OP_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, 0);
    constexpr uint32_t OP_LOWER = TT_OP_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, 0);
    static_assert((OP_UPPER & 0xFFFF) == 0 && (OP_LOWER & 0xFFFF) == 0, "imm16 fills the low half of SFPLOADI");
    TT_INSN(OP_UPPER | (bits >> 16));
#if defined(__riscv_xttzbkb) || defined(__riscv_zbkb)
    uint32_t word;
    __asm__("pack %0, %1, %2" : "=r"(word) : "r"(bits), "r"(OP_LOWER >> 16));
    TT_INSN(word);
#else
    TT_INSN(OP_LOWER | (bits & 0xFFFF));
#endif
}

// Load the 8 native blocks of row groups g0 (-> LREG0..3) and g1 (-> LREG4..7), then SFPTRANSP (both quads at once):
// LREG q = tile row 4*g0 + q, LREG 4+q = tile row 4*g1 + q. SFPTRANSP is an involution, so the same load + transpose
// also takes row-oriented groups back to native blocks.
ALWI void load_group_pair_transposed(uint32_t tile_base, uint32_t g0, uint32_t g1) {
    const uint32_t b0 = tile_base + group_base(g0);
    const uint32_t b1 = tile_base + group_base(g1);
#pragma GCC unroll 4
    for (uint32_t q = 0; q < ROWS_PER_GROUP; ++q) {
        sfpu_load(p_sfpu::LREG0 + q, b0 + BLOCK_OFF[q]);
        sfpu_load(p_sfpu::LREG4 + q, b1 + BLOCK_OFF[q]);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Accumulator layout <-> standard tile layout, in place (each group's rows go back to its own four blocks).
ALWI void transpose_tile_rows(uint32_t dst_tile) {
    const uint32_t tile_base = dst_tile * DEST_TILE_ROWS;
#pragma GCC unroll 0
    for (uint32_t g = 0; g < GROUPS; g += 2) {
        load_group_pair_transposed(tile_base, g, g + 1);
        const uint32_t b0 = tile_base + group_base(g);
        const uint32_t b1 = tile_base + group_base(g + 1);
#pragma GCC unroll 4
        for (uint32_t q = 0; q < ROWS_PER_GROUP; ++q) {
            sfpu_store(p_sfpu::LREG0 + q, b0 + BLOCK_OFF[q]);
            sfpu_store(p_sfpu::LREG4 + q, b1 + BLOCK_OFF[q]);
        }
    }
}

// Staged B tiles: native -> sweep layout, in place: group pair (2h, 2h+1) reads exactly the 8 blocks it writes (8
// loads, SFPTRANSP, 8 stores). Every address is relative to the DEST RWC: the pair body is one constant 16-instruction
// sequence replayed from the replay buffer (the FPU half: transpose_b re-records its own before its transposes), and
// the pair's 8th store carries the step to the next pair (+8 inside a face pair, +24 to the next face pair / tile).
constexpr uint32_t REPLAY_STAGE = ckernel::math::replay_buf_offset;
constexpr uint32_t REPLAY_STAGE_LEN = 16;
constexpr uint32_t AM_PAIR_NEAR = ADDR_MOD_5;  // D += 8: group pair 2h -> 2h + 2 (same face pair)
constexpr uint32_t AM_PAIR_FAR = ADDR_MOD_4;   // D += 24: rows 8..15 -> 16..23, or -> next tile
constexpr uint32_t PAIR_STEP_NEAR = 2 * ROWS_PER_GROUP;
constexpr uint32_t PAIR_STEP_FAR = 2 * FACE_DIM - PAIR_STEP_NEAR;
static_assert(group_base(2) - group_base(0) == PAIR_STEP_NEAR && group_base(4) - group_base(2) == PAIR_STEP_FAR);
static_assert(group_base(6) - group_base(4) == PAIR_STEP_NEAR && DEST_TILE_ROWS - group_base(6) == PAIR_STEP_FAR);

template <uint32_t SB>
ALWI void stage_pair_body() {  // group pair at DEST SB + D: load_group_pair_transposed (g0 at SB, g1 at SB + 4), then
                               // rows 8h + q -> SB + 2q, 8h + 4 + q -> SB + 16 + 2q, minus the last store
    constexpr uint32_t G1 = ROWS_PER_GROUP;
    TTI_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + BLOCK_OFF[0]);
    TTI_SFPLOAD(p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + G1 + BLOCK_OFF[0]);
    TTI_SFPLOAD(p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + BLOCK_OFF[1]);
    TTI_SFPLOAD(p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + G1 + BLOCK_OFF[1]);
    TTI_SFPLOAD(p_sfpu::LREG2, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + BLOCK_OFF[2]);
    TTI_SFPLOAD(p_sfpu::LREG6, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + G1 + BLOCK_OFF[2]);
    TTI_SFPLOAD(p_sfpu::LREG3, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + BLOCK_OFF[3]);
    TTI_SFPLOAD(p_sfpu::LREG7, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, SB + G1 + BLOCK_OFF[3]);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + 0);
    TTI_SFPSTORE(p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + FACE_DIM + 0);
    TTI_SFPSTORE(p_sfpu::LREG1, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + 2);
    TTI_SFPSTORE(p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + FACE_DIM + 2);
    TTI_SFPSTORE(p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + 4);
    TTI_SFPSTORE(p_sfpu::LREG6, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + FACE_DIM + 4);
    TTI_SFPSTORE(p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM_FIXED, SB + 6);
}

template <uint32_t SB, uint32_t AM>
ALWI void stage_pair_last_store() {
    TTI_SFPSTORE(p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, AM, SB + FACE_DIM + 2 * (ROWS_PER_GROUP - 1));
}

// The bn staged tiles (DEST tiles stage_dst..stage_dst + bn - 1): 4 * bn group pairs; the body is recorded while it
// executes for the first pair.
template <uint32_t bn, uint32_t stage_dst>
ALWI void stage_b_rows() {
    constexpr uint32_t SB = stage_dst * DEST_TILE_ROWS;
    static_assert(SB + FACE_DIM + 2 * (ROWS_PER_GROUP - 1) < 1024, "SFPLOAD / SFPSTORE Imm10");
    reset_dest_counter();
    load_replay_buf<ckernel::ExecBool::Exec>(REPLAY_STAGE, REPLAY_STAGE_LEN, [] { stage_pair_body<SB>(); });
    stage_pair_last_store<SB, AM_PAIR_NEAR>();
#pragma GCC unroll 16
    for (uint32_t p = 1; p < 4 * bn; ++p) {
        lltt::replay(REPLAY_STAGE, REPLAY_STAGE_LEN);
        if (p % 2 == 0) {
            stage_pair_last_store<SB, AM_PAIR_NEAR>();
        } else {
            stage_pair_last_store<SB, AM_PAIR_FAR>();
        }
    }
    reset_dest_counter();
}

// transpose_dest<*, is_32bit = true>'s replay content (llk_math_transpose_dest.h, transpose_dest_configure_mop), which
// the stage body overwrites: re-recorded before the transposes of every K tile.
ALWI void record_transpose32_replay() {
    load_replay_buf(ckernel::math::replay_buf_offset, 16, [] {
        TTI_MOVD2B(p_mov::DEST_32B_LOW, 16, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(p_mov::DEST_32B_LOW, 20, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(p_mov::DEST_32B_LOW, 24, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(p_mov::DEST_32B_LOW, 28, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 12);
        TTI_TRNSPSRCB;
        TTI_MOVB2A(0, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 16);
        TTI_MOVB2A(4, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 20);
        TTI_MOVB2A(8, ADDR_MOD_1, p_movb2a::MOV_4_ROWS, 24);
        TTI_MOVD2B(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(p_mov::DEST_NORM, 28, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 12);
        TTI_TRNSPSRCB;
        TTI_MOVB2D(p_mov::DEST_NORM, 16, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 0);
        TTI_MOVB2D(p_mov::DEST_NORM, 20, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 4);
        TTI_MOVB2D(p_mov::DEST_NORM, 24, ADDR_MOD_1, p_movb2d::MOV_4_ROWS, 8);
    });
}

// MATH half of the K tile's one unpack-to-dest call (unpack_b_to_dest): _llk_math_eltwise_unary_datacopy_'s
// unpack-to-dest path (32-bit, no broadcast) for the whole run — one SFPU drain / mailbox / semaphore round trip,
// then the zero-flag clears of every tile's faces exactly as the per-tile datacopy issues them.
template <uint32_t first_dst, uint32_t ntiles>
ALWI void math_b_unpacked() {
    math_unpack_to_dest_math_ready();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(first_dst);
    math::math_unpack_to_dest_tile_ready();
#pragma GCC unroll 4
    for (uint32_t t = 0; t < ntiles; ++t) {
#pragma GCC unroll 4
        for (uint32_t f = 0; f < 4; ++f) {
            TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, get_dest_index_in_faces((first_dst + t) & 3, f));
        }
    }
}

ALWI void zero_tile(uint32_t dst_tile) {
    const uint32_t tile_base = dst_tile * DEST_TILE_ROWS;
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
#pragma GCC unroll 0
    for (uint32_t a = 0; a < DEST_TILE_ROWS; a += ODD_COLUMNS) {
        sfpu_store(p_sfpu::LREG0, tile_base + a);
    }
}

ALWI void zero_partials() {
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
}

// C(acc) row at `addr` += LREG `partial` (LREG `tmp` is clobbered). The 32 products of one K tile are summed in the
// LREG first (two-level summation: fp32 rounding grows with sqrt(K / 32) rather than sqrt(K)).
ALWI void fold_row(uint32_t partial, uint32_t tmp, uint32_t addr) {
    sfpu_load(tmp, addr);
    TT_SFPMAD(tmp, p_sfpu::LCONST_1, partial, partial, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    sfpu_store(partial, addr);
}

// ---- Replay bodies (recorded once per kernel; b* are the DEST bases of the staged B tiles) ----
// Tile pair (j, j+1), row pair (r0, r1): LREG0/1 = C(j)/C(j+1) row r0 partials, LREG2/3 = row r1; splats of
// A[r0, k] in LREG6 and A[r1, k] in LREG7 (pushed by the RISC before the replay).
ALWI void record_pair(uint32_t b0, uint32_t b1) {
    load_replay_buf(REPLAY_PAIR, REPLAY_PAIR_LEN, [b0, b1] {
        TT_SFPLOAD(L_B0, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, b0);
        TT_SFPLOAD(L_B1, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_NEXT_K, b1);
        mad(L_SPLAT0, L_B0, p_sfpu::LREG0);
        mad(L_SPLAT0, L_B1, p_sfpu::LREG1);
        mad(L_SPLAT1, L_B0, p_sfpu::LREG2);
        mad(L_SPLAT1, L_B1, p_sfpu::LREG3);
    });
}

// ---- Tile quad: SFPLOADMACRO configuration and k-step bodies ----
constexpr uint32_t QUAD_P0 = p_sfpu::LREG0;  // tile 0 partial, even k-steps write it
constexpr uint32_t QUAD_Q0 =
    p_sfpu::LREG1;  // tile 0 partial, odd k-steps write it (holds the row's sum after k-step 31)
constexpr uint32_t QUAD_P1 = p_sfpu::LREG2;  // tile 1, same
constexpr uint32_t QUAD_Q1 = p_sfpu::LREG3;
constexpr uint32_t QUAD_C2 = p_sfpu::LREG4;  // tile 2 partial
constexpr uint32_t QUAD_C3 = p_sfpu::LREG5;  // tile 3 partial
constexpr uint32_t QUAD_S = p_sfpu::LREG6;   // splat of A[r, k] (one register: every MAD reading it issues before the
                                             // next k-step's SFPLOADI)
constexpr uint32_t QUAD_BT = p_sfpu::LREG7;  // B row of tiles 2 / 3

// SFPLOADMACRO word: macro `macro`, load into `vd` (VD bit 2 travels in the address's low bit; DEST addresses are
// even).
constexpr uint32_t loadmacro_word(uint32_t macro, uint32_t vd, uint32_t addr_mode, uint32_t addr) {
    return TT_OP_SFPLOADMACRO((macro << 2) | (vd & 3), sfpi::SFPLOAD_MOD0_FMT_SRCB, addr_mode, addr | (vd >> 2));
}

// LoadMacroConfig (SFPU state, programmed once per kernel; nothing else in this kernel uses SFPLOADMACRO or VD >= 12):
// instruction template i = SFPMAD(VA = S, VB = <loaded LReg>, VC = ping-pong partner), sequence i schedules template i
// on the MAD sub-unit with delay 0 and VB = the loaded LReg (sequence byte bit 7); Misc = 0 (no scheduled stores,
// delays count cycles). Templates are written through the backdoor (an instruction with VD = 12 + i).
ALWI void quad_loadmacro_config() {
    TTI_SFPMAD(QUAD_S, 0, QUAD_Q0, 12, sfpi::SFPMAD_MOD1_OFFSET_NONE);  // T0: tile 0, even k-step: P0 = S * B + Q0
    TTI_SFPMAD(QUAD_S, 0, QUAD_P0, 13, sfpi::SFPMAD_MOD1_OFFSET_NONE);  // T1: tile 0, odd k-step:  Q0 = S * B + P0
    TTI_SFPMAD(QUAD_S, 0, QUAD_Q1, 14, sfpi::SFPMAD_MOD1_OFFSET_NONE);  // T2: tile 1, even k-step
    TTI_SFPMAD(QUAD_S, 0, QUAD_P1, 15, sfpi::SFPMAD_MOD1_OFFSET_NONE);  // T3: tile 1, odd k-step
    TTI_SFPNOP;
    constexpr uint32_t MAD_VB_IS_LOADED = 0x80;
    constexpr uint32_t TEMPLATE_0 = 4;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) {
        TT_SFPCONFIG((MAD_VB_IS_LOADED | (TEMPLATE_0 + i)) << 8, sfpi::SFPCONFIG_DEST_MACRO_SEQ0 + i, 1);
        TTI_SFPNOP;  // a SFPCONFIG of LoadMacroConfig needs one instruction before its first use
    }
    TTI_SFPCONFIG(0, sfpi::SFPCONFIG_DEST_MACRO_CTRL, 1);
    TTI_SFPNOP;
}

// k-step bodies (b* = DEST bases of the staged tiles): tiles 0 / 1 load their B rows through macros (even: macros 0 / 2
// into P0 / P1, odd: macros 1 / 3 into Q0 / Q1), tiles 2 / 3 load into LREG7 and MAD; the last load advances the DEST
// counter. No regular MAD lands on the MAD sub-unit in the cycle of a scheduled one (they run 1 cycle after their
// load).
ALWI void record_quad(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
    load_replay_buf(REPLAY_QUAD_EVEN, REPLAY_QUAD_LEN, [b0, b1, b2, b3] {
        TT_INSN(loadmacro_word(0, QUAD_P0, AM_FIXED, b0));
        TT_INSN(loadmacro_word(2, QUAD_P1, AM_FIXED, b1));
        TT_SFPLOAD(QUAD_BT, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, b2);
        mad(QUAD_S, QUAD_BT, QUAD_C2);
        TT_SFPLOAD(QUAD_BT, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_NEXT_K, b3);
        mad(QUAD_S, QUAD_BT, QUAD_C3);
    });
    load_replay_buf(REPLAY_QUAD_ODD, REPLAY_QUAD_LEN, [b0, b1, b2, b3] {
        TT_INSN(loadmacro_word(1, QUAD_Q0, AM_FIXED, b0));
        TT_INSN(loadmacro_word(3, QUAD_Q1, AM_FIXED, b1));
        TT_SFPLOAD(QUAD_BT, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_FIXED, b2);
        mad(QUAD_S, QUAD_BT, QUAD_C2);
        TT_SFPLOAD(QUAD_BT, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_NEXT_K, b3);
        mad(QUAD_S, QUAD_BT, QUAD_C3);
    });
}

// Single (one staged tile at DEST base b0), row group: LREG0..2 += (LREG5, LREG6, LREG7) * B row; the B load carries
// the per-k-step DEST advance. Row 3's MAD (LREG5 re-splatted) is pushed by the RISC after the replay.
ALWI void record_single(uint32_t b0) {
    load_replay_buf(REPLAY_SINGLE, REPLAY_SINGLE_LEN, [b0] {
        TT_SFPLOAD(L_B0, sfpi::SFPLOAD_MOD0_FMT_SRCB, AM_NEXT_K, b0);
        mad(L_SPLAT2, L_B0, p_sfpu::LREG0);
        mad(L_SPLAT0, L_B0, p_sfpu::LREG1);
        mad(L_SPLAT1, L_B0, p_sfpu::LREG2);
    });
}

// ---- Unrolled k sweep (compile-time A offsets) ----
// Sweep position p (0..31) visits k = K_RUN_START[p / 4] + p % 4 (B slot 2p). A word offsets >= A_HI_BASE are
// addressed from a second base (row base + A_HI_BASE) so every load's immediate fits the signed 12-bit byte offset
// (transpose_a: k >= 16 sits 512..752 words on).
constexpr uint32_t sweep_k(uint32_t p) { return K_RUN_START[p / ROWS_PER_GROUP] + p % ROWS_PER_GROUP; }
constexpr uint32_t A_HI_BASE = 2 * FACE_ELEMS;

// A element of sweep position P of the row at a_lo, plus D words (D = row offset inside the pair / group).
template <bool transpose_a, uint32_t P, uint32_t D = 0>
ALWI uint32_t load_a(volatile tt_l1_ptr uint32_t* a_lo, volatile tt_l1_ptr uint32_t* a_hi) {
    constexpr uint32_t o = AAddr<transpose_a>::k(sweep_k(P)) + D;
    if constexpr (o >= A_HI_BASE) {
        return a_hi[o - A_HI_BASE];
    } else {
        return a_lo[o];
    }
}

#define ATEN_MM_NOINLINE __attribute__((noinline))

// Tile pair: k-step P splats (x0, y0) = A[r0, k], A[r1, k] and replays [2 B loads, 4 MADs]; it carries step P + 1's
// pair and loads step P + 2's. ROWS = 1 (exact tail: an odd last valid row r0): x0 only, and only the body's prefix
// [2 B loads, the two L_SPLAT0 MADs] — row r0's instruction stream of the two-row step.
template <bool transpose_a, uint32_t P, uint32_t ROWS>
ALWI void pair_step(
    volatile tt_l1_ptr uint32_t* a_lo,
    volatile tt_l1_ptr uint32_t* a_hi,
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1) {
    static_assert(ROWS == 1 || ROWS == 2, "a row pair or its one-row tail");
    using A = AAddr<transpose_a>;
    uint32_t x2 = 0, y2 = 0;
    if constexpr (P + 2 < TILE_DIM) {
        x2 = load_a<transpose_a, P + 2>(a_lo, a_hi);
        if constexpr (ROWS == 2) {
            y2 = load_a<transpose_a, P + 2, A::ROW_STEP>(a_lo, a_hi);
        }
    }
    splat_fp32<L_SPLAT0>(x0);
    if constexpr (ROWS == 2) {
        splat_fp32<L_SPLAT1>(y0);
        lltt::replay(REPLAY_PAIR, REPLAY_PAIR_LEN);
    } else {
        lltt::replay(REPLAY_PAIR, REPLAY_PAIR_ONE_ROW_LEN);
    }
    if constexpr (P + 1 < TILE_DIM) {
        pair_step<transpose_a, P + 1, ROWS>(a_lo, a_hi, x1, y1, x2, y2);
    }
}

// C(j0) += A @ B(j0), C(j0+1) += A @ B(j0+1) over the tile's rows [row_lo, row_hi) (row_lo even: the host aligns row
// slabs): row pairs, one replayed k-step per (splat, splat); with TAIL_ROWS = 1 (compile time: M % 32 is odd) an odd
// row count ends with its last row alone.
template <bool transpose_a, uint32_t TAIL_ROWS>
ATEN_MM_NOINLINE void rank1_tile_pair(
    volatile tt_l1_ptr uint32_t* a_tile, uint32_t c0, uint32_t c1, uint32_t row_lo, uint32_t row_hi) {
    static_assert(TAIL_ROWS < 2, "M % 32 mod 2");
    using A = AAddr<transpose_a>;
    const uint32_t rows = row_hi - row_lo;
    const uint32_t pair_end = row_lo + (TAIL_ROWS != 0 ? (rows & ~1u) : rows);
#pragma GCC unroll 0
    for (uint32_t r0 = row_lo; r0 < pair_end; r0 += 2) {
        // r0 even: r0 + 1 is the next row of the same face (ROW_STEP words on)
        volatile tt_l1_ptr uint32_t* a_lo = a_tile + A::row(r0);
        volatile tt_l1_ptr uint32_t* a_hi = a_lo + A_HI_BASE;
        const uint32_t x0 = load_a<transpose_a, 0>(a_lo, a_hi);
        const uint32_t y0 = load_a<transpose_a, 0, A::ROW_STEP>(a_lo, a_hi);
        const uint32_t x1 = load_a<transpose_a, 1>(a_lo, a_hi);
        const uint32_t y1 = load_a<transpose_a, 1, A::ROW_STEP>(a_lo, a_hi);
        zero_partials();
        reset_dest_counter();
        pair_step<transpose_a, 0, 2>(a_lo, a_hi, x0, y0, x1, y1);
        reset_dest_counter();
        const uint32_t slot_r0 = row_slot(r0);
        const uint32_t slot_r1 = slot_r0 + ODD_COLUMNS;  // row_slot(r0 + 1) for even r0
        fold_row(p_sfpu::LREG0, L_B0, c0 + slot_r0);
        fold_row(p_sfpu::LREG1, L_B1, c1 + slot_r0);
        fold_row(p_sfpu::LREG2, L_B0, c0 + slot_r1);
        fold_row(p_sfpu::LREG3, L_B1, c1 + slot_r1);
    }
    if constexpr (TAIL_ROWS != 0) {
        if (rows & 1u) {
            const uint32_t r0 = row_hi - 1;  // even
            volatile tt_l1_ptr uint32_t* a_lo = a_tile + A::row(r0);
            volatile tt_l1_ptr uint32_t* a_hi = a_lo + A_HI_BASE;
            const uint32_t x0 = load_a<transpose_a, 0>(a_lo, a_hi);
            const uint32_t x1 = load_a<transpose_a, 1>(a_lo, a_hi);
            zero_partials();
            reset_dest_counter();
            pair_step<transpose_a, 0, 1>(a_lo, a_hi, x0, 0, x1, 0);
            reset_dest_counter();
            const uint32_t slot_r0 = row_slot(r0);
            fold_row(p_sfpu::LREG0, L_B0, c0 + slot_r0);
            fold_row(p_sfpu::LREG1, L_B1, c1 + slot_r0);
        }
    }
}

// Tile quad: k-step P splats x0 = A[r, k] into QUAD_S and replays its body (even / odd); it carries steps P + 1..P + 3
// and loads step P + 4.
template <bool transpose_a, uint32_t P>
ALWI void quad_step(
    volatile tt_l1_ptr uint32_t* a_lo,
    volatile tt_l1_ptr uint32_t* a_hi,
    uint32_t x0,
    uint32_t x1,
    uint32_t x2,
    uint32_t x3) {
    uint32_t x4 = 0;
    if constexpr (P + 4 < TILE_DIM) {
        x4 = load_a<transpose_a, P + 4>(a_lo, a_hi);
    }
    splat_fp32<QUAD_S>(x0);
    lltt::replay((P % 2 == 0) ? REPLAY_QUAD_EVEN : REPLAY_QUAD_ODD, REPLAY_QUAD_LEN);
    if constexpr (P + 1 < TILE_DIM) {
        quad_step<transpose_a, P + 1>(a_lo, a_hi, x1, x2, x3, x4);
    }
}

// C(j0..j0+3) += A @ B(j0..j0+3) over the tile's rows [row_lo, row_hi): one row at a time, each splat feeds four MADs.
// 32 k-steps (even count): the tile 0 / 1 sums end in Q0 / Q1. The next row's first four elements are loaded before
// this row's fold.
template <bool transpose_a>
ATEN_MM_NOINLINE void rank1_tile_quad(
    volatile tt_l1_ptr uint32_t* a_tile,
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t row_lo,
    uint32_t row_hi) {
    static_assert(TILE_DIM % 2 == 0, "the ping-pong sums end in Q0 / Q1");
    using A = AAddr<transpose_a>;
    if (row_lo >= row_hi) {
        return;  // no row of this tile in the core's slab (or past the tensor)
    }
    volatile tt_l1_ptr uint32_t* a_lo = a_tile + A::row(row_lo);
    volatile tt_l1_ptr uint32_t* a_hi = a_lo + A_HI_BASE;
    uint32_t x0 = load_a<transpose_a, 0>(a_lo, a_hi);
    uint32_t x1 = load_a<transpose_a, 1>(a_lo, a_hi);
    uint32_t x2 = load_a<transpose_a, 2>(a_lo, a_hi);
    uint32_t x3 = load_a<transpose_a, 3>(a_lo, a_hi);
#pragma GCC unroll 0
    for (uint32_t r = row_lo; r < row_hi; ++r) {
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_Q0, 0);  // k-step 0 reads Q0 / Q1 as the running partial
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_Q1, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_C2, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_C3, 0);
        reset_dest_counter();
        quad_step<transpose_a, 0>(a_lo, a_hi, x0, x1, x2, x3);
        a_lo = a_tile + A::row(r + 1 < row_hi ? r + 1 : r);  // the last row re-reads itself (never splatted)
        a_hi = a_lo + A_HI_BASE;
        x0 = load_a<transpose_a, 0>(a_lo, a_hi);
        x1 = load_a<transpose_a, 1>(a_lo, a_hi);
        x2 = load_a<transpose_a, 2>(a_lo, a_hi);
        x3 = load_a<transpose_a, 3>(a_lo, a_hi);
        reset_dest_counter();
        TTI_SFPNOP;  // scheduled MADs are not auto-stalled: one cycle before the fold reads Q0 / Q1
        const uint32_t slot = row_slot(r);
        fold_row(QUAD_Q0, QUAD_BT, c0 + slot);
        fold_row(QUAD_Q1, QUAD_BT, c1 + slot);
        fold_row(QUAD_C2, QUAD_BT, c2 + slot);
        fold_row(QUAD_C3, QUAD_BT, c3 + slot);
    }
}

// ---- Splat words path (MATH): the same k-step bodies, the splat words loaded ready-made from L1 ----
static_assert(TT_OP_SFPLOADI(sw::row_lreg<4>(0), 8, 0) == TT_OP_SFPLOADI(QUAD_S, sfpi::SFPLOADI_MOD0_UPPER, 0), "quad");
static_assert(
    TT_OP_SFPLOADI(sw::row_lreg<4>(0), 10, 0) == TT_OP_SFPLOADI(QUAD_S, sfpi::SFPLOADI_MOD0_LOWER, 0), "quad");
static_assert(sw::row_lreg<2>(0) == L_SPLAT0 && sw::row_lreg<2>(1) == L_SPLAT1, "pair splat registers");
static_assert(sw::sweep_k(13) == sweep_k(13) && sw::k_off<true>(21) == AAddr<true>::k(21), "builder geometry");

// Quad words k-step P: push the ready word pair of position P (the two SFPLOADI words splat_fp32 builds) and replay the
// same body; loads position P + 2's pair first.
template <uint32_t P>
ALWI void quad_step_words(volatile tt_l1_ptr uint32_t* w, uint32_t u0, uint32_t l0, uint32_t u1, uint32_t l1) {
    uint32_t u2 = 0, l2 = 0;
    if constexpr (P + 2 < TILE_DIM) {
        u2 = w[2 * (P + 2)];
        l2 = w[2 * (P + 2) + 1];
    }
    TT_INSN(u0);
    TT_INSN(l0);
    lltt::replay((P % 2 == 0) ? REPLAY_QUAD_EVEN : REPLAY_QUAD_ODD, REPLAY_QUAD_LEN);
    if constexpr (P + 1 < TILE_DIM) {
        quad_step_words<P + 1>(w, u1, l1, u2, l2);
    }
}

// rank1_tile_quad with the words of the tile's rows [row_lo, row_hi) at `words` (row r at r * WORDS_PER_ROW).
ATEN_MM_NOINLINE void rank1_tile_quad_words(
    volatile tt_l1_ptr uint32_t* words,
    uint32_t c0,
    uint32_t c1,
    uint32_t c2,
    uint32_t c3,
    uint32_t row_lo,
    uint32_t row_hi) {
    if (row_lo >= row_hi) {
        return;  // no row of this tile in the core's slab (or past the tensor)
    }
    volatile tt_l1_ptr uint32_t* w = words + row_lo * sw::WORDS_PER_ROW;
    uint32_t u0 = w[0], l0 = w[1], u1 = w[2], l1 = w[3];
#pragma GCC unroll 0
    for (uint32_t r = row_lo; r < row_hi; ++r) {
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_Q0, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_Q1, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_C2, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, QUAD_C3, 0);
        reset_dest_counter();
        quad_step_words<0>(w, u0, l0, u1, l1);
        w = words + (r + 1 < row_hi ? r + 1 : r) * sw::WORDS_PER_ROW;  // the last row re-reads itself (never pushed)
        u0 = w[0];
        l0 = w[1];
        u1 = w[2];
        l1 = w[3];
        reset_dest_counter();
        TTI_SFPNOP;  // scheduled MADs are not auto-stalled: one cycle before the fold reads Q0 / Q1
        const uint32_t slot = row_slot(r);
        fold_row(QUAD_Q0, QUAD_BT, c0 + slot);
        fold_row(QUAD_Q1, QUAD_BT, c1 + slot);
        fold_row(QUAD_C2, QUAD_BT, c2 + slot);
        fold_row(QUAD_C3, QUAD_BT, c3 + slot);
    }
}

// Pair words k-step P: row r0's words at w, row r1's at w + WORDS_PER_ROW; the same push order as pair_step (x0 upper,
// lower, y0 upper, lower, replay). Loads step P + 1's words first.
template <uint32_t P, uint32_t ROWS>
ALWI void pair_step_words(volatile tt_l1_ptr uint32_t* w, uint32_t ux, uint32_t lx, uint32_t uy, uint32_t ly) {
    uint32_t ux1 = 0, lx1 = 0, uy1 = 0, ly1 = 0;
    if constexpr (P + 1 < TILE_DIM) {
        ux1 = w[2 * (P + 1)];
        lx1 = w[2 * (P + 1) + 1];
        if constexpr (ROWS == 2) {
            uy1 = w[sw::WORDS_PER_ROW + 2 * (P + 1)];
            ly1 = w[sw::WORDS_PER_ROW + 2 * (P + 1) + 1];
        }
    }
    TT_INSN(ux);
    TT_INSN(lx);
    if constexpr (ROWS == 2) {
        TT_INSN(uy);
        TT_INSN(ly);
        lltt::replay(REPLAY_PAIR, REPLAY_PAIR_LEN);
    } else {
        lltt::replay(REPLAY_PAIR, REPLAY_PAIR_ONE_ROW_LEN);
    }
    if constexpr (P + 1 < TILE_DIM) {
        pair_step_words<P + 1, ROWS>(w, ux1, lx1, uy1, ly1);
    }
}

// rank1_tile_pair with the words of the tile's rows [row_lo, row_hi) at `words` (row_lo even).
template <uint32_t TAIL_ROWS>
ATEN_MM_NOINLINE void rank1_tile_pair_words(
    volatile tt_l1_ptr uint32_t* words, uint32_t c0, uint32_t c1, uint32_t row_lo, uint32_t row_hi) {
    static_assert(TAIL_ROWS < 2, "M % 32 mod 2");
    const uint32_t rows = row_hi - row_lo;
    const uint32_t pair_end = row_lo + (TAIL_ROWS != 0 ? (rows & ~1u) : rows);
#pragma GCC unroll 0
    for (uint32_t r0 = row_lo; r0 < pair_end; r0 += 2) {
        volatile tt_l1_ptr uint32_t* w = words + r0 * sw::WORDS_PER_ROW;
        const uint32_t ux = w[0], lx = w[1], uy = w[sw::WORDS_PER_ROW], ly = w[sw::WORDS_PER_ROW + 1];
        zero_partials();
        reset_dest_counter();
        pair_step_words<0, 2>(w, ux, lx, uy, ly);
        reset_dest_counter();
        const uint32_t slot_r0 = row_slot(r0);
        const uint32_t slot_r1 = slot_r0 + ODD_COLUMNS;
        fold_row(p_sfpu::LREG0, L_B0, c0 + slot_r0);
        fold_row(p_sfpu::LREG1, L_B1, c1 + slot_r0);
        fold_row(p_sfpu::LREG2, L_B0, c0 + slot_r1);
        fold_row(p_sfpu::LREG3, L_B1, c1 + slot_r1);
    }
    if constexpr (TAIL_ROWS != 0) {
        if (rows & 1u) {
            const uint32_t r0 = row_hi - 1;  // even
            volatile tt_l1_ptr uint32_t* w = words + r0 * sw::WORDS_PER_ROW;
            const uint32_t ux = w[0], lx = w[1];
            zero_partials();
            reset_dest_counter();
            pair_step_words<0, 1>(w, ux, lx, 0, 0);
            reset_dest_counter();
            const uint32_t slot_r0 = row_slot(r0);
            fold_row(p_sfpu::LREG0, L_B0, c0 + slot_r0);
            fold_row(p_sfpu::LREG1, L_B1, c1 + slot_r0);
        }
    }
}

// Single, row group (r0..r0+3): k-step P splats rows 0..2 into LREG5 / LREG6 / LREG7, replays [B load (DEST counter
// advances), 3 MADs], then splats row 3 into LREG5 and MADs it. It loads step P + 1's four elements during step P.
// ROWS < 4 (exact tail group: rows r0..r0+ROWS-1 only): the same splats for those rows and the body's prefix
// [B load, ROWS MADs] — each row's instruction stream of the four-row step.
template <bool transpose_a, uint32_t P, uint32_t ROWS>
ALWI void single_step(
    volatile tt_l1_ptr uint32_t* a_lo,
    volatile tt_l1_ptr uint32_t* a_hi,
    uint32_t x0,
    uint32_t x1,
    uint32_t x2,
    uint32_t x3) {
    static_assert(ROWS >= 1 && ROWS <= ROWS_PER_GROUP, "a row group or its tail");
    using A = AAddr<transpose_a>;
    uint32_t n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    if constexpr (P + 1 < TILE_DIM) {
        n0 = load_a<transpose_a, P + 1>(a_lo, a_hi);
        if constexpr (ROWS >= 2) {
            n1 = load_a<transpose_a, P + 1, A::ROW_STEP>(a_lo, a_hi);
        }
    }
    splat_fp32<L_SPLAT2>(x0);
    if constexpr (ROWS >= 2) {
        splat_fp32<L_SPLAT0>(x1);
    }
    if constexpr (P + 1 < TILE_DIM) {
        if constexpr (ROWS >= 3) {
            n2 = load_a<transpose_a, P + 1, 2 * A::ROW_STEP>(a_lo, a_hi);
        }
        if constexpr (ROWS >= 4) {
            n3 = load_a<transpose_a, P + 1, 3 * A::ROW_STEP>(a_lo, a_hi);
        }
    }
    if constexpr (ROWS >= 3) {
        splat_fp32<L_SPLAT1>(x2);
    }
    lltt::replay(REPLAY_SINGLE, ROWS >= 3 ? REPLAY_SINGLE_LEN : 1 + ROWS);
    if constexpr (ROWS == 4) {
        splat_fp32<L_SPLAT2>(x3);
        TTI_SFPMAD(L_SPLAT2, L_B0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPMAD_MOD1_OFFSET_NONE);
    }
    if constexpr (P + 1 < TILE_DIM) {
        single_step<transpose_a, P + 1, ROWS>(a_lo, a_hi, n0, n1, n2, n3);
    }
}

// C(j0) += A @ B(j0) over the tile's rows [row_lo, row_hi) (row_lo a multiple of four: the host aligns row slabs)
// (single staged tile, its B row loads recorded in REPLAY_SINGLE): row groups of four, one splat per row; the B load is
// loop-invariant (DEST counter advances per k-step). TAIL_ROWS (compile time: M % 32 mod 4): a valid row count that is
// not a multiple of four ends with a group of TAIL_ROWS rows.
template <bool transpose_a, uint32_t TAIL_ROWS>
ATEN_MM_NOINLINE void rank1_tile_single(
    volatile tt_l1_ptr uint32_t* a_tile, uint32_t c0, uint32_t row_lo, uint32_t row_hi) {
    static_assert(TAIL_ROWS < ROWS_PER_GROUP, "M % 32 mod 4");
    using A = AAddr<transpose_a>;
    const uint32_t rows = row_hi - row_lo;
    const uint32_t g0 = row_lo / ROWS_PER_GROUP;
    const uint32_t full_groups = rows / ROWS_PER_GROUP;
#pragma GCC unroll 0
    for (uint32_t rg = g0; rg < g0 + full_groups; ++rg) {
        volatile tt_l1_ptr uint32_t* a_lo = a_tile + A::row(rg * ROWS_PER_GROUP);  // rows r0..r0+3: one face
        volatile tt_l1_ptr uint32_t* a_hi = a_lo + A_HI_BASE;
        const uint32_t x0 = load_a<transpose_a, 0>(a_lo, a_hi);
        const uint32_t x1 = load_a<transpose_a, 0, A::ROW_STEP>(a_lo, a_hi);
        const uint32_t x2 = load_a<transpose_a, 0, 2 * A::ROW_STEP>(a_lo, a_hi);
        const uint32_t x3 = load_a<transpose_a, 0, 3 * A::ROW_STEP>(a_lo, a_hi);
        zero_partials();
        reset_dest_counter();
        single_step<transpose_a, 0, ROWS_PER_GROUP>(a_lo, a_hi, x0, x1, x2, x3);
        reset_dest_counter();
        const uint32_t base = c0 + group_base(rg);
        fold_row(p_sfpu::LREG0, L_B0, base + BLOCK_OFF[0]);
        fold_row(p_sfpu::LREG1, L_B0, base + BLOCK_OFF[1]);
        fold_row(p_sfpu::LREG2, L_B0, base + BLOCK_OFF[2]);
        fold_row(p_sfpu::LREG3, L_B0, base + BLOCK_OFF[3]);
    }
    if constexpr (TAIL_ROWS != 0) {
        if (rows % ROWS_PER_GROUP != 0) {  // only an image's last M tile: row_hi == M % 32
            const uint32_t rg = g0 + full_groups;
            volatile tt_l1_ptr uint32_t* a_lo = a_tile + A::row(rg * ROWS_PER_GROUP);
            volatile tt_l1_ptr uint32_t* a_hi = a_lo + A_HI_BASE;
            const uint32_t x0 = load_a<transpose_a, 0>(a_lo, a_hi);
            uint32_t x1 = 0, x2 = 0;
            if constexpr (TAIL_ROWS >= 2) {
                x1 = load_a<transpose_a, 0, A::ROW_STEP>(a_lo, a_hi);
            }
            if constexpr (TAIL_ROWS >= 3) {
                x2 = load_a<transpose_a, 0, 2 * A::ROW_STEP>(a_lo, a_hi);
            }
            zero_partials();
            reset_dest_counter();
            single_step<transpose_a, 0, TAIL_ROWS>(a_lo, a_hi, x0, x1, x2, 0);
            reset_dest_counter();
            const uint32_t base = c0 + group_base(rg);
            fold_row(p_sfpu::LREG0, L_B0, base + BLOCK_OFF[0]);
            if constexpr (TAIL_ROWS >= 2) {
                fold_row(p_sfpu::LREG1, L_B0, base + BLOCK_OFF[1]);
            }
            if constexpr (TAIL_ROWS >= 3) {
                fold_row(p_sfpu::LREG2, L_B0, base + BLOCK_OFF[2]);
            }
        }
    }
}

// Tile-group split of the bn staged tiles: quads (when bn is a multiple of 4), else pairs, then one single.
template <uint32_t bn>
constexpr bool USE_QUADS = (bn % 4 == 0);

// Program the SFPU part of the block op once per kernel: ADDR_MOD_6 (+B_SLOT_STEP per k-step) and the replay bodies
// for this block shape (the staged B tiles sit at fixed DEST slots: stage_dst + j).
template <uint32_t bn, uint32_t stage_dst>
ALWI void math_sfpu_matmul_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = static_cast<int>(B_SLOT_STEP)},
    }
        .set(AM_NEXT_K);
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = static_cast<int>(PAIR_STEP_NEAR)},
    }
        .set(AM_PAIR_NEAR);
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = static_cast<int>(PAIR_STEP_FAR)},
    }
        .set(AM_PAIR_FAR);
    constexpr uint32_t b = stage_dst * DEST_TILE_ROWS;
    if constexpr (USE_QUADS<bn>) {
        static_assert(bn == 4, "one tile quad per k-step (C10: bn*(bm+1) <= 8)");
        quad_loadmacro_config();
        record_quad(b, b + DEST_TILE_ROWS, b + 2 * DEST_TILE_ROWS, b + 3 * DEST_TILE_ROWS);
    } else if constexpr (bn >= 2) {
        static_assert(bn <= 3, "pairs replay one tile pair (C10: bn*(bm+1) <= 8)");
        record_pair(b, b + DEST_TILE_ROWS);
    }
    if constexpr (!USE_QUADS<bn> && bn % 2 == 1) {
        record_single(b + (bn - 1) * DEST_TILE_ROWS);
    }
}

// ---- L1 data cache of the math RISC (A reads) ----
// The firmware boots TRISCs with the L1 data cache off, so every A element read would be an uncached L1 load that
// stalls the in-order RISC before it can build the splat. The cache is switched on for the window's rank-1 work
// (as triangle_solve does), invalidated first (the reader rewrote these lines), and restored before the release.
ALWI void math_a_window_begin() {
    if constexpr (!L1_DATA_CACHE_AT_BOOT) {
        set_l1_data_cache<true>();
    }
    invalidate_l1_cache();
}

ALWI void math_a_window_end() {
    if constexpr (!L1_DATA_CACHE_AT_BOOT) {
        set_l1_data_cache<false>();
        invalidate_l1_cache();
    }
    // C11: every L1 load of this window's A has returned (the instruction words built from them are issued).
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, A_WINDOW_RELEASED);
}

// ---- Block-level steps of sfpu_fp32_matmul_block (MATH thread) ----

template <uint32_t block_tiles>
ALWI void math_zero_accumulators() {
    _llk_math_eltwise_sfpu_start_(0);
    reset_dest_counter();
#pragma GCC unroll 0
    for (uint32_t t = 0; t < block_tiles; ++t) {
        zero_tile(t);
    }
    _llk_math_eltwise_sfpu_done_();
}

// One K tile kk of the window: rearrange the bn staged B tiles row-oriented, then C(i, j) += A(i, kk) @ B_j for the
// whole block over A tile i's rows [a_row_lo[i], a_row_hi[i]) (its valid rows, cut to the core's row slab) — each
// splat reused across a tile pair (j, j+1), each staged B row across a row pair. m_rows_last (M % 32, or 32) fixes the
// one partial row count the tails must cover. row_slabs: every A tile's rows fold into the one 1 x bn accumulator set
// (the slab's rows are disjoint mod 32).
template <
    uint32_t bm,
    uint32_t bn,
    uint32_t k_chunk_tiles,
    uint32_t a_tile_bytes,
    uint32_t stage_dst,
    bool transpose_a,
    uint32_t m_rows_last,
    bool splat_words,
    bool row_slabs>
ALWI void math_rank1_k_tile(
    uint32_t a_window_l1, uint32_t kk, const uint32_t* a_row_lo, const uint32_t* a_row_hi, uint32_t words_l1) {
    _llk_math_eltwise_sfpu_start_(0);
    reset_dest_counter();  // every SFPU address below is absolute within the DEST section
#if !defined(ATEN_MM_ABLATE_FP32_STAGE) && !defined(SKIP_COMPUTE)  // perf-only ablation: B rearrangement skipped
    stage_b_rows<bn, stage_dst>();                                 // native -> sweep layout
#endif
#if !defined(ATEN_MM_ABLATE_FP32_RANK1) && !defined(SKIP_COMPUTE)  // perf-only ablation: rank-1 sweep skipped
#pragma GCC unroll 0
    for (uint32_t i = 0; i < bm; ++i) {
        volatile tt_l1_ptr uint32_t* a_tile =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_window_l1 + (i * k_chunk_tiles + kk) * a_tile_bytes);
        const uint32_t c = row_slabs ? 0 : i * bn * DEST_TILE_ROWS;
        const uint32_t lo = a_row_lo[i];
        const uint32_t hi = a_row_hi[i];  // <= 32, M % 32 (an image's last M tile) or lo (nothing to sweep)
        // Splat words: K tile kk's words were built (words_l1 != 0: A tile i's at words_l1 + i * WORDS_TILE_BYTES).
        [[maybe_unused]] volatile tt_l1_ptr uint32_t* words =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words_l1 + i * sw::WORDS_TILE_BYTES);
        if constexpr (USE_QUADS<bn>) {
            if constexpr (splat_words) {
                if (words_l1 != 0) {
                    rank1_tile_quad_words(
                        words, c, c + DEST_TILE_ROWS, c + 2 * DEST_TILE_ROWS, c + 3 * DEST_TILE_ROWS, lo, hi);
                    continue;
                }
            }
            rank1_tile_quad<transpose_a>(
                a_tile, c, c + DEST_TILE_ROWS, c + 2 * DEST_TILE_ROWS, c + 3 * DEST_TILE_ROWS, lo, hi);
        } else {
            if constexpr (splat_words) {
                static_assert(bn == 2, "splat words: tile quad or tile pair");
                if (words_l1 != 0) {
                    rank1_tile_pair_words<m_rows_last % 2>(words, c, c + DEST_TILE_ROWS, lo, hi);
                    continue;
                }
            }
            if constexpr (bn >= 2) {
                rank1_tile_pair<transpose_a, m_rows_last % 2>(a_tile, c, c + DEST_TILE_ROWS, lo, hi);
            }
            if constexpr (bn % 2 == 1) {
                rank1_tile_single<transpose_a, m_rows_last % ROWS_PER_GROUP>(
                    a_tile, c + (bn - 1) * DEST_TILE_ROWS, lo, hi);
            }
        }
    }
#else
    (void)a_window_l1;
    (void)kk;
    (void)a_row_lo;
    (void)a_row_hi;
    (void)words_l1;
#endif
    _llk_math_eltwise_sfpu_done_();
}

template <uint32_t block_tiles>
ALWI void math_restore_accumulators() {
    _llk_math_eltwise_sfpu_start_(0);
    reset_dest_counter();
#pragma GCC unroll 0
    for (uint32_t t = 0; t < block_tiles; ++t) {
        transpose_tile_rows(t);  // row-oriented -> standard tile layout
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif  // TRISC_MATH

#ifdef TRISC_UNPACK
// UNPACK half of the K tile's one unpack-to-dest call: _llk_unpack_A_mop_config_'s unpack-to-dest MOP (one UNPACR per
// face, L1 and DEST face counters both advancing) for num_faces = 4 * bn consecutive faces (programmed per block: a
// split-K combine re-inits the unpacker for its own copies), run by _llk_unpack_A_ from the first tile's address.
template <uint32_t num_faces>
ALWI void unpack_b_mop_config() {
    static constexpr uint32_t unpack_srca_to_dest =
        TT_OP_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    ckernel::ckernel_template tmp(num_faces, 1, unpack_srca_to_dest);
    tmp.program();
}

ALWI void unpack_b_to_dest(uint32_t cb, uint32_t first_tile) {
    const uint32_t operand_id = get_operand_id(cb);
    const uint32_t address = get_local_cb_interface(operand_id).fifo_rd_ptr - 1 +
                             get_local_cb_interface(operand_id).fifo_page_size * first_tile;
    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, true>(
        address, unpack_src_format[operand_id], unpack_dst_format[operand_id]);
}
#endif  // TRISC_UNPACK

}  // namespace

void kernel_main() {
    constexpr uint32_t bm = get_compile_time_arg_val(0);
    constexpr uint32_t bn = get_compile_time_arg_val(1);
    constexpr uint32_t k_chunk_tiles = get_compile_time_arg_val(2);
    // Whole-K window count / last window (unsplit; a split-K slice's own are runtime args, below).
    constexpr uint32_t ct_num_k_chunks = get_compile_time_arg_val(3);
    constexpr uint32_t ct_last_k_chunk_tiles = get_compile_time_arg_val(4);
    constexpr bool transpose_b = get_compile_time_arg_val(5) != 0;
    // CB ids: single source of truth is the host (aten_mm_program_descriptor.py, CB_*).
    constexpr uint32_t cb_a_chunk = get_compile_time_arg_val(6);
    constexpr uint32_t cb_b_chunk = get_compile_time_arg_val(7);
    constexpr uint32_t cb_out_block = get_compile_time_arg_val(8);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(9);  // cb_a_chunk page size (read by the math RISC)
    // A window holds the stored (k, m) tiles (Refinement 4): the splat reads A[r, k] at the swapped address.
    [[maybe_unused]] constexpr bool transpose_a = get_compile_time_arg_val(10) != 0;
    // Valid rows: the block grid (decoded as the reader / writer do) and the M padding of each image.
    constexpr uint32_t m_tiles_per_image = get_compile_time_arg_val(11);
    constexpr uint32_t m_rows_last = get_compile_time_arg_val(12);  // valid rows of an image's last M tile (1..32)
    constexpr uint32_t group_m_tiles = get_compile_time_arg_val(13);
    constexpr uint32_t num_blocks_m = get_compile_time_arg_val(14);
    constexpr uint32_t num_blocks_n = get_compile_time_arg_val(15);
    // Split-K: K slices per block (1: no split) and the gather CB a combine-tree node's children land in.
    constexpr uint32_t num_k_slices = get_compile_time_arg_val(16);
    [[maybe_unused]] constexpr uint32_t cb_partial_gather = get_compile_time_arg_val(17);
    // K rotation (Perf 2, fp32_tb1_bank_spread): with the A multicast cb_a_chunk holds the whole A K-panel (single-use
    // slots, pushed in window order by the writer), so a window is addressed by its index and the panel is popped once
    // per block; otherwise the reader streams its own A windows in the same rotated order as B (ring front).
    constexpr bool a_panel_resident = get_compile_time_arg_val(18) != 0;
    // Stream-K segments: a core's later blocks cover [0, Kt) or, the last one, [0, k_tile_end).
    [[maybe_unused]] constexpr uint32_t tensor_k_tiles = get_compile_time_arg_val(19);
    // Splat words (host decides: tile quad / tile pair blocks, see the header) and their 2-slot L1 ring.
    constexpr bool splat_words = get_compile_time_arg_val(20) != 0;
    [[maybe_unused]] constexpr uint32_t cb_splat_words = get_compile_time_arg_val(21);
    static_assert(!splat_words || bn == 2 || bn == 4, "splat words: tile quad or tile pair blocks");
    // Row slabs (Perf 2, fp32_row_split): this core sweeps padded block rows [row_begin, row_end) only (at most 32:
    // they fold into ONE 1 x bn accumulator set, row r of any of the block's A tiles at accumulator row r).
    constexpr bool row_slabs = get_compile_time_arg_val(22) != 0;
    static_assert(!row_slabs || num_k_slices == 1, "row slabs: whole-K units, one per core");
    // Row bias (Refinement 7): staged into the B stage slots and added by the SFPU before the block's pack.
    constexpr bool has_bias = get_compile_time_arg_val(23) != 0;
    [[maybe_unused]] constexpr uint32_t cb_bias = get_compile_time_arg_val(24);
    static_assert(m_rows_last >= 1 && m_rows_last <= 32, "valid rows of an image's last M tile");

    constexpr uint32_t block_tiles = bm * bn;
    constexpr uint32_t acc_tiles = row_slabs ? bn : block_tiles;  // DEST accumulators == packed output tiles
    constexpr uint32_t a_window_tiles = bm * k_chunk_tiles;
    constexpr uint32_t b_window_tiles = k_chunk_tiles * bn;
    // DEST map (mechanism cap C10, enforced by the host): accumulators C(i, j) at i*bn + j (row slabs: j), staged B_j
    // right after them.
    constexpr uint32_t stage_dst = acc_tiles;

    using namespace aten_mm_args;
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(compute_rt::NUM_BLOCKS);
    // This core's K range in windows: a split-K slice can be shorter than the slice the window was sized for. Unsplit
    // shapes keep the compile-time counts.
    // Split / stream-K: the FIRST segment's windows are runtime args; a stream-K core's later segments cover
    // [0, Kt) (whole blocks) or, the last one, [0, k_tile_end): their windows derive here.
    const uint32_t first_k_chunks =
        num_k_slices > 1 ? get_arg_val<uint32_t>(compute_rt::NUM_K_CHUNKS) : ct_num_k_chunks;
    const uint32_t first_last_k_chunk_tiles =
        num_k_slices > 1 ? get_arg_val<uint32_t>(compute_rt::LAST_K_CHUNK_TILES) : ct_last_k_chunk_tiles;
    const uint32_t block_start = get_arg_val<uint32_t>(compute_rt::BLOCK_START);
    // Partials this core folds onto its LAST segment's block: its children in the block's combine tree (0: none).
    [[maybe_unused]] const uint32_t num_children = get_arg_val<uint32_t>(compute_rt::NUM_CHILDREN);
    // The first K window this core consumes (windows wrap; a stream-K segment starts at window k_rotation % its own
    // window count): the reader streams B (and its own A) in the same rotated order, so the grid's transpose_b B reads
    // spread over the DRAM banks instead of walking them in lock-step.
    const uint32_t k_rotation = get_arg_val<uint32_t>(compute_rt::K_ROTATION);
    [[maybe_unused]] const uint32_t k_tile_end = get_arg_val<uint32_t>(compute_rt::K_TILE_END);
    const uint32_t row_begin = get_arg_val<uint32_t>(compute_rt::ROW_BEGIN);  // 0 and bm * 32 unless row slabs
    const uint32_t row_end = get_arg_val<uint32_t>(compute_rt::ROW_END);
    [[maybe_unused]] const uint32_t k_slice_role =
        get_arg_val<uint32_t>(compute_rt::K_SLICE_ROLE);  // a peer's first segment adds no bias

    compute_kernel_hw_startup(cb_b_chunk, cb_out_block);
    // B staging (unpack-to-dest fp32, plus the in-DEST 32-bit whole-tile transpose for a stored-transposed B) and the
    // SFPU program touch disjoint math state (datacopy / transpose: ADDR_MOD_0..3 + MOP; SFPU: ADDR_MOD_4..7; replay:
    // SFPU half for the sweep, FPU half shared by the transpose and the stage body, re-recorded per K tile): set once.
    copy_init(cb_b_chunk);
    if constexpr (transpose_b) {
        MATH((llk_math_transpose_dest_init<true, true>()));
    }
    MATH((llk_math_eltwise_binary_sfpu_init<SfpuType::unused>()));
    if constexpr (has_bias) {
        // Before math_sfpu_matmul_init: the shared SFPU config reset must not clobber the quad's SFPLOADMACRO setup.
        // The row broadcast keeps no state; it addresses DEST through ADDR_MOD_7 (zero stride, as AM_FIXED).
        sfpu_add_bcast_row_init();
    }
    MATH((math_sfpu_matmul_init<bn, stage_dst>()));
    // Splat words ring: 2 slots of bm A tiles' words (UNPACK resolves the base and mailboxes it to MATH / PACK).
    [[maybe_unused]] uint32_t words_base = 0;
    if constexpr (splat_words) {
        words_base = get_tile_address(cb_splat_words, 0);
    }
    [[maybe_unused]] constexpr uint32_t words_slot_bytes = bm * sw::WORDS_TILE_BYTES;

    for (uint32_t block = 0; block < num_blocks_this_core; ++block) {
        uint32_t num_k_chunks = first_k_chunks;
        uint32_t last_k_chunk_tiles = first_last_k_chunk_tiles;
        if constexpr (num_k_slices > 1) {
            if (block > 0) {
                const uint32_t seg_k_tiles = block == num_blocks_this_core - 1 ? k_tile_end : tensor_k_tiles;
                num_k_chunks = (seg_k_tiles + k_chunk_tiles - 1) / k_chunk_tiles;
                last_k_chunk_tiles = seg_k_tiles - (num_k_chunks - 1) * k_chunk_tiles;
            }
        }
        const uint32_t seg_rotation = k_rotation < num_k_chunks ? k_rotation : k_rotation % num_k_chunks;
        // Rows swept of the block's bm A tiles (M tile m of the batch group: image m / Mt, row tile m % Mt): the valid
        // rows, cut to the core's row slab [row_begin, row_end) (empty: lo == hi).
        const uint32_t m0 = (((block_start + block) / num_blocks_n) % num_blocks_m) * bm;
        [[maybe_unused]] uint32_t a_row_lo[bm];
        [[maybe_unused]] uint32_t a_row_hi[bm];
        for (uint32_t i = 0; i < bm; ++i) {
            const uint32_t m = m0 + i;
            const uint32_t valid = m >= group_m_tiles                                 ? 0
                                   : (m % m_tiles_per_image == m_tiles_per_image - 1) ? m_rows_last
                                                                                      : TILE_ROWS;
            const uint32_t t0 = i * TILE_ROWS;
            const uint32_t lo = row_begin > t0 ? (row_begin - t0 < TILE_ROWS ? row_begin - t0 : TILE_ROWS) : 0;
            const uint32_t hi = row_end > t0 ? (row_end - t0 < valid ? row_end - t0 : valid) : 0;
            a_row_lo[i] = lo;
            a_row_hi[i] = hi > lo ? hi : lo;
        }

        tile_regs_acquire();
        MATH((math_zero_accumulators<acc_tiles>()));

        // Stage zones (permanent, per block). compute_fp32_kstream is occupancy: on UNPACK it includes the per-window
        // cb_wait_front on A / B; on MATH the stalls behind them arrive through the unpack->math handshakes.
        UNPACK((unpack_b_mop_config<4 * bn>()));
        {
            MaybeDeviceZoneScope("compute_fp32_kstream");
            // A window `chunk`: resident panel -> wait until its first chunk + 1 windows landed (they land in order)
            // and address it by index; else the ring's front window.
            auto a_window_wait_tiles = [&](uint32_t chunk) {
                return a_panel_resident ? (chunk + 1) * a_window_tiles : a_window_tiles;
            };
            {
                MaybeDeviceZoneScope("compute_fp32_first_wait");  // pipeline fill: the block's first A / B window
                cb_wait_front(cb_a_chunk, a_window_wait_tiles(seg_rotation));
                cb_wait_front(cb_b_chunk, b_window_tiles);
            }
            [[maybe_unused]] uint32_t g = 0;            // K tile of the block (splat words: ring slot g % 2)
            [[maybe_unused]] bool words_ready = false;  // MATH: K tile g's words were built (token READY)
            for (uint32_t step = 0; step < num_k_chunks; ++step) {
                // Rotated window order: window seg_rotation first, wrapping (the reader issues in the same order).
                const uint32_t chunk =
                    (step + seg_rotation < num_k_chunks) ? step + seg_rotation : step + seg_rotation - num_k_chunks;
                const uint32_t k_width = (chunk == num_k_chunks - 1) ? last_k_chunk_tiles : k_chunk_tiles;
                cb_wait_front(cb_a_chunk, a_window_wait_tiles(chunk));
                cb_wait_front(cb_b_chunk, b_window_tiles);
                // UNPACK resolves the window's L1 base and mailboxes it to MATH (and PACK).
                [[maybe_unused]] const uint32_t a_window_l1 =
                    get_tile_address(cb_a_chunk, a_panel_resident ? chunk * a_window_tiles : 0);
                MATH((math_a_window_begin()));

                for (uint32_t kk = 0; kk < k_width; ++kk, ++g) {
                    // stage_b: B tiles (kk, 0..bn-1) -> DEST stage slots, one unpack-to-dest call (fp32) [+ in-DEST
                    // transpose per tile].
#if !defined(ATEN_MM_ABLATE_FP32_STAGE) && !defined(SKIP_COMPUTE)  // perf-only ablation: B unpack-to-dest skipped
                    UNPACK((unpack_b_to_dest(cb_b_chunk, kk * bn)));
                    MATH((math_b_unpacked<stage_dst, bn>()));
                    if constexpr (transpose_b) {
                        MATH((record_transpose32_replay()));  // the stage body shares the FPU replay half
                        for (uint32_t j = 0; j < bn; ++j) {
                            UNPACK((llk_unpack_set_srcb_dummy_valid()));  // SrcA / SrcB to the math thread
                            MATH((llk_math_transpose_dest<true, true>(stage_dst + j)));
                        }
                    }
#endif
                    if constexpr (splat_words) {
                        const bool has_next = kk + 1 < k_width || step + 1 < num_k_chunks;
                        // UNPACK: K tile g + 1's words into slot (g + 1) % 2 (or SKIP), one K tile ahead of MATH.
                        UNPACK(({
                            if (has_next) {
                                const uint32_t next_chunk = chunk + 1 < num_k_chunks ? chunk + 1 : 0;  // rotated order
                                sw_unpack_next<transpose_a, bm, bn, k_chunk_tiles, a_tile_bytes, a_window_tiles>(
                                    cb_a_chunk,
                                    kk + 1 == k_width,
                                    a_window_l1 + (kk + 1) * a_tile_bytes,
                                    a_panel_resident ? next_chunk * a_window_tiles : a_window_tiles,
                                    words_base + ((g + 1) % 2) * words_slot_bytes,
                                    a_row_lo,
                                    a_row_hi);
                            }
                        }));
                        MATH(({
                            const uint32_t words_l1 =
                                (g > 0 && words_ready) ? words_base + (g % 2) * words_slot_bytes : 0;
                            math_rank1_k_tile<
                                bm,
                                bn,
                                k_chunk_tiles,
                                a_tile_bytes,
                                stage_dst,
                                transpose_a,
                                m_rows_last,
                                true,
                                row_slabs>(a_window_l1, kk, a_row_lo, a_row_hi, words_l1);
                            if (has_next) {
                                // K tile g + 1's token (UNPACK's send order: before the next window's address); drop
                                // any stale cached line of its slot.
                                const uint32_t tok = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
                                ASSERT(tok == sw::WORDS_READY || tok == sw::WORDS_SKIP);
                                words_ready = tok == sw::WORDS_READY;
                                invalidate_l1_cache();
                            }
                        }));
                    } else {
                        MATH((math_rank1_k_tile<
                              bm,
                              bn,
                              k_chunk_tiles,
                              a_tile_bytes,
                              stage_dst,
                              transpose_a,
                              m_rows_last,
                              false,
                              row_slabs>(a_window_l1, kk, a_row_lo, a_row_hi, 0)));
                    }
                }

                MATH((math_a_window_end()));  // restores the L1 data cache, then releases the A window (C11)
                UNPACK(({
                    [[maybe_unused]] const uint32_t msg = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
                    ASSERT(msg == A_WINDOW_RELEASED);
                }));
                if constexpr (!a_panel_resident) {
                    cb_pop_front(cb_a_chunk, a_window_tiles);
                }
                cb_pop_front(cb_b_chunk, b_window_tiles);
            }
            if constexpr (a_panel_resident) {
                cb_pop_front(cb_a_chunk, num_k_chunks * a_window_tiles);  // every window released above (C11)
            }
        }

        {
            MaybeDeviceZoneScope("compute_fp32_restore");
            MATH((math_restore_accumulators<acc_tiles>()));
        }
        if constexpr (has_bias) {
            // bias_epilogue: this core finishes the block unless it is a peer's first segment (a K tail).
            if (!(block == 0 && k_slice_role == aten_mm::K_SLICE_PEER)) {
                MaybeDeviceZoneScope("compute_fp32_bias");
                cb_wait_front(cb_bias, bn);
                UNPACK((unpack_b_to_dest(cb_bias, 0)));  // the block's MOP: 4 * bn faces, one call
                MATH((math_b_unpacked<stage_dst, bn>()));
                for (uint32_t t = 0; t < acc_tiles; ++t) {
                    sfpu_add_bcast_row(t, stage_dst + t % bn);  // C(i, j) += bias_j row 0, every row (fp32)
                }
                cb_pop_front(cb_bias, bn);
            }
        }
        tile_regs_commit();

        // Pack the block straight into the Float32 output CB (one reserve / push per block).
        {
            MaybeDeviceZoneScope("compute_fp32_pack");  // includes the PACK thread's wait for DEST and for writer space
            tile_regs_wait();
            cb_reserve_back(cb_out_block, acc_tiles);
            for (uint32_t t = 0; t < acc_tiles; ++t) {
                pack_tile(t, cb_out_block);
            }
            tile_regs_release();
        }

        if constexpr (num_k_slices > 1) {
            // combine_partials (split-K node with children): the gathered fp32 partials, reloaded losslessly
            // (UnpackToDestFp32) and packer-L1-accumulated onto the still-reserved output block (row stride 0: child
            // g's tile t lands on tile t), one child per DEST acquire, in child order.
            if (num_children > 0 && block == num_blocks_this_core - 1) {
                MaybeDeviceZoneScope("compute_fp32_combine");  // includes waiting for the gathered partials
                DataflowBuffer gather_dfb(cb_partial_gather), out_dfb(cb_out_block);
                ckl::eltwise_chain(
                    ckl::IterationShape::grid(num_children, block_tiles).block_size(block_tiles),
                    ckl::CopyTile<ckl::input(
                        cb_partial_gather,
                        ckl::WaitPolicy::Upfront,
                        ckl::PopPolicy::AtEnd,
                        ckl::InputTileMapping::Block)>{gather_dfb},
                    ckl::PackTile<ckl::output(
                        cb_out_block,
                        ckl::ReservePolicy::None,
                        ckl::PushPolicy::None,
                        ckl::DataFormatReconfig::Enabled,
                        ckl::TileAddressing::Strided,
                        ckl::DestAccumulation::Disabled,
                        ckl::L1Accumulation::AddToExisting)>{out_dfb, ckl::StridedTileRange{0, 0}});
            }
        }
        cb_push_back(cb_out_block, acc_tiles);
    }
}
