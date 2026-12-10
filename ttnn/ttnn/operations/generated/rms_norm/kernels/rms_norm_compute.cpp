// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm compute: one NEO of C. It sees its own slice of every STRIDED ring (and the whole of the two ALL
// rings), so this reads as the single-threaded kernel over this NEO's rows: `rounds * rows_per_unit` tile-rows,
// dealt by rms_norm_rows.hpp in the reader and the writer.
//
// Per tile-row, every block operation a kernel-library helper:
//   square_accumulate_row   DEST += x_w * x_w over the row's Wt tiles (one DEST acquire)  x_tiles -> sq_acc
//   reduce_row              in-tile row sum (scaler 1.0) -> column vector                 sq_acc -> row_sumsq
//   rinv_row                rsqrt(sum * (1/W) + eps)                                       row_sumsq -> rinv
//   (define RMS_NORM_RINV_IN_REDUCE, host knob RINV_IN_REDUCE: rinv_row is reduce_row's post_reduce_op on
//    the sum in DEST, and the reduce packs rinv (the combiner: rinv_out) itself: sq_acc -> rinv, no row_sumsq hop. Its
//    column-partial twin, define RMS_NORM_GATHER_RINV_FUSED, host knob GATHER_RINV_FUSED: the combiner's pairwise sum
//    of the gathered columns and the statistic share one DEST window: gather -> rinv_out.)
//   per normalize block of k tiles (the knob `norm_block_tiles`; the last block may be shorter):
//     gamma_scale_block     xg = x[block] * gamma[block] (gamma row-broadcast)             x_tiles, gamma -> xgamma
//     rinv_scale_block      out = xg * rinv (rinv column-broadcast)                        xgamma, rinv -> out_tiles
// The multiply order is a host choice (CT `rinv_first`, NORM_RINV_FIRST). On (an MX result on the 16-bit DEST):
//     rinv_scale_block      xr = x[block] * rinv (rinv column-broadcast)                   x_tiles, rinv -> xgamma
//     gamma_scale_block     out = xr * gamma[block] (gamma row-broadcast)                  xgamma, gamma -> out_tiles
// the order of tt-metal's op, so each element is rounded where tt-metal's is: on the 16-bit DEST both products round
// to bfloat16, and an MX result packed from it lands on the same side of a rounding boundary (a tie of the format's
// grid is where the order shows: mxfp8_e5m2, x = -1.75, gamma = 2.453125, rinv = 1.0546875: (x*g)*r = -4.5, a tie the
// packer rounds to -4; (x*r)*g = -4.53125 -> -5, the reference's). The xgamma ring then holds x * rinv. Off (every
// other call): (x * gamma) * rinv (stall shadow: x * gamma does not depend on the row statistic, so on the combine
// regimes the first block runs before rinv arrives). The fused stages (RMS_NORM_FUSED) keep that order.
//
// Regimes (CT `streamed`, define RMS_NORM_SHARDED):
//   rows_resident  the row's Wt tiles stay in the NEO's slice of x_tiles from the Σx² pass (waited cumulatively,
//                  so the squaring runs inside the read) to the last x * gamma block, then popped.
//   rows_streamed  the reader streams the row twice: tile by tile for Σx², then a block of k at a time.
//   sharded_width  x_tiles is the core's whole resident shard (rows x Wt tiles, Wt = this core's column slice),
//                  waited once and addressed by absolute offsets; out_tiles is the output's shard. The row's
//                  statistic is combined across the group (rms_norm_combine.cpp): square_accumulate_row packs
//                  this slice's partial Σx² into sq_acc, which the combine kernel sends to the combiner; on the
//                  combiner, statistic_row sums the G gathered partials pairwise in DEST (x[i] + x[i + GT/2], the
//                  kernel library's raw pairwise chain; an odd G has a zero pad tile), reduces that one tile along the
//                  row and computes rinv into rinv_out; every core takes rinv from the combine kernel's gather ring
//                  (the last entry of the row's slot).
//                  The partials of the next D rows (lookahead `rows_in_flight`) are squared before a row is normalized,
//                  so the combine's round trip runs under the compute of other rows.
//
// Residual (define RMS_NORM_RESIDUAL): one more block operation runs before squaring,
//   add_residual          x + residual (FPU add), packed into the self-loop ring xsum       x_tiles, res_tiles -> xsum
// and every later pass reads xsum where it would read x_tiles (`x_ring` below):
//   rows_resident  the reader streams x and the residual tile by tile into the add; xsum holds the row (waited
//                  cumulatively by the Σx² pass, popped after the row's last x * gamma block).
//   rows_streamed  the sum is recomputed per pass, a block of k at a time (the reader streams both twice). The Σx²
//                  pass accumulates each block's squares in DEST and packs one partial per block into sq_acc
//                  (`sq_partials` of them); reduce_row then reduces the 1 x sq_partials block.
//   sharded_width  the residual's shard is borrowed like x's; add_residual adds row r's slice into xsum (the
//                  shard's sums, addressed by absolute offsets) just before row r's Σx² pass, so it rides the
//                  combine's lookahead.
// The add's two operands are in one format (the residual has the input's dtype; MX unpacks to bfloat16 on both). On
// rows_resident and split the add runs a DEST window of `add_dest_block` tiles at a time (host knob
// RES_ADD_DEST_BLOCK_TILES); rows_resident then waits and pops its two stream rings a window at a time (a streaming
// input is clamped to one tile per window), each ring holding RES_STREAM_DEPTH_WINDOWS windows per NEO.
//
// No weight (define RMS_NORM_NO_GAMMA): `weight=None` is no scaling. gamma_scale_block is not compiled and
// rinv_scale_block reads x (or xsum) directly where it would read xgamma: the row (shard) at its offset (resident,
// sharded), or the next k tiles of the stream (streamed; with a residual the block's sum is recomputed first, as the
// gamma path does). The gamma_tiles and xgamma rings are not allocated.
//
// A bias (define RMS_NORM_BETA): one more block operation after rinv_scale_block,
//   add_beta              out = xn[block] + beta[block] (beta row-broadcast)             xnorm, beta_tiles -> out_tiles
// and rinv_scale_block packs into the compute self-loop ring xnorm (a block of k) instead of out_tiles. With or without
// a weight. A separate FPU pass: the chain's DEST-reuse binary (the only element that takes DEST as an operand) has no
// broadcast, and the Quasar unary broadcast into DEST refuses a 32-bit (float32 beta) operand (api/compute/bcast.h),
// so the add cannot ride the multiply's DEST window. beta_tiles is in the bias's own dtype, as gamma_tiles is in the
// weight's; the add runs at LoFi (the chain's add init), so no fidelity phase reads SrcB's low bits.
//
// W not a multiple of 32 (CT `width_partial` = W % 32): the row's last tile holds W % 32 real columns and padding. One
// more block operation, after the row's other tiles are squared:
//   square_last           xm = x ⊙ mask, then x ⊙ xm over the row's last tile -> its own Σx² partial
//                                                                              x, mask -> xmask; x, xmask -> sq partial
// the mask (reduce_scaler entry 1: 1.0 in the valid columns of row 0 of every face, 0 elsewhere; made by the weight
// reader) broadcast down the rows by the FPU. The padding never enters the sum,
// whatever it holds, and the reduce sums the partials with the full scaler. Interleaved: every row (sq_acc holds
// sq_partials tiles, reduced as a 1 x sq_partials block). sharded_width / split: only the core of the row's last
// column slice (`last_slice`) holds that tile; it masks in its column partial (sq_total, 2 tiles; the host keeps column
// partials on when W is not aligned). The count is W itself (1/W).
// Not the reduce helper's partial scaler (ReducePartialScaler::with_partial): on Quasar a REDUCE_ROW SUM unpacks one
// 16 x 16 face of the scaler into SrcA and applies it to both column halves of the data tile
// (llk_unpack_AB_reduce_api.h, "unpacks one tile for srcA and one face for srcB", operands swapped for REDUCE_ROW
// SUM), so a partial scaler masks columns only modulo 16: with W % 32 > 16 nothing is masked (measured: W 50, 17).
// Nor one chain with a DEST-reuse multiply ((x ⊙ mask) ⊙ x in DEST): on the 32-bit DEST the DEST operand reaches the
// source register as Float16_b, and the simulator stops HiFi3/HiFi4 there ("check_fidelity_phase: fidelity_phase=2
// src_b_fmt=5"); two FPU passes through xmask keep both operands in the compute dtype at the caller's fidelity.
//
// Stall shadow (sharded_width): the first x * gamma block of a row runs before the row's rinv is waited for (it
// does not depend on it), so it runs inside the combine's round trip.
//
// Single format: every ring the FPU reads is in the compute dtype (the input's; bfloat16 for an MX input, whose
// x_tiles the unpacker expands to bfloat16 and whose out_tiles the packer converts to MX), so the ALU formats that
// compute_kernel_hw_startup programs hold for every chain (the math-side reconfig is a no-op on Quasar). The one
// exception is gamma_tiles, in the weight's own format (a float32 weight beside a bfloat16 or MX input, a bfloat16
// weight beside a float32 input): the unpacker converts it into the source register, and the host builds such a kernel
// at HiFi2 at most on the 32-bit DEST, so no multiply reads SrcB's low mantissa bits under a latched SrcB format that
// has none (rms_norm_program_artifacts.kernel_fidelity). A float32 input always runs on the 32-bit DEST (dest_32_bit).
//
// Helper substitution in rinv_row (for a MulUnary(1/W)): `eltwise/unary/scalar.hpp` does not compile for Quasar (it
// also declares AddUnary / SubUnary / DivUnary / RsubUnary, whose LLK calls are #ifndef ARCH_QUASAR in
// api/compute/eltwise_unary/binop_with_scalar.h), so 1/W is a FillScalar DEST tile and the multiply is the SFPU
// MulBinary of the same chain, exactly as eps is added. Same math, same order; one more SFPU op per row.
//
// Fused normalize stage (define RMS_NORM_FUSED, 16-bit DEST only; host knob NORM_FUSED):
//   1 (rows path)        per block, one chain and one pack: x * gamma (gamma row-broadcast) -> * rinv (DEST reuse) ->
//                        + beta (DEST reuse) -> out_tiles. The DEST-reuse binary takes no broadcast, so its operands
//                        are full tiles: rinv_row's first element broadcasts row_sumsq's column 0 across the columns
//                        (UnaryBcast Col) and every later element is per element, so rinv is a full tile; beta is
//                        expanded once per NEO (expand_beta: UnaryBcast Row, beta_tiles -> beta_full, kept for the
//                        kernel). No xgamma and no xnorm ring. Without a weight: x * rinv (column broadcast) + beta.
//   2 (combine regimes, a bias)  x * gamma stays ahead of the row's rinv (the stall shadow), and + beta rides the
//                        * rinv chain by DEST reuse: no xnorm ring. beta_full is expanded before row 0's rinv wait.
// DEST holds Float16_b on the 16-bit DEST, so a DEST-reuse operand is the value the xgamma / xnorm ring held.
//
// Init ahead of waits (combine regimes): on Quasar a ring's wait_front stops UNPACK only (MATH and PACK do not wait),
// so the set-up that follows a wait (unpack formats, an element's unpack init) sits on the round trip's critical path
// though it does not depend on what is waited for. Three set-ups are issued before their wait: the combiner's statistic
// window (pack, formats, the add's init, DEST, and the SFPU tail's init on MATH) before gather's, and every core's *
// rinv pass before rinv's (the chain then runs with InitReconfigOwner::Caller: the kernel restates the set-up the chain
// would emit, eltwise_chain having no entry that emits it alone); the combine kernel reads its broadcast's arguments
// before rinv_out's. Same instructions, same order of math: bit-identical results.
//
// Set-up ahead of waits on the rows path, and the last multiply's set-up as a difference. An unpack init, a pack init
// and a math init each cost their thread far more than a tile's instructions (most of it the MOP: mop_sync and ten
// memory-mapped register writes), and a ring's wait_front stops the unpack thread. So a multiply pass pays its whole
// set-up before its first tile wherever the set-up follows a wait or the pass before.
//   1. The first multiply of the three-pass stage (x * gamma, or x * rinv under rinv_first) on the rows path runs with
//      its set-up issued by the kernel ahead of its operand's wait (gamma's at row 0, rinv's), and the last multiply
//      ahead of its own (rinv's, or gamma's), as the combine regimes already ran * rinv (init ahead of waits): the
//      chains run with InitReconfigOwner::Caller and the kernel restates what they would emit. The row's rinv is waited
//      by the pass that reads it, not at the top of the stage, so x * gamma's unpack set-up and first unpacks run
//      under the row statistic's SFPU tail. Helper calls only.
//   2. The last multiply's set-up is the difference from the first's, which ran just before it (np::unpack_retarget,
//      np::pack_retarget): raw LLK, bypassing llk_unpack_AB_init and llk_pack_init inside BinaryFpu::init() and
//      pack_init() (capability: neither has a form that keeps the MOP it finds). Both passes unpack through the LLK's
//      broadcast-unpack MOP and pack through its pack MOP; between the passes only the buffer descriptors behind them
//      and SrcB's four replayed faces differ. The second pass re-programs the engines' fixed descriptors (as the LLK's
//      inits do), reloads the replay and rewrites the one MOP register of each that names a descriptor (SrcA's unpack;
//      the pack) behind the LLK's own mop_sync, where the inits rewrite all ten. The math init is the LLK's own. Not
//      for a block whose first multiply ran ahead of the row statistic (the combiner's): there the MOPs are the
//      statistic's, and the helper's inits run. A bias's add (add_beta) follows the last multiply through the same
//      two MOPs: its set-up is the same difference, issued ahead of beta's wait.
// Same instructions per tile, same order of math: bit-identical results.
// Dead ends: the x * gamma MOP kept in MOP bank 1 for the kernel's life is not modelled on the simulator
// ("tensix_mop_cfg_wr32: bank1 offset=0x30"); the passes without MOPs (the tile's instructions pushed by the kernel, a
// set-up of descriptors only) win on a 4-tile block and lose on an 8-tile one (a push per instruction costs more than
// the MOP's expansion); a ring reserved ahead of tile_regs_acquire and pushed after tile_regs_release, in place of the
// chain's reserve after tile_regs_wait and push before the release, is slower.
//
// pack_init(<ring>) before every helper whose output ring differs from the previous one's: on this part the
// eltwise helpers reprogram the pack format but not the pack target (library gaps, tt-metal #60745). The
// reduce helper issues its own pack_init.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "rms_norm_rows.hpp"

// The row statistic's SFPU tail: rinv = rsqrt(sum [* 1/W] + eps) in ONE SFPU pass over faces 0 and 2 of the statistic's
// DEST tile (VectorMode::C), with eps (and 1/W) held in SFPU registers.
// Raw LLK, bypassing ckl::FillScalar + ckl::AddBinary (+ ckl::FillScalar + ckl::MulBinary) + ckl::Rsqrt (capability:
// no kernel-library element adds a runtime scalar inside an SFPU unary's loop, Quasar has no add_rsqrt_tile (Blackhole
// only, api/compute/experimental/add_rsqrt.h), and no element takes a VectorMode, so the chain ran three full-tile
// passes and a DEST tile of the scalar). Mechanism: rinv is only ever read through column 0 (rinv_col, a column
// broadcast) and the statistic lives in column 0 (faces 0 and 2), so one pass over faces 0 and 2 does the work of three
// passes over four faces. The rsqrt itself is the library's own (ckernel_sfpu_rsqrt.h: _sfpu_rsqrt_body_ on a 32-bit
// DEST without approximation, the LUT otherwise, the selection calculate_rsqrt makes), programmed by its own
// rsqrt_init. Precision no worse: on a 32-bit DEST the bits are the library chain's; eps and 1/W enter as float32, and
// x + eps is not narrowed to the 16-bit DEST before the rsqrt. Not for a full-tile rinv (rinv_full, the fused rows
// stage, which is off): that one keeps rinv_chain.
#if defined(TRISC_MATH)
#include "ckernel_sfpu_rsqrt.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
template <bool APPROXIMATION_MODE, int ITERATIONS, bool EN_32BIT_DEST, bool SCALE, int STRIDE = 1>
inline void calculate_rinv_tail(const float epsilon, const float inv_width) {
    const sfpi::vFloat eps = epsilon;
    sfpi::vFloat scale = 1.0f;
    if constexpr (SCALE) {
        scale = inv_width;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        if constexpr (SCALE) {
            x = x * scale;
        }
        x = x + eps;
        sfpi::vFloat y;
        if constexpr (!EN_32BIT_DEST || APPROXIMATION_MODE) {
            y = sfpi::approx_recip(sfpi::approx_sqrt(x));
        } else {
            y = _sfpu_rsqrt_body_(x);
        }
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg += STRIDE;
    }
}
}  // namespace ckernel::sfpu
#endif

// The tail over the vectors that hold the sums. An SFPU vector on this part is 4 rows x the 8 even or the 8 odd columns
// of a face (dst_reg++ steps from a row group's even columns to its odd ones), and the tail above walked the 16 vectors
// of faces 0 and 2 for the 32 values of column 0. Two forms, the same bits as that walk on every call tried (bit for
// bit), picked by what a vector costs (define RMS_NORM_TAIL_ROWS, the host's: the unpacker's thread, which owes the row
// form a data-valid, does not see the approximation mode):
//   column form, even columns only: calculate_rinv_tail<.., ITERATIONS = 4, .., STRIDE = 2> under VectorMode::C, the 8
//     vectors that hold column 0. No moves. Where the tail is the LUT (the 16-bit DEST, or approximation on), whose
//     vector is cheap.
//   row form, rinv_tail_rows_ below: 2 vectors. Where the tail is the library's rsqrt body (the 32-bit DEST without
//     approximation), whose vector costs several of the LUT's. Contract, the same at every site: the sums in column 0
//     of faces 0 and 2 of DEST tile `tile` -> rinv in column 0 of faces 0 and 2 of that tile; the other columns of the
//     two faces are not kept; the SFPU's init has run (ADDR_MOD_7 without increments, the counters at zero); one SrcB
//     data-valid of the unpacker's (rinv_tail_rows_valid_).
//       forward: faces 2 and 0 are moved to SrcB transposed (MOVD2B, TRANSPOSE_ON: column 0 of a face becomes row 0 of
//         its 16-row block of SrcB); face 2's row goes back into DEST (MOVB2D, the block's first rows over face 2's)
//         and from there, one row, plain, into row 1 of face 0's block (SrcB has no row-to-row move); that block's
//         first rows go over face 0's: rows 0 and 1 of the tile hold S0..S15 and S16..S31;
//       tail: calculate_rinv_tail with ITERATIONS = 2 on the tile's first row group (its even, then its odd columns);
//       back: rows 0 and 1 are moved to SrcB transposed, one row each (a row becomes column 0 of a block), and the two
//         blocks are moved over faces 0 and 2.
//     On the 32-bit DEST both planes of a datum are moved, whatever the compute dtype (DEST_NORM and DEST_32B_LOW into
//     two blocks of SrcB each, as the library's transpose of a 32-bit DEST does): with the top plane alone a bfloat16
//     call and a float32 call both lose bits. The order matters: with a face's top plane written back before its low
//     had been read out, results changed (a MOVB2D of the top plane leaves the datum's low plane cleared on this
//     backend), so every plane is read out of DEST before the rows it lies in are written, and a datum is written top
//     plane first.
// Raw LLK, bypassing transpose_wh_dest (llk_math_transpose_dest.h, the library's transpose of a DEST tile) around the
// tail (capability and cost: the helper transposes the tile's four faces through a MOP and a replay buffer it programs
// itself, ADDR_MOD_0..2 with them, and cannot bring two faces' columns into one row group; around the tail on the rows
// path it gave wrong rows, with and without draining the engine before its init, and was slower than these moves, which
// give the baseline's bits). Mechanism: 14 of the 16 vectors computed lanes nothing reads; a move is an FPU instruction
// of a cycle or two, a vector of the rsqrt body many times that. Where the tail is the LUT the row form buys nothing,
// which is why the site picks by the tail.
// Dead ends: a one-row MOVB2D is not modelled ("tensix_movb2d: transfer_sz=0"), hence face 2's row through DEST and a
// one-row MOVD2B; the sums of a face in its own first row group (4 vectors, 24 moves) is slower; the top plane alone on
// the 32-bit DEST (the sums cut to 16 bits) changes results; rinv rounded to bfloat16 in the vector and moved back by
// its top plane is bit-identical and no faster.
#if defined(TRISC_UNPACK)
namespace ckernel {
// One SrcB data-valid for the row form's moves: MOVD2B does not wait for its bank by itself, and nothing is unpacked.
inline void rinv_tail_rows_valid_() {
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
}
}  // namespace ckernel
#endif
#if defined(TRISC_MATH)
namespace ckernel {
template <bool APPROXIMATION_MODE, bool EN_32BIT_DEST, bool SCALE>
inline void rinv_tail_rows_(const uint32_t tile, const float epsilon, const float inv_width) {
    static_assert(ELTWISE_MATH_ROWS == 8, "rows_tail_rows: an 8-row FPU");
    constexpr bool LOW = EN_32BIT_DEST;                    // both planes of a datum
    constexpr uint32_t HI = p_mov::DEST_NORM, LO = p_mov::DEST_32B_LOW;
    constexpr uint32_t F0 = 0, F2 = 32;                    // faces 0 and 2: DEST rows from the tile's base
    constexpr uint32_t B0 = 0, B1 = 16, B2 = 32, B3 = 48;  // SrcB's four 16-row blocks: top planes B0, B1; low B2, B3
    constexpr uint32_t ROWS8 = p_mov_src_to_dest::MOV_8_ROWS;
    constexpr uint32_t T_ON = p_movd2b::TRANSPOSE_ON, T_OFF = p_movd2b::TRANSPOSE_OFF;
    _set_dst_write_addr_<ckernel::trisc::DstTileShape::Tile32x32>(tile);
    // MATH and the SFPU drain what precedes before SRCB_VLD tests the bank (the library transpose's wait).
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    // Column 0 of faces 2 and 0 -> row 0 of their blocks.
    TTI_MOVD2B(HI, B1, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F2);
    TTI_MOVD2B(HI, B1 + 8, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F2 + 8);
    TTI_MOVD2B(HI, B0, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F0);
    TTI_MOVD2B(HI, B0 + 8, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F0 + 8);
    if constexpr (LOW) {
        TTI_MOVD2B(LO, B3, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F2);
        TTI_MOVD2B(LO, B3 + 8, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F2 + 8);
        TTI_MOVD2B(LO, B2, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F0);
        TTI_MOVD2B(LO, B2 + 8, ADDR_MOD_7, p_movd2b::MOV_8_ROWS, T_ON, F0 + 8);
    }
    // Face 2's sums, a row now, into row 0 of face 2, and from there into row 1 of face 0's block.
    TTI_MOVB2D(HI, B1, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F2);
    if constexpr (LOW) {
        TTI_MOVB2D(LO, B3, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F2);
    }
    TTI_MOVD2B(HI, B0 + 1, ADDR_MOD_7, p_movd2b::MOV_1_ROW, T_OFF, F2);
    if constexpr (LOW) {
        TTI_MOVD2B(LO, B2 + 1, ADDR_MOD_7, p_movd2b::MOV_1_ROW, T_OFF, F2);
    }
    // Rows 0 and 1 of the tile: S0..S15 and S16..S31.
    TTI_MOVB2D(HI, B0, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F0);
    if constexpr (LOW) {
        TTI_MOVB2D(LO, B2, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F0);
    }
    // The tail on the tile's first row group, its even and its odd columns (the library's start and done around it:
    // the SFPU waits for the moves, the DEST counter returns to zero).
    _llk_math_eltwise_unary_sfpu_params_(
        sfpu::calculate_rinv_tail<APPROXIMATION_MODE, 2, EN_32BIT_DEST, SCALE>, tile, VectorMode::None, epsilon,
        inv_width);
    // Back: row 0 -> column 0 of block B0 (B2) -> face 0; row 1 -> column 0 of block B1 (B3) -> face 2.
    TTI_STALLWAIT(p_stall::STALL_MATH, 0, 0, p_stall::WAIT_SFPU);
    TTI_MOVD2B(HI, B0, ADDR_MOD_7, p_movd2b::MOV_1_ROW, T_ON, F0);
    TTI_MOVD2B(HI, B1, ADDR_MOD_7, p_movd2b::MOV_1_ROW, T_ON, F0 + 1);
    if constexpr (LOW) {
        TTI_MOVD2B(LO, B2, ADDR_MOD_7, p_movd2b::MOV_1_ROW, T_ON, F0);
        TTI_MOVD2B(LO, B3, ADDR_MOD_7, p_movd2b::MOV_1_ROW, T_ON, F0 + 1);
    }
    TTI_MOVB2D(HI, B0, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F0);
    TTI_MOVB2D(HI, B0 + 8, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F0 + 8);
    TTI_MOVB2D(HI, B1, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F2);
    TTI_MOVB2D(HI, B1 + 8, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F2 + 8);
    if constexpr (LOW) {
        TTI_MOVB2D(LO, B2, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F0);
        TTI_MOVB2D(LO, B2 + 8, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F0 + 8);
        TTI_MOVB2D(LO, B3, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F2);
        TTI_MOVB2D(LO, B3 + 8, ADDR_MOD_7, ROWS8, p_movb2d::BCAST_OFF, F2 + 8);
    }
    TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
}
}  // namespace ckernel
#ifdef RMS_NORM_TAIL_ROWS
static_assert(DST_ACCUM_MODE && !APPROX, "rows_tail_rows: the host asks for the row form where the tail is the rsqrt body");
#endif
#endif

// The column partial's row reduce, straight from DEST (define RMS_NORM_SQ_IN_DEST, the host's): the slice's squares
// accumulate in DEST tile 0 and are reduced along the row without leaving the engine: a face of DEST is moved into SrcB
// (MOVD2B), multiplied by the scaler in SrcA (MVMUL) and accumulated, faces 0+1 and 2+3, into DEST tile 1, which is
// packed once to sq_acc. The scaler is made in the engine too: the SFPU stores one face of it (1.0, or 1/W where the
// host folded it) into DEST tile 2 and MOVD2A moves it into SrcA. Raw LLK, bypassing ckl::reduce<SUM, REDUCE_ROW>
// (capability: the helper reduces a tile of a ring; nothing in the kernel library reduces a tile that is in DEST, and
// its AccumulateViaAdd form hangs on this part). Mechanism: the pack
// -> sq_total -> unpack round trip of the accumulated squares, the helper's set-up and tear-down (two unpacker tables,
// the reduce MOP, the packer's edge mask) and its wait for the scaler tile of the weight reader's data-movement core
// all sat on the combine round trip's critical path, and none of them is needed when the operand is already in DEST.
// The instructions are the row reduce's own (_llk_math_reduce_row_sum_mop_config_: MVMUL over SrcB's two row groups, a
// fidelity phase at a time, the bank released per face) and DEST reuse's (move_d2b_fixed_face, move_d2a_fixed_face, the
// unpacker's data-valid NOP). Precision: on the 16-bit DEST and for a float32 input the bits are the helper path's (the
// move is lossless). For a bfloat16 or MX input on the 32-bit DEST the move takes the top 16 bits of each accumulated
// square where the pack rounded it to bfloat16: the row's mean square comes out about 0.27% low (relative RMS of the
// result 0.00299 -> 0.00325 on Llama's width-sharded decode call, 32 x 2048). Not where the weight's (or the
// residual's) format is not the compute dtype: the moves write under the ALU source formats compute_kernel_hw_startup
// latched, and the simulator has no move between two formats ("tensix_movd2b: read_fmt=4 write_fmt=5"); the host leaves
// the define off. Nor where W is not a multiple of 32, which is slower: the core that masks the row's last tile has a
// second partial tile, keeps the helper path and is the last to deliver, and the other cores' xgamma ring then pads
// once a row for the sq_total run it no longer holds.
// Dead ends: the unpacker's clear-to-one (UNPACR_NOP, Src_ClrVal_Ctrl = 2) is reserved on this part
// ("tensix_unpacr_nop: src_clr_val_ctrl=2 clears as 0"); reading DEST as Tf32 for the moves (the saved-format
// override of _configure_alu_formats_) is not modelled ("tensix_cfg_wr32: ALU_FORMAT_SPEC_REG2_Dstacc"); an SFPU
// store before the kernel's first unpack has no format to store in ("sfpu_dest_mode: fmt=255").
//
// The rows path's row statistic in ONE DEST window (define RMS_NORM_ROWS_STAT_IN_DEST, the host's): the row's squares
// accumulate in DEST tile 0 (the chain element's own init and mul_tiles), are reduced along the row straight from DEST
// into DEST tile 1 with the pieces above (the scaler a face the SFPU stores in DEST tile 2, MOVD2B / MVMUL a face at a
// time), the statistic's tail (calculate_rinv_tail) runs on DEST tile 1, faces 0 and 2, and ONE pack goes to rinv.
// Site: square_accumulate_row, the rows branch; statistic_row is then empty. Raw LLK, bypassing
// ckl::eltwise_chain(BinaryFpu<Mul, WholeShape> -> PackTile<sq_acc>) and ckl::reduce<SUM, REDUCE_ROW>(sq_acc, scaler
// ring, rinv) with its post_reduce_op (capability, not ergonomics: the helper reduces a tile of a ring against a scaler
// tile of a ring; nothing in the kernel library reduces the DEST tile the squares accumulated in, takes its scaler from
// anywhere but a ring, or runs "accumulate, reduce, SFPU tail, one pack" in one window, and the reduce's
// AccumulateViaAdd form hangs on this part).
// Mechanism: (1) no scaler tile. The weight reader made one with its RISC-V ahead of gamma's landing
// (prepare_reduce_scaler: a zero pass, 64 stores, a cache flush of the tile's 32 lines), so on a one-cluster L1 call
// gamma landed after the statistic and the call was bound by the weight reader.
// With no scaler gamma_tiles holds gamma only and its landing is the weight reader's first act. (2) no sq_acc ring (one
// ring fewer bound to the compute), no pack -> sq_acc -> unpack hop, none of the reduce helper's set-up and tear-down
// (two unpacker tables, the reduce MOP, the packer's edge mask).
// Precision: on the 16-bit DEST and for a float32 input the bits are the helper path's (the move is lossless). For a
// bfloat16 or MX input on the 32-bit DEST the move takes the top 16 bits of each accumulated square where the helper
// path's pack rounded it to bfloat16: relative RMS of the result 0.00297 -> 0.00335 on Qwen's decode call in L1, 32 x
// 128 (PCC 0.9999956 -> 0.9999955). Define RMS_NORM_STAT_ROUND (the host's, bfloat16 / MX on the 32-bit DEST only) puts
// one SFPU pass over the four faces of the squares ahead of the move, SFPSTOCHRND float32 -> bfloat16 to nearest, which
// is the rounding the pack applied: the bits are then the helper path's on every call tried, for the price of that
// pass.
// Not beside a weight of another format than the compute dtype (the simulator has no move between two formats:
// "tensix_movd2b: read_fmt=5 write_fmt=4", a float32 weight beside a bfloat16 input; "read_fmt=4 write_fmt=5", the
// reverse); a residual of another dtype is fine (the window reads xsum, in the compute dtype). Not where W is not a
// multiple of 32 (square_last's masked tile is two FPU passes through xmask, a DEST window of their own, and a second
// partial for the reduce: not built here), nor a streamed row with a residual (the add's own DEST window runs between
// the blocks' squares: one partial a block). Those keep the helper path, its sq_acc ring and its scaler tile.
#if defined(RMS_NORM_SQ_IN_DEST) || defined(RMS_NORM_ROWS_STAT_IN_DEST)
#if defined(TRISC_UNPACK)
namespace ckernel {
// One SrcA data-valid (the scaler face MATH moves in from DEST) and one SrcB data-valid per face of the tile MATH moves
// in from DEST: MOVD2A / MOVD2B do not wait for their bank by themselves, and nothing is unpacked.
inline void sq_in_dest_valids_() {
    TTI_UNPACR_NOP(p_unpacr::UNP_A, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
}
}  // namespace ckernel
#endif
#if defined(TRISC_MATH)
namespace ckernel::sfpu {
// One face (8 vectors) of the reduce scaler, every element `value`.
template <int ITERATIONS>
inline void fill_scaler_face(const float value) {
    const sfpi::vFloat v = value;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#ifdef RMS_NORM_STAT_ROUND
namespace ckernel::sfpu {
// The squares rounded ahead of the move: one face (8 vectors) of the accumulated squares rounded to bfloat16 where it
// lies in the 32-bit DEST (SFPSTOCHRND, float32 -> bfloat16, round to nearest), so that the move into SrcB, which takes
// the top 16 bits, takes what the helper path's pack would have stored.
template <int ITERATIONS>
inline void round_face_to_bf16() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);  // the rounded value, still a float32
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
namespace ckernel {
constexpr uint32_t SQ_IN_DEST_OUT_ROW = 64;      // DEST tile 1: the reduced partial
constexpr uint32_t SQ_IN_DEST_SCALER_ROW = 128;  // DEST tile 2: the scaler face
// One face: DEST tile 0 rows [16 * FACE, +16) -> SrcB rows [0, 16); DEST rows [OUT, +16) += SrcB x SrcA, a fidelity
// phase at a time as the row reduce's own MOP issues them.
template <uint32_t FACE, uint32_t OUT>
inline void sq_in_dest_face_(const uint32_t phase_count) {
    static_assert(ELTWISE_MATH_ROWS == 8, "sq_reduce_in_dest: an 8-row FPU");
    // MATH drains what precedes (the bank release of the last MVMUL has landed) before SRCB_VLD tests the bank.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
    TTI_MOVD2B(p_mov::DEST_NORM, 0, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_OFF, 16 * FACE);
    TTI_MOVD2B(p_mov::DEST_NORM, 8, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_OFF, 16 * FACE + 8);
    for (uint32_t phase = 1; phase < phase_count; ++phase) {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_5, OUT);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_3, OUT + 8);
    }
    TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_5, OUT);
    TTI_MVMUL(p_setrwc::CLR_B, 0 /*instr_mod19*/, ADDR_MOD_6, OUT + 8);
}
// The row reduce of DEST tile 0 into DEST tile 1: every column of its faces 0 and 2 is the row sum times the scaler
// (the scaler face is uniform; column 0 is what is read). Both source registers hold the compute dtype (`operand`: the
// ring the squares were unpacked from; the host builds this only where SrcB's latched format is that too), so the
// phases are the ones a reduce of that format runs at the kernel's fidelity. The counters are at zero and the section
// base at tile 0 on return.
inline void sq_in_dest_reduce_row_(const uint32_t operand) {
    const DataFormat format = static_cast<DataFormat>(unpack_dst_format[get_operand_id(operand)]);
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY>(format, format);
    addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_3);
    addr_mod_t {}.set(ADDR_MOD_4);
    addr_mod_t {.srcb = {.incr = 8}}.set(ADDR_MOD_5);
    addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_6);
    _set_dst_write_addr_<ckernel::trisc::DstTileShape::Tile32x32>(0);  // the scaler's store left the base at its tile
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCA_VLD);
    TTI_MOVD2A(p_mov::DEST_NORM, 0, ADDR_MOD_4, p_movd2a::MOV_8_ROWS, SQ_IN_DEST_SCALER_ROW);
    TTI_MOVD2A(p_mov::DEST_NORM, 8, ADDR_MOD_4, p_movd2a::MOV_8_ROWS, SQ_IN_DEST_SCALER_ROW + 8);
    sq_in_dest_face_<0, SQ_IN_DEST_OUT_ROW>(fidelity.phase_count);
    sq_in_dest_face_<1, SQ_IN_DEST_OUT_ROW>(fidelity.phase_count);
    sq_in_dest_face_<2, SQ_IN_DEST_OUT_ROW + 32>(fidelity.phase_count);
    sq_in_dest_face_<3, SQ_IN_DEST_OUT_ROW + 32>(fidelity.phase_count);
    TTI_SETRWC(p_setrwc::CLR_A, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F);
}
}  // namespace ckernel
#endif
#endif

// The combine regimes' statistic in ROW form (define RMS_NORM_STAT_ROWS, the host's).
// In the column form every core sends its partial as a column (its 32 row sums down column 0 of faces 0 and 2: two NoC
// writes of a face each), the combiner sums the group's G partial tiles with G/2 add_tiles (two half-written tiles
// unpacked per add) and runs the statistic's tail down column 0: 16 SFPU vectors for 32 values. In the row form:
//   every core   turns its column partial into two rows of 16 values in the DEST window it is made in (each of the two
//                result faces transposed through SrcB: MOVD2B with the transpose bit, MOVB2D back), rows 7 and 8 of
//                face 0 of its packed tile, and the combine kernel sends those 32 contiguous values in ONE NoC write
//                into ONE gather tile shared by the group: core c owns face-rows 2c and 2c + 1 (eight cores a face);
//   the combiner unpacks that one tile into SrcA and sums it down its columns with two MVMULs a face, the even
//                face-rows (sums 0-15) and the odd ones (sums 16-31) apart, picked by selector rows the SFPU stores
//                (1.0 in the even or in the odd columns) and MOVD2B moves into SrcB; runs the tail on the four SFPU
//                vectors that hold the 32 sums; and brings rinv back to column form (column 0 of faces 0 and 2, what
//                every core's broadcast multiply reads) with the same transposes, before the one pack.
// A slot of the gather ring is that tile and the rinv tile (2 entries where it was G + 1 or G + 2).
// Raw LLK, bypassing BinaryFpu<Add, DestAccumulation::WholeShape>'s add_tiles for the gathered sum, ckl::reduce<SUM,
// REDUCE_COL> and llk_math_transpose_dest (capability, not ergonomics: the reduce helper sums whole faces of a ring's
// tile against a scaler tile of a ring, and this call makes no scaler tile (RMS_NORM_NO_SCALER) and needs the even and
// the odd face-rows apart; nothing in the kernel library transposes single faces of a DEST tile inside another
// element's window, the LLK's transpose being a whole tile through its own MOP; and no element takes the SFPU vectors
// to run on, so the tail's rows are named here). The instructions are the library's own: the matmul's MVMUL walk over
// SrcA's faces (llk_math_matmul.h), llk_math_transpose_dest.h's two-plane face moves, sq_in_dest's DEST reuse above,
// llk_unpack_A for the one tile.
// Mechanism: (1) the gathered sum is one tile's unpack and 2 MVMULs a face instead of G/2 adds of two unpacked tiles;
// (2) the tail runs on 4 vectors instead of 16; (3) a partial is one NoC write instead of two, on every core's way to
// the combiner. Two writes a partial (the two rows to two faces) are slower; the squares unpacked transposed (the
// unpackers' transpose bit: no column form and no transposes on the cores) are no faster.
// Precision: on the 32-bit DEST every result tried is bit-identical (a 32-bit accumulator holds the sum of up to 32
// partials exactly in any order, and both planes of DEST move, so each pack rounds what it rounded). On the 16-bit
// DEST the sum is accumulated over 2 MVMULs a face instead of G/2 adds, so bits differ: relative RMS of the result
// 0.004677 -> 0.004103 on (1,1,32,2048) at the default config, equal or lower on every bfloat16 call tried. Not where
// sq_in_dest is off (two formats, W not a multiple of 32, full-tile partials) nor for a group of more than 32 cores
// (one tile holds 32 pairs of face-rows): those keep the pairwise sum.
// Dead ends: a move of one row out of SrcB is not modelled ("tensix_movb2d: transfer_sz=0"), nor a move from a DEST row
// that is not a multiple of 8 ("tensix_movd2b: dst=4"); on a 32-bit DEST the unary unpack's MOP clears SrcB and sets
// its data-valid itself, so a data-valid NOP of the kernel's own there leaves a stale bank for the next multiply; an
// SFPU vector is the even or the odd columns of four rows (a store of one vector fills half a selector).
#ifdef RMS_NORM_STAT_ROWS
#if !defined(RMS_NORM_SQ_IN_DEST) || !defined(RMS_NORM_GATHER_RINV_FUSED) || !defined(RMS_NORM_NO_SCALER)
#error "RMS_NORM_STAT_ROWS needs the in-DEST partial, the fused combiner window and no scaler tile"
#endif
#if defined(TRISC_UNPACK)
namespace ckernel {
// One SrcB data-valid: MATH uses SrcB as the register a DEST face is transposed through (and, on the combiner, as the
// holder of the pool's selector rows); MOVD2B does not wait for its bank by itself, and nothing is unpacked into it.
inline void stat_rows_srcb_valid_() {
    TTI_UNPACR_NOP(p_unpacr::UNP_B, 1 /*Set_Dvalid*/, 0, 0, 0, p_unpacr::UNP_SET_DVALID);
}
}  // namespace ckernel
#endif
#if defined(TRISC_MATH)
namespace ckernel::sfpu {
// The pool's two selectors, a face of DEST: rows 0-7 are 1.0 in the even columns and 0.0 in the odd ones, rows 8-15 the
// reverse. An SFPU vector is the even or the odd columns of four rows, in that order.
inline void fill_row_selectors() {
    const sfpi::vFloat one = 1.0f;
    const sfpi::vFloat zero = 0.0f;
#pragma GCC unroll 2
    for (int d = 0; d < 2; d++) {
        sfpi::dst_reg[0] = one;
        sfpi::dst_reg++;
        sfpi::dst_reg[0] = zero;
        sfpi::dst_reg++;
    }
#pragma GCC unroll 2
    for (int d = 0; d < 2; d++) {
        sfpi::dst_reg[0] = zero;
        sfpi::dst_reg++;
        sfpi::dst_reg[0] = one;
        sfpi::dst_reg++;
    }
}
// The statistic's tail on the pooled sums: rows 0-3 (sums 0-15: two vectors), then rows 8-11 (sums 16-31: two
// vectors); rows 4-7 and 12-15 hold the same sums again and are passed over.
template <bool APPROXIMATION_MODE, bool EN_32BIT_DEST, bool SCALE>
inline void calculate_rinv_tail_rows(const float epsilon, const float inv_width) {
    calculate_rinv_tail<APPROXIMATION_MODE, 2, EN_32BIT_DEST, SCALE>(epsilon, inv_width);
    sfpi::dst_reg++;
    sfpi::dst_reg++;
    calculate_rinv_tail<APPROXIMATION_MODE, 2, EN_32BIT_DEST, SCALE>(epsilon, inv_width);
}
}  // namespace ckernel::sfpu
namespace ckernel {
// DEST rows [FROM, FROM + 8 * READS) of a face -> SrcB, transposed (columns [0, 8 * READS) of the transposed face, in
// SrcB rows [0, 16)); SrcB rows [0, 8 * WRITES) -> DEST rows [TO, TO + 8 * WRITES). Both halves of a 32-bit DEST move
// (the low words through SrcB rows [16, 32)), as llk_math_transpose_dest.h moves them: the value is not narrowed.
// ADDR_MOD_4 is all zeros (the caller's). A write of one row is not modelled on this backend ("tensix_movb2d:
// transfer_sz=0"): eight rows is the smallest.
template <uint32_t READS, uint32_t WRITES, uint32_t FROM, uint32_t TO>
inline void stat_rows_transpose_() {
    static_assert(ELTWISE_MATH_ROWS == 8, "combine_stat_rows: an 8-row FPU");
    TTI_MOVD2B(p_mov::DEST_NORM, 0, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_ON, FROM);
    if constexpr (READS == 2) {
        TTI_MOVD2B(p_mov::DEST_NORM, 8, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_ON, FROM + 8);
    }
    if constexpr (DST_ACCUM_MODE) {
        TTI_MOVD2B(p_mov::DEST_32B_LOW, 16, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_ON, FROM);
        if constexpr (READS == 2) {
            TTI_MOVD2B(p_mov::DEST_32B_LOW, 24, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_ON, FROM + 8);
        }
    }
    TTI_MOVB2D(p_mov::DEST_NORM, 0, ADDR_MOD_4, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, TO);
    if constexpr (WRITES == 2) {
        TTI_MOVB2D(p_mov::DEST_NORM, 8, ADDR_MOD_4, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, TO + 8);
    }
    if constexpr (DST_ACCUM_MODE) {
        TTI_MOVB2D(p_mov::DEST_32B_LOW, 16, ADDR_MOD_4, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, TO);
        if constexpr (WRITES == 2) {
            TTI_MOVB2D(p_mov::DEST_32B_LOW, 24, ADDR_MOD_4, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, TO + 8);
        }
    }
}
// Every core: the column partial in DEST tile 1 (sq_in_dest_reduce_row_: every column of faces 0 and 2 holds the 16 row
// sums) -> row form, both halves in face 0 of that tile: sums 0-15 along rows [0, 8), sums 16-31 along rows [8, 16).
// Rows 7 and 8 of the packed tile, 32 contiguous values, are what travels, in one NoC write. The counters are at zero
// and the section base at tile 0 (the reduce's exit state).
inline void stat_rows_partial_to_rows_() {
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
    stat_rows_transpose_<2, 1, SQ_IN_DEST_OUT_ROW, SQ_IN_DEST_OUT_ROW>();
    stat_rows_transpose_<2, 1, SQ_IN_DEST_OUT_ROW + 32, SQ_IN_DEST_OUT_ROW + 8>();
    TTI_SETRWC(p_setrwc::CLR_B, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F);
}
// The combiner's pool. The gathered tile is in SrcA: face-rows 2c and 2c + 1 of it are core c's sums 0-15 and 16-31,
// eight cores a face. SrcB rows [0, 16) are the selectors the SFPU stored at DEST tile 2 (fill_row_selectors: rows 0-7
// pick the even face-rows, rows 8-15 the odd ones), so two MVMULs a face add that face's eight cores into DEST rows 0-7
// (the row's sums 0-15) and rows 8-15 (sums 16-31). FACES: the faces that hold cores. The phases are the ones that take
// every bit SrcA holds of a partial against the selector's 1.0 (the HiFi2 schedule of the ring's format, whatever the
// kernel's fidelity): the sum of the partials is an addition, which the pairwise form made with FPU adds.
template <uint32_t FACES>
inline void stat_rows_pool_(const uint32_t operand) {
    static_assert(FACES >= 1 && FACES <= 4, "the gathered tile's faces that hold partials");
    const DataFormat format = static_cast<DataFormat>(unpack_dst_format[get_operand_id(operand)]);
    const auto fidelity = math_fidelity_schedule<MathFidelity::HiFi2>(format, format);
    addr_mod_t {}.set(ADDR_MOD_4);
    _set_dst_write_addr_<ckernel::trisc::DstTileShape::Tile32x32>(0);  // the selectors' store left the base at its tile
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    TTI_MOVD2B(p_mov::DEST_NORM, 0, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_OFF, SQ_IN_DEST_SCALER_ROW);
    TTI_MOVD2B(p_mov::DEST_NORM, 8, ADDR_MOD_4, p_movd2b::MOV_8_ROWS, p_movd2b::TRANSPOSE_OFF, SQ_IN_DEST_SCALER_ROW + 8);
    addr_mod_t {.fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_3);
    addr_mod_t {.srcb = {.incr = 8}, .fidelity = {.clr = 1}}.set(ADDR_MOD_5);
    addr_mod_t {.srca = {.incr = 16}, .srcb = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_6);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F);
    for (uint32_t face = 0; face < FACES; ++face) {
        for (uint32_t phase = 1; phase < fidelity.phase_count; ++phase) {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_3, 0);
        }
        TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_5, 0);
        for (uint32_t phase = 1; phase < fidelity.phase_count; ++phase) {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_3, 8);
        }
        if (face + 1 == FACES) {
            TTI_MVMUL(p_setrwc::CLR_A, 0 /*instr_mod19*/, ADDR_MOD_6, 8);
        } else {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_6, 8);
        }
    }
}
// The combiner's rinv, row form (rows 0 and 8 of DEST tile 0: rinv 0-15 and 16-31) -> column form (column 0 of faces 0
// and 2), which is what every core's broadcast multiply reads. Face 2 first: it reads row 8, which face 0's write
// covers. (A move from a DEST row that is not a multiple of 8 is not modelled: "tensix_movd2b: dst=4".) SrcB is still
// MATH's (the pool's selector bank); released here.
inline void stat_rows_rinv_to_columns_() {
    _set_dst_write_addr_<ckernel::trisc::DstTileShape::Tile32x32>(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    stat_rows_transpose_<1, 2, 8, 32>();
    stat_rows_transpose_<1, 2, 0, 0>();
    TTI_SETRWC(p_setrwc::CLR_B, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F);
}
}  // namespace ckernel
#endif
#endif

// The last multiply's set-up as the difference from the first multiply's (see the head of the file, step 2).
namespace np {
#if defined(TRISC_UNPACK)
// The operands of a broadcast multiply whose unpack MOP is already programmed (the LLK's, by llk_unpack_AB_init of a
// broadcast of either dimension, on full 32 x 32 tiles): both engines' fixed buffer descriptors re-programmed, SrcB's
// four broadcast faces of a tile at replay [0, 4) (row 0 of faces 0 and 1 for a row broadcast, column 0 of faces 0
// and 2 for a column broadcast: what _llk_unpack_binary_broadcast_operands_mop_config_ records), and the MOP's one
// instruction that names SrcA's descriptor, rewritten once the unpack MOPs issued so far have run.
template <ckernel::BroadcastType B>
inline void unpack_retarget(const uint32_t ring_a, const uint32_t ring_b) {
    constexpr uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    constexpr uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    llk_unpack_program_bfd<bfd_a>(get_operand_id(ring_a));
    llk_unpack_program_bfd<bfd_b>(get_operand_id(ring_b));
    TTI_REPLAY(0 /*start*/, 4 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 1 /*load*/);
    if constexpr (B == ckernel::BroadcastType::ROW) {
        TT_UNPACR1_FACE(0 /*Dst Face*/, 0 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
        TT_UNPACR1_FACE(0 /*Dst Face*/, 1 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
        TT_UNPACR1_FACE(0 /*Dst Face*/, 0 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
        TT_UNPACR1_FACE(0 /*Dst Face*/, 1 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
    } else {
        static_assert(B == ckernel::BroadcastType::COL, "unpack_retarget: a row or a column broadcast");
        TT_UNPACR1_FACE(0 /*Dst Face*/, 0 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
        TT_UNPACR1_FACE(0 /*Dst Face*/, 0 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
        TT_UNPACR1_FACE(0 /*Dst Face*/, 2 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
        TT_UNPACR1_FACE(0 /*Dst Face*/, 2 /*Src Face*/, 0, 0, bfd_b, 1 /*Set Dvalid*/);
    }
    volatile mop_config_regs_t* mop_cfg = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    ckernel::mop_sync();  // the previous pass's unpack MOPs have run
    mop_cfg->BANK0_LOOP_START_INSTR0 =
        TT_OP_UNPACR0_TILE_INC(0 /*Dst Tile Idx Inc*/, 1 /*Src Tile Idx Inc*/, bfd_a, 1 /*Set Dvalid*/);
}
#endif
#if defined(TRISC_PACK)
// The output of a pass whose pack MOP is already programmed (the LLK's, by llk_pack_init on a full 32 x 32 tile): the
// packer's fixed buffer descriptor re-programmed, its counters cleared (_llk_pack_init_), and the MOP's one instruction
// that names the descriptor, rewritten once the pack MOPs issued so far have run.
inline void pack_retarget(const uint32_t ring) {
    constexpr uint8_t bfd = ckernel::trisc::BFD_ID_PACK0;
    llk_pack_program_bfd(get_output_id(ring));
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_FACE_ROW_SEL, p_pacr::PACK0, 0);
    volatile mop_config_regs_t* mop_cfg = reinterpret_cast<volatile mop_config_regs_t*>(MOP_CFG_BASE);
    ckernel::mop_sync();  // the previous pass's pack MOPs have run
    mop_cfg->BANK0_LOOP_INSTR0 =
        TT_OP_PACR0_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, bfd, 0 /*ClrDatValid*/);
}
#endif
}  // namespace np

namespace ckl = compute_kernel_lib;
using ckl::BinaryFpu;
using ckl::BinaryFpuOp;
using ckl::BroadcastDim;
using ckl::DataFormatReconfig;
using ckl::DestAccumulation;
using ckl::Dst;
using ckl::input;
using ckl::InputTileMapping;
using ckl::IterationShape;
using ckl::output;
using ckl::PackTile;
using ckl::PopPolicy;
using ckl::PushPolicy;
using ckl::ReservePolicy;
using ckl::TileAddressing;
using ckl::WaitPolicy;

#ifdef RMS_NORM_NO_GAMMA
constexpr bool has_gamma = false;
#else
constexpr bool has_gamma = true;
#endif

#ifdef RMS_NORM_SHARDED
constexpr bool sharded = true;
#else
constexpr bool sharded = false;
#endif

// The fused normalize stage (see the header): 0 none, 1 rows path, 2 + beta on the combine regimes.
#ifdef RMS_NORM_FUSED
constexpr uint32_t fused = RMS_NORM_FUSED;
#else
constexpr uint32_t fused = 0;
#endif
// The rings the fused forms drop or add (the host allocates exactly these).
#if !defined(RMS_NORM_NO_GAMMA) && !(defined(RMS_NORM_FUSED) && RMS_NORM_FUSED == 1)
#define RMS_NORM_XGAMMA 1
#endif
#if defined(RMS_NORM_BETA) && !defined(RMS_NORM_FUSED)
#define RMS_NORM_XNORM 1
#endif
#if defined(RMS_NORM_BETA) && defined(RMS_NORM_FUSED)
#define RMS_NORM_BETA_FULL 1
#endif

// The block operations are lambdas over the kernel's buffers. Forced inline in the interleaved regimes, where that
// keeps the code the loop was before they were factored out (called lambdas were slower); left to the compiler in
// sharded_width, where forcing it was slower.
#ifdef RMS_NORM_SHARDED
#define RMS_NORM_BLOCK_OP
#else
#define RMS_NORM_BLOCK_OP __attribute__((always_inline))
#endif

#ifdef RMS_NORM_XNORM
constexpr bool has_beta = true;
#define RMS_NORM_NORM_RING dfb::xnorm  // rinv_scale_block's result, before add_beta
#elif defined(RMS_NORM_BETA)
constexpr bool has_beta = true;
#define RMS_NORM_NORM_RING dfb::out_tiles  // fused: + beta rides the * rinv chain
#else
constexpr bool has_beta = false;
#define RMS_NORM_NORM_RING dfb::out_tiles
#endif

// The ring the Σx² and x * gamma passes read: the input's own, or x + residual.
#ifdef RMS_NORM_W_PARTIAL
#define RMS_NORM_W_PARTIAL_DEFINED true
#else
#define RMS_NORM_W_PARTIAL_DEFINED false
#endif

// Rings merged so the compute is bound to fewer DFBs (each one the unpack and pack threads' firmware walks at start-up
// and drains at exit). Each define is the host's (rms_norm_program_artifacts):
//   RMS_NORM_SCALER_IN_GAMMA   the reduce scaler (and the column mask) are gamma_tiles' first `scaler_tiles` entries:
//                              one ALL ring from the weight reader; gamma tile w is entry scaler_tiles + w.
//   RMS_NORM_RINV_IN_SQ_ACC    the combiner's rinv rides sq_acc to the combine kernel (same producer, consumer and
//                              order: sq(0..D-1), then per row rinv(row), sq(row + D)).
//   RMS_NORM_SQ_IN_XGAMMA      sq_total (the slice's Σx² tile(s) before the in-tile reduce) is a run of xgamma's
//                              self-loop ring: the two are never occupied at once. A run never straddles the ring's
//                              end (`sqxg_align`): the ring holds Wt + the most sq_total tiles of a row.
//   RMS_NORM_NO_ROW_SUMSQ      row_sumsq is not allocated: the compiled statistic packs rinv straight from the reduce
//                              (RINV_IN_REDUCE) or from the gather window (GATHER_RINV_FUSED).
#ifdef RMS_NORM_SCALER_IN_GAMMA
#define RMS_NORM_SCALER_RING dfb::gamma_tiles
#else
#define RMS_NORM_SCALER_RING dfb::reduce_scaler
#endif
#ifdef RMS_NORM_RINV_IN_SQ_ACC
#define RMS_NORM_RINV_OUT_RING dfb::sq_acc
#else
#define RMS_NORM_RINV_OUT_RING dfb::rinv_out
#endif
#ifdef RMS_NORM_SQ_IN_XGAMMA
#define RMS_NORM_SQ_TOTAL_RING dfb::xgamma
#else
#define RMS_NORM_SQ_TOTAL_RING dfb::sq_total
#endif
// On the combine regimes a row's rinv tile is the last entry of the row's slot of `gather`, the one ring the combine
// kernel produces for this kernel: GT partials (read by the combiner's statistic, which pops them), then rinv. The
// combiner reads rinv at the front; a core that is not the combiner holds no partials, is credited the slot whole once
// its rinv has arrived, and reads rinv at index GT of the front (`rinv_at`). The rows path's merged ring (define
// RMS_NORM_RINV_IN_XGAMMA, the host's ROWS_RINV_IN_XGAMMA): on the rows path rinv is the first entry of the row's run
// of xgamma, [rinv][the row's Wt first-multiply tiles], so the compute binds one self-loop ring where it bound two
// (with the row statistic in DEST, four rings in all: x_tiles, gamma_tiles, xgamma, out_tiles). The run is pushed in
// the order it is made and popped whole after the row's last block; the ring holds exactly one run a NEO, so every run
// starts at the ring's base and no indexed window straddles its end (the unpacker's tile index does not wrap). The last
// multiply reads its block at offset 1 + base and rinv at 0 after ONE cumulative wait, issued after the pass's set-up,
// which is rinv's wait too: one wait a row and one pop a block fewer.
// Same passes, same packs, same formats: bit-identical results.
// With it the (x * gamma) * rinv pass is the kernel's own DEST windows (tile_regs_*, mul_tiles_bcast, pack_tile),
// bypassing ckl::eltwise_chain's BinaryFpu + PackTile for that one pass. Capability: BinaryFpu refuses two operands of
// one ring under different tile mappings (chain.inl, "when CbA == CbB, AMapping and BMapping must match": the B-side
// wait is deduplicated), and here the block (Block mapping, at its offset) and rinv (one tile, column-broadcast) are
// entries of the same ring, with no wait or pop of the chain's at all. The window is what the chain runs per DEST
// window of `dest_block` tiles, call for call: acquire, mul_tiles_bcast per tile, commit, wait, reserve, pack_tile per
// tile, push, release. Under rinv_first the last multiply (xr * gamma) has operands of two rings and stays a chain. An
// unused self-loop ring bound to the compute costs every call. The block's wait ahead of the pass's set-up is slower:
// keep it behind the set-up.
#ifdef RMS_NORM_SHARDED
#define RMS_NORM_RINV_RING dfb::gather
#elif defined(RMS_NORM_RINV_IN_XGAMMA)
#define RMS_NORM_RINV_RING dfb::xgamma
#else
#define RMS_NORM_RINV_RING dfb::rinv
#endif

#ifdef RMS_NORM_RESIDUAL
constexpr bool residual = true;
#define RMS_NORM_X_RING dfb::xsum
#elif defined(RMS_NORM_ROWS_SELF_RINGS)
constexpr bool residual = false;
#define RMS_NORM_X_RING dfb::scratch_tiles  // the row lands in the scratch ring
#else
constexpr bool residual = false;
#define RMS_NORM_X_RING dfb::x_tiles
#endif

#ifdef RMS_NORM_SR_ZONES
#include "api/debug/kernel_profiler.hpp"
#define SR_ZONE(name) DeviceZoneScopedN(name)
#else
#define SR_ZONE(name)
#endif
#if defined(RMS_NORM_SELF_RINGS) || defined(RMS_NORM_ROWS_SELF_RINGS)
// self_rings: a data-movement semaphore's L1 word, read and written by the unpack thread (the uncached view, as the
// firmware reads its own arguments: the words are written by the NoC and by data-movement cores).
namespace sr {
[[maybe_unused]] inline volatile uint32_t* word(uint32_t sem_id) {
    return reinterpret_cast<volatile uint32_t*>(
        reinterpret_cast<uintptr_t>(sem_l1_base[static_cast<int>(ProgrammableCoreType::TENSIX)]) + sem_id * 16 +
        MEM_L1_UNCACHED_BASE);
}
[[maybe_unused]] inline void set(uint32_t sem_id, uint32_t value) { *word(sem_id) = value; }
[[maybe_unused]] inline void wait_min(uint32_t sem_id, uint32_t value) {
    volatile uint32_t* w = word(sem_id);
    while (*w < value) {
    }
}
[[maybe_unused]] inline void wait_equal_at(volatile uint32_t* w, uint32_t value) {  // a word of a ring's tile
    while (*w != value) {
    }
}
[[maybe_unused]] inline void wait_equal(uint32_t sem_id, uint32_t value) {
    volatile uint32_t* w = word(sem_id);
    while (*w != value) {
    }
}
}  // namespace sr
#endif

void kernel_main() {
    const uint32_t num_rows = get_arg(args::num_rows);
    const float inv_width = __builtin_bit_cast(float, static_cast<uint32_t>(get_arg(args::inv_width_bits)));  // 1 / W
    const float epsilon = __builtin_bit_cast(float, static_cast<uint32_t>(get_arg(args::eps_bits)));
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t k = get_arg(args::norm_block_tiles);
    constexpr uint32_t rows_per_unit = get_arg(args::rows_per_unit);
    constexpr uint32_t C = get_arg(args::compute_threads);
    // Tiles per DEST window in the normalize passes (host knob NORM_DEST_BLOCK_TILES; 1: one acquire per tile).
    constexpr uint32_t dest_block = get_arg(args::norm_dest_block);
    // Tiles per DEST window in add_residual, rows_resident and split (host knob RES_ADD_DEST_BLOCK_TILES; 1: one
    // acquire per tile).
    constexpr uint32_t add_dest_block = get_arg(args::add_dest_block);
    // The intermediate rings of the normalize passes (xgamma, xnorm) waited and popped a DEST window at a time instead
    // of the whole block upfront, so a pass starts on the previous pass's first window (host knob NORM_STREAM_STAGES).
    constexpr bool norm_stream = get_arg(args::norm_stream) != 0;
    constexpr bool streamed = get_arg(args::streamed) != 0;
    // Resident rows path with a weight: the row leaves x_tiles after its last x * gamma block (the * rinv pass reads
    // xgamma), so the reader lands the next row under that pass (host knob X_EARLY_RELEASE).
    constexpr bool x_early_release = get_arg(args::x_early_release) != 0 && has_gamma && !streamed && !sharded;
    constexpr uint32_t GT = get_arg(args::gather_tiles);  // gathered tiles per row: the partials (+ a zero pad)
    constexpr bool pairwise = get_arg(args::pairwise_gather) != 0;
    constexpr uint32_t D = get_arg(args::rows_in_flight);
    // sharded: gamma waited after the lookahead's Σx² passes (true) or before them (false).
    constexpr bool gamma_wait_late = get_arg(args::gamma_wait_late) != 0;
    constexpr bool inv_width_in_scaler = get_arg(args::inv_width_in_scaler) != 0;
#ifdef RMS_NORM_RINV_IN_REDUCE
    constexpr bool rinv_in_reduce = true;
#else
    constexpr bool rinv_in_reduce = false;
#endif
    // sharded: the combiner runs a row's first x * gamma block before the row's statistic (inside the gather).
    constexpr bool combiner_xgamma_first = has_gamma && get_arg(args::combiner_xgamma_first) != 0;
    // x * rinv first, then * gamma (see the header); no meaning without a weight (one multiply).
    constexpr bool rinv_first = has_gamma && get_arg(args::rinv_first) != 0;
    static_assert(!rinv_first || (fused == 0 && !combiner_xgamma_first),
                  "rinv_first: the three-pass normalize stage, no x * gamma ahead of the statistic");
    // Early pops (host knob EARLY_POP_MAX_SLICE_TILES): on a combine regime the core releases its input rings (x_tiles,
    // with a residual res_tiles and xsum, and its gamma slice) right after the last row's last x * gamma, ahead of the
    // wait for that row's rinv: the pops and the retirement of the rings' producers (the reader, the weight reader)
    // then run inside the combine's round trip instead of behind the last * rinv pass on the call's exit. Not where the
    // last pass reads gamma (rinv_first), and by the host not on a wide slice, whose x * gamma outlasts the round trip
    // (slower there; see the host's constant).
    constexpr bool early_pop = sharded && has_gamma && !rinv_first && get_arg(args::early_pop) != 0;
    // sharded: every core reduces its slice's Σx² in-tile before it goes to the combiner (a column partial).
    constexpr bool partial_reduced = get_arg(args::partial_reduced) != 0;
    static_assert(!partial_reduced || pairwise, "column partials are summed pairwise");
    constexpr uint32_t sq_parts = get_arg(args::sq_partials);  // partial Σx² tiles per row in sq_acc
    // W % 32 != 0: the row's last tile is masked (see the header). Wf_all: the tiles squared together before it.
    constexpr bool masked = get_arg(args::width_partial) != 0;
    constexpr uint32_t Wf_all = masked ? Wt - 1 : Wt;
    static_assert(
        sq_parts == ((residual && streamed) ? (Wf_all + k - 1) / k + (masked ? 1 : 0) : ((masked && Wt > 1) ? 2 : 1)),
        "sq_partials: host and kernel differ");
    static_assert(!(sharded && masked) || partial_reduced, "a masked slice is masked in its column partial");
#ifdef RMS_NORM_SQ_IN_DEST
    static_assert(partial_reduced && !masked, "sq_reduce_in_dest: column partials of whole tiles");
#endif
#ifdef RMS_NORM_ROWS_STAT_IN_DEST
    static_assert(!sharded && !masked && !(residual && streamed) && sq_parts == 1 && fused != 1 && rinv_in_reduce,
                  "rows_stat_in_dest: the rows path, whole tiles, one window a row, rinv in column 0");
#endif
    constexpr uint32_t scaler_tiles = masked ? 2 : 1;  // reduce_scaler: the scaler, and (masked) the column mask
    constexpr auto x_ring = RMS_NORM_X_RING;
#ifdef RMS_NORM_SHARDED
    const bool is_combiner = get_arg(args::is_combiner) != 0;
    const bool masks_last = masked && get_arg(args::last_slice) != 0;  // this core holds the row's last tile
#else
    constexpr bool is_combiner = false;
    constexpr bool masks_last = masked;
#endif
    // The tiles of the row (slice) squared together; masks_last: the last one is squared alone after them.
    const uint32_t Wf = masks_last ? Wt - 1 : Wt;
    const uint32_t rows = rms_norm_rows::rounds(num_rows, C, rows_per_unit) * rows_per_unit;

#ifdef RMS_NORM_SELF_RINGS
    // ---- self-rings: the borrowed-shard regime with no ring between a data-movement kernel and this one ----
    // Three rings, each this kernel's own self-loop: x_tiles and out_tiles (the shards, addressed by tile offset and
    // never credited: an unpack and a pack take an address, the tile counter serves waits only; no DataflowBuffer
    // object for them either: the LLK calls address them by id, and each constructor is on the call's chain) and ONE
    // scratch ring that holds, at fixed tiles, everything that crossed kernels before (S = Wt with a weight, 0
    // without):
    //     [0, S)                  gamma, landed by the weight reader's NoC reads at the ring's address
    //     S + 3 s                 slot s = row mod D: the row's partial (packed here, sent by the combine kernel)
    //     S + 3 s + 1             slot s: the group's gather tile (the combiner's; written by every core's send)
    //     S + 3 s + 2             slot s: rinv (the combiner packs it; the others receive it by multicast, the
    //                             row's count r + 1 in the tile's last word)
    //     [S + 3 D, 2 S + 3 D)    the row's first multiply's run (x * gamma; rinv first: x * rinv)
    // The data-movement kernels bind no ring: they read the ring's L1 address from a semaphore word (`ring_base` the
    // combine kernel's, `ring_base_w` the weight reader's: set below, this kernel's first act) and hand over through
    // semaphore words, which this kernel's threads read and write at their L1 address (sem_l1_base, the firmware's;
    // the ids are compile-time arguments: a semaphore bound by a compute kernel is the Tensix hardware semaphore
    // and may not be shared with a data-movement kernel; every word has ONE binder kernel, so that the host never
    // gives it the data-movement cores' cached pool).
    //   - A wait for data another kernel lands (gamma, the gathered partials, rinv) is the UNPACK thread polling the
    //     word: the thread that then issues the unpack of that data.
    //   - A hand-over of a packed tile (the partial, the combiner's rinv) is the PACK thread's: behind the DEST
    //     window's release, a Sync-unit instruction that waits for the packer's drain, it polls its Sync unit idle and
    //     sets the word. The unpack thread does not stop, so on the combiner the next pass's set-up and unpacks are
    //     issued under the statistic's tail. (Faster than the scratch ring's tile counter as the signal, the form below
    //     for the run, with the unpack thread setting the word.)
    //   - This kernel's own first multiply's run uses the scratch ring's tile counter as the "landed in L1" signal:
    //     the packer's push of the WHOLE ring (N entries) behind the packs, the unpack thread's wait for N, its
    //     unpacks, a pop of N. A push and a pop of the whole ring leave both cursors at the ring's base, so every
    //     tile keeps its offset.
    // Raw LLK, stated: tile_regs_*, mul_tiles_bcast and pack_tile<out of order> in place of eltwise_chain for the
    // multiplies (capability: BinaryFpu refuses two operands of one ring under two tile mappings, and the chain's
    // PackTile reserves and pushes what it packs, where this ring is pushed whole and the shards not at all); the
    // partial's and the statistic's windows are the op's own (RMS_NORM_SQ_IN_DEST and RMS_NORM_STAT_ROWS, further
    // down), with the scratch ring's tiles in place of sq_acc, gather and rinv_out (the host's SELF_RINGS).
#if !defined(RMS_NORM_SHARDED) || !defined(RMS_NORM_STAT_ROWS) || !defined(RMS_NORM_SQ_IN_DEST) || \
    !defined(RMS_NORM_GATHER_RINV_FUSED) || defined(RMS_NORM_BETA) || defined(RMS_NORM_RESIDUAL) || \
    defined(RMS_NORM_W_PARTIAL)
#error "RMS_NORM_SELF_RINGS: the row-form statistic's one format, no bias, no residual, whole tiles"
#endif
    static_assert(C == 1 && fused == 0 && !combiner_xgamma_first && partial_reduced && !masked && GT == 1,
                  "self_rings: the three-pass normalize stage of the row-form statistic, one NEO");
    // Without a weight the ring holds the row slots only, and the one multiply is x * rinv. Where the combiner's first
    // read of rinv is not behind its x * gamma run's wait (no weight; rinv first, an MX result on the 16-bit DEST), its
    // statistic's pack is a ring event of its own (sr_rinv_event).
    constexpr uint32_t SLOTS_AT = has_gamma ? Wt : 0;
    constexpr bool sr_rinv_event = !has_gamma || rinv_first;
    (void)k; (void)rows_per_unit; (void)add_dest_block; (void)norm_stream; (void)streamed; (void)x_early_release;
    (void)pairwise; (void)gamma_wait_late; (void)rinv_in_reduce; (void)early_pop; (void)sq_parts; (void)Wf_all;
    (void)scaler_tiles; (void)x_ring; (void)masks_last; (void)Wf; (void)num_rows;
    constexpr uint32_t N = get_arg(args::sr_entries);
    constexpr uint32_t XG_AT = SLOTS_AT + 3 * D;
    static_assert(N == 2 * SLOTS_AT + 3 * D, "self_rings: host and kernel differ on the scratch ring's layout");
    (void)XG_AT;
    auto part_at = [&](uint32_t row) -> uint32_t { return SLOTS_AT + 3 * (row % D); };
    auto gath_at = [&](uint32_t row) -> uint32_t { return SLOTS_AT + 3 * (row % D) + 1; };
    auto rinv_at = [&](uint32_t row) -> uint32_t { return SLOTS_AT + 3 * (row % D) + 2; };

    // The hand-over of a packed tile to a data-movement kernel by the PACK thread itself: the DEST window's
    // release is a Sync-unit instruction behind the packer's drain (llk_pack_dest_section_done: STALLWAIT on PACK0,
    // then SEMGET), so once the thread's Sync unit is idle (wait_sync_idle, the CSR poll wait_front itself ends with)
    // the tile is in L1, and the thread sets the word. No ring event, and the unpack thread does not stop: it issues
    // the next pass's set-up and unpacks under the statistic's tail.
    DataflowBuffer scratch(dfb::scratch_tiles);
    // The scratch ring's L1 address, for the data-movement kernels (nothing was pushed: the cursor is the base). rinv's
    // count rides its tile: the last word of a slot's rinv tile, which a column broadcast does not read and this core's
    // compute never packs unless it is the combiner. Cleared in every slot BEFORE the ring's address is published: no
    // rinv tile of this run arrives before this core's own send, which waits for that address, so nothing an earlier
    // program left there reads as a count.
    [[maybe_unused]] uint32_t sr_base = 0;
    UNPACK((sr_base = scratch.get_read_ptr() << cb_addr_shift));
    [[maybe_unused]] auto rinv_mark = [&](uint32_t slot) -> volatile uint32_t* {
        return reinterpret_cast<volatile uint32_t*>(
            static_cast<uintptr_t>(sr_base) +
            (get_arg(args::sr_slots_at) + 3 * slot + 3) * get_arg(args::sr_tile_bytes) - sizeof(uint32_t) +
            MEM_L1_UNCACHED_BASE);
    };
    for (uint32_t slot = 0; slot < D; ++slot) {
        UNPACK((*rinv_mark(slot) = 0));
    }
    UNPACK((sr::set(get_arg(args::sr_sem_base), scratch.get_read_ptr() << cb_addr_shift)));
    if constexpr (has_gamma) {  // the weight reader's own word
        UNPACK((sr::set(get_arg(args::sr_sem_base_w), scratch.get_read_ptr() << cb_addr_shift)));
    }
    compute_kernel_hw_startup(dfb::x_tiles, dfb::scratch_tiles, dfb::out_tiles);
    MATH((ckernel::_llk_math_sfpu_init_()));

    constexpr auto sr_x = input(dfb::x_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                DataFormatReconfig::Enabled, TileAddressing::Offset);
    constexpr auto sr_x_nr = input(dfb::x_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                   DataFormatReconfig::Disabled, TileAddressing::Offset);
    constexpr auto sr_gamma_nr = input(dfb::scratch_tiles, BroadcastDim::Row, WaitPolicy::None, PopPolicy::None,
                                       InputTileMapping::Row, DataFormatReconfig::Disabled, TileAddressing::Offset);
    using sr_sq_mul = BinaryFpu<BinaryFpuOp::Mul, sr_x, sr_x, Dst::D0, DestAccumulation::WholeShape>;
#ifndef RMS_NORM_NO_GAMMA
    using sr_gamma_mul = BinaryFpu<BinaryFpuOp::Mul, sr_x_nr, sr_gamma_nr>;
#endif
    (void)sr_x_nr;
    (void)sr_gamma_nr;

    // square_accumulate_row, the op's RMS_NORM_SQ_IN_DEST window with the row-form partial: -> the row's slot.
    auto sr_square = [&](uint32_t row) RMS_NORM_BLOCK_OP {
        pack_init(dfb::scratch_tiles);
        reconfig_data_format(dfb::x_tiles, dfb::x_tiles);
        pack_reconfig_data_format(dfb::scratch_tiles);
        sr_sq_mul::init();
        tile_regs_acquire();
        for (uint32_t w = 0; w < Wt; ++w) {
            mul_tiles(dfb::x_tiles, dfb::x_tiles, row * Wt + w, row * Wt + w, 0);
        }
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            fill_scaler_face,
            (8),
            2 /*DEST tile: SQ_IN_DEST_SCALER_ROW*/,
            VectorMode::None,
            inv_width_in_scaler ? inv_width : 1.0f)));
        UNPACK((ckernel::sq_in_dest_valids_()));
        MATH((ckernel::sq_in_dest_reduce_row_(dfb::x_tiles)));
        UNPACK((ckernel::stat_rows_srcb_valid_()));
        MATH((ckernel::stat_rows_partial_to_rows_()));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(1 /*DEST tile: SQ_IN_DEST_OUT_ROW*/, dfb::scratch_tiles, part_at(row));
        tile_regs_release();
        PACK((ckernel::wait_sync_idle()));
        PACK((sr::set(get_arg(args::sr_sem_partial_ready), row + 1)));
    };

    // statistic_row (combiner), the op's RMS_NORM_STAT_ROWS window: the gather tile of the row's slot -> its rinv tile.
    // The dry statistic: the first row's statistic runs twice over ONE copy of its code. The first pass is a dry run
    // inside the combiner's idle window, ahead of the wait for the group's partials: it reads whatever the gather tile
    // holds (the other cores' sends may be landing there: a read) and packs into the combiner's own rinv slot, which no
    // other kernel writes and which the real pass overwrites; it waits for nothing, clears no count and sets no word
    // (the combine kernel multicasts on `rinv_ready`), and takes no ring event. The pass behind the wait then runs code
    // its three threads have run before: a thread's first pass over a code path is the slow one. Row 0 only: the later
    // rows' passes are not cold. Where the host asks for it (self_rings_dry_statistic: no lookahead).
    constexpr bool dry_stat = get_arg(args::sr_dry_stat) != 0;
    auto sr_statistic = [&](uint32_t row) RMS_NORM_BLOCK_OP {
        if constexpr (sr_rinv_event) {
            scratch.reserve_back(N);
        }
        for (uint32_t pass = (dry_stat && row == 0) ? 0 : 1; pass < 2; ++pass) {
            const bool real = pass == 1;
            pack_init(dfb::scratch_tiles);
            reconfig_data_format(dfb::scratch_tiles, dfb::scratch_tiles);
            pack_reconfig_data_format(dfb::scratch_tiles);
            MATH((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                0, 0, dfb::scratch_tiles)));
            tile_regs_acquire();
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                fill_row_selectors,
                2 /*DEST tile: SQ_IN_DEST_SCALER_ROW*/,
                VectorMode::None)));
            if constexpr (!DST_ACCUM_MODE) {
                UNPACK((ckernel::stat_rows_srcb_valid_()));
            }
            // The group's partials are in place once the slot's count reads G (every core's combine kernel counts
            // its write); the count is set back to 0 here, before rinv of the row exists: no partial of row + D can
            // race it.
            SR_ZONE("K-GATH");
            if (real) {
                UNPACK((sr::wait_equal(get_arg(args::sr_sem_partials) + row % D, get_arg(args::stat_rows_group))));
                UNPACK((sr::set(get_arg(args::sr_sem_partials) + row % D, 0)));
            }
            UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                dfb::scratch_tiles, gath_at(row), 0)));
            MATH((ckernel::stat_rows_pool_<(get_arg(args::stat_rows_group) + 7) / 8>(dfb::scratch_tiles)));
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_rinv_tail_rows,
                (APPROX, DST_ACCUM_MODE, !inv_width_in_scaler),  // rows 0-3 and 8-11: four vectors
                0,
                VectorMode::None,
                epsilon,
                inv_width)));
            MATH((ckernel::stat_rows_rinv_to_columns_()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, dfb::scratch_tiles, rinv_at(row));
            tile_regs_release();
            // The combiner's own * rinv reads the tile after its x * gamma run's wait: packed behind this tile.
            if (real) {
                PACK((ckernel::wait_sync_idle()));
                PACK((sr::set(get_arg(args::sr_sem_rinv_ready), row + 1)));
            }
        }
        if constexpr (sr_rinv_event) {
            // ... or, where its first read of rinv has no such wait ahead of it, after this event's (nothing is
            // unpacked: the unpacker NOP orders the pop after its wait, TEN-4746, api/compute/unpack.h dummy_unpack).
            scratch.push_back(N);
            scratch.wait_front(N);
            dummy_unpack(dfb::scratch_tiles);
            scratch.pop_front(N);
        }
    };

    // normalize_row: x * gamma -> the scratch ring's run, then * rinv -> the output shard at the row's offset; with
    // rinv first, x * rinv then * gamma; without a weight, x * rinv -> the output shard.
    auto sr_wait_gamma = [&](uint32_t row) RMS_NORM_BLOCK_OP {
        if (row == 0) {
            // gamma has landed (the weight reader's word, set after its reads' barrier); set back for the next run.
            SR_ZONE("K-GAMMA");
            UNPACK((sr::wait_min(get_arg(args::sr_sem_weights), 1)));
            UNPACK((sr::set(get_arg(args::sr_sem_weights), 0)));
        }
    };
    auto sr_wait_rinv = [&](uint32_t row) RMS_NORM_BLOCK_OP {
        if (!is_combiner) {
            // rinv of the row has landed (its count is the tile's last word: exactly row + 1, the slot's earlier
            // rows read lower); the combiner packed its own.
            SR_ZONE("K-RINV");
            UNPACK((sr::wait_equal_at(rinv_mark(row % D), row + 1)));
        }
    };
    // One multiply pass over the row in DEST windows: `mul(w, j)` issues tile w of the row into DEST tile j.
    auto sr_windows = [&](auto&& mul, uint32_t out_ring, uint32_t out_at) RMS_NORM_BLOCK_OP {
        for (uint32_t w = 0; w < Wt;) {
            const uint32_t n = (w + dest_block <= Wt) ? dest_block : Wt - w;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul(w + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, out_ring, out_at + w + j);
            }
            tile_regs_release();
            w += n;
        }
    };
    auto sr_normalize = [&](uint32_t row) RMS_NORM_BLOCK_OP {
#ifndef RMS_NORM_NO_GAMMA
        // What eltwise_chain emits for the first multiply (the pack target and format, the unpack formats, the
        // broadcast multiply's unpack and math init), ahead of its operand's wait.
        pack_init(dfb::scratch_tiles);
        pack_reconfig_data_format(dfb::scratch_tiles);
        reconfig_data_format(dfb::x_tiles, dfb::scratch_tiles);
        if constexpr (rinv_first) {
            MATH((llk_math_eltwise_binary_init<
                  ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
                dfb::x_tiles, dfb::scratch_tiles, false)));
            UNPACK((llk_unpack_AB_init<ckernel::BroadcastType::COL>(dfb::x_tiles, dfb::scratch_tiles)));
            sr_wait_rinv(row);
        } else {
            sr_gamma_mul::init();
            sr_wait_gamma(row);
        }
        scratch.reserve_back(N);
        sr_windows(
            [&](uint32_t w, uint32_t j) RMS_NORM_BLOCK_OP {
                if constexpr (rinv_first) {
                    mul_tiles_bcast<ckernel::BroadcastType::COL>(
                        dfb::x_tiles, dfb::scratch_tiles, row * Wt + w, rinv_at(row), j);
                } else {
                    mul_tiles_bcast<ckernel::BroadcastType::ROW>(dfb::x_tiles, dfb::scratch_tiles, row * Wt + w, w, j);
                }
            },
            dfb::scratch_tiles,
            XG_AT);
        scratch.push_back(N);
        // The last multiply's set-up ahead of its waits (the run's landing, its other operand). Both operands are
        // tiles of one ring under two mappings: BinaryFpu's init as its two calls.
        constexpr auto last_bcast = rinv_first ? ckernel::BroadcastType::ROW : ckernel::BroadcastType::COL;
        // (The set-up as a difference from the first multiply's, the other structure's np::*_retarget, is no faster
        // here.)
        pack_init(dfb::out_tiles);
        pack_reconfig_data_format(dfb::out_tiles);
        reconfig_data_format(dfb::scratch_tiles, dfb::scratch_tiles);
        MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, last_bcast, MATH_FIDELITY>(
            dfb::scratch_tiles, dfb::scratch_tiles, false)));
        UNPACK((llk_unpack_AB_init<last_bcast>(dfb::scratch_tiles, dfb::scratch_tiles)));
        {
            SR_ZONE("K-XG");
            scratch.wait_front(N);  // the first multiply's run has landed
        }
        if constexpr (rinv_first) {
            sr_wait_gamma(row);
        } else {
            sr_wait_rinv(row);
        }
        sr_windows(
            [&](uint32_t w, uint32_t j) RMS_NORM_BLOCK_OP {
                if constexpr (rinv_first) {
                    mul_tiles_bcast<ckernel::BroadcastType::ROW>(
                        dfb::scratch_tiles, dfb::scratch_tiles, XG_AT + w, w, j);
                } else {
                    mul_tiles_bcast<ckernel::BroadcastType::COL>(
                        dfb::scratch_tiles, dfb::scratch_tiles, XG_AT + w, rinv_at(row), j);
                }
            },
            dfb::out_tiles,
            row * Wt);
        scratch.pop_front(N);
#else
        // No weight: the one multiply, x * rinv -> the output shard, its set-up ahead of rinv's wait.
        (void)sr_wait_gamma;
        pack_init(dfb::out_tiles);
        pack_reconfig_data_format(dfb::out_tiles);
        reconfig_data_format(dfb::x_tiles, dfb::scratch_tiles);
        MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
            dfb::x_tiles, dfb::scratch_tiles, false)));
        UNPACK((llk_unpack_AB_init<ckernel::BroadcastType::COL>(dfb::x_tiles, dfb::scratch_tiles)));
        sr_wait_rinv(row);
        sr_windows(
            [&](uint32_t w, uint32_t j) RMS_NORM_BLOCK_OP {
                mul_tiles_bcast<ckernel::BroadcastType::COL>(
                    dfb::x_tiles, dfb::scratch_tiles, row * Wt + w, rinv_at(row), j);
            },
            dfb::out_tiles,
            row * Wt);
#endif
    };

    {
        const uint32_t ahead = rows < D ? rows : D;
        for (uint32_t row = 0; row < ahead; ++row) {
            sr_square(row);
        }
        for (uint32_t row = 0; row < rows; ++row) {
            if (is_combiner) {
                sr_statistic(row);
            }
            sr_normalize(row);
            if (row + D < rows) {
                sr_square(row + D);
            }
        }
        // The words this kernel owns, left at 0 for the next run (the data-movement kernels read the ring's address
        // before their first send and their landing; rinv's count is a word of the ring, cleared at the next start).
        UNPACK((sr::set(get_arg(args::sr_sem_base), 0)));
        if constexpr (has_gamma) {
            UNPACK((sr::set(get_arg(args::sr_sem_base_w), 0)));
        }
    }
#elif defined(RMS_NORM_ROWS_SELF_RINGS)
    // ---- rows self-rings: the rows program of an L1 call with no ring between a data-movement kernel and
    // this one ----
    // ONE ring, this kernel's own self-loop, holds at fixed tiles everything that crossed kernels before (S = Wt with
    // a weight, 0 without; DX, DO: row slots of x and of the result, the host's):
    //     [0, S)                         gamma, landed by address (the weight reader's NoC reads)
    //     [S, S + DX Wt)                 x: row r in slot r mod DX, landed by address from the input's L1 banks
    //     S + DX Wt                      rinv of the row (the statistic's one pack)
    //     [.. + 1, .. + 1 + S)           the row's x * gamma run
    //     [2 S + DX Wt + 1, + DO Wt)     the result: row r in slot r mod DO, fetched by address by the writer's writes
    // The data-movement kernels (rms_norm_rows_self.cpp: a reader, a weight reader, a writer) bind no ring: each reads
    // the ring's L1 address from its own semaphore word, which this kernel's first statement sets, and they hand over
    // through semaphore words that this kernel's threads read and write at their L1 address (namespace sr above;
    // every word has ONE binder kernel):
    //   x_ready        reader -> the UNPACK thread: rows of x landed (a count, set after the reads' barrier)
    //   x_free         the PACK thread -> reader: rows whose result was handed over whole (the slot of x of such a row
    //                  is free: the reader lands row r + DX then); only where a cluster holds more rows than DX
    //   weights_ready  weight reader -> the UNPACK thread: gamma landed (set back to 0 here once read)
    //   out_ready      the PACK thread -> writer: result tiles packed and in L1 (a count; set behind each DEST window's
    //                  release once the thread's Sync unit is idle, as self_rings hands over a packed tile)
    //   out_done       writer -> the UNPACK thread: rows whose writes have left the core (the slot of row r - DO is
    //                  free); only where a cluster holds more rows than DO
    // Between this kernel's own passes the ring's tile counter is the "landed in L1" signal, as on the sharded
    // self-rings program: a reserve of the WHOLE ring ahead of the statistic's window, a push behind the first
    // multiply's packs (the statistic's pack of rinv with it), a wait and a pop of the whole ring around the last
    // multiply: both cursors stay at the ring's base, so every tile keeps its offset.
    // Raw LLK, stated: tile_regs_*, mul_tiles(_bcast) and pack_tile<out of order> in place of eltwise_chain for both
    // multiplies (capability: BinaryFpu refuses two operands of one ring under two tile mappings, which every pair of
    // operands is here; PackTile reserves and pushes what it packs, where this ring is pushed whole); the statistic's
    // window is the rows path's own (RMS_NORM_ROWS_STAT_IN_DEST) with the ring's tiles in place of x_tiles and rinv.
    // The results are bit-identical to the cross-ring rows program's (the host's ROWS_SELF_RINGS).
    // Dry passes: ahead of the first row every pass runs ONCE dry (`real` false below), inside the wait for the row's
    // landing, which the three threads otherwise idle through: the statistic's window, x * gamma and the last multiply,
    // each on ONE tile of whatever the ring holds, through the very code the real passes run (one call site a lambda:
    // the dry pass and the rows are iterations of one loop), so that the passes behind the landing run code their
    // threads have run before (a thread's first pass over a code path is the slow one). A dry pass waits for no word,
    // sets no word, issues no ring event and no idle wait (the wait for the landing has no room for them), and packs
    // only tiles nobody else reads or writes then: rinv, the first tile of the x * gamma run and the first tile of
    // result slot 0, each packed again by row 0 before anything reads it (the writer fetches a result tile only once
    // `out_ready` covers it). It reads the row's slot and gamma while they land: any bits are a value to the multiplies
    // and the SFPU tail. The wait for the landing is the only place: the same dry multiplies ahead of gamma's wait,
    // which is short, are slower, and so is the whole row dry on all its tiles with the ring's events. Bit-identical.
#if defined(RMS_NORM_SHARDED) || !defined(RMS_NORM_ROWS_STAT_IN_DEST) || defined(RMS_NORM_BETA) || \
    defined(RMS_NORM_RESIDUAL) || defined(RMS_NORM_W_PARTIAL)
#error "RMS_NORM_ROWS_SELF_RINGS: the rows path's in-DEST statistic, no bias, no residual, whole tiles"
#endif
    static_assert(C == 1 && fused == 0 && !streamed && !rinv_first && !masked && rows_per_unit == 1,
                  "rows_self_rings: the resident row's three-pass stage, one NEO");
    constexpr uint32_t S = has_gamma ? Wt : 0;
    constexpr uint32_t DX = get_arg(args::rs_x_slots);
    constexpr uint32_t DO = get_arg(args::rs_out_slots);
    constexpr uint32_t X_AT = S;
    constexpr uint32_t RINV_AT = S + DX * Wt;
    constexpr uint32_t XG_AT = RINV_AT + 1;
    constexpr uint32_t OUT_AT = XG_AT + S;
    constexpr uint32_t N = get_arg(args::rs_entries);
    static_assert(N == OUT_AT + DO * Wt, "rows_self_rings: host and kernel differ on the scratch ring's layout");
    (void)k; (void)add_dest_block; (void)norm_stream; (void)x_early_release; (void)GT; (void)pairwise; (void)D;
    (void)gamma_wait_late; (void)rinv_in_reduce; (void)combiner_xgamma_first; (void)early_pop; (void)partial_reduced;
    (void)sq_parts; (void)Wf_all; (void)scaler_tiles; (void)x_ring; (void)is_combiner; (void)masks_last; (void)Wf;
    (void)num_rows; (void)XG_AT;
    auto x_at = [&](uint32_t row) -> uint32_t { return X_AT + (row % DX) * Wt; };
    auto out_at = [&](uint32_t row) -> uint32_t { return OUT_AT + (row % DO) * Wt; };

    DataflowBuffer scratch(dfb::scratch_tiles);
    // The ring's L1 address, for the data-movement kernels (nothing was pushed: the cursor is the base).
    // One word a data-movement kernel (a word two kernels of one node bind is given the cached pool): the reader's,
    // the weight reader's (with a weight), the writer's, in the order of the host's list.
    for (uint32_t i = 0; i < get_arg(args::rs_bases); ++i) {
        UNPACK((sr::set(get_arg(args::rs_sem_base) + i, scratch.get_read_ptr() << cb_addr_shift)));
    }
    compute_kernel_hw_startup(dfb::scratch_tiles, dfb::scratch_tiles, dfb::scratch_tiles);
    MATH((ckernel::_llk_math_sfpu_init_()));

    constexpr auto rs_x = input(dfb::scratch_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                DataFormatReconfig::Enabled, TileAddressing::Offset);
    using rs_sq_mul = BinaryFpu<BinaryFpuOp::Mul, rs_x, rs_x, Dst::D0, DestAccumulation::WholeShape>;

    // rinv_tail of the rows path (further down), on DEST tile `tile`.
    auto rs_rinv_tail = [inv_width, epsilon](uint32_t tile) {
#ifdef RMS_NORM_TAIL_ROWS
        UNPACK((ckernel::rinv_tail_rows_valid_()));
        MATH((ckernel::rinv_tail_rows_<APPROX, DST_ACCUM_MODE, !inv_width_in_scaler>(tile, epsilon, inv_width)));
#else
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_rinv_tail,
            (APPROX, 4, DST_ACCUM_MODE, !inv_width_in_scaler, 2 /*STRIDE: the even columns*/),
            tile,
            VectorMode::C,
            epsilon,
            inv_width)));
#endif
        (void)tile;
        (void)inv_width;
        (void)epsilon;
    };

    // The row's statistic: square_accumulate_row's RMS_NORM_ROWS_STAT_IN_DEST window, x at the row's slot -> rinv.
    // `real` false: the dry pass (above), on the first tile of slot 0.
    auto rs_statistic = [&](uint32_t row, bool real) RMS_NORM_BLOCK_OP {
        if (real) {
            scratch.reserve_back(N);
        }
        pack_init(dfb::scratch_tiles);
        reconfig_data_format(dfb::scratch_tiles, dfb::scratch_tiles);
        pack_reconfig_data_format(dfb::scratch_tiles);
        rs_sq_mul::init();
        tile_regs_acquire();
        if (real) {
            // The row has landed (the mover's count, set after its reads' barrier): the set-up above (and, ahead of
            // row 0, the dry pass) ran ahead of it.
            UNPACK((sr::wait_min(get_arg(args::rs_sem_x_ready), row + 1)));
        }
        const uint32_t stat_tiles = real ? Wt : 1;
        for (uint32_t w = 0; w < stat_tiles; ++w) {
            mul_tiles(dfb::scratch_tiles, dfb::scratch_tiles, x_at(row) + w, x_at(row) + w, 0);
        }
#ifdef RMS_NORM_STAT_ROUND
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, round_face_to_bf16, (8), 0 /*DEST tile: the squares*/, VectorMode::RC)));
#endif
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            fill_scaler_face,
            (8),
            2 /*DEST tile: SQ_IN_DEST_SCALER_ROW*/,
            VectorMode::None,
            inv_width_in_scaler ? inv_width : 1.0f)));
        UNPACK((ckernel::sq_in_dest_valids_()));
        MATH((ckernel::sq_in_dest_reduce_row_(dfb::scratch_tiles)));
        MATH((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
        rs_rinv_tail(1 /*DEST tile: SQ_IN_DEST_OUT_ROW*/);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(1 /*DEST tile: SQ_IN_DEST_OUT_ROW*/, dfb::scratch_tiles, RINV_AT);
        tile_regs_release();
    };

    // One multiply pass over the row in DEST windows: `mul(w, j)` issues tile w of the row into DEST tile j; the
    // window's tiles are packed from tile `out_base` of the ring on. `handed`: the result's pass, whose every window
    // the PACK thread hands to the mover once it is in L1. `real` false: the dry pass, one tile and no hand-over.
    auto rs_windows = [&](auto&& mul, uint32_t out_base, bool handed, uint32_t row, bool real) RMS_NORM_BLOCK_OP {
        const uint32_t tiles = real ? Wt : 1;
        handed = handed && real;
        for (uint32_t w = 0; w < tiles;) {
            const uint32_t n = (w + dest_block <= tiles) ? dest_block : tiles - w;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                mul(w + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, dfb::scratch_tiles, out_base + w + j);
            }
            tile_regs_release();
            w += n;
            if (handed) {
                PACK((ckernel::wait_sync_idle()));
                PACK((sr::set(get_arg(args::rs_sem_out_ready), row * Wt + w)));
            }
        }
        if (handed && row + DX < rows) {
            // The row's slot of x is free (its last read is behind the packs above): the reader lands row + DX.
            PACK((sr::set(get_arg(args::rs_sem_x_free), row + 1)));
        }
        (void)row;
    };

    auto rs_normalize = [&](uint32_t row, bool real) RMS_NORM_BLOCK_OP {
#ifndef RMS_NORM_NO_GAMMA
        // The first multiply, x * gamma (gamma row-broadcast) -> the row's run; its set-up ahead of gamma's wait. Both
        // operands are tiles of one ring under two mappings: BinaryFpu's init as its two calls.
        pack_init(dfb::scratch_tiles);
        pack_reconfig_data_format(dfb::scratch_tiles);
        reconfig_data_format(dfb::scratch_tiles, dfb::scratch_tiles);
        MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::ROW, MATH_FIDELITY>(
            dfb::scratch_tiles, dfb::scratch_tiles, false)));
        UNPACK((llk_unpack_AB_init<ckernel::BroadcastType::ROW>(dfb::scratch_tiles, dfb::scratch_tiles)));
        if (real && row == 0) {
            // gamma has landed (set after its reads' barrier); set back for the next run.
            UNPACK((sr::wait_min(get_arg(args::rs_sem_weights), 1)));
            UNPACK((sr::set(get_arg(args::rs_sem_weights), 0)));
        }
        rs_windows(
            [&](uint32_t w, uint32_t j) RMS_NORM_BLOCK_OP {
                mul_tiles_bcast<ckernel::BroadcastType::ROW>(
                    dfb::scratch_tiles, dfb::scratch_tiles, x_at(row) + w, w, j);
            },
            XG_AT,
            false,
            row,
            real);
#endif
        // rinv (and the run) behind one ring event; the last multiply's set-up ahead of its wait.
        if (real) {
            scratch.push_back(N);
        }
        pack_init(dfb::scratch_tiles);
        pack_reconfig_data_format(dfb::scratch_tiles);
        reconfig_data_format(dfb::scratch_tiles, dfb::scratch_tiles);
        MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
            dfb::scratch_tiles, dfb::scratch_tiles, false)));
        UNPACK((llk_unpack_AB_init<ckernel::BroadcastType::COL>(dfb::scratch_tiles, dfb::scratch_tiles)));
        if (real) {
            scratch.wait_front(N);
        }
        if (real && row >= DO) {
            // The result's slot is free: the writes of row - DO have left the core.
            UNPACK((sr::wait_min(get_arg(args::rs_sem_out_done), row + 1 - DO)));
        }
        rs_windows(
            [&](uint32_t w, uint32_t j) RMS_NORM_BLOCK_OP {
                mul_tiles_bcast<ckernel::BroadcastType::COL>(
                    dfb::scratch_tiles, dfb::scratch_tiles, (has_gamma ? XG_AT : x_at(row)) + w, RINV_AT, j);
            },
            out_at(row),
            true,
            row,
            real);
        if (real) {
            scratch.pop_front(N);
        }
    };

    // Pass 0 is the dry pass (on slot 0, inside the wait for row 0's landing), pass r + 1 is row r.
    for (uint32_t pass = 0; pass <= rows; ++pass) {
        const bool real = pass != 0;
        const uint32_t row = real ? pass - 1 : 0;
        rs_statistic(row, real);
        rs_normalize(row, real);
    }
    // The words this kernel reads, left at 0 for the next run: every count of this run was read (the mover wrote its
    // last x_ready before the last row's statistic read it, its last out_done before the last row's wait for it). The
    // writer sets out_ready back after its last write.
    UNPACK((sr::set(get_arg(args::rs_sem_x_ready), 0)));
    if (rows > DO) {
        UNPACK((sr::set(get_arg(args::rs_sem_out_done), 0)));
    }
    if (rows > DX) {
        PACK((sr::set(get_arg(args::rs_sem_x_free), 0)));  // behind this thread's last count: every row was landed
    }
    // The base words of the reader and the weight reader: read before the first row's statistic and x * gamma. (The
    // writer's, the last, is set back by the writer once read: nothing here waits for its start.)
    for (uint32_t i = 0; i + 1 < get_arg(args::rs_bases); ++i) {
        UNPACK((sr::set(get_arg(args::rs_sem_base) + i, 0)));
    }
#else
    DataflowBuffer x_tiles(dfb::x_tiles);
#ifndef RMS_NORM_NO_GAMMA
    DataflowBuffer gamma_tiles(dfb::gamma_tiles);
#ifdef RMS_NORM_XGAMMA
    DataflowBuffer xgamma(dfb::xgamma);
#endif
    constexpr auto srcb_init_ring = dfb::gamma_tiles;
#else
    constexpr auto srcb_init_ring = RMS_NORM_RINV_RING;  // SrcB of the one multiply left (x * rinv)
#endif
#ifdef RMS_NORM_ROWS_STAT_IN_DEST
    constexpr uint32_t gamma_off = 0;              // no scaler tile and no sq_acc ring: the statistic stays in DEST
    (void)scaler_tiles;
#elif defined(RMS_NORM_NO_SCALER)
    // A combine call whose statistic reads no scaler tile (the column partial's scaler is a face the SFPU stores in
    // DEST, the combiner sums by FPU adds): the weight reader makes none, gamma_tiles holds gamma only.
    static_assert(sharded && partial_reduced && !masked, "no scaler tile: column partials of whole tiles");
#if !defined(RMS_NORM_SQ_IN_DEST) || !defined(RMS_NORM_GATHER_RINV_FUSED)
#error "RMS_NORM_NO_SCALER needs the in-DEST partial and the fused combiner window: nothing else reads no scaler"
#endif
    constexpr uint32_t gamma_off = 0;
    (void)scaler_tiles;
#elif defined(RMS_NORM_SCALER_IN_GAMMA)
    auto& reduce_scaler = gamma_tiles;             // the scaler (and the mask) are gamma_tiles' first entries
    constexpr uint32_t gamma_off = scaler_tiles;   // gamma tile w is entry gamma_off + w
#else
    DataflowBuffer reduce_scaler(dfb::reduce_scaler);
    constexpr uint32_t gamma_off = 0;
#endif
#ifndef RMS_NORM_ROWS_STAT_IN_DEST
    DataflowBuffer sq_acc(dfb::sq_acc);
#endif
#ifndef RMS_NORM_NO_ROW_SUMSQ
    DataflowBuffer row_sumsq(dfb::row_sumsq);
#endif
#ifdef RMS_NORM_SHARDED
    DataflowBuffer gather(dfb::gather);
    auto& rinv = gather;                           // the row's rinv: the last entry of its gather slot
    const uint32_t rinv_at = is_combiner ? 0u : GT;  // its index from the front (the combiner popped the partials)
#elif defined(RMS_NORM_RINV_IN_XGAMMA)
    static_assert(!norm_stream, "rinv in xgamma: a block is read at its offset in the row's run");
    auto& rinv = xgamma;                           // the row's rinv: the first entry of its run of xgamma
    constexpr uint32_t rinv_at = 0;
#else
    DataflowBuffer rinv(dfb::rinv);
    constexpr uint32_t rinv_at = 0;
#endif
    DataflowBuffer out_tiles(dfb::out_tiles);
#ifdef RMS_NORM_XNORM
    DataflowBuffer beta_tiles(dfb::beta_tiles);
    DataflowBuffer xnorm(dfb::xnorm);
    auto& norm_pack = xnorm;
#elif defined(RMS_NORM_BETA)
    DataflowBuffer beta_tiles(dfb::beta_tiles);
    DataflowBuffer beta_full(dfb::beta_full);
    auto& norm_pack = out_tiles;
#else
    auto& norm_pack = out_tiles;
#endif
    constexpr auto norm_dst = RMS_NORM_NORM_RING;
#ifdef RMS_NORM_RESIDUAL
    DataflowBuffer res_tiles(dfb::res_tiles);
    DataflowBuffer xsum(dfb::xsum);
    auto& x_src = xsum;
#else
    auto& x_src = x_tiles;
#endif
#ifdef RMS_NORM_SHARDED
#ifdef RMS_NORM_SQ_IN_XGAMMA
    auto& sq_total = xgamma;
#else
    DataflowBuffer sq_total(dfb::sq_total);
#endif
#ifdef RMS_NORM_RINV_IN_SQ_ACC
    auto& rinv_out = sq_acc;
#else
    DataflowBuffer rinv_out(dfb::rinv_out);
#endif
    constexpr auto rinv_dst = RMS_NORM_RINV_OUT_RING;  // the combiner's rinv goes to the combine kernel
#else
    constexpr auto rinv_dst = RMS_NORM_RINV_RING;  // a NEO's own row: compute -> compute
#endif

#ifdef RMS_NORM_SQ_IN_XGAMMA
    // sq_total's runs (a row's 1 or 2 Σx² tiles) and xgamma's (a row's Wt tiles, a block of k at a time) share one
    // ring, each run drained before the next starts. A run is waited (and its tiles indexed) as one window, so it must
    // not straddle the ring's end: before a run that would, the rest of the ring is pushed and popped empty (a pad).
    // The ring holds Wt + the most sq_total tiles of a row, so a row of one sq run and its xgamma run (the decode
    // shards: one tile-row) never pads; a lookahead of 2 pads once.
    constexpr uint32_t sqxg_cap = get_arg(args::sqxg_cap);
    static_assert(C == 1 && !combiner_xgamma_first && partial_reduced, "sq_total in xgamma: one NEO, column partials");
    uint32_t sqxg_pos = 0;
    auto sqxg_align = [&](uint32_t n) {
        if (sqxg_pos + n > sqxg_cap) {
            const uint32_t pad = sqxg_cap - sqxg_pos;
            // No tile is packed or unpacked: the no-write packer op and the unpacker NOP order the PUSH after its
            // WAIT_FREE and the POP after its WAIT (TEN-4746, api/compute/pack.h dummy_pack).
            xgamma.reserve_back(pad);
            dummy_pack(dfb::xgamma);
            xgamma.push_back(pad);
            xgamma.wait_front(pad);
            dummy_unpack(dfb::xgamma);
            xgamma.pop_front(pad);
            sqxg_pos = 0;
        }
    };
    auto sqxg_advance = [&](uint32_t n) { sqxg_pos = (sqxg_pos + n) % sqxg_cap; };
#else
    auto sqxg_align = [](uint32_t) {};
    auto sqxg_advance = [](uint32_t) {};
#endif
    compute_kernel_hw_startup(dfb::x_tiles, srcb_init_ring, dfb::out_tiles);
#if defined(RMS_NORM_SQ_IN_DEST) || defined(RMS_NORM_ROWS_STAT_IN_DEST)
    // The SFPU's own set-up (config register, its address mode, counters), once: the scaler face is a plain store, and
    // the statistic's tail restates the same set-up with its own init.
    MATH((ckernel::_llk_math_sfpu_init_()));
#endif
#ifdef RMS_NORM_SHARDED
    constexpr auto sq_last_ring = RMS_NORM_SQ_TOTAL_RING;  // square_last's partial: the column partial's second tile
    auto& sq_last_pack = sq_total;
#elif !defined(RMS_NORM_ROWS_STAT_IN_DEST)
    constexpr auto sq_last_ring = dfb::sq_acc;    // square_last's partial: the row's last sq_acc tile
    auto& sq_last_pack = sq_acc;
#endif
#ifdef RMS_NORM_W_PARTIAL
    DataflowBuffer xmask(dfb::xmask);
#endif
    static_assert(masked == RMS_NORM_W_PARTIAL_DEFINED, "width_partial: host define and CT argument differ");
#if !defined(RMS_NORM_ROWS_STAT_IN_DEST) && !defined(RMS_NORM_NO_SCALER)
    if constexpr (masked) {
        // The scaler and the column mask (every core that masks makes both: masked keeps column partials on).
        reduce_scaler.wait_front(scaler_tiles);
    }
#endif

    // ---- operand specs of the block operations ----
    // Σx²: resident, the row grows tile by tile as the reader lands it and stays; streamed, one tile at a time;
    // sharded, the row at its offset in the waited shard.
    constexpr auto x_square =
        sharded    ? input(x_ring, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                           DataFormatReconfig::Enabled, TileAddressing::Offset)
        : streamed ? input(x_ring, WaitPolicy::PerTile, PopPolicy::PerTile, InputTileMapping::Scalar)
                   : input(x_ring, WaitPolicy::Cumulative, PopPolicy::None, InputTileMapping::Block);
    // square_last: the row's last tile at its offset (streamed: the front tile, waited and popped around the chain,
    // which reads it twice), and the column mask, reduce_scaler entry 1, its row 0 broadcast down.
    constexpr auto x_last = input(x_ring, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                  DataFormatReconfig::Enabled, TileAddressing::Offset);
#if !defined(RMS_NORM_ROWS_STAT_IN_DEST) && !defined(RMS_NORM_NO_SCALER)
    constexpr auto mask_row = input(
        RMS_NORM_SCALER_RING,
        BroadcastDim::Row,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Row,
        DataFormatReconfig::Enabled,
        TileAddressing::Offset);
#endif
#ifdef RMS_NORM_SHARDED
    // sharded, `partial_reduced`: the slice's Σx² tile before its in-tile reduce; the combiner's sum of the columns.
    constexpr auto sq_total_out = output(
        RMS_NORM_SQ_TOTAL_RING,
        ReservePolicy::OneUpfront,
        PushPolicy::OneAtEnd,
        DataFormatReconfig::Enabled,
        TileAddressing::Direct,
        DestAccumulation::WholeShape);
#ifndef RMS_NORM_NO_ROW_SUMSQ
    constexpr auto row_sumsq_out = output(
        dfb::row_sumsq,
        ReservePolicy::OneUpfront,
        PushPolicy::OneAtEnd,
        DataFormatReconfig::Enabled,
        TileAddressing::Direct,
        DestAccumulation::WholeShape);
#endif
#endif
#ifndef RMS_NORM_ROWS_STAT_IN_DEST
    constexpr auto sq_out = output(
        dfb::sq_acc,
        ReservePolicy::OneUpfront,
        PushPolicy::OneAtEnd,
        DataFormatReconfig::Enabled,
        TileAddressing::Direct,
        DestAccumulation::WholeShape);
#endif
    // x * gamma: resident and sharded, the block at its offset in the waited row (shard); streamed, the next k
    // tiles of the stream.
    constexpr auto x_block = streamed ? input(x_ring, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block)
                                      : input(
                                            x_ring,
                                            WaitPolicy::None,
                                            PopPolicy::None,
                                            InputTileMapping::Block,
                                            DataFormatReconfig::Enabled,
                                            TileAddressing::Offset);
#ifndef RMS_NORM_NO_GAMMA
    // gamma: waited once (all Wt tiles, kept for the kernel), the block at its offset, row 0 broadcast down.
    constexpr auto gamma_row = input(
        dfb::gamma_tiles,
        BroadcastDim::Row,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Row,
        DataFormatReconfig::Enabled,
        TileAddressing::Offset);
#endif
#ifdef RMS_NORM_RINV_IN_XGAMMA
    // The block at its offset in the row's run of xgamma (1 + base: rinv is entry 0): the run so far is waited for
    // (the chain's upfront wait counts from the front: 1 + base + the block) and popped whole by normalize_row.
    constexpr auto xg_block = input(dfb::xgamma, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block,
                                    DataFormatReconfig::Enabled, TileAddressing::Offset);
#elif defined(RMS_NORM_XGAMMA)
    constexpr auto xg_block = norm_stream
                                  ? input(dfb::xgamma, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block)
                                  : input(dfb::xgamma, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block);
#endif
#ifdef RMS_NORM_BETA
#ifdef RMS_NORM_XNORM
    // beta: waited once (all Wt tiles, at the first add_beta, kept for the kernel), the block at its offset, row 0
    // broadcast down; xnorm: the block rinv_scale_block just packed. Without reconfig (InitReconfigOwner::Caller: the
    // kernel emits the add's set-up ahead of beta's wait).
    constexpr auto xn_block_nr =
        norm_stream ? input(dfb::xnorm, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block,
                            DataFormatReconfig::Disabled)
                    : input(dfb::xnorm, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block,
                            DataFormatReconfig::Disabled);
    constexpr auto beta_row_nr = input(
        dfb::beta_tiles,
        BroadcastDim::Row,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Row,
        DataFormatReconfig::Disabled,
        TileAddressing::Offset);
#endif
    bool beta_waited = false;
#endif
#ifdef RMS_NORM_BETA_FULL
    // fused: beta's row broadcast, the block at its offset (a DEST-reuse operand: no broadcast of its own).
    constexpr auto beta_full_block = input(
        dfb::beta_full,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Block,
        DataFormatReconfig::Enabled,
        TileAddressing::Offset);
#endif
    // fused rows path with a weight: rinv is a full tile (rinv_row broadcasts column 0), read as is for every tile.
    constexpr bool rinv_full = fused == 1 && has_gamma;
    // rinv_in_reduce: rinv in column 0 (not the fused rows stage), and a combiner's statistic that ends in a reduce
    // (not the column partials, whose sum is an FPU-add chain).
    static_assert(!rinv_in_reduce || (!rinv_full && !partial_reduced), "rinv_in_reduce: a reduce, rinv in column 0");
    constexpr auto rinv_tile = input(RMS_NORM_RINV_RING, WaitPolicy::None, PopPolicy::None, InputTileMapping::Scalar);
    // The normalize passes' outputs: a DEST window of `dest_block` tiles is reserved and pushed whole.
    constexpr auto block_out = [](auto ring) constexpr {
        return dest_block > 1 ? output(ring, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize) : output(ring);
    };
    // rinv: waited once per row, column 0 broadcast across the columns, popped after the row's last block. On the
    // combine regimes it is read at `rinv_at` of the front of its ring (Offset addressing).
    constexpr auto rinv_addressing = sharded ? TileAddressing::Offset : TileAddressing::Direct;
    constexpr auto rinv_col = input(
        input(RMS_NORM_RINV_RING, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col, DataFormatReconfig::Enabled,
              rinv_addressing),
        BroadcastDim::Col);
    // Init ahead of waits: the * rinv pass with its set-up issued ahead of the row's rinv wait, on the combine
    // regimes (the wait is there), the three-pass stage with x * gamma first (rinv_first waits before its first pass),
    // and not where a streamed residual's add runs between the set-up and the pass (no weight, streamed). The last
    // multiply (* rinv; under rinv_first * gamma; without a weight the only one) with its set-up issued by the kernel
    // ahead of its operand's wait: every regime.
    constexpr bool last_ahead = fused == 0 && !(residual && streamed && !has_gamma);
    // The first multiply of the three-pass stage alike, on the rows path (gamma's wait at row 0, or rinv's, is there).
    constexpr bool first_ahead = !sharded && fused == 0 && has_gamma;
    // rows path: the row's rinv is waited by the pass that reads it (after that pass's set-up), not at the stage's top.
    constexpr bool rinv_wait_in_pass = !sharded && (has_gamma ? first_ahead : last_ahead);
    (void)last_ahead;
    (void)first_ahead;
    (void)rinv_wait_in_pass;
    // The same specs without reconfig: under InitReconfigOwner::Caller the caller emits it.
    constexpr auto block_out_nr = [](auto ring) constexpr {
        return dest_block > 1
                   ? output(ring, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize, DataFormatReconfig::Disabled)
                   : output(ring, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled);
    };
    constexpr auto rinv_col_nr = input(
        input(
            RMS_NORM_RINV_RING,
            WaitPolicy::None,
            PopPolicy::None,
            InputTileMapping::Col,
            DataFormatReconfig::Disabled,
            rinv_addressing),
        BroadcastDim::Col);
    constexpr auto x_block_nr =
        streamed ? input(x_ring, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block,
                         DataFormatReconfig::Disabled)
                 : input(x_ring, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                         DataFormatReconfig::Disabled, TileAddressing::Offset);
#ifdef RMS_NORM_XGAMMA
#ifdef RMS_NORM_RINV_IN_XGAMMA
    constexpr auto xg_block_nr = input(dfb::xgamma, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block,
                                       DataFormatReconfig::Disabled, TileAddressing::Offset);
#else
    constexpr auto xg_block_nr =
        norm_stream ? input(dfb::xgamma, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block,
                            DataFormatReconfig::Disabled)
                    : input(dfb::xgamma, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block,
                            DataFormatReconfig::Disabled);
#endif
    constexpr auto gamma_row_nr = input(
        dfb::gamma_tiles,
        BroadcastDim::Row,
        WaitPolicy::None,
        PopPolicy::None,
        InputTileMapping::Row,
        DataFormatReconfig::Disabled,
        TileAddressing::Offset);
    // The three-pass stage's multiplies: x * gamma then * rinv, or (rinv_first) x * rinv then * gamma.
    using first_gamma_mul = BinaryFpu<BinaryFpuOp::Mul, x_block_nr, gamma_row_nr>;
    using first_rinv_mul = BinaryFpu<BinaryFpuOp::Mul, x_block_nr, rinv_col_nr>;
#ifndef RMS_NORM_RINV_IN_XGAMMA  // there the * rinv pass is the kernel's own windows (one ring, two mappings)
    using last_rinv_mul = BinaryFpu<BinaryFpuOp::Mul, xg_block_nr, rinv_col_nr>;
#endif
    using last_gamma_mul = BinaryFpu<BinaryFpuOp::Mul, xg_block_nr, gamma_row_nr>;
#else
    using last_rinv_mul = BinaryFpu<BinaryFpuOp::Mul, x_block_nr, rinv_col_nr>;  // no weight: x * rinv, the one pass
#endif

    // The residual's borrowed shard (sharded only): waited whole before the first row, popped after the last.
    auto res_tiles_wait_pop = [&](uint32_t n, bool wait) RMS_NORM_BLOCK_OP {
#ifdef RMS_NORM_RESIDUAL
        if (wait) {
            res_tiles.wait_front(n);
        } else {
            res_tiles.pop_front(n);
        }
#else
        (void)n;
        (void)wait;
#endif
    };

    // The tile offset of a row in x_tiles: the shard is addressed whole; a resident row sits at the front.
    auto row_base = [&](uint32_t row) RMS_NORM_BLOCK_OP -> uint32_t { return sharded ? row * Wt : 0u; };

    // add_residual: x + residual over n tiles of a row, from column tile `base` -> xsum. Interleaved: the next n
    // tiles of the two streams; sharded: the row's tiles in the two waited shards.
    auto add_residual = [&](uint32_t row, uint32_t base, uint32_t n) RMS_NORM_BLOCK_OP {
#ifdef RMS_NORM_RESIDUAL
        constexpr auto x_add = sharded ? input(dfb::x_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                               DataFormatReconfig::Enabled, TileAddressing::Offset)
                                       : input(dfb::x_tiles);
        constexpr auto res_add = sharded ? input(dfb::res_tiles, WaitPolicy::None, PopPolicy::None,
                                                 InputTileMapping::Block, DataFormatReconfig::Enabled,
                                                 TileAddressing::Offset)
                                         : input(dfb::res_tiles);
        const uint32_t at = sharded ? row_base(row) + base : 0u;
        pack_init(x_ring);
        if constexpr (sharded && add_dest_block > 1) {
            // split: the slice's tiles at their offsets in the two waited rings, a DEST window at a time.
            ckl::eltwise_chain(
                IterationShape::grid(1, n).block_size(add_dest_block),
                BinaryFpu<BinaryFpuOp::Add, x_add, res_add>{x_tiles, res_tiles, at, at},
                PackTile<output(x_ring, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize)>{xsum});
        } else if constexpr (add_dest_block > 1) {
            // A streaming reader is clamped to one tile per DEST window: the window takes block-synchronized inputs
            // (each stream ring holds at least one window per NEO, checked on the host).
            constexpr auto x_win =
                input(dfb::x_tiles, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
            constexpr auto res_win =
                input(dfb::res_tiles, WaitPolicy::PerBlockSize, PopPolicy::PerBlockSize, InputTileMapping::Block);
            ckl::eltwise_chain(
                IterationShape::grid(1, n).block_size(add_dest_block),
                BinaryFpu<BinaryFpuOp::Add, x_win, res_win>{x_tiles, res_tiles},
                PackTile<output(x_ring, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize)>{xsum});
        } else {
            ckl::eltwise_chain(
                IterationShape::tiles(n),
                BinaryFpu<BinaryFpuOp::Add, x_add, res_add>{x_tiles, res_tiles, at, at},
                PackTile<output(x_ring)>{xsum});
        }
#else
        (void)row;
        (void)base;
        (void)n;
#endif
    };

    // square_last (masked): (x ⊙ mask) ⊙ x over the row's last tile -> one partial tile (sq_acc; sharded: sq_total).
    auto square_last = [&](uint32_t row) RMS_NORM_BLOCK_OP {
        if constexpr (masked) {
            const uint32_t last = streamed ? 0u : row_base(row) + Wt - 1;
            if constexpr (streamed) {
                x_src.wait_front(1);
            } else if constexpr (!sharded) {
                x_src.wait_front(Wt);  // resident: the Σx² pass's cumulative wait reached Wt - 1
            }
#ifdef RMS_NORM_W_PARTIAL
            pack_init(dfb::xmask);
            ckl::eltwise_chain(
                IterationShape::one_tile(),
                BinaryFpu<BinaryFpuOp::Mul, x_last, mask_row>{x_src, reduce_scaler, last, 1u},
                PackTile<output(dfb::xmask)>{xmask});
            pack_init(sq_last_ring);
            ckl::eltwise_chain(
                IterationShape::one_tile(),
                BinaryFpu<BinaryFpuOp::Mul, x_last, input(dfb::xmask)>{x_src, xmask, last},
                PackTile<output(sq_last_ring)>{sq_last_pack});
#endif
            if constexpr (streamed) {
                x_src.pop_front(1);
            }
        } else {
            (void)row;
        }
    };

    // rinv_tail: the statistic's tail on DEST tile `tile`, the sums in column 0 of faces 0 and 2 -> rinv there (see the
    // head of the file). The SFPU's init (rsqrt_init) has run. Where the tail is the rsqrt body (RMS_NORM_TAIL_ROWS)
    // the row form, 2 vectors and the moves around them; where it is the LUT the 8 vectors of the even columns.
    auto rinv_tail = [inv_width, epsilon](uint32_t tile) {
#ifdef RMS_NORM_TAIL_ROWS
        UNPACK((ckernel::rinv_tail_rows_valid_()));
        MATH((ckernel::rinv_tail_rows_<APPROX, DST_ACCUM_MODE, !inv_width_in_scaler>(tile, epsilon, inv_width)));
#else
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_rinv_tail,
            (APPROX, 4, DST_ACCUM_MODE, !inv_width_in_scaler, 2 /*STRIDE: the even columns*/),
            tile,
            VectorMode::C,
            epsilon,
            inv_width)));
#endif
        (void)tile;
        (void)inv_width;
        (void)epsilon;
    };

    // square_accumulate_row: Σ_w x_w² over the row's Wt tiles (this core's slice when sharded) in DEST -> sq_acc.
    // With a residual, x is x + residual (add_residual first: the row, or, streamed, block by block). Masked, the
    // first Wf tiles, then square_last.
    auto square_accumulate_row = [&](uint32_t row) RMS_NORM_BLOCK_OP {
#ifdef RMS_NORM_ROWS_STAT_IN_DEST
        {
            // The row's statistic in ONE DEST window, the kernel's own (tile_regs_*, pack_tile: no helper accumulates
            // in DEST, reduces that tile there and runs an SFPU tail on the result). The squares accumulate in DEST
            // tile 0 with the chain element's own init and mul_tiles (the row waited cumulatively, or tile by tile when
            // streamed, as the chain's Σx² pass did), the SFPU stores the scaler face in DEST tile 2 (after the
            // multiplies: the store takes its format from SrcB's, which the kernel's first unpack sets), the tile is
            // reduced along the row into DEST tile 1 (see the head of the file), the rinv tail runs on DEST tile 1
            // (faces 0 and 2) and that tile is packed to rinv.
            using sq_mul = BinaryFpu<BinaryFpuOp::Mul, x_square, x_square, Dst::D0, DestAccumulation::WholeShape>;
            if constexpr (residual) {
                add_residual(row, 0, Wt);  // resident: the row's sums into xsum, read below as x
            }
            rinv.reserve_back(1);
            pack_init(rinv_dst);
            reconfig_data_format(x_ring, x_ring);
            pack_reconfig_data_format(rinv_dst);
            sq_mul::init();
            tile_regs_acquire();
            for (uint32_t w = 0; w < Wt; ++w) {
                if constexpr (streamed) {
                    x_src.wait_front(1);
                    mul_tiles(x_ring, x_ring, 0, 0, 0);
                    x_src.pop_front(1);
                } else {
                    x_src.wait_front(w + 1);
                    mul_tiles(x_ring, x_ring, w, w, 0);
                }
            }
#ifdef RMS_NORM_STAT_ROUND
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, round_face_to_bf16, (8), 0 /*DEST tile: the squares*/, VectorMode::RC)));
#endif
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                fill_scaler_face,
                (8),
                2 /*DEST tile: SQ_IN_DEST_SCALER_ROW*/,
                VectorMode::None,
                inv_width_in_scaler ? inv_width : 1.0f)));
            UNPACK((ckernel::sq_in_dest_valids_()));
            MATH((ckernel::sq_in_dest_reduce_row_(x_ring)));
            // The statistic's tail on the reduced tile: rinv_post_op's two calls (its init, then rinv_tail), on DEST
            // tile 1 where the reduce helper's post-op ran them on its tile 0.
            MATH((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
            rinv_tail(1 /*DEST tile: SQ_IN_DEST_OUT_ROW*/);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(1 /*DEST tile: SQ_IN_DEST_OUT_ROW*/, rinv_dst);
            tile_regs_release();
            rinv.push_back(1);
            (void)row;
            return;
        }
#else
        if constexpr (residual && streamed) {
            // The first Wf tiles a block of k at a time, then (masked) the last tile alone: one partial each.
            for (uint32_t base = 0; base < Wf; base += k) {
                const uint32_t kb = (Wf - base < k) ? Wf - base : k;
                add_residual(row, base, kb);
                pack_init(dfb::sq_acc);
                ckl::eltwise_chain(
                    IterationShape::tiles(kb),
                    BinaryFpu<BinaryFpuOp::Mul, x_square, x_square, Dst::D0, DestAccumulation::WholeShape>{
                        x_src, x_src, 0u, 0u},
                    PackTile<sq_out>{sq_acc});
            }
            if constexpr (masked) {
                add_residual(row, Wt - 1, 1);
                square_last(row);
            }
            return;
        }
        if constexpr (residual) {
            add_residual(row, 0, Wt);
            if constexpr (sharded) {
                x_src.wait_front(row_base(row) + Wt);  // xsum holds the shard's sums: rows 0..row now
            }
        }
#ifdef RMS_NORM_SHARDED
        if constexpr (partial_reduced) {
            // The slice's Σx² tile -> sq_total, reduced in-tile here (scaler: 1.0 or 1/W) -> sq_acc: the partial
            // sent to the combiner is a column (faces 0 and 2 only go over the NoC).
            // masks_last: the masked last tile is a second sq_total tile (square_last); both reduced as a 1 x 2 block.
#ifdef RMS_NORM_SQ_IN_DEST
            {
                // One DEST window, the kernel's own (tile_regs_*, pack_tile: no helper accumulates in DEST and then
                // reduces that tile there): the squares accumulate in DEST tile 0 with the chain element's own init
                // and mul_tiles, the SFPU stores the scaler face (after the multiplies: the store takes its format from
                // SrcB's, which the kernel's first unpack sets), the tile is reduced along the row into DEST tile 1
                // (see the head of the file), and that tile is packed to sq_acc.
                using sq_mul = BinaryFpu<BinaryFpuOp::Mul, x_square, x_square, Dst::D0, DestAccumulation::WholeShape>;
                sq_acc.reserve_back(1);
                pack_init(dfb::sq_acc);
                reconfig_data_format(x_ring, x_ring);
                pack_reconfig_data_format(dfb::sq_acc);
                sq_mul::init();
                tile_regs_acquire();
                for (uint32_t w = 0; w < Wf; ++w) {
                    mul_tiles(x_ring, x_ring, row_base(row) + w, row_base(row) + w, 0);
                }
                MATH((SFPU_UNARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    fill_scaler_face,
                    (8),
                    2 /*DEST tile: SQ_IN_DEST_SCALER_ROW*/,
                    VectorMode::None,
                    inv_width_in_scaler ? inv_width : 1.0f)));
                UNPACK((ckernel::sq_in_dest_valids_()));
                MATH((ckernel::sq_in_dest_reduce_row_(x_ring)));
#ifdef RMS_NORM_STAT_ROWS
                // Row-form statistic: the column partial to row form before the pack (the kernel's head).
                UNPACK((ckernel::stat_rows_srcb_valid_()));
                MATH((ckernel::stat_rows_partial_to_rows_()));
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(1 /*DEST tile: SQ_IN_DEST_OUT_ROW*/, dfb::sq_acc);
                tile_regs_release();
                sq_acc.push_back(1);
                return;
            }
#else
            // The helper path: a call of two formats, or of a W that is not a multiple of 32.
            const uint32_t sq_run = (Wf > 0 ? 1u : 0u) + (masks_last ? 1u : 0u);
            sqxg_align(sq_run);
            pack_init(RMS_NORM_SQ_TOTAL_RING);
            if (Wf > 0) {
                ckl::eltwise_chain(
                    IterationShape::tiles(Wf),
                    BinaryFpu<BinaryFpuOp::Mul, x_square, x_square, Dst::D0, DestAccumulation::WholeShape>{
                        x_src, x_src, row_base(row), row_base(row)},
                    PackTile<sq_total_out>{sq_total});
            }
            if (masks_last) {
                square_last(row);
                ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, RMS_NORM_SQ_TOTAL_RING, RMS_NORM_SCALER_RING, dfb::sq_acc>(
                    sq_total, reduce_scaler, sq_acc, ckl::ReduceInputBlockShape::row(Wf > 0 ? 2 : 1));
                sqxg_advance(sq_run);
                return;
            }
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, RMS_NORM_SQ_TOTAL_RING, RMS_NORM_SCALER_RING, dfb::sq_acc>(
                sq_total, reduce_scaler, sq_acc, ckl::ReduceInputBlockShape::single());
            sqxg_advance(sq_run);
            return;
#endif
        }
#endif
        pack_init(dfb::sq_acc);
        if (Wf > 0) {
            ckl::eltwise_chain(
                IterationShape::tiles(Wf),
                BinaryFpu<BinaryFpuOp::Mul, x_square, x_square, Dst::D0, DestAccumulation::WholeShape>{
                    x_src, x_src, row_base(row), row_base(row)},
                PackTile<sq_out>{sq_acc});
        }
        if constexpr (!sharded) {
            square_last(row);  // masked: the row's last tile, its own partial
        }
#endif
    };

    // rinv_row: rsqrt(sum * (1/W) + eps). The scalars are filled DEST tiles (see the header). With
    // `inv_width_in_scaler` the reduce already took the mean (1/W in its scaler, W a power of two): rsqrt(sum + eps).
#ifdef RMS_NORM_SHARDED
    auto& rinv_pack = rinv_out;
#else
    auto& rinv_pack = rinv;
#endif
    // `rinv_full` (fused rows path): the sum's column 0 broadcast across the columns, so rinv is a full tile.
    auto rinv_chain = [&](auto load) RMS_NORM_BLOCK_OP {
        pack_init(rinv_dst);
        if constexpr (inv_width_in_scaler) {
            ckl::eltwise_chain(
                IterationShape::one_tile(),
                load,
                ckl::FillScalar<Dst::D1>{epsilon},
                ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
                ckl::Rsqrt<>{},
                PackTile<output(rinv_dst)>{rinv_pack});
        } else {
            ckl::eltwise_chain(
                IterationShape::one_tile(),
                load,
                ckl::FillScalar<Dst::D1>{inv_width},
                ckl::MulBinary<Dst::D0, Dst::D1, Dst::D0>{},
                ckl::FillScalar<Dst::D1>{epsilon},
                ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
                ckl::Rsqrt<>{},
                PackTile<output(rinv_dst)>{rinv_pack});
        }
    };
    // rinv_post_op: the same statistic on the reduce's own DEST tile (dst = 0 for REDUCE_ROW), or on the combiner's
    // summed column partials: one SFPU pass over faces 0 and 2 (calculate_rinv_tail), with its own init (the reduce
    // leaves the SFPU unconfigured). Column 0 is all that is read of rinv (rinv_col). Every reduce it rides is
    // REDUCE_ROW over one tile-row (ReduceInputBlockShape::single() / row(n)): one output tile per call, the case in
    // which an SFPU post-op inside reduce<SUM, REDUCE_ROW> is correct on Quasar; never pass it to a reduce with several
    // output tiles per call.
    auto rinv_post_op = [rinv_tail](uint32_t dst) {
        // rsqrt(x [* 1/W] + eps) on the sums of column 0 (the raw-LLK tail above).
        MATH((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
        rinv_tail(dst);
    };
#ifdef RMS_NORM_NO_ROW_SUMSQ
    // No row_sumsq ring: every compiled statistic packs rinv itself (the host sets the define only then).
#ifdef RMS_NORM_GATHER_RINV_FUSED
    static_assert(!rinv_full && (rinv_in_reduce || partial_reduced), "row_sumsq is needed by this statistic");
#else
    static_assert(!rinv_full && rinv_in_reduce, "row_sumsq is needed by this statistic");
#endif
    auto rinv_row = [&]() RMS_NORM_BLOCK_OP {};
#else
    auto rinv_row = [&]() RMS_NORM_BLOCK_OP {
        if constexpr (rinv_full) {
            rinv_chain(ckl::UnaryBcast<BroadcastDim::Col, input(dfb::row_sumsq), Dst::D0>{row_sumsq});
        } else {
            rinv_chain(ckl::CopyTile<input(dfb::row_sumsq), Dst::D0>{row_sumsq});
        }
    };
#endif

    // statistic_row: the row's Σx² -> rinv. Interleaved: this NEO's own row (reduce_row in-tile, scaler 1.0,
    // waited not popped). Sharded, combiner only: the GT tiles the combine kernel gathered for the row, either
    // (`pairwise`, a large group) summed pairwise into one DEST tile (GT/2 FPU adds) and that tile reduced in-tile like
    // an interleaved row, or (a small group) reduced as one 1 x GT block -> rinv_out. The host picks the cheaper by the
    // group size (PAIRWISE_GATHER_MIN_GROUP).
    auto statistic_row = [&]() RMS_NORM_BLOCK_OP {
#ifdef RMS_NORM_SHARDED
        if constexpr (partial_reduced) {
            // The G partials are columns (each core reduced its slice): their pairwise sum is the row's Σx² (or its
            // mean) in column 0, packed straight into row_sumsq. Faces 1 and 3 of a gathered partial are never
            // written (only faces 0 and 2 travel): what they sum to is never read (rinv is read in column 0).
            constexpr uint32_t half = GT / 2;
            constexpr auto g_lo = input(dfb::gather, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block);
            constexpr auto g_hi = input(dfb::gather, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                        DataFormatReconfig::Enabled, TileAddressing::Offset);
#ifndef RMS_NORM_GATHER_RINV_FUSED
            gather.wait_front(GT);
#endif
#ifdef RMS_NORM_GATHER_RINV_FUSED
            // Host knob GATHER_RINV_FUSED: the pairwise sum and the statistic in ONE DEST window, packed once straight
            // into rinv_out. Helper substitution, stated: the DEST window and the pack are this kernel's (tile_regs_*,
            // pack_tile) because no helper expresses "accumulate in DEST, then SFPU on the accumulated tile, then one
            // pack": eltwise_chain runs a DEST-only element per walk step (so rsqrt would land on every partial sum),
            // and the reduce helper's form of exactly this (ReduceAlgorithm::AccumulateViaAdd + ReduceWithinTile::Skip
            // + post_reduce_op) is unavailable on Quasar (it hangs on the simulator). The math inside the window is the
            // kernel library's own: the accumulating BinaryFpu element's init() (add_init with acc_to_dest) and the
            // add_tiles it issues per step, then rinv_post_op, the chain elements RINV_IN_REDUCE runs inside the
            // reduce. Every ring here is in the one intermediate format.
#ifdef RMS_NORM_STAT_ROWS
            // Row-form statistic: the row's partials are ONE gathered tile in row form. One unpack, two MVMULs a face
            // (the tile's even and odd face-rows summed down its columns), the tail on the four SFPU vectors that hold
            // the 32 sums, rinv back to column form, one pack. Raw LLK: see the kernel's head.
            static_assert(GT == 1, "row partials: one gather tile a row");
            (void)half;
            (void)g_lo;
            (void)g_hi;
            rinv_pack.reserve_back(1);
            pack_init(rinv_dst);
            reconfig_data_format(dfb::gather, dfb::gather);
            pack_reconfig_data_format(rinv_dst);
            // Ahead of the partials' wait: the SFPU's set-up, the unpacker's (one operand, SrcA), the selector rows.
            MATH((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                0, 0, dfb::gather)));
            tile_regs_acquire();
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                fill_row_selectors,
                2 /*DEST tile: SQ_IN_DEST_SCALER_ROW*/,
                VectorMode::None)));
            // SrcB's data-valid for the pool's selector rows: on a 32-bit DEST the unary unpack's own MOP clears SrcB
            // and sets it (the LLK's datacopy feeds an ELWADD with it); on a 16-bit DEST nothing does.
            if constexpr (!DST_ACCUM_MODE) {
                UNPACK((ckernel::stat_rows_srcb_valid_()));
            }
            gather.wait_front(GT);
            UNPACK((llk_unpack_A<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
                dfb::gather, 0, 0)));
            MATH((ckernel::stat_rows_pool_<(get_arg(args::stat_rows_group) + 7) / 8>(dfb::gather)));
            MATH((SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_rinv_tail_rows,
                (APPROX, DST_ACCUM_MODE, !inv_width_in_scaler),  // rows 0-3 and 8-11: four vectors
                0,
                VectorMode::None,
                epsilon,
                inv_width)));
            MATH((ckernel::stat_rows_rinv_to_columns_()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, rinv_dst);
            tile_regs_release();
            rinv_pack.push_back(1);
            gather.pop_front(GT);
            return;
#else
            using gather_add = BinaryFpu<BinaryFpuOp::Add, g_lo, g_hi, Dst::D0, DestAccumulation::WholeShape>;
            rinv_pack.reserve_back(1);
            pack_init(rinv_dst);
            reconfig_data_format(dfb::gather, dfb::gather);
            pack_reconfig_data_format(rinv_dst);
            // Init ahead of waits: the statistic's SFPU set-up (rinv_post_op's init: SFPU config, ADDR_MOD_7,
            // the counters, rsqrt's program constants) on MATH before the adds, which wait for the partials; it
            // touches nothing the FPU add uses (ADDR_MOD_0..3, its MOP). The counters are reset again after the adds.
            MATH((SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (APPROX))));
            gather_add::init();
            tile_regs_acquire();
            // Init ahead of waits: the window's set-up (pack target and format, unpack formats, the add's
            // unpack and math init, DEST) is issued while the partials are still arriving; the wait (UNPACK's) goes
            // immediately before the first unpack of the gathered tiles.
            gather.wait_front(GT);
            for (uint32_t i = 0; i < half; ++i) {
                add_tiles(dfb::gather, dfb::gather, i, half + i, 0);
            }
            MATH((ckernel::_reset_counters_<ckernel::p_setrwc::SET_ABD_F>()));
            rinv_tail(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, rinv_dst);
            tile_regs_release();
            rinv_pack.push_back(1);
            gather.pop_front(GT);
            return;
#endif  // RMS_NORM_STAT_ROWS
#elif !defined(RMS_NORM_NO_ROW_SUMSQ)
            pack_init(dfb::row_sumsq);
            ckl::eltwise_chain(
                IterationShape::tiles(half),
                BinaryFpu<BinaryFpuOp::Add, g_lo, g_hi, Dst::D0, DestAccumulation::WholeShape>{gather, gather, 0u, half},
                PackTile<row_sumsq_out>{row_sumsq});
            gather.pop_front(GT);
#endif
        }
#ifndef RMS_NORM_NO_SCALER  // the forms below reduce against the scaler tile
        else if constexpr (!pairwise && rinv_in_reduce) {
            // rinv_in_reduce: the statistic in the reduce's post-op, packed straight to rinv_out (see below).
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, dfb::gather, RMS_NORM_SCALER_RING, rinv_dst>(
                gather, reduce_scaler, rinv_pack, ckl::ReduceInputBlockShape::row(GT),
                ckl::ReduceInputMemoryLayout::contiguous(), ckl::NoAccumulation{}, rinv_post_op);
            return;
        } else if constexpr (!pairwise) {
#ifndef RMS_NORM_NO_ROW_SUMSQ
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, dfb::gather, RMS_NORM_SCALER_RING, dfb::row_sumsq>(
                gather, reduce_scaler, row_sumsq, ckl::ReduceInputBlockShape::row(GT));
#endif
        } else {
            constexpr uint32_t half = GT / 2;
            constexpr auto g_lo = input(dfb::gather, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block);
            constexpr auto g_hi = input(dfb::gather, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block,
                                        DataFormatReconfig::Enabled, TileAddressing::Offset);
            constexpr auto total_out = output(
                RMS_NORM_SQ_TOTAL_RING,
                ReservePolicy::OneUpfront,
                PushPolicy::OneAtEnd,
                DataFormatReconfig::Enabled,
                TileAddressing::Direct,
                DestAccumulation::WholeShape);
            gather.wait_front(GT);
            pack_init(RMS_NORM_SQ_TOTAL_RING);
            ckl::eltwise_chain(
                IterationShape::tiles(half),
                BinaryFpu<BinaryFpuOp::Add, g_lo, g_hi, Dst::D0, DestAccumulation::WholeShape>{gather, gather, 0u, half},
                PackTile<total_out>{sq_total});
            gather.pop_front(GT);
            if constexpr (rinv_in_reduce) {
                ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, RMS_NORM_SQ_TOTAL_RING, RMS_NORM_SCALER_RING, rinv_dst>(
                    sq_total, reduce_scaler, rinv_pack, ckl::ReduceInputBlockShape::single(),
                    ckl::ReduceInputMemoryLayout::contiguous(), ckl::NoAccumulation{}, rinv_post_op);
                return;
            }
#ifndef RMS_NORM_NO_ROW_SUMSQ
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, RMS_NORM_SQ_TOTAL_RING, RMS_NORM_SCALER_RING, dfb::row_sumsq>(
                sq_total, reduce_scaler, row_sumsq, ckl::ReduceInputBlockShape::single());
#endif
        }
#endif  // RMS_NORM_NO_SCALER
#elif defined(RMS_NORM_ROWS_STAT_IN_DEST)
        return;  // square_accumulate_row's window packed rinv
#else
        if constexpr (rinv_in_reduce) {
            // rinv_in_reduce: the statistic is the reduce's post_reduce_op, on the sum in DEST, and the reduce packs
            // rinv itself: no row_sumsq round trip (pack, handshake, pack_init, unpack) and no second chain.
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, dfb::sq_acc, RMS_NORM_SCALER_RING, rinv_dst>(
                sq_acc, reduce_scaler, rinv_pack,
                sq_parts == 1 ? ckl::ReduceInputBlockShape::single() : ckl::ReduceInputBlockShape::row(sq_parts),
                ckl::ReduceInputMemoryLayout::contiguous(), ckl::NoAccumulation{}, rinv_post_op);
            return;
        }
#ifndef RMS_NORM_NO_ROW_SUMSQ
        if constexpr (sq_parts == 1) {
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, dfb::sq_acc, RMS_NORM_SCALER_RING, dfb::row_sumsq>(
                sq_acc, reduce_scaler, row_sumsq, ckl::ReduceInputBlockShape::single());
        } else {
            // A streamed row with a residual: its per-block partials, front tile by front tile (WaitAndPopPerTile,
            // so no indexed access across the threads' slices of sq_acc).
            // A streamed row with a residual, or a masked row (its last partial the masked last tile).
            ckl::reduce<ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW, dfb::sq_acc, RMS_NORM_SCALER_RING, dfb::row_sumsq>(
                sq_acc, reduce_scaler, row_sumsq, ckl::ReduceInputBlockShape::row(sq_parts));
        }
#endif
#endif
        rinv_row();
    };

    // The normalize stage's first pass -> xgamma (k tiles from column tile `base`): gamma_scale_block,
    // xg = x[block] * gamma[block], or (rinv_first) rinv_scale_block, xr = x[block] * rinv (rinv waited by the caller).
    auto gamma_scale_block = [&](uint32_t row, uint32_t base, uint32_t kb) RMS_NORM_BLOCK_OP {
#ifdef RMS_NORM_XGAMMA
        const auto block = IterationShape::grid(1, kb).block_size(dest_block);
        if constexpr (residual && streamed) {
            add_residual(row, base, kb);  // the second pass recomputes the block's sum
        }
        if constexpr (first_ahead) {
            // Set-up ahead of waits: what eltwise_chain emits for this two-element chain under InitReconfigOwner::Chain
            // (the pack target and format, the unpack formats, the broadcast multiply's unpack and math init), then the
            // wait of the operand the pass is first to read (UNPACK's), then the chain with InitReconfigOwner::Caller.
            const uint32_t xa = streamed ? 0u : row_base(row) + base;
            pack_init(dfb::xgamma);
            pack_reconfig_data_format(dfb::xgamma);
            if constexpr (rinv_first) {
                reconfig_data_format(x_ring, RMS_NORM_RINV_RING);
                first_rinv_mul::init();
                if (base == 0) {
                    rinv.wait_front(rinv_at + 1);  // this NEO's own rinv, packed by the row statistic
                }
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    block, first_rinv_mul{x_src, rinv, xa, rinv_at}, PackTile<block_out_nr(dfb::xgamma)>{xgamma});
            } else {
                reconfig_data_format(x_ring, dfb::gamma_tiles);
                first_gamma_mul::init();
                if (row == 0 && base == 0) {
                    gamma_tiles.wait_front(gamma_off + Wt);  // first needed here: the statistic shadows the gamma fetch
                }
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    block,
                    first_gamma_mul{x_src, gamma_tiles, xa, base + gamma_off},
                    PackTile<block_out_nr(dfb::xgamma)>{xgamma});
            }
            return;
        }
        pack_init(dfb::xgamma);
        if constexpr (rinv_first) {
            ckl::eltwise_chain(
                block,
                BinaryFpu<BinaryFpuOp::Mul, x_block, rinv_col>{
                    x_src, rinv, streamed ? 0u : row_base(row) + base, rinv_at},
                PackTile<block_out(dfb::xgamma)>{xgamma});
        } else if constexpr (streamed) {
            ckl::eltwise_chain(
                block,
                BinaryFpu<BinaryFpuOp::Mul, x_block, gamma_row>{x_src, gamma_tiles, 0u, base + gamma_off},
                PackTile<block_out(dfb::xgamma)>{xgamma});
        } else {
            ckl::eltwise_chain(
                block,
                BinaryFpu<BinaryFpuOp::Mul, x_block, gamma_row>{x_src, gamma_tiles, row_base(row) + base, base + gamma_off},
                PackTile<block_out(dfb::xgamma)>{xgamma});
        }
#else
        (void)row;
        (void)base;
        (void)kb;
#endif
    };

    // expand_beta (fused, a bias): beta's row 0 broadcast down every row of its Wt tiles -> beta_full, once per NEO
    // (waited whole and kept for the kernel: the DEST-reuse add reads it at the block's offset).
    auto expand_beta = [&]() RMS_NORM_BLOCK_OP {
#ifdef RMS_NORM_BETA_FULL
        if (!beta_waited) {
            beta_tiles.wait_front(Wt);
            pack_init(dfb::beta_full);
            ckl::eltwise_chain(
                IterationShape::tiles(Wt),
                ckl::UnaryBcast<
                    BroadcastDim::Row,
                    input(dfb::beta_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block)>{beta_tiles},
                PackTile<output(dfb::beta_full)>{beta_full});
            beta_full.wait_front(Wt);
            beta_waited = true;
        }
#endif
    };

    // normalize_row: per block of k tiles (the last may be shorter: same operation), x * gamma then * rinv.
    // `first_scaled`: the first block's x * gamma already ran (the combiner's, ahead of its statistic).
    auto normalize_row = [&](uint32_t row, bool first_scaled) RMS_NORM_BLOCK_OP {
        if constexpr (!sharded && !rinv_wait_in_pass) {
            rinv.wait_front(1);  // this NEO's own rinv, just packed (the fused stages, a streamed residual's one pass)
        }
        sqxg_align(Wt);  // RMS_NORM_SQ_IN_XGAMMA: the row's xgamma run in one stretch of the shared ring
        for (uint32_t base = 0; base < Wt; base += k) {
            const uint32_t kb = (Wt - base < k) ? Wt - base : k;  // a ragged last block: same operation
            const auto block = IterationShape::grid(1, kb).block_size(dest_block);

            if constexpr (rinv_full) {
                // fused rows path: x * gamma * rinv (+ beta) in one chain, straight to out_tiles.
                if constexpr (residual && streamed) {
                    add_residual(row, base, kb);  // the second pass recomputes the block's sum
                }
                expand_beta();
                const uint32_t xb = streamed ? 0u : row_base(row) + base;
                pack_init(dfb::out_tiles);
#if defined(RMS_NORM_BETA_FULL) && !defined(RMS_NORM_NO_GAMMA)
                ckl::eltwise_chain(
                    block,
                    BinaryFpu<BinaryFpuOp::Mul, x_block, gamma_row>{x_src, gamma_tiles, xb, base + gamma_off},
                    ckl::DestReuseBinary<BinaryFpuOp::Mul, rinv_tile, ckl::DestReuseType::DEST_TO_SRCA>{rinv},
                    ckl::DestReuseBinary<BinaryFpuOp::Add, beta_full_block, ckl::DestReuseType::DEST_TO_SRCA>{
                        beta_full, base},
                    PackTile<block_out(dfb::out_tiles)>{out_tiles});
#elif !defined(RMS_NORM_NO_GAMMA)
                ckl::eltwise_chain(
                    block,
                    BinaryFpu<BinaryFpuOp::Mul, x_block, gamma_row>{x_src, gamma_tiles, xb, base + gamma_off},
                    ckl::DestReuseBinary<BinaryFpuOp::Mul, rinv_tile, ckl::DestReuseType::DEST_TO_SRCA>{rinv},
                    PackTile<block_out(dfb::out_tiles)>{out_tiles});
#else
                (void)xb;
#endif
                if constexpr (x_early_release) {
                    if (base + kb == Wt) {
                        x_src.pop_front(Wt);
                    }
                }
                continue;
            }

            if (rinv_first && sharded && base == 0) {
                rinv.wait_front(rinv_at + 1);  // the first pass reads rinv: nothing ahead of the combine's round trip
            }
            if (!(first_scaled && base == 0)) {
                gamma_scale_block(row, base, kb);
            }
            if constexpr (x_early_release) {
                if (base + kb == Wt) {
                    x_src.pop_front(Wt);  // the row's last read of x: the reader may land the next row now
                }
            }
            if constexpr (early_pop) {
                if (row + 1 == rows && base + kb == Wt) {
                    // The core's last read of its shard and of gamma: released ahead of the rinv wait (early_pop).
                    x_tiles.pop_front(rows * Wt);
                    if constexpr (residual) {
                        res_tiles_wait_pop(rows * Wt, false);
                        x_src.pop_front(rows * Wt);
                    }
#ifndef RMS_NORM_NO_GAMMA
                    gamma_tiles.pop_front(gamma_off + Wt);  // merged (RMS_NORM_SCALER_IN_GAMMA): the scaler with it
#endif
                }
            }
            if constexpr (fused != 0) {
                expand_beta();  // combine regimes: inside the combine's round trip, before row 0's rinv wait
            }
            // Init ahead of waits: the * rinv pass's one-time set-up (pack target and format, unpack formats,
            // the column-broadcast multiply's unpack and math init) is issued before the row's rinv is waited for, so
            // on UNPACK (the one thread the wait stops) it runs inside the combine's round trip; the chain below then
            // runs with InitReconfigOwner::Caller. The set-up is exactly what eltwise_chain emits for this two-element
            // chain under InitReconfigOwner::Chain (chain.inl: emit_pre_element_transitions for the PackTile, then
            // for the BinaryFpu, then its init()).
            if constexpr (last_ahead) {
#ifdef RMS_NORM_XGAMMA
                constexpr auto last_b = rinv_first ? dfb::gamma_tiles : RMS_NORM_RINV_RING;
                constexpr auto last_bcast = rinv_first ? ckernel::BroadcastType::ROW : ckernel::BroadcastType::COL;
                (void)last_bcast;
                if (!(first_scaled && base == 0)) {
                    // The block's first multiply ran just before: its unpack and pack MOPs stand, and the set-up is
                    // the difference (the head of the file, step 2). The math init is the LLK's own, as
                    // BinaryFpu::init() issues it.
                    PACK((np::pack_retarget(norm_dst)));
                    pack_reconfig_data_format(norm_dst);
                    reconfig_data_format(dfb::xgamma, last_b);
                    UNPACK((np::unpack_retarget<last_bcast>(dfb::xgamma, last_b)));
                    MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, last_bcast, MATH_FIDELITY>(
                        dfb::xgamma, last_b, false)));
                } else {
                    pack_init(norm_dst);
                    pack_reconfig_data_format(norm_dst);
                    reconfig_data_format(dfb::xgamma, last_b);
                    if constexpr (rinv_first) {
                        last_gamma_mul::init();
                    } else {
#ifdef RMS_NORM_RINV_IN_XGAMMA
                        // BinaryFpu refuses two operands of one ring under two tile mappings: its init's two calls.
                        MATH((llk_math_eltwise_binary_init<
                            ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::COL, MATH_FIDELITY>(
                            dfb::xgamma, dfb::xgamma, false)));
                        UNPACK((llk_unpack_AB_init<ckernel::BroadcastType::COL>(dfb::xgamma, dfb::xgamma)));
#else
                        last_rinv_mul::init();
#endif
                    }
                }
#else
                pack_init(norm_dst);
                pack_reconfig_data_format(norm_dst);
                reconfig_data_format(x_ring, RMS_NORM_RINV_RING);
                last_rinv_mul::init();
#endif
            }
            // The wait of the operand the last multiply is first to read (UNPACK's), after its set-up.
            if constexpr (rinv_first) {
#ifndef RMS_NORM_NO_GAMMA
                if (first_ahead && row == 0 && base == 0) {
                    gamma_tiles.wait_front(gamma_off + Wt);  // rows path: first needed here
                }
#endif
            } else {
#ifdef RMS_NORM_RINV_IN_XGAMMA
                // The row's run so far (rinv, then the first multiply's blocks up to this one), waited for after the
                // pass's set-up: one cumulative wait, which is rinv's wait too.
                xgamma.wait_front(1 + base + kb);
#else
                if ((sharded || rinv_wait_in_pass) && base == 0) {
                    // combine regimes, stall shadow: the first x * gamma block ran inside the combine's round trip.
                    // rows path: x * gamma ran under the row statistic's tail.
                    rinv.wait_front(rinv_at + 1);
                }
#endif
            }

            // rinv_scale_block: x * gamma * rinv, or (no weight) x * rinv straight from the x ring -> out_tiles, or
            // (a bias) xnorm
#if defined(RMS_NORM_BETA_FULL) && defined(RMS_NORM_XGAMMA)
            // fused + beta (combine regimes): xg * rinv + beta, the add by DEST reuse -> out_tiles
            pack_init(dfb::out_tiles);
            ckl::eltwise_chain(
                block,
                BinaryFpu<BinaryFpuOp::Mul, xg_block, rinv_col>{xgamma, rinv, 0u, rinv_at},
                ckl::DestReuseBinary<BinaryFpuOp::Add, beta_full_block, ckl::DestReuseType::DEST_TO_SRCA>{
                    beta_full, base},
                PackTile<block_out(dfb::out_tiles)>{out_tiles});
#elif defined(RMS_NORM_BETA_FULL) && defined(RMS_NORM_NO_GAMMA)
            // fused, no weight: x * rinv + beta, the add by DEST reuse -> out_tiles
            if constexpr (residual && streamed) {
                add_residual(row, base, kb);  // the second pass recomputes the block's sum
            }
            pack_init(dfb::out_tiles);
            ckl::eltwise_chain(
                block,
                BinaryFpu<BinaryFpuOp::Mul, x_block, rinv_col>{
                    x_src, rinv, streamed ? 0u : row_base(row) + base, rinv_at},
                ckl::DestReuseBinary<BinaryFpuOp::Add, beta_full_block, ckl::DestReuseType::DEST_TO_SRCA>{
                    beta_full, base},
                PackTile<block_out(dfb::out_tiles)>{out_tiles});
#elif defined(RMS_NORM_RINV_IN_XGAMMA)
            // The rows path's merged ring: the block sits at offset 1 + base of the row's run of xgamma (rinv is entry
            // 0). The set-up was issued above, before the wait (this stage is always `last_ahead` here: the rows path,
            // a weight, not fused).
            static_assert(last_ahead && !sharded, "rinv in xgamma: the rows path's three-pass stage");
            if constexpr (rinv_first) {
                // gamma_scale_block: xr * gamma (gamma row-broadcast)
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    block,
                    last_gamma_mul{xgamma, gamma_tiles, 1 + base, base + gamma_off},
                    PackTile<block_out_nr(norm_dst)>{norm_pack});
            } else {
                // xg * rinv in the kernel's own DEST windows (see the head of the file): what the chain runs per
                // window, in its order, with both operands entries of one ring.
                for (uint32_t w = 0; w < kb;) {
                    const uint32_t n = (w + dest_block <= kb) ? dest_block : kb - w;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < n; ++j) {
                        mul_tiles_bcast<ckernel::BroadcastType::COL>(dfb::xgamma, dfb::xgamma, 1 + base + w + j, 0u, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    norm_pack.reserve_back(n);
                    for (uint32_t j = 0; j < n; ++j) {
                        pack_tile(j, norm_dst);
                    }
                    norm_pack.push_back(n);
                    tile_regs_release();
                    w += n;
                }
            }
#elif defined(RMS_NORM_XGAMMA)
            if constexpr (last_ahead) {  // the set-up was issued above, before the wait
                if constexpr (rinv_first) {
                    // gamma_scale_block: xr * gamma (gamma row-broadcast)
                    ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                        block,
                        last_gamma_mul{xgamma, gamma_tiles, 0u, base + gamma_off},
                        PackTile<block_out_nr(norm_dst)>{norm_pack});
                } else {
                    ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                        block, last_rinv_mul{xgamma, rinv, 0u, rinv_at}, PackTile<block_out_nr(norm_dst)>{norm_pack});
                }
            } else {
                pack_init(norm_dst);
                if constexpr (rinv_first) {
                    // gamma_scale_block: xr * gamma (gamma row-broadcast)
                    ckl::eltwise_chain(
                        block,
                        BinaryFpu<BinaryFpuOp::Mul, xg_block, gamma_row>{xgamma, gamma_tiles, 0u, base + gamma_off},
                        PackTile<block_out(norm_dst)>{norm_pack});
                } else {
                    ckl::eltwise_chain(
                        block,
                        BinaryFpu<BinaryFpuOp::Mul, xg_block, rinv_col>{xgamma, rinv, 0u, rinv_at},
                        PackTile<block_out(norm_dst)>{norm_pack});
                }
            }
#else
            if constexpr (residual && streamed) {
                add_residual(row, base, kb);  // the second pass recomputes the block's sum
            }
            if constexpr (last_ahead) {  // the set-up was issued above, before the rinv wait
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    block,
                    last_rinv_mul{x_src, rinv, streamed ? 0u : row_base(row) + base, rinv_at},
                    PackTile<block_out_nr(norm_dst)>{norm_pack});
            } else {
                pack_init(norm_dst);
                ckl::eltwise_chain(
                    block,
                    BinaryFpu<BinaryFpuOp::Mul, x_block, rinv_col>{
                        x_src, rinv, streamed ? 0u : row_base(row) + base, rinv_at},
                    PackTile<block_out(norm_dst)>{norm_pack});
            }
#endif
#ifdef RMS_NORM_XNORM
            // add_beta: out = xn + beta (beta row-broadcast) -> out_tiles
            {
                // Set-up ahead of beta's wait, as the difference from the multiply that ran just before it (the same
                // broadcast-unpack and pack MOPs: the head of the file, step 2); the add's math init is the LLK's own,
                // as BinaryFpu<Add>::init() issues it.
                using beta_add = BinaryFpu<BinaryFpuOp::Add, xn_block_nr, beta_row_nr>;
                PACK((np::pack_retarget(dfb::out_tiles)));
                pack_reconfig_data_format(dfb::out_tiles);
                reconfig_data_format(dfb::xnorm, dfb::beta_tiles);
                UNPACK((np::unpack_retarget<ckernel::BroadcastType::ROW>(dfb::xnorm, dfb::beta_tiles)));
                MATH((llk_math_eltwise_binary_init<
                      ckernel::EltwiseBinaryType::ELWADD, ckernel::BroadcastType::ROW, MathFidelity::LoFi>(
                    dfb::xnorm, dfb::beta_tiles, false)));
                if (!beta_waited) {
                    beta_tiles.wait_front(Wt);  // first needed here: the weight reader lands it after gamma
                    beta_waited = true;
                }
                ckl::eltwise_chain<ckl::InitReconfigOwner::Caller>(
                    block,
                    beta_add{xnorm, beta_tiles, 0u, base},
                    PackTile<block_out_nr(dfb::out_tiles)>{out_tiles});
            }
#endif
        }
        sqxg_advance(Wt);
#ifdef RMS_NORM_RINV_IN_XGAMMA
        xgamma.pop_front(1 + Wt);     // the row's run: rinv and its Wt first-multiply tiles
#else
        rinv.pop_front(rinv_at + 1);  // the combine regimes, not the combiner: the slot whole (its GT unread entries)
#endif
    };

    if constexpr (sharded) {
        x_tiles.wait_front(rows * Wt);  // the whole shard, credited at once by the reader
        if constexpr (residual) {
            res_tiles_wait_pop(rows * Wt, true);
        }
#ifndef RMS_NORM_NO_GAMMA
        if constexpr (!gamma_wait_late) {
            gamma_tiles.wait_front(gamma_off + Wt);
        }
#endif
        const uint32_t ahead = rows < D ? rows : D;
        for (uint32_t row = 0; row < ahead; ++row) {
            square_accumulate_row(row);
        }
#ifndef RMS_NORM_NO_GAMMA
        if constexpr (gamma_wait_late) {
            // First needed by row 0's x * gamma: the first partials go out to the combine while the weight
            // reader's gamma fetch is still in flight. The combiner's statistic does not read gamma either: there
            // the wait follows row 0's statistic (below), so the gathered partials never queue behind the fetch.
            if (!is_combiner || combiner_xgamma_first) {
                gamma_tiles.wait_front(gamma_off + Wt);
            }
        }
#else
        (void)gamma_wait_late;
#endif
        for (uint32_t row = 0; row < rows; ++row) {
            if (is_combiner) {
                if constexpr (combiner_xgamma_first) {
                    // The combiner's own stall shadow: its first x * gamma block runs while the partials gather.
                    gamma_scale_block(row, 0, Wt < k ? Wt : k);
                }
                statistic_row();
#ifndef RMS_NORM_NO_GAMMA
                if (gamma_wait_late && !combiner_xgamma_first && row == 0) {
                    gamma_tiles.wait_front(gamma_off + Wt);  // first needed by the combiner's own x * gamma
                }
#endif
            }
            normalize_row(row, is_combiner && combiner_xgamma_first);
            if (row + D < rows) {
                square_accumulate_row(row + D);
            }
        }
        if constexpr (!early_pop) {
            x_tiles.pop_front(rows * Wt);
            if constexpr (residual) {
                res_tiles_wait_pop(rows * Wt, false);
                x_src.pop_front(rows * Wt);
            }
        }
#if !defined(RMS_NORM_SCALER_IN_GAMMA) && !defined(RMS_NORM_ROWS_STAT_IN_DEST) && !defined(RMS_NORM_NO_SCALER)
        if (is_combiner || partial_reduced) {
            // made (and unpacked) on the combiner only, or on every core (partial_reduced); masked, with the mask
            reduce_scaler.pop_front(scaler_tiles);
        }
#endif
    } else {
        (void)GT;
        (void)D;
        (void)pairwise;
        (void)is_combiner;
        for (uint32_t row = 0; row < rows; ++row) {
            square_accumulate_row(row);
            statistic_row();
#ifndef RMS_NORM_NO_GAMMA
            if (row == 0 && !first_ahead) {
                gamma_tiles.wait_front(gamma_off + Wt);  // the fused rows stage: first needed here
            }
#endif
            normalize_row(row, false);  // first_ahead: gamma is waited by the pass that is first to read it
            if constexpr (!streamed && !x_early_release) {
                x_src.pop_front(Wt);
            }
        }
#if !defined(RMS_NORM_SCALER_IN_GAMMA) && !defined(RMS_NORM_ROWS_STAT_IN_DEST) && !defined(RMS_NORM_NO_SCALER)
        reduce_scaler.pop_front(scaler_tiles);
#endif
    }

    // Kernel-lifetime rings must be empty when the kernel exits.
#ifndef RMS_NORM_NO_GAMMA
    if constexpr (!early_pop) {  // early_pop: released after the last x * gamma
        gamma_tiles.pop_front(gamma_off + Wt);  // merged (RMS_NORM_SCALER_IN_GAMMA): the scaler (and mask) with it
    }
#endif
#ifdef RMS_NORM_BETA
    beta_tiles.pop_front(Wt);  // every NEO runs at least one row (padded rounds), so it was waited
#endif
#ifdef RMS_NORM_BETA_FULL
    beta_full.pop_front(Wt);
#endif
    (void)has_beta;
#endif  // RMS_NORM_SELF_RINGS
}
