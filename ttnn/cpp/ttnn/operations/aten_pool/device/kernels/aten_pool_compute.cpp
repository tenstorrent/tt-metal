// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_pool compute (unpack / math / pack TRISCs), regime `separable_gather`; variants MAX_BF16, MAX_BF16_IDX,
// MAX_F32[_IDX], MAX_I32[_IDX], AVG_BF16, AVG_F32 (op_design.md, Compile-time variants).
//
// Per block (op_design.md, Block schedule):
//   P1  transpose_rows_step   : cb_in_tiles -> cb_cols_rm      transpose_tile + pack_untilize_dest. Row r of an RM
//                               tile-row = input column 32*wt + r; its length = the footprint's input rows.
//   P2  pool_w_step           : W taps gathered from cb_cols_rm by the unpacker's strided tilize (row pitch sW),
//                               folded in DEST, Tilize-mode pack -> cb_wpool_tiles
//                               (tile (ht, jt): rows = output columns j, columns = input rows h).
//   P2b transpose_wpool_block : cb_wpool_tiles -> cb_wpool_rm   transpose_tile + pack_untilize_dest. Row r = input
//                               row 32*ht + r; its length = the block's output columns.
//   P3  pool_h_block          : H taps gathered from cb_wpool_rm (row pitch sH), folded, Tilize-mode pack
//                               -> cb_out_tiles.
// W is pooled before H, so ties resolve in torch's row-major window order (op_design.md, Separable form).
//
// Streaming (Refinement 3): the reader delivers the footprint in read batches of in_rows_per_batch input tile rows.
// P1 and P2 of an input tile row need only that row (P2's W taps never leave it), so when a batch is less than the
// plane's footprint each batch is a step: P1 writes the batch's column block of every cb_cols_rm tile-row, P2 folds
// the batch's W-pooled tiles, while the next batch is on the wire (the reader keeps one batch on the wire, so the first
// lands about half-way through the read). P2b and P3 run once per block (they need every input tile row of a window;
// alias group A stays legal since P2b follows the block's last P2), each waiting per row on its input. A one-batch
// plane is the whole-block schedule.
// - P1 writes at an explicit tile-row address (pack_untilize_dest_at: raw llk_pack_untilize_impl with the arguments
//   llk_pack_untilize derives from the CB write pointer). pack_untilize_dest writes only at the CB write pointer, but a
//   later step writes column block k of every tile-row after the earlier steps' pushes moved that pointer. The pushes
//   are a progress count (in_rows_per_batch pages per tile-row written), so P2 waits only for the tile-rows each
//   output tile column reads, and the block still pushes exactly its fifo size.
//
// Raw LLK / compute-API calls instead of kernel_lib helpers (op_design.md, "Helpers considered and rejected"):
// - Tap gather (P2, P3): llk_unpack_tilize + llk_math_eltwise_unary_datacopy<A2D> after tilize_init. The tilize
//   helper (tilize_helpers.hpp) ties the row pitch to the tile count and always starts at the CB front; a tap needs
//   pitch s * row_tiles, an arbitrary start row (k > s, dilation), and its tile left in DEST for the fold, not
//   packed. The compute-API tilize_block cannot start at an arbitrary row either and packs every tile.
// - P2/P3 pack: pack_tile after tilize_init's PackMode::Tilize packer init. The chain's PackTile packs with the
//   default MOP; on Blackhole only the Tilize-mode packer restores face order after a tilize unpack.
// - P1/P2b: transpose_tile + pack_untilize_dest (the untilize helper has no transpose stage; using it would add a
//   separate transpose pass: one more pack and unpack of every footprint tile). P1 packs through pack_untilize_dest_at
//   (above, Streaming).
// - Fold: MAX_BF16 uses the kernel_lib chain element BinaryMax (init() / exec_impl()). Every other variant uses the
//   torch-rule compare-select below (raw SFPI): no helper carries an index, orders NaN / -0 as torch does, or
//   compares int32 as integers (op_design.md, "Helpers considered and rejected": BinaryMax's SFPSWAP drops -NaN and
//   ranks -0 below +0; max_reduce_with_indices is a column reduce with tree-order ties).
//   float32 values (MAX_F32[_IDX]) and int32 values with indices (MAX_I32_IDX) fold in raw SFPU instructions
//   (perf_experiments/f32_fold), not SFPI: the float32 rule is a NaN key per candidate (a NaN of tap t becomes the
//   positive NaN kNanKeyP2 / P3 + t, increasing in torch's order, so SFPGT's strict sign-magnitude > alone ranks NaN
//   above every value and the last NaN first) plus the +-0 tie in two instructions (SFPOR, SFPLZ with the sign masked
//   and CC on a non-zero magnitude). SFPI cannot emit that SFPLZ form, and compiles SMag != 0 to a full 32-bit
//   SFPSETCC, which is wrong on -0. 11 SFPU instructions per tap instead of 13; P3 and the values-only passes replay
//   one row from the replay buffer (entries 0..15, the SFPU half), so the RISC's issue does not bound the loop.
//   int32: an in-place, CC-free order key (r ^ ((r >> 31) & 0x7FFFFFFF), an involution) held across a chunk's taps.
//   float32 values only gathers a chunk of taps (DEST's four 32-bit slots) per raw pass, as the indexed P2 does.
//   Stem float32 + indices 30.3 -> 28.9 us, values only 25.8 -> 23.9, int32 + indices 30.1 -> 28.3 (Blackhole p150b).
//   bfloat16 values (srca_values: MAX_BF16_IDX, packed or not) reach DEST through srcA, which delivers -0 / subnormals
//   as +0 and NaN as +-inf (probed on device), so their fold is the strict > alone: SFPGT + two predicated moves +
//   SFPENCC per tap (perf_experiments/packed_key_fold: stem 147 idx 37.7 -> 31.7 us, P2 15.3 -> 9.8 us). An
//   order-preserving packed key (value + sign-oriented index, folded by SFPSWAP max) was measured and is not faster:
//   building a key costs 3 SFPU instructions per P2 tap (SFPCAST, SFPIADD, SFPCAST), more than the strict > saves.
//
// Edges (Refinement 1; every piece compiled in only when its CT arg is non-zero, so an aligned plane with inside
// windows compiles the Phase 0 code path):
// - P1 / P2b: in the tensor's last input tile column (P1) / row (P2b), the transposed tile's rows past W / H (x's tile
//   padding, +inf in the golden tests) become the max identity, so the padding never enters a window.
// - Identity tile-rows: when a valid window reaches outside the input (padding, ceil_mode overhang, dilation), the
//   RM buffers' non-data tile-rows (pre, ragged filler, post) are packed from identity-filled DEST tiles, and padding /
//   overhang / dilation taps read them through the unchanged tap offsets.
// - P3: rows >= OH%32 and columns >= OW%32 of the edge output tiles become 0 (the output's tile padding).
// All three are selections (a predicated SFPU store of the constant), never a multiplied mask (inf * 0 = NaN).
//
// Raw SFPI instead of the Where helper with writer-generated mask tiles (op_design.md R2 plan, cb_edge_masks):
// - P3 runs with the unpacker in strided-tilize mode; its row pitch is the gather pitch of cb_wpool_rm, so a 32x32 mask
//   tile cannot be unpacked beside the taps without reprogramming the tilize unpacker per edge tile.
// - The selection needs only the element's position, which the SFPU has per lane (vConstTileId; the lane layout used
//   by tt-llk's ckernel_sfpu_sinkhorn / block_max8: row in the 4-row band = id >> 4, column = (id & 0xE) + parity).
//   So no constant tile, no extra CB, no unpack per edge tile and no writer-side tile fill are needed.
//
// The 32-bit datapath (Refinement 2: return_indices, float32, int32; every piece compiled in only when the variant
// asks, so MAX_BF16 compiles the Refinement 1 code path):
// - DEST is 32-bit. Every 32-bit CB is Int32-labelled, so the unpacker (unpack-to-dest: tilize gathers and
//   transpose_tile's transpose_dest path) and the packer move its bits raw; the SFPU loads and stores in INT32 mode.
// - Fold (one routine, three key modes): the candidate replaces the state iff it is greater, or a NaN.
//   * float (float32, and bfloat16 widened in DEST): SFPGT is the sign-magnitude order of the raw bits, which is IEEE
//     order except that -0 < +0 and the NaNs sit outside +-inf. So a candidate NaN enters as its tap's NaN key (a
//     positive NaN above +inf, increasing in tap order: it beats every value and every earlier NaN, and no non-NaN
//     beats it); +0 does not beat a -0 state (torch: ties); subnormals are compared as they are, never flushed.
//   * int32: SFPGT of the keys a ^ (a < 0 ? 0x7FFFFFFF : 0), which map two's-complement order onto sign-magnitude
//     order (an SFPIADD compare overflows on |a - b| >= 2^31).
// - Index: carried beside each value (DEST D1). P2 forms the candidate index of tap b from the lane position:
//   (32*HT + c)*W + (32*JT + r)*sW - pL + b*dW (r, c the tile row / column); P2b transposes the index tiles with the
//   values; P3 gathers index taps with the same row offsets as the value taps.
// - START fix-up (P3, last): an output whose value is the identity (-inf; INT_MIN for int32) was never replaced in
//   torch's fold, so its index is torch's start index ih0*W + iw0 (the window start moved past the padding by whole
//   dilation steps). That also covers windows with no input element.
// - Instead of the design's writer-generated BASE_W / START constant tiles (cb_index_base), the SFPU computes the
//   positions from vConstTileId, as the edge selections do: a constant tile cannot be unpacked beside strided-tilize
//   gathers without reprogramming the unpacker.

//
// Depth fold (Refinement 4, regime depth_fold, nd = 3; compiled in only when depth_fold, so a 2-D pool compiles the
// Refinement 3 code path): a block is one output plane (n, c, od). Its sections, the depth taps of od's window inside x
// (b.n_planes of them, in depth order), run P1 / P2 / P2b exactly as a 2-D multi-plane block's planes do; P3 folds the
// H taps of every section into one output tile, section after section (W, then H, then D: torch's (d, h, w) order, so
// ties keep the earliest plane and the last NaN wins). A depth tap outside x is absent (no section). The index is flat
// in D*H*W: P2's tap offset and the START fix-up add the section's / window's depth times H*W. An output plane with no
// depth tap inside x (dilation) is the identity, which the START fix-up then indexes.
//
// Average (Refinement 5, variants AVG_BF16 / AVG_F32; compiled in only when avg_mode, so every max variant compiles
// the Refinement 4 code path): the max's schedule with a sum fold.
// - Datapath: Refinement 2's 32-bit one. DEST is 32-bit; cb_wpool_* hold float32 partial sums as Int32-labelled raw
//   bits (AVG_F32: every 32-bit CB; AVG_BF16: x, cb_cols_rm and the output stay bfloat16, gathered exactly through srcA
//   into 32-bit DEST, the passes switching formats as MAX_BF16_IDX's do). No float32 value or partial sum passes
//   through the FPU's 19-bit source registers.
// - The identity is +0.0: padding, ceil_mode overhang and x's tile padding (rows / columns past H / W) enter the sum
//   as 0 by the same selections the max uses for -inf.
// - Fold: each tap is added on the SFPU in float32. The last tap's add is fused with the factor of its tile rows:
//   P2 multiplies the W sums of output column j by 1 / Dw(j), P3 the H (and depth) sums of output row i by
//   1 / (Dh(i) Dd(od)), or by 1 / divisor_override (P3 only). The divisor is separable, so each pass scales the axis it
//   pools; a power-of-two divisor stays exact (torch's value exactly where every float32 order is exact). Dh / Dw / Dd
//   follow torch (count_include_pad: the window clipped to [-p, n + p), never the ceil overhang; else to [0, n)).
// - Reciprocals: recip_bits (aten_pool_common.hpp), float32's correctly rounded 1 / D by integer long division: a
//   constant expression for a window of all k taps, computed on the RISC for an edge window (only tiles holding one
//   take the per-row path).
// - AVG_BF16 is rounded to bfloat16 once, to nearest even, in the same SFPU pass (b + 0x7FFF + bit 16, the low half
//   cleared: the SFPU typecast's fp32 -> fp16b rule), so the packer's conversion is exact.
// Raw SFPI instead of the kernel_lib AddBinary / MulBinary / Typecast<Float32, Float16_b> chain elements (the design's
// API mapping):
// - DEST holds raw float32 bits of Int32-labelled CBs (the 32-bit datapath above). Those helpers load DEST in the
//   default SFPU mode, which follows the configured source format (Int32 here), not float32; the fold reads and writes
//   with INT32-mode loads / stores and reinterprets, as the 32-bit max fold does.
// - MulBinary needs the reciprocal as a tile in DEST, i.e. an unpack beside the strided-tilize gathers (the
//   limitation Refinements 1-2 recorded for mask and index tiles), so cb_recip is not allocated: the factor comes from
//   the tile row's output index, per lane, as the edge selections do.
// - One SFPU pass per last tap (add, scale, round) instead of three helper passes over DEST.

//
// Refinement 6 (perf, Inception's branch average pool):
// - Avg folds gather their taps into DEST slots avg_taps_per_pass at a time and sum each chunk in one SFPU pass
//   (gather_sum), in tap order: a 32-bit tap's unpack-to-dest waits for the SFPU to go idle, so a per-tap fold
//   serialized every unpack behind an SFPU pass. The passes run on interleaved sfpi row pairs, and only on the rows
//   that hold outputs in the tensor's last output tile along the pooled axis (aten_pool_sfpu_rows).
// - identity_rows_once: cb_cols_rm / cb_wpool_rm have their own bytes, and P1 / P2b pack a section's identity tile-rows
//   only in the core's first block that has it (identity_sections); later blocks push those pages unwritten.
// - A core's blocks are units unit_start + i * unit_stride (the host interleaves units across cores).
//
// Adaptive pools (Refinement 7; adaptive_avg on the AVG_* variants, adaptive_max on the MAX_* ones):
// - An axis whose bins [floor(i n / o), ceil((i + 1) n / o)) are clipped uniform windows arrives as that (k, s, p = 0)
//   and runs the schedule above unchanged (the global pool: k = n).
// - A ragged axis (regime ragged_restride) arrives as k = its largest bin, s = 1: its gather pass reads the writer's
//   re-strided copy of its RM buffer (cb_cols_rs for W, cb_wpool_rs / cb_wpool_idx_rs for H; one handshake per buffer
//   per block), where an output tile holding m outputs owns 32 k rows and tap b of its output q is row b m + q, so
//   each tap is one pitch-1 gather and taps m rows apart; a short bin's last taps are identity rows. Ragged W: P1 still
//   streams per read batch, and P2 runs once per block after P1's last step (the copy needs all of P1's rows).
// - Indices: a ragged W fold carries the tap number, and ragged_w_index adds h W + bin start after the last tap; a
//   ragged H fold gathers P2's indices from the copy. No START fix-up: every bin starts inside x, so an output no tap
//   replaced keeps its first tap's index, torch's start index.
// - Averages divide by the bin sizes (AvgAxis<..., ragged>: per-row factors on every tile of a ragged axis).
// - A ragged depth axis: a block's sections are its output depth's bin (decode_block).
//
// Global window (Refinement 8, regime global_window; compiled in only when global_window, and then nothing above runs):
// an average whose every window is the whole 2-D plane (H, W <= 16). Per block (a packed tile of plane slots) one
// eltwise_chain: CopyTile (the tile to DEST) -> AveragePlaneSlots (raw SFPI, aten_pool_sfpu::global_avg_sum) ->
// PackTile (the values tile). The chain owns the CB lifecycle, the DEST window and the copy / pack inits and format
// reconfigs. Raw SFPI for the per-slot sum, since no kernel_lib element reduces within a tile's lanes, and the reduce
// helper's FPU path would multiply x's +inf column padding by a 0 scaler (NaN); masking needs a selection.

#include <cstdint>
#include <limits>
#include <type_traits>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/pack.h"
#include "api/compute/transpose.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/fill.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // permanent per-stage zones (free without the profiler)
#ifdef ATEN_POOL_SKIP_COMPUTE  // perf ablation: global_window's chain keeps only its CB lifecycle and DEST handshakes
#define CKL_ELTWISE_CHAIN_SKIP_COMPUTE 1
#endif
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/minmax.hpp"
#include "aten_pool_common.hpp"

using namespace aten_pool;
using compute_kernel_lib::Dst;

namespace {
// Avg's SFPU row scope (Refinement 6, lamp L8): sfpi rows of a tile holding `valid_outputs` outputs along the pooled
// axis (0: a whole tile). See aten_pool_sfpu::avg_sum.
constexpr uint32_t aten_pool_sfpu_rows(uint32_t valid_outputs) {
    return valid_outputs == 0 ? 32 : 2 * ((valid_outputs + 1) / 2);
}
// The fold identity's raw bits in 32-bit DEST: the max's -inf for float values, INT_MIN for int32; the sum's +0.0 (avg:
// absent taps and x's tile padding count as nothing).
constexpr uint32_t kIdentityBits = avg_mode ? 0u : (int_values ? 0x80000000u : 0xFF800000u);
// A NaN enters the fold state as this NaN: the largest one but 0x7FFFFFFF, so no non-NaN candidate beats it.
// packed_index (Refinement 9): 0x7FFF0000, whose low half carries the index.
constexpr int32_t kNanState = packed_index ? 0x7FFF0000 : 0x7FFFFFFE;
constexpr int32_t kInfBits = 0x7F800000;
// bfloat16 values (MAX_BF16_IDX, packed or not): every value a fold sees reached DEST through srcA (P1's transpose,
// P2's gather datacopy), which delivers -0 and subnormals as +0 and NaN as the infinity of its sign (probed on device:
// perf_experiments/packed_key_fold/test_datapath_probe.py, 3844 / 3844 DEST words; Refinement 9's bf16 NaN finding).
// P3's taps are P2's states, so they are canonical too. The torch rule's NaN branch and its +-0 tie check are then
// dead code: SFPGT's sign-magnitude order on canonical bits is IEEE order with ties equal, so the fold is a strict >
// with a predicated move (5 SFPU instructions per tap instead of 13). float32 and int32 keep the full rule.
constexpr bool srca_values = !value_32bit;
// float32 values (MAX_F32[_IDX], perf_experiments/f32_fold): the NaN-key fold (aten_pool_sfpu::nan_key / raw_gt_tie0),
// in raw SFPU instructions for the row loops (raw_fold).
constexpr bool nk_fold = value_32bit && !int_values && !avg_mode;
constexpr bool raw_fold = nk_fold;
// The NaN keys (nk_fold). A NaN candidate of tap t enters the fold as the NaN bit pattern kNanKeyP2 + t (P2: t = its
// W tap) or kNanKeyP3 + n (P3: n = its (depth section, H) tap number): positive NaNs above +inf, strictly increasing in
// torch's tap order, so the strict sign-magnitude > alone makes a NaN beat every non-NaN state and every earlier NaN
// (the last NaN wins), and no non-NaN beats a NaN state. Every P2 key is below every P3 key, so P3's tap 0 (a P2 state)
// needs no re-key. The value of a NaN output is the key: a NaN, as torch's is (its payload is free).
constexpr int32_t kNanKeyP2 = 0x7F800001;
constexpr int32_t kNanKeyP3 = 0x7FC00000;
// int32 values with indices (MAX_I32_IDX): the order-key fold in raw SFPU instructions (aten_pool_sfpu::raw_int_key).
constexpr bool raw_int = int_values && !avg_mode && with_indices;
// float32 values only (MAX_F32): taps gathered a chunk at a time (up to DEST's four 32-bit slots), one raw NaN-key fold
// pass per chunk with the state in registers, over the row scope (gather_fold_values).
constexpr bool batched_values = nk_fold && !with_indices;
}  // namespace

#ifdef TRISC_MATH
namespace aten_pool_sfpu {

// Called through _llk_math_eltwise_unary_sfpu_params_ with VectorMode::None: sfpi index i = 0..31 addresses the whole
// tile, 4 DEST rows (lane row = vConstTileId >> 4) x 8 columns of one parity (i & 1) each; tile t of the call is at
// dst_reg[32 t + i].

// Face (standard) tile order, the order transpose_tile leaves in DEST (P1, P2b): index i covers tile rows
// (i / 16) * 16 + ((2 i) % 16 & ~3) + 0..3. Rows >= first_row get `value`; first_row = 0 fills the whole tile.
template <uint32_t first_row, bool neg_inf>
inline void select_rows_face_order() {
    const sfpi::vFloat value = neg_inf ? -std::numeric_limits<float>::infinity() : 0.0f;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t row0 = (i / 16) * 16 + (((2 * i) % 16) & ~3u);
        if (row0 >= first_row) {
            sfpi::dst_reg[i] = value;
        } else if (row0 + 4 > first_row) {
            v_if(sfpi::vConstTileId >= static_cast<int32_t>(16 * (first_row - row0))) { sfpi::dst_reg[i] = value; }
            v_endif;
        }
    }
}

// The same selection in 32-bit DEST: the identity's raw bits, INT32 store (no format conversion).
template <uint32_t first_row>
inline void select_rows_face_order_raw() {
    const sfpi::vInt value = static_cast<int32_t>(kIdentityBits);
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t row0 = (i / 16) * 16 + (((2 * i) % 16) & ~3u);
        if (row0 >= first_row) {
            sfpi::dst_reg[i] = value;
        } else if (row0 + 4 > first_row) {
            v_if(sfpi::vConstTileId >= static_cast<int32_t>(16 * (first_row - row0))) { sfpi::dst_reg[i] = value; }
            v_endif;
        }
    }
}

// Tilize row order, the order a tilize-unpacked tap tile has in DEST (P3): tile row q sits in DEST rows 2q (columns
// 0-15) and 2q+1 (columns 16-31). Index i covers tile rows 2 (i / 2) + (id >> 5), columns (id & 0x1E) + (i & 1).
// Rows >= valid_rows (when zero_rows) and columns >= valid_cols (when zero_cols) get 0.
template <bool zero_rows, bool zero_cols, uint32_t valid_rows, uint32_t valid_cols>
inline void zero_padding_tilize_order() {
    const sfpi::vUInt col_even = sfpi::vConstTileId & sfpi::vUInt(0x1E);  // the column, less the parity
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t q0 = 2 * (i / 2);
        const uint32_t parity = i & 1;
        if (zero_rows && q0 >= valid_rows) {
            sfpi::dst_reg[i] = 0.0f;
            continue;
        }
        if (zero_rows && q0 + 1 == valid_rows) {
            v_if(sfpi::vConstTileId >= 32) { sfpi::dst_reg[i] = 0.0f; }  // lanes of tile row q0 + 1
            v_endif;
        }
        if constexpr (zero_cols) {
            if (parity >= valid_cols) {
                sfpi::dst_reg[i] = 0.0f;
            } else {
                v_if(col_even >= valid_cols - parity) { sfpi::dst_reg[i] = 0.0f; }
                v_endif;
            }
        }
    }
}

// The same zeroing in 32-bit DEST (INT32 stores of 0) on `num_tiles` consecutive tiles: the values (and indices).
template <bool zero_rows, bool zero_cols, uint32_t valid_rows, uint32_t valid_cols, uint32_t num_tiles>
inline void zero_padding_tilize_order_raw() {
    const sfpi::vUInt col_even = sfpi::vConstTileId & sfpi::vUInt(0x1E);
    const sfpi::vInt zero = 0;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t q0 = 2 * (i / 2);
        const uint32_t parity = i & 1;
        if (zero_rows && q0 >= valid_rows) {
            for (uint32_t t = 0; t < num_tiles; ++t) {
                sfpi::dst_reg[32 * t + i] = zero;
            }
            continue;
        }
        if (zero_rows && q0 + 1 == valid_rows) {
            v_if(sfpi::vConstTileId >= 32) {
                for (uint32_t t = 0; t < num_tiles; ++t) {
                    sfpi::dst_reg[32 * t + i] = zero;
                }
            }
            v_endif;
        }
        if constexpr (zero_cols) {
            if (parity >= valid_cols) {
                for (uint32_t t = 0; t < num_tiles; ++t) {
                    sfpi::dst_reg[32 * t + i] = zero;
                }
            } else {
                v_if(col_even >= valid_cols - parity) {
                    for (uint32_t t = 0; t < num_tiles; ++t) {
                        sfpi::dst_reg[32 * t + i] = zero;
                    }
                }
                v_endif;
            }
        }
    }
}

// x * K for a compile-time K, by shifts and adds (the SFPU has no integer multiply).
template <uint32_t K>
sfpi_inline sfpi::vInt mul_const(sfpi::vInt x) {
    sfpi::vInt acc = 0;
#pragma GCC unroll 32
    for (uint32_t b = 0; b < 32; ++b) {
        if ((K >> b) & 1u) {
            acc = acc + (x << b);
        }
    }
    return acc;
}

// The order key of int32 x: two's-complement order as sign-magnitude order (SFPGT's), a ^ 0x7FFFFFFF if negative.
sfpi_inline sfpi::vInt int_key(sfpi::vInt x) {
    v_if(x < 0) { x = sfpi::as<sfpi::vInt>(sfpi::setsgn(sfpi::as<sfpi::vFloat>(~x), 1)); }
    v_endif;
    return x;
}

// One row of the torch-rule fold: the candidate at dst_reg[cand + i] replaces the state at dst_reg[i] (and its index
// at dst_reg[32 + i] by `idx`) iff it is greater, or a NaN (see the file header).
// nk_fold: a NaN candidate c becomes the pass's NaN key nk + T (4 SFPU instructions: SFPSETSGN, SFPGT, a predicated
// SFPIADD, SFPENCC).
template <int32_t T>
sfpi_inline void nan_key(sfpi::vInt& c, const sfpi::vInt nk) {
    const sfpi::vInt mag = sfpi::as<sfpi::vInt>(sfpi::setsgn(sfpi::as<sfpi::vFloat>(c), 0));
    v_if((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>(mag, sfpi::vInt(sfpi::vConstIntPrgm0)))) { c = nk + T; }
    v_endif;
}

// nk_fold: c replaces s iff c > s in sign-magnitude order (SFPGT), except +0 over -0 (c | s with a zero magnitude).
// With NaN keyed (nan_key), that is the whole torch rule. In SFPI (fold_step: P2's W-start rows) the +-0 test is SFPOR,
// SFPSETSGN, SFPSETCC (NE0 is a full 32-bit test: SFPI's SMag != 0 compiles to it and is wrong on -0, so it is spelled
// out); the raw passes use SFPOR + SFPLZ (sign masked, CC on a non-zero magnitude; raw_gt_tie0).
#define ATEN_POOL_GT_TIE0(c, s)                                          \
    ((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>((c), (s))) && \
     sfpi::as<sfpi::vInt>(sfpi::setsgn(sfpi::as<sfpi::vFloat>((c) | (s)), 0)) != 0)

// ---- the float32 NaN-key fold in raw SFPU instructions (perf_experiments/f32_fold) ----
// Raw instructions instead of SFPI for the float32 fold's row loops (kernel_lib has no compare-select helper; SFPI
// cannot emit SFPLZ's sign-masked CC test, the +-0 tie in one instruction, and spells SMag != 0 as a full 32-bit
// SFPSETCC). Per candidate tap: SFPLOAD, the NaN key (SFPSETSGN, SFPGT, predicated SFPIADD / SFPMOV, SFPENCC), SFPGT,
// SFPOR, SFPLZ, two predicated moves (or stores), SFPENCC: 11 instructions (the SFPI fold: 13). Fixed registers; no
// SFPI value is live across the raw loops (their inputs are written with l_reg[] just before):
//   L0 state value  L1 the row's lane index base (P2)  L2 state index / candidate index  L3 candidate  L4 scratch
//   L5 the NaN key base of a later P2 chunk  L6 / L7 P2 lane steps; L7 the pass's NaN key (P3, values only)
//   L12 +inf bits, L13 the pass's NaN key base (vConstIntPrgm0 / 1)
// P2's raw rows add a candidate's index offset (tap_off + k) dW as SFPIADD's 12-bit immediate; with a wider dilation
// P2 keeps the SFPI rows (same rule, 12 instructions per tap for float32).
constexpr bool raw_p2 = (raw_fold || raw_int) && 3 * dW < 2048;
constexpr uint32_t kRawInt32 = 4;    // SFPLOAD / SFPSTORE INT32 mode: bits move unchanged
constexpr uint32_t kRawAddrMod = 7;  // ADDR_MOD_7: no auto-increment (fill_tile_init)

// The candidate in L3 enters the fold as nk_reg + T if it is a NaN (T = 0: a move from nk_reg).
template <uint32_t nk_reg, int32_t T>
inline void raw_nan_key_l3() {
    static_assert(T >= 0 && T < 2048, "SFPIADD's 12-bit immediate");
    TTI_SFPSETSGN(0, 3, 4, 1);  // L4 = |L3|
    TTI_SFPGT(0, 12, 4, 1);     // CC = L4 > +inf: a NaN
    if constexpr (T == 0) {
        TTI_SFPMOV(0, nk_reg, 3, 0);  // L3 = key
    } else {
        TTI_SFPIADD(T, nk_reg, 3, 5);  // L3 = key + T
    }
    TTI_SFPENCC(3, 0, 0, 10);
}

// CC = (L3 > L0 in sign-magnitude order) and (L3 | L0 has a non-zero magnitude): the torch rule on keyed values.
inline void raw_gt_tie0() {
    TTI_SFPGT(0, 0, 3, 1);  // CC = L3 > L0
    TTI_SFPOR(3, 0, 4, 1);  // L4 = L3 | L0
    TTI_SFPLZ(0, 4, 4, 6);  // CC &= (L4 & 0x7FFFFFFF) != 0  (SFPLZ_MOD1_NOSGN_CC_NE0)
}

// raw_int: register r becomes its order key in place, r ^ ((r >> 31) & 0x7FFFFFFF) (two's-complement order as
// sign-magnitude order, SFPGT's; an involution, so the same 3 instructions map a key back). CC-free (SFPSHFT
// arithmetic, SFPAND with L12 = 0x7FFFFFFF, SFPXOR; test_f32f_probe.py); scratch L4.
template <uint32_t r>
inline void raw_int_key() {
    TTI_SFPSHFT(0xFE1, r, 4, 7);  // L4 = r >> 31 (arithmetic): 0 or -1
    TTI_SFPAND(12, 4, 4, 1);      // L4 = L12 & L4
    TTI_SFPXOR(0, 4, r, 0);       // r ^= L4
}

// int32 and bfloat16 values (float32 values fold in the raw passes: fold_h_indexed, raw_fold_values_rows; for them this
// is compiled in the discarded branches of non-template callers but never runs).
template <uint32_t cand, bool with_idx>
sfpi_inline void fold_row(const uint32_t i, sfpi::vInt idx) {
    const sfpi::vInt c = sfpi::dst_reg[cand + i];
    const sfpi::vInt s = sfpi::dst_reg[i];
    if constexpr (int_values) {
        const sfpi::vInt kc = int_key(c);
        const sfpi::vInt ks = int_key(s);
        v_if((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>(kc, ks))) {
            sfpi::dst_reg[i] = c;
            if constexpr (with_idx) {
                sfpi::dst_reg[32 + i] = idx;
            }
        }
        v_endif;
    } else {  // srca_values: no NaN, no -0
        v_if((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>(c, s))) {
            sfpi::dst_reg[i] = c;
            if constexpr (with_idx) {
                sfpi::dst_reg[32 + i] = idx;
            }
        }
        v_endif;
    }
}

// The fold's constants, parked once per gather pass in the SFPU's programmable constant registers (read as LREG12 /
// LREG13), so no row reloads them: +inf's bits (the NaN threshold) and kNanState.
inline void init_fold_constants(const bool p3 = false) {
    sfpi::vConstIntPrgm0 = kInfBits;
    if constexpr (nk_fold) {
        sfpi::vConstIntPrgm1 = p3 ? kNanKeyP3 : kNanKeyP2;
    } else {
        sfpi::vConstIntPrgm1 = kNanState;
    }
    if constexpr (packed_index) {
        sfpi::vConstIntPrgm2 = static_cast<int32_t>(0xFFFF0000u);  // a packed word's value half
    }
}

// raw_int: raw_int_key's mask in L12.
inline void init_int_key_constants() { sfpi::vConstIntPrgm0 = 0x7FFFFFFF; }

// Values only, int32 (MAX_I32): fold the candidate tile at DEST slot cand_slot into the state at slot 0. (float32
// values fold in gather_fold_values.)
template <uint32_t cand_slot>
inline void fold_values() {
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) {
        fold_row<32 * cand_slot, false>(i, sfpi::vInt(0));
    }
}

// P2's index of tap b at tile row r (output column j = 32 JT + r), column c (input row h = 32 HT + c) in tilize row
// order: (c W + r sW) + scalar, scalar = 32 HT W + 32 JT sW - pL + b dW. The lane part of c W + r sW is
// (id & 0x1E) W + (id >> 5) sW, the row part (i & 1) W + 2 (i / 2) sW.
// Ragged W (Refinement 7): the fold carries the tap number b alone (scalar = b; the re-strided copy's rows are not
// positions), and ragged_w_index adds the position after the last tap.
sfpi_inline sfpi::vInt p2_lane_index_base(const int32_t scalar) {
    if constexpr (ragged_w) {
        return sfpi::vInt(scalar);
    }
    const sfpi::vInt id = sfpi::vConstTileId;  // 2 * lane
    return mul_const<W>(id & 0x1E) + mul_const<sW>(id >> 5) + sfpi::vInt(scalar);
}

constexpr int32_t p2_row_index(uint32_t i) {
    return ragged_w ? 0 : static_cast<int32_t>((i & 1) * W + 2 * (i / 2) * sW);
}

// Ragged W (Refinement 7), after P2's last tap: the winning tap b of output column j = j0 + r (tile row r) at input
// row h (tile column c) becomes torch's index h W + adaptive_start(j) + b; row_scalar = the tile's first input row
// times W (plus, in 3-D, the section's depth times H W). Tilize row order: sfpi row 2q + parity holds tile rows 2q
// (lanes 0-15) and 2q + 1 (lanes 16-31) at the columns of that parity, so each row pair takes its two bin starts by a
// branch-free lane select (as avg_finish's per-row factors).
inline void ragged_w_index(const int32_t row_scalar, const uint32_t j0) {
    const sfpi::vInt id = sfpi::vConstTileId;  // 2 * lane
    const sfpi::vInt lane = mul_const<W>(id & 0x1E) + sfpi::vInt(row_scalar);
    const sfpi::vInt upper = sfpi::vInt(0) - (id >> 5);  // all ones in lanes 16-31 (tile row 2q + 1), else 0
#pragma GCC unroll 1
    for (uint32_t q = 0; q < 16; ++q) {
        const uint32_t sa = adaptive_start(j0 + 2 * q, W, OW);
        const uint32_t sb = adaptive_start(j0 + 2 * q + 1, W, OW);
        const sfpi::vInt base =
            lane + (sfpi::vInt(static_cast<int32_t>(sa)) ^ (sfpi::vInt(static_cast<int32_t>(sa ^ sb)) & upper));
        const sfpi::vInt even = sfpi::dst_reg[32 + 2 * q];
        const sfpi::vInt odd = sfpi::dst_reg[32 + 2 * q + 1];
        sfpi::dst_reg[32 + 2 * q] = even + base;
        sfpi::dst_reg[32 + 2 * q + 1] = odd + base + static_cast<int32_t>(W);
    }
}

// ---- the fold in SFPU registers (Refinement 9) ----
// One step of the torch-rule fold on registers: the candidate c (tap T of the pass; nk the pass's NaN key base), whose
// index is lane_idx + K, replaces the state s (index idx) iff it is greater, or a NaN. The index add runs under the
// predicate (no register holds the candidate's index). float32: the SFPI twin of raw_fold_w_tap (P2's W-start rows).
template <int32_t K, int32_t T = 0>
sfpi_inline void fold_step(
    sfpi::vInt& s, sfpi::vInt& idx, sfpi::vInt c, const sfpi::vInt lane_idx, [[maybe_unused]] const sfpi::vInt nk = 0) {
    if constexpr (nk_fold) {
        nan_key<T>(c, nk);
        v_if(ATEN_POOL_GT_TIE0(c, s)) {
            s = c;
            idx = lane_idx + K;
        }
        v_endif;
    } else if constexpr (int_values) {
        const sfpi::vInt kc = int_key(c);
        const sfpi::vInt ks = int_key(s);
        v_if((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>(kc, ks))) {
            s = c;
            idx = lane_idx + K;
        }
        v_endif;
    } else {  // srca_values: no NaN, no -0
        v_if((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>(c, s))) {
            s = c;
            idx = lane_idx + K;
        }
        v_endif;
    }
}

// One sfpi row (`parity` of the current row pair; dst_reg advanced to the pair) of fold_w_pass: the state's first tap
// (first) or the stored state, the candidates at D(slot0) .., tap offsets (tap_off + c) dW, then the store.
template <uint32_t n_cand, bool first, uint32_t slot0, uint32_t tap_off, uint32_t parity>
sfpi_inline void fold_w_row(
    const sfpi::vInt lane_idx, const sfpi::vInt start_off, [[maybe_unused]] const sfpi::vInt nk = 0) {
    sfpi::vInt s = sfpi::dst_reg[parity];
    sfpi::vInt idx;
    if constexpr (first) {
        if constexpr (nk_fold) {
            nan_key<0>(s, nk);  // tap 0's key: nk = kNanKeyP2
        }
        idx = lane_idx + start_off;
    } else {
        idx = sfpi::dst_reg[32 + parity];
    }
    if constexpr (n_cand > 0) {
        fold_step<static_cast<int32_t>(tap_off * dW), tap_off>(
            s, idx, sfpi::dst_reg[32 * slot0 + parity], lane_idx, nk);
    }
    if constexpr (n_cand > 1) {
        fold_step<static_cast<int32_t>((tap_off + 1) * dW), tap_off + 1>(
            s, idx, sfpi::dst_reg[32 * (slot0 + 1) + parity], lane_idx, nk);
    }
    if constexpr (n_cand > 2) {
        fold_step<static_cast<int32_t>((tap_off + 2) * dW), tap_off + 2>(
            s, idx, sfpi::dst_reg[32 * (slot0 + 2) + parity], lane_idx, nk);
    }
    if constexpr (packed_index) {
        sfpi::dst_reg[parity] = s | idx;
    } else {
        sfpi::dst_reg[parity] = s;
        sfpi::dst_reg[32 + parity] = idx;
    }
}

// Raw P2 (raw_fold): one candidate tap (D slot, tap T relative to the key base, index offset K).
template <uint32_t slot, int32_t T, int32_t K, uint32_t parity, uint32_t nk_reg>
inline void raw_fold_w_tap() {
    static_assert(K >= 0 && K < 2048, "SFPIADD's 12-bit immediate");
    TTI_SFPLOAD(3, kRawInt32, kRawAddrMod, 64 * slot + 2 * parity);
    raw_nan_key_l3<nk_reg, T>();
    raw_gt_tie0();
    TTI_SFPMOV(0, 3, 0, 0);   // s = c
    TTI_SFPIADD(K, 1, 2, 5);  // idx = lane + K
    TTI_SFPENCC(3, 0, 0, 10);
}

// Raw P2: one sfpi row of fold_w_row (lane index base in L1), without the W start (the SFPI rows handle it).
template <uint32_t n_cand, bool first, uint32_t slot0, uint32_t tap_off, uint32_t parity>
inline void raw_fold_w_row() {
    constexpr uint32_t nk_reg = first ? 13 : 5;
    TTI_SFPLOAD(0, kRawInt32, kRawAddrMod, 2 * parity);  // state, or tap 0
    if constexpr (first) {
        TTI_SFPSETSGN(0, 0, 4, 1);  // tap 0's NaN key (key + 0)
        TTI_SFPGT(0, 12, 4, 1);
        TTI_SFPMOV(0, 13, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPMOV(0, 1, 2, 0);  // idx = lane
    } else {
        TTI_SFPLOAD(2, kRawInt32, kRawAddrMod, 64 + 2 * parity);  // state index
    }
    if constexpr (n_cand > 0) {
        raw_fold_w_tap<slot0, tap_off, static_cast<int32_t>(tap_off * dW), parity, nk_reg>();
    }
    if constexpr (n_cand > 1) {
        raw_fold_w_tap<slot0 + 1, tap_off + 1, static_cast<int32_t>((tap_off + 1) * dW), parity, nk_reg>();
    }
    if constexpr (n_cand > 2) {
        raw_fold_w_tap<slot0 + 2, tap_off + 2, static_cast<int32_t>((tap_off + 2) * dW), parity, nk_reg>();
    }
    TTI_SFPSTORE(0, kRawInt32, kRawAddrMod, 2 * parity);
    TTI_SFPSTORE(2, kRawInt32, kRawAddrMod, 64 + 2 * parity);
}

// Raw P2, int32 (raw_int): the state is held as its order key (L0) across the chunk's taps and mapped back at the
// store.
template <uint32_t slot, int32_t K, uint32_t parity>
inline void raw_int_fold_w_tap() {
    static_assert(K >= 0 && K < 2048, "SFPIADD's 12-bit immediate");
    TTI_SFPLOAD(3, kRawInt32, kRawAddrMod, 64 * slot + 2 * parity);
    raw_int_key<3>();
    TTI_SFPGT(0, 0, 3, 1);    // CC = key(c) > key(s)
    TTI_SFPMOV(0, 3, 0, 0);   // s = c
    TTI_SFPIADD(K, 1, 2, 5);  // idx = lane + K
    TTI_SFPENCC(3, 0, 0, 10);
}

template <uint32_t n_cand, bool first, uint32_t slot0, uint32_t tap_off, uint32_t parity>
inline void raw_int_fold_w_row() {
    TTI_SFPLOAD(0, kRawInt32, kRawAddrMod, 2 * parity);  // state, or tap 0
    raw_int_key<0>();
    if constexpr (first) {
        TTI_SFPMOV(0, 1, 2, 0);  // idx = lane
    } else {
        TTI_SFPLOAD(2, kRawInt32, kRawAddrMod, 64 + 2 * parity);
    }
    if constexpr (n_cand > 0) {
        raw_int_fold_w_tap<slot0, static_cast<int32_t>(tap_off * dW), parity>();
    }
    if constexpr (n_cand > 1) {
        raw_int_fold_w_tap<slot0 + 1, static_cast<int32_t>((tap_off + 1) * dW), parity>();
    }
    if constexpr (n_cand > 2) {
        raw_int_fold_w_tap<slot0 + 2, static_cast<int32_t>((tap_off + 2) * dW), parity>();
    }
    raw_int_key<0>();  // the key back to the value
    TTI_SFPSTORE(0, kRawInt32, kRawAddrMod, 2 * parity);
    TTI_SFPSTORE(2, kRawInt32, kRawAddrMod, 64 + 2 * parity);
}

// P2 with indices, one SFPU pass over a chunk of W taps (Refinement 9): the state (value, index) stays in registers
// across the chunk's taps and is stored once per row, instead of one pass per tap, each loading and storing the state.
// `first`: tap 0 at D0 starts the state (a canonical NaN; its index), the candidates are taps 1 .. n_cand at D1 ..
// D(n_cand) (D1's tap is read before the row's index is stored there); else the state is at D0 (/ D1) and the
// candidates, taps t0 .. t0 + n_cand - 1, at D2 .. . `scalar`: the index offset of tap 0 (first) or t0.
// - Row scope: only the first n_rows sfpi rows (the tile's outputs; aten_pool_sfpu_rows). The rest are output columns
//   past OW, whose P3 outputs are the output's tile padding (zeroed by selection).
// - W start (first): in the first w_start_rows sfpi rows, a lane whose tap 0 lies in the left padding (iw0 < 0, iw0 =
//   iw0_scalar + its output column's offset r sW) starts with the index of its window start moved past the padding by
//   whole dilation steps, torch's start index along W. So if no real tap replaces the identity state (every real tap
//   -inf, or none), the index already is torch's, and P3's START fix-up needs only the rows whose H tap 0 is padding.
// - packed_index: one word per element, the value (bfloat16, the low half 0) with the index in the low half.
// A rolled loop over sfpi row pairs (dst_reg advanced per pair): sfpi row 2q + parity holds tile rows 2q, 2q + 1 at the
// columns of that parity (tilize row order), so p2_row_index's terms are a running pair base plus parity W.
template <uint32_t n_cand, bool first>
inline void fold_w_pass(
    const int32_t scalar,
    const uint32_t n_rows,
    const uint32_t w_start_rows,
    const int32_t iw0_scalar,
    [[maybe_unused]] const uint32_t tap0 = 0) {
    // nk_fold: the NaN key of the pass's tap 0 (tap0: the chunk's first W tap; the first pass starts at tap 0)
    [[maybe_unused]] sfpi::vInt nk = 0;
    if constexpr (nk_fold) {
        nk = first ? sfpi::vInt(sfpi::vConstIntPrgm1)
                   : sfpi::vInt(sfpi::vConstIntPrgm1) + sfpi::vInt(static_cast<int32_t>(tap0));
    }
    constexpr uint32_t slot0 = first ? 1 : 2;    // DEST slot of the first candidate
    constexpr uint32_t tap_off = first ? 1 : 0;  // its tap, relative to scalar's
    static_assert(slot0 + n_cand <= 4 && n_cand <= 3, "a P2 pass reads at most DEST's four 32-bit slots");
    constexpr int32_t odd_off = ragged_w ? 0 : static_cast<int32_t>(W);
    constexpr int32_t pair_step = ragged_w ? 0 : static_cast<int32_t>(2 * sW);
    sfpi::vInt pair_idx = p2_lane_index_base(scalar);
    // raw_fold: SFPI only for the W-start row pairs (the first pass with left padding), raw instructions for the rest
    const uint32_t sfpi_rows = !raw_p2                          ? n_rows
                               : (first && pL > 0 && !ragged_w) ? (w_start_rows < n_rows ? w_start_rows : n_rows)
                                                                : 0;
    uint32_t i = 0;
#pragma GCC unroll 1
    for (; i < sfpi_rows; i += 2) {
        sfpi::vInt start_off = 0;
        if constexpr (first && pL > 0 && !ragged_w) {
            if (i < w_start_rows) {
                // The pair's tile rows 2q (lanes 0-15), 2q + 1 (lanes 16-31): output columns, tap 0 at iw0 + r sW.
                sfpi::vInt iw =
                    mul_const<sW>(sfpi::vConstTileId >> 5) + sfpi::vInt(iw0_scalar + static_cast<int32_t>(i * sW));
#pragma GCC unroll 8
                for (uint32_t n = 0; n < (pL + dW - 1) / dW; ++n) {
                    v_if(iw < 0) {
                        iw = iw + static_cast<int32_t>(dW);
                        start_off = start_off + static_cast<int32_t>(dW);
                    }
                    v_endif;
                }
            }
        }
        fold_w_row<n_cand, first, slot0, tap_off, 0>(pair_idx, start_off, nk);
        fold_w_row<n_cand, first, slot0, tap_off, 1>(pair_idx + odd_off, start_off, nk);
        pair_idx = pair_idx + pair_step;
        sfpi::dst_reg += 2;
    }
    if constexpr (raw_p2) {
        if (i < n_rows) {
            sfpi::l_reg[sfpi::LRegs::LReg1] = pair_idx;
            sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vInt(odd_off);
            sfpi::l_reg[sfpi::LRegs::LReg7] = sfpi::vInt(pair_step - odd_off);
            if constexpr (!first && raw_fold) {
                sfpi::l_reg[sfpi::LRegs::LReg5] = nk;
            }
#pragma GCC unroll 1
            for (; i < n_rows; i += 2) {
                if constexpr (raw_int) {
                    raw_int_fold_w_row<n_cand, first, slot0, tap_off, 0>();
                } else {
                    raw_fold_w_row<n_cand, first, slot0, tap_off, 0>();
                }
                TTI_SFPIADD(0, 6, 1, 4);  // L1 += odd_off: parity 1's lane index base
                if constexpr (raw_int) {
                    raw_int_fold_w_row<n_cand, first, slot0, tap_off, 1>();
                } else {
                    raw_fold_w_row<n_cand, first, slot0, tap_off, 1>();
                }
                TTI_SFPIADD(0, 7, 1, 4);  // L1 += pair_step - odd_off: the next pair's
                TTI_INCRWC(0, 4, 0, 0);   // dst_reg += 2
            }
        }
    }
}

// P3 of the packed index (Refinement 9): every tap is one word, P2's state (the value in the high half, a canonical
// NaN 0x7FFF0000, its flat index in the low half; an identity row: -inf, index 0). One SFPU pass per chunk, the state
// word w and its value sv = w's high half in registers; the compare reads the values only, so ties keep the first tap.
// The state word is at D0 (first chunk: tap 0), the candidates at D1 .. D(n_cand). `last`: the value goes to D0 and the
// index to D1, else the state word to D0. Row scope: the first n_rows sfpi rows (rows past them are the output's tile
// padding, zeroed by finalize_output). A rolled loop over sfpi rows (dst_reg advanced per row).
template <uint32_t n_cand, bool last>
inline void fold_h_packed_pass(const uint32_t n_rows) {
    static_assert(1 + n_cand <= 4, "a P3 pass reads at most DEST's four 32-bit slots");
#pragma GCC unroll 1
    for (uint32_t i = 0; i < n_rows; ++i) {
        sfpi::vInt w = sfpi::dst_reg[0];
        sfpi::vInt sv = w & sfpi::vInt(sfpi::vConstIntPrgm2);
#pragma GCC unroll 4
        for (uint32_t c = 1; c <= n_cand; ++c) {
            const sfpi::vInt cw = sfpi::dst_reg[32 * c];
            const sfpi::vInt cv = cw & sfpi::vInt(sfpi::vConstIntPrgm2);
            static_assert(!packed_index || srca_values, "packed_index is MAX_BF16_IDX");
            v_if((sfpi::vBool::Cmp<sfpi::vBool::GT, sfpi::vBool::SMag>(cv, sv))) {  // no NaN, no -0 (srca_values)
                sv = cv;
                w = cw;
            }
            v_endif;
        }
        if constexpr (last) {
            sfpi::dst_reg[0] = sv;
            sfpi::dst_reg[32] = w & sfpi::vInt(0xFFFF);
        } else {
            sfpi::dst_reg[0] = w;
        }
        sfpi::dst_reg++;
    }
}

// batched_values: one pass over a chunk, the state in L0. first: tap 0 at D0 starts the state (key_first: it comes
// straight from x, so a NaN takes the key base; P3's tap 0 is a P2 state already), candidates at D1 .. D(n_cand),
// numbered base + 1 ..; else the state at D0, candidates D1 .., numbered base ... The key base (Prgm1 + base) in L5.
template <uint32_t slot, int32_t T, uint32_t parity>
inline void raw_fold_values_tap() {
    TTI_SFPLOAD(3, kRawInt32, kRawAddrMod, 64 * slot + 2 * parity);
    raw_nan_key_l3<5, T>();
    raw_gt_tie0();
    TTI_SFPMOV(0, 3, 0, 0);  // s = c
    TTI_SFPENCC(3, 0, 0, 10);
}

template <uint32_t n_cand, bool first, bool key_first, uint32_t parity>
inline void raw_fold_values_row() {
    constexpr int32_t t1 = first ? 1 : 0;  // the first candidate's number, relative to the key base
    TTI_SFPLOAD(0, kRawInt32, kRawAddrMod, 2 * parity);
    if constexpr (first && key_first) {
        TTI_SFPSETSGN(0, 0, 4, 1);  // tap 0's NaN key (the key base)
        TTI_SFPGT(0, 12, 4, 1);
        TTI_SFPMOV(0, 5, 0, 0);
        TTI_SFPENCC(3, 0, 0, 10);
    }
    if constexpr (n_cand > 0) {
        raw_fold_values_tap<1, t1, parity>();
    }
    if constexpr (n_cand > 1) {
        raw_fold_values_tap<2, t1 + 1, parity>();
    }
    if constexpr (n_cand > 2) {
        raw_fold_values_tap<3, t1 + 2, parity>();
    }
    TTI_SFPSTORE(0, kRawInt32, kRawAddrMod, 2 * parity);
}

template <uint32_t n_cand, bool first, bool key_first>
inline void raw_fold_values_rows(const uint32_t n_rows, const uint32_t base) {
    static_assert(n_cand <= 3, "a pass reads at most DEST's four 32-bit slots");
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vInt(sfpi::vConstIntPrgm1) + sfpi::vInt(static_cast<int32_t>(base));
#pragma GCC unroll 1
    for (uint32_t i = 0; i < n_rows; i += 2) {  // n_rows is even (aten_pool_sfpu_rows)
        raw_fold_values_row<n_cand, first, key_first, 0>();
        raw_fold_values_row<n_cand, first, key_first, 1>();
        TTI_INCRWC(0, 4, 0, 0);  // dst_reg += 2
    }
}

template <bool key_first>
inline void fold_values_chunk(const uint32_t n_cand, const uint32_t first, const uint32_t n_rows, const uint32_t base) {
    switch (n_cand + (first ? 4 : 0)) {
        case 1: raw_fold_values_rows<1, false, key_first>(n_rows, base); break;
        case 2: raw_fold_values_rows<2, false, key_first>(n_rows, base); break;
        case 3: raw_fold_values_rows<3, false, key_first>(n_rows, base); break;
        case 4: raw_fold_values_rows<0, true, key_first>(n_rows, base); break;
        case 5: raw_fold_values_rows<1, true, key_first>(n_rows, base); break;
        case 6: raw_fold_values_rows<2, true, key_first>(n_rows, base); break;
        case 7: raw_fold_values_rows<3, true, key_first>(n_rows, base); break;
        default: break;
    }
}

// P3, tap n > 0: fold the candidate value (D2) and its gathered index (D3) into D0 / D1. float32 (raw_fold, NaN key
// kNanKeyP3 + n) and int32 (raw_int): one replayed raw row over the first n_rows sfpi rows (row scope: the rest are
// the output's tile padding, zeroed by finalize_output). bfloat16 (srca_values): the SFPI fold on every row.
inline void fold_h_indexed([[maybe_unused]] const uint32_t n = 0, [[maybe_unused]] const uint32_t n_rows = 32) {
    if constexpr (raw_fold) {
        sfpi::l_reg[sfpi::LRegs::LReg7] = sfpi::vInt(sfpi::vConstIntPrgm1) + sfpi::vInt(static_cast<int32_t>(n));
        // The row (14 instructions) is recorded in the replay buffer while its first execution runs, then replayed:
        // one RISC instruction per row instead of 14, so the SFPU, not the issue, bounds the loop. (Replay entries
        // 0..15: the SFPI passes re-record their own there; transpose_dest keeps 16..31.)
        if (n_rows > 0) {
            lltt::record<lltt::Exec>(0, 14);
            TTI_SFPLOAD(3, kRawInt32, kRawAddrMod, 128);  // candidate value (D2)
            TTI_SFPLOAD(0, kRawInt32, kRawAddrMod, 0);    // state value (D0)
            TTI_SFPLOAD(2, kRawInt32, kRawAddrMod, 192);  // candidate index (D3)
            raw_nan_key_l3<7, 0>();
            raw_gt_tie0();
            TTI_SFPSTORE(3, kRawInt32, kRawAddrMod, 0);   // state value
            TTI_SFPSTORE(2, kRawInt32, kRawAddrMod, 64);  // state index (D1)
            TTI_SFPENCC(3, 0, 0, 10);
            TTI_INCRWC(0, 2, 0, 0);  // dst_reg++
#pragma GCC unroll 1
            for (uint32_t i = 1; i < n_rows; ++i) {
                lltt::replay(0, 14);
            }
        }
    } else if constexpr (raw_int) {
        if (n_rows > 0) {
            lltt::record<lltt::Exec>(0, 16);              // the row, replayed
            TTI_SFPLOAD(3, kRawInt32, kRawAddrMod, 128);  // candidate value (D2)
            TTI_SFPLOAD(0, kRawInt32, kRawAddrMod, 0);    // state value (D0)
            TTI_SFPLOAD(2, kRawInt32, kRawAddrMod, 192);  // candidate index (D3)
            TTI_SFPMOV(0, 3, 5, 0);                       // L5 = key(c)
            raw_int_key<5>();
            TTI_SFPMOV(0, 0, 6, 0);  // L6 = key(s)
            raw_int_key<6>();
            TTI_SFPGT(0, 6, 5, 1);                        // CC = key(c) > key(s)
            TTI_SFPSTORE(3, kRawInt32, kRawAddrMod, 0);   // state value
            TTI_SFPSTORE(2, kRawInt32, kRawAddrMod, 64);  // state index (D1)
            TTI_SFPENCC(3, 0, 0, 10);
            TTI_INCRWC(0, 2, 0, 0);
#pragma GCC unroll 1
            for (uint32_t i = 1; i < n_rows; ++i) {
                lltt::replay(0, 16);
            }
        }
    } else {  // bfloat16 values (srca_values)
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) {
            const sfpi::vInt idx = sfpi::dst_reg[96 + i];
            fold_row<64, true>(i, idx);
        }
    }
}

// Start of a window along one axis, moved past the padding by whole dilation steps: v + d * ceil(-v / d) if v < 0.
template <uint32_t p, uint32_t d>
sfpi_inline sfpi::vInt window_start(sfpi::vInt v) {
    constexpr uint32_t steps = (p + d - 1) / d;
#pragma GCC unroll 8
    for (uint32_t n = 0; n < steps; ++n) {
        v_if(v < 0) { v = v + static_cast<int32_t>(d); }
        v_endif;
    }
    return v;
}

// P3, last: outputs whose value is the identity get torch's start index (ih0 W + iw0) in D1. The output tile is
// (IT, JT); row R = 32 IT + 2 (i / 2) + (id >> 5), column C = 32 JT + (id & 0x1E) + (i & 1) (tilize row order).
// `needs_h_start` / `needs_w_start`: some row / column of the tile starts in the padding (R sH < pT / C sW < pL).
// Depth fold: `depth_scalar` = d0 H W, d0 the window's depth start moved past the depth padding (unused in 2-D).
// `q_end` (Refinement 9): row pairs 0 .. q_end - 1 only. P2 already starts a lane whose W tap 0 is padding at its W
// start index, so only an output whose H tap 0 is padding (R sH < pT: the first rows of the first output tile row)
// can end on a wrong index; q_end = 16 (every row) where no tap was folded at all (3-D, no depth tap inside x).
inline void start_fixup(
    const int32_t row_scalar,
    const int32_t col_scalar,
    const bool needs_h_start,
    const bool needs_w_start,
    [[maybe_unused]] const int32_t depth_scalar,
    const uint32_t q_end) {
    const sfpi::vInt id = sfpi::vConstTileId;  // 2 * lane
    // iw0 for even / odd columns: (C sW - pL) moved past the padding.
    sfpi::vInt iw0_even = mul_const<sW>(id & 0x1E) + sfpi::vInt(col_scalar);
    sfpi::vInt iw0_odd = iw0_even + static_cast<int32_t>(sW);
    if (needs_w_start) {
        iw0_even = window_start<pL, dW>(iw0_even);
        iw0_odd = window_start<pL, dW>(iw0_odd);
    }
    if constexpr (depth_fold) {  // torch's start index d0 H W + ih0 W + iw0
        iw0_even = iw0_even + sfpi::vInt(depth_scalar);
        iw0_odd = iw0_odd + sfpi::vInt(depth_scalar);
    }
    const sfpi::vInt ih_lane = mul_const<sH>(id >> 5) + sfpi::vInt(row_scalar);
#pragma GCC unroll 16
    for (uint32_t q = 0; q < 16; ++q) {  // row pair 2q, 2q+1 of the tile
        if (q >= q_end) {
            break;
        }
        sfpi::vInt ih0 = ih_lane + static_cast<int32_t>(2 * q * sH);
        if (needs_h_start) {
            ih0 = window_start<pT, dH>(ih0);
        }
        const sfpi::vInt start_row = mul_const<W>(ih0);
#pragma GCC unroll 2
        for (uint32_t parity = 0; parity < 2; ++parity) {
            const uint32_t i = 2 * q + parity;
            const sfpi::vInt v = sfpi::dst_reg[i];
            v_if(v == sfpi::vInt(static_cast<int32_t>(kIdentityBits))) {
                sfpi::dst_reg[32 + i] = start_row + (parity ? iw0_odd : iw0_even);
            }
            v_endif;
        }
    }
}

// ---- average (Refinement 5) ----
// DEST holds raw float32 bits (Int32-labelled CBs unpacked to DEST; bfloat16 x widened by the srcA datacopy).
// INT32-mode loads and stores move them unchanged, and the SFPU adds and multiplies them as float32.

// The RNE constants: bit 16's mask, 0x7FFF and the bfloat16 mask, parked in the programmable constant registers once
// per pass (avg uses none of the max fold's).
inline void init_round_constants() {
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7FFF;
    sfpi::vConstIntPrgm2 = static_cast<int32_t>(0xFFFF0000u);
}

// Avg (Refinement 6: one SFPU pass per gathered chunk of taps), on the sfpi row pair i, i + 1: per element the sum at
// slot 0 plus the candidates at slots 1 .. n_cand, added in tap order, [* f], [rounded to bfloat16, nearest even, on
// the raw bits as the SFPU typecast fp32 -> fp16b does: b + 0x7FFF + bit 16, the low half cleared]. The running sum
// stays in an SFPU register (float32) between the adds, so the chunk's result is bit for bit the per-tap fold's (DEST's
// INT32 store is lossless). Each row is one serial dependency chain (loads, adds, mul, the rounding's integer ops,
// store): issued alone, every result's latency stalls the SFPU, so the two rows' instructions are interleaved to fill
// each other's stalls.
template <uint32_t n_cand, bool scale, bool round>
sfpi_inline void avg_sum_row_pair(const uint32_t i, const sfpi::vFloat f) {
    const sfpi::vInt s0 = sfpi::dst_reg[i];
    const sfpi::vInt s1 = sfpi::dst_reg[i + 1];
    sfpi::vFloat v0 = sfpi::as<sfpi::vFloat>(s0);
    sfpi::vFloat v1 = sfpi::as<sfpi::vFloat>(s1);
#pragma GCC unroll 4
    for (uint32_t c = 1; c <= n_cand; ++c) {
        const sfpi::vInt c0 = sfpi::dst_reg[32 * c + i];
        const sfpi::vInt c1 = sfpi::dst_reg[32 * c + i + 1];
        v0 = v0 + sfpi::as<sfpi::vFloat>(c0);
        v1 = v1 + sfpi::as<sfpi::vFloat>(c1);
    }
    if constexpr (scale) {
        v0 = v0 * f;
        v1 = v1 * f;
    }
    sfpi::vInt b0 = sfpi::as<sfpi::vInt>(v0);
    sfpi::vInt b1 = sfpi::as<sfpi::vInt>(v1);
    if constexpr (round) {  // (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000; the integer adds commute
        sfpi::vInt t0 = b0 >> 16;
        sfpi::vInt t1 = b1 >> 16;
        t0 = t0 & sfpi::vInt(sfpi::vConstIntPrgm0);
        t1 = t1 & sfpi::vInt(sfpi::vConstIntPrgm0);
        b0 = b0 + sfpi::vInt(sfpi::vConstIntPrgm1);
        b1 = b1 + sfpi::vInt(sfpi::vConstIntPrgm1);
        b0 = b0 + t0;
        b1 = b1 + t1;
        b0 = b0 & sfpi::vInt(sfpi::vConstIntPrgm2);
        b1 = b1 & sfpi::vInt(sfpi::vConstIntPrgm2);
    }
    sfpi::dst_reg[i] = b0;
    sfpi::dst_reg[i + 1] = b1;
}

// SFPU row scope (Refinement 6, lamp L8; aten_pool_sfpu_rows): an avg pass runs on the first n_rows sfpi rows only.
// sfpi row i holds tile rows 2 (i / 2) and 2 (i / 2) + 1 (tilize row order), and a tile row is one output index along
// the axis the pass pools (P2: output column j, P3: output row i). In the tensor's last tile along that axis only its
// first n % 32 outputs exist; the rows past them are the output's tile padding: P3 zeroes them by selection (a P2 row
// past OW becomes an output column past OW in P3), so they need no sum. n_rows = 32 elsewhere.

// Avg, a chunk that is not the fold's last: the candidates at slots 1 .. n_cand added into the sum at slot 0.
template <uint32_t n_cand, uint32_t n_rows>
inline void avg_sum() {
#pragma GCC unroll 16
    for (uint32_t i = 0; i < n_rows; i += 2) {
        avg_sum_row_pair<n_cand, false, false>(i, sfpi::vFloat(1.0f));
    }
}

// Avg, the fold's last chunk on the tile at DEST slot 0 (tilize row order: sfpi row i holds tile rows 2 (i / 2) in
// lanes 0-15 and 2 (i / 2) + 1 in lanes 16-31): add the candidates at slots 1 .. n_cand, multiply by the factor of the
// tile row (scale), round to bfloat16 (round). Tile row r's factor is 1 / (Axis::divisor(row0 + r) * mult), or the
// override's reciprocal; `full_bits` is its value where the window counts all k taps (1 / (k * mult), or the
// override's). Only a tile with an edge window (count_include_pad = False next to the padding, a clipped ceil_mode
// overhang) takes the per-row path; its factors come from recip_bits on the RISC, and each sfpi row picks its lanes'
// factor by a branch-free integer select (fa where lanes < 16, fb elsewhere: a v_if there trips the SFPI compiler's
// rvtt_live pass).
template <class Axis, uint32_t n_cand, bool scale, bool round, uint32_t n_rows>
inline void avg_finish(const uint32_t row0, const uint32_t mult, const uint32_t full_bits) {
    static_assert(n_rows % 2 == 0 && n_rows <= 32, "whole sfpi row pairs");
    if (!scale || has_divisor_override || Axis::full_tile(row0)) {
        const sfpi::vFloat f = sfpi::as<sfpi::vFloat>(sfpi::vInt(static_cast<int32_t>(full_bits)));
#pragma GCC unroll 16
        for (uint32_t i = 0; i < n_rows; i += 2) {
            avg_sum_row_pair<n_cand, scale, round>(i, f);
        }
        return;
    }
    const sfpi::vInt id = sfpi::vConstTileId;            // 2 * lane
    const sfpi::vInt upper = sfpi::vInt(0) - (id >> 5);  // all ones in lanes 16-31 (tile row 2q + 1), else 0
    // The per-row path keeps every row pair: a shorter trip count here trips the SFPI compiler (internal error in
    // rvtt_synth_renumber, the runtime factors' immediate loads), and only tiles holding an edge window take it.
#pragma GCC unroll 1
    for (uint32_t q = 0; q < 16; ++q) {  // tile rows 2q (lanes 0-15) and 2q + 1 (lanes 16-31)
        const uint32_t da = Axis::divisor(row0 + 2 * q);
        const uint32_t db = Axis::divisor(row0 + 2 * q + 1);
        const uint32_t fa = da == Axis::kernel ? full_bits : recip_bits(da * mult);
        const uint32_t fb = db == da ? fa : (db == Axis::kernel ? full_bits : recip_bits(db * mult));
        const sfpi::vInt bits =
            sfpi::vInt(static_cast<int32_t>(fa)) ^ (sfpi::vInt(static_cast<int32_t>(fa ^ fb)) & upper);
        const sfpi::vFloat f = sfpi::as<sfpi::vFloat>(bits);
        avg_sum_row_pair<n_cand, scale, round>(2 * q, f);
    }
}

// ---- global window (Refinement 8, regime global_window) ----
// DEST slot 0 holds one block: a packed tile of gw_planes_per_tile plane slots, face order (copied from
// cb_gw_plane_slots). Slot s is face s / gw_slots_per_face, face rows (s % gw_slots_per_face) * gw_slot_rows onward;
// its plane's values sit at its rows 0 .. H - 1, columns 0 .. W - 1, its rows past H are 0 and its columns past W are
// x's tile padding (+inf in the golden tests). sfpi index 8 f + 2 b + p covers face f, rows 4 b .. 4 b + 3 (lane row r
// = id >> 4), columns 2 k + p (k = (id >> 1) & 7, p the parity).
constexpr uint32_t gw_index(uint32_t s, uint32_t band, uint32_t parity) {
    return 8 * (s / gw_slots_per_face) + 2 * ((s % gw_slots_per_face) * (gw_slot_rows / 4) + band) + parity;
}

// Every slot's sum, times 1 / divisor (float32 bits scale_bits), AVG_BF16 rounded to nearest even (round), written to
// face 0 row s, columns 0, 2, .., 14 for slot s (in place: every index it writes was read already).
// 1. Per slot and parity: the data bands (rows 4 b .. 4 b + 3, b < ceil(H / 4)) summed into band 0, and the columns
//    past W zeroed by an AND mask (a selection: +inf * 0 would be NaN). Skipped when one band holds every row and W =
//    16. Masking after the band sum is exact: a masked lane only ever holds its own column.
// 2. Per four slots: their band-0 rows, both parities, are eight registers; SFPTRANSP (per register quartet) moves lane
//    row r of every register into register r, so after summing the eight, lane row r holds slot 4 g + r's column sums
//    over its 4 rows and 2 parities, one per lane k. Three rotate-and-add steps (1, 2, 4 lanes) leave each lane of row
//    r with the slot's total. The sum is float32 in a tree order (torch adds row-major; the order only moves float32
//    rounding).
// A total with no masked or zero lane (W = 16, H % 4 = 0) adds +0 first, so an all -0 plane gives torch's +0 (its sum
// starts at 0).
template <uint32_t scale_bits, bool round>
inline void global_avg_sum() {
    constexpr uint32_t bands = (H + 3) / 4;
    constexpr bool mask_cols = W < gw_face_dim;
    constexpr bool plus_zero = !mask_cols && H % 4 == 0;
    if constexpr (bands > 1 || mask_cols) {
        sfpi::vInt m0 = -1;  // column masks per parity: all ones where 2 k + parity < W
        sfpi::vInt m1 = -1;
        if constexpr (mask_cols) {
            const sfpi::vInt col = sfpi::vConstTileId & 0xE;  // 2 k
            m0 = 0;
            m1 = 0;
            v_if(col < static_cast<int32_t>(W)) { m0 = -1; }
            v_endif;
            v_if(col < static_cast<int32_t>(W) - 1) { m1 = -1; }
            v_endif;
        }
#pragma GCC unroll 16
        for (uint32_t s = 0; s < gw_planes_per_tile; ++s) {
#pragma GCC unroll 2
            for (uint32_t p = 0; p < 2; ++p) {
                const uint32_t i0 = gw_index(s, 0, p);
                const sfpi::vInt x0 = sfpi::dst_reg[i0];
                sfpi::vFloat x = sfpi::as<sfpi::vFloat>(x0);
#pragma GCC unroll 4
                for (uint32_t b = 1; b < bands; ++b) {
                    const sfpi::vInt xb = sfpi::dst_reg[gw_index(s, b, p)];
                    x = x + sfpi::as<sfpi::vFloat>(xb);
                }
                sfpi::vInt xi = sfpi::as<sfpi::vInt>(x);
                if constexpr (mask_cols) {
                    if (p == 0) {
                        xi = xi & m0;
                    } else {
                        xi = xi & m1;
                    }
                }
                sfpi::dst_reg[i0] = xi;
            }
        }
    }
#pragma GCC unroll 4
    for (uint32_t g = 0; g < gw_planes_per_tile / 4; ++g) {
        const sfpi::vInt i0 = sfpi::dst_reg[gw_index(4 * g, 0, 0)];
        const sfpi::vInt i1 = sfpi::dst_reg[gw_index(4 * g + 1, 0, 0)];
        const sfpi::vInt i2 = sfpi::dst_reg[gw_index(4 * g + 2, 0, 0)];
        const sfpi::vInt i3 = sfpi::dst_reg[gw_index(4 * g + 3, 0, 0)];
        const sfpi::vInt i4 = sfpi::dst_reg[gw_index(4 * g, 0, 1)];
        const sfpi::vInt i5 = sfpi::dst_reg[gw_index(4 * g + 1, 0, 1)];
        const sfpi::vInt i6 = sfpi::dst_reg[gw_index(4 * g + 2, 0, 1)];
        const sfpi::vInt i7 = sfpi::dst_reg[gw_index(4 * g + 3, 0, 1)];
        sfpi::vFloat a = sfpi::as<sfpi::vFloat>(i0);
        sfpi::vFloat b = sfpi::as<sfpi::vFloat>(i1);
        sfpi::vFloat c = sfpi::as<sfpi::vFloat>(i2);
        sfpi::vFloat d = sfpi::as<sfpi::vFloat>(i3);
        sfpi::vFloat e = sfpi::as<sfpi::vFloat>(i4);
        sfpi::vFloat h = sfpi::as<sfpi::vFloat>(i5);
        sfpi::vFloat q = sfpi::as<sfpi::vFloat>(i6);
        sfpi::vFloat t = sfpi::as<sfpi::vFloat>(i7);
        sfpi::subvec_transp(a, b, c, d, e, h, q, t);
        sfpi::vFloat u = ((a + b) + (c + d)) + ((e + h) + (q + t));
        sfpi::vFloat r = sfpi::subvec_shflror1(u);
        u = u + r;  // lanes k, k - 1
        r = sfpi::subvec_shflror1(u);
        r = sfpi::subvec_shflror1(r);
        u = u + r;  // lanes k .. k - 3
        r = sfpi::subvec_shflror1(u);
        r = sfpi::subvec_shflror1(r);
        r = sfpi::subvec_shflror1(r);
        r = sfpi::subvec_shflror1(r);
        u = u + r;                                       // all eight lanes of the row
        sfpi::dst_reg[2 * g] = sfpi::as<sfpi::vInt>(u);  // face 0 rows 4 g .. 4 g + 3, even columns: slot 4 g + r
    }
    // 3. The factor and the rounding, per four slots. A pass of its own: SFPTRANSP takes all eight LREGs, so nothing
    //    (the factor) can stay live across step 2.
    const sfpi::vFloat f = sfpi::as<sfpi::vFloat>(sfpi::vInt(static_cast<int32_t>(scale_bits)));
#pragma GCC unroll 4
    for (uint32_t g = 0; g < gw_planes_per_tile / 4; ++g) {
        const sfpi::vInt sum = sfpi::dst_reg[2 * g];
        sfpi::vFloat u = sfpi::as<sfpi::vFloat>(sum);
        if constexpr (plus_zero) {
            u = u + sfpi::vFloat(0.0f);
        }
        u = u * f;
        sfpi::vInt bits = sfpi::as<sfpi::vInt>(u);
        if constexpr (round) {  // (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000, as avg_sum_row_pair
            sfpi::vInt lsb = bits >> 16;
            lsb = lsb & sfpi::vInt(sfpi::vConstIntPrgm0);
            bits = bits + sfpi::vInt(sfpi::vConstIntPrgm1);
            bits = bits + lsb;
            bits = bits & sfpi::vInt(sfpi::vConstIntPrgm2);
        }
        sfpi::dst_reg[2 * g] = bits;
    }
}

}  // namespace aten_pool_sfpu
#endif

namespace {

// Edge features compiled in (Refinement 1).
constexpr bool mask_in_w = in_w_valid_rows != 0;
constexpr bool mask_in_h = in_h_valid_rows != 0;
constexpr bool mask_out = out_valid_rows != 0 || out_valid_cols != 0;
constexpr bool p1_sfpu = mask_in_w || fill_identity_w;
constexpr bool p2b_sfpu = mask_in_h || fill_identity_h;

// Variant features (Refinement 2).
constexpr bool float_keys = dest_32bit && !int_values && !avg_mode;  // the torch-rule fold on float bits
// MAX_BF16_IDX, AVG_BF16: x, cb_cols_rm and the values out are bfloat16, every other CB Int32 (indices, float32 partial
// sums); the passes switch formats.
constexpr bool mixed_formats = dest_32bit && !value_32bit;
// Average (Refinement 5). P2 scales the W sums by 1 / Dw(j) unless every Dw is 1 (kW = 1) or the override replaces the
// divisor; P3 scales the H(-D) sums by 1 / (Dh(i) Dd(od)), or by the override's reciprocal, and rounds AVG_BF16's.
constexpr bool avg_scale_w = avg_mode && !has_divisor_override && kW > 1;
constexpr bool avg_scale_h = avg_mode && (has_divisor_override || kH > 1 || depth_fold);
constexpr bool avg_round = avg_mode && !value_32bit;
constexpr uint32_t avg_full_bits_w = recip_bits(kW);             // P2's factor where a window counts all kW taps
constexpr uint32_t out_tiles_per_output = with_indices ? 2 : 1;  // DEST tiles P3 finalizes: values (and indices)

// The gather passes' sources (Refinement 7): a ragged axis is gathered from the writer's re-strided copy of its RM
// buffer, whose sections are rs_tile_rows_* tile-rows; else from the RM buffer itself.
constexpr uint32_t cb_w_gather = ragged_w ? cb_cols_rs : cb_cols_rm;
constexpr uint32_t cb_h_gather = ragged_h ? cb_wpool_rs : cb_wpool_rm;
constexpr uint32_t cb_h_idx_gather = ragged_h ? cb_wpool_idx_rs : cb_wpool_idx_rm;
constexpr uint32_t w_gather_section_rows = ragged_w ? rs_tile_rows_w : block_cols_rm_tile_rows;  // tile-rows
constexpr uint32_t h_gather_section_rows = ragged_h ? rs_tile_rows_h : block_wpool_rm_tile_rows;

// SFPU state for the edge selections in a transpose pass (P1, P2b): config register, ADDR_MOD_7, counters. The gather
// passes (P2, P3) already have it from the fold's init.
ALWI void edge_sfpu_init() { fill_tile_init(); }

// Rows >= first_row of the face-order tile in DEST slot `dst` become the identity (first_row = 0: the whole tile).
template <uint32_t first_row>
ALWI void select_identity_rows(uint32_t dst) {
    if constexpr (dest_32bit) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_pool_sfpu::select_rows_face_order_raw<first_row>, dst, VectorMode::None)));
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_pool_sfpu::select_rows_face_order<first_row, true>, dst, VectorMode::None)));
    }
}

// The output tile in DEST slot 0 (and its indices in slot 1; tilize row order): its tile padding becomes 0.
template <bool zero_rows, bool zero_cols>
ALWI void zero_output_padding() {
    if constexpr (dest_32bit) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_pool_sfpu::zero_padding_tilize_order_raw<
                zero_rows,
                zero_cols,
                out_valid_rows,
                out_valid_cols,
                out_tiles_per_output>,
            0,
            VectorMode::None)));
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_pool_sfpu::zero_padding_tilize_order<zero_rows, zero_cols, out_valid_rows, out_valid_cols>,
            0,
            VectorMode::None)));
    }
}

// Push `tile_rows` RM tile-rows of `row_tiles` pages, all identity: the identity rows padding, overhang and dilation
// taps read. One DEST block of identity tiles, packed into every column block of every tile-row (pack_untilize_dest
// resets its DEST read counters per call). `cb_twin` (cb_wpool_idx_rm with indices, else none) gets the same number
// of pages pushed unwritten: an index under an identity value is never selected (START fix-up).
// `in_place` (identity_rows_once): an earlier block of this core packed these rows and nothing has written them since,
// so they are pushed unwritten.
template <uint32_t block_ct, uint32_t row_tiles>
ALWI void push_identity_rows(
    uint32_t cb, uint32_t tile_rows, bool push_twin = false, uint32_t cb_twin = 0, bool in_place = false) {
    if (tile_rows == 0) {
        return;
    }
    if (in_place) {
        cb_reserve_back(cb, tile_rows * row_tiles);
        cb_push_back(cb, tile_rows * row_tiles);
        if (push_twin) {
            cb_reserve_back(cb_twin, tile_rows * row_tiles);
            cb_push_back(cb_twin, tile_rows * row_tiles);
        }
        return;
    }
    tile_regs_acquire();
#ifndef ATEN_POOL_SKIP_COMPUTE
    for (uint32_t t = 0; t < block_ct; ++t) {
        select_identity_rows<0>(t);
    }
#endif
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t r = 0; r < tile_rows; ++r) {
        cb_reserve_back(cb, row_tiles);
#ifndef ATEN_POOL_SKIP_COMPUTE
        for (uint32_t sb = 0; sb < row_tiles / block_ct; ++sb) {
            pack_untilize_dest<block_ct, row_tiles>(cb, 1, sb);
        }
#endif
        cb_push_back(cb, row_tiles);
    }
    tile_regs_release();
    if (push_twin) {
        cb_reserve_back(cb_twin, tile_rows * row_tiles);
        cb_push_back(cb_twin, tile_rows * row_tiles);
    }
}

constexpr uint32_t largest_divisor_le(uint32_t n, uint32_t cap) {
    for (uint32_t d = cap < n ? cap : n; d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

// Tiles per DEST acquire in the transposes. P1 packs p1_block_ct columns (a divisor of the read batch's rows, so of the
// RM row width: pack_untilize_dest needs full_ct_dim to be a multiple of block_ct_dim) of p1_rows_per_acq tile-rows;
// P2b packs p2b_block_ct of block_out_w_tiles. Both bounded by the DEST capacity (8 tiles in 16-bit DEST, 4 in 32-bit).
constexpr uint32_t p1_block_ct = largest_divisor_le(in_rows_per_batch, compute_kernel_lib::DEST_AUTO_LIMIT);
// About P1_TILES_PER_ACQUIRE tiles per DEST acquire: the half-sync DEST lets the packer untilize one acquire while the
// math thread transposes the next, so a smaller acquire overlaps the two passes' threads sooner (measured: a whole
// DEST-full per acquire was 2-5% slower on one-step blocks).
constexpr uint32_t P1_TILES_PER_ACQUIRE = 4;
constexpr uint32_t p1_rows_per_acq = P1_TILES_PER_ACQUIRE > p1_block_ct ? P1_TILES_PER_ACQUIRE / p1_block_ct : 1;
static_assert(p1_rows_per_acq * p1_block_ct <= compute_kernel_lib::DEST_AUTO_LIMIT, "a P1 acquire exceeds DEST");
constexpr uint32_t p2b_block_ct = largest_divisor_le(block_out_w_tiles, compute_kernel_lib::DEST_AUTO_LIMIT);
constexpr uint32_t batches_per_block = block_planes * batches_per_plane;

// MAX_BF16 fold: running state in D0; candidates alternate between D1 and D2, so a tap's datacopy (FPU) never writes
// the slot the previous fold (SFPU) may still be reading.
using FoldD1 = compute_kernel_lib::BinaryMax<Dst::D0, Dst::D1, Dst::D0>;
using FoldD2 = compute_kernel_lib::BinaryMax<Dst::D0, Dst::D2, Dst::D0>;

// Push `pages` pages that hold no data (identity / unused rows of a block-sized CB), keeping the nominal per-block
// push count so every pointer returns to the CB base at the block boundary.
ALWI void push_unwritten(uint32_t cb, uint32_t pages) {
    if (pages > 0) {
        cb_reserve_back(cb, pages);
        cb_push_back(cb, pages);
    }
}

// One tap: the unpacker reads 32 rows `pitch` rows apart (pitch set by tilize_init), starting at RM buffer row
// tile_index / row_tiles, tile column tile_index % row_tiles; the math thread copies srcA into DEST slot `slot` (a
// 32-bit CB unpacks straight to DEST, behind the SFPU's previous work).
ALWI void gather_tap_to(uint32_t cb, uint32_t tile_index, uint32_t slot) {
    UNPACK((llk_unpack_tilize(cb, tile_index)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(
        slot, cb)));
}

template <uint32_t slot>
ALWI void gather_tap(uint32_t cb, uint32_t tile_index) {
    gather_tap_to(cb, tile_index, slot);
}

// The fold of the values-only max variants (MAX_BF16: BinaryMax; 32-bit values: the torch-rule fold), candidate in
// `slot`. (Avg sums its taps in chunks: gather_sum.)
template <uint32_t slot>
ALWI void fold_values_from() {
    if constexpr (dest_32bit) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(aten_pool_sfpu::fold_values<slot>, 0, VectorMode::None)));
    } else if constexpr (slot == 1) {
        FoldD1::exec_impl(0);
    } else {
        FoldD2::exec_impl(0);
    }
}

ALWI void fold_init(bool p3 = false) {
    if constexpr (dest_32bit) {
        fill_tile_init();  // SFPU config, ADDR_MOD_7, counters for the raw SFPI fold
        if constexpr (raw_int) {
            MATH((aten_pool_sfpu::init_int_key_constants()));
        }
        if constexpr (float_keys) {
            MATH((aten_pool_sfpu::init_fold_constants(p3)));
        }
        if constexpr (avg_round) {
            MATH((aten_pool_sfpu::init_round_constants()));
        }
    } else {
        FoldD1::init();
    }
}

// How an avg fold ends (Refinement 5): its last chunk's SFPU pass (gather_sum) fuses the chunk's adds with the factor
// of its tile rows (1 / divisor) and AVG_BF16's rounding. Fields: row0 = output index (along the axis the pass pools)
// of the tile's row 0; mult = the divisor of the axes folded later or earlier into the same factor (P3, 3-D: Dd(od)),
// else 1; full_bits = the factor where every window counts all taps. `edge`: the tile is the tensor's last along the
// pooled output axis, where only edge_rows sfpi rows hold outputs (SFPU row scope, aten_pool_sfpu::avg_sfpu_rows);
// every pass of its fold runs on those rows only.
template <class Axis, bool scale, bool round, uint32_t edge_rows>
struct AvgFinish {
    uint32_t row0, mult, full_bits;
    bool edge;
    // A chunk that is not the last: the candidates at D1 .. D(n_cand) added into the sum at D0.
    template <uint32_t n_cand>
    ALWI void sum() const {
        if (edge) {
            MATH((
                _llk_math_eltwise_unary_sfpu_params_(aten_pool_sfpu::avg_sum<n_cand, edge_rows>, 0, VectorMode::None)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(aten_pool_sfpu::avg_sum<n_cand, 32>, 0, VectorMode::None)));
        }
    }
    // The last chunk: the sum at D0 plus the candidates at D1 .. D(n_cand), then the factor and the rounding.
    template <uint32_t n_cand>
    ALWI void apply() const {
        if (edge) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_pool_sfpu::avg_finish<Axis, n_cand, scale, round, edge_rows>,
                0,
                VectorMode::None,
                row0,
                mult,
                full_bits)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_pool_sfpu::avg_finish<Axis, n_cand, scale, round, 32>,
                0,
                VectorMode::None,
                row0,
                mult,
                full_bits)));
        }
    }
};

// P3's avg finish. Its factor where a window counts all kH (x kD) taps: the override's, or 1 / (kH Dd(od)). Its rows
// are output rows: the tensor's last output tile row holds OH % 32 of them.
using FinishH = AvgFinish<AvgAxisH, avg_scale_h, avg_round, aten_pool_sfpu_rows(out_valid_rows)>;
// P2's: the W sums of output column j times 1 / Dw(j) (none with the override or kW = 1). Its rows are output
// columns: the tensor's last output tile column holds OW % 32 of them.
using FinishW = AvgFinish<AvgAxisW, avg_scale_w, false, aten_pool_sfpu_rows(out_valid_cols)>;

// Avg (Refinement 6): the taps of a fold are gathered into DEST slots avg_taps_per_pass at a time and each chunk is
// summed by one SFPU pass, in tap order (bit for bit the per-tap fold: the running sum stays float32). The first chunk
// fills D0 .. D(m - 1); later chunks D1 .. D(m) beside the running sum in D0; the last chunk's pass is the finish.
// Why chunks: a 32-bit tap is unpacked straight to DEST, and the datacopy that hands its slot to the unpacker waits for
// the SFPU to go idle (math_unpack_to_dest_math_ready), so a per-tap fold serializes every unpack behind the previous
// tap's SFPU pass. Gathered back to back, the unpacks follow each other, and the SFPU runs once per chunk.
// avg_taps_per_pass = 2 is the per-tap schedule (one SFPU pass per tap after the first).
static_assert(
    !avg_mode || (avg_taps_per_pass >= 2 && avg_taps_per_pass <= compute_kernel_lib::DEST_AUTO_LIMIT),
    "an avg chunk is 2 .. DEST-capacity taps");

template <uint32_t n_cand, class Fin>
ALWI void avg_chunk_pass(bool last, const Fin& fin) {
    if (last) {
        fin.template apply<n_cand>();
    } else if constexpr (n_cand > 0) {
        fin.template sum<n_cand>();
    }
}

template <class Fin>
ALWI void avg_chunk_pass_rt(uint32_t n_cand, bool last, const Fin& fin) {
    static_assert(!avg_mode || avg_taps_per_pass <= 4, "avg_chunk_pass_rt dispatches up to 3 candidates");
    switch (n_cand) {
        case 0: avg_chunk_pass<0>(last, fin); break;
        case 1: avg_chunk_pass<1>(last, fin); break;
        case 2: avg_chunk_pass<2>(last, fin); break;
        default: avg_chunk_pass<3>(last, fin); break;
    }
}

// Avg: gather the n_taps >= 1 taps tap_index(0 .. n_taps - 1) of `cb` and sum them into DEST slot 0, then `fin`.
template <class TapIndex, class Fin>
ALWI void gather_sum(uint32_t cb, uint32_t n_taps, const TapIndex& tap_index, const Fin& fin) {
    uint32_t m = n_taps < avg_taps_per_pass ? n_taps : avg_taps_per_pass;
    for (uint32_t t = 0; t < m; ++t) {
        gather_tap_to(cb, tap_index(t), t);
    }
    uint32_t n = m;
    avg_chunk_pass_rt(m - 1, n == n_taps, fin);
    while (n < n_taps) {
        // The previous pass still reads D1 .. : a srcA datacopy (FPU) must not overwrite them under the SFPU. (An
        // unpack-to-dest datacopy waits for the SFPU anyway.)
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        m = n_taps - n < avg_taps_per_pass - 1 ? n_taps - n : avg_taps_per_pass - 1;
        for (uint32_t t = 0; t < m; ++t) {
            gather_tap_to(cb, tap_index(n + t), 1 + t);
        }
        n += m;
        avg_chunk_pass_rt(m, n == n_taps, fin);
    }
}

// Max, values only: tap n >= 1 of a fold (tile index idx) folded into DEST slot 0; candidates alternate between D1
// and D2.
ALWI void gather_fold_tap(uint32_t cb, uint32_t idx, uint32_t n) {
    if (n & 1) {
        gather_tap<1>(cb, idx);
        fold_values_from<1>();
    } else {
        gather_tap<2>(cb, idx);
        fold_values_from<2>();
    }
}

// Max, values only (MAX_BF16, MAX_I32; float32: gather_fold_values): gather `k` taps (tile indices tile0 + a *
// tap_step, a = 0..k-1) and fold them in order into DEST slot 0.
ALWI void gather_fold(uint32_t cb, uint32_t tile0, uint32_t tap_step, uint32_t k) {
    gather_tap<0>(cb, tile0);
    uint32_t idx = tile0;
    for (uint32_t a = 1; a < k; ++a) {
        idx += tap_step;
        gather_fold_tap(cb, idx, a);
    }
}

// Depth fold (P3, 3-D): tile-index distance between consecutive sections of P3's gather sources (cb_wpool_rm /
// cb_wpool_idx_rm, or their re-strided copies).
constexpr uint32_t wpool_section_tiles = h_gather_section_rows * TILE * block_out_w_tiles;

// Depth fold, max values only: the kH taps of each of n_sec >= 1 sections (section e's tap a at tile0 + e *
// wpool_section_tiles + a * tap_step), folded in (e, a) order into DEST slot 0. The taps are P2 states already.
ALWI void gather_fold_sections(uint32_t tile0, uint32_t tap_step, uint32_t n_sec) {
    gather_tap<0>(cb_h_gather, tile0);
    uint32_t n = 0;
    uint32_t sec = tile0;
    for (uint32_t e = 0; e < n_sec; ++e, sec += wpool_section_tiles) {
        uint32_t idx = sec;
        for (uint32_t a = 0; a < kH; ++a, idx += tap_step, ++n) {
            if (n > 0) {
                gather_fold_tap(cb_h_gather, idx, n);
            }
        }
    }
}

// batched_values (MAX_F32): gather the n_taps >= 1 taps tap_index(0 ..) a chunk at a time, the first chunk at D0 ..
// (DEST's four 32-bit slots), later chunks at D1 .. beside the state (D0), and fold each chunk in one raw pass over the
// first n_rows sfpi rows. key_first: P2 (tap 0 comes straight from x).
template <bool key_first>
ALWI void fold_values_chunk_pass(uint32_t n_cand, bool first, uint32_t n_rows, uint32_t base) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_pool_sfpu::fold_values_chunk<key_first>,
        0,
        VectorMode::None,
        n_cand,
        static_cast<uint32_t>(first),
        n_rows,
        base)));
}

template <bool key_first, class TapIndex>
ALWI void gather_fold_values(uint32_t cb, uint32_t n_taps, const TapIndex& tap_index, uint32_t n_rows) {
    constexpr uint32_t kDestSlots32 = 4;  // tiles in one half of a 32-bit DEST (half-sync)
    uint32_t m = n_taps < kDestSlots32 ? n_taps : kDestSlots32;
    for (uint32_t t = 0; t < m; ++t) {
        gather_tap_to(cb, tap_index(t), t);
    }
    fold_values_chunk_pass<key_first>(m - 1, true, n_rows, 0);
    uint32_t n = m;
    while (n < n_taps) {
        // The previous pass still reads D1 ..: a srcA datacopy must not overwrite them under the SFPU.
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        m = n_taps - n < kDestSlots32 - 1 ? n_taps - n : kDestSlots32 - 1;
        for (uint32_t t = 0; t < m; ++t) {
            gather_tap_to(cb, tap_index(n + t), 1 + t);
        }
        fold_values_chunk_pass<key_first>(m, false, n_rows, n);
        n += m;
    }
}

// P2 with indices (Refinement 9): the taps gathered into DEST a chunk at a time, each chunk folded by one SFPU pass
// with the state in registers (aten_pool_sfpu::fold_w_pass). The first chunk is taps 0 .. w_first_taps - 1 at D0 ..
// (as many as DEST's 32-bit slots hold; int32: three, whose two order keys per step leave no SFPU register for a third
// candidate); later chunks are up to two taps at D2, D3 beside the state (value D0, index D1). `scalar0` is tap 0's
// index offset (32 HT W + 32 JT sW - pL); tap b adds b dW.
constexpr uint32_t kDestSlots32 = 4;  // tiles in one half of a 32-bit DEST (half-sync): the indexed folds run there
constexpr uint32_t w_chunk_cap = int_values ? 3 : kDestSlots32;
constexpr uint32_t w_first_taps = kW < w_chunk_cap ? kW : w_chunk_cap;

template <uint32_t n_cand, bool first>
ALWI void fold_w_pass(
    int32_t scalar, uint32_t n_rows, uint32_t w_start_rows = 0, int32_t iw0_scalar = 0, uint32_t tap0 = 0) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_pool_sfpu::fold_w_pass<n_cand, first>,
        0,
        VectorMode::None,
        scalar,
        n_rows,
        w_start_rows,
        iw0_scalar,
        tap0)));
}

// `n_rows`: the W-pooled tile's sfpi rows that hold outputs (row scope). `iw0_scalar`: tap 0's input column for the
// tile's output column 0 (32 JT sW - pL); the sfpi rows whose lanes start in the left padding take the W start.
ALWI void gather_fold_w_indexed(
    uint32_t tile0, uint32_t tap_step, int32_t scalar0, uint32_t n_rows, int32_t iw0_scalar) {
    uint32_t idx = tile0;
    for (uint32_t t = 0; t < w_first_taps; ++t, idx += tap_step) {
        gather_tap_to(cb_w_gather, idx, t);
    }
    // Output columns (tile rows) r < ceil(-iw0_scalar / sW) start in the padding: sfpi rows of whole row pairs.
    const uint32_t w_start_tile_rows = iw0_scalar < 0 ? (static_cast<uint32_t>(-iw0_scalar) + sW - 1) / sW : 0;
    const uint32_t w_start_rows = 2 * ((w_start_tile_rows + 1) / 2);
    fold_w_pass<w_first_taps - 1, true>(scalar0, n_rows, w_start_rows, iw0_scalar);
    if constexpr (kW > w_first_taps) {
        for (uint32_t t = w_first_taps; t < kW; t += 2, idx += 2 * tap_step) {
            // The previous pass still reads D2, D3: a srcA datacopy (FPU) must not overwrite them under the SFPU. (An
            // unpack-to-dest datacopy waits for the SFPU anyway.)
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            const int32_t scalar = scalar0 + static_cast<int32_t>(t * dW);
            gather_tap_to(cb_w_gather, idx, 2);
            if (t + 1 < kW) {
                gather_tap_to(cb_w_gather, idx + tap_step, 3);
                fold_w_pass<2, false>(scalar, n_rows, 0, 0, t);
            } else {
                fold_w_pass<1, false>(scalar, n_rows, 0, 0, t);
            }
        }
    }
}

// P3 of the packed index (Refinement 9): gather the n_taps >= 1 words tap_index(0 .. n_taps - 1) and fold them in
// order, a chunk per SFPU pass: the first chunk at D0 .. (as many as DEST's 32-bit slots hold), later chunks at D1 ..
// beside the state word (D0). The last pass leaves the value in D0 and the index in D1.
template <uint32_t n_cand, bool last>
ALWI void fold_h_packed_pass(uint32_t n_rows) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_pool_sfpu::fold_h_packed_pass<n_cand, last>, 0, VectorMode::None, n_rows)));
}

// 2-D: the tap count is kH, so the chunk sequence is known at compile time (only its passes are instantiated). Chunk
// from tap n: n == 0 gathers into D0 .., later chunks into D1 ...
template <uint32_t n, class TapIndex>
ALWI void gather_fold_h_packed_from(const TapIndex& tap_index, uint32_t n_rows) {
    constexpr uint32_t room = n == 0 ? kDestSlots32 : kDestSlots32 - 1;
    constexpr uint32_t m = kH - n < room ? kH - n : room;
    constexpr uint32_t slot0 = n == 0 ? 0 : 1;
    if constexpr (n > 0) {
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
    }
    for (uint32_t t = 0; t < m; ++t) {
        gather_tap_to(cb_h_gather, tap_index(n + t), slot0 + t);
    }
    fold_h_packed_pass<n == 0 ? m - 1 : m, n + m == kH>(n_rows);
    if constexpr (n + m < kH) {
        gather_fold_h_packed_from<n + m>(tap_index, n_rows);
    }
}

// 3-D (depth fold): n_taps = sections x kH at run time.
ALWI void fold_h_packed_pass_rt(uint32_t n_cand, bool last, uint32_t n_rows) {
    switch (n_cand + (last ? 4 : 0)) {
        case 0: fold_h_packed_pass<0, false>(n_rows); break;
        case 1: fold_h_packed_pass<1, false>(n_rows); break;
        case 2: fold_h_packed_pass<2, false>(n_rows); break;
        case 3: fold_h_packed_pass<3, false>(n_rows); break;
        case 4: fold_h_packed_pass<0, true>(n_rows); break;
        case 5: fold_h_packed_pass<1, true>(n_rows); break;
        case 6: fold_h_packed_pass<2, true>(n_rows); break;
        default: fold_h_packed_pass<3, true>(n_rows); break;
    }
}

template <class TapIndex>
ALWI void gather_fold_h_packed(uint32_t n_taps, const TapIndex& tap_index, uint32_t n_rows) {
    uint32_t m = n_taps < kDestSlots32 ? n_taps : kDestSlots32;
    for (uint32_t t = 0; t < m; ++t) {
        gather_tap_to(cb_h_gather, tap_index(t), t);
    }
    uint32_t n = m;
    fold_h_packed_pass_rt(m - 1, n == n_taps, n_rows);
    while (n < n_taps) {
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        m = n_taps - n < kDestSlots32 - 1 ? n_taps - n : kDestSlots32 - 1;
        for (uint32_t t = 0; t < m; ++t) {
            gather_tap_to(cb_h_gather, tap_index(n + t), 1 + t);
        }
        n += m;
        fold_h_packed_pass_rt(m, n == n_taps, n_rows);
    }
}

// P3 with indices: tap a's value (cb_wpool_rm) and index (cb_wpool_idx_rm) gathered with the same row offset.
ALWI void gather_fold_h_indexed_tap(uint32_t idx, uint32_t n, uint32_t n_rows) {
    gather_tap<2>(cb_h_gather, idx);
    gather_tap<3>(cb_h_idx_gather, idx);
    MATH((_llk_math_eltwise_unary_sfpu_params_(aten_pool_sfpu::fold_h_indexed, 0, VectorMode::None, n, n_rows)));
}

ALWI void gather_fold_h_indexed(uint32_t tile0, uint32_t tap_step, uint32_t n_rows) {
    gather_tap<0>(cb_h_gather, tile0);
    gather_tap<1>(cb_h_idx_gather, tile0);
    uint32_t idx = tile0;
    for (uint32_t a = 1; a < kH; ++a) {
        idx += tap_step;
        gather_fold_h_indexed_tap(idx, a, n_rows);
    }
}

// Depth fold with indices: gather_fold_sections' (e, a) order, each index tap from the same row offset (P2 put the
// section's depth into its indices).
ALWI void gather_fold_sections_indexed(uint32_t tile0, uint32_t tap_step, uint32_t n_sec, uint32_t n_rows) {
    gather_tap<0>(cb_h_gather, tile0);
    gather_tap<1>(cb_h_idx_gather, tile0);
    uint32_t n = 0;
    uint32_t sec = tile0;
    for (uint32_t e = 0; e < n_sec; ++e, sec += wpool_section_tiles) {
        uint32_t idx = sec;
        for (uint32_t a = 0; a < kH; ++a, idx += tap_step, ++n) {
            if (n > 0) {
                gather_fold_h_indexed_tap(idx, n, n_rows);
            }
        }
    }
}

ALWI void dest_remap_off_for_gather_pass() {
#ifdef ARCH_BLACKHOLE
    // P1/P2b's pack_untilize_dest_init enables the Blackhole DEST remap for strided untilize reads. The gather
    // passes run the stock tilize datacopy + SFPU + Tilize pack, which run with the remap off.
    MATH((llk_math_reconfig_remap(false)));
#endif
}

// MAX_BF16_IDX mixes bfloat16 CBs (x, cb_cols_rm, the values out) with Int32 ones; the pass inits do not reprogram
// data formats, so each pass switches the unpacker (srcA) and packer formats it needs. Compiled out elsewhere.
template <uint32_t old_src, uint32_t new_src, uint32_t old_pack, uint32_t new_pack>
ALWI void switch_formats() {
    if constexpr (mixed_formats) {
        reconfig_data_format_srca(old_src, new_src);
        pack_reconfig_data_format(old_pack, new_pack);
    }
}

// P3's per-tile switch between the values out (bfloat16) and the indices out (Int32) in MAX_BF16_IDX. The format
// reconfig re-derives the packer strides for PackMode::Default, whose face (z) stride is half the Tilize-mode one, so
// the Tilize-mode packer init is re-armed after it (without it, faces 2-3 of the index tile were read from tile rows
// 8-15; test_aten_pool_indices_debug.py). Compiled out when both outputs share a format.
template <uint32_t old_out, uint32_t new_out>
ALWI void switch_pack_tilize() {
    if constexpr (mixed_formats) {
        pack_reconfig_data_format(old_out, new_out);
        PACK((llk_pack_init<PackMode::Tilize, false /* zero_output */, true /* skip_addrmod_config */>(
            new_out, 1, cb_h_gather)));
    }
}

// The pass that ran before P1 (its formats are live): the previous block's P3, or (streaming) the previous step's P2,
// or (ragged W) the previous step's P1.
enum class Pass : uint32_t { Start, P1, P2, P3 };

// pack_untilize_dest at an explicit tile-row of `ocb`: rows tile_row .. tile_row + block_rt_dim - 1 of the RM buffer
// whose first row is at `base` (the CB write pointer at the block start, in the CB interface's 16-B units), column
// block block_c_index. Raw LLK (llk_pack_untilize_impl, with exactly the address and stride arguments llk_pack_untilize
// derives from the CB write pointer) instead of pack_untilize_dest: pack_untilize_dest writes only at the CB write
// pointer, but the streaming P1 writes column block k of every tile-row after the earlier steps' progress pushes moved
// that pointer.
// `dst_row` (with offset_rows): the first tile-row comes from DEST tiles dst_row * block_ct_dim .. (a later row of a
// DEST chunk packed on its own).
template <uint32_t block_ct_dim, uint32_t full_ct_dim, bool offset_rows = false>
ALWI void pack_untilize_dest_at(
    uint32_t ocb,
    uint32_t base,
    uint32_t tile_row,
    uint32_t block_rt_dim,
    uint32_t block_c_index,
    [[maybe_unused]] uint32_t dst_row = 0) {
    PACK(({
        const std::uint32_t output_id = get_output_id(ocb);
        const std::uint32_t row_stride = full_ct_dim * get_local_cb_interface(output_id).fifo_page_size;
        llk_pack_untilize_impl<block_ct_dim, full_ct_dim>(
            block_rt_dim,
            base + tile_row * row_stride - 1,  // as llk_pack_untilize: remove the header size added by the descriptor
            pack_src_format[output_id],
            pack_dst_format[output_id],
            row_stride,
            get_output_face_r_dim(output_id),
            get_output_num_faces(output_id),
            block_c_index,
            offset_rows ? dst_row * block_ct_dim : 0);
    }));
}

// Read batch k of a block: plane k / batches_per_plane, input tile rows h0 .. h0 + in_rows_per_batch - 1.
ALWI uint32_t batch_plane(uint32_t k) { return k / batches_per_plane; }
ALWI uint32_t batch_row0(uint32_t k) { return (k % batches_per_plane) * in_rows_per_batch; }

// P1 of read batches [k0, k1): every footprint tile of batch k, transposed, becomes 32 RM rows (one per input column)
// in column block h0 / in_rows_per_batch of its plane's cb_cols_rm section (width block_in_h_tiles tiles). The identity
// tile-rows (pre, ragged filler, post) are written whole, every column block, at the plane's first batch, so a later
// step writes only its data rows. The block's pages are reserved once; after each tile-row of a batch,
// in_rows_per_batch pages are pushed as a progress count (P2 waits on it), so by the block's last batch exactly
// cols_rm_pages are pushed, then alias group A's tail.
// `identity_sections` (identity_rows_once): sections 0 .. identity_sections - 1 hold their identity tile-rows from an
// earlier block of this core (0 otherwise).
ALWI void transpose_rows_step(
    const Block& b, uint32_t k0, uint32_t k1, uint32_t& cols_base, Pass prev, uint32_t identity_sections) {
    if constexpr (mixed_formats) {
        if (prev == Pass::P3) {
            switch_formats<cb_wpool_rm, cb_in_tiles, cb_out_tiles, cb_cols_rm>();
        } else if (prev == Pass::P2) {
            switch_formats<cb_cols_rm, cb_in_tiles, cb_wpool_tiles, cb_cols_rm>();
        }
    }
    transpose_init(cb_in_tiles);
    pack_untilize_dest_init<p1_block_ct, block_in_h_tiles>(cb_cols_rm);
    if constexpr (p1_sfpu) {
        edge_sfpu_init();
    }
    if (k0 == 0) {
        cb_reserve_back(cb_cols_rm, alias_pages);  // the block's bytes (the previous block popped them)
        PACK((cols_base = get_local_cb_interface(cb_cols_rm).fifo_wr_ptr));
    }
    constexpr uint32_t data_row0 = pre_tile_rows_w;
    const uint32_t data_row1 = pre_tile_rows_w + b.w.in_tiles;
    // The tensor's last input tile column: its transposed rows past W are x's tile padding (or stale L1 where the
    // reader trimmed the padding faces).
    [[maybe_unused]] const uint32_t mask_row =
        (mask_in_w && b.w.in_first + b.w.in_tiles == tensor_in_w_tiles) ? data_row1 - 1 : 0xFFFFFFFFu;
    {
        // Permanent zone, unpack thread: the step's starvation on the reader (its first batch landing), apart from
        // P1's work. The loop's own wait for that batch then returns at once (cb_wait_front is idempotent).
        MaybeDeviceZoneScope("P1_wait_in");
        const uint32_t p = batch_plane(k0);
        if (p < b.n_planes && batch_valid_rows(batch_row0(k0), b.h.in_tiles) > 0) {
            cb_wait_front(cb_in_tiles, batch_pages);
        }
    }
    for (uint32_t k = k0; k < k1; ++k) {
        const uint32_t p = batch_plane(k);
        const uint32_t h0 = batch_row0(k);
        const uint32_t n_valid = p < b.n_planes ? batch_valid_rows(h0, b.h.in_tiles) : 0;
        if (n_valid > 0) {
            cb_wait_front(cb_in_tiles, batch_pages);
        }
        // The identity tile-rows, every column block, at the plane's first batch (they are pushed as progress with
        // the data rows below).
        if constexpr (fill_identity_w) {
            if (h0 == 0 && p < b.n_planes && p >= identity_sections) {
#ifndef ATEN_POOL_SKIP_COMPUTE
                tile_regs_acquire();
                for (uint32_t t = 0; t < p1_block_ct; ++t) {
                    select_identity_rows<0>(t);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < block_cols_rm_tile_rows; ++r) {
                    if (r == data_row0) {
                        r = data_row1;  // the data rows
                        if (r == block_cols_rm_tile_rows) {
                            break;
                        }
                    }
                    for (uint32_t cb_blk = 0; cb_blk < block_in_h_tiles / p1_block_ct; ++cb_blk) {
                        pack_untilize_dest_at<p1_block_ct, block_in_h_tiles>(
                            cb_cols_rm, cols_base, p * block_cols_rm_tile_rows + r, 1, cb_blk);
                    }
                }
                tile_regs_release();
#endif
            }
        }
        // The data rows (input tile columns), a DEST chunk of tile-rows per acquire, packed and pushed a tile-row at a
        // time; the non-data rows are pushed as progress only.
        if constexpr (data_row0 > 0) {
            cb_push_back(cb_cols_rm, data_row0 * in_rows_per_batch);
        }
        for (uint32_t r0 = data_row0; r0 < data_row1; r0 += p1_rows_per_acq) {
            const uint32_t r1 = r0 + p1_rows_per_acq < data_row1 ? r0 + p1_rows_per_acq : data_row1;
#ifndef ATEN_POOL_SKIP_COMPUTE
            if (n_valid > 0) {
                for (uint32_t sb = 0; sb < in_rows_per_batch / p1_block_ct; ++sb) {
                    tile_regs_acquire();
                    for (uint32_t r = r0; r < r1; ++r) {
                        for (uint32_t t = 0; t < p1_block_ct; ++t) {
                            const uint32_t hr = sb * p1_block_ct + t;  // tile row within the batch
                            if (hr < n_valid) {
                                const uint32_t slot = (r - r0) * p1_block_ct + t;
                                transpose_tile(cb_in_tiles, hr * block_in_w_tiles + (r - data_row0), slot);
                                if constexpr (mask_in_w) {
                                    if (r == mask_row) {
                                        select_identity_rows<in_w_valid_rows>(slot);
                                    }
                                }
                            }  // else: a ragged tile row's column block, never gathered
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t r = r0; r < r1; ++r) {
                        pack_untilize_dest_at<p1_block_ct, block_in_h_tiles, true>(
                            cb_cols_rm,
                            cols_base,
                            p * block_cols_rm_tile_rows + r,
                            1,
                            (h0 + sb * p1_block_ct) / p1_block_ct,
                            r - r0);
                        if (sb + 1 == in_rows_per_batch / p1_block_ct) {
                            cb_push_back(cb_cols_rm, in_rows_per_batch);  // progress: tile-row r of batch k
                        }
                    }
                    tile_regs_release();
                }
            } else
#endif
            {
                cb_push_back(cb_cols_rm, (r1 - r0) * in_rows_per_batch);
            }
        }
        if (data_row1 < block_cols_rm_tile_rows) {
            cb_push_back(cb_cols_rm, (block_cols_rm_tile_rows - data_row1) * in_rows_per_batch);
        }
        if (n_valid > 0) {
            cb_pop_front(cb_in_tiles, batch_pages);
        }
    }
    if constexpr (alias_pages > cols_rm_pages) {
        if (k1 == batches_per_block) {
            cb_push_back(cb_cols_rm, alias_pages - cols_rm_pages);  // alias group A's tail
        }
    }
    pack_untilize_uninit(cb_cols_rm);
}

// cb_cols_rm progress P2 waits for before gathering output tile column jt of batch k: the batches before k, then batch
// k's tile-rows up to the last one jt's W gathers read (all 32 rows of the tile). P1 pushes a valid batch's progress a
// tile-row at a time.
ALWI uint32_t p2_progress_needed(const Block& b, uint32_t k, uint32_t jt) {
    const uint32_t last_row = static_cast<uint32_t>(b.w.row_base) + TILE * jt * sW + (TILE - 1) * sW + (kW - 1) * dW;
    const uint32_t rows = last_row / TILE + 1 < block_cols_rm_tile_rows ? last_row / TILE + 1 : block_cols_rm_tile_rows;
    return (k * block_cols_rm_tile_rows + rows) * in_rows_per_batch;
}

// P2 of read batches [k0, k1): W-pooled tile (k, jt, hr) folds the kW taps of output columns 32*jt .. 32*jt + 31 of the
// chunk over input tile row h0 + hr of batch k's plane; cb_wpool_tiles holds them in that order (output tile column
// major within a batch, so jt = 0 needs only the first columns of cb_cols_rm). With indices, its index tile goes to
// cb_wpool_idx_tiles in lockstep.
// Ragged W (Refinement 7): the taps are gathered from cb_cols_rs, the writer's re-strided copy of the whole block
// (P2 runs once per block, after P1's last step): output tile jt (m outputs) owns rows 32 kW jt .. of its section, tap
// b of its output r at row b m + r, so its taps start m rows apart and each reads 32 rows with pitch 1 (sW = 1).
ALWI void pool_w_step(const Block& b, uint32_t k0, uint32_t k1) {
    switch_formats<cb_in_tiles, cb_cols_rm, cb_cols_rm, cb_wpool_tiles>();
    dest_remap_off_for_gather_pass();
    tilize_init(cb_w_gather, sW * block_in_h_tiles, cb_wpool_tiles);
    fold_init();
    for (uint32_t k = k0; k < k1; ++k) {
        const uint32_t p = batch_plane(k);
        const uint32_t h0 = batch_row0(k);
        const uint32_t n_valid = p < b.n_planes ? batch_valid_rows(h0, b.h.in_tiles) : 0;
        for (uint32_t jt = 0; jt < block_out_w_tiles; ++jt) {
            const bool valid_jt = n_valid > 0 && jt < b.w.out_tiles;
            if (valid_jt) {
                if constexpr (ragged_w) {
                    cb_wait_front(cb_cols_rs, cols_rs_pages);  // the whole re-strided block
                } else {
                    cb_wait_front(cb_cols_rm, p2_progress_needed(b, k, jt));
                }
            }
            // Gather row of tap 0 of the tile's output 0, and the row distance between taps.
            [[maybe_unused]] const uint32_t row0 =
                ragged_w
                    ? (p * w_gather_section_rows + jt * kW) * TILE
                    : static_cast<uint32_t>(static_cast<int32_t>(p * block_cols_rm_tile_rows * TILE) + b.w.row_base) +
                          TILE * jt * sW;
            [[maybe_unused]] const uint32_t tap_step =
                (ragged_w ? tile_outputs(b.w.out_tile0 + jt, OW) : dW) * block_in_h_tiles;
            // Max with indices (Refinement 9): the SFPU row scope of the tensor's last output tile column (its rows are
            // output columns; those past OW are the output's padding) and tap 0's input column for output column 0.
            [[maybe_unused]] const uint32_t w_rows = out_valid_cols != 0 && b.w.out_tile0 + jt == tensor_out_w_tiles - 1
                                                         ? aten_pool_sfpu_rows(out_valid_cols)
                                                         : TILE;
            [[maybe_unused]] const int32_t iw0_scalar =
                static_cast<int32_t>(TILE * (b.w.out_tile0 + jt) * sW) - static_cast<int32_t>(pL);
            for (uint32_t hr = 0; hr < in_rows_per_batch; ++hr) {
                cb_reserve_back(cb_wpool_tiles, 1);
                if constexpr (idx_tiles) {
                    cb_reserve_back(cb_wpool_idx_tiles, 1);
                }
#ifndef ATEN_POOL_SKIP_COMPUTE
                if (valid_jt && hr < n_valid) {
                    const uint32_t ht = h0 + hr;
                    const uint32_t tile0 = row0 * block_in_h_tiles + ht;
                    tile_regs_acquire();
                    if constexpr (with_indices) {
                        // Tap 0's index offset: 32 HT W + 32 JT sW - pL (HT, JT absolute input row / output column
                        // tile); in 3-D plus the section's depth times H W (the index is flat in D H W). Ragged W: the
                        // tap number (0), and ragged_w_index adds 32 HT W [+ depth] and the bin starts.
                        int32_t row_scalar = static_cast<int32_t>(TILE * (b.h.in_first + ht) * W);
                        if constexpr (depth_fold) {
                            row_scalar += (b.d0 + static_cast<int32_t>(p * dD)) * static_cast<int32_t>(H * W);
                        }
                        const int32_t scalar0 = ragged_w ? 0
                                                         : row_scalar +
                                                               static_cast<int32_t>(TILE * (b.w.out_tile0 + jt) * sW) -
                                                               static_cast<int32_t>(pL);
                        gather_fold_w_indexed(tile0, tap_step, scalar0, w_rows, iw0_scalar);
                        if constexpr (ragged_w) {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                aten_pool_sfpu::ragged_w_index,
                                0,
                                VectorMode::None,
                                row_scalar,
                                TILE * (b.w.out_tile0 + jt))));
                        }
                    } else if constexpr (avg_mode) {
                        // The W sums of output columns 32 (out_tile0 + jt) + r (tile row r), times 1 / Dw.
                        gather_sum(
                            cb_w_gather,
                            kW,
                            [&](uint32_t b) { return tile0 + b * tap_step; },
                            FinishW{
                                TILE * (b.w.out_tile0 + jt),
                                1,
                                avg_full_bits_w,
                                out_valid_cols != 0 && b.w.out_tile0 + jt == tensor_out_w_tiles - 1});
                    } else if constexpr (batched_values) {
                        gather_fold_values<true>(
                            cb_w_gather, kW, [&](uint32_t t) { return tile0 + t * tap_step; }, w_rows);
                    } else {
                        gather_fold(cb_w_gather, tile0, tap_step, kW);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_wpool_tiles);
                    if constexpr (idx_tiles) {
                        pack_tile(1, cb_wpool_idx_tiles);
                    }
                    tile_regs_release();
                }
#endif
                cb_push_back(cb_wpool_tiles, 1);
                if constexpr (idx_tiles) {
                    cb_push_back(cb_wpool_idx_tiles, 1);
                }
            }
        }
    }
    tilize_uninit(cb_w_gather, cb_wpool_tiles);
}

// P2b: each row of W-pooled tiles (fixed ht, every jt), transposed, becomes 32 RM rows (one per input row) of width
// block_out_w_tiles tiles. cb_wpool_tiles holds the block in P2's order (batch, jt, row in batch). With indices, the
// index tiles go the same way into cb_wpool_idx_rm, which mirrors cb_wpool_rm's page layout (its own allocation, so no
// alias tail).
ALWI void transpose_wpool_block(const Block& b, uint32_t identity_sections) {
    constexpr uint32_t wpool_tiles = block_planes * block_out_w_tiles * block_in_h_tiles;
    switch_formats<cb_cols_rm, cb_wpool_tiles, cb_wpool_tiles, cb_wpool_rm>();
    transpose_init(cb_wpool_tiles);
    pack_untilize_dest_init<p2b_block_ct, block_out_w_tiles>(cb_wpool_rm);
    if constexpr (p2b_sfpu) {
        edge_sfpu_init();
    }
    uint32_t unwritten = 0;
    auto flush_unwritten = [&]() {
        push_unwritten(cb_wpool_rm, unwritten);
        if constexpr (idx_tiles) {
            push_unwritten(cb_wpool_idx_rm, unwritten);
        }
        unwritten = 0;
    };
    // One RM tile-row of `src` transposed into `dst`: the W-pooled tiles base + jt * in_rows_per_batch, every jt.
    auto transpose_row = [&](uint32_t src, uint32_t dst, uint32_t base, bool mask_rows) {
        cb_reserve_back(dst, block_out_w_tiles);
#ifndef ATEN_POOL_SKIP_COMPUTE
        for (uint32_t sb = 0; sb < block_out_w_tiles / p2b_block_ct; ++sb) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < p2b_block_ct; ++t) {
                transpose_tile(src, base + (sb * p2b_block_ct + t) * in_rows_per_batch, t);
                if constexpr (mask_in_h) {
                    if (mask_rows) {
                        select_identity_rows<in_h_valid_rows>(t);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<p2b_block_ct, block_out_w_tiles>(dst, 1, sb);
            tile_regs_release();
        }
#endif
        cb_push_back(dst, block_out_w_tiles);
    };
    for (uint32_t p = 0; p < block_planes; ++p) {
        if (fill_identity_h && p < b.n_planes) {
            flush_unwritten();
            push_identity_rows<p2b_block_ct, block_out_w_tiles>(
                cb_wpool_rm, pre_tile_rows_h, idx_tiles, cb_wpool_idx_rm, p < identity_sections);
        } else {
            unwritten += pre_tile_rows_h * block_out_w_tiles;
        }
        for (uint32_t ht = 0; ht < block_in_h_tiles; ++ht) {
            if (p < b.n_planes && ht < b.h.in_tiles) {
                flush_unwritten();
                // The tensor's last input tile row: its transposed rows past H are x's tile padding (or stale L1 where
                // the reader trimmed the padding faces). An index under an identity value is never selected, so the
                // index rows need no mask.
                const bool mask_rows = mask_in_h && b.h.in_first + ht == tensor_in_h_tiles - 1;
                const uint32_t k = p * batches_per_plane + ht / in_rows_per_batch;
                const uint32_t base = k * in_rows_per_batch * block_out_w_tiles + ht % in_rows_per_batch;
                // Only this row's W-pooled tiles (the last is jt = block_out_w_tiles - 1): P2b starts while P2 still
                // folds the later ones.
                const uint32_t need = base + (block_out_w_tiles - 1) * in_rows_per_batch + 1;
                cb_wait_front(cb_wpool_tiles, need);
                if constexpr (idx_tiles) {
                    cb_wait_front(cb_wpool_idx_tiles, need);
                }
                transpose_row(cb_wpool_tiles, cb_wpool_rm, base, mask_rows);
                if constexpr (idx_tiles) {
                    transpose_row(cb_wpool_idx_tiles, cb_wpool_idx_rm, base, false);
                }
            } else if (!fill_identity_h || p >= b.n_planes) {
                unwritten += block_out_w_tiles;  // with fill_identity_h, a valid plane's filler rows follow below
            }
        }
        if (fill_identity_h && p < b.n_planes) {
            push_identity_rows<p2b_block_ct, block_out_w_tiles>(
                cb_wpool_rm,
                block_in_h_tiles - b.h.in_tiles + post_tile_rows_h,
                idx_tiles,
                cb_wpool_idx_rm,
                p < identity_sections);
        } else {
            unwritten += post_tile_rows_h * block_out_w_tiles;
        }
    }
    push_unwritten(cb_wpool_rm, unwritten + (alias_pages_wpool - wpool_rm_pages));
    if constexpr (idx_tiles) {
        push_unwritten(cb_wpool_idx_rm, unwritten);
    }
    cb_wait_front(cb_wpool_tiles, wpool_tiles);  // every W-pooled tile (ragged ones pushed unwritten), before the pop
    cb_pop_front(cb_wpool_tiles, wpool_tiles);
    if constexpr (idx_tiles) {
        cb_wait_front(cb_wpool_idx_tiles, wpool_tiles);
        cb_pop_front(cb_wpool_idx_tiles, wpool_tiles);
    }
    pack_untilize_uninit(cb_wpool_rm);
}

// P3 finalize of output tile (IT, JT) in DEST: the START fix-up (indices), then the output padding (values and
// indices) becomes 0. `depth_start` (3-D): the window's depth start moved past the depth padding. `no_taps` (3-D): no
// tap was folded (the tile is the identity), so every output needs its start index.
ALWI void finalize_output(
    uint32_t IT,
    uint32_t JT,
    bool pad_rows,
    bool pad_cols,
    [[maybe_unused]] int32_t depth_start,
    [[maybe_unused]] bool no_taps = false) {
    // Adaptive pools (Refinement 7): every bin starts inside x, so an output no tap replaced keeps its first tap's
    // index, the bin start (torch's start index): no fix-up (its uniform-window formula would be wrong on a ragged
    // axis).
    if constexpr (with_indices && !adaptive) {
        const int32_t row_scalar = static_cast<int32_t>(TILE * IT * sH) - static_cast<int32_t>(pT);
        const int32_t col_scalar = static_cast<int32_t>(TILE * JT * sW) - static_cast<int32_t>(pL);
        const bool needs_h_start = pT > 0 && row_scalar < 0;
        const bool needs_w_start = pL > 0 && col_scalar < 0;
        // Refinement 9: the row pairs holding an output whose H tap 0 is padding (tile rows r < ceil(-row_scalar /
        // sH)); P2 gave every W-padding tap 0 its start index.
        const uint32_t h_start_rows = needs_h_start ? (static_cast<uint32_t>(-row_scalar) + sH - 1) / sH : 0;
        const uint32_t q_end = no_taps ? 16 : (h_start_rows + 1) / 2;
        const int32_t depth_scalar = depth_fold ? depth_start * static_cast<int32_t>(H * W) : 0;
        if (q_end > 0) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_pool_sfpu::start_fixup,
                0,
                VectorMode::None,
                row_scalar,
                col_scalar,
                needs_h_start,
                needs_w_start,
                depth_scalar,
                q_end < 16 ? q_end : 16)));
        }
    }
    if constexpr (mask_out) {
        if constexpr (out_valid_rows != 0 && out_valid_cols != 0) {
            if (pad_rows && pad_cols) {
                zero_output_padding<true, true>();
            } else if (pad_rows) {
                zero_output_padding<true, false>();
            } else if (pad_cols) {
                zero_output_padding<false, true>();
            }
        } else if constexpr (out_valid_rows != 0) {
            if (pad_rows) {
                zero_output_padding<true, false>();
            }
        } else {
            if (pad_cols) {
                zero_output_padding<false, true>();
            }
        }
    }
}

// P3: output tile (q, it, jt) folds the kH taps of output rows 32*it .. 32*it + 31 of the band: 2-D, of section q;
// 3-D (depth fold), of every section of the block in turn (the block's one output plane).
// Ragged H (Refinement 7): the taps are gathered from cb_wpool_rs (and cb_wpool_idx_rs), the writer's re-strided copy
// of the whole block: output tile row it (m outputs) owns rows 32 kH it .. of its section, tap a of its output r at row
// a m + r (pitch sH = 1, taps m rows apart).
ALWI void pool_h_block(const Block& b) {
    switch_formats<cb_wpool_tiles, cb_wpool_rm, cb_wpool_rm, cb_out_tiles>();
    dest_remap_off_for_gather_pass();
    tilize_init(cb_h_gather, sH * block_out_w_tiles, cb_out_tiles);
    fold_init(true);
    if constexpr (ragged_h) {
        cb_wait_front(cb_wpool_rs, wpool_rs_pages);
        if constexpr (with_indices) {
            cb_wait_front(cb_wpool_idx_rs, wpool_rs_pages);
        }
    }
    // Avg: the depth divisor of the block's output plane (3-D: one per block) joins the H factor.
    [[maybe_unused]] uint32_t avg_mult = 1;
    [[maybe_unused]] uint32_t avg_full_bits_h = has_divisor_override ? override_recip_bits : 0;
    if constexpr (avg_mode && !has_divisor_override) {
        if constexpr (depth_fold) {
            avg_mult = AvgAxisD::divisor(b.out_plane0 % OD);
        }
        avg_full_bits_h = recip_bits(kH * avg_mult);
    }
    for (uint32_t p = 0; p < b.n_out_planes; ++p) {
        // The sections output plane p folds: 2-D, section p; 3-D, sections 0 .. n_planes - 1 (none: the identity).
        [[maybe_unused]] const uint32_t n_sec = depth_fold ? b.n_planes : 1;
        const uint32_t last_sec = depth_fold ? (b.n_planes > 0 ? b.n_planes - 1 : 0) : p;
        const int32_t plane_row0 =
            static_cast<int32_t>((depth_fold ? 0 : p) * h_gather_section_rows * TILE) + b.h.row_base;
        // Refinement 9: the block's output tiles row-major from tile out_rotation(...) on, cyclically (the writer's
        // order), so the cores writing their planes' tiles at once spread over the DRAM banks.
        const uint32_t n_tiles = b.h.out_tiles * b.w.out_tiles;
        const uint32_t rot = out_rotation(b.out_plane0 + p, n_tiles);
        uint32_t it = rot / b.w.out_tiles;
        uint32_t jt = rot % b.w.out_tiles;
        for (uint32_t k = 0; k < n_tiles; ++k) {
            // Only the tile-rows output tile row `it`'s H gathers read (all 32 rows of the tile) in its last section:
            // P3 starts while P2b still packs the later rows. (Ragged H: the whole copy, waited for above.)
            if (!ragged_h && (!depth_fold || n_sec > 0)) {
                const uint32_t last_row =
                    static_cast<uint32_t>(b.h.row_base) + TILE * it * sH + (TILE - 1) * sH + (kH - 1) * dH;
                const uint32_t rows =
                    last_row / TILE + 1 < block_wpool_rm_tile_rows ? last_row / TILE + 1 : block_wpool_rm_tile_rows;
                const uint32_t need = (last_sec * block_wpool_rm_tile_rows + rows) * block_out_w_tiles;
                cb_wait_front(cb_wpool_rm, need);
                if constexpr (idx_tiles) {
                    cb_wait_front(cb_wpool_idx_rm, need);
                }
            }
            [[maybe_unused]] const uint32_t row0 = static_cast<uint32_t>(plane_row0) + TILE * it * (ragged_h ? kH : sH);
            // Tile-index distance between taps: dH rows, or (ragged H) the tile row's output count.
            [[maybe_unused]] const uint32_t tap_step =
                (ragged_h ? tile_outputs(b.h.out_tile0 + it, OH) : dH) * block_out_w_tiles;
            // The tensor's last output tile row / column carries the output's tile padding.
            [[maybe_unused]] const bool pad_rows = out_valid_rows != 0 && b.h.out_tile0 + it == tensor_out_h_tiles - 1;
            // Packed index (Refinement 9): the fold's SFPU row scope (the last output tile row's rows past OH are the
            // output's padding, zeroed by finalize_output).
            [[maybe_unused]] const uint32_t h_rows = pad_rows ? aten_pool_sfpu_rows(out_valid_rows) : TILE;
            {
                [[maybe_unused]] const bool pad_cols =
                    out_valid_cols != 0 && b.w.out_tile0 + jt == tensor_out_w_tiles - 1;
                cb_reserve_back(cb_out_tiles, 1);
                if constexpr (with_indices) {
                    cb_reserve_back(cb_out_idx_tiles, 1);
                }
#ifndef ATEN_POOL_SKIP_COMPUTE
                tile_regs_acquire();
                const uint32_t tile0 = row0 * block_out_w_tiles + jt;
                if constexpr (depth_fold) {
                    if (n_sec == 0) {
                        // No depth tap inside x: the identity (-inf; avg: 0), indexed by the START fix-up below.
                        select_identity_rows<0>(0);
                    } else if constexpr (packed_index) {
                        // Tap n = (section e, H tap a), in (e, a) order.
                        gather_fold_h_packed(
                            n_sec * kH,
                            [&](uint32_t n) { return tile0 + (n / kH) * wpool_section_tiles + (n % kH) * tap_step; },
                            h_rows);
                    } else if constexpr (with_indices) {
                        gather_fold_sections_indexed(tile0, tap_step, n_sec, nk_fold || raw_int ? h_rows : TILE);
                    } else if constexpr (avg_mode) {
                        // Tap n = (section e, H tap a), in (e, a) order; times 1 / (Dh Dd) and rounded (AVG_BF16).
                        gather_sum(
                            cb_h_gather,
                            n_sec * kH,
                            [&](uint32_t n) { return tile0 + (n / kH) * wpool_section_tiles + (n % kH) * tap_step; },
                            FinishH{TILE * (b.h.out_tile0 + it), avg_mult, avg_full_bits_h, pad_rows});
                    } else if constexpr (batched_values) {
                        gather_fold_values<false>(
                            cb_h_gather,
                            n_sec * kH,
                            [&](uint32_t n) { return tile0 + (n / kH) * wpool_section_tiles + (n % kH) * tap_step; },
                            h_rows);
                    } else {
                        gather_fold_sections(tile0, tap_step, n_sec);
                    }
                } else if constexpr (packed_index) {
                    gather_fold_h_packed_from<0>([&](uint32_t a) { return tile0 + a * tap_step; }, h_rows);
                } else if constexpr (with_indices) {
                    gather_fold_h_indexed(tile0, tap_step, nk_fold || raw_int ? h_rows : TILE);
                } else if constexpr (avg_mode) {
                    // Output rows 32 (out_tile0 + it) + r (tile row r), times 1 / Dh and rounded (AVG_BF16).
                    gather_sum(
                        cb_h_gather,
                        kH,
                        [&](uint32_t a) { return tile0 + a * tap_step; },
                        FinishH{TILE * (b.h.out_tile0 + it), avg_mult, avg_full_bits_h, pad_rows});
                } else if constexpr (batched_values) {
                    gather_fold_values<false>(
                        cb_h_gather, kH, [&](uint32_t a) { return tile0 + a * tap_step; }, h_rows);
                } else {
                    gather_fold(cb_h_gather, tile0, tap_step, kH);
                }
                finalize_output(
                    b.h.out_tile0 + it, b.w.out_tile0 + jt, pad_rows, pad_cols, b.d0, depth_fold && n_sec == 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out_tiles);
                if constexpr (with_indices) {
                    switch_pack_tilize<cb_out_tiles, cb_out_idx_tiles>();  // MAX_BF16_IDX: bfloat16 -> Int32
                    pack_tile(1, cb_out_idx_tiles);
                    switch_pack_tilize<cb_out_idx_tiles, cb_out_tiles>();
                }
                tile_regs_release();
#endif
                cb_push_back(cb_out_tiles, 1);
                if constexpr (with_indices) {
                    cb_push_back(cb_out_idx_tiles, 1);
                }
            }
            if (++jt == b.w.out_tiles) {
                jt = 0;
                if (++it == b.h.out_tiles) {
                    it = 0;
                }
            }
        }
    }
    if constexpr (ragged_h) {  // the writer released cb_wpool_rm (and cb_wpool_idx_rm) after its copy
        cb_pop_front(cb_wpool_rs, wpool_rs_pages);
        if constexpr (with_indices) {
            cb_pop_front(cb_wpool_idx_rs, wpool_rs_pages);
        }
    } else {
        cb_wait_front(cb_wpool_rm, alias_pages_wpool);  // the block's rows and the alias tail, before the pop
        cb_pop_front(cb_wpool_rm, alias_pages_wpool);
        if constexpr (idx_tiles) {
            cb_wait_front(cb_wpool_idx_rm, wpool_rm_pages);
            cb_pop_front(cb_wpool_idx_rm, wpool_rm_pages);
        }
    }
    tilize_uninit(cb_h_gather, cb_out_tiles);
}

// ---- global window (Refinement 8) ----
// The divisor of a whole-plane window: H W (adaptive o = 1, or avg with k = n, p = 0: no padding, no overhang), or the
// override's reciprocal.
constexpr uint32_t gw_scale_bits = has_divisor_override ? override_recip_bits : recip_bits(global_window ? H * W : 1);

// The block operation `average_plane_slots` as an eltwise_chain element (DEST only, slot D0): a raw SFPI pass, since
// no kernel_lib element reduces within a tile's lanes (the reduce helper's FPU path would multiply x's +inf column
// padding by a 0 scaler: NaN; masking needs a selection). Its init: the SFPU's config / ADDR_MOD_7 (fill_tile_init, as
// the other raw-SFPI passes here) and the RNE constants.
struct AveragePlaneSlots : compute_kernel_lib::UnaryOp<AveragePlaneSlots, Dst::D0> {
    static ALWI void init() {
        fill_tile_init();
        if constexpr (avg_round) {
            MATH((aten_pool_sfpu::init_round_constants()));
        }
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_pool_sfpu::global_avg_sum<gw_scale_bits, avg_round>, slot_offset, VectorMode::None)));
    }
};

// Regime global_window: per block (packed tile of plane slots), copy it to DEST, average every slot, pack the values
// tile. The chain owns the CB lifecycle (one tile per block both sides), the DEST window and the copy / pack inits.
ALWI void global_window_main(uint32_t num_planes) {
    compute_kernel_hw_startup(cb_gw_plane_slots, cb_gw_values);
    DataflowBuffer slots(cb_gw_plane_slots);
    DataflowBuffer values(cb_gw_values);
    MaybeDeviceZoneScope("GW_compute");  // the whole chain: its CB waits (unpack) and space waits (pack) included
    compute_kernel_lib::eltwise_chain(
        compute_kernel_lib::IterationShape::tiles(div_up(num_planes, gw_planes_per_tile)),
        compute_kernel_lib::CopyTile<compute_kernel_lib::input(cb_gw_plane_slots)>{slots},
        AveragePlaneSlots{},
        compute_kernel_lib::PackTile<compute_kernel_lib::output(cb_gw_values)>{values});
}

}  // namespace

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(core_rt::UNIT_START);
    const uint32_t num_blocks = get_arg_val<uint32_t>(core_rt::NUM_UNITS);
    const uint32_t unit_stride =
        get_arg_val<uint32_t>(core_rt::UNIT_STRIDE);  // units between this core's blocks (Refinement 6)
    if constexpr (global_window) {                    // Refinement 8: units are planes
        global_window_main(num_blocks);
        return;
    }

    compute_kernel_hw_startup(cb_in_tiles, cb_cols_rm);

    // Streaming: one step per read batch (P1, then P2 of its W-pooled tiles, while the next batches are on the wire);
    // otherwise one step per block (each pass once per block, its inits amortized over the block's planes).
    constexpr uint32_t step_batches = streaming ? 1 : batches_per_block;
    uint32_t cols_base = 0;  // pack thread: cb_cols_rm's write pointer at the block start
    Pass prev = Pass::Start;
    // identity_rows_once: the sections whose identity tile-rows (cb_cols_rm and cb_wpool_rm) an earlier block packed.
    // The host enables it only when every block's footprint is the same, so those rows are the same in every block.
    uint32_t identity_sections = 0;
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const Block b = decode_block(unit_start + blk * unit_stride);
        for (uint32_t k0 = 0; k0 < batches_per_block; k0 += step_batches) {
            const uint32_t k1 = k0 + step_batches;
            {
                MaybeDeviceZoneScope("P1");
                transpose_rows_step(b, k0, k1, cols_base, prev, identity_sections);
            }
            if constexpr (!ragged_w) {
                MaybeDeviceZoneScope("P2");
                pool_w_step(b, k0, k1);
                prev = Pass::P2;
            } else {
                prev = Pass::P1;
            }
        }
        if constexpr (ragged_w) {
            // Ragged W (Refinement 7): P1 streams per read batch as above, but P2 reads the writer's re-strided copy,
            // which needs all of P1's rows, so P2 runs once per block, over every batch, after the last P1 step.
            MaybeDeviceZoneScope("P2");
            pool_w_step(b, 0, batches_per_block);
            prev = Pass::P2;
        }
        // Every W tap of the block is folded: release cb_cols_rm (with alias group A its bytes pass to cb_wpool_rm).
        // Ragged W (Refinement 7): P2 read the re-strided copy; the writer released cb_cols_rm after copying it.
        if constexpr (ragged_w) {
            cb_wait_front(cb_cols_rs, cols_rs_pages);
            cb_pop_front(cb_cols_rs, cols_rs_pages);
        } else {
            cb_wait_front(cb_cols_rm, alias_pages);
            cb_pop_front(cb_cols_rm, alias_pages);
        }
        {
            MaybeDeviceZoneScope("P2b");
            transpose_wpool_block(b, identity_sections);
        }
        {
            MaybeDeviceZoneScope("P3");
            pool_h_block(b);
        }
        prev = Pass::P3;
        if constexpr (identity_rows_once) {
            identity_sections = b.n_planes > identity_sections ? b.n_planes : identity_sections;
        }
    }
}
