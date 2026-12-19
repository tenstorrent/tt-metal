// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_norm compute.
//
// Per block:
//   accumulate_moments  : [RM: tilize] -> per channel tile, elementwise fp32 DEST accumulators S += x - k and
//                         Q += x*(x - k) over every tile row of the window, one SFPU column collapse at the end
//                         (moments_rows, raw LLK), then the fp32 shift correction Q2 = Q + (-k)*S per lane
//                         -> S1' = Sigma (x - k), Q2 = Sigma (x - k)^2 in the chan CBs; EXACT_MOMENTS: each lane
//                         split into a tf32-exact hi (row 0) + lo (row PARTIAL_LO_ROW) so no matmul truncates it
//   collapse            : matmul(chan row [1 x W], map [W x 1]) -> 2 local partial tiles; EXACT_MOMENTS: row 0 =
//                         group lanes' hi, row PARTIAL_LO_ROW their lo, the post-compute re-splits row 0 and moves
//                         lo to row 1 (GATHER_ROWS 2) or folds lo into row 0 (1)
//   combine (root)      : finalize_raw (raw LLK): k into DEST 2 before the gather wait, then the sender sum of the
//                         gathered [R x 2] (GATHER_ROWS rows per sender: 2 = hi, lo): EXACT_MOMENTS copies k and the
//                         tiles to DEST and adds every row in fp32 on the SFPU (sender_sum_*); otherwise (-1 tile) x
//                         [k row; zeros] and (-1 tile) x gathered -> [-S1', -Q2, -k]; either finalized in the same DEST
//                         window (raw SFPU) -> [rstd, (mean*rstd | mean'*rstd)] (stats page 1: rows
//                         0..15 mean*rstd, rows 16..31 mean'*rstd, mean' = mean - k)
//   expand              : two matmuls against the reader's gamma map (+ beta map), raw LLK (expand_matmul), in0
//                         read from dfb::group_stats = [rstd, mean*rstd | mean'*rstd, e] (e = 1.0, written once by the
//                         writer): a = rstd x gmap, b' = mean*rstd*gamma - beta (rows 0..15) and b'' =
//                         mean'*rstd*gamma - beta (rows 16..31), per channel; no affine: the group map, transposed
//   normalize           : per chunk, folded y = x*a - b': DEST seeded with 0 - b' (raw LLK, one unpacker context per
//                         DEST window), then DEST += x*a (ELWMUL, srcB a row broadcast); or, when centred_gate
//                         fires (|mean|*rstd > 4; Float32: unless the pilot sits far from its group mean),
//                         centred y = (x - k)*a - b'' (centred_window); resident chunks
//                         first; sharded RM packs untilized straight into the output shard (pack_untilize_dest)
// Shift k: per group, the median of x[image row PILOT_ROW (interleaved: row 0 of the middle tile row; sharded: 0), c]
// over the group's first, middle and last channel c (reader extract_kv), identical on every core of a unit, so the
// shifted sums combine with no correction. With mean' = S1'/n and Q2 = Sigma (x - k)^2 (fp32, per lane, before any tf32
// truncation),
//   var = Q2/n - mean'^2,
// whose operands carry no |k| factor (the form T2/n - mean'*(mean' + k), T2 = Sigma x*(x - k), loses
// 2^-11 * |k| * |mean - k| to the tf32 collapse). Q2 / n ~ var + mean'^2 still cancels
// by (var + mean'^2) / var for a pilot far from its group mean, so the moments (EXACT_MOMENTS) cross both matmuls
// as hi + lo (split_hi_lo_vector): ~2^-20 instead of 2^-10 of themselves. A pilot sample can sit tens of std
// from its group mean on any input dtype (a conv output's image row 0 is the border), where a 2^-10 combine leaves
// even a bf16 output's variance tens of percent off, or negative. The pilot (-k rows,
// dfb::pilot_rows) is held through pass 2 for the centred normalize.
// Float32 input with SFPU_SHIFT: x never crosses srcA before the shift. It is copied to DEST as fp32 (dfb::input_f32),
// the SFPU forms x - k (pass 1: S, Q directly, no shift correction; pass 2: step A of the centred normalize, unless
// centred_gate picks the folded form); the pilot rows and the group shift then carry k as Float32
// (fp32_moments_group).
// Every helper keeps its default INPUT_AND_OUTPUT data-format reconfig; the one boot is the matmul
// contract compute_kernel_hw_startup<SrcOrder::Reverse>.

// Debug builds only (watcher / LLK asserts, i.e. --dev): the asserts inflate TRISC text, and GCC's IPA
// constant-propagation clones of the per-chunk wrappers then overflow the 70 688 B kernel-config ring on the RM
// binary (measured up to 3.5 KB over). Production builds keep the clones: measured faster (sharded TILE
// vae_16384x512 70.0 us vs 78.0 us without them).
#if defined(WATCHER_ENABLED) || defined(WATCHER_NOINLINE) || defined(ENABLE_LLK_ASSERT)
#pragma GCC optimize("no-ipa-cp-clone")
#endif
#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "vendor/gn_matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"
#include "vendor/gn_perf_instrumentation.hpp"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/groupnorm_args.hpp"
#ifdef TRISC_MATH
#include "ckernel_sfpu_sqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#endif

using namespace compute_kernel_lib;
using namespace gn_kernel_lib;

namespace {
namespace gn_args = ::groupnorm_kernel_args;
// Dataflow buffers that need more than their name (all are dfb::<name>, groupnorm_args.hpp):
// dfb::stats_export (GN_STATS_OUT, root): [mean, rstd] per image in the stats dtype, for the writer's export.
// dfb::neg_one is a constant -1 (bf16, generated here once), the root finalize's in0 (-k, -S) on the FPU path.
// The input ring: one allocation, two FIFO views pushed in lockstep (alias group A). Pass 1 consumes every
// chunk through dfb::input_tiles; dfb::input_keep drops the streamed head chunks during pass 1 and holds the
// resident tail for pass 2, followed by the re-read head - exactly the pass-2 order.
// Float32 input only: a third view of the same ring, configured UnpackToDestFp32, so copy_tile puts x in DEST as fp32
// (srcA would hold it as tf32). It is never waited, pushed or popped: f32_view_at points it at the walked view.
// Sharded RM (alias group F): partial / image-mixed tile rows staged k-filled by the reader (tilized
// in pass 1), and their normalized rows (untilized in pass 2, copied back to the output shard by the writer).
// DRAM interleaved output split across both DM RISCs: per pass-2 chunk the packer takes whichever output CB has a free
// chunk slot - the writer's dfb::output_tiles first, else the reader's dfb::output_b - and names the chunk's pass-2
// index on that consumer's sequence CB (one 16 B uint32 page per chunk; OUT_SEQ_END closes the block). Each RISC writes
// its share on its own NoC, so a core whose writer NoC is congested hands the excess to the reader's NoC.
constexpr uint32_t OUT_SEQ_END = gn_args::OUT_SEQ_END;

constexpr uint32_t W = get_arg(args::w);
constexpr uint32_t CHUNK_HT = get_arg(args::chunk_ht);
constexpr bool IS_RM = get_arg(args::is_rm) != 0;
constexpr bool HAS_GAMMA = get_arg(args::has_gamma) != 0;
constexpr bool HAS_BETA = get_arg(args::has_beta) != 0;
constexpr uint32_t R = get_arg(args::r);
// The input / output are L1 shards backing their CBs (TILE: the input ring and dfb::output_tiles; RM: dfb::input_rm
// and dfb::output_rm). Sharded RM untilizes each normalized chunk into the output shard.
constexpr bool SHARDED = get_arg(args::sharded) != 0;
constexpr bool UNTILIZE_OUT = SHARDED && IS_RM;
// Images per statistic unit (sharded: an image band of the grid; interleaved: 1). dfb::group_stats holds
// [rstd, mean*rstd] per image, then e.
constexpr uint32_t NU = get_arg(args::nu);
constexpr uint32_t P = get_arg(args::map_period);  // MAP_PERIOD: channels per slice period (sharded: shard width)
// Sharded RM with a padded last core column, or an interleaved C % 32 != 0 input (its last column
// slice is partial): lanes past the slice's valid channels are zeroed after the column collapse (shard padding bytes,
// TILE padding and never-read RM lanes are not data, possibly not finite: a lane select, not a multiply).
constexpr bool COL_MASK = get_arg(args::col_mask) != 0;
constexpr bool HAS_STAGE = get_arg(args::has_stage) != 0;
// Sharded, fully resident: the core's shard is walked as op words (RM core ops / TILE segments), one
// statistic set per image segment.
constexpr bool OPS = get_arg(args::ops_path) != 0;
// Sharded RM, partial residency: the chunks a full shard holds. dfb::input_rm / output_rm span the whole shard, so a
// shorter core steps both over the rows past its data before the pass-2 re-reads wrap to the shard's head.
constexpr uint32_t SHARD_CHUNKS = get_arg(args::shard_chunks);
// Interleaved: column slices per image; the last one holds VC_LAST valid channels (P when aligned).
constexpr uint32_t GX = get_arg(args::gx);
constexpr uint32_t VC_LAST = get_arg(args::vc_last);
// Gathered rows per sender (the plan's gather_rows; the writer's gather_rows_per_core). 2: the partial travels as hi +
// lo rows (exact sender sum); 1 (only plans the extra gathered rows would push off L1): lo folds back into the sums
// row, which the root's sender sum reads as tf32 (one truncation stage, the collapse stays exact).
constexpr uint32_t GATHER_ROWS = get_arg(args::gather_rows);
static_assert(GATHER_ROWS == 1 || GATHER_ROWS == 2, "gather rows per sender: 1 or 2");
// The exact moment combine (plan.exact_moments, every input dtype). 1: the per-channel moments are split
// hi / lo before the collapse (moments_finish_sfpu) and the collapse post-compute re-splits (GATHER_ROWS 2) or folds
// (1) its partial. 0: neither - both matmuls read the moments as tf32.
constexpr bool EXACT_MOMENTS = get_arg(args::exact_moments) != 0;
static_assert(GATHER_ROWS == 1 || EXACT_MOMENTS, "the hi / lo gathered pair needs the exact moments");
// The SFPU shift (plan.sfpu_shift, a Float32 input's default) keeps x off srcA until it is shifted
// (fp32_moments_walk, centred_window): srcA holds a Float32 x as tf32, which biases the moments by
// ~2^-11 * |mean| * |mean - k| and floors the normalize at ~ulp_tf32(|mean|) / std. 0 on Float32 only where its
// Float32 pilot rows miss L1 (planner solve_uncached): the FPU shift then runs, with that floor.
constexpr bool SFPU_SHIFT = get_arg(args::sfpu_shift) != 0;
static_assert(!SFPU_SHIFT || EXACT_MOMENTS, "the SFPU shift runs on Float32 input, with the exact moments");
// Gathered rows per image (gather_rows x unit cores): the rows the root's sender sum reads.
constexpr uint32_t GATHERED_ROWS = get_arg(args::gathered_rows);
static_assert(GATHERED_ROWS >= 1 && GATHERED_ROWS <= 32 * R, "gathered rows: 1 .. 32 per tile");
constexpr uint32_t OP_ROWS = gn_args::OP_ROWS;
constexpr uint32_t OP_STAGED = gn_args::OP_STAGED;
constexpr uint32_t OP_SEG_END = gn_args::OP_SEG_END;
constexpr uint32_t OP_SKIP = gn_args::OP_SKIP;
constexpr uint32_t OP_PAD_END = gn_args::OP_PAD_END;
// TILE sharded with H*W % 32 != 0: the valid rows of each image's last tile row (0: tile-aligned images). Its rows
// PAD_HR..31 hold the tensor's padding (not data, possibly not finite), so pass 1 keeps them out of the moments of the
// segment flagged OP_PAD_END (moments_walk_pad_end, fp32_moments_walk_pad_end). Pass 2 normalizes them like any row
// (the output's padding is unspecified). A define, so tile-aligned binaries are unchanged.
#ifndef GN_PAD_HR
#define GN_PAD_HR 0
#endif
constexpr uint32_t PAD_HR = GN_PAD_HR;
static_assert(PAD_HR < 32, "PAD_HR: valid rows of a partial tile row");
static_assert(PAD_HR == 0 || (SHARDED && OPS && !IS_RM), "pad rows are excluded on the TILE sharded ops path only");
// The group map shares dfb::gamma_rows' first bytes (planner Plan::map_aliased): popped right after its only read, the
// collapse, so the reader can build the gamma / beta maps over it. A define, so other binaries are unchanged.
#ifdef GN_MAP_ALIASED
constexpr bool MAP_ALIASED = true;
#else
constexpr bool MAP_ALIASED = false;
#endif
static_assert(!MAP_ALIASED || (SHARDED && HAS_GAMMA), "the group map is aliased onto a sharded core's gamma map only");
constexpr uint32_t T = CHUNK_HT * W;
// Tiles per DEST window of the pass-2 chain a*x - b': each element runs over the whole window, so its FPU init is paid
// once per window, not per tile. The chain clamps it to DEST.
constexpr uint32_t CHAIN_BLOCK = DEST_AUTO_LIMIT;
// Float32 input: the slot after the tile being shifted holds its -k, so the centred window covers one tile less.
constexpr uint32_t P2_BLOCK = SFPU_SHIFT ? CHAIN_BLOCK - 1 : CHAIN_BLOCK;

// b' lives in dfb::chan_work (the expand's second matmul writes it there).
constexpr auto cb_bprime = dfb::chan_work;
// Expand matmul in1: the gamma map (+ beta map) from the reader, laid out [group lane x channel] (no transpose),
// else the plain group map, [channel x group lane] (unpacked transposed).
constexpr uint32_t cb_amap = HAS_GAMMA ? uint32_t{dfb::gamma_rows} : uint32_t{dfb::group_map};
constexpr bool EXP_TRANSPOSE = !HAS_GAMMA;
constexpr uint32_t K_B = HAS_BETA ? 2 : 1;  // b' matmul inner tiles: [mean*rstd] (+ [e] against the beta map)
static_assert(
    !HAS_BETA || HAS_GAMMA, "the beta map rides in dfb::gamma_rows behind the gamma map (beta alone: a map of ones)");
// Expand matmul subblocking: every subblock is EXP_SBW_E = min(W, 4) tiles wide (one short init per product, a full
// fp32 half-sync DEST per subblock). W % 4 != 0: the last subblock is placed at column W - 4 (overlapping its
// predecessor) and packs only its trailing EXP_LAST tiles. So W = 5 runs 2 subblocks, not W / EXP_SBW = 5.
constexpr uint32_t EXP_SBW_E = W < 4 ? W : 4;
constexpr uint32_t EXP_NSB = (W + EXP_SBW_E - 1) / EXP_SBW_E;
constexpr uint32_t EXP_LAST = W - (EXP_NSB - 1) * EXP_SBW_E;  // tiles the last subblock publishes

// RM tilize is called from three sites (pass 1 / pre-tilize / pass 2) with a runtime extent; it is emitted
// once rather than inlined per site, so the five kernel binaries fit the kernel-config ring also under the
// watcher/assert (--dev) build. (The map matmuls stay inlined: measured, an out-of-line body grows the code.)
#define NOINLINE_BLOCK_OP __attribute__((noinline))

// Push (and for a CB-backed producer, reserve) the nominal-T pad of a ragged chunk.
ALWI void push_pad(uint32_t cb, uint32_t pad) {
    if (pad > 0) {
        DataflowBuffer pad_dfb(cb);
        pad_dfb.reserve_back(pad);
        pad_dfb.push_back(pad);
    }
}

// RM: tilize one chunk (rows_valid tile-rows of W tiles) from dfb::input_rm into the input ring, then consume
// the rm pad pages and push the pad so every ring advances by the nominal T (both ring views in lockstep).
NOINLINE_BLOCK_OP void tilize_chunk(uint32_t rows_valid) {
    DataflowBuffer rm_dfb(dfb::input_rm);
    DataflowBuffer x_dfb(dfb::input_tiles);
    DataflowBuffer input_keep_dfb(dfb::input_keep);
    input_keep_dfb.reserve_back(T);
    tilize<W, dfb::input_rm, dfb::input_tiles>(rm_dfb, x_dfb, rows_valid);
    const uint32_t pad = T - rows_valid * W;
    if (pad > 0) {
        rm_dfb.wait_front(pad);
        rm_dfb.pop_front(pad);
        push_pad(dfb::input_tiles, pad);
    }
    input_keep_dfb.push_back(T);
}

// Sharded ops path: one piece (rows tile rows) -> the input ring, both views in lockstep; a staged piece (one tile
// row) comes from dfb::rm_stage_in, a full one from the shard (dfb::input_rm).
NOINLINE_BLOCK_OP void tilize_piece(uint32_t rows, [[maybe_unused]] bool staged) {
    DataflowBuffer x_dfb(dfb::input_tiles);
    DataflowBuffer input_keep_dfb(dfb::input_keep);
    input_keep_dfb.reserve_back(rows * W);
    if constexpr (HAS_STAGE) {
        if (staged) {
            DataflowBuffer st_dfb(dfb::rm_stage_in);
            tilize<W, dfb::rm_stage_in, dfb::input_tiles>(st_dfb, x_dfb, rows);
            input_keep_dfb.push_back(rows * W);
            return;
        }
    }
    DataflowBuffer rm_dfb(dfb::input_rm);
    tilize<W, dfb::input_rm, dfb::input_tiles>(rm_dfb, x_dfb, rows);
    input_keep_dfb.push_back(rows * W);
}

// Advance one view of the input ring past a chunk it does not read.
ALWI void skip_chunk(DataflowBuffer& dfb_view) {
    dfb_view.wait_front(T);
    dfb_view.pop_front(T);
}

// ---------------------------------------------------------------------------------------------------------------
// Pass-1 moments, "accumulate first, reduce once", streamed one x tile per FPU program.
//
// RAW-LLK PATH. It bypasses compute_kernel_lib::reduce<REDUCE_COL, Accumulate>, the eltwise_chain
// x*(x - k) -> Float32 intermediate CB, the dest-reuse helper (mul_reuse_dest_tiles), and the stock
// add_tiles_bcast<ROW> / mul_reuse_dest_init face MOPs.
// Measured, whole op (device ns), vs the helper path on the same build:
//   unet_rm_ip_16384x960  68.9 -> 50.6 us
//   vae_tile_16384x512    33.1 -> 23.0 us
//   unet_rm_ip_16384x320  30.5 -> 24.3 us
//   unet_rm_ip_1024x1280  13.2 -> 11.7 us
//
// Mechanism. The FPU accumulates the two moments ELEMENTWISE in fp32 DEST over every tile row of the window. The
// 32 rows of each accumulator are collapsed once (SFPU column sum, fp32) at the end of the block:
//   D   = x + (-k)        ELWADD, srcB = the pilot row (-k) broadcast, into a DEST scratch tile (AddDst = 0)
//   S  += x + (-k)        same operands, AddDst = 1                                  (exact: bf16 operands)
//   Q  += x * d           ELWMUL (native DEST accumulate on WH/BH) at HiFi3. srcA = x, the same
//                         unpacked bank. srcB = d, moved DEST -> srcB as tf32 (moments_fmt_begin).
// S ends at S1' = Sigma (x - k) and Q at T2 = Sigma x*(x - k); the last window's finish step turns Q into
// Q2 = T2 + (-k)*S1' = Sigma (x - k)^2 (shift_correct_vector), the moment the finalize consumes.
//
// One unpack per x tile feeds all three ops. The unpacker moves the WHOLE x tile into one srcA bank (faces 0..3 ->
// rows 0..63) and pilot faces 0 / 1 into one srcB bank (-k cols 0..15 in row 0, cols 16..31 in row 16). It uses one
// UNPACR each with the full-tile x_end, the matmul unpack's layout. The FPU then keeps both banks for one tile
// program:
//   8 x (ELWADD D, ELWADD S)  bcast row 0 for faces 0 / 2, row 16 for faces 1 / 3
//   STALLWAIT + 16 x MOVD2B   D -> srcB rows 0..63 (one drain per tile)
//   MOP: phases x 8 ELWMUL    fidelity loop OUTER over the 8 row blocks, so an accumulating ELWMUL never
//                             re-reads a DEST block written < 5 cycles earlier (Dst.md "Instruction scheduling");
//                             the last multiply flips both banks back to the unpacker.
// The helper path pays three costs that this program avoids:
//   - 3 x unpacks + 2 pilot unpacks + 1 dummy srcB publish per tile;
//   - a ZEROACC of the scratch;
//   - per-row-pair ELWADD / ELWMUL re-inits.
// It also runs 2-block face programs that stall on every fidelity phase (pass 1 of vae_tile_16384x512:
// 17.9 -> 7.8 us).
//
// Why x*x stays out of the FPU: x*x at HiFi3 drops the srcA_lo x srcB_lo partial product. That is a ~1e-4 relative,
// one-sided bias, which at |mean| >> std cancels catastrophically in T2 - mean'(mean' + k).
// Why d crosses as tf32: Q2 / n ~ var + mean'^2, and T2 = Sigma x*d weighs each d's error by |x| ~ |mean|, so a
// one-sided error in d reaches the variance multiplied by ~|mean| / std. d = x - k needs up to 11 significant bits
// when x and k sit in different binades; a bf16-style srcB truncates it to 8 (measured: 2% variance error at
// |mean| = 5 std even with the median pilot). HiFi3's dropped srcA_lo x srcB_lo (~2^-12 of x*d) stays well under
// that once the median pilot keeps |mean'| within a few std.
//
// Why no helper or stock op expresses it: each stock binary op unpacks its own operands per call and owns its MOP,
// so no API keeps one unpacked srcA / srcB bank across ELWADD + MOVD2B + ELWMUL. The stock dest-reuse multiply
// ZEROACCs its source and writes back to the same tile. The reduce helper reloads / re-packs its accumulator per
// call, and the chain's DestAccumulation sums along a walk row, not down a column.
//
// DEST window (4 fp32 tiles, half-sync DEST_AUTO_LIMIT): one channel tile, with S at slot 0, Q at slot 1 and the
// scratch D at slot 2. Across chunks (streamed DRAM / partially resident RM) the elementwise partials spill to the
// UnpackToDestFp32 accumulators (CB 7 S, CB 8 Q; exact reload). The last chunk packs the collapsed row-0 moments
// straight into the FPU-readable chan CBs (9 / 10, the same bytes: in-place lockstep), so no publish
// copy is needed.
constexpr uint32_t S_DST = 0;
constexpr uint32_t Q_DST = 1;
constexpr uint32_t D_DST = 2;
constexpr uint32_t K_DST = 3;
// Slot 3 (K) holds -k per column lane: the pilot row broadcast by MOVB2D in the last window (Float32 input: the
// pilot tile, copied in every window; slot 2 then holds x).
static_assert(DEST_AUTO_LIMIT >= 4, "moments window needs 4 fp32 DEST tiles (S, Q, scratch D, shift capture K)");
// DEST rows relative to slot S_DST (fp32: 64 rows per tile slot), used as instruction DstRow immediates.
constexpr uint32_t MOM_S_ROW = S_DST * 64;
constexpr uint32_t MOM_Q_ROW = Q_DST * 64;
constexpr uint32_t MOM_D_ROW = D_DST * 64;
constexpr uint32_t MOM_K_ROW = K_DST * 64;
// Address-mod slots 0..5 (the SFPU owns 6 / 7); every later stock init reprograms the slots it uses.
constexpr uint32_t AM_MOM_NONE = 0;     // no change (D adds, moves)
constexpr uint32_t AM_MOM_A8 = 1;       // srcA += 8
constexpr uint32_t AM_MOM_A8_B16 = 2;   // srcA += 8, srcB += 16 (end of faces 0 / 2: bcast row 0 -> 16)
constexpr uint32_t AM_MOM_A8_BCLR = 3;  // srcA += 8, srcB = 0  (end of faces 1 / 3: bcast row 16 -> 0)
constexpr uint32_t AM_MOM_MUL = 4;      // srcA, srcB, Dst += 8
constexpr uint32_t AM_MOM_MUL_PH = 5;   // srcA = srcB = Dst = 0, fidelity += 1

#if defined(TRISC_MATH) && defined(ARCH_WORMHOLE)
// Wormhole: no ckernel::load_replay_buf (Blackhole wraps the REPLAY load to suspend instruction
// gathering, which Wormhole does not have); record directly, as the WH LLK does.
template <typename Callable>
inline void load_replay_buf(uint32_t start, uint32_t len, Callable&& callable) {
    TT_REPLAY(start, len, 0, 1);
    callable();
}
#endif
#ifdef TRISC_MATH
constexpr uint32_t MOM_PHASES =
    ckernel::math::is_high_fidelity(MATH_FIDELITY) ? ckernel::to_underlying(MATH_FIDELITY) : 1;

// Raw FPU program (RAW-LLK PATH above): no compute API accumulates both moments in DEST from one replayed walk.
inline void moments_math_program() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(AM_MOM_NONE);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(AM_MOM_A8);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 16}, .dest = {.incr = 0}}.set(AM_MOM_A8_B16);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 0, .clr = 1}, .dest = {.incr = 0}}.set(AM_MOM_A8_BCLR);
    addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(AM_MOM_MUL);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1},
        .srcb = {.incr = 0, .clr = 1},
        .dest = {.incr = 0, .clr = 1},
        .fidelity = {.incr = 1}}
        .set(AM_MOM_MUL_PH);
    // D / S adds for the 8 row blocks: 16 entries, the FPU half of the replay buffer (the SFPU convention owns
    // 16..31).
    load_replay_buf(0, 16, [] {
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 0);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8, MOM_S_ROW + 0);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 8);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8_B16, MOM_S_ROW + 8);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 16);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8, MOM_S_ROW + 16);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 24);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8_BCLR, MOM_S_ROW + 24);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 32);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8, MOM_S_ROW + 32);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 40);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8_B16, MOM_S_ROW + 40);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 48);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8, MOM_S_ROW + 48);
        TTI_ELWADD(p_elwise::CLR_NONE, 0, p_elwise::SRCB_BCAST_ROW, AM_MOM_NONE, MOM_D_ROW + 56);
        TTI_ELWADD(p_elwise::CLR_NONE, 1, p_elwise::SRCB_BCAST_ROW, AM_MOM_A8_BCLR, MOM_S_ROW + 56);
    });
    // Q += x * D: outer = fidelity phases, inner = the tile's 8 row blocks; the very last multiply flips both banks.
#if defined(ARCH_WORMHOLE)
    // Wormhole: an FPU instruction's AddrMod is a 2-bit slot index; slots 4..7 are reached only with
    // ThreadConfig ADDR_MOD_SET_Base = 1 (tt-isa-documentation WormholeB0 RWCs.md, ApplyAddrMod). Blackhole encodes
    // the 3-bit slot directly. So the multiplies encode AM_MOM_MUL / AM_MOM_MUL_PH relative to slot 4, and
    // moments_math_tile runs this MOP with the base set.
    ckernel_template tmp(
        MOM_PHASES, 8, TT_OP_ELWMUL(p_elwise::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, AM_MOM_MUL - 4, MOM_Q_ROW));
    tmp.set_last_inner_loop_instr(
        TT_OP_ELWMUL(p_elwise::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, AM_MOM_MUL_PH - 4, MOM_Q_ROW));
    tmp.set_last_outer_loop_instr(
        TT_OP_ELWMUL(p_elwise::CLR_AB, 0, p_elwise::SRCB_NO_BCAST, AM_MOM_MUL_PH - 4, MOM_Q_ROW));
#else
    ckernel_template tmp(
        MOM_PHASES, 8, TT_OP_ELWMUL(p_elwise::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, AM_MOM_MUL, MOM_Q_ROW));
    tmp.set_last_inner_loop_instr(
        TT_OP_ELWMUL(p_elwise::CLR_NONE, 0, p_elwise::SRCB_NO_BCAST, AM_MOM_MUL_PH, MOM_Q_ROW));
    tmp.set_last_outer_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_AB, 0, p_elwise::SRCB_NO_BCAST, AM_MOM_MUL_PH, MOM_Q_ROW));
#endif
    tmp.program();
}

// The walk's FPU format state: a tf32 SrcA style, so MOVD2B keeps d's 10 mantissa bits (a bf16-style SrcA truncates
// them to 7, MOVD2B.md) and ELWMUL / ELWADD decode both banks as tf32. The unpacked bf16 x and pilot read the same
// either way (their low mantissa bits are zero). Blackhole otherwise infers the style from the unpacked bank
// (ImpliedSrcAFmt), so it is disabled for the walk. Wormhole also drops the low three tf32 mantissa bits of d in srcB
// unless the SrcB format is tf32 as well (the same pair of overrides as _llk_math_sub_bcast_cols_compensated_); the
// SrcB override also retargets SFPLOAD / SFPSTORE's default format, and the walk runs no SFPU. Set once per window,
// with the FPU drained on both sides; the next stock init's data-format reconfig clears the overrides too.
#if defined(ARCH_WORMHOLE)
constexpr uint32_t MOM_SRC_FMT_MASK = ALU_FORMAT_SPEC_REG_SrcA_val_MASK | ALU_FORMAT_SPEC_REG_SrcA_override_MASK |
                                      ALU_FORMAT_SPEC_REG_SrcB_val_MASK | ALU_FORMAT_SPEC_REG_SrcB_override_MASK;
constexpr uint32_t MOM_SRC_FMT_TF32 = (to_underlying(DataFormat::Tf32) << ALU_FORMAT_SPEC_REG_SrcA_val_SHAMT) |
                                      (1u << ALU_FORMAT_SPEC_REG_SrcA_override_SHAMT) |
                                      (to_underlying(DataFormat::Tf32) << ALU_FORMAT_SPEC_REG_SrcB_val_SHAMT) |
                                      (1u << ALU_FORMAT_SPEC_REG_SrcB_override_SHAMT);
#endif

// Raw ALU format config: no compute API overrides the srcA / srcB format to Tf32 for an FPU-only walk.
inline void moments_fmt_begin() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
#if defined(ARCH_WORMHOLE)
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32, 0, MOM_SRC_FMT_MASK>(MOM_SRC_FMT_TF32);
#else
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1);
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_RMW>(to_underlying(DataFormat::Tf32));
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_override_RMW>(1);
#endif
}

inline void moments_fmt_end() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
#if defined(ARCH_WORMHOLE)
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_val_ADDR32, 0, MOM_SRC_FMT_MASK>(0);
#else
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG_SrcA_override_RMW>(0);
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0);
#endif
}

// capture (once per channel tile of the last window): while srcB still holds the pilot, MOVB2D
// broadcasts its row 0 (-k, cols 0..15) and row 16 (-k, cols 16..31) into 8 rows each of slot K (faces 0 / 1 lane
// layout of the column sums). A move of a bf16 value is exact and independent of x. The slot is zero on entry (the
// packer clears each DEST half after packing), as MOVB2D's DEST_NORM write of the high 16 bits requires.
inline void moments_math_tile(const bool capture) {
    TTI_REPLAY(0, 16, 0, 0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_AB);  // srcA ended at row 64
    if (capture) {
        // MOVB2D takes its DEST width from the SrcA format; the window's tf32 override (moments_fmt_begin) makes it a
        // full Dst32b write (exact for the bf16 pilot), not the 16-bit view that aliases other fp32 slots.
        TTI_MOVB2D(p_mov::DEST_NORM, 0, AM_MOM_NONE, p_movb2d::MOV_8_ROW_BRCST, MOM_K_ROW + 0);
        TTI_MOVB2D(p_mov::DEST_NORM, 16, AM_MOM_NONE, p_movb2d::MOV_8_ROW_BRCST, MOM_K_ROW + 16);
    }
    // D must be in DEST before the moves read it (the stock dest-reuse path stalls the same way; once per tile).
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH);
    TTI_MOVD2B(0, 0, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 0);
    TTI_MOVD2B(0, 4, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 4);
    TTI_MOVD2B(0, 8, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 8);
    TTI_MOVD2B(0, 12, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 12);
    TTI_MOVD2B(0, 16, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 16);
    TTI_MOVD2B(0, 20, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 20);
    TTI_MOVD2B(0, 24, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 24);
    TTI_MOVD2B(0, 28, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 28);
    TTI_MOVD2B(0, 32, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 32);
    TTI_MOVD2B(0, 36, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 36);
    TTI_MOVD2B(0, 40, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 40);
    TTI_MOVD2B(0, 44, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 44);
    TTI_MOVD2B(0, 48, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 48);
    TTI_MOVD2B(0, 52, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 52);
    TTI_MOVD2B(0, 56, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 56);
    TTI_MOVD2B(0, 60, AM_MOM_NONE, p_movd2b::MOV_4_ROWS, MOM_D_ROW + 60);
#if defined(ARCH_WORMHOLE)
    // Slots 4 / 5 for the multiplies (moments_math_program). The base is thread config: switch it only with the
    // FPU drained, so no in-flight move / multiply applies the other bank's address mods (the WH SFPU start / done
    // protocol, llk_math_eltwise_sfpu_common.h).
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
    math::set_addr_mod_base();
    ckernel_template::run();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
    math::clear_addr_mod_base();
#else
    ckernel_template::run();
#endif
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}
#endif

#ifdef TRISC_UNPACK
// Per tile: one srcB UNPACR (pilot faces 0, 1 -> rows 0..31) and one srcA UNPACR (the whole x tile -> rows
// 0..63), each setting data-valid once. The tile descriptors stay as configured.
inline void moments_unpack_program() {
    TTI_SETADCXX(p_setadc::UNP_A, 4 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    TTI_SETADCXX(p_setadc::UNP_B, 2 * FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    ckernel_template tmp(
        1,
        1,
        TT_OP_UNPACR(
            p_srcs::SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*SetDvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1),
        TT_OP_UNPACR(
            p_srcs::SrcA, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*SetDvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1));
    tmp.program();
}
#endif

// Unpacker + FPU state for the walk (once per DEST window): bf16 x on srcA, the pilot (bf16) on srcB.
ALWI void moments_init(uint32_t x_cb) {
    reconfig_data_format(x_cb, dfb::pilot_rows);
    // Stock ELWADD-bcast init for its side state (CLR_DVALID enable, zero-flag default, RWC reset, ALU config); its
    // MOPs / x_end / addr mods are then superseded by the tile program.
    state_configure(x_cb, dfb::pilot_rows, __builtin_LINE());
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW, MathFidelity::LoFi>(
        x_cb, dfb::pilot_rows, 1 /*acc_to_dest*/)));
    UNPACK((llk_unpack_AB_init<BroadcastType::ROW>(x_cb, dfb::pilot_rows)));
    UNPACK((moments_unpack_program()));
    MATH((moments_math_program()));
    MATH((math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(S_DST)));
    MATH((TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)));
    MATH((moments_fmt_begin()));
}

#ifdef TRISC_MATH
// COL_MASK: after the column collapse, zero the S / Q lanes of channel tile c whose slice position is padding.
// Lane (face F, column parity PAR, vector lane j) is tile column F*16 + 2*(j & 7) + PAR; its slice position is
// (32c + column) mod P (sharded RM: k sticks of P channels per tile row), padding when >= vc. Only row-group 0 of
// faces 0 / 1 (rows 0..3: row 0 holds the sums) is touched, in both tiles (S at DEST 0, Q at DEST 1).
// LO: the moments are already split (shift_correct_split_vector), so the lo row-group (PARTIAL_LO_ROW) is cleared too.
template <int F, int PAR, bool LO>
sfpi_inline void col_mask_vector(const int base, const int vc) {
    const int b = base + F * 16 + PAR;
    sfpi::vInt pos = sfpi::vConstTileId & 14;
    pos = pos + sfpi::vInt(b);
    for (int lim = static_cast<int>(P); lim <= b + 14; lim += static_cast<int>(P)) {
        v_if(pos >= static_cast<int>(P)) { pos = pos - sfpi::vInt(static_cast<int>(P)); }
        v_endif;
    }
    v_if(pos >= sfpi::vInt(vc)) {
        sfpi::dst_reg[8 * F + PAR] = 0.0f;
        sfpi::dst_reg[32 + 8 * F + PAR] = 0.0f;
        if constexpr (LO) {
            sfpi::dst_reg[8 * F + PAR + 2] = 0.0f;
            sfpi::dst_reg[32 + 8 * F + PAR + 2] = 0.0f;
        }
    }
    v_endif;
}
// The shift correction: Q = T2 = Sigma x*(x - k) becomes Q2 = T2 + (-k)*S1' = Sigma (x - k)^2 per
// column lane, in fp32, BEFORE the collapse matmul truncates the moments to tf32. T2 alone is ~ n*|k|*|mean - k|:
// its tf32 truncation (2^-11 relative) is what a finalize of T2/n - mean'*(mean' + k) would cancel down to
// (2^-11 * |k| * |mean - k| / var, the large-mean failure). Q2 ~ n*(var + (mean - k)^2) carries no |k| factor.
// Row-group 0 of faces 0 / 1 (row 0: the column sums); -k comes from the slot-K capture (moments_math_tile).
template <int F, int PAR>
sfpi_inline void shift_correct_vector() {
    constexpr int i = 8 * F + PAR;
    const sfpi::vFloat nk = sfpi::dst_reg[96 + i];
    sfpi::dst_reg[32 + i] = sfpi::vFloat(sfpi::dst_reg[32 + i]) + nk * sfpi::vFloat(sfpi::dst_reg[i]);
}
// The exact moment collapse (split_hi_lo_vector): the collapse and the root's sender sum are
// matmuls whose operands reach the FPU as tf32 (10 mantissa bits), so every moment lane loses 2^-11..2^-10 of itself
// at each of the two stages. var = Q2/n - mean'^2 cancels Q2/n ~ var + mean'^2 down to var, so that truncation costs
// ~2^-10 * 3 * mean'^2 / var of the variance: 1.7% for a pilot 2.3 std from a zero-mean group (a
// 1x1x32x128 G4 fp32 case). Each moment lane is therefore carried as hi + lo: hi = v with its 13 low mantissa bits
// cleared (tf32-exact, so the FPU reads it whole) on the sums row, lo = v - hi (exact in fp32, |lo| < 2^-10 |v|) on
// row PARTIAL_LO_ROW. The collapse matmul keeps rows apart; the root's sender sum adds every gathered row (each
// sender's hi and lo, GATHER_ROWS_PER_CORE) on the SFPU (sender_sum_*), so the sums see v to ~2^-20 whatever the pilot.
constexpr uint32_t TF32_HI_MASK = 0xFFFFE000u;  // sign, exponent, the 10 mantissa bits srcA / srcB hold
constexpr int PARTIAL_LO_ROW = 4;               // row-group 1 of faces 0 / 1: the same lanes as the sums row 0
sfpi_inline sfpi::vFloat tf32_hi(const sfpi::vFloat v) {
    return sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(v) & sfpi::vUInt(TF32_HI_MASK));
}
template <int I>
sfpi_inline void split_hi_lo_store(const sfpi::vFloat v) {
    const sfpi::vFloat hi = tf32_hi(v);
    sfpi::dst_reg[I] = hi;
    sfpi::dst_reg[I + PARTIAL_LO_ROW / 2] = v - hi;  // sfpi index: 2 per row-group of 4 rows
}
template <int I>
sfpi_inline void split_hi_lo_vector() {
    split_hi_lo_store<I>(sfpi::dst_reg[I]);
}
// shift_correct_vector, then the split of S and Q2, with Q2 kept in an LREG (no DEST round trip).
template <int F, int PAR>
sfpi_inline void shift_correct_split_vector() {
    constexpr int i = 8 * F + PAR;
    const sfpi::vFloat nk = sfpi::dst_reg[96 + i];
    const sfpi::vFloat s = sfpi::dst_reg[i];
    const sfpi::vFloat q2 = sfpi::vFloat(sfpi::dst_reg[32 + i]) + nk * s;
    split_hi_lo_store<i>(s);
    split_hi_lo_store<32 + i>(q2);
}
// The row-group-0 vectors (faces 0 / 1, both column parities) of the tile at sfpi offset OFF.
template <int OFF>
sfpi_inline void split_hi_lo_tile() {
    split_hi_lo_vector<OFF + 0>();
    split_hi_lo_vector<OFF + 1>();
    split_hi_lo_vector<OFF + 8>();
    split_hi_lo_vector<OFF + 9>();
}
// The collapse output (one partial tile at DEST 0; GATHER_ROWS == 2): its sums row holds fp32 sums of hi values, row
// PARTIAL_LO_ROW the lo sums. Re-split the sums row (its residual joins the lo sum), then move lo to row 1: SFPTRANSP
// makes subvector (tile row) i of the first register row 0 of register i, so rows 0 / 1 = hi / lo and the writer sends
// each face's pair as one contiguous 128 B write (rows 2 / 3 = 0, never sent).
template <int I>
sfpi_inline void split_partial_vector() {
    const sfpi::vFloat v = sfpi::dst_reg[I];
    sfpi::vFloat hi = tf32_hi(v);
    sfpi::vFloat lo = sfpi::vFloat(sfpi::dst_reg[I + PARTIAL_LO_ROW / 2]) + (v - hi);
    sfpi::vFloat z2 = 0.0f, z3 = 0.0f, z4 = 0.0f, z5 = 0.0f, z6 = 0.0f, z7 = 0.0f;
    sfpi::subvec_transp(hi, lo, z2, z3, z4, z5, z6, z7);
    sfpi::dst_reg[I] = hi;
}
sfpi_inline void split_partial_sfpu() {
    split_partial_vector<0>();
    split_partial_vector<1>();
    split_partial_vector<8>();
    split_partial_vector<9>();
}
// GATHER_ROWS == 1: fold the lo row back into the sums row (fp32 add in DEST): the one gathered row carries v whole.
template <int I>
sfpi_inline void fold_lo_vector() {
    sfpi::dst_reg[I] = sfpi::vFloat(sfpi::dst_reg[I]) + sfpi::vFloat(sfpi::dst_reg[I + PARTIAL_LO_ROW / 2]);
}
sfpi_inline void fold_partial_sfpu() {
    fold_lo_vector<0>();
    fold_lo_vector<1>();
    fold_lo_vector<8>();
    fold_lo_vector<9>();
}

// The end of the last window: shift correction (when the window captured -k), the hi / lo split of both moments
// (EXACT_MOMENTS; a window with no rows holds zeros, whose split is zero: nothing to do) and the COL_MASK lane mask,
// which also clears whatever the correction made of a padding lane's unspecified pilot value. The FPU shift splits
// before the mask, in the same pass as the correction, so the mask clears both halves (a masked lane splits to
// hi = lo = 0 either way). SFPU_SHIFT accumulates Sigma (x - k)^2 directly (fp32_moments_sfpu): no correction, and
// the split follows the mask.
constexpr bool SPLIT_WITH_SHIFT = EXACT_MOMENTS && !SFPU_SHIFT;
sfpi_inline void moments_finish_sfpu(const int shift, const int base, const int vc) {
    if constexpr (!SFPU_SHIFT) {
        if (shift) {
            if constexpr (SPLIT_WITH_SHIFT) {
                shift_correct_split_vector<0, 0>();
                shift_correct_split_vector<0, 1>();
                shift_correct_split_vector<1, 0>();
                shift_correct_split_vector<1, 1>();
            } else {
                shift_correct_vector<0, 0>();
                shift_correct_vector<0, 1>();
                shift_correct_vector<1, 0>();
                shift_correct_vector<1, 1>();
            }
        }
    }
    if constexpr (COL_MASK) {
        if (vc < static_cast<int>(P)) {
            col_mask_vector<0, 0, SPLIT_WITH_SHIFT>(base, vc);
            col_mask_vector<0, 1, SPLIT_WITH_SHIFT>(base, vc);
            col_mask_vector<1, 0, SPLIT_WITH_SHIFT>(base, vc);
            col_mask_vector<1, 1, SPLIT_WITH_SHIFT>(base, vc);
        }
    }
    if constexpr (EXACT_MOMENTS && SFPU_SHIFT) {
        if (shift) {
            split_hi_lo_tile<0>();   // S at DEST 0
            split_hi_lo_tile<32>();  // Q at DEST 1
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Float32 input (SFPU_SHIFT): the shift x - k on the SFPU, in fp32.
// x is copied to DEST from dfb::input_f32 (UnpackToDestFp32: all 23 mantissa bits) and -k from dfb::pilot_rows
// (Float32, UnpackToDestFp32; the reader writes -k into rows 0..3 of faces 0 / 1, so row-group 0 of each face / parity
// is the -k vector of that face's 8 columns of one parity). k is the full Float32 pilot sample, so a constant group
// shifts to exactly 0; the root unpacks k to DEST whole (mean, so b' of the folded normalize, carries it).
// An SFPU vector at sfpi index 8 * face + 2 * row_group + parity holds 4 rows x 8 columns (one parity) of a face;
// faces F and F + 2 share columns, so all 8 of their vectors of one parity pair with the same -k vector.

// Pass 1, one x tile (DEST 2) into S (DEST 0) and Q (DEST 1): S += d, Q += d * d, d = x + (-k) (DEST 3). Only the
// column sums are consumed (sfpu_reduce REDUCE_COL), so each column's 8 vectors accumulate into the row-group-0
// vector of face FC of its parity; the other rows of S / Q stay zero (fp32_moments_zero_sfpu).
template <int FC, int PAR>
sfpi_inline void fp32_moments_group() {
    const sfpi::vFloat nk = sfpi::dst_reg[96 + 8 * FC + PAR];
    sfpi::vFloat s = sfpi::dst_reg[8 * FC + PAR];
    sfpi::vFloat q = sfpi::dst_reg[32 + 8 * FC + PAR];
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
        const sfpi::vFloat d = sfpi::vFloat(sfpi::dst_reg[64 + 8 * (FC + 2 * (j >> 2)) + 2 * (j & 3) + PAR]) + nk;
        s = s + d;
        q = q + d * d;
    }
    sfpi::dst_reg[8 * FC + PAR] = s;
    sfpi::dst_reg[32 + 8 * FC + PAR] = q;
}
sfpi_inline void fp32_moments_sfpu() {
    fp32_moments_group<0, 0>();
    fp32_moments_group<0, 1>();
    fp32_moments_group<1, 0>();
    fp32_moments_group<1, 1>();
}

// S and Q (DEST 0 / 1, every row) <- 0 for a window with no reloaded partials. The packer's ZEROACC only clears
// DstRowValid, which the FPU reads as zero but SFPLOAD ignores: an SFPU accumulator, and sfpu_reduce's read of the
// rows it never writes, would otherwise start from whatever an earlier window left in this DEST half.
sfpi_inline void fp32_moments_zero_sfpu() {
#pragma GCC unroll 8
    for (int i = 0; i < 32; ++i) {
        sfpi::dst_reg[i] = 0.0f;
        sfpi::dst_reg[32 + i] = 0.0f;
    }
}

// PAD_HR. Tile row of the vector at sfpi index 8 * face + 2 * row_group + parity, lane l:
// 16 * (face >> 1) + 4 * row_group + l / 8. vConstTileId is 2 * l, so "row >= first + m" is vConstTileId >= 16 * m.
template <int I>
sfpi_inline void zero_sq_vector_pair() {
    sfpi::dst_reg[I] = 0.0f;
    sfpi::dst_reg[I + 1] = 0.0f;
    sfpi::dst_reg[32 + I] = 0.0f;
    sfpi::dst_reg[32 + I + 1] = 0.0f;
}
// Row group RG of tile half TB (faces 2 TB, 2 TB + 1), both parities, in S (DEST 0) and Q (DEST 1): rows >= HR <- 0.
template <int HR, int TB, int RG>
sfpi_inline void zero_pad_row_group() {
    constexpr int rb = 16 * TB + 4 * RG;
    constexpr int i = 16 * TB + 2 * RG;
    if constexpr (rb >= HR) {
        zero_sq_vector_pair<i>();
        zero_sq_vector_pair<i + 8>();
    } else if constexpr (rb + 4 > HR) {
        v_if(sfpi::vConstTileId >= 16 * (HR - rb)) {
            zero_sq_vector_pair<i>();
            zero_sq_vector_pair<i + 8>();
        }
        v_endif;
    }
}
// bf16 walk (moments_walk_pad_end): S / Q at tile rows HR..31 <- +0, once the image's last tile row is their only term
// (it was walked first, onto zero accumulators). So the pad adds exactly nothing, whatever it holds (Inf / NaN
// included); the other tile rows accumulate on top. Static: (32 - HR) / 4 row groups x 8 stores, one predicated.
template <int HR>
sfpi_inline void zero_pad_rows_sfpu() {
    zero_pad_row_group<HR, 0, 0>();
    zero_pad_row_group<HR, 0, 1>();
    zero_pad_row_group<HR, 0, 2>();
    zero_pad_row_group<HR, 0, 3>();
    zero_pad_row_group<HR, 1, 0>();
    zero_pad_row_group<HR, 1, 1>();
    zero_pad_row_group<HR, 1, 2>();
    zero_pad_row_group<HR, 1, 3>();
}

// Float32 walk (fp32_moments_walk_pad_end): fp32_moments_group on the image's last tile row without its pad vectors.
// Vector J of the group covers tile rows rb..rb + 3; rows >= HR are never loaded into the sums (a row group that
// straddles HR adds under a lane predicate). The order of the adds is fp32_moments_group's.
template <int HR, int FC, int PAR, int J>
sfpi_inline void fp32_moments_pad_vector(
    [[maybe_unused]] sfpi::vFloat& s, [[maybe_unused]] sfpi::vFloat& q, [[maybe_unused]] const sfpi::vFloat nk) {
    constexpr int rb = 16 * (J >> 2) + 4 * (J & 3);
    if constexpr (rb < HR) {
        const sfpi::vFloat d = sfpi::vFloat(sfpi::dst_reg[64 + 8 * (FC + 2 * (J >> 2)) + 2 * (J & 3) + PAR]) + nk;
        if constexpr (rb + 4 <= HR) {
            s = s + d;
            q = q + d * d;
        } else {
            v_if(sfpi::vConstTileId < 16 * (HR - rb)) {
                s = s + d;
                q = q + d * d;
            }
            v_endif;
        }
    }
}
template <int HR, int FC, int PAR>
sfpi_inline void fp32_moments_group_pad() {
    const sfpi::vFloat nk = sfpi::dst_reg[96 + 8 * FC + PAR];
    sfpi::vFloat s = sfpi::dst_reg[8 * FC + PAR];
    sfpi::vFloat q = sfpi::dst_reg[32 + 8 * FC + PAR];
    fp32_moments_pad_vector<HR, FC, PAR, 0>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 1>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 2>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 3>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 4>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 5>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 6>(s, q, nk);
    fp32_moments_pad_vector<HR, FC, PAR, 7>(s, q, nk);
    sfpi::dst_reg[8 * FC + PAR] = s;
    sfpi::dst_reg[32 + 8 * FC + PAR] = q;
}
template <int HR>
sfpi_inline void fp32_moments_sfpu_pad() {
    fp32_moments_group_pad<HR, 0, 0>();
    fp32_moments_group_pad<HR, 0, 1>();
    fp32_moments_group_pad<HR, 1, 0>();
    fp32_moments_group_pad<HR, 1, 1>();
}

// The SFPU step of moments_walk_pad_end, between two FPU tiles of the walk. The SFPU start waits for the FPU's S / Q
// writes; the STALLWAIT holds the next tile's ELWADD into S until the stores land. The unary SFPU init / done touch
// the SFPU config, the RWCs, the DEST base and (Wormhole) the addr-mod base, none of which the tile program keeps
// across tiles: it re-points DEST at S and clears the RWCs here as moments_init does. The SFPU stores use ADDR_MOD_7,
// outside the program's slots AM_MOM_* (0..5).
inline void moments_zero_pad_rows() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>();
    _llk_math_eltwise_unary_sfpu_params_(
        zero_pad_rows_sfpu<static_cast<int>(PAD_HR)>, S_DST, ckernel::VectorMode::None);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(S_DST);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}

// Pass 2, centred step A on the tile at the SFPU base: d = x + (-k) (-k in the next tile slot), rounded to the
// implicit + 9 mantissa bits an srcA multiply operand keeps, so step B's MOVD2A (truncating to tf32) and multiply
// take d exactly as rounded (round half away from zero on the magnitude bits; truncating instead nearly doubles the
// normalize's error).
constexpr uint32_t SRCA_MUL_HALF_ULP = 0x2000u;
constexpr uint32_t SRCA_MUL_MASK = 0xFFFFC000u;
template <int FC, int PAR>
sfpi_inline void fp32_centre_group() {
    const sfpi::vFloat nk = sfpi::dst_reg[32 + 8 * FC + PAR];
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
        const int i = 8 * FC + PAR + 16 * (j >> 2) + 2 * (j & 3);
        const sfpi::vFloat d = sfpi::vFloat(sfpi::dst_reg[i]) + nk;
        sfpi::dst_reg[i] = sfpi::as<sfpi::vFloat>(
            (sfpi::as<sfpi::vUInt>(d) + sfpi::vUInt(SRCA_MUL_HALF_ULP)) & sfpi::vUInt(SRCA_MUL_MASK));
    }
}
sfpi_inline void fp32_centre_sfpu() {
    fp32_centre_group<0, 0>();
    fp32_centre_group<0, 1>();
    fp32_centre_group<1, 0>();
    fp32_centre_group<1, 1>();
}
#endif

// The Float32 view of the input ring fronts what the walked view x_cb fronts. Only the unpacker reads a CB's read
// pointer, so it alone is set; raw, as no DataflowBuffer call moves one view's read pointer to another's.
ALWI void f32_view_at([[maybe_unused]] uint32_t x_cb) {
#ifdef TRISC_UNPACK
    get_local_cb_interface(get_operand_id(dfb::input_f32)).fifo_rd_ptr =
        get_local_cb_interface(get_operand_id(x_cb)).fifo_rd_ptr;
#endif
}

// Pilot + x copies into DEST, both Float32 UnpackToDestFp32 CBs (one config serves both), then the SFPU init.
ALWI void fp32_shift_init(uint32_t x_cb) {
    f32_view_at(x_cb);
    reconfig_data_format_srca(dfb::pilot_rows);
    copy_init(dfb::pilot_rows);
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
}

// Pass 1 of one channel tile on Float32 input: rows tile rows from ring tile row row0, channel tile c.
ALWI void fp32_moments_walk(uint32_t row0, uint32_t rows, uint32_t c) {
    fp32_shift_init(dfb::input_tiles);
    copy_tile(dfb::pilot_rows, c, K_DST);
    for (uint32_t r = 0; r < rows; ++r) {
        copy_tile(dfb::input_f32, (row0 + r) * W + c, D_DST);
        MATH((_llk_math_eltwise_unary_sfpu_params_(fp32_moments_sfpu, S_DST, ckernel::VectorMode::None)));
    }
}

// fp32_moments_walk of a window whose last tile row ends its image (OP_PAD_END): that row skips its pad vectors.
ALWI void fp32_moments_walk_pad_end(uint32_t row0, uint32_t rows, uint32_t c) {
    fp32_shift_init(dfb::input_tiles);
    copy_tile(dfb::pilot_rows, c, K_DST);
    const uint32_t last_row = row0 + rows - 1;
    for (uint32_t r = row0; r < last_row; ++r) {
        copy_tile(dfb::input_f32, r * W + c, D_DST);
        MATH((_llk_math_eltwise_unary_sfpu_params_(fp32_moments_sfpu, S_DST, ckernel::VectorMode::None)));
    }
    copy_tile(dfb::input_f32, last_row * W + c, D_DST);
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        fp32_moments_sfpu_pad<static_cast<int>(PAD_HR)>, S_DST, ckernel::VectorMode::None)));
}

// The bf16 walk of a window whose last tile row ends its image (OP_PAD_END). That row goes first, onto the zero
// accumulators, so its pad positions of S / Q hold only the pad's terms when moments_zero_pad_rows clears them; the
// other rows follow. The capture of -k does not depend on the row. The unpacker issues the same row order.
ALWI void moments_walk_pad_end(uint32_t row0, uint32_t rows, uint32_t c, bool capture) {
    constexpr uint32_t x_cb = dfb::input_tiles;
    moments_init(x_cb);
    const uint32_t last_row = row0 + rows - 1;
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(x_cb, dfb::pilot_rows, last_row * W + c, c)));
    MATH((moments_math_tile(capture)));
    MATH((moments_zero_pad_rows()));
    for (uint32_t r = row0; r < last_row; ++r) {
        UNPACK((llk_unpack_AB<BroadcastType::ROW>(x_cb, dfb::pilot_rows, r * W + c, c)));
        MATH((moments_math_tile(false)));
    }
}

// matmul_block PostComputeFn of the collapse (runs on every thread; the SFPU work is the math thread's).
struct SplitPartialHiLo {
    ALWI void operator()(uint32_t /* out_subblock_num_tiles: 1 */) const {
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(split_partial_sfpu, 0, ckernel::VectorMode::None)));
    }
};
struct FoldPartialLo {
    ALWI void operator()(uint32_t /* out_subblock_num_tiles: 1 */) const {
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(fold_partial_sfpu, 0, ckernel::VectorMode::None)));
    }
};
using CollapsePostCompute = std::conditional_t<
    GATHER_ROWS == 2,
    SplitPartialHiLo,
    std::conditional_t<EXACT_MOMENTS, FoldPartialLo, gn_kernel_lib::NoPostCompute>>;

// rows tile rows of W tiles from ring tile row row0 of dfb::input_tiles (row r, channel tile c at (row0 + r)*W + c).
// Channel tiles c >= w_valid (a padded TILE slice) contribute nothing (their accumulators stay at DEST's zero).
// PAD_HR: rows may carry OP_PAD_END (the last row ends its image); the window is then first and last (sharded ops).
NOINLINE_BLOCK_OP void moments_rows(
    uint32_t row0, uint32_t rows, bool first, bool last, uint32_t w_valid, [[maybe_unused]] uint32_t vc) {
    constexpr uint32_t x_cb = dfb::input_tiles;
    [[maybe_unused]] const bool pad_end = PAD_HR != 0 && (rows & OP_PAD_END) != 0;
    if constexpr (PAD_HR != 0) {
        rows &= OP_ROWS;
    }
    pack_reconfig_data_format(dfb::sum_acc);  // every target (7, 8, 9, 10) is Float32
    for (uint32_t c = 0; c < W; ++c) {
        tile_regs_acquire();
        if (!first) {
            DataflowBuffer sum_acc_dfb(dfb::sum_acc);
            DataflowBuffer sumsq_acc_dfb(dfb::sumsq_acc);
            sum_acc_dfb.wait_front(1);
            sumsq_acc_dfb.wait_front(1);
            reconfig_data_format_srca(dfb::sum_acc);
            copy_init(dfb::sum_acc);
            copy_tile(dfb::sum_acc, 0, S_DST);
            copy_init(dfb::sumsq_acc);
            copy_tile(dfb::sumsq_acc, 0, Q_DST);
            sum_acc_dfb.pop_front(1);
            sumsq_acc_dfb.pop_front(1);
        } else if constexpr (SFPU_SHIFT) {
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(fp32_moments_zero_sfpu, S_DST, ckernel::VectorMode::None)));
        }
        const uint32_t rows_c = c < w_valid ? rows : 0;
        if constexpr (SFPU_SHIFT) {
            if constexpr (PAD_HR != 0) {
                if (rows_c > 0 && pad_end) {
                    fp32_moments_walk_pad_end(row0, rows_c, c);
                } else if (rows_c > 0) {
                    fp32_moments_walk(row0, rows_c, c);
                }
            } else {
                if (rows_c > 0) {
                    fp32_moments_walk(row0, rows_c, c);
                }
            }
        } else if constexpr (PAD_HR != 0) {
            if (rows_c > 0 && pad_end) {
                moments_walk_pad_end(row0, rows_c, c, last);
            } else {
                moments_init(x_cb);
                for (uint32_t r = 0; r < rows_c; ++r) {
                    UNPACK((llk_unpack_AB<BroadcastType::ROW>(x_cb, dfb::pilot_rows, (row0 + r) * W + c, c)));
                    MATH((moments_math_tile(last && r == 0)));
                }
            }
        } else {
            moments_init(x_cb);
            for (uint32_t r = 0; r < rows_c; ++r) {
                UNPACK((llk_unpack_AB<BroadcastType::ROW>(x_cb, dfb::pilot_rows, (row0 + r) * W + c, c)));
                MATH((moments_math_tile(last && r == 0)));
            }
        }
        if constexpr (!SFPU_SHIFT) {
            MATH((moments_fmt_end()));
        }
        MATH((math::clear_dst_reg_addr()));
        if (last) {
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(S_DST);
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(Q_DST);
            // A window with no rows captured nothing; its S / Q are zero (callers give the last window rows
            // whenever an earlier one had them), so the correction is a no-op there and is skipped.
            const bool shift = rows_c > 0;
            if (shift || (COL_MASK && vc < P)) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    moments_finish_sfpu,
                    S_DST,
                    ckernel::VectorMode::None,
                    static_cast<int>(shift),
                    COL_MASK ? static_cast<int>((32 * c) % P) : 0,
                    static_cast<int>(vc))));
            }
        }
        tile_regs_commit();
        const uint32_t s_cb = last ? uint32_t{dfb::chan_scale} : uint32_t{dfb::sum_acc};
        const uint32_t q_cb = last ? uint32_t{dfb::chan_work} : uint32_t{dfb::sumsq_acc};
        DataflowBuffer s_dfb(s_cb);
        DataflowBuffer q_dfb(q_cb);
        s_dfb.reserve_back(1);
        q_dfb.reserve_back(1);
        tile_regs_wait();
        pack_tile(S_DST, s_cb);
        pack_tile(Q_DST, q_cb);
        tile_regs_release();
        s_dfb.push_back(1);
        q_dfb.push_back(1);
    }
}

// Pass-2 normalize: DEST = (0 - b') + x * a per output tile, CHAIN_BLOCK tiles per DEST window.
// Measured against a (-1)*b' + x*a pair of mul_tiles
// (device ns, BH): vae_tile_16384x512 33136 -> 29505, unet_tile_4096x640_4x8 24623 -> 22404, unet_rm_ip_16384x960
// 68890 -> 66506, unet_tile_1024x1280 11597 -> 11068; bit-identical output on every case run.
// Helpers bypassed: mul_tiles / mul_init (compute API) for the seed, and llk_unpack_A / the binary MOP for its unpack.
// Mechanism:
//   - a and b' are rows-replicated (the expand matmul's output), so row 0 of each face is the whole operand: both
//     FPU ops take srcB as a ROW broadcast of one 16-datum row per face (x-end 16, tensor shape FR1 x NF1x2).
//   - The seed is ELWSUB(srcA = 0, srcB = b' row): the unpacker zeroes srcA without an L1 read (UNPACR_NOP
//     ZEROSRC + SET_DVALID), so the bf16 (-1) tile, its srcA unpack and two of the three HiFi3 phases are gone.
//     0 - tf32(b') == HiFi3 (-1) * tf32(b') bit for bit (srcA = -1 has no low mantissa bits).
//   - Measured (ablation): the seed's cost is the per-call unpacker context (base-address write, semaphore round
//     trip), not its data. One context covers the whole DEST window: b' tiles are addressed by the unpacker's ch0
//     Z counter (Z = 4 * w + face) from tile 0 of cb_bprime, and each tile takes 2 srcA/srcB bank pairs (the face-0
//     row seeds DEST faces 0 and 2, the face-1 row faces 1 and 3).
//   - The seed's math reuses the ELWMUL ROW init's ADDR_MOD_0 (srcA +8, srcB +0, dest +8), the stock ELWSUB ROW
//     addressing, so one init per chunk serves both ops; the x*a multiply is the stock per-tile call.
// Precision: b' and a sit on srcB (Float32 -> tf32, every bit used under HiFi3), x is bf16 on srcA (exact); the sum
// is formed in fp32 DEST.
#ifdef TRISC_UNPACK
// srcB shape of a / b': one row per face, 1x2 faces. Only the x-end (datums per UNPACR) changes; the L1 face stride
// stays the CB's full-tile face size, so UNPACR z+1 lands on face 1's row 0.
constexpr ckernel::TensorShape P2_ROWB_SHAPE = ckernel::make_tensor_shape(1, 16, 1, 2);
static constexpr uint32_t P2_UNP_B_ROW =
    TT_OP_UNPACR(p_srcs::SrcB, 0b1, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
#if defined(ARCH_WORMHOLE)
// Wormhole: UNPACR_NOP is (block, NoOp); zero srcA, then publish it - the stock WH acc-to-dest ROW
// unpack's pair (llk_unpack_A.h).
static constexpr uint32_t P2_UNP_A_ZERO = TT_OP_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_ZEROSRC);
static constexpr uint32_t P2_UNP_A_DVALID = TT_OP_UNPACR_NOP(p_srcs::SrcA, p_unpacr_nop::UNP_SET_DVALID);
#else
static constexpr uint32_t P2_UNP_A_ZERO = TT_OP_UNPACR_NOP(
    p_srcs::SrcA, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);
#endif
// Seed unpack of DEST tiles 0..cnt-1 from b' tiles ww, ww+1, ... (wrapping from wrap_at back to reset_to):
// _llk_unpack_A_'s context protocol around per-tile (Z = 4 * (ww % 64), (b' row, zero A) x 2). The ADC Z counter is
// 8 bits, so Z = 4 * ww only reaches b' tile 63: the context's base address is b' tile 64 * (ww / 64), and a window
// whose tiles cross a 64-tile group opens a new context per group (W <= 64: always one context).
// FACE0 = 0 seeds from b' (rows 0..15 of the tile: face 0 / 1 row 0); FACE0 = 2 from b'' (rows 16..31: face 2 / 3
// row 0, the centred normalize's). Raw unpacker config: no compute API sets a CB-relative base address per context.
template <uint32_t FACE0 = 0>
inline void p2_seed_unpack_window(uint32_t cnt, uint32_t ww, uint32_t wrap_at, uint32_t reset_to) {
    constexpr uint32_t Z_TILES = 64;  // tiles the 8-bit Z counter addresses at 4 faces per tile
    const uint32_t id = get_operand_id(cb_bprime);
    const uint32_t address = get_local_cb_interface(id).fifo_rd_ptr - 1;
    const uint32_t page = get_local_cb_interface(id).fifo_page_size;  // 16 B units, as the address
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    while (cnt > 0) {
        const uint32_t grp = ww / Z_TILES;
        TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
        wait_for_next_context(2);
        cfg[unp_cfg_context == 0 ? THCON_SEC1_REG3_Base_address_ADDR32 : THCON_SEC1_REG3_Base_cntx1_address_ADDR32] =
            address + grp * Z_TILES * page;
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        do {
            TT_SETADC(p_setadc::UNP_B, p_setadc::CH_0, p_setadc::SET_Z, ((ww % Z_TILES) << 2) + FACE0);
            TTI_INSN(P2_UNP_B_ROW);
            TTI_INSN(P2_UNP_A_ZERO);
#if defined(ARCH_WORMHOLE)
            TTI_INSN(P2_UNP_A_DVALID);
#endif
            TTI_INSN(P2_UNP_B_ROW);
            TTI_INSN(P2_UNP_A_ZERO);
#if defined(ARCH_WORMHOLE)
            TTI_INSN(P2_UNP_A_DVALID);
#endif
            ww = ww + 1 == wrap_at ? reset_to : ww + 1;
        } while (--cnt > 0 && ww / Z_TILES == grp);
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
    }
}
#endif
#ifdef TRISC_MATH
// Seed math of DEST tiles 0..cnt-1: bank pair 1 (b' face-0 row) writes DEST rows 0-15 and 32-47, bank pair 2
// (face-1 row) rows 16-31 and 48-63; srcA (zeroed) is re-read from row 0 for each face.
// ACC (the centred normalize): DEST += 0 - b'' onto the d*a products instead of seeding fresh.
template <bool ACC = false>
inline void p2_seed_math_window(uint32_t cnt) {
    constexpr uint32_t acc = ACC ? 1 : 0;
    for (uint32_t k = 0; k < cnt; ++k) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(k);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_A);
        TTI_INCRWC(0, 8, 0, 0);
        TTI_INCRWC(0, 8, 0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_ABD);
        TTI_INCRWC(0, 8, 0, 0);
        TTI_INCRWC(0, 8, 0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_A);
        TTI_INCRWC(0, 8, 0, 0);
        TTI_INCRWC(0, 8, 0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_ELWSUB(0, acc, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0);
        TTI_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_ABD);
    }
    math::clear_dst_reg_addr();
}
#endif
// Once per chunk: formats (srcA bf16 x, srcB Float32 a / b'), the ELWMUL ROW HiFi3 math init (its ADDR_MOD_0 also
// drives the seed) and the AB ROW unpack init with B = one row per face (its x-end also serves the seed).
ALWI void p2_init(uint32_t x_cb) {
    reconfig_data_format(x_cb, cb_bprime);
    state_configure(x_cb, dfb::chan_scale, __builtin_LINE());
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::ROW, MATH_FIDELITY>(
        x_cb, dfb::chan_scale, 0)));
    UNPACK((_llk_unpack_AB_init_<BroadcastType::ROW>(
        ckernel::DEFAULT_TENSOR_SHAPE, P2_ROWB_SHAPE, ckernel::Transpose::None)));
}
// DEST[0..cnt-1] = 0 - b'[ww...] (row broadcast), b' index advancing ww -> wrap_at -> reset_to.
ALWI void p2_seed_window(uint32_t cnt, uint32_t ww, uint32_t wrap_at, uint32_t reset_to) {
    UNPACK((p2_seed_unpack_window(cnt, ww, wrap_at, reset_to)));
    MATH((p2_seed_math_window(cnt)));
}
// DEST[dst] += x[xi] * a[w] (a as a row broadcast), HiFi3.
ALWI void p2_mul_tile(uint32_t x_cb, uint32_t xi, uint32_t w, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::ROW>(x_cb, dfb::chan_scale, xi, w)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::ROW,
          DST_ACCUM_MODE,
          MATH_FIDELITY,
          EltwiseBinaryReuseDestType::NONE>(x_cb, dfb::chan_scale, dst, true)));
}

// ---------------------------------------------------------------------------------------------------------------
// The centred normalize, DEST = (x + (-k)) * a - b'' for the cnt tiles of one DEST window.
// Why: the folded y = x*a - b' cancels two terms of size |mean|*rstd*|gamma| down to one of size |gamma|, and a / b'
// reach the FPU as tf32 (2^-11), so its error is ~2^-11 * |mean| / std (0.033 at mean/std = 100, measured). Here
// d = x - k is exact in fp32 DEST (bf16 operands), d moves to srcA as bf16 (exact while x is within 2x of k: the
// large-mean regime), and the tf32 a / b'' multiply / offset values of size ~|x - k| / std instead of |mean| / std.
// Three stock-or-seed FPU steps, each with its own init (once per window: this path runs only for groups whose
// |mean| * rstd exceeds the gate, centred_gate):
//   A  DEST[t]  = x + (-k)          add_tiles_bcast_rows (the pilot row, held through pass 2)
//   B  DEST[t]  = DEST[t] * a       mul_reuse_dest_tiles<DEST_TO_SRCA> (DEST -> srcA, a full tile on srcB)
//   C  DEST[t] += 0 - b''           the seed (p2_seed_*) with b'' (rows 16..31 of cb_bprime) and DEST accumulate
// Float32 input (SFPU_SHIFT, cnt < CHAIN_BLOCK): step A copies -k into slot t + 1 and x into slot t
// (the next tile's x then overwrites that -k), then fp32_centre_sfpu (d = x - k in fp32, rounded to what srcA
// multiplies exactly), since srcA would hold x as tf32.
// Tile t reads x tile xi (xi0, +1 per tile; when w wraps from wrap_at back to reset_to, xi skips the W - (wrap_at -
// reset_to) tiles of the row it does not cover) and channel tile w (w0, +1, wrapping).
NOINLINE_BLOCK_OP void centred_window(
    uint32_t x_cb, uint32_t cnt, uint32_t xi0, uint32_t w0, uint32_t wrap_at, uint32_t reset_to) {
    const uint32_t skip = W - (wrap_at - reset_to);
    if constexpr (SFPU_SHIFT) {
        fp32_shift_init(x_cb);
    } else {
        reconfig_data_format(x_cb, dfb::pilot_rows);
        add_bcast_rows_init(x_cb, dfb::pilot_rows);
    }
    uint32_t xi = xi0, w = w0;
    for (uint32_t t = 0; t < cnt; ++t) {
        if constexpr (SFPU_SHIFT) {
            copy_tile(dfb::pilot_rows, w, t + 1);
            copy_tile(dfb::input_f32, xi, t);
            MATH((_llk_math_eltwise_unary_sfpu_params_(fp32_centre_sfpu, t, ckernel::VectorMode::None)));
        } else {
            add_tiles_bcast_rows(x_cb, dfb::pilot_rows, xi, w, t);
        }
        if (w + 1 == wrap_at) {
            w = reset_to;
            xi += skip + 1;
        } else {
            ++w;
            ++xi;
        }
    }
    if constexpr (SFPU_SHIFT) {
        // Step B's MOVD2A reads the SFPU's results; srcA goes back to x_cb's tf32 so MOVD2A moves 19 bits.
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        reconfig_data_format(x_cb, dfb::chan_scale);
    } else {
        reconfig_data_format_srcb(dfb::chan_scale);
    }
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::chan_scale);
    w = w0;
    for (uint32_t t = 0; t < cnt; ++t) {
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::chan_scale, w, t);
        w = w + 1 == wrap_at ? reset_to : w + 1;
    }
    p2_init(x_cb);
    UNPACK((p2_seed_unpack_window<2>(cnt, w0, wrap_at, reset_to)));
    MATH((p2_seed_math_window<true>(cnt)));
}

// The gate: centred when any group lane of the stats page (mean * rstd, row 0 of faces 0 / 1, Float32) has
// |mean| * rstd above CENTRE_MR. The unpacker reads the waited page and hands the flag to the math thread (the
// cb_api read_tile_value pattern; the packer gets it too, so all three threads take the same branches). Below the
// gate the folded form's ~2^-11 * |mean| / std term stays under the bf16 output rounding; above it the centred
// form wins.
// Float32 (SFPU_SHIFT): both forms are compared, since either can be far above a Float32 output's rounding. The
// folded form's error is ~2^-11 * (|mean| * rstd + 1) (x truncated to tf32 on srcA); the centred form's is about half
// of ~2^-11 * (|mean - k| * rstd + 1) (d rounded, not truncated), which a pilot sample tens of std from its group mean
// (an outlier) makes the larger. Centred while max |mean'| * rstd (rows 16..31 of the page) <= max(2 * max |mean| *
// rstd, 2), compared as the bits of non-negative floats.
constexpr uint32_t CENTRE_MR_BITS = 0x40800000u;         // 4.0f
constexpr uint32_t F32_CENTRE_FLOOR_BITS = 0x40000000u;  // 2.0f
constexpr uint32_t F32_EXP_ONE = 0x00800000u;            // + 1 in the exponent field: x 2
ALWI bool centred_gate([[maybe_unused]] uint32_t page) {
    uint32_t flag = 0;
    UNPACK({
        invalidate_l1_cache();
        volatile uint32_t* v =
            reinterpret_cast<volatile uint32_t*>(get_tile_l1_byte_address(get_operand_id(dfb::group_stats), page));
        if constexpr (SFPU_SHIFT) {
            uint32_t mf = 0, mc = 0;  // max |mean| * rstd, max |mean'| * rstd (float bits)
            for (uint32_t j = 0; j < 16; ++j) {
                mf = std::max(mf, v[j] & 0x7FFFFFFFu);
                mf = std::max(mf, v[256 + j] & 0x7FFFFFFFu);
                mc = std::max(mc, v[512 + j] & 0x7FFFFFFFu);
                mc = std::max(mc, v[768 + j] & 0x7FFFFFFFu);
            }
            const uint32_t mf2 = mf >= 0x7F000000u ? 0x7F800000u : mf + F32_EXP_ONE;
            flag = static_cast<uint32_t>(mc <= std::max(mf2, F32_CENTRE_FLOOR_BITS));
        } else {
            for (uint32_t j = 0; j < 16; ++j) {
                flag |= static_cast<uint32_t>((v[j] & 0x7FFFFFFFu) > CENTRE_MR_BITS);
                flag |= static_cast<uint32_t>((v[256 + j] & 0x7FFFFFFFu) > CENTRE_MR_BITS);
            }
        }
        mailbox_write(ckernel::ThreadId::MathThreadId, flag);
        mailbox_write(ckernel::ThreadId::PackThreadId, flag);
    })
    MATH(flag = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(flag = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return flag != 0;
}

#ifdef TRISC_PACK
// Raw CB state on the packer (no DataflowBuffer call offers a producer-side "is there room" probe, which the
// consumer choice needs): free pages = capacity - (pushed - acked); the sequence word is stored straight into
// the reserved page (CB addresses are 16 B units on TRISC).
inline uint32_t pack_free_pages(uint32_t cb) {
    volatile tt_reg_ptr uint32_t* acked_ptr = get_cb_tiles_acked_ptr(cb);
    const uint16_t received = get_local_cb_interface(cb).tiles_received;
    const uint16_t acked = (uint16_t)reg_read((uint32_t)acked_ptr);
    return (uint16_t)(get_local_cb_interface(cb).fifo_num_pages - (uint16_t)(received - acked));
}
inline void pack_seq_word(uint32_t cb, uint32_t w) {
    DataflowBuffer seq_dfb(cb);
    seq_dfb.reserve_back(1);
    volatile uint32_t* word = reinterpret_cast<volatile uint32_t*>(seq_dfb.get_write_ptr() << 4);
    *word = w;
    // The push is a register write that does not wait for the L1 store; a blocking load of the same address does,
    // so the reader / writer never sees the page's previous word.
    (void)ckernel::load_blocking(word);
    seq_dfb.push_back(1);
}
#endif

// The output CB of pass-2 chunk q (DRAM interleaved: the first with a free chunk slot, writer's first, announced on
// its sequence CB). Only the packer touches the output CBs, so only it chooses; SHARDED packs into the output shard.
ALWI uint32_t output_cb_for([[maybe_unused]] uint32_t q) {
    uint32_t out_cb = dfb::output_tiles;
#ifdef TRISC_PACK
    if constexpr (!SHARDED) {
        for (;;) {
            if (pack_free_pages(dfb::output_tiles) >= T) {
                break;
            }
            if (pack_free_pages(dfb::output_b) >= T) {
                out_cb = dfb::output_b;
                break;
            }
        }
        pack_seq_word(out_cb == dfb::output_tiles ? uint32_t{dfb::out_seq_a} : uint32_t{dfb::out_seq_b}, q);
    }
#endif
    return out_cb;
}

// DEST = x*a - b' for n tiles of x_cb from tile x0 (x0 a multiple of W: tile i is channel tile i mod W) -> out_cb.
// The caller waits x, a and b'.
ALWI void normalize_tiles(uint32_t x_cb, uint32_t x0, uint32_t n, uint32_t out_cb, bool centred) {
    if (!centred) {
        p2_init(x_cb);
    }
    pack_reconfig_data_format(out_cb);
    DataflowBuffer out_dfb(out_cb);
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; i += P2_BLOCK) {
        const uint32_t cnt = n - i < P2_BLOCK ? n - i : P2_BLOCK;
        out_dfb.reserve_back(cnt);
        tile_regs_acquire();
        if (centred) {
            centred_window(x_cb, cnt, x0 + i, w, W, 0);
            for (uint32_t j = 0; j < cnt; ++j) {
                w = w + 1 == W ? 0 : w + 1;
            }
        } else {
            p2_seed_window(cnt, w, W, 0);
            for (uint32_t j = 0; j < cnt; ++j) {
                p2_mul_tile(x_cb, x0 + i + j, w, j);
                w = w + 1 == W ? 0 : w + 1;
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < cnt; ++j) {
            pack_tile(j, out_cb);
        }
        tile_regs_release();
        out_dfb.push_back(cnt);
    }
}

ALWI void normalize_chunk(uint32_t rows_valid, uint32_t q, bool centred) {
    constexpr uint32_t x_cb = dfb::input_keep;
    const uint32_t out_cb = output_cb_for(q);
    DataflowBuffer input_keep_dfb(dfb::input_keep);
    DataflowBuffer chan_scale_dfb(dfb::chan_scale);
    DataflowBuffer bprime_dfb(cb_bprime);
    input_keep_dfb.wait_front(T);
    chan_scale_dfb.wait_front(W);
    bprime_dfb.wait_front(W);
    const uint32_t n = rows_valid * W;
    normalize_tiles(x_cb, 0, n, out_cb, centred);
    push_pad(out_cb, T - n);
    input_keep_dfb.pop_front(T);
}

// Sharded RM (UNTILIZE_OUT): the same normalize, packed straight to the row-major output shard with
// pack_untilize_dest. Bypasses PackTile -> dfb::output_tiles ->
// untilize<>() (unpack + datacopy + pack again per tile): the normalized DEST block is untilized by the packer.
// DEST block = UB_RT tile rows x UB_CT tile columns (UB_CT | W, UB_CT * UB_RT <= P2_BLOCK, so the Float32 centred
// window keeps its -k slot); the packer writes row r of the block at r * W pages and column block b at b * UB_CT tiles
// of the reserved tile rows.
constexpr uint32_t largest_divisor_le(uint32_t n, uint32_t m) {
    for (uint32_t b = m; b > 1; --b) {
        if (n % b == 0) {
            return b;
        }
    }
    return 1;
}
constexpr uint32_t UB_CT = largest_divisor_le(W, P2_BLOCK);
constexpr uint32_t UB_RT = P2_BLOCK / UB_CT;
constexpr uint32_t UB_NB = W / UB_CT;

// rows tile rows of x_cb from ring tile row x_row0 -> out_cb, untilized (rows x W pages). The caller waits x, a, b'.
// out_cb is a template argument on purpose: a runtime CB id makes the packer's per-CB descriptor tables (formats,
// faces, face rows: 4 x 64 B) live data, which the firmware copies into local memory on every launch (+~230 ns on
// the pack thread's kernel start, measured).
template <uint32_t out_cb>
ALWI void normalize_untilize_rows(uint32_t x_cb, uint32_t x_row0, uint32_t rows, bool centred) {
    if (!centred) {
        p2_init(x_cb);
    }
    pack_untilize_dest_init<UB_CT, W>(out_cb);
    DataflowBuffer out_dfb(out_cb);
    for (uint32_t r0 = 0; r0 < rows; r0 += UB_RT) {
        const uint32_t rt = rows - r0 < UB_RT ? rows - r0 : UB_RT;
        out_dfb.reserve_back(rt * W);
        for (uint32_t b = 0; b < UB_NB; ++b) {
            const uint32_t c0 = b * UB_CT;
            tile_regs_acquire();
            if (centred) {
                centred_window(x_cb, rt * UB_CT, (x_row0 + r0) * W + c0, c0, c0 + UB_CT, c0);
            } else {
                p2_seed_window(rt * UB_CT, c0, c0 + UB_CT, c0);
                for (uint32_t r = 0; r < rt; ++r) {
                    for (uint32_t c = 0; c < UB_CT; ++c) {
                        p2_mul_tile(x_cb, (x_row0 + r0 + r) * W + c0 + c, c0 + c, r * UB_CT + c);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<UB_CT, W>(out_cb, rt, b);
            tile_regs_release();
        }
        out_dfb.push_back(rt * W);
    }
    pack_untilize_uninit(out_cb);
}

ALWI void normalize_untilize_chunk(uint32_t rows_valid, bool centred) {
    constexpr uint32_t x_cb = dfb::input_keep;
    DataflowBuffer input_keep_dfb(dfb::input_keep);
    DataflowBuffer chan_scale_dfb(dfb::chan_scale);
    DataflowBuffer bprime_dfb(cb_bprime);
    input_keep_dfb.wait_front(T);
    chan_scale_dfb.wait_front(W);
    bprime_dfb.wait_front(W);
    normalize_untilize_rows<dfb::output_rm>(x_cb, 0, rows_valid, centred);
    push_pad(dfb::output_rm, T - rows_valid * W);  // a short core's last chunk: the writer drains whole chunks
    input_keep_dfb.pop_front(T);
}

// Collapse: [1 x W] per-channel row x the map [W x 1] (in1, resident; popped only by MAP_ALIASED) -> one tile. The
// matmul keeps rows apart, so the sums row adds the channel lanes' hi values and row PARTIAL_LO_ROW their lo values;
// the post-compute re-splits the sums row for the root's sender sum, which reads the gathered rows as tf32
// (split_partial_vector), or (GATHER_ROWS == 1)
// folds the lo row back into it; without EXACT_MOMENTS the row is the plain fp32 sum of tf32 lanes (no post-compute).
ALWI void collapse_with_map(DataflowBuffer& in0, DataflowBuffer& map, DataflowBuffer& out) {
    matmul_block<
        false,
        false,
        LastBlockTarget::Out,
        OutputCBLayout::SubblockMajor,
        matmul_config::InitMode::Short,
        InputPolicy::WaitAndPopPerKBlock,
        InputPolicy::NoWaitNoPop,
        CollapsePostCompute>(in0, map, out, out, MatmulBlockShape::of(1, 1, 1, 1, W, 1));
}

#ifdef TRISC_MATH
// One row-group-0 vector of the finalize (face F in {0, 1}, column parity P), then its results stored to every
// vector of the same parity in faces F and F + 2 (row-groups 0..3) of the two output tiles. DEST in: tile 0 = -S1',
// tile 1 = -Q2 (the sender-sum matmul, rows identical), with inv_n of the same sign; tile 2 = -k (rows replicated).
// DEST out: tile 0 = rstd on every row; tile 1 = mean*rstd on rows 0..15 (faces 0 / 1) and mean'*rstd on rows
// 16..31 (faces 2 / 3), mean' = mean - k. The expand carries the row split through: b' = mean*rstd*gamma - beta
// (rows 0..15, the folded normalize's seed) and b'' = mean'*rstd*gamma - beta (rows 16..31, the centred one's).
// sfpi index = 8*face + 2*row_group + parity; a tile is 32 indices.
// var = Q2/n - mean'^2 with Q2 = Sigma (x - k)^2 (shift-corrected in fp32 before the collapse,
// moments_finish_sfpu), not T2/n - mean'*(mean' + k), whose T2 carries the |k| factor into the tf32 collapse.
static_assert(DST_ACCUM_MODE, "gn_finalize_sfpu runs on the op's fp32 DEST only");
// Register budget: the exact sqrt body needs most LREGs, so only `var` is live into it - inv_n / eps are loaded
// (SFPLOADI) where used; mean is parked in tile 2's row-group-0 slot (k is dead by then) and mean' in its
// row-group-1 slot (no other vector reads either) until rstd is stored.
template <int F, int P>
sfpi_inline void gn_finalize_vector(const uint32_t inv_n_bits, const uint32_t eps_bits) {
    constexpr int i = 8 * F + P;
    sfpi::vFloat var;
    {
        const sfpi::vFloat inv_n = ckernel::sfpu::Converter::as_float(inv_n_bits);
        const sfpi::vFloat mp = sfpi::vFloat(sfpi::dst_reg[i]) * inv_n;       // mean' = S1' / n
        const sfpi::vFloat q2 = sfpi::vFloat(sfpi::dst_reg[32 + i]) * inv_n;  // E[(x - k)^2]
        // DEST 2 holds -k: mp - (-k) rounds exactly like k + mp.
        sfpi::dst_reg[64 + i] = mp - sfpi::vFloat(sfpi::dst_reg[64 + i]);  // mean
        sfpi::dst_reg[64 + 2 + i] = mp;                                    // mean'
        var = q2 - mp * mp;
    }
    v_if(var < 0.0f) { var = 0.0f; }
    v_endif;
    var = var + sfpi::vFloat(ckernel::sfpu::Converter::as_float(eps_bits));
    sfpi::dst_reg[i] = var;
    const sfpi::vFloat rstd = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(sfpi::dst_reg[i]);
#pragma GCC unroll 4
    for (int rg = 0; rg < 4; ++rg) {
        sfpi::dst_reg[8 * F + 2 * rg + P] = rstd;
        sfpi::dst_reg[8 * (F + 2) + 2 * rg + P] = rstd;
    }
    // mean*rstd and mean'*rstd: one fp32 rounding each.
    const sfpi::vFloat mr = sfpi::vFloat(sfpi::dst_reg[64 + i]) * rstd;
#pragma GCC unroll 4
    for (int rg = 0; rg < 4; ++rg) {
        sfpi::dst_reg[32 + 8 * F + 2 * rg + P] = mr;
    }
    const sfpi::vFloat mpr = sfpi::vFloat(sfpi::dst_reg[64 + 2 + i]) * rstd;
#pragma GCC unroll 4
    for (int rg = 0; rg < 4; ++rg) {
        sfpi::dst_reg[32 + 8 * (F + 2) + 2 * rg + P] = mpr;
    }
}

// The 4 row-group-0 vectors (faces 0/1 x parities). A vector only writes its own parity in faces F and F + 2 (and
// its own tile-2 slot), and reads only its own row-group-0 slots, so no vector clobbers another's unread input.
sfpi_inline void gn_finalize_sfpu(const uint32_t inv_n_bits, const uint32_t eps_bits) {
    gn_finalize_vector<0, 0>(inv_n_bits, eps_bits);
    gn_finalize_vector<0, 1>(inv_n_bits, eps_bits);
    gn_finalize_vector<1, 0>(inv_n_bits, eps_bits);
    gn_finalize_vector<1, 1>(inv_n_bits, eps_bits);
}

// The EXACT_MOMENTS sender sum, in fp32 on the SFPU. The FPU sums the products of one MVMUL with a reduced-width
// accumulator, not as fp32 adds: (-1 tile) x gathered dropped a sender's lo row whole (12 binades under its hi), which
// var = Q2/n - mean'^2 then amplifies by (var + mean'^2) / var. A gathered tile holds one row per sender (GATHER_ROWS
// 1) or sender s's hi / lo on rows 2s / 2s + 1 (2); unused rows are zero. Lane row j of an SFPU vector is tile row
// 4 * row_group + j, so adding the 8 vectors of one column parity in faces F and F + 2 collects the tile rows = j
// (mod 4) on lane row j: hi rows on lane rows 0 / 2, lo rows on 1 / 3, summed apart until sender_sum_finalize_sfpu.
// RG: the row-groups (4 tile rows each, tile row 4 * j on lane row 0 of row-group j) to add; past the gathered rows
// they are all zero, and adding zero changes no sum.
template <int OFF, int RG = 8>
sfpi_inline void sender_sum_lane_rows(sfpi::vFloat& a0, sfpi::vFloat& a1, sfpi::vFloat& a2, sfpi::vFloat& a3) {
    a0 = sfpi::dst_reg[OFF + 0];
    a1 = sfpi::dst_reg[OFF + 1];
    a2 = sfpi::dst_reg[OFF + 8];
    a3 = sfpi::dst_reg[OFF + 9];
#pragma GCC unroll 7
    for (int j = 1; j < RG; ++j) {
        const int v = OFF + 16 * (j >> 2) + 2 * (j & 3);
        a0 = a0 + sfpi::vFloat(sfpi::dst_reg[v]);
        a1 = a1 + sfpi::vFloat(sfpi::dst_reg[v + 1]);
        a2 = a2 + sfpi::vFloat(sfpi::dst_reg[v + 8]);
        a3 = a3 + sfpi::vFloat(sfpi::dst_reg[v + 9]);
    }
}
template <int OFF>
sfpi_inline void sender_sum_store(sfpi::vFloat a0, sfpi::vFloat a1, sfpi::vFloat a2, sfpi::vFloat a3) {
    sfpi::dst_reg[OFF + 0] = a0;
    sfpi::dst_reg[OFF + 1] = a1;
    sfpi::dst_reg[OFF + 8] = a2;
    sfpi::dst_reg[OFF + 9] = a3;
}
// R > 1: the first pair (S at DEST 0, Q at DEST 1) -> running lane-row sums in each tile's row-group-0 vectors.
sfpi_inline void sender_sum_first_sfpu() {
    sfpi::vFloat a0, a1, a2, a3;
    sender_sum_lane_rows<0>(a0, a1, a2, a3);
    sender_sum_store<0>(a0, a1, a2, a3);
    sender_sum_lane_rows<32>(a0, a1, a2, a3);
    sender_sum_store<32>(a0, a1, a2, a3);
}
// R > 1: the next gathered tile of one moment, staged at DEST 3, onto that moment's running sums (tile OFF).
template <int OFF>
sfpi_inline void sender_sum_add_sfpu() {
    sfpi::vFloat a0, a1, a2, a3;
    sender_sum_lane_rows<96>(a0, a1, a2, a3);
    sender_sum_store<OFF>(
        sfpi::vFloat(sfpi::dst_reg[OFF + 0]) + a0,
        sfpi::vFloat(sfpi::dst_reg[OFF + 1]) + a1,
        sfpi::vFloat(sfpi::dst_reg[OFF + 8]) + a2,
        sfpi::vFloat(sfpi::dst_reg[OFF + 9]) + a3);
}
// One moment's lane-row sums of tile OFF: from the gathered tile's row-groups that hold rows (FROM_TILES, R == 1),
// else the running sums.
constexpr int SENDER_ROW_GROUPS = static_cast<int>(GATHERED_ROWS < 32 ? (GATHERED_ROWS + 3) / 4 : 8);
template <bool FROM_TILES, int OFF>
sfpi_inline void sender_sum_moment(sfpi::vFloat& a0, sfpi::vFloat& a1, sfpi::vFloat& a2, sfpi::vFloat& a3) {
    if constexpr (FROM_TILES) {
        sender_sum_lane_rows<OFF, SENDER_ROW_GROUPS>(a0, a1, a2, a3);
    } else {
        a0 = sfpi::dst_reg[OFF + 0];
        a1 = sfpi::dst_reg[OFF + 1];
        a2 = sfpi::dst_reg[OFF + 8];
        a3 = sfpi::dst_reg[OFF + 9];
    }
}
// rows: v (one of the row-group-0 vectors 0, 1, 8, 9) on every row-group of its face (OFF + v + 2 * rg).
template <int OFF>
sfpi_inline void sender_sum_store_rows(sfpi::vFloat r0, sfpi::vFloat r1, sfpi::vFloat r2, sfpi::vFloat r3) {
#pragma GCC unroll 4
    for (int rg = 0; rg < 4; ++rg) {
        sfpi::dst_reg[OFF + 0 + 2 * rg] = r0;
        sfpi::dst_reg[OFF + 1 + 2 * rg] = r1;
        sfpi::dst_reg[OFF + 8 + 2 * rg] = r2;
        sfpi::dst_reg[OFF + 9 + 2 * rg] = r3;
    }
}
// The totals of both moments and the finalize, in one SFPU pass over the four row-group-0 vectors of each tile (v = 0,
// 1, 8, 9: face 0 / 1 x column parity). Lane row j of a vector holds the tile rows = j (mod 4): hi rows on lane rows 0
// / 2, lo rows on 1 / 3. SFPTRANSP (LREG 0..3 and LREG 4..7, each group on its own) swaps lane row j of LREG i with
// lane row i of LREG j, so after it register j holds lane row j of all four vectors, vector i on lane row i: (hi + hi)
// + (lo + lo) then adds the small lo sum last and leaves the four vectors' column totals in one register. The finalize
// is lanewise, so it runs once on that transposed layout (gn_finalize_vector's arithmetic, operation for operation)
// instead of once per vector, and a transpose of four copies of each result puts vector i's on every lane row of i.
// DEST in: tiles 0 / 1 = S1' / Q2 (gathered tiles or running sums), tile 2 = k as copied (row 0; rows 1..31 zero, so
// the k transpose leaves vector i's k on lane row i of register 0). DEST out as gn_finalize_sfpu; tile 2 is scratch.
template <bool FROM_TILES>
sfpi_inline void sender_sum_finalize_sfpu(const uint32_t inv_n_bits, const uint32_t eps_bits) {
    // Register budget: the transposes take all eight LREGs and the exact sqrt body most of them, so mean and mean'
    // wait in tile 2's row-group-0 / row-group-1 slots of vector 0 (64 / 66).
    {
        sfpi::vFloat a0, a1, a2, a3;
        sender_sum_moment<FROM_TILES, 0>(a0, a1, a2, a3);
        sfpi::vFloat k = sfpi::dst_reg[64], k1 = sfpi::dst_reg[65], k2 = sfpi::dst_reg[72], k3 = sfpi::dst_reg[73];
        sfpi::subvec_transp(a0, a1, a2, a3, k, k1, k2, k3);
        const sfpi::vFloat mp = ((a0 + a2) + (a1 + a3)) * sfpi::vFloat(ckernel::sfpu::Converter::as_float(inv_n_bits));
        const sfpi::vFloat mean = mp + k;
        sfpi::dst_reg[64] = mean;
#ifdef GN_STATS_OUT
        // mean*rstd overwrites 64; the export keeps mean in tile 2's row-group-2 slot of vector 0, which no step reads.
        sfpi::dst_reg[68] = mean;
#endif
        sfpi::dst_reg[66] = mp;  // mean'
    }
    sfpi::vFloat var;
    {
        sfpi::vFloat a0, a1, a2, a3;
        sender_sum_moment<FROM_TILES, 32>(a0, a1, a2, a3);
        sfpi::vFloat z4 = 0.0f, z5 = 0.0f, z6 = 0.0f, z7 = 0.0f;
        sfpi::subvec_transp(a0, a1, a2, a3, z4, z5, z6, z7);
        const sfpi::vFloat q2 = ((a0 + a2) + (a1 + a3)) * sfpi::vFloat(ckernel::sfpu::Converter::as_float(inv_n_bits));
        const sfpi::vFloat mp = sfpi::dst_reg[66];
        var = q2 - mp * mp;
    }
    v_if(var < 0.0f) { var = 0.0f; }
    v_endif;
    var = var + sfpi::vFloat(ckernel::sfpu::Converter::as_float(eps_bits));
    const sfpi::vFloat rstd = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(var);
    // mean*rstd and mean'*rstd: one fp32 rounding each.
    sfpi::dst_reg[64] = sfpi::vFloat(sfpi::dst_reg[64]) * rstd;
    sfpi::dst_reg[66] = sfpi::vFloat(sfpi::dst_reg[66]) * rstd;
    {
        sfpi::vFloat r0 = rstd, r1 = rstd, r2 = rstd, r3 = rstd;
        sfpi::vFloat m0 = sfpi::dst_reg[64];
        sfpi::vFloat m1 = m0, m2 = m0, m3 = m0;
        sfpi::subvec_transp(r0, r1, r2, r3, m0, m1, m2, m3);
        sender_sum_store_rows<0>(r0, r1, r2, r3);   // rstd, faces 0 / 1
        sender_sum_store_rows<16>(r0, r1, r2, r3);  // rstd, faces 2 / 3
        sender_sum_store_rows<32>(m0, m1, m2, m3);  // mean*rstd, rows 0..15
    }
    {
        sfpi::vFloat p0 = sfpi::dst_reg[66];
        sfpi::vFloat p1 = p0, p2 = p0, p3 = p0, p4 = p0, p5 = p0, p6 = p0, p7 = p0;
        sfpi::subvec_transp(p0, p1, p2, p3, p4, p5, p6, p7);
        sender_sum_store_rows<48>(p0, p1, p2, p3);  // mean'*rstd, rows 16..31
    }
#ifdef GN_STATS_OUT
    {
        // mean on rows 0..15 of tile 2 (scratch from here on), for the export pack.
        sfpi::vFloat s0 = sfpi::dst_reg[68];
        sfpi::vFloat s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        sfpi::subvec_transp(s0, s1, s2, s3, s4, s5, s6, s7);
        sender_sum_store_rows<64>(s0, s1, s2, s3);
    }
#endif
}
#endif

// gn_finalize_sfpu / sender_sum_finalize_sfpu run inside finalize_raw's DEST window (below) and leave [rstd, mean*rstd
// | mean'*rstd] in DST 0/1 for the pack. RAW SFPU: bypasses the eltwise_chain finalize (CopyTile x3 + 8 full-tile SFPU
// ops + 2 PackTile, each SFPU op over all 32 vectors) - the chain has no vector scope and cannot run inside a matmul's
// DEST window. Measured (root finalize zone): unet_rm_ip_1024x1280 whole op 27.1 -> 24.3 us with the publish hand-off;
// mean*rstd is computed here too.

constexpr auto cb_fin_out = dfb::stats_out;  // the root's writer multicasts it into dfb::group_stats
constexpr uint32_t N_STATS = 2 * NU + 1;     // dfb::group_stats pages: [rstd, mean*rstd] per image, then e
constexpr uint32_t E_IDX = 2 * NU;           // e's page

// RAW LLK (bypasses compute_kernel_lib::matmul_block + a finalize PostComputeFn): the helper acquires DEST
// itself after its input waits, so nothing can be staged in the DEST window ahead of the gathered partials. Here the k
// tile goes to DEST 2 before the gather wait. EXACT_MOMENTS: k, then the gathered tiles, are copied to DEST (srcA: hi
// rows whole, lo rows and a Float32 k as tf32, which only mean / b' sees) and sender_sum_finalize_sfpu sums and
// finalizes them with inv_n. Otherwise the -1 tile is in0 of every product (no ones tiles): -1 tile x [k row; zero
// rows] = -k on every row (exact for a bf16 k), then the sender sum, so -S1' / -Q2 / -k feed gn_finalize_sfpu with
// -inv_n.
// One finalize per image of the unit (n_img): its R gathered pairs (image i at pair offset R*i) -> [rstd, mean*rstd]
// in dfb::stats_out (2 pages per image, image order).
constexpr uint32_t SENDER_SUM_STAGE_DST = 3;  // R > 1: a gathered tile past the first pair (sfpi offset 96)
// Both finalize paths leave mean on row 0 of DEST tile 2 (gn_finalize_vector: rows 0..3; sender_sum_finalize_sfpu:
// rows 0..15) and rstd on every row of tile 0.
constexpr uint32_t STATS_MEAN_DST = 2;

// After the finalize's tile_regs_commit: [rstd, mean*rstd] -> dfb::stats_out. GN_STATS_OUT (root, mean / rstd
// requested) first packs [mean, rstd] to dfb::stats_export; the packer rounds the fp32 DEST to the stats dtype, so the
// writer only moves elements. The dfb::stats_out pack runs as without the export, so the output does not change.
ALWI void pack_finalize() {
    DataflowBuffer fin_out_dfb(cb_fin_out);
    fin_out_dfb.reserve_back(2);
#ifdef GN_STATS_OUT
    DataflowBuffer stats_export_dfb(dfb::stats_export);
    stats_export_dfb.reserve_back(2);
    PACK((pack_reconfig_data_format(dfb::stats_export)));
    tile_regs_wait();
    pack_tile(STATS_MEAN_DST, dfb::stats_export);
    pack_tile(0, dfb::stats_export);
    stats_export_dfb.push_back(2);
    PACK((pack_reconfig_data_format(cb_fin_out)));
#else
    PACK((pack_reconfig_data_format(cb_fin_out)));
    tile_regs_wait();
#endif
    pack_tile(0, cb_fin_out);
    pack_tile(1, cb_fin_out);
    tile_regs_release();
    fin_out_dfb.push_back(2);
}

constexpr bool SENDER_SUM_ONE_PAIR = R == 1;
ALWI void finalize_raw(uint32_t inv_n_bits, uint32_t eps_bits, uint32_t n_img) {
    DataflowBuffer group_shift_dfb(dfb::group_shift);  // root: k per group lane in row 0, rows 1..31 zero
    DataflowBuffer gathered_dfb(dfb::gathered_partials);
    group_shift_dfb.wait_front(1);
    if constexpr (EXACT_MOMENTS) {
        // dfb::group_shift and dfb::gathered_partials are both Float32: one srcA format and one copy init serve every
        // copy, and the SFPU constants of the sqrt survive the copies, so all three inits run once per call. A Float32
        // k (SFPU_SHIFT) is unpacked straight to DEST (UnpackToDestFp32), with its own format and copy init: srcA
        // would truncate it to tf32, a 2^-11 * |k| error in mean that the folded normalize (centred_gate) passes on.
        reconfig_data_format_srca(dfb::gathered_partials);
        copy_init(dfb::gathered_partials);
        rsqrt_tile_init();
        for (uint32_t i = 0; i < n_img; ++i) {
            tile_regs_acquire();
            if constexpr (SFPU_SHIFT) {
                // An UnpackToDestFp32 CB unpacks with output format Float32, a srcA one with Tf32, and the copy
                // init / copy_tile LLK asserts check the field, so k gets its own srcA format around its copy. The
                // copied bits do not depend on it: an unpack to DEST reads Tf32 as FP32.
                reconfig_data_format_srca(dfb::gathered_partials, dfb::group_shift);
                copy_init(dfb::group_shift);
                copy_tile(dfb::group_shift, 0, 2);
                reconfig_data_format_srca(dfb::group_shift, dfb::gathered_partials);
                copy_init(dfb::gathered_partials);
            } else {
                copy_tile(dfb::group_shift, 0, 2);
            }
            if (i == 0) {
                MaybeDeviceZoneScope("c_wait_gather");
                gathered_dfb.wait_front(2 * R * NU);
            }
            MaybeDeviceZoneScope("c_finalize");
            const uint32_t pair0 = 2 * R * i;
            copy_tile(dfb::gathered_partials, pair0, 0);
            copy_tile(dfb::gathered_partials, pair0 + 1, 1);
            if constexpr (R > 1) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(sender_sum_first_sfpu, 0, ckernel::VectorMode::None)));
                for (uint32_t k = 1; k < R; ++k) {
                    // The SFPU done step does not hold the FPU, so each copy into the stage slot waits here until the
                    // previous pass has read it.
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                    copy_tile(dfb::gathered_partials, pair0 + 2 * k, SENDER_SUM_STAGE_DST);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(sender_sum_add_sfpu<0>, 0, ckernel::VectorMode::None)));
                    MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
                    copy_tile(dfb::gathered_partials, pair0 + 2 * k + 1, SENDER_SUM_STAGE_DST);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(sender_sum_add_sfpu<32>, 0, ckernel::VectorMode::None)));
                }
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                sender_sum_finalize_sfpu<SENDER_SUM_ONE_PAIR>, 0, ckernel::VectorMode::None, inv_n_bits, eps_bits)));
            tile_regs_commit();
            pack_finalize();
        }
    } else {
        constexpr uint32_t in0 = dfb::neg_one;
        for (uint32_t i = 0; i < n_img; ++i) {
            tile_regs_acquire();
            reconfig_data_format(dfb::group_shift, in0);  // srcA = in1 (Float32), srcB = in0 (the -1 tile, bf16)
            matmul_init(in0, dfb::group_shift);
            matmul_tiles(in0, dfb::group_shift, 0, 0, 2);
            if (i == 0) {
                MaybeDeviceZoneScope("c_wait_gather");
                gathered_dfb.wait_front(2 * R * NU);
            }
            MaybeDeviceZoneScope("c_finalize");
            for (uint32_t k = 0; k < R; ++k) {
                matmul_tiles(in0, dfb::gathered_partials, 0, 2 * (R * i + k), 0);
                matmul_tiles(in0, dfb::gathered_partials, 0, 2 * (R * i + k) + 1, 1);
            }
            rsqrt_tile_init();
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                gn_finalize_sfpu, 0, ckernel::VectorMode::None, inv_n_bits ^ 0x80000000u, eps_bits)));
            tile_regs_commit();
            pack_finalize();
        }
    }
    gathered_dfb.pop_front(2 * R * NU);
    group_shift_dfb.pop_front(1);
}

// RAW LLK (bypasses compute_kernel_lib::matmul_block for the two expand products only; measured, expand stage
// unet_rm_ip_1024x1280 2.76 -> 1.29 us, whole op 27.1 -> 25.4 us). Mechanism: (1)
// the helper packs every subblock it computes, so a W = 5 / 7 / 10 / 15 row can only be tiled by the largest divisor of
// W that fits DEST (1 / 1 / 2 / 3 tiles): one DEST handshake + pack per 1..3 tiles. Here the last subblock overlaps its
// predecessor and packs only its new tiles (pack_block from a DEST offset), so every subblock is a full 4-tile
// DEST half (W = 5: 2 subblocks instead of 5) with a single short init per product. (2) Under fp32_dest_acc_en
// the helper re-issues pack_reconfig_data_format on every subblock; here once per product.
// Both products read in0 from dfb::group_stats ([rstd, mean*rstd] per image, then e; waited by the caller): inner tile
// 0 at in0_off, inner tile 1 (the beta map's) at E_IDX. They share one init (same CBs, formats, subblock; rt_dim = 1,
// so kt_dim only has to match the init).
template <uint32_t K, bool INIT>
ALWI void expand_matmul(uint32_t in0_cb, uint32_t in0_off, uint32_t in1_cb, uint32_t out_cb) {
    if constexpr (INIT) {
        reconfig_data_format(in1_cb, in0_cb);
        PACK((pack_reconfig_data_format(out_cb)));
        ckernel::matmul_block_init(in0_cb, in1_cb, EXP_TRANSPOSE, EXP_SBW_E, 1, K_B);
    }
    DataflowBuffer out_dfb(out_cb);
    for (uint32_t sb = 0; sb < EXP_NSB; ++sb) {
        const bool last = sb == EXP_NSB - 1;
        const uint32_t n0 = last ? W - EXP_SBW_E : sb * EXP_SBW_E;
        const uint32_t n_out = last ? EXP_LAST : EXP_SBW_E;
        tile_regs_acquire();
        for (uint32_t k = 0; k < K; ++k) {
            ckernel::matmul_block(
                in0_cb, in1_cb, k == 0 ? in0_off : E_IDX, k * W + n0, 0, EXP_TRANSPOSE, EXP_SBW_E, 1, K_B);
        }
        tile_regs_commit();
        out_dfb.reserve_back(n_out);
        tile_regs_wait();
        pack_block(EXP_SBW_E - n_out, out_cb, n_out);
        tile_regs_release();
        out_dfb.push_back(n_out);
    }
}

// The unit root's combine (members skip it). The role is a runtime argument; the branch lives in this out-of-line
// call so the block loops carry no role test to unswitch on (two copies of a per-block body would not fit the
// kernel-config ring under the watcher build).
NOINLINE_BLOCK_OP void finalize_if_root(bool is_root, uint32_t inv_n_bits, uint32_t eps_bits, uint32_t n_img) {
    if (is_root) {
        finalize_raw(inv_n_bits, eps_bits, n_img);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t num_blocks = get_arg(args::num_blocks);
    const uint32_t rows_core = get_arg(args::rows_core);
    const uint32_t resident_chunks = get_arg(args::resident_chunks);
    const uint32_t inv_n_bits = get_arg(args::inv_n_bits);
    const uint32_t eps_bits = get_arg(args::eps_bits);  // common to every core; a cache hit rewrites it
    const bool is_root = get_arg(args::is_root) != 0;
    // NU == 1 (every unit holds one image: all even shards, DRAM) folds the per-image loops to their constant trip.
    const uint32_t n_img_rt = get_arg(args::n_img);        // images of the unit (root: statistic sets)
    const uint32_t seg_img0_rt = get_arg(args::seg_img0);  // unit image of this core's first segment
    const uint32_t n_img = NU == 1 ? 1 : n_img_rt;
    const uint32_t seg_img0 = NU == 1 ? 0 : seg_img0_rt;
    const uint32_t w_valid = get_arg(args::w_valid);        // TILE: channel tiles holding data
    const uint32_t vc_arg = get_arg(args::vc);              // sharded: valid channels of the slice
    const uint32_t unit_start = get_arg(args::unit_start);  // interleaved: block b's unit
    const uint32_t n_ops = get_arg(args::n_ops);
    [[maybe_unused]] const auto ops = get_arg(args::ops);  // n_ops op words
    const uint32_t vc = SHARDED ? vc_arg : P;

    DataflowBuffer chan_scale_cb(dfb::chan_scale);
    DataflowBuffer chan_work_cb(dfb::chan_work);
    DataflowBuffer map_cb(dfb::group_map);
    DataflowBuffer local_partials_cb(dfb::local_partials);

    compute_kernel_hw_startup<ckernel::SrcOrder::Reverse>(dfb::chan_scale, dfb::group_map, dfb::local_partials);

    // The constant -1 tile (bf16, in0 of the root finalize's -k and sender-sum matmuls), resident for the whole
    // kernel. Only the unit root reads it.
    if (is_root) {
        DataflowBuffer neg_one_dfb(dfb::neg_one);
        eltwise_chain(
            IterationShape::one_tile(), FillScalar<Dst::D0>{-1.0f}, PackTile<output(dfb::neg_one)>{neg_one_dfb});
    }

    const uint32_t num_chunks = (rows_core + CHUNK_HT - 1) / CHUNK_HT;
    const uint32_t K = resident_chunks < num_chunks ? resident_chunks : num_chunks;
    const uint32_t first_resident = num_chunks - K;
    auto rows_valid_of = [&](uint32_t j) {
        const uint32_t rows_left = rows_core - j * CHUNK_HT;
        return rows_left < CHUNK_HT ? rows_left : CHUNK_HT;
    };

    if constexpr (SHARDED && OPS) {
        // ================= Sharded, fully resident: one block, the core's shard as op words =================
        // Pieces in shard row order: each pushes its tile rows to the input ring (TILE: the shard itself, credited by
        // the reader); OP_SEG_END closes an image segment, which gets its own statistic set (partials, a / b').
        uint32_t ring_tiles = num_chunks * T;  // TILE: the reader's credits (the whole valid shard)
        // -k per channel (row 0), held through pass 2 (centred normalize).
        DataflowBuffer pilot_rows_dfb(dfb::pilot_rows);
        DataflowBuffer group_stats_dfb(dfb::group_stats);
        {
            MaybeDeviceZoneScope("c_pass1");
            DataflowBuffer x_dfb(dfb::input_tiles);
            DataflowBuffer group_map_dfb(dfb::group_map);
            if constexpr (IS_RM) {
                uint32_t ring_rows = 0;
                for (uint32_t i = 0; i < n_ops; ++i) {
                    const uint32_t op = ops[i];
                    if (op & OP_SKIP) {
                        // A staged position the shard FIFO steps over (its rows come from dfb::rm_stage_in).
                        DataflowBuffer rm_dfb(dfb::input_rm);
                        rm_dfb.wait_front(W);
                        rm_dfb.pop_front(W);
                        continue;
                    }
                    tilize_piece(op & OP_ROWS, (op & OP_STAGED) != 0);
                    ring_rows += op & OP_ROWS;
                }
                ring_tiles = ring_rows * W;
            }
            {
                MaybeDeviceZoneScope("c_wait_pilot");
                pilot_rows_dfb.wait_front(W);
            }
            x_dfb.wait_front(ring_tiles);
            bool map_ready = false;
            uint32_t row0 = 0, seg_rows = 0;
            for (uint32_t i = 0; i < n_ops; ++i) {
                const uint32_t op = ops[i];
                if (op & OP_SKIP) {
                    continue;
                }
                seg_rows += op & OP_ROWS;
                if (op & OP_SEG_END) {
                    if constexpr (PAD_HR != 0) {
                        moments_rows(row0, seg_rows | (op & OP_PAD_END), true, true, w_valid, vc);
                    } else {
                        moments_rows(row0, seg_rows, true, true, w_valid, vc);
                    }
                    if (!map_ready) {
                        // Resident for the whole kernel (matmul in1, NoWaitNoPop); the reader builds it in pass 1's
                        // shadow.
                        MaybeDeviceZoneScope("c_wait_map");
                        group_map_dfb.wait_front(W);
                        map_ready = true;
                    }
                    MaybeDeviceZoneScope("c_collapse");
                    collapse_with_map(chan_scale_cb, map_cb, local_partials_cb);
                    collapse_with_map(chan_work_cb, map_cb, local_partials_cb);
                    row0 += seg_rows;
                    seg_rows = 0;
                }
            }
            x_dfb.pop_front(ring_tiles);
            if constexpr (MAP_ALIASED) {
                group_map_dfb.pop_front(W);  // every segment has collapsed: the reader may overwrite the map
            }
            // dfb::pilot_rows stays: the centred normalize reads -k in pass 2 (popped at the end).
        }
        finalize_if_root(is_root, inv_n_bits, eps_bits, n_img);
        {
            MaybeDeviceZoneScope("c_wait_stats");
            group_stats_dfb.wait_front(N_STATS);
        }
        if constexpr (HAS_GAMMA) {
            MaybeDeviceZoneScope("c_wait_affine");
            DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
            gamma_rows_dfb.wait_front(K_B * W);
        }
        // ---------------- pass 2: per segment, expand its image's a / b', normalize its pieces ----------------
        MaybeDeviceZoneScope("c_pass2");
        constexpr uint32_t x_cb = dfb::input_keep;
        DataflowBuffer input_keep_dfb(dfb::input_keep);
        input_keep_dfb.wait_front(ring_tiles);
        uint32_t img = seg_img0, xrow = 0;
        bool expanded = false, centred = false;
        for (uint32_t i = 0; i < n_ops; ++i) {
            DataflowBuffer chan_scale_dfb(dfb::chan_scale);
            DataflowBuffer bprime_dfb(cb_bprime);
            const uint32_t op = ops[i];
            if (op & OP_SKIP) {
                if constexpr (IS_RM) {
                    push_pad(dfb::output_rm, W);  // the output shard FIFO steps over the staged position
                }
                continue;
            }
            if (!expanded) {
                MaybeDeviceZoneScope("c_expand");
                expand_matmul<1, true>(dfb::group_stats, 2 * img, cb_amap, dfb::chan_scale);
                expand_matmul<K_B, false>(dfb::group_stats, 2 * img + 1, cb_amap, dfb::chan_work);
                centred = centred_gate(2 * img + 1);
                chan_scale_dfb.wait_front(W);
                bprime_dfb.wait_front(W);
                expanded = true;
            }
            const uint32_t rows = op & OP_ROWS;
            if constexpr (IS_RM) {
                if (HAS_STAGE && (op & OP_STAGED)) {
                    normalize_untilize_rows<dfb::rm_stage_out>(x_cb, xrow, rows, centred);
                } else {
                    normalize_untilize_rows<dfb::output_rm>(x_cb, xrow, rows, centred);
                }
            } else {
                normalize_tiles(x_cb, xrow * W, rows * W, dfb::output_tiles, centred);
            }
            xrow += rows;
            if (op & OP_SEG_END) {
                chan_scale_dfb.pop_front(W);
                bprime_dfb.pop_front(W);
                ++img;
                expanded = false;
            }
        }
        if constexpr (!IS_RM) {
            push_pad(dfb::output_tiles, ring_tiles - xrow * W);  // the writer drains the reader's credit count
        }
        input_keep_dfb.pop_front(ring_tiles);
        pilot_rows_dfb.pop_front(W);
        group_stats_dfb.pop_front(N_STATS);
        if constexpr (HAS_GAMMA) {
            DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
            gamma_rows_dfb.pop_front(K_B * W);
        }
        return;
    }

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        // Interleaved C % 32 != 0: the unit's last column slice holds VC_LAST channels in
        // ceil(VC_LAST / 32) tiles; pass 1 skips the tiles past them and COL_MASK zeroes the pad lanes after the
        // column collapse. Pass 2 normalizes every ring tile; the writers store only the valid ones.
        const bool part = !SHARDED && VC_LAST < P && (unit_start + blk) % GX == GX - 1;
        const uint32_t vc_blk = part ? VC_LAST : vc;
        const uint32_t w_blk = part ? (VC_LAST + 31) / 32 : W;
        // ---------------- accumulate_moments (pass 1) ----------------
        {
            MaybeDeviceZoneScope("c_pass1");
            // The pilot (-k) is built by the reader after its pass-1 credit pushes (sharded) / chunk 0 (DRAM): RM
            // tilizes first, and the wait sits right before the first moments walk.
            auto wait_pilot = [] {
                MaybeDeviceZoneScope("c_wait_pilot");
                DataflowBuffer pilot_rows_dfb(dfb::pilot_rows);
                pilot_rows_dfb.wait_front(W);
            };
            DataflowBuffer x_dfb(dfb::input_tiles);
            if (SHARDED && K == num_chunks) {
                // The whole shard is (or becomes) resident: one window-major walk over all rows_core tile rows, so
                // the accumulators never leave DEST (no spill / reload). RM: tilize every chunk first (the ring
                // holds them contiguously: only the last chunk can be ragged, and its pad sits at its end).
                if constexpr (IS_RM) {
                    for (uint32_t j = 0; j < num_chunks; ++j) {
                        tilize_chunk(rows_valid_of(j));
                    }
                }
                wait_pilot();
                x_dfb.wait_front(num_chunks * T);
                moments_rows(0, rows_core, true, true, W, vc);
                x_dfb.pop_front(num_chunks * T);
            } else {
                for (uint32_t j = 0; j < num_chunks; ++j) {
                    const uint32_t rows_valid = rows_valid_of(j);
                    if constexpr (IS_RM) {
                        tilize_chunk(rows_valid);
                    }
                    x_dfb.wait_front(T);
                    if (j == 0) {
                        wait_pilot();
                    }
                    moments_rows(0, rows_valid, j == 0, j + 1 == num_chunks, w_blk, vc_blk);
                    x_dfb.pop_front(T);
                    if (j < first_resident) {
                        DataflowBuffer input_keep_dfb(dfb::input_keep);
                        skip_chunk(input_keep_dfb);  // streamed head chunk: not held for pass 2
                    }
                }
            }
            // dfb::pilot_rows stays: the centred normalize reads -k in pass 2 (popped at the block's end; the reader
            // builds the next block's pilot only after this block's output share is done).
        }
        DataflowBuffer group_map_dfb(dfb::group_map);
        if (blk == 0) {
            // The map is resident for the whole kernel (matmul in1, NoWaitNoPop). It is first read here, so the reader
            // builds it in pass 1's shadow.
            MaybeDeviceZoneScope("c_wait_map");
            group_map_dfb.wait_front(W);
        }
        {
            MaybeDeviceZoneScope("c_collapse");
            // ---------------- collapse_to_group_partials ----------------
            // [1 x W] per-channel row x [W x 1] map -> one tile; row 0 holds the G_core group lanes.
            collapse_with_map(chan_scale_cb, map_cb, local_partials_cb);
            collapse_with_map(chan_work_cb, map_cb, local_partials_cb);
        }
        if constexpr (MAP_ALIASED) {
            // A sharded core runs one block, so this is the map's last read. Popped before the pre-tilize below,
            // which waits on the reader's pass-2 credits, and the reader issues those only after it has seen this pop.
            group_map_dfb.pop_front(W);
        }

        // RM stall shadow: tilize the first pass-2 re-read chunk before blocking on the combine.
        bool pretilized = false;
        if constexpr (IS_RM) {
            if (first_resident > 0) {
                if constexpr (SHARDED) {
                    DataflowBuffer rm_dfb(dfb::input_rm);
                    for (uint32_t j = num_chunks; j < SHARD_CHUNKS; ++j) {
                        rm_dfb.wait_front(T);
                        rm_dfb.pop_front(T);
                    }
                }
                tilize_chunk(rows_valid_of(0));
                pretilized = true;
            }
        }

        // ---------------- combine_group_stats (root) ----------------
        finalize_if_root(is_root, inv_n_bits, eps_bits, 1);

        // ---------------- expand_stats_to_channels ----------------
        bool centred = false;
        DataflowBuffer group_stats_dfb(dfb::group_stats);
        {
            // The combine round trip seen from this core: [rstd, mean] multicast back from the unit root.
            MaybeDeviceZoneScope("c_wait_stats");
            group_stats_dfb.wait_front(N_STATS);
        }
        if constexpr (HAS_GAMMA) {
            // The reader builds the gamma / beta maps in the combine's stall shadow.
            MaybeDeviceZoneScope("c_wait_affine");
            DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
            gamma_rows_dfb.wait_front(K_B * W);
        }
        {
            MaybeDeviceZoneScope("c_expand");
            // a = rstd x amap; b' = [mr, e] x [amap; bmap] (in0 tiles 1..K_B of dfb::group_stats).
            expand_matmul<1, true>(dfb::group_stats, 0, cb_amap, dfb::chan_scale);
            expand_matmul<K_B, false>(dfb::group_stats, 1, cb_amap, dfb::chan_work);
            centred = centred_gate(1);
            group_stats_dfb.pop_front(N_STATS);
            if constexpr (HAS_GAMMA) {
                DataflowBuffer gamma_rows_dfb(dfb::gamma_rows);
                gamma_rows_dfb.pop_front(K_B * W);
            }
        }

        // ---------------- normalize_block (pass 2): resident chunks first, then re-reads ----------------
        // dfb::input_keep already fronts the resident tail; the re-read head lands behind it.
        // In place (sharded, the output CBs are the input shard's bytes) needs no extra ordering: TILE packs tile i
        // over the tile i it just unpacked (unpack -> math -> pack per tile); RM untilizes a chunk over the rows it
        // was tilized from, which happened in pass 1 (resident) or in the tilize_chunk just above (re-read).
        MaybeDeviceZoneScope("c_pass2");
        if constexpr (UNTILIZE_OUT) {
            // The output shard is a FIFO in row order: skip the head region (re-read last), write the resident
            // tail, then wrap to the head. The writer drains every credit.
            push_pad(dfb::output_rm, first_resident * T);
        }
        for (uint32_t jj = 0; jj < num_chunks; ++jj) {
            const bool reread = jj >= K;
            const uint32_t j = reread ? jj - K : first_resident + jj;
            const uint32_t rows_valid = rows_valid_of(j);
            if constexpr (IS_RM) {
                if (reread && !(pretilized && j == 0)) {
                    tilize_chunk(rows_valid);
                }
            }
            if constexpr (UNTILIZE_OUT) {
                if (jj == K) {
                    push_pad(dfb::output_rm, (SHARD_CHUNKS - num_chunks) * T);  // first re-read: wrap to the head
                }
                normalize_untilize_chunk(rows_valid, centred);
            } else {
                normalize_chunk(rows_valid, jj, centred);
            }
            if (reread) {
                DataflowBuffer x_dfb(dfb::input_tiles);
                skip_chunk(x_dfb);  // the pass-1 view also carried the re-read
            }
        }
#ifdef TRISC_PACK
        if constexpr (!SHARDED) {
            pack_seq_word(dfb::out_seq_a, OUT_SEQ_END);
            pack_seq_word(dfb::out_seq_b, OUT_SEQ_END);
        }
#endif
        DataflowBuffer chan_scale_dfb(dfb::chan_scale);
        DataflowBuffer bprime_dfb(cb_bprime);
        DataflowBuffer pilot_rows_dfb(dfb::pilot_rows);
        chan_scale_dfb.pop_front(W);
        bprime_dfb.pop_front(W);
        pilot_rows_dfb.pop_front(W);
    }
}
