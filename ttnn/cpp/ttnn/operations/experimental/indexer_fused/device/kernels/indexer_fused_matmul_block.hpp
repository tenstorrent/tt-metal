// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The matmul block helper of the llk_helper_library kernel_lib (matmul_block_helpers.hpp / .inl and the two headers
// it needs: buffer_compat, matmul_block_constraints), trimmed to what indexer_fused uses until it reaches main: no
// fused activation, only the PostCompute hook, and only the modes the op sets (LastBlockTarget Out / Interm,
// InputPolicy WaitAndPopPerKBlock / WaitAndRetainOnLastBlock, InitMode Short). Namespace indexer_fused_ckl, which also
// sees main's compute_kernel_lib.

#pragma once

#include <type_traits>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/compute/compute_kernel_api.h"
#include "internal/risc_attribs.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/debug/assert.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dfb_helpers_compute.hpp"

// ---- from ttnn/cpp/ttnn/kernel_lib/buffer_compat.hpp (llk_helper_library) ----

//

// Uniform integer-ID access for CircularBuffer and DataflowBuffer in generic compute
// helpers. CircularBuffer exposes get_cb_id(); DataflowBuffer exposes get_id(); the
// buf_id() overloads return the ID for legacy LLK calls regardless of buffer type. The
// sync methods (reserve_back / push_back / wait_front / pop_front) already share names
// across both, so they need no wrapper.

namespace indexer_fused_ckl {
using namespace ::compute_kernel_lib;

ALWI uint32_t buf_id(const ::CircularBuffer& cb) { return cb.get_cb_id(); }

ALWI uint32_t buf_id(const ::DataflowBuffer& dfb) { return dfb.get_id(); }

}  // namespace indexer_fused_ckl

// ---- from ttnn/cpp/ttnn/kernel_lib/matmul_block_constraints.hpp (llk_helper_library) ----

// Device-free compile-time contracts for matmul_block. Kept free of any compute/LLK
// headers so it can be included both by the device-side helper (for its static_assert)
// and by a host unit test (for an automated truth-table check) — one source of truth.

namespace indexer_fused_ckl {
using namespace ::compute_kernel_lib;

// Validity contract for matmul_block's caller_owns_pack_target mode.
//
// Under caller_owns the helper skips its own per-K-block reserve/push/drain on the pack
// target: the caller does ONE reserve before the K-loop and ONE push after, and each
// K-block packs to absolute offsets in that fixed region with packer_l1_acc accumulating
// in place. That is only correct when the helper's software-reload accumulation path (the
// per-K-block spill push paired with the reload wait_front at the top of the K-loop) is
// statically dead — otherwise the reload wait_front, which is NOT gated by caller_owns,
// has no matching spill push (that push IS gated off) and the helper deadlocks.
//
// The reload path is dead iff last_block_target == Interm (the only branch that forces
// enable_reload = false). It additionally requires TileRowMajor, whose absolute-offset
// pack is the only one that places each subblock correctly into the caller's fixed region
// (SubblockMajor would not deadlock but would corrupt output), and packer_l1_acc, since
// in-place accumulation is the whole point of the fixed region. Hence: caller_owns is
// supported iff TileRowMajor + packer_l1_acc + Interm.
constexpr bool caller_owns_pack_target_supported(
    bool caller_owns_pack_target, bool is_tile_row_major, bool packer_l1_acc, bool last_block_is_interm) {
    return !caller_owns_pack_target || (is_tile_row_major && packer_l1_acc && last_block_is_interm);
}

}  // namespace indexer_fused_ckl

// ---- from ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp (llk_helper_library) ----

namespace indexer_fused_ckl {
using namespace ::compute_kernel_lib;

/**
 * Support matrix (every cell supported, no caveats):
 *   tile_order {SubblockMajor, TileRowMajor}
 *     × packer_l1_acc {on, off}
 *     × last_block_target {Out, Interm}
 * The default path is FIFO spill/reload: the helper reserves/pushes/pops the pack
 * target in one-block increments per K-block.
 *
 * caller_owns_pack_target opts out of that bookkeeping — the helper skips its own
 * reserve/push/drain; the caller does one reserve before + one push after, packing
 * K-blocks into a fixed caller-owned region. Pairs with TileRowMajor + packer_l1_acc + Interm.
 */

/**
 * Tile order in the OUTPUT CB (compile-time). NOT the compute order (always
 * subblock-by-subblock). Dictated by the writer's read contract, so the helper
 * cannot infer it from shape.
 *
 * SubblockMajor (default): grouped per subblock — subblock(0,0)'s tiles, then
 *   subblock(0,1)'s, etc. One sequential pack_block per subblock.
 * TileRowMajor: grouped per tile-row — tile(0,0)..tile(0,N-1), then row 1, etc.
 *   Per-tile absolute-offset pack, reserve/push per M-row-group. Decouples subblock
 *   choice from writer-visible layout (lets factories grow subblocks); required for
 *   absolute-offset partial writes across K chunks. "Row" is tile-row granularity —
 *   the CB is still tile-format, NOT ROW_MAJOR_LAYOUT byte layout.
 *
 * A downstream phase consuming the output (e.g. a bias add) must use the same value.
 */
enum class OutputCBLayout { SubblockMajor, TileRowMajor };

/**
 * Where the last K-block packs (compile-time).
 *
 * Out              (default) pack to out_buf.
 * Interm           pack to interm_buf for a downstream phase.
 */
enum class LastBlockTarget : uint8_t { Out, Interm };

/**
 * Per-operand input lifecycle (compile-time). The helper waits for the bound CB each
 * K-block; the policy picks the pops. Mirrors the reduce/binary InputPolicy convention.
 *
 * WaitAndPopPerKBlock      (default) wait_front + pop_front each K-block.
 * WaitAndRetainOnLastBlock wait each K-block; skip the pop on the last so an outer
 *                          loop can reuse the data (in0 reused across K-chunks, or
 *                          in1 weights reused across invocations where num_k_blocks=1).
 */
enum class InputPolicy : uint8_t { WaitAndPopPerKBlock, WaitAndRetainOnLastBlock };

namespace matmul_config {

/**
 * Init lifecycle for matmul_block. Independent of the reconfig switch (separate
 * compile-time gate, per the tilize/reduce/binary helper pattern).
 *
 * Short  (default, the only mode) issue matmul_block_init (matmul unpack/math init, no
 *        hw_configure). Correct for every mid-kernel call: restores matmul-block
 *        unpack/math state after an intervening op without the slow hw_configure MMIO.
 *
 * The caller MUST issue compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out) exactly
 * ONCE at the top of kernel_main. Reverse is mandatory: matmul maps in0 -> SrcB and in1 ->
 * SrcA, the opposite of every other op, and the default SrcOrder configures the sources the
 * wrong way round. hw_configure-bearing inits are unsafe mid-kernel (slow MMIO can race
 * executing units) — which is exactly why the boot and the short init are separate calls now
 * (the old mm_block_init bundled both; it was removed in #46346).
 */
enum class InitMode : uint8_t { Short };

/**
 * Data-format reconfig for matmul_block: reconfig_data_format on the unpacker (INPUT)
 * and/or pack_reconfig_data_format on the packer (OUTPUT). Independent of init_mode
 * (separate gate, per the tilize/reduce/binary pattern).
 *
 * NONE              skip both. Use when reconfig is external or formats already match.
 * INPUT             unpacker only — reconfig_data_format(in1, in0).
 * OUTPUT            packer only — pack_reconfig_data_format(interm). Targets interm
 *                   because non-last K-blocks spill there; the in-loop swap to out at
 *                   the last block (gated on l1_acc / fp32 DEST) handles the rest.
 * INPUT_AND_OUTPUT  (default) both. Safe for any first-time or post-non-matmul call.
 *
 * Each reconfig is a few MMIO writes; unnecessary ones cost cycles but never corrupt.
 * Narrower modes are perf opt-ins for callers tracking format usage across ops.
 */
enum class DataFormatReconfig : uint8_t { NONE, INPUT, OUTPUT, INPUT_AND_OUTPUT };

}  // namespace matmul_config

/**
 * Block-shape spec for matmul_block — subblock counts, subblock size, K-blocking, batch
 * — so callers pass one struct instead of positional integers. Optional strides
 * (in1_per_core_w / out_row_width) stay on the function signature as advanced overrides.
 * Build with MatmulBlockShape::of(...).
 *
 * Axis naming uses matmul dims: the K-block tile count is `in0_block_k` (legacy code
 * outside the helper calls it `in0_block_w`), so a `_k` parameter always means the K
 * dimension.
 */
struct MatmulBlockShape {
    uint32_t in0_num_subblocks;  // Output subblock count along M.
    uint32_t in1_num_subblocks;  // Output subblock count along N.
    uint32_t out_subblock_h;     // Output subblock height in tiles.
    uint32_t out_subblock_w;     // Output subblock width in tiles.
    uint32_t in0_block_k;        // K per K-block in tiles (= legacy "in0_block_w").
    uint32_t num_k_blocks;       // Number of K-blocks along K.
    uint32_t batch = 1;          // Independent batch slices. Pass the real batch count for
                                 // matmul-only kernels (no per-batch work between matmuls):
                                 // the helper inits once across all batches — faster, and
                                 // avoids heterogeneous-tile-shape re-init corruption. Keep
                                 // batch=1 and loop in the kernel only when per-batch phase
                                 // work must run between iterations.

    // Optional narrowing of the last in1 subblock's FMA width. 0 = inert (out_subblock_w
    // throughout). Nonzero = on the last in1 subblock only, pass this as the matmul ct_dim
    // so the unpacker touches exactly this many columns — for callers whose reader pushes
    // fewer columns than out_subblock_w for the last subblock. Pack region stays full-width;
    // the writer drops the padded output columns.
    uint32_t last_in1_subblock_w_valid = 0;

    static constexpr MatmulBlockShape of(
        uint32_t in0_num_subblocks,
        uint32_t in1_num_subblocks,
        uint32_t out_subblock_h,
        uint32_t out_subblock_w,
        uint32_t in0_block_k,
        uint32_t num_k_blocks,
        uint32_t batch = 1) {
        return {in0_num_subblocks, in1_num_subblocks, out_subblock_h, out_subblock_w, in0_block_k, num_k_blocks, batch};
    }
};

// The default PostCompute: the sums are packed as they are.
struct NoPostCompute {
    ALWI void operator()(uint32_t) const {}
};

/**
 * matmul_block: sub-blocked tiled matmul C = A × B with K-blocking. One helper for all
 * matmul callers; behavior is selected by the template parameters below.
 *
 * Required includes: "api/compute/matmul.h", "api/compute/compute_kernel_hw_startup.h" and
 * this header. Boot with compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out) once at
 * the top of kernel_main (Reverse because matmul maps in0 -> SrcB, in1 -> SrcA); the helper
 * issues matmul_block_init per call. A kernel whose first matmul is a scalar matmul_tiles
 * boots identically and calls matmul_init instead.
 *
 * ── CB contract ─────────────────────────────────────────────────────────────
 * in0_buf, in1_buf, out_buf must be DISTINCT CBs — aliasing silently corrupts FIFO state
 * (the helper reserves the whole output block upfront and pops inputs at the end / per
 * K-block, so a writer on a still-fronted reader's CB overwrites live tiles). A matmul-as-
 * reduce (row-sum against a column of ones) therefore needs its own output CB.
 *
 * interm_buf:
 *   - num_k_blocks == 1: no spill — only a packer-format placeholder; pass out_buf (see
 *     the interm_buf runtime-param note).
 *   - SubblockMajor spill/reload: MAY share out's L1 region (the factory's "share buffer"
 *     layout) — the first-block full-block reserve keeps spills from clobbering output.
 *   - TileRowMajor: must be its OWN region (per-row-group reserve/push can't share).
 *
 * tile_order picks the output-pack layout; packer_l1_acc picks K-accumulation (false =
 * software spill/reload via interm; true = hardware L1 accumulation). See OutputCBLayout
 * and the parameters below.
 *
 * ── Precision (host-side ComputeConfig; the helper sets no fidelity/DEST) ─────
 *   bf16 inputs, Kt == 1 : LoFi or HiFi2.
 *   bf16 inputs, Kt  > 1 : HiFi2 + fp32_dest_acc_en (else the K-accumulation rounds to
 *                          bf16 each step; max-abs error grows ~O(sqrt(K))).
 *   fp32 inputs          : HiFi4 + fp32_dest_acc_en (the only correct combination).
 *   AVOID HiFi4 + fp32_dest_acc_en with bf16 inputs — silent K-accumulator corruption on
 *   Wormhole B0 (issue #38306); use HiFi2/HiFi3.
 *
 * Init/reconfig: by default (init_mode=Short, reconfig=INPUT_AND_OUTPUT) the helper issues
 * the data-format reconfig + matmul_block_init itself, so callers only do the one
 * boot-time compute_kernel_hw_startup at the top of kernel_main. See DataFormatReconfig
 * for the narrower reconfig modes.
 *
 * SKIP_COMPUTE (microbench TU define): omits the inner ckernel::matmul_block call but keeps
 * all pipeline work (waits, reloads, packs, L1_ACC toggles); handled here, caller does
 * nothing. Uses 4-phase DST management (tile_regs_acquire/commit/wait/release).
 *
 * ── Template parameters ──────────────────────────────────────────────────────
 *
 *   transpose          transpose B tiles before the multiply (default false).
 *   packer_l1_acc      hardware L1 K-accumulation instead of software spill/reload.
 *   last_block_target  Out / Interm — see LastBlockTarget.
 *   tile_order         SubblockMajor / TileRowMajor — see OutputCBLayout. The helper cannot
 *                      infer this; it follows the writer's read contract.
 *   init_mode          Short — see InitMode.
 *   in0_policy,        per-operand input lifecycle — see InputPolicy.
 *   in1_policy
 *   caller_owns_pack_target  caller does one reserve before + one push after; the helper
 *                            skips its own reserve/push/drain. Pairs with TileRowMajor +
 *                            packer_l1_acc + Interm.
 *   reconfig           which data-format reconfigs to issue — see DataFormatReconfig.
 *   PostCompute        functor called with the subblock's tile count on the finished sums in DEST,
 *                      before the last K-block's pack. The helper re-inits the matmul after it: SFPU
 *                      code may record over the replay slots the matmul runs from.
 *
 * ── Runtime parameters ───────────────────────────────────────────────────────
 *
 *   in0_buf, in1_buf   A and B (CircularBuffer or DataflowBuffer; Buf is deduced).
 *   out_buf            final result.
 *   interm_buf         spill/reload (software K-accum) or L1-ACC FIFO region. When
 *                      num_k_blocks == 1 there is no spill, but under reconfig
 *                      OUTPUT / INPUT_AND_OUTPUT the helper still issues
 *                      pack_reconfig_data_format to interm's DATA FORMAT before the K-loop,
 *                      so pass out_buf as the zero-cost placeholder (it already carries the
 *                      output format). Any other buffer is safe ONLY if its data format
 *                      matches out_buf — a mismatch silently mis-configures the packer
 *                      width. (Exempt under reconfig=NONE, which issues no pack reconfig.)
 *   shape              MatmulBlockShape — build with MatmulBlockShape::of(...).
 *   in1_per_core_w     actual N-tiles the producer pushes per K-block. 0 = derive from
 *                      out_subblock_w * in1_num_subblocks. Pass the real value when the
 *                      factory pads the in1 width above the pushed shard width, else the
 *                      wait/pop counts mismatch and deadlock.
 *   out_row_width      N-tiles per row in the OUTPUT CB (TileRowMajor row stride). 0 =
 *                      reuse in1_per_core_w. Pass the larger pack width when the output is
 *                      padded above the in1 read width.
 *
 * @example  // Single K-block, all defaults. Boot once with
 *           // compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out). Pass
 *           // out_buf as the interm placeholder (unused when num_k_blocks == 1).
 *   CircularBuffer in0_buf(cb_in0), in1_buf(cb_in1), out_buf(cb_out);
 *   matmul_block<>(in0_buf, in1_buf, out_buf, out_buf,
 *       MatmulBlockShape::of(Mt, Nt, 1, 1, Kt, 1));  // in0_sb, in1_sb, sb_h, sb_w, k, num_k
 *
 * @example  // K-blocked, packer-L1 accumulation, TileRowMajor output.
 *   // Template order: transpose, packer_l1_acc, last_block_target, tile_order.
 *   matmul_block<false, true, LastBlockTarget::Out, OutputCBLayout::TileRowMajor>(
 *       in0_buf, in1_buf, out_buf, interm_buf,
 *       MatmulBlockShape::of(in0_num_subblocks, in1_num_subblocks,
 *                            out_subblock_h, out_subblock_w, in0_block_k, num_k_blocks));
 */
template <
    bool transpose = false,
    bool packer_l1_acc = false,
    LastBlockTarget last_block_target = LastBlockTarget::Out,
    OutputCBLayout tile_order = OutputCBLayout::SubblockMajor,
    matmul_config::InitMode init_mode = matmul_config::InitMode::Short,
    InputPolicy in0_policy = InputPolicy::WaitAndPopPerKBlock,
    InputPolicy in1_policy = InputPolicy::WaitAndPopPerKBlock,
    bool caller_owns_pack_target = false,
    matmul_config::DataFormatReconfig reconfig = matmul_config::DataFormatReconfig::INPUT_AND_OUTPUT,
    typename PostCompute = NoPostCompute,
    typename Buf = ::CircularBuffer>
ALWI void matmul_block(
    Buf& in0_buf,
    Buf& in1_buf,
    Buf& out_buf,
    Buf& interm_buf,
    const MatmulBlockShape& shape,
    uint32_t in1_per_core_w = 0,
    uint32_t out_row_width = 0);

}  // namespace indexer_fused_ckl

// ---- from ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl (llk_helper_library) ----

/**
 * @file matmul_block_helpers.inl
 * @brief Implementation of matmul_block helper function.
 *
 * Single pipeline handles both pack strategies:
 *   tile_order=SubblockMajor → sequential pack_block, per-subblock reserve/push
 *   tile_order=TileRowMajor      → absolute-offset pack_tile<true>, per-row-group reserve/push
 *
 * Both modes share K-loop, reload and L1_ACC management.
 * SKIP_COMPUTE (microbench define) elides the inner matmul LLK call only.
 */

namespace indexer_fused_ckl {
using namespace ::compute_kernel_lib;

/**
 * Pack a (h × w) DST sub-block to absolute row-major positions in the output CB —
 * one pack_tile<true>(dst_idx, cb, abs_tile_idx) per tile, so the helper needs no
 * access to CB-interface internals.
 *   dst_start_idx   start in DST; DST[dst_start_idx .. +h*w-1] packed row-first.
 *   pack_target_id  output CB id.
 *   col_base        column offset within the row group (tiles).
 *   row_stride      row stride in tiles (= out_row_width).
 * PRECONDITION: caller reserved >= h * row_stride tiles in pack_target_id (one
 * M-row-group) and is responsible for the matching cb_push_back.
 */
ALWI void pack_subblock_row_strided(
    uint32_t dst_start_idx, uint32_t pack_target_id, uint32_t col_base, uint32_t row_stride, uint32_t h, uint32_t w) {
    for (uint32_t r = 0; r < h; r++) {
        const uint32_t row_base = r * row_stride + col_base;
        for (uint32_t c = 0; c < w; c++) {
            pack_tile<true>(dst_start_idx + r * w + c, pack_target_id, row_base + c);
        }
    }
}

/**
 * Read mirror of pack_subblock_row_strided: reload a row-strided-spilled (h × w) sub-block
 * into CONTIGUOUS DST. Each row's w tiles sit at source offset (r * row_stride + col_base)
 * from fifo_rd_ptr and land at DST[r * w], so the matmul/pack sees the same row-major
 * layout the contiguous (SubblockMajor) reload produces.
 *
 * One copy_block per row (reads at fifo_rd_ptr + src_base; does NOT advance
 * it). Caller waits the whole fronted row group (col_base + (h-1)*row_stride + w tiles) and
 * pops it when done. col_base / row_stride match the spill.
 */
ALWI void copy_subblock_row_strided(
    uint32_t src_cb_id, uint32_t col_base, uint32_t row_stride, uint32_t h, uint32_t w) {
    for (uint32_t r = 0; r < h; r++) {
        copy_block(src_cb_id, r * row_stride + col_base, r * w, w);
    }
}

template <
    bool transpose,
    bool packer_l1_acc,
    LastBlockTarget last_block_target,
    OutputCBLayout tile_order,
    matmul_config::InitMode init_mode,
    InputPolicy in0_policy,
    InputPolicy in1_policy,
    bool caller_owns_pack_target,
    matmul_config::DataFormatReconfig reconfig,
    typename PostCompute,
    typename Buf>
ALWI void matmul_block(
    Buf& in0_buf,
    Buf& in1_buf,
    Buf& out_buf,
    Buf& interm_buf,
    const MatmulBlockShape& shape,
    uint32_t in1_per_core_w,
    uint32_t out_row_width) {
    // Decode LastBlockTarget into the bool the body branches on.
    constexpr bool pack_last_to_interm = (last_block_target == LastBlockTarget::Interm);

    // caller_owns_pack_target is only correct with TileRowMajor + packer_l1_acc + Interm: that is the
    // sole config where the software-reload accumulation path (the per-K-block spill push paired with the
    // reload wait_front below) is statically dead. The reload wait_front is NOT gated by caller_owns, but
    // its matching spill push IS — so any other combination leaves an orphaned wait_front and deadlocks
    // (SubblockMajor also corrupts output). See caller_owns_pack_target_supported for the shared contract.
    static_assert(
        caller_owns_pack_target_supported(
            caller_owns_pack_target, tile_order == OutputCBLayout::TileRowMajor, packer_l1_acc, pack_last_to_interm),
        "caller_owns_pack_target requires TileRowMajor + packer_l1_acc + last_block_target == Interm");

    // Cache integer IDs for legacy LLK calls. buf_id() resolves to
    // get_cb_id() on CircularBuffer or get_id() on DataflowBuffer.
    const uint32_t in0_cb_id = buf_id(in0_buf);
    const uint32_t in1_cb_id = buf_id(in1_buf);
    const uint32_t out_cb_id = buf_id(out_buf);
    const uint32_t interm_cb_id = buf_id(interm_buf);

    // Fail fast on shape / CB invariants before doing any init or pipeline work.
    ASSERT(shape.in0_block_k > 0);
    ASSERT(shape.in0_num_subblocks > 0);
    ASSERT(shape.in1_num_subblocks > 0);
    ASSERT(shape.num_k_blocks > 0);
    ASSERT(shape.out_subblock_h > 0);
    ASSERT(shape.out_subblock_w > 0);
    ASSERT(shape.batch > 0);
    ASSERT(in0_cb_id != out_cb_id);
    ASSERT(in1_cb_id != out_cb_id);
    ASSERT(shape.out_subblock_h * shape.out_subblock_w <= compute_kernel_lib::DEST_AUTO_LIMIT);

    // The reconfig is a compile-time gate (see DataFormatReconfig). The pack reconfig targets
    // interm_cb_id (where non-last K-blocks spill); the last-block in-loop reconfig swaps to
    // out_cb_id. The init is always short — the hw_configure-bearing boot init is the caller's.
    if constexpr (
        reconfig == matmul_config::DataFormatReconfig::INPUT ||
        reconfig == matmul_config::DataFormatReconfig::INPUT_AND_OUTPUT) {
        // Matmul convention: srca takes in1, srcb takes in0.
        reconfig_data_format(in1_cb_id, in0_cb_id);
    }
    // NOTE: this pack reconfig targets interm_cb_id even when num_k_blocks == 1 (no
    // spill). The last-block swap-to-out reconfig is gated on l1_acc / fp32 DEST and may
    // not fire, so a placeholder interm whose format differs from out_buf can leave the
    // packer mis-configured (silent corruption) — the .hpp interm_buf doc requires a
    // same-format placeholder; pass out_buf.
    if constexpr (
        reconfig == matmul_config::DataFormatReconfig::OUTPUT ||
        reconfig == matmul_config::DataFormatReconfig::INPUT_AND_OUTPUT) {
        PACK((pack_reconfig_data_format(interm_cb_id)));
    }
    // ckernel:: disambiguates the LLK init from this namespace's matmul_block. matmul_block_init IS
    // the short init (the old mm_block_init_short, renamed in #46346); the heavy one-time HW config
    // is compute_kernel_hw_startup<SrcOrder::Reverse>, which the CALLER owns (see the .hpp contract).
    ckernel::matmul_block_init(
        in0_cb_id, in1_cb_id, transpose, shape.out_subblock_w, shape.out_subblock_h, shape.in0_block_k);

    const uint32_t out_num_tiles = shape.out_subblock_h * shape.out_subblock_w;
    const uint32_t in0_subblock_num_tiles = shape.out_subblock_h * shape.in0_block_k;
    const uint32_t in0_block_num_tiles = in0_subblock_num_tiles * shape.in0_num_subblocks;
    // in1_per_core_w: actual N-width the producer pushes per K-block. Derived from subblocks
    // by default; callers that pad the in1 width must pass the real value to avoid wait/pop
    // mismatches.
    if (in1_per_core_w == 0) {
        in1_per_core_w = shape.out_subblock_w * shape.in1_num_subblocks;
    }
    // out_row_width: N-tiles per row of the OUTPUT CB (TileRowMajor row stride). Defaults to
    // in1_per_core_w (read and pack widths usually coincide); callers that pad the output
    // width above the in1 read width pass the larger value here.
    if (out_row_width == 0) {
        out_row_width = in1_per_core_w;
    }
    const uint32_t in1_block_num_tiles = in1_per_core_w * shape.in0_block_k;
    const uint32_t out_block_num_tiles = out_num_tiles * shape.in0_num_subblocks * shape.in1_num_subblocks;
    const uint32_t row_group_tiles = shape.out_subblock_h * out_row_width;

    for (uint32_t b = 0; b < shape.batch; b++) {
        bool enable_reload = false;

        for (uint32_t block = 0; block < shape.num_k_blocks; block++) {
            const bool last_out = block == (shape.num_k_blocks - 1);

            // in0's wait / pop go through a buffer built from in0's id each K-block, as in the
            // kernel_lib helper (where the in0 source can change per K-block).
            Buf block_in0_buf(in0_cb_id);

            // Full-block wait for both modes. Every caller has the
            // full in0 block resident before invoking the helper, so progressive
            // per-subblock waits are pure polling overhead on TRISCs.
            block_in0_buf.wait_front(in0_block_num_tiles);
            in1_buf.wait_front(in1_block_num_tiles);

            // Pick the buffer the last K-block packs to. The reference here lets the
            // sync calls below dispatch through the right object regardless of branch.
            Buf& pack_target_buf = pack_last_to_interm ? interm_buf : out_buf;
            const uint32_t pack_target_id = pack_last_to_interm ? interm_cb_id : out_cb_id;

            // SubblockMajor: reserve the full out_block on the first non-last K-block so
            // interm spills don't clobber output when interm shares out's L1 region (the
            // factory's share-buffer layout), and so reserve/wait increments stay uniform
            // across the K-loop. Skipped when the caller owns the pack lifecycle.
            if constexpr (tile_order == OutputCBLayout::SubblockMajor && !caller_owns_pack_target) {
                if (block == 0 && !last_out) {
                    out_buf.reserve_back(out_block_num_tiles);
                }
            }

            // Non-last K-blocks spill into interm_buf. With TileRowMajor + L1_ACC the spill must
            // match the last block's row-strided layout (Interm accumulates in the same region;
            // Out reloads from it row-strided), so per-address accumulation is correct. Otherwise
            // keep subblock-major so the last-block per-subblock reload reads partials contiguously.
            constexpr bool spill_row_grouped = (tile_order == OutputCBLayout::TileRowMajor) && packer_l1_acc;

            int in0_index_subblock_offset = 0;
            for (uint32_t in0_subblock = 0; in0_subblock < shape.in0_num_subblocks; in0_subblock++) {
                if constexpr (tile_order == OutputCBLayout::TileRowMajor && !caller_owns_pack_target) {
                    // Row-major path reserves per M-row-group (one row of all N-subblocks).
                    // Smaller than full-block reserve, so shared out/interm buffers don't deadlock.
                    if (last_out) {
                        pack_target_buf.reserve_back(row_group_tiles);
                    } else if constexpr (spill_row_grouped) {
                        interm_buf.reserve_back(row_group_tiles);
                    }
                }

                int in1_index_subblock_offset = 0;
                for (uint32_t in1_subblock = 0; in1_subblock < shape.in1_num_subblocks; in1_subblock++) {
                    tile_regs_acquire();

                    // last_in1_subblock_w_valid: narrow the last in1 subblock's FMA ct_dim to the
                    // columns actually pushed. DST/pack stays full-width. Inert when 0.
                    const uint32_t effective_subblock_w =
                        (shape.last_in1_subblock_w_valid != 0 && in1_subblock == shape.in1_num_subblocks - 1)
                            ? shape.last_in1_subblock_w_valid
                            : shape.out_subblock_w;

                    if (enable_reload) {
                        reconfig_data_format_srca(in1_cb_id, interm_cb_id);
                        copy_init(interm_cb_id);
                        if constexpr (spill_row_grouped) {
                            // Spills landed row-strided, pushed per M-row-group. Front the whole row
                            // group on the first in1 sub-block, gather this sub-block's row-strided
                            // slice into contiguous DST, and pop the group after the last in1 sub-block
                            // — matching the producer's per-row-group reserve/push so increments balance.
                            if (in1_subblock == 0) {
                                interm_buf.wait_front(row_group_tiles);
                            }
                            copy_subblock_row_strided(
                                interm_cb_id,
                                in1_subblock * shape.out_subblock_w,
                                out_row_width,
                                shape.out_subblock_h,
                                shape.out_subblock_w);
                            if (in1_subblock == shape.in1_num_subblocks - 1) {
                                interm_buf.pop_front(row_group_tiles);
                            }
                        } else {
                            interm_buf.wait_front(out_num_tiles);
                            copy_block(interm_cb_id, 0, 0, out_num_tiles);
                            interm_buf.pop_front(out_num_tiles);
                        }
                        // The interm reload above left SrcA holding interm's format; matmul wants SrcA = in1
                        // (matmul maps in0 -> SrcB, in1 -> SrcA). This pair is exactly what the removed
                        // mm_block_init_short_with_dt(in0, in1, old_in1 = interm, ...) expanded to.
                        reconfig_data_format_srca(interm_cb_id, in1_cb_id);
                        ckernel::matmul_block_init(
                            in0_cb_id,
                            in1_cb_id,
                            transpose,
                            shape.out_subblock_w,
                            shape.out_subblock_h,
                            shape.in0_block_k);
                    }

                    // Compute the output sub-block. SKIP_COMPUTE (microbench) omits only the LLK call.
                    uint32_t dst_index = 0;
                    uint32_t in0_index = in0_index_subblock_offset;
                    uint32_t in1_index = in1_index_subblock_offset;
                    for (uint32_t inner_dim = 0; inner_dim < shape.in0_block_k; inner_dim++) {
#ifndef SKIP_COMPUTE
                        // ckernel:: disambiguates the LLK matmul_block from this helper.
                        ckernel::matmul_block(
                            in0_cb_id,
                            in1_cb_id,
                            in0_index,
                            in1_index,
                            dst_index,
                            transpose,
                            effective_subblock_w,
                            shape.out_subblock_h,
                            shape.in0_block_k);
#else
                        (void)in0_index;
                        (void)in1_index;
                        (void)dst_index;
#endif
                        in0_index++;
                        in1_index += in1_per_core_w;
                    }

                    if (last_out) {
                        PostCompute{}(out_num_tiles);
                        tile_regs_commit();
                        if constexpr (!std::is_same_v<PostCompute, NoPostCompute>) {
                            ckernel::matmul_block_init(
                                in0_cb_id,
                                in1_cb_id,
                                transpose,
                                shape.out_subblock_w,
                                shape.out_subblock_h,
                                shape.in0_block_k);
                        }
                        if constexpr (tile_order == OutputCBLayout::SubblockMajor && !caller_owns_pack_target) {
                            pack_target_buf.reserve_back(out_num_tiles);
                        }
                        tile_regs_wait();

                        if constexpr (packer_l1_acc || get_fp32_dest_acc_enabled()) {
                            PACK((pack_reconfig_data_format(pack_target_id)));
                        }

                        if constexpr (packer_l1_acc) {
                            if constexpr (pack_last_to_interm) {
                                // Interm target: L1 accumulates across all blocks in the same region.
                                PACK((llk_pack_reconfig_l1_acc(block == 0 ? 0 : 1)));
                            } else {
                                // Out target: the last block's partial was reloaded into DST, so the
                                // pack must NOT re-accumulate.
                                PACK((llk_pack_reconfig_l1_acc(0)));
                            }
                        }

                        if constexpr (tile_order == OutputCBLayout::TileRowMajor) {
                            // Absolute-offset per-tile pack into the row-group reserve; row stride
                            // = out_row_width. The per-row-group reserve supplies the M-row-group
                            // base, leaving only the in1 col offset.
                            //
                            // caller_owns_pack_target: there is no per-row-group reserve (the caller
                            // did ONE reserve over the whole block, FIFO wr_ptr fixed at the base),
                            // so the M-row-group base must be folded into the absolute offset here
                            // (in0_subblock * row_group_tiles); otherwise every row group packs onto
                            // row 0 (latent when in0_num_subblocks == 1, garbles when > 1).
                            const uint32_t row_base = caller_owns_pack_target ? in0_subblock * row_group_tiles : 0;
                            const uint32_t col_base = row_base + in1_subblock * shape.out_subblock_w;
                            pack_subblock_row_strided(
                                0, pack_target_id, col_base, out_row_width, shape.out_subblock_h, shape.out_subblock_w);
                        } else {
                            pack_block(0, pack_target_id, out_num_tiles);
                        }

                        tile_regs_release();
                        if constexpr (tile_order == OutputCBLayout::SubblockMajor && !caller_owns_pack_target) {
                            pack_target_buf.push_back(out_num_tiles);
                        }

                    } else {
                        // Non-last K-block: spill partial to interm_buf. spill_row_grouped picks
                        // row-major (to match the last block when accumulating in the same interm
                        // region) or subblock-major (compatible with the software per-subblock reload).
                        tile_regs_commit();
                        if constexpr (!spill_row_grouped && !caller_owns_pack_target) {
                            interm_buf.reserve_back(out_num_tiles);
                        }
                        tile_regs_wait();

                        if constexpr (packer_l1_acc || get_fp32_dest_acc_enabled()) {
                            // Pack-DF must match interm's format for non-last spills, else spills
                            // land in whatever format the previous op left (typically out's).
                            PACK((pack_reconfig_data_format(interm_cb_id)));
                        }
                        if constexpr (packer_l1_acc) {
                            PACK((llk_pack_reconfig_l1_acc(block == 0 ? 0 : 1)));
                        }

                        if constexpr (spill_row_grouped) {
                            // caller_owns_pack_target: fold the M-row-group base into the offset,
                            // same as the last-block pack above.
                            const uint32_t row_base = caller_owns_pack_target ? in0_subblock * row_group_tiles : 0;
                            const uint32_t col_base = row_base + in1_subblock * shape.out_subblock_w;
                            pack_subblock_row_strided(
                                0, interm_cb_id, col_base, out_row_width, shape.out_subblock_h, shape.out_subblock_w);
                        } else {
                            pack_block(0, interm_cb_id, out_num_tiles);
                        }
                        tile_regs_release();
                        if constexpr (!spill_row_grouped && !caller_owns_pack_target) {
                            interm_buf.push_back(out_num_tiles);
                        }
                    }

                    in1_index_subblock_offset += shape.out_subblock_w;
                }

                if constexpr (tile_order == OutputCBLayout::TileRowMajor && !caller_owns_pack_target) {
                    if (last_out) {
                        pack_target_buf.push_back(row_group_tiles);
                    } else if constexpr (spill_row_grouped) {
                        interm_buf.push_back(row_group_tiles);
                    }
                }

                in0_index_subblock_offset += in0_subblock_num_tiles;
            }

            if constexpr (packer_l1_acc) {
                // Drain the L1_ACC partials in increments matching the producer's push
                // granularity (row_group_tiles when spill_row_grouped, else subblock-sized);
                // the CB API requires uniform increments. Skipped under caller-owns (the helper
                // pushes nothing, so there is nothing to drain).
                const uint32_t drain_step = spill_row_grouped ? row_group_tiles : out_num_tiles;
                if constexpr (pack_last_to_interm) {
                    // No software reload: Interm accumulates in place (and SBM-contiguous reload
                    // offsets wouldn't match the row-strided spill anyway).
                    if constexpr (!caller_owns_pack_target) {
                        if (block < shape.num_k_blocks - 1) {
                            for (uint32_t s = 0; s < out_block_num_tiles; s += drain_step) {
                                interm_buf.wait_front(drain_step);
                                interm_buf.pop_front(drain_step);
                            }
                        }
                    }
                    enable_reload = false;
                } else {
                    if constexpr (!caller_owns_pack_target) {
                        if (shape.num_k_blocks >= 2 && block < shape.num_k_blocks - 2) {
                            for (uint32_t s = 0; s < out_block_num_tiles; s += drain_step) {
                                interm_buf.wait_front(drain_step);
                                interm_buf.pop_front(drain_step);
                            }
                        }
                    }
                    if (block == shape.num_k_blocks - 2) {
                        enable_reload = true;
                    }
                }
            } else {
                if (shape.num_k_blocks > 1) {
                    enable_reload = true;
                }
            }

            // WaitAndRetainOnLastBlock: skip the pop on the last K-block (caller reuses in0);
            // intermediate blocks always pop.
            if constexpr (in0_policy == InputPolicy::WaitAndPopPerKBlock) {
                block_in0_buf.pop_front(in0_block_num_tiles);
            } else {
                if (!last_out) {
                    block_in0_buf.pop_front(in0_block_num_tiles);
                }
            }
            // WaitAndRetainOnLastBlock: skip the pop on the last K-block (caller reuses in1);
            // intermediate blocks pop.
            if constexpr (in1_policy == InputPolicy::WaitAndPopPerKBlock) {
                in1_buf.pop_front(in1_block_num_tiles);
            } else {
                if (!last_out) {
                    in1_buf.pop_front(in1_block_num_tiles);
                }
            }
        }
    }
}

}  // namespace indexer_fused_ckl
