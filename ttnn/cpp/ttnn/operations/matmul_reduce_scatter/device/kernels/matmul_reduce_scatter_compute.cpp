// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs): matmul_piece + finish_piece, once per piece in transport
// order.
//
// matmul_piece: the piece's nominal CM x CN core block over nkb K-blocks of kb, fp32 DEST, into ONE caller-owned
//   fp32 cb_partial slot (TileRowMajor, row width CN; one reserve / one push of P = CM x CN per piece). On scatter -1
//   the in0 source of each K-block is the resident K-prefix (cb_shared_res) for the first nkb_res blocks and the
//   streamed K-suffix (cb_shared_str) after it. K-block outer, subblock inner: one matmul_block_k per (K-block,
//   subblock), packed with packer L1 accumulation (plainly for K-block 0). DEST sync (host plan, the caller's
//   dst_full_sync_en unless its subblock is unpack-bound): in half sync the pack of one subblock overlaps the math of
//   the next.
// finish_piece: by the piece's arrival count (host table): copy (chain start), add (relay / ring owner) or two adds
//   (line owner: the first arrival's sum goes back into cb_partial in place, fp32), every add in fp32 DEST, packed
//   bf16 into cb_finished. The caller waits / pops the inputs and reserves / pushes the output in whole slots
//   (P tiles) so every slot stays aligned.
// finish_lag L (host plan, cb_partial = L + 1 fp32 slots): 0 finishes each piece right after its matmul. L >= 1 lets
//   up to L pieces stay pending (matmul done, finish deferred) so a late arrival does not idle the FPU (and, through
//   the multicast feeds, its row / column): after each matmul the pending pieces whose arrival has landed (or that
//   have none) are finished oldest first, the rest are re-checked at every later K-block boundary of the next matmul,
//   and the oldest is finished blocking only when L pieces are pending. Finishes stay in piece order and the oldest
//   pending piece is always the front of cb_partial and of cb_land, so cb_finished, the hand-offs and the link
//   streams keep their order and every add is the lag-0 add (bit-identical). A line owner (two arrivals) is never
//   pending: its in-place first add must be the only live cb_partial slot.
//
// RAW LLK — measured helper bypass (do NOT "fix" back to compute_kernel_lib::matmul_block):
//   (1) the helper has no Blackhole row MOP (matmul_block_k<row_mop>: one math MOP per reuse row, bit-identical to
//       the per-tile MOP); (2) it reprograms the pack format and the L1-acc flag (each a packer STALLWAIT) before
//       every subblock's pack, here once per piece and one flip; (3) a finish between two K-blocks needs the matmul
//       state restored by the caller anyway (matmul_block's MATMUL-STATE-RESTORE CONTRACT).
//   Measured (perf_experiments/matmul_pack_overlap, 1x4 BH ring, compute alone = feed stubbed, fastest chip):
//   kimi_k3_dense_ffn_down_ring helper 351.7 us -> half sync + row MOP 312.2 (busiest-core FPU ideal 300.4);
//   kimi_k3_dense_ffn_down_packed4_ring 1627.7 -> 1295.1 (ideal 1201.5). Bit-identical to the helper.
//   The "has the arrival landed" test of finish_lag is a non-blocking read of cb_land's tiles_received on UNPACK,
//   handed to MATH and PACK through the TRISC mailboxes (the cb_api.h read_tile_value pattern) so the three threads
//   branch alike; no helper offers a non-blocking CB poll on the compute side.
//
// DEST-resident K (host plan dest_res >= 1, perf_experiments/dest_resident_k: where P = CM x CN <= 8 fp32 tiles, full
//   sync, one subblock = the core block, Blackhole row MOP): the piece's whole K is accumulated in DEST (one acquire,
//   matmul_block_k per K-block, no pack between K-blocks) and packed once per piece. dest_res 1 packs the fp32 partial
//   into cb_partial and finishes as above; dest_res 2 fuses the finish: the arrival is added in DEST (dest-reuse
//   ELWADD, DEST -> srcA formatted as the unpacked cb_partial) and the piece is packed bf16 straight into cb_finished,
//   with no fp32 round trip through L1. At finish_lag 0 the fused finish waits for the arrival; with a lag it runs when
//   the arrival has landed and nothing is pending, else the piece takes dest_res 1's fp32 pack and a pending finish. A
//   pending finish whose arrival lands mid-piece runs at the next K-block boundary as above: the running fp32 DEST
//   partial is packed into cb_spill (UnpackToDestFp32), the finish runs, and cb_spill is copied straight back into DEST
//   (32-bit, lossless). All of these paths give the same bits (measured: fused vs fp32 pack + finish, and a save /
//   restore at every K-block boundary, max abs diff 0 on bf16 and bf8 cases), so the result never depends on timing.
//   Precision vs the K-block-outer path: the K sum is associated differently (DEST keeps accumulating instead of
//   L1-accumulated per-K-block sums): bit-identical on the bf8 cases, <= 1 bf16 ulp (max abs 0.03125) on bf16 ones.
//   RAW LLK — measured helper bypass: the fused add (add_reuse_dest_tiles) and the restore (copy_tile from an
//   UnpackToDestFp32 CB) must run INSIDE the DEST section the raw matmul acquired and still holds; the eltwise chain
//   (DestReuseBinary, copy) acquires, commits and packs its own DEST section, so it cannot consume a DEST another call
//   filled. Measured (same lease vs the K-block-outer path, fastest / slowest chip): kimi_k3_dense_ffn_down_ring
//   364.96 / 368.96 -> 332.98 / 337.48 us (resident + fp32 pack 335.53, row MOP on the K-block-outer path alone
//   348.30), deepseek_v3_o_proj 177.16 / 177.52 -> 160.77 / 161.14 (resident + fp32 pack 163.46).
//
// Split subblocks (host plan rem_w > 0, perf_experiments/kblock_outer_compute): where no uniform half-sync subblock
//   (<= 4 fp32 tiles) keeps the K-block loop FPU-bound, the core block is cut into main sb_h x sb_w subblocks over the
//   first CN - rem_w columns and rem_h x rem_w ones over the last rem_w (2x5: 1x4, 1x4, 2x1: 13 unpacked tiles per 10
//   tile-matmuls vs 15 for 2x1 everywhere), in half sync, so every fp32 L1-accumulated pack overlaps the next
//   subblock's math instead of stalling it as in full sync with 1x5 subblocks. The two shapes alternate their order by
//   K-block (main, rem | rem, main | ...) so the matmul MOP is reprogrammed once per K-block. Each tile's K sum is
//   accumulated in the same order: bit-identical to the uniform subblocks.
//   RAW LLK — measured helper bypass: compute_kernel_lib::matmul_block takes one subblock shape per call and reprograms
//   the pack format / L1-acc per subblock; two shapes inside one K-block loop need a matmul_block_init between them
//   with the packer's L1-acc state held across (capability). Measured (same lease, LoudBox, fastest / slowest chip,
//   vs the round start's full-sync 1x5 per-tile MOP): glm53_o_proj 152.69 / 153.27 -> 139.35 / 140.05 us,
//   glm53_dense_ffn_down 120.37 / 122.31 -> 112.84 / 114.45; split with the per-tile MOP only 147.86 / 148.40 and
//   117.23 / 119.28 (the Blackhole row MOP is half of the gain); compute alone (feed stubbed) glm53_o 146.06 -> 133.41,
//   glm53_dense 112.27 -> 103.07.
//
// Valid-width compute (host plan vw, perf_experiments/balanced_blocks): every piece runs the core's VALID vm x vn
//   block of that piece (mrs::core_block: the chunk table + this core's i_r / i_c + the piece's remainder rotation),
//   not the nominal CM x CN. DEST-resident path: matmul_block_k with ct_dim = vn, rt_dim = vm, DEST tile r * vn + c,
//   packed compactly (slot tile r * vn + c; the hand-off span, the store and the landed arrival use the same compact
//   layout), the fused finish adds landed tile i into DEST tile i for i < vm * vn, the spill saves / restores the same
//   vm * vn tiles. K-block-outer path with uniform subblocks (rem_w 0): only the ceil(vm / sb_h) x ceil(vn / sb_w)
//   subblocks covering the valid block, slots at row stride CN as before. narrow (scatter -1): the W window holds the
//   valid vn columns at row stride vn (reader), so in1_k_stride is vn. With the host's rotated remainder and
//   proportional halves (bal) the busiest core's tiles over the call drop to within one column of the average
//   (deepseek_v3_o_proj 48 -> 42). Each valid tile's K sum is the same chain in the same order as the nominal block.
//   RAW LLK: no new bypass. Both matmul loops were already raw matmul_block_k (the bypasses documented above); this
//   only sets their ct_dim / rt_dim / subblock count / in1 stride per piece at run time. Measured, same lease vs
//   base_s2, LoudBox, fastest chip: deepseek_v3_o_proj 160630 -> 142430 ns, glm53_dense_ffn_down_packed2 (K-block
//   outer) 210220 -> 186300 ns.
//
// fill_granularity (perf_experiments/fill_granularity, host plan ff > 1, DEST-resident path): in a piece that fills the
//   resident shared operand (pc.fill) each resident K-block runs as ff matmul_block_k calls of kf = kb / ff K-steps,
//   the s-th after a cumulative wait for the shared operand's first (s + 1) kf K-tiles (the writer pushes each fill
//   sub-window as it lands), so the matmul trails the fill by one sub-window. Same K steps in the same order into the
//   same DEST: bit-identical. RAW LLK: no new bypass (the resident path's matmul_block_k, with a K offset and step
//   count).
// First-pass merge (host plan merge, perf_experiments/first_pass_merge): pieces 0 and 1 of the half run as ONE
//   K-interleaved pass. The first pass is fill-bound (the resident shared operand arrives one K-block window at a time
//   while the FPU waits), so each resident window k feeds BOTH pieces before it is popped: for k, piece 0's K-block k
//   then piece 1's, each a DEST section of the core's valid vm x vn block (one subblock, as on the DEST-resident path)
//   packed fp32 into its own cb_partial slot (slot q at tile q * P), plainly at K-block 0 and L1-accumulated after.
//   The reader streams the windows in the same order (piece 0 k, piece 1 k, piece 0 k + 1, ...), the writer skips
//   piece 1's re-credit of the resident windows. After the pass piece 0 (a start piece, no arrival) is finished at
//   once (copy); piece 1 is finished at once when it has no arrival (scatter_dim -1, 2 chunks: both are start pieces),
//   else it goes PENDING (its arrival is the upstream chip's piece 0, finished only at the end of the upstream's own
//   merged pass): the lag machinery then finishes it at the next piece's K-block boundaries (dr_spill save / restore)
//   or, at the latest, before the next piece's finish, while the next pieces keep the lag-0 blocking fused finish.
//   Precision: the merged pieces' K sums are L1-accumulated per K-block (the K-block-outer association) instead of
//   accumulated in DEST: same K order, <= 1 bf16 ulp on bf16 cases. Deterministic (no timing-dependent path changes the
//   bits: a spill restore is exact, the pending finish is the lag-0 add).
//   RAW LLK: no new bypass; the pass reuses the raw matmul_block_k / pack loops of the paths above (two cb_partial
//   slots and two valid shapes inside one K-block loop are not expressible with compute_kernel_lib::matmul_block).
//
// The matmul leaves the packer's L1 accumulation enabled after its last K-block, and the eltwise chain's PackTile
// does not reset it, so it is cleared before every finish (otherwise the finish would accumulate onto the stale
// contents of cb_finished).

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_args.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_zones.hpp"

namespace mrs_args = matmul_reduce_scatter;

namespace ckl = compute_kernel_lib;

// Non-blocking: whether n tiles are at the front of cb (UNPACK reads the counter, MATH / PACK get its answer).
ALWI bool front_ready(uint32_t cb, uint32_t n) {
    uint32_t ready = 0;
    UNPACK({
        const uint16_t received =
            static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb))));
        const uint16_t avail = received - static_cast<uint16_t>(get_local_cb_interface(cb).tiles_acked);
        ready = avail >= n ? 1u : 0u;
        mailbox_write(ckernel::ThreadId::MathThreadId, ready);
        mailbox_write(ckernel::ThreadId::PackThreadId, ready);
    })
    MATH(ready = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(ready = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return ready != 0;
}

// K-block-outer path, one h x w subblock of one K-block: matmul into a fresh DEST section, fp32 pack into cb_partial
// at the subblock's row-major place (row width CN); acc_on flips the packer to L1 accumulation first (K-block 1's
// first pack). h / w are template arguments so every LLK loop of the subblock folds as in a single-shape loop.
template <bool row_mop, uint32_t h, uint32_t w, uint32_t kb, uint32_t CN>
ALWI void kblock_subblock(uint32_t cb0, uint32_t cb_in1, uint32_t cb_partial, uint32_t r0, uint32_t c0, bool acc_on) {
    tile_regs_acquire();
#ifndef SKIP_COMPUTE  // perf ablation (MRS_ABLATE=compute): only the LLK matmul call is stubbed, as in matmul_block
    ckernel::matmul_block_k<row_mop>(cb0, cb_in1, r0 * kb, c0, 0, false, w, h, kb, kb, CN);
#endif
    tile_regs_commit();
    tile_regs_wait();
    if (acc_on) {
        PACK((llk_pack_reconfig_l1_acc(1)));
    }
    ckl::pack_subblock_row_strided(0, cb_partial, r0 * CN + c0, CN, h, w);
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t cb_shared_res = get_named_compile_time_arg_val("cb_shared_res");
    constexpr uint32_t cb_shared_str = get_named_compile_time_arg_val("cb_shared_str");
    constexpr uint32_t cb_stream = get_named_compile_time_arg_val("cb_stream");
    constexpr uint32_t cb_partial = get_named_compile_time_arg_val("cb_partial");
    constexpr uint32_t cb_land = get_named_compile_time_arg_val("cb_land");
    constexpr uint32_t cb_finished = get_named_compile_time_arg_val("cb_finished");
    constexpr bool sd_m2 = get_named_compile_time_arg_val("sd_m2") != 0;
    constexpr uint32_t CM = get_named_compile_time_arg_val("CM");
    constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
    constexpr uint32_t P = get_named_compile_time_arg_val("P");
    constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
    constexpr uint32_t nkb = get_named_compile_time_arg_val("nkb");
    constexpr uint32_t nkb_res = get_named_compile_time_arg_val("nkb_res");
    constexpr uint32_t NP = get_named_compile_time_arg_val("NP");
    constexpr uint32_t sb_h = get_named_compile_time_arg_val("sb_h");
    constexpr uint32_t sb_w = get_named_compile_time_arg_val("sb_w");
    // split subblocks (kblock_outer_compute, host plan sb_rem): the main sb_h x sb_w subblocks tile the first
    // CN - rem_w columns, rem_h x rem_w subblocks the last rem_w (2x5 in half sync: 1x4, 1x4, 2x1)
    constexpr uint32_t rem_w = get_named_compile_time_arg_val("rem_w");
    constexpr uint32_t rem_h = get_named_compile_time_arg_val("rem_h");
    constexpr uint32_t main_w = CN - rem_w;
    static_assert(CM % sb_h == 0 && main_w % sb_w == 0, "subblock must tile the core block");
    static_assert(rem_w == 0 || CM % rem_h == 0, "remainder subblock must tile the last columns");
    constexpr uint32_t finish_lag = get_named_compile_time_arg_val("finish_lag");  // cb_partial = finish_lag + 1 slots
    // DEST-resident K (host plan dest_res, perf_experiments/dest_resident_k): 0 off; 1 the piece's whole K accumulated
    // in DEST, one fp32 pack per piece; 2 + fused finish (arrival added in DEST, packed bf16 into cb_finished)
    constexpr uint32_t dest_res = get_named_compile_time_arg_val("dest_res");
    static_assert(dest_res == 0 || (sb_h == CM && sb_w == CN), "DEST-resident: one subblock = the core block");
    // dr_spill (resident with a lag): a pending finish whose arrival lands mid-piece runs at the next K-block boundary
    // as in the K-block-outer path: the running fp32 DEST partial is packed into cb_spill (UnpackToDestFp32), the
    // finish runs, and the partial is copied straight back into DEST (fp32, lossless), so the piece's sum is the same
    // bits whether or not a finish interrupted it (deterministic)
    constexpr uint32_t cb_spill = get_named_compile_time_arg_val("cb_spill");
    constexpr bool dr_spill = get_named_compile_time_arg_val("dr_spill") != 0;
    constexpr bool dr_spill_force = get_named_compile_time_arg_val("dr_spill") == 2;  // test: save / restore always
    // valid-width compute (balanced_blocks): the piece's valid vm x vn block, compact in every slot
    constexpr bool vw = get_named_compile_time_arg_val("vw") != 0;
    // narrow (scatter -1 with vw): the W window's row stride is the piece's valid vn (reader: narrow)
    constexpr bool narrow = get_named_compile_time_arg_val("narrow") != 0;
    static_assert(!narrow || (vw && !sd_m2), "narrow W windows: scatter -1 valid-width compute");
    // K-block-outer path: uniform subblocks only (the subblocks covering the valid block; slots keep row stride CN)
    static_assert(!vw || dest_res > 0 || rem_w == 0, "valid-width compute: resident, or uniform subblocks");
    // fill_granularity: K-steps per resident K-block in a fill piece (1 off)
    constexpr uint32_t ff = get_named_compile_time_arg_val("ff");
    static_assert(ff >= 1 && kb % ff == 0, "fill sub-windows divide the K-block");
    static_assert(ff == 1 || dest_res > 0, "fill sub-windows: DEST-resident path");
    static_assert(ff == 1 || sd_m2 || CM == 1, "fill sub-windows of A: one row per core");
    constexpr uint32_t kf = kb / ff;
    constexpr uint32_t chunks_m = get_named_compile_time_arg_val("chunks_m");
    constexpr uint32_t n_row = get_named_compile_time_arg_val("n_row");
    constexpr uint32_t n_col = get_named_compile_time_arg_val("n_col");
    // first_pass_merge: pieces 0 and 1 in one K-interleaved pass (file header); needs the resident core block (one
    // subblock), the whole K of the shared operand resident and two cb_partial slots (host plan)
    constexpr bool merge = get_named_compile_time_arg_val("merge") != 0;
    // s1fix remainder fold (K-block-outer path, h x 1 column subblocks): the core's remainder tiles at slot column vn,
    // computed by one more sb_h x 1 subblock per K-block that covers them (rows clamped into the block)
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    static_assert(
        !fold || (vw && !narrow && dest_res == 0 && rem_w == 0 && sb_w == 1 && !merge && !sd_m2),
        "fold: scatter -1 K-block-outer valid-width path with column subblocks");
    static_assert(!merge || (dest_res > 0 && NP >= 2), "first-pass merge: DEST-resident plans with >= 2 pieces");
    // the pending-finish machinery: a finish lag, or the merge's piece 1 waiting for its arrival
    constexpr bool lagged = finish_lag > 0 || merge;
    mrs::set_chip(mrs_args::compute_common::TABLE);
    const uint32_t core = get_arg_val<uint32_t>(mrs_args::compute_rt::CORE);
    const uint32_t i_r = core & mrs_args::core_word::FIELD_MASK;
    const uint32_t i_c = (core >> mrs_args::core_word::I_C_SHIFT) & mrs_args::core_word::FIELD_MASK;
    // Blackhole row MOP (host: half sync and the resident core block; every matmul_block_k passes the init's ct_dim /
    // rt_dim)
#ifdef ARCH_BLACKHOLE
    constexpr bool row_mop = get_named_compile_time_arg_val("row_mop") != 0;
#else
    constexpr bool row_mop = false;
#endif

    // the shared operand (A on scatter -1, W on scatter -2) comes from the resident prefix when there is one
    constexpr uint32_t cb_shared_first = nkb_res > 0 ? cb_shared_res : cb_shared_str;
    constexpr uint32_t cb_in0 = sd_m2 ? cb_stream : cb_shared_first;
    constexpr uint32_t cb_in1 = sd_m2 ? cb_shared_first : cb_stream;
    constexpr bool prefix_suffix = !sd_m2 && nkb_res > 0 && nkb_res < nkb;
    // resident K-blocks spread over the K loop (host plan res_spread, packed4_feed) instead of the first nkb_res
    constexpr bool res_spread = get_named_compile_time_arg_val("res_spread") != 0;
    auto cb0_of = [](uint32_t b) {
        return (prefix_suffix && !mrs::res_block(b, nkb, nkb_res, res_spread)) ? cb_shared_str : cb_in0;
    };

    // fill_granularity: K-block b of piece pc is read from a fill sub-window stream (the resident shared operand)
    auto fill_blk = [](const mrs::Piece& pc, uint32_t b) {
        return ff > 1 && pc.fill && (sd_m2 || !prefix_suffix || mrs::res_block(b, nkb, nkb_res, res_spread));
    };
    // feed starvation zone: the shared operand's first sub-window in a fill piece, else the whole first K-block
    [[maybe_unused]] auto wait_first = [&](const mrs::Piece& pc) {
        const uint32_t sub = fill_blk(pc, 0) ? kf : kb;
        cb_wait_front(cb0_of(0), sd_m2 ? CM * kb : CM * sub);
        cb_wait_front(cb_in1, sd_m2 ? sub * CN : kb * CN);
    };

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_partial);

    CircularBuffer partial(cb_partial);
    DataflowBuffer partial_dfb(cb_partial), land_dfb(cb_land), fin_dfb(cb_finished);
    constexpr auto tiles = ckl::IterationShape::tiles(P);
    using ckl::input;
    using ckl::output;
    using WP = ckl::WaitPolicy;
    using PP = ckl::PopPolicy;
    using RP = ckl::ReservePolicy;
    using PS = ckl::PushPolicy;
    using M = ckl::InputTileMapping;
    constexpr auto in_partial = input(cb_partial, WP::None, PP::None, M::Block);
    constexpr auto in_land = input(cb_land, WP::None, PP::None, M::Block);
    constexpr auto out_finished = output(cb_finished, RP::None, PS::None);

    // ---- finish_piece of the front cb_partial slot (and the front cb_land slot when it has arrivals)
    auto finish = [&](uint32_t n_arr) {
        if (n_arr == 2) {
            MaybeDeviceZoneScope("cmp_fin_line1");
            // line owner: one arrival per pass. Pass 1 adds the first arrival back into cb_partial in place (fp32,
            // per-tile streaming: each tile is popped before its sum is packed into the freed slot); pass 2 below
            // adds the second. No indexed read of the second arrival: on a DRAM-landing ring of slots it can wrap.
            ckl::add<input(cb_partial), input(cb_land), output(cb_partial)>(tiles, partial_dfb, land_dfb, partial_dfb);
        }
        partial_dfb.wait_front(P);
        {
            MaybeDeviceZoneScope("cmp_wait_fin_slot");  // back-pressure: the port has not gathered slot p - d_fin
            fin_dfb.reserve_back(P);
        }
        if (n_arr == 0) {
            MaybeDeviceZoneScope("cmp_fin_copy");
            ckl::copy<in_partial, out_finished>(tiles, partial_dfb, fin_dfb);
        } else {
            {
                MaybeDeviceZoneScope("cmp_wait_land");  // the upstream chip's partial of this piece
                land_dfb.wait_front(P);
            }
            {
                MaybeDeviceZoneScope("cmp_fin_add");
                ckl::add<in_partial, in_land, out_finished>(tiles, partial_dfb, land_dfb, fin_dfb);
            }
            land_dfb.pop_front(P);
        }
        fin_dfb.push_back(P);
        partial_dfb.pop_front(P);
    };

    // ---- pending finishes (finish_lag >= 1): pieces [pend_first, pend_first + pend_n), oldest at every CB front
    uint32_t pend_first = 0, pend_n = 0;
    auto finish_front = [&]() {
        finish(mrs::read_piece(0, pend_first).n_arr);
        ++pend_first;
        --pend_n;
    };
    auto front_can_finish = [&]() { return mrs::read_piece(0, pend_first).n_arr == 0 || front_ready(cb_land, P); };

    // the matmul state (unpack formats, packer format and L1-acc flag, math MOP): before every piece's matmul and
    // after a finish run between two K-blocks
    bool rem_shape = false;  // split subblocks: the matmul init is the remainder shape's
    // (ct, rt: the matmul block, vw's valid block on the resident path)
    auto matmul_state_ct = [&](uint32_t cb0, bool l1_acc, uint32_t ct, uint32_t rt) {
        if constexpr (rem_w != 0) {
            rem_shape = false;
        }
        reconfig_data_format(cb_in1, cb0);  // matmul: srcA = in1, srcB = in0
        PACK((pack_reconfig_data_format(cb_partial)));
        PACK((llk_pack_reconfig_l1_acc(l1_acc ? 1 : 0)));
        ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, ct, rt, kb);
    };
    auto matmul_state = [&](uint32_t cb0, bool l1_acc) { matmul_state_ct(cb0, l1_acc, sb_w, sb_h); };

    // ---- DEST-resident piece (dest_res >= 1): one DEST acquire for the whole K, one pack per piece
    // vw: the valid block, compact (DEST tile i -> slot tile i); else the nominal block at row stride CN
    auto pack_block = [&](uint32_t cb, uint32_t vm, uint32_t vn) {
        if constexpr (vw) {
            ckl::pack_subblock_row_strided(0, cb, 0, vn, vm, vn);
        } else {
            ckl::pack_subblock_row_strided(0, cb, 0, CN, CM, CN);
        }
    };
    // ---- finish_piece after a matmul whose fp32 partial is in cb_partial (finish_lag: see the file header)
    auto pending_after_matmul = [&](const mrs::Piece& pc, uint32_t p) {
        if constexpr (!lagged) {
            finish(pc.n_arr);
        } else {
            // keep at most finish_lag - 1 older pieces pending besides this one; a line owner drains them all first.
            // finish_lag 0 with the merge (only the merged piece 1 is ever pending): drain it, then the lag-0 finish
            const bool blocking = pc.n_arr == 2 || finish_lag == 0;
            const uint32_t keep = blocking ? 0 : finish_lag - 1;
            while (pend_n > keep) {
                MaybeDeviceZoneScope("cmp_fin_trail");
                finish_front();
            }
            if (blocking) {
                finish(pc.n_arr);
                pend_first = p + 1;
            } else {
                pend_first = pend_n == 0 ? p : pend_first;
                ++pend_n;
                while (pend_n > 0 && front_can_finish()) {
                    MaybeDeviceZoneScope("cmp_fin_now");
                    finish_front();
                }
            }
        }
    };
    auto resident_piece = [&](const mrs::Piece& pc, uint32_t p) {
        uint32_t vm = CM, vn = CN;
        if constexpr (vw) {
            const mrs::CoreBlock blk = mrs::core_block(0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
            vm = blk.vm;
            vn = blk.vn;
        }
        const uint32_t nv = vm * vn;  // DEST tiles of the piece
        if constexpr (lagged) {
            // pending pieces whose arrival landed during the previous matmul: finish them before DEST is taken
            while (pend_n > 0 && front_can_finish()) {
                MaybeDeviceZoneScope("cmp_fin_pre");
                finish_front();
            }
        }
#if defined(MRS_ZONES)
        {
            // feed starvation, apart from the matmul (as on the K-block-outer path): the piece's first K-block of both
            // operands; the loop's own per-K-block wait then returns at once (only the unpack thread blocks here)
            MaybeDeviceZoneScope("cmp_wait_feed");
            wait_first(pc);
        }
#endif
        {
            MaybeDeviceZoneScope("cmp_mm");
            matmul_state_ct(cb_in0, false, vn, vm);  // never L1-accumulated: one pack per piece
            tile_regs_acquire();
            for (uint32_t b = 0; b < nkb; ++b) {
                const uint32_t cb0 = cb0_of(b);
                if constexpr (dr_spill) {
                    if (b > 0 && (dr_spill_force || (pend_n > 0 && front_can_finish()))) {
                        MaybeDeviceZoneScope("cmp_fin_spill");
                        cb_reserve_back(cb_spill, P);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_block(cb_spill, vm, vn);  // packer format = cb_partial's (fp32) = cb_spill's
                        tile_regs_release();
                        cb_push_back(cb_spill, P);
                        while (pend_n > 0 && front_can_finish()) {
                            finish_front();
                        }
                        cb_wait_front(cb_spill, P);
                        tile_regs_acquire();
                        reconfig_data_format_srca(cb_spill);
                        copy_init(cb_spill);
                        for (uint32_t i = 0; i < nv; ++i) {  // compact (vw) or the nominal block: tile i -> i
                            copy_tile(cb_spill, i, i);
                        }
                        cb_pop_front(cb_spill, P);
                        matmul_state_ct(cb0, false, vn, vm);
                    }
                }
                if (fill_blk(pc, b)) {
                    // fill_granularity: ff K-steps, each after its shared sub-window landed (the streamed operand's
                    // window whole first)
                    const uint32_t rs = narrow ? vn : CN;  // in1 row stride
                    if constexpr (sd_m2) {
                        cb_wait_front(cb0, CM * kb);
                    } else {
                        cb_wait_front(cb_in1, kb * CN);
                    }
                    for (uint32_t s = 0; s < ff; ++s) {
                        if constexpr (sd_m2) {
                            cb_wait_front(cb_in1, (s + 1) * kf * CN);
                        } else {
                            cb_wait_front(cb0, (s + 1) * kf);  // CM == 1: K-tiles [0, (s + 1) kf) of the A window
                        }
#ifndef SKIP_COMPUTE
                        ckernel::matmul_block_k<row_mop>(
                            cb0, cb_in1, s * kf, s * kf * rs, 0, false, vn, vm, kb, kf, rs);
#endif
                    }
                } else {
                    cb_wait_front(cb0, CM * kb);
                    cb_wait_front(cb_in1, kb * CN);
#ifndef SKIP_COMPUTE  // perf ablation (MRS_ABLATE=compute): only the LLK matmul call is stubbed
                    ckernel::matmul_block_k<row_mop>(cb0, cb_in1, 0, 0, 0, false, vn, vm, kb, kb, narrow ? vn : CN);
#endif
                }
                cb_pop_front(cb0, CM * kb);
                cb_pop_front(cb_in1, kb * CN);
            }
        }
        // fused finish (dest_res 2): blocking at lag 0; with a lag only when the arrival has landed and no older piece
        // is pending (finishes stay in piece order), else the fp32 pack and a pending finish
        bool fused = false;
        if constexpr (dest_res == 2) {
            // (merge at lag 0: the merged piece 1 still pending takes the fp32 pack, then is drained before this
            // piece's blocking finish)
            fused = pc.n_arr < 2 && pend_n == 0 && (finish_lag == 0 || pc.n_arr == 0 || front_ready(cb_land, P));
        }
        if (fused) {
            MaybeDeviceZoneScope("cmp_fin_fused");
            {
                MaybeDeviceZoneScope("cmp_wait_fin_slot");
                fin_dfb.reserve_back(P);
            }
            if (pc.n_arr == 1) {
                {
                    MaybeDeviceZoneScope("cmp_wait_land");
                    land_dfb.wait_front(P);
                }
                // srcA <- the fp32 DEST partial (MOVD2A), formatted as the finish's unpacked cb_partial; srcB <- the
                // arrival. ELWADD overwrites DEST[i] with partial + arrival.
                reconfig_data_format(cb_partial, cb_land);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_land);
                for (uint32_t i = 0; i < nv; ++i) {
                    add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_land, i, i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            PACK((pack_reconfig_data_format(cb_finished)));
            pack_block(cb_finished, vm, vn);
            tile_regs_release();
            if (pc.n_arr == 1) {
                land_dfb.pop_front(P);
            }
            fin_dfb.push_back(P);
        } else {
            partial.reserve_back(P);
            tile_regs_commit();
            tile_regs_wait();
            pack_block(cb_partial, vm, vn);
            tile_regs_release();
            partial.push_back(P);
            pending_after_matmul(pc, p);
        }
    };

    // ---- first_pass_merge: pieces 0 and 1 in one K-interleaved pass, two fp32 cb_partial slots (file header)
    auto merged_pass = [&]() {
        const mrs::Piece pq[2] = {mrs::read_piece(0, 0), mrs::read_piece(0, 1)};
        uint32_t vm[2] = {CM, CM}, vn[2] = {CN, CN};
        if constexpr (vw) {
            for (uint32_t q = 0; q < 2; ++q) {
                const mrs::CoreBlock blk = mrs::core_block(0, NP, chunks_m, pq[q], n_row, n_col, i_r, i_c);
                vm[q] = blk.vm;
                vn[q] = blk.vn;
            }
        }
        // the resident shared-operand window of K-block b serves both pieces; each piece has its own streamed window
        // (the reader sends them in pass order: piece 0's K-block b, then piece 1's)
        constexpr uint32_t cb_sh = sd_m2 ? cb_in1 : cb_in0;
        constexpr uint32_t sh_win = sd_m2 ? kb * CN : CM * kb;
        constexpr uint32_t st_win = sd_m2 ? CM * kb : kb * CN;
#if defined(MRS_ZONES)
        {
            // the fill's first window, or its first sub-window with fill sub-windows (and piece 0's first streamed
            // window)
            MaybeDeviceZoneScope("cmp_wait_feed");
            wait_first(pq[0]);
        }
#endif
        {
            MaybeDeviceZoneScope("cmp_mm");
            partial.reserve_back(2 * P);  // slot q = tiles [q P, q P + P), one push of both after the pass
            matmul_state_ct(cb_in0, false, vn[0], vm[0]);
            uint32_t held = 0;  // the piece whose (vn, vm) the matmul init holds
            for (uint32_t b = 0; b < nkb; ++b) {
                // fill_granularity inside the pass: piece 0 runs a fill K-block in ff K-steps, each after its resident
                // sub-window landed (cumulative waits); piece 1 then finds the whole window landed
                const bool sub_k = fill_blk(pq[0], b);
                if (!sub_k) {
                    cb_wait_front(cb_sh, sh_win);
                }
                for (uint32_t q = 0; q < 2; ++q) {
                    if (vn[q] != vn[held] || vm[q] != vm[held]) {
                        ckernel::matmul_block_init<row_mop>(cb_in0, cb_in1, false, vn[q], vm[q], kb);
                    }
                    held = q;
                    cb_wait_front(cb_stream, st_win);
                    tile_regs_acquire();
                    const uint32_t rs = narrow ? vn[q] : CN;  // in1 row stride
                    if (q == 0 && sub_k) {
                        for (uint32_t s = 0; s < ff; ++s) {
                            cb_wait_front(cb_sh, (s + 1) * (sd_m2 ? kf * CN : kf));  // ff > 1 on sd -1: CM == 1
#ifndef SKIP_COMPUTE
                            ckernel::matmul_block_k<row_mop>(
                                cb_in0, cb_in1, s * kf, s * kf * rs, 0, false, vn[q], vm[q], kb, kf, rs);
#endif
                        }
                    } else {
#ifndef SKIP_COMPUTE  // perf ablation (MRS_ABLATE=compute): only the LLK matmul call is stubbed
                        ckernel::matmul_block_k<row_mop>(cb_in0, cb_in1, 0, 0, 0, false, vn[q], vm[q], kb, kb, rs);
#endif
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    if (b == 1 && q == 0) {
                        PACK((llk_pack_reconfig_l1_acc(1)));  // K-block 0 packed plainly, the rest accumulate
                    }
                    if constexpr (vw) {
                        ckl::pack_subblock_row_strided(0, cb_partial, q * P, vn[q], vm[q], vn[q]);  // compact
                    } else {
                        ckl::pack_subblock_row_strided(0, cb_partial, q * P, CN, CM, CN);
                    }
                    tile_regs_release();
                    cb_pop_front(cb_stream, st_win);
                }
                cb_pop_front(cb_sh, sh_win);
            }
            partial.push_back(2 * P);
            PACK((llk_pack_reconfig_l1_acc(0)));  // the finishes pack plainly (see the file header)
        }
        // piece 0: a start piece (host predicate), finished at once
        finish(pq[0].n_arr);
        if (pq[1].n_arr == 0) {
            finish(0);
            pend_first = 2;
        } else {
            // piece 1's arrival is the upstream chip's piece 0: pending, finished as soon as it lands (lag machinery)
            pend_first = 1;
            pend_n = 1;
            while (pend_n > 0 && front_can_finish()) {
                MaybeDeviceZoneScope("cmp_fin_now");
                finish_front();
            }
        }
    };
    uint32_t p_first = 0;
    if constexpr (merge) {
        merged_pass();
        p_first = 2;
    }

    for (uint32_t p = p_first; p < NP; ++p) {
        const mrs::Piece pc = mrs::read_piece(0, p);

        // ---- matmul_piece: one caller-owned fp32 slot, L1-accumulated across the K-blocks
#if defined(MRS_ZONES)
        {
            // feed starvation, apart from the matmul: the piece's first K-block of both operands (the loop's own
            // per-K-block wait then returns at once; only the unpack thread blocks here); a fill piece with fill
            // sub-windows: the shared operand's first sub-window
            MaybeDeviceZoneScope("cmp_wait_feed");
            wait_first(pc);
        }
#endif
        if constexpr (dest_res > 0) {
            resident_piece(pc, p);
            continue;
        }
        {
            MaybeDeviceZoneScope("cmp_mm");
            // vw (uniform subblocks): only the subblocks that cover the valid vm x vn block (the slot keeps row stride
            // CN; the tiles past the valid block are never packed in this piece and never handed off)
            uint32_t n_sr = CM / sb_h, n_sc = CN / sb_w, k1 = CN;
            [[maybe_unused]] uint32_t f_vn = 0, f_r0 = 0, f_nr = 0;
            [[maybe_unused]] bool f_rshape = false;  // fold: the matmul init is the remainder shape's
            if constexpr (vw && rem_w == 0) {
                const mrs::CoreBlock blk = mrs::core_block<fold>(0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
                n_sr = (blk.vm + sb_h - 1) / sb_h;
                n_sc = (blk.vn + sb_w - 1) / sb_w;
                k1 = narrow ? blk.vn : CN;
                if constexpr (fold) {
                    f_vn = blk.vn;
                    f_nr = blk.rem_nr;
                    f_r0 = blk.rem_r0;
                }
            }
            partial.reserve_back(P);
            matmul_state(cb_in0, false);
            for (uint32_t b = 0; b < nkb; ++b) {
                const uint32_t cb0 = cb0_of(b);
                if constexpr (finish_lag > 0) {
                    // a pending piece whose arrival landed during the previous K-blocks: finish it now
                    if (b > 0 && pend_n > 0 && front_can_finish()) {
                        MaybeDeviceZoneScope("cmp_fin_inline");
                        PACK((llk_pack_reconfig_l1_acc(0)));
                        do {
                            finish_front();
                        } while (pend_n > 0 && front_can_finish());
                        matmul_state(cb0, true);  // K-blocks > 0 accumulate
                        if constexpr (fold) {
                            f_rshape = false;
                        }
                    }
                }
                cb_wait_front(cb0, CM * kb);
                cb_wait_front(cb_in1, kb * CN);
                if constexpr (rem_w == 0) {
                    // s1fix fold: the remainder tiles as one f_nr x 1 subblock at column vn, its own matmul shape; the
                    // two shapes alternate their order by K-block (main, rem | rem, main) so the MOP is reprogrammed
                    // once per K-block. K-block 1's first pack (whichever shape) flips the packer to L1-accumulate.
                    [[maybe_unused]] const bool f_on = fold && f_nr != 0;
                    [[maybe_unused]] auto run_fold_rem = [&]() {
                        if (!f_rshape) {
                            ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, 1, f_nr, kb);
                            f_rshape = true;
                        }
                        tile_regs_acquire();
#ifndef SKIP_COMPUTE
                        ckernel::matmul_block_k<row_mop>(cb0, cb_in1, f_r0 * kb, f_vn, 0, false, 1, f_nr, kb, kb, k1);
#endif
                        tile_regs_commit();
                        tile_regs_wait();
                        if (b == 1 && (b & 1) == 1) {
                            PACK((llk_pack_reconfig_l1_acc(1)));  // odd K-blocks start on the remainder
                        }
                        ckl::pack_subblock_row_strided(0, cb_partial, f_r0 * CN + f_vn, CN, f_nr, 1);
                        tile_regs_release();
                    };
                    if constexpr (fold) {
                        if (f_on && (b & 1) == 1) {
                            run_fold_rem();
                        }
                        if (f_rshape) {
                            ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, sb_w, sb_h, kb);
                            f_rshape = false;
                        }
                    }
                    // one subblock shape (the round-start loop, verbatim)
                    for (uint32_t sr = 0; sr < n_sr; ++sr) {
                        for (uint32_t sc = 0; sc < n_sc; ++sc) {
                            tile_regs_acquire();
#ifndef SKIP_COMPUTE  // perf ablation (MRS_ABLATE=compute): only the LLK matmul call is stubbed, as in matmul_block
                            ckernel::matmul_block_k<row_mop>(
                                cb0, cb_in1, sr * sb_h * kb, sc * sb_w, 0, false, sb_w, sb_h, kb, kb, k1);
#endif
                            tile_regs_commit();
                            tile_regs_wait();
                            if (b == 1 && sr == 0 && sc == 0 && !(fold && f_nr != 0)) {
                                PACK((llk_pack_reconfig_l1_acc(1)));  // K-block 0 packed plainly, the rest accumulate
                            }
                            ckl::pack_subblock_row_strided(0, cb_partial, sr * sb_h * CN + sc * sb_w, CN, sb_h, sb_w);
                            tile_regs_release();
                        }
                    }
                    if constexpr (fold) {
                        if (f_on && (b & 1) == 0) {
                            run_fold_rem();
                        }
                    }
                } else {
                    // split subblocks: main sb_h x sb_w over the first main_w columns, rem_h x rem_w over the rest.
                    // K-block 0 packs plainly, the rest accumulate: the first pack of K-block 1 (the remainder's, as
                    // odd K-blocks start on it) flips the packer
                    auto run_main = [&]() {
                        for (uint32_t sr = 0; sr < CM / sb_h; ++sr) {
                            for (uint32_t sc = 0; sc < main_w / sb_w; ++sc) {
                                kblock_subblock<row_mop, sb_h, sb_w, kb, CN>(
                                    cb0, cb_in1, cb_partial, sr * sb_h, sc * sb_w, false);
                            }
                        }
                    };
                    // the two shapes alternate their order by K-block (main, rem | rem, main | ...), so the matmul
                    // MOP is reprogrammed once per K-block; the init follows the shape in use (matmul_state: main)
                    auto shape = [&](bool rem) {
                        if (rem != rem_shape) {
                            if (rem) {
                                ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, rem_w, rem_h, kb);
                            } else {
                                ckernel::matmul_block_init<row_mop>(cb0, cb_in1, false, sb_w, sb_h, kb);
                            }
                            rem_shape = rem;
                        }
                    };
                    auto run_rem = [&]() {
                        for (uint32_t rr = 0; rr < CM / rem_h; ++rr) {
                            kblock_subblock<row_mop, rem_h, rem_w, kb, CN>(
                                cb0, cb_in1, cb_partial, rr * rem_h, main_w, b == 1 && rr == 0);
                        }
                    };
                    if ((b & 1) == 0) {
                        shape(false);
                        run_main();
                        shape(true);
                        run_rem();
                    } else {
                        shape(true);
                        run_rem();
                        shape(false);
                        run_main();
                    }
                }
                cb_pop_front(cb0, CM * kb);
                cb_pop_front(cb_in1, kb * CN);
            }
            partial.push_back(P);
            PACK((llk_pack_reconfig_l1_acc(0)));  // the finish packs plainly (see the file header)
        }

        // ---- finish_piece
        pending_after_matmul(pc, p);
    }
    while (pend_n > 0) {  // finish_lag >= 1: the pieces still pending after the last matmul
        MaybeDeviceZoneScope("cmp_fin_trail");
        finish_front();
    }
}
