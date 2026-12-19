// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs): matmul_piece + finish_piece, per item in transport order.
//
// matmul_piece: compute_kernel_lib::matmul_block over the core's core_m x core_n tiles of the piece, Kt in K-blocks
//   of kb, fp32 DEST (spill to cb_partial_spill in fp32 between K-blocks when there is more than one).
// finish_piece: the helper's PostComputeFn hook runs on the LAST K-block, per output subblock, while the subblock is
//   still in DEST: DEST += arrival (bf16 tile from the neighbour, FPU add against a zero tile with acc_to_dest), for
//   the fwd and/or bwd arrival of the item, then the matmul state is restored (helper restore contract). The sum is
//   packed bf16 into cb_finished by the helper (SubblockMajor). Every cross-chip add accumulates in fp32 DEST.
// Every item occupies exactly P_fin pages of cb_finished (the compute pads after the helper's pushes) and consumes
//   exactly one P_land landing slot per arrival, so every core of the rectangle walks uniform counts even where its
//   extent in a piece is 0 (it then only drains its windows / arrivals and pads its slot).
//
// Raw-LLK note (op_design "Helpers considered and rejected"): add_init / add_tiles inside the hook. add<> and
// eltwise_chain own their own DEST acquire/commit/release and cannot run on the matmul's already-acquired DEST.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act = mrs::cb::ACT_WINDOW;
constexpr uint32_t cb_weight = mrs::cb::WEIGHT_WINDOW;
constexpr uint32_t cb_spill = mrs::cb::PARTIAL_SPILL;
constexpr uint32_t cb_finished = mrs::cb::FINISHED;
constexpr uint32_t cb_land_fwd = mrs::cb::LANDING_FWD;
constexpr uint32_t cb_land_bwd = mrs::cb::LANDING_BWD;
constexpr uint32_t cb_zero = mrs::cb::ZERO;
constexpr uint32_t cb_hold = mrs::cb::HOLD;

// finish=hold (Perf 1, overlap_first_send; the Line end chips): an item with arrival(s) runs its WHOLE matmul first
// (every output subblock packed fp32 into cb_hold, no arrival wait inside the helper's hook), then waits its
// arrival(s), reloads the fp32 partial straight into DEST (UnpackToDestFp32: lossless) and runs the same DEST +=
// arrival + 0 adds (fwd then bwd, fp32 DEST), packing bf16 into cb_finished in the same SubblockMajor tile order. In
// the hook path the arrival wait sits after the FIRST subblock's matmul, so the remaining subblocks' matmul (~half the
// item) runs after the arrival lands; here none does. Raw-LLK note: copy_init / copy_tile / add_tiles / pack_tile on a
// caller-owned DEST window; no kernel_lib helper reloads an fp32 CB and accumulates a second CB into it (same gap as
// the hook, op_design "Helpers considered").
template <uint32_t DEST_TILES>
ALWI void finish_from_hold(bool fwd, bool bwd, uint32_t tiles, uint32_t p_land) {
    cb_wait_front(cb_hold, tiles);
    {
        MaybeDeviceZoneScope("c_arr_wait");  // unpack thread: blocked on a remote chip's arrival
        if (fwd) {
            cb_wait_front(cb_land_fwd, p_land);
        }
        if (bwd) {
            cb_wait_front(cb_land_bwd, p_land);
        }
    }
    cb_reserve_back(cb_finished, tiles);
    PACK((pack_reconfig_data_format(cb_finished)));
    uint32_t srca = cb_weight, srcb = cb_act;  // the matmul left srcA = W, srcB = A
    for (uint32_t t0 = 0; t0 < tiles; t0 += DEST_TILES) {
        const uint32_t n = tiles - t0 < DEST_TILES ? tiles - t0 : DEST_TILES;
        tile_regs_acquire();
        reconfig_data_format_srca(srca, cb_hold);
        copy_init(cb_hold);
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_hold, t0 + i, i);
        }
        srca = cb_hold;
        if (fwd) {
            reconfig_data_format(srca, cb_land_fwd, srcb, cb_zero);
            add_init(cb_land_fwd, cb_zero, true /* acc_to_dest: DEST += arrival + 0 */);
            for (uint32_t i = 0; i < n; ++i) {
                add_tiles(cb_land_fwd, cb_zero, t0 + i, 0, i);
            }
            srca = cb_land_fwd;
            srcb = cb_zero;
        }
        if (bwd) {
            reconfig_data_format(srca, cb_land_bwd, srcb, cb_zero);
            add_init(cb_land_bwd, cb_zero, true);
            for (uint32_t i = 0; i < n; ++i) {
                add_tiles(cb_land_bwd, cb_zero, t0 + i, 0, i);
            }
            srca = cb_land_bwd;
            srcb = cb_zero;
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile<true>(i, cb_finished, t0 + i);
        }
        tile_regs_release();
    }
    cb_push_back(cb_finished, tiles);
    cb_pop_front(cb_hold, tiles);
    // restore the matmul's source formats (the next helper call runs its short init)
    reconfig_data_format(srca, cb_weight, srcb, cb_act);
}

// finish_piece: DEST += arrival(s), subblock by subblock (tile offset advances in SubblockMajor order, the order the
// upstream core packed the same piece in).
struct FinishInDest {
    bool fwd, bwd;
    uint32_t p_land;
    uint32_t sb_h, sb_w, kb;
    uint32_t tile_off;
    ALWI void add_arrival(uint32_t cb_land, uint32_t old_srca, uint32_t old_srcb, uint32_t n) {
        reconfig_data_format(old_srca, cb_land, old_srcb, cb_zero);
        add_init(cb_land, cb_zero, true /* acc_to_dest: DEST += arrival + 0 */);
        for (uint32_t i = 0; i < n; ++i) {
            add_tiles(cb_land, cb_zero, tile_off + i, 0, i);
        }
    }
    ALWI void operator()(uint32_t n) {
        if (!fwd && !bwd) {
            return;
        }
        if (tile_off == 0) {  // first subblock: the arrival(s) must have landed
            MaybeDeviceZoneScope("c_arr_wait");  // unpack thread: blocked on a remote chip's arrival
            if (fwd) {
                cb_wait_front(cb_land_fwd, p_land);
            }
            if (bwd) {
                cb_wait_front(cb_land_bwd, p_land);
            }
        }
        uint32_t srca = cb_weight, srcb = cb_act;  // matmul: srcA = in1 (W), srcB = in0 (A)
        if (fwd) {
            add_arrival(cb_land_fwd, srca, srcb, n);
            srca = cb_land_fwd;
            srcb = cb_zero;
        }
        if (bwd) {
            add_arrival(cb_land_bwd, srca, srcb, n);
            srca = cb_land_bwd;
            srcb = cb_zero;
        }
        // restore the matmul state (helper restore contract): reconfig both sources, then the short matmul init
        reconfig_data_format(srca, cb_weight, srcb, cb_act);
        ckernel::matmul_block_init(cb_act, cb_weight, false, sb_w, sb_h, kb);
        tile_off += n;
    }
};

// PostKBlockFn. Streamed / resident windows are pushed at the nominal size; drop the A rows past core_m after each
// K-block. With packer L1 accumulation every non-last K-block must pack its partial onto the SAME spill pages: the
// helper drains them after each K-block but the last two, so this wraps the spill FIFO back to its base (credit-only
// push + pop of the spill_pages - tiles pages past the core's tiles) after each drained K-block. Block nkb-2 is not
// drained (the last K-block reloads it), so it is not wrapped.
template <bool L1_ACC>
struct PopActPad {
    uint32_t pad;
    uint32_t spill_pad;
    ALWI void operator()(uint32_t block, uint32_t num_k_blocks, bool) const {
        if (pad) {
            cb_wait_front(cb_act, pad);
            cb_pop_front(cb_act, pad);
        }
        if constexpr (L1_ACC) {
            if (spill_pad && num_k_blocks >= 3 && block < num_k_blocks - 2) {
                cb_reserve_back(cb_spill, spill_pad);
                cb_push_back(cb_spill, spill_pad);
                cb_wait_front(cb_spill, spill_pad);
                cb_pop_front(cb_spill, spill_pad);
            }
        }
    }
};

void kernel_main() {
    constexpr uint32_t kb = get_compile_time_arg_val(0);
    constexpr uint32_t nkb = get_compile_time_arg_val(1);
    constexpr uint32_t nom_m = get_compile_time_arg_val(2);
    constexpr uint32_t nom_n = get_compile_time_arg_val(3);
    constexpr uint32_t lines_m = get_compile_time_arg_val(4);
    constexpr uint32_t lines_n = get_compile_time_arg_val(5);
    constexpr uint32_t C = get_compile_time_arg_val(6);
    constexpr uint32_t NI = get_compile_time_arg_val(7);
    constexpr uint32_t P_fin = get_compile_time_arg_val(8);
    constexpr uint32_t P_land = get_compile_time_arg_val(9);
    constexpr uint32_t sb_limit = get_compile_time_arg_val(10);  // the writer maps SubblockMajor with the same limit
    constexpr uint32_t spill_pages = get_compile_time_arg_val(11);  // cb_partial_spill capacity (host spill_pages)
    constexpr bool finish_hold = get_compile_time_arg_val(12) != 0;  // finish=hold (see finish_from_hold)
    constexpr uint32_t hold_pages = get_compile_time_arg_val(13);    // cb_hold capacity (multiple of every subblock)
    // packer L1 accumulation across K-blocks (gains from nkb >= 3: one pack per K-block boundary and a single
    // reload, instead of a pack + fp32 reload per boundary)
    constexpr bool l1_acc = nkb > 2 && get_compile_time_arg_val(14) != 0;
    using PostKBlock = PopActPad<l1_acc>;
    static_assert(sb_limit >= 1 && sb_limit <= ckl::DEST_AUTO_LIMIT, "subblock limit exceeds DEST");
    constexpr uint32_t a_push = nom_m * kb;
    constexpr uint32_t w_push = kb * nom_n;
    constexpr uint32_t pieces_idx = mrs::common::COUNT;
    constexpr uint32_t items_idx = pieces_idx + 2 * C * 2;
    // the spill CB exists only when a piece has more than one K-block; else the helper's placeholder is cb_finished
    constexpr uint32_t cb_interm = nkb > 1 ? cb_spill : cb_finished;

    const uint32_t m_idx = get_arg_val<uint32_t>(mrs::mm_rt::M_IDX);
    const uint32_t n_idx = get_arg_val<uint32_t>(mrs::mm_rt::N_IDX);
    const uint32_t half = get_arg_val<uint32_t>(mrs::mm_rt::HALF);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weight, cb_finished);
    CircularBuffer act_buf(cb_act), weight_buf(cb_weight), fin_buf(cb_finished), interm_buf(cb_interm);
    cb_wait_front(cb_zero, 1);  // the writer's zero tile; never popped
    CircularBuffer hold_buf(cb_hold), held_interm(nkb > 1 ? cb_spill : cb_hold);
    uint32_t hold_wr = 0;   // cb_hold write offset (pages, mod hold_pages); empty between items
    uint32_t spill_wr = 0;  // cb_partial_spill write offset (pages, mod spill_pages); the FIFO is empty between pieces

    for (uint32_t i = 0; i < NI; ++i) {
        MaybeDeviceZoneScope("c_item");  // occupancy: window waits + matmul + arrival waits + pack of one item
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t rot_m = mrs::item::rot_m(word), rot_n = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t core_m = mrs::line_extent(dims & 0xFFFF, lines_m, m_idx, rot_m);
        const uint32_t core_n = mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
        const bool fwd = !mrs::ablate::NO_XFER && (word & mrs::item::ARR_FWD) != 0;
        const bool bwd = !mrs::ablate::NO_XFER && (word & mrs::item::ARR_BWD) != 0;
        const uint32_t tiles = mrs::ablate::NO_MATH ? 0 : core_m * core_n;  // tiles packed into this item's slot

        if (tiles > 0) {
            if constexpr (nkb > 1) {
                // The helper spills one subblock per push and a push must not straddle the FIFO end. The spill FIFO
                // is empty here (the last K-block reloaded everything), so wrap it back to its base with a
                // credit-only push + pop; spill_pages is a multiple of every subblock size, so no push straddles.
                const uint32_t pad = (spill_pages - spill_wr) % spill_pages;
                if (pad > 0) {
                    cb_reserve_back(cb_spill, pad);
                    cb_push_back(cb_spill, pad);
                    cb_wait_front(cb_spill, pad);
                    cb_pop_front(cb_spill, pad);
                }
                // one spill of the core's tiles per non-last K-block; under L1 acc the wraps leave only the last one
                spill_wr = ((l1_acc ? 1 : nkb - 1) * tiles) % spill_pages;
            }
            const mrs::Subblock sb = mrs::choose_subblock(core_m, core_n, sb_limit);
            const auto shape = ckl::MatmulBlockShape::of(core_m / sb.h, core_n / sb.w, sb.h, sb.w, kb, nkb);
            if (finish_hold && (fwd || bwd)) {
                // realign the (empty) hold FIFO to its base: no subblock push straddles its end, and the finish
                // reads tiles [0, tiles) from the read pointer without a wrap
                const uint32_t hpad = (hold_pages - hold_wr) % hold_pages;
                if (hpad > 0) {
                    cb_reserve_back(cb_hold, hpad);
                    cb_push_back(cb_hold, hpad);
                    cb_wait_front(cb_hold, hpad);
                    cb_pop_front(cb_hold, hpad);
                }
                hold_wr = tiles % hold_pages;
                ckl::matmul_block<
                    false,
                    l1_acc,
                    ckl::LastBlockTarget::Out,
                    ckl::OutputCBLayout::SubblockMajor,
                    ckl::matmul_config::InitMode::Short,
                    ckl::InputPolicy::WaitAndPopPerKBlock,
                    ckl::InputPolicy::WaitAndPopPerKBlock,
                    FinishInDest,
                    ckl::NoPreKBlock,
                    PostKBlock>(
                    act_buf,
                    weight_buf,
                    hold_buf,
                    held_interm,
                    shape,
                    FinishInDest{false, false, P_land, sb.h, sb.w, kb, 0},
                    ckl::NoPreKBlock{},
                    nom_n,
                    0,
                    PostKBlock{(nom_m - core_m) * kb, (spill_pages - tiles % spill_pages) % spill_pages});
                finish_from_hold<sb_limit>(fwd, bwd, tiles, P_land);
            } else {
                ckl::matmul_block<
                    false,
                    l1_acc,
                    ckl::LastBlockTarget::Out,
                    ckl::OutputCBLayout::SubblockMajor,
                    ckl::matmul_config::InitMode::Short,
                    ckl::InputPolicy::WaitAndPopPerKBlock,
                    ckl::InputPolicy::WaitAndPopPerKBlock,
                    FinishInDest,
                    ckl::NoPreKBlock,
                    PostKBlock>(
                    act_buf,
                    weight_buf,
                    fin_buf,
                    interm_buf,
                    shape,
                    FinishInDest{fwd, bwd, P_land, sb.h, sb.w, kb, 0},
                    ckl::NoPreKBlock{},
                    nom_n /* in1_per_core_w: W windows keep the nominal row stride */,
                    0,
                    PostKBlock{(nom_m - core_m) * kb, (spill_pages - tiles % spill_pages) % spill_pages});
            }
        } else {
            // empty extent in this piece: drain the windows the line pushed anyway
            MaybeDeviceZoneScope("c_drain_empty");
            for (uint32_t b = 0; b < nkb; ++b) {
                cb_wait_front(cb_act, a_push);
                cb_pop_front(cb_act, a_push);
                cb_wait_front(cb_weight, w_push);
                cb_pop_front(cb_weight, w_push);
            }
            if (fwd) {
                cb_wait_front(cb_land_fwd, P_land);
            }
            if (bwd) {
                cb_wait_front(cb_land_bwd, P_land);
            }
        }
        if (fwd) {
            cb_pop_front(cb_land_fwd, P_land);
        }
        if (bwd) {
            cb_pop_front(cb_land_bwd, P_land);
        }
        if (tiles < P_fin) {  // every item fills one whole slot of cb_finished
            cb_reserve_back(cb_finished, P_fin - tiles);
            cb_push_back(cb_finished, P_fin - tiles);
        }
    }
}
