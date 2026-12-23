// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs): matmul_piece + finish_piece, per item in transport order.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act = mrs::cb::ACT_WINDOW;
constexpr uint32_t cb_weight = mrs::cb::WEIGHT_WINDOW;
constexpr uint32_t cb_spill = mrs::cb::PARTIAL_SPILL;
constexpr uint32_t cb_finished = mrs::cb::FINISHED;
constexpr uint32_t cb_land_fwd = mrs::cb::LANDING_FWD;
constexpr uint32_t cb_land_bwd = mrs::cb::LANDING_BWD;
constexpr uint32_t cb_zero = mrs::cb::ZERO;
constexpr uint32_t cb_hold = mrs::cb::HOLD;

template <uint32_t DEST_TILES>
ALWI void finish_from_hold(bool fwd, bool bwd, uint32_t tiles, uint32_t p_land) {
    cb_wait_front(cb_hold, tiles);
    {
        MaybeDeviceZoneScope("c_arr_wait");
        if (fwd) {
            cb_wait_front(cb_land_fwd, p_land);
        }
        if (bwd) {
            cb_wait_front(cb_land_bwd, p_land);
        }
    }
    cb_reserve_back(cb_finished, tiles);
    PACK((pack_reconfig_data_format(cb_finished)));
    uint32_t srca = cb_weight, srcb = cb_act;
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
            add_init(cb_land_fwd, cb_zero, true);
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
    reconfig_data_format(srca, cb_weight, srcb, cb_act);
}

struct FinishInDest {
    bool fwd, bwd;
    uint32_t p_land;
    uint32_t sb_h, sb_w, kb;
    uint32_t tile_off;
    ALWI void add_arrival(uint32_t cb_land, uint32_t old_srca, uint32_t old_srcb, uint32_t n) {
        reconfig_data_format(old_srca, cb_land, old_srcb, cb_zero);
        add_init(cb_land, cb_zero, true);
        for (uint32_t i = 0; i < n; ++i) {
            add_tiles(cb_land, cb_zero, tile_off + i, 0, i);
        }
    }
    ALWI void operator()(uint32_t n) {
        if (!fwd && !bwd) {
            return;
        }
        if (tile_off == 0) {
            MaybeDeviceZoneScope("c_arr_wait");
            if (fwd) {
                cb_wait_front(cb_land_fwd, p_land);
            }
            if (bwd) {
                cb_wait_front(cb_land_bwd, p_land);
            }
        }
        uint32_t srca = cb_weight, srcb = cb_act;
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
        reconfig_data_format(srca, cb_weight, srcb, cb_act);
        ckernel::matmul_block_init(cb_act, cb_weight, false, sb_w, sb_h, kb);
        tile_off += n;
    }
};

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
    namespace ct = mrs::compute_ct;
    constexpr uint32_t kb = get_compile_time_arg_val(ct::KB);
    constexpr uint32_t nkb = get_compile_time_arg_val(ct::NKB);
    constexpr uint32_t nom_m = get_compile_time_arg_val(ct::NOM_M);
    constexpr uint32_t nom_n = get_compile_time_arg_val(ct::NOM_N);
    constexpr uint32_t lines_m = get_compile_time_arg_val(ct::LINES_M);
    constexpr uint32_t lines_n = get_compile_time_arg_val(ct::LINES_N);
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t NI = get_compile_time_arg_val(ct::NI);
    constexpr uint32_t P_fin = get_compile_time_arg_val(ct::P_FIN);
    constexpr uint32_t P_land = get_compile_time_arg_val(ct::P_LAND);
    constexpr uint32_t sb_limit = get_compile_time_arg_val(ct::SB_LIMIT);
    constexpr uint32_t spill_pages = get_compile_time_arg_val(ct::SPILL_PAGES);
    constexpr bool finish_hold = get_compile_time_arg_val(ct::FINISH_HOLD) != 0;
    constexpr uint32_t hold_pages = get_compile_time_arg_val(ct::HOLD_PAGES);
    constexpr bool l1_acc = nkb > 2 && get_compile_time_arg_val(ct::L1_ACC) != 0;
    using PostKBlock = PopActPad<l1_acc>;
    static_assert(sb_limit >= 1 && sb_limit <= ckl::DEST_AUTO_LIMIT, "subblock limit exceeds DEST");
    constexpr uint32_t a_push = nom_m * kb;
    constexpr uint32_t w_push = kb * nom_n;
    constexpr uint32_t pieces_idx = mrs::compute_common::COUNT;
    constexpr uint32_t items_idx = pieces_idx + 2 * C * 2;
    constexpr uint32_t cb_interm = nkb > 1 ? cb_spill : cb_finished;

    const uint32_t packed_coord = get_arg_val<uint32_t>(mrs::compute_rt::PACKED_COORD);
    const uint32_t m_idx = packed_coord & 0xFFu;
    const uint32_t n_idx = (packed_coord >> 8) & 0xFFu;
    const uint32_t half = (packed_coord >> 16) & 0xFFu;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weight, cb_finished);
    CircularBuffer act_buf(cb_act), weight_buf(cb_weight), fin_buf(cb_finished), interm_buf(cb_interm);
    cb_wait_front(cb_zero, 1);
    CircularBuffer hold_buf(cb_hold), held_interm(nkb > 1 ? cb_spill : cb_hold);
    uint32_t hold_wr = 0;
    uint32_t spill_wr = 0;

    for (uint32_t i = 0; i < NI; ++i) {
        MaybeDeviceZoneScope("c_item");
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t rot_m = mrs::item::rot_m(word);
        const uint32_t rot_n = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t core_m = mrs::line_extent(dims & 0xFFFFu, lines_m, m_idx, rot_m);
        const uint32_t core_n = mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
        const bool fwd = (word & mrs::item::ARR_FWD) != 0;
        const bool bwd = (word & mrs::item::ARR_BWD) != 0;
        const uint32_t tiles = core_m * core_n;

        if (tiles > 0) {
            if constexpr (nkb > 1) {
                const uint32_t pad = (spill_pages - spill_wr) % spill_pages;
                if (pad > 0) {
                    cb_reserve_back(cb_spill, pad);
                    cb_push_back(cb_spill, pad);
                    cb_wait_front(cb_spill, pad);
                    cb_pop_front(cb_spill, pad);
                }
                spill_wr = ((l1_acc ? 1 : nkb - 1) * tiles) % spill_pages;
            }
            const mrs::Subblock sb = mrs::choose_subblock(core_m, core_n, sb_limit);
            const auto shape = ckl::MatmulBlockShape::of(core_m / sb.h, core_n / sb.w, sb.h, sb.w, kb, nkb);
            if (finish_hold && (fwd || bwd)) {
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
                    nom_n,
                    0,
                    PostKBlock{(nom_m - core_m) * kb, (spill_pages - tiles % spill_pages) % spill_pages});
            }
        } else {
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
        if (tiles < P_fin) {
            cb_reserve_back(cb_finished, P_fin - tiles);
            cb_push_back(cb_finished, P_fin - tiles);
        }
    }
}
