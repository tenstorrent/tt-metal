// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail: the single-core topk LLK's local sort with a pass mask (after upstream's
// models/demos/blackhole/qwen38_flash_next/ttnn/fused/router_tail/kernels/topk_lanes.h).
//
// `_bitonic_topk_phases_steps` (ckernel_sfpu_topk.h) sorts the two DST value tiles in four passes (face, col), each
// the complete bitonic network for eight of the tile's 32 token columns on disjoint DST rows. Skipping a pass leaves
// its columns unsorted and every other column bit for bit as the four-pass sort leaves it.
//
// `_bitonic_topk_phases_steps_lanes` is THIS tree's LLK function copied verbatim plus the guard
// `if (pass_mask & (1u << (face * 2 + col)))` around each pass's phase loop (bit p = pass p = face p / 2, col p % 2).
// tt/fused/topk_lanes_gen.py regenerates the copy; tests/test_router_tail.py pins it against the LLK source.

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"

// The compute source is built once per TRISC; the SFPU LLK (and so every name the copy uses) exists on the math
// TRISC only, exactly as compute_kernel_api.h includes ckernel_sfpu_topk.h under TRISC_MATH.
#ifdef TRISC_MATH
namespace ckernel {
namespace sfpu {

// ---- generated from ckernel_sfpu_topk.h: _bitonic_topk_phases_steps with the pass guard ----
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, bool STABLE_SORT = false>
inline void _bitonic_topk_phases_steps_lanes(
    const int idir,
    const int i_end_phase,
    const int i_start_phase,
    const int i_end_step,
    const int i_start_step,
    const std::uint32_t pass_mask) {
    // If more than 1 phase is requested, do all the steps from all phases
    // If 1 phase is requested, use i_start_step/i_end_step parameters

    // init the replay buffer for local sort if uninitialized
    bool init_load = (topk_replay_init >= 0) ? true : false;
    bool init_store = (topk_replay_init >= 0) ? true : false;
    bool init_phase;

    std::uint32_t dst_addr_offset = 0;
    for (int face = 0; face < 2; face++) {
        for (int col = 0; col < 2; col++) {
            if (pass_mask & (1u << (face * 2 + col))) {
                bool dir = idir;
                for (int ph = i_start_phase; ph < (i_end_phase + 1); ph++) {
                    init_phase = true;  // init each new phase of local sort in replay buffer

                    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                    switch (ph) {
                        case 0:
                            for (int d = 0; d < 4; d++) {
                                // Groups of 16 datums being sorted at the same time
                                if (init_load) {
                                    load_replay_buf<Exec>(0, 8, [] { bitonic_topk_load16<is_fp32_dest_acc_en>(4, 8); });
                                    init_load = false;
                                } else {
                                    lltt::replay(0, 8);
                                }
                                constexpr int replay_count = STABLE_SORT ? 6 : 4;
                                if (init_phase) {
                                    load_replay_buf<Exec>(
                                        16, replay_count, [] { bitonic_topk_ph0_st1_to_1<STABLE_SORT>(); });
                                    init_phase = false;
                                } else {
                                    lltt::replay(16, replay_count);
                                }
                                if (init_store) {
                                    load_replay_buf<Exec>(
                                        8, 8, [] { bitonic_topk_store16<is_fp32_dest_acc_en, true>(4, 8); });
                                    init_store = false;
                                } else {
                                    lltt::replay(8, 8);
                                }
                            }
                            break;
                        case 1:
                            // Groups of 16 datums being sorted at the same time
                            for (int d = 0; d < 4; d++) {
                                lltt::replay(0, 8);
                                constexpr int replay_count = STABLE_SORT ? 10 : 6;
                                if (init_phase) {
                                    load_replay_buf<Exec>(
                                        16, replay_count, [] { bitonic_topk_ph1_st2_to_1<STABLE_SORT>(); });
                                    init_phase = false;
                                } else {
                                    lltt::replay(16, replay_count);
                                }
                                lltt::replay(8, 8);
                            }
                            break;
                        case 2:
                            for (int d = 0; d < 4; d++) {
                                lltt::replay(0, 8);
                                constexpr int replay_count = STABLE_SORT ? 14 : 9;
                                if (init_phase) {
                                    load_replay_buf<Exec>(
                                        16, replay_count, [] { bitonic_topk_ph2_st3_to_1<STABLE_SORT>(); });
                                    init_phase = false;
                                } else {
                                    lltt::replay(16, replay_count);
                                }
                                lltt::replay(8, 8);
                            }
                            break;
                        case 3:
                            for (int d = 0; d < 4; d++) {
                                lltt::replay(0, 8);
                                bitonic_topk_ph3_st4_to_1<STABLE_SORT>(dir, init_phase, 16);
                                lltt::replay(8, 8);
                                dir = !dir;
                            }
                            break;
                        default:
                            std::uint32_t num_steps = ph + 1;
                            std::uint32_t start_step = (i_start_phase == i_end_phase) ? i_start_step : num_steps;
                            std::uint32_t end_step = (i_start_phase == i_end_phase) ? i_end_step : 4;
                            std::uint32_t sorted_seq_length = 1 << num_steps;
                            std::uint32_t datums_compared = 0;
                            std::uint32_t total_datums_to_compare = 64;
                            for (std::uint32_t ss = start_step; ss > end_step; ss--) {
                                // Steps N to 5
                                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                                dir = idir;
                                std::uint32_t dist = (ss == 5) ? 16 : 32;
                                std::uint32_t inner_d =
                                    dist >>
                                    3;  // How many loops to sort the sequence of length (2^ss / 16). Each loop sorts 16
                                datums_compared = 0;
                                std::uint32_t dst_offset = 0;
                                while (datums_compared < total_datums_to_compare) {
                                    for (std::uint32_t ii = 0; ii < inner_d; ii++) {
                                        bitonic_topk_load16<is_fp32_dest_acc_en>(
                                            4,
                                            2 * dist);  // load/store with offset of face 1 (in row major face layout)
                                        bitonic_topk_step_N<STABLE_SORT>(dir);
                                        bitonic_topk_store16<is_fp32_dest_acc_en, false>(
                                            4,
                                            2 * dist);  // load/store with offset of face 1 (in row major face layout)
                                        std::uint32_t dst_inc = 8;
                                        dst_offset += dst_inc;
                                        bool dst_cr = false;
                                        if (ii == (inner_d - 1)) {
                                            dst_cr = true;
                                            dst_inc = 4 * dist;
                                            dst_offset = 2 * dist;
                                        } else if (dst_offset == 16) {
                                            dst_cr = true;
                                            dst_inc = 32;
                                        }
                                        bitonic_topk_inc_x8_dest(dst_inc, dst_cr);
                                        datums_compared += 16;
                                    }
                                    dir = (datums_compared == sorted_seq_length) ? !dir : dir;
                                }
                            }
                            // steps 4 to 1
                            dir = idir;
                            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                            datums_compared = 0;
                            while (datums_compared < total_datums_to_compare) {
                                lltt::replay(0, 8);
                                bitonic_topk_ph3_st4_to_1<STABLE_SORT>(dir, init_phase, 16);
                                lltt::replay(8, 8);
                                datums_compared += 16;
                                dir = (datums_compared == sorted_seq_length) ? !dir : dir;
                            }
                    }
                }
            }
            dst_addr_offset += 2;
            set_dst_write_addr(dst_addr_offset);
        }
        dst_addr_offset = 16;
        set_dst_write_addr(dst_addr_offset);
    }
    topk_replay_init = -1;
}

// ---- end of the generated copy ----

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, bool STABLE_SORT = false>
inline void calculate_bitonic_topk_phases_steps_lanes(
    int idir, int i_end_phase, int i_start_phase, int i_end_step, int i_start_step, std::uint32_t pass_mask) {
    _bitonic_topk_phases_steps_lanes<APPROXIMATION_MODE, is_fp32_dest_acc_en, STABLE_SORT>(
        idir, i_end_phase, i_start_phase, i_end_step, i_start_step, pass_mask);
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

// topk_local_sort (compute_kernel_api.h) with the pass mask: bit p sorts pass p's eight token columns. The phase /
// step window (i_start_phase, i_end_step, i_start_step) is the LLK's, defaulted as topk_local_sort defaults it.
template <bool stable_sort = false>
ALWI void topk_local_sort_lanes(
    uint32_t idst,
    int idir,
    int i_end_phase,
    uint32_t pass_mask,
    int i_start_phase = 0,
    int i_end_step = 0,
    int i_start_step = 0) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_bitonic_topk_phases_steps_lanes,
        (true /* APPROXIMATE */, DST_ACCUM_MODE, stable_sort),
        idst,
        VectorMode::RC_custom,
        idir,
        i_end_phase,
        i_start_phase,
        i_end_step,
        i_start_step,
        pass_mask));
}
