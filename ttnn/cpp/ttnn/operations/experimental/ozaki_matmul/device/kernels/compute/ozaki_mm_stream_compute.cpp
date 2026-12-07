// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "../ozaki_sfpu_helpers.hpp"

static inline void split_range(uint32_t total, uint32_t parts, uint32_t idx, uint32_t& start, uint32_t& len) {
    const uint32_t base = total / parts;
    const uint32_t extra = total % parts;
    len = base + (idx < extra ? 1u : 0u);
    start = idx * base + (idx < extra ? idx : extra);
}

void kernel_main() {
    const uint32_t block_start = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Nt = get_compile_time_arg_val(2);
    constexpr uint32_t Mb = get_compile_time_arg_val(3);
    constexpr uint32_t Kb = get_compile_time_arg_val(4);
    constexpr uint32_t Nb = get_compile_time_arg_val(5);
    constexpr uint32_t P = get_compile_time_arg_val(6);
    constexpr uint32_t NA = get_compile_time_arg_val(7);
    constexpr uint32_t NB = get_compile_time_arg_val(8);
    constexpr uint32_t m_blocks = get_compile_time_arg_val(9);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(10);

    static constexpr uint32_t AIDX[32] = {
        get_compile_time_arg_val(11), get_compile_time_arg_val(12), get_compile_time_arg_val(13),
        get_compile_time_arg_val(14), get_compile_time_arg_val(15), get_compile_time_arg_val(16),
        get_compile_time_arg_val(17), get_compile_time_arg_val(18), get_compile_time_arg_val(19),
        get_compile_time_arg_val(20), get_compile_time_arg_val(21), get_compile_time_arg_val(22),
        get_compile_time_arg_val(23), get_compile_time_arg_val(24), get_compile_time_arg_val(25),
        get_compile_time_arg_val(26), get_compile_time_arg_val(27), get_compile_time_arg_val(28),
        get_compile_time_arg_val(29), get_compile_time_arg_val(30), get_compile_time_arg_val(31),
        get_compile_time_arg_val(32), get_compile_time_arg_val(33), get_compile_time_arg_val(34),
        get_compile_time_arg_val(35), get_compile_time_arg_val(36), get_compile_time_arg_val(37),
        get_compile_time_arg_val(38), get_compile_time_arg_val(39), get_compile_time_arg_val(40),
        get_compile_time_arg_val(41), get_compile_time_arg_val(42),
    };
    static constexpr uint32_t WIDX[32] = {
        get_compile_time_arg_val(43), get_compile_time_arg_val(44), get_compile_time_arg_val(45),
        get_compile_time_arg_val(46), get_compile_time_arg_val(47), get_compile_time_arg_val(48),
        get_compile_time_arg_val(49), get_compile_time_arg_val(50), get_compile_time_arg_val(51),
        get_compile_time_arg_val(52), get_compile_time_arg_val(53), get_compile_time_arg_val(54),
        get_compile_time_arg_val(55), get_compile_time_arg_val(56), get_compile_time_arg_val(57),
        get_compile_time_arg_val(58), get_compile_time_arg_val(59), get_compile_time_arg_val(60),
        get_compile_time_arg_val(61), get_compile_time_arg_val(62), get_compile_time_arg_val(63),
        get_compile_time_arg_val(64), get_compile_time_arg_val(65), get_compile_time_arg_val(66),
        get_compile_time_arg_val(67), get_compile_time_arg_val(68), get_compile_time_arg_val(69),
        get_compile_time_arg_val(70), get_compile_time_arg_val(71), get_compile_time_arg_val(72),
        get_compile_time_arg_val(73), get_compile_time_arg_val(74),
    };

    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_w = 1;
    constexpr uint32_t cb_s = 2;
    constexpr uint32_t cb_b_raw = 3;
    constexpr uint32_t cb_b_bcast = 4;
    constexpr uint32_t cb_re = 10;
    constexpr uint32_t cb_q = 12;
    constexpr uint32_t cb_acc = 14;
    constexpr uint32_t cb_o = 16;

    constexpr uint32_t W_SLOT = NB * Kb * Nb;
    constexpr uint32_t S_SLOT = NA * Kb;

#if HAS_BIAS && BIAS_IS_1ROW
    constexpr uint32_t cb_b = cb_b_bcast;
#else
    constexpr uint32_t cb_b = cb_b_raw;
#endif

#if DIRECT_L1_ACC
    constexpr uint32_t cb_k_dst = cb_o;
#else
    constexpr uint32_t cb_k_dst = cb_acc;
#endif

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s, cb_w, cb_o);
    MATH((TTI_SFPCONFIG(0, 0xF, 1)));

    const uint32_t mn_blocks = m_blocks * n_blocks;
    for (uint32_t bi = block_start; bi < block_start + num_blocks; ++bi) {
        const uint32_t batch = bi / mn_blocks;
        const uint32_t rem = bi - batch * mn_blocks;
        const uint32_t mb_idx = rem / n_blocks;
        const uint32_t nb_idx = rem - mb_idx * n_blocks;

        uint32_t m0 = 0, mb = 0;
        uint32_t n0 = 0, nb = 0;
        split_range(Mt, m_blocks, mb_idx, m0, mb);
        split_range(Nt, n_blocks, nb_idx, n0, nb);

#if HAS_BIAS
        cb_wait_front(cb_b_raw, Nb);
#if BIAS_IS_1ROW
        cb_reserve_back(cb_b_bcast, Nb);
        for (uint32_t nc0 = 0; nc0 < nb; nc0 += 4) {
            const uint32_t nc = (nb - nc0) < 4 ? (nb - nc0) : 4;
            tile_regs_acquire();
            reconfig_data_format_srca(cb_b_raw);
            unary_bcast_init<BroadcastType::ROW>(cb_b_raw);
            for (uint32_t n = 0; n < nc; ++n) {
                unary_bcast<BroadcastType::ROW>(cb_b_raw, nc0 + n, n);
            }
            unary_bcast_uninit<BroadcastType::ROW>(cb_b_raw);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_b_bcast);
            for (uint32_t n = 0; n < nc; ++n) {
                pack_tile<true>(n, cb_b_bcast, nc0 + n);
            }
            tile_regs_release();
        }
        cb_push_back(cb_b_bcast, Nb);
        cb_pop_front(cb_b_raw, Nb);
        cb_wait_front(cb_b_bcast, Nb);
#endif
#endif

#if NEED_ACC
        // Reserve single-slot hardware L1-acc target (cb_o if !HAS_EPILOGUE, else cb_acc) once for all K-blocks.
        cb_reserve_back(cb_k_dst, Mb * Nb);

        for (uint32_t k0 = 0; k0 < Kt; k0 += Kb) {
            const uint32_t kb = (Kt - k0) < Kb ? (Kt - k0) : Kb;
            const bool is_first = (k0 == 0);

            cb_wait_front(cb_w, W_SLOT);

            for (uint32_t m = 0; m < mb; ++m) {
                // ---- Slice A row-segment (kb tiles) into cb_s via bfp8_b packer with KEEPR ----
                cb_wait_front(cb_a, Kb);
                cb_reserve_back(cb_s, S_SLOT);
                constexpr uint32_t GB = 4;
                for (uint32_t ks0 = 0; ks0 < kb; ks0 += GB) {
                    const uint32_t g = (kb - ks0) < GB ? (kb - ks0) : GB;
                    for (uint32_t k = 0; k < NA; ++k) {
                        if (k > 0) {
                            cb_wait_front(cb_q, GB);
                        }
                        tile_regs_acquire();
                        if (k == 0) {
                            reconfig_data_format_srca(cb_a);
                            copy_init(cb_a);
                            for (uint32_t t = 0; t < g; ++t) {
                                copy_tile(cb_a, ks0 + t, t);
                            }
                        } else {
                            reconfig_data_format_srca(cb_q);
                            copy_init(cb_q);
                            for (uint32_t t = 0; t < g; ++t) {
                                copy_tile(cb_q, t, 4 + t);
                            }
                            if (k == 1) {
                                OZ_CFG_SUB();
                            }
                            for (uint32_t t = 0; t < g; ++t) {
                                OZ_BINOP_D(t, 4, false);
                            }
                        }
                        tile_regs_commit();
                        if (k > 0) {
                            cb_pop_front(cb_q, GB);
                        }
                        if (k + 1 < NA) {
                            cb_reserve_back(cb_q, GB);
                        }
                        tile_regs_wait();
                        pack_reconfig_data_format(cb_s);
                        for (uint32_t t = 0; t < g; ++t) {
                            pack_tile<true>(t, cb_s, k * kb + ks0 + t);
                        }
                        if (k + 1 < NA) {
                            for (uint32_t t = 0; t < g; ++t) {
                                pack_tile<true>(t, cb_q, t);
                            }
                            PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                            cb_push_back(cb_q, GB);
                        } else {
                            tile_regs_release();
                        }
                    }
                }
                cb_push_back(cb_s, S_SLOT);
                cb_pop_front(cb_a, Kb);

                // ---- Pair matmuls across all nb <= 8 columns in full DEST + hardware FP32 L1-acc ----
                cb_wait_front(cb_s, S_SLOT);
                tile_regs_acquire();
                reconfig_data_format<SrcOrder::Reverse>(cb_s, cb_w);
                matmul_block_init<true>(cb_s, cb_w, 0, nb, 1, kb);
                for (uint32_t p = 0; p < P; ++p) {
                    const uint32_t w0 = (WIDX[p] * kb) * nb;
                    matmul_block_k<true>(cb_s, cb_w, AIDX[p] * kb, w0, 0, false, nb, 1, kb, kb, nb);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_k_dst);
                if (!is_first) {
                    pack_reconfig_l1_acc(1);
                }
                for (uint32_t n = 0; n < nb; ++n) {
                    pack_tile<true>(n, cb_k_dst, m * nb + n);
                }
                if (!is_first) {
                    pack_reconfig_l1_acc(0);
                }
                tile_regs_release();
                cb_pop_front(cb_s, S_SLOT);
            }

            cb_pop_front(cb_w, W_SLOT);
        }

        cb_push_back(cb_k_dst, Mb * Nb);

#if !DIRECT_L1_ACC
        // Epilogue pass over accumulated (mb x nb) tiles in cb_acc -> cb_o.
        cb_wait_front(cb_acc, Mb * Nb);
        for (uint32_t m = 0; m < mb; ++m) {
#if HAS_RESID
            cb_wait_front(cb_re, Nb);
#endif
            cb_reserve_back(cb_o, Nb);
            for (uint32_t nc0 = 0; nc0 < nb; nc0 += 4) {
                const uint32_t nc = (nb - nc0) < 4 ? (nb - nc0) : 4;
                tile_regs_acquire();
                reconfig_data_format_srca(cb_acc);
                copy_init(cb_acc);
                for (uint32_t n = 0; n < nc; ++n) {
                    copy_tile(cb_acc, m * nb + nc0 + n, n);
                }
#if HAS_BIAS
                reconfig_data_format_srca(cb_b);
                copy_init(cb_b);
                for (uint32_t n = 0; n < nc; ++n) {
                    copy_tile(cb_b, nc0 + n, 4 + n);
                }
                OZ_CFG_ADD();
                for (uint32_t n = 0; n < nc; ++n) {
                    OZ_BINOP_D(n, 4, false);
                }
#endif
#if HAS_GELU
                for (uint32_t n = 0; n < nc; ++n) {
                    OZ_GELU3_TILE(n);
                }
#endif
#if HAS_RESID
                reconfig_data_format_srca(cb_re);
                copy_init(cb_re);
                for (uint32_t n = 0; n < nc; ++n) {
                    copy_tile(cb_re, nc0 + n, 4 + n);
                }
#if !HAS_BIAS || HAS_GELU
                OZ_CFG_ADD();
#endif
                for (uint32_t n = 0; n < nc; ++n) {
                    OZ_BINOP_D(n, 4, false);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_o);
                for (uint32_t n = 0; n < nc; ++n) {
                    pack_tile<true>(n, cb_o, nc0 + n);
                }
                tile_regs_release();
            }
            cb_push_back(cb_o, Nb);
#if HAS_RESID
            cb_pop_front(cb_re, Nb);
#endif
        }
        cb_pop_front(cb_acc, Mb * Nb);
#endif

#else
        // Single K-block (Kt <= Kb): no L1 accumulation needed, inline epilogue straight to cb_o.
        cb_wait_front(cb_w, W_SLOT);
        for (uint32_t m = 0; m < mb; ++m) {
            cb_wait_front(cb_a, Kb);
            cb_reserve_back(cb_s, S_SLOT);
            constexpr uint32_t GB = 4;
            for (uint32_t ks0 = 0; ks0 < Kt; ks0 += GB) {
                const uint32_t g = (Kt - ks0) < GB ? (Kt - ks0) : GB;
                for (uint32_t k = 0; k < NA; ++k) {
                    if (k > 0) {
                        cb_wait_front(cb_q, GB);
                    }
                    tile_regs_acquire();
                    if (k == 0) {
                        reconfig_data_format_srca(cb_a);
                        copy_init(cb_a);
                        for (uint32_t t = 0; t < g; ++t) {
                            copy_tile(cb_a, ks0 + t, t);
                        }
                    } else {
                        reconfig_data_format_srca(cb_q);
                        copy_init(cb_q);
                        for (uint32_t t = 0; t < g; ++t) {
                            copy_tile(cb_q, t, 4 + t);
                        }
                        if (k == 1) {
                            OZ_CFG_SUB();
                        }
                        for (uint32_t t = 0; t < g; ++t) {
                            OZ_BINOP_D(t, 4, false);
                        }
                    }
                    tile_regs_commit();
                    if (k > 0) {
                        cb_pop_front(cb_q, GB);
                    }
                    if (k + 1 < NA) {
                        cb_reserve_back(cb_q, GB);
                    }
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_s);
                    for (uint32_t t = 0; t < g; ++t) {
                        pack_tile<true>(t, cb_s, k * Kt + ks0 + t);
                    }
                    if (k + 1 < NA) {
                        for (uint32_t t = 0; t < g; ++t) {
                            pack_tile<true>(t, cb_q, t);
                        }
                        PACK((_llk_pack_dest_section_done_<DstSync::SyncFull, true, false>()));
                        cb_push_back(cb_q, GB);
                    } else {
                        tile_regs_release();
                    }
                }
            }
            cb_push_back(cb_s, S_SLOT);
            cb_pop_front(cb_a, Kb);

            cb_wait_front(cb_s, S_SLOT);
#if HAS_RESID
            cb_wait_front(cb_re, Nb);
#endif
            cb_reserve_back(cb_o, Nb);
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_s, cb_w);
            matmul_block_init<true>(cb_s, cb_w, 0, nb, 1, Kt);
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t w0 = (WIDX[p] * Kt) * nb;
                matmul_block_k<true>(cb_s, cb_w, AIDX[p] * Kt, w0, 0, false, nb, 1, Kt, Kt, nb);
            }
#if HAS_BIAS
            reconfig_data_format_srca(cb_b);
            copy_init(cb_b);
            for (uint32_t n = 0; n < nb; ++n) {
                copy_tile(cb_b, n, 4 + n);
            }
            OZ_CFG_ADD();
            for (uint32_t n = 0; n < nb; ++n) {
                OZ_BINOP_D(n, 4, false);
            }
#endif
#if HAS_GELU
            for (uint32_t n = 0; n < nb; ++n) {
                OZ_GELU3_TILE(n);
            }
#endif
#if HAS_RESID
            reconfig_data_format_srca(cb_re);
            copy_init(cb_re);
            for (uint32_t n = 0; n < nb; ++n) {
                copy_tile(cb_re, n, 4 + n);
            }
#if !HAS_BIAS || HAS_GELU
            OZ_CFG_ADD();
#endif
            for (uint32_t n = 0; n < nb; ++n) {
                OZ_BINOP_D(n, 4, false);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_o);
            for (uint32_t n = 0; n < nb; ++n) {
                pack_tile<true>(n, cb_o, n);
            }
            tile_regs_release();
            cb_push_back(cb_o, Nb);
#if HAS_RESID
            cb_pop_front(cb_re, Nb);
#endif
            cb_pop_front(cb_s, S_SLOT);
        }
        cb_pop_front(cb_w, W_SLOT);
#endif

#if HAS_BIAS
        cb_pop_front(cb_b, Nb);
#endif
    }
}
