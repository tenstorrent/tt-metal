// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_q_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_qnw_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_knw_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmat_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_ss_id = get_compile_time_arg_val(10);
    constexpr uint32_t cb_ex2_id = get_compile_time_arg_val(11);
    constexpr uint32_t cb_inv_id = get_compile_time_arg_val(12);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(13);
    constexpr uint32_t cb_norm_id = get_compile_time_arg_val(14);
    constexpr uint32_t cb_rot_id = get_compile_time_arg_val(15);
    constexpr uint32_t cb_q_out_id = get_compile_time_arg_val(16);
    constexpr uint32_t cb_k_out_id = get_compile_time_arg_val(17);
    constexpr uint32_t cb_v_out_id = get_compile_time_arg_val(18);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(19);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(20);
    constexpr uint32_t max_chunk = get_compile_time_arg_val(21);
    constexpr uint32_t out_bfp8 = get_compile_time_arg_val(22);
    constexpr uint32_t v_passthrough = get_compile_time_arg_val(23);
    constexpr uint32_t in_bfp8 = get_compile_time_arg_val(24);
    constexpr uint32_t BH = get_compile_time_arg_val(25);
    constexpr uint32_t cs_cb_tiles = get_compile_time_arg_val(26);

    CircularBuffer cb_q(cb_q_id);
    CircularBuffer cb_k(cb_k_id);
    CircularBuffer cb_v(cb_v_id);
    CircularBuffer cb_qnw(cb_qnw_id);
    CircularBuffer cb_knw(cb_knw_id);
    CircularBuffer cb_cos(cb_cos_id);
    CircularBuffer cb_sin(cb_sin_id);
    CircularBuffer cb_tmat(cb_tmat_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);
    CircularBuffer cb_ss(cb_ss_id);
    CircularBuffer cb_ex2(cb_ex2_id);
    CircularBuffer cb_inv(cb_inv_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_norm(cb_norm_id);
    CircularBuffer cb_rot(cb_rot_id);
    CircularBuffer cb_q_out(cb_q_out_id);
    CircularBuffer cb_k_out(cb_k_out_id);
    CircularBuffer cb_v_out(cb_v_out_id);

    compute_kernel_hw_startup(cb_q_id, cb_q_id, cb_ss_id);

    const uint32_t tr_first = unit_start / BH;
    cb_scaler.wait_front(1);
    cb_eps.wait_front(1);

    bool weights_ready = false;

    auto process_half = [&](uint32_t cb_in_id, CircularBuffer& cb_in,
                            uint32_t cb_nw_id, uint32_t cb_out_id, CircularBuffer& cb_out,
                            uint32_t c0, uint32_t cn) {
        const uint32_t qk_tiles = cn * D_tiles;
        cb_in.wait_front(qk_tiles);

        // Stage 1: sum x^2 -> cb_ss (cn tiles)
        cb_ss.reserve_back(cn);
        mul_init(cb_in_id, cb_in_id);
        if constexpr (in_bfp8 != 0) {
            reconfig_data_format_skip_int8(cb_in_id, cb_in_id);
        }
        for (uint32_t i = 0; i < cn; i += 4) {
            const uint32_t n = (cn - i < 4) ? (cn - i) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t base = (i + j) * D_tiles;
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    mul_tiles(cb_in_id, cb_in_id, base + d, base + d, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, cb_ss_id, i + j);
            }
            tile_regs_release();
        }
        cb_ss.push_back(cn);

        // Stage 2: REDUCE_ROW -> cb_ex2
        cb_ss.wait_front(cn);
        cb_ex2.reserve_back(cn);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, cb_ex2_id);
        if constexpr (in_bfp8 != 0) {
            reconfig_data_format_skip_int8(cb_ss_id, cb_scaler_id);
        }
        for (uint32_t i = 0; i < cn; i += 4) {
            const uint32_t n = (cn - i < 4) ? (cn - i) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, i + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, cb_ex2_id, i + j);
            }
            tile_regs_release();
        }
        reduce_uninit(cb_ss_id);
        cb_ex2.push_back(cn);
        cb_ss.pop_front(cn);

        // Stage 3: add(eps) + rsqrt -> cb_inv
        cb_ex2.wait_front(cn);
        cb_inv.reserve_back(cn);
        add_init(cb_ex2_id, cb_eps_id);
        rsqrt_tile_init<false>();
        for (uint32_t i = 0; i < cn; i += 4) {
            const uint32_t n = (cn - i < 4) ? (cn - i) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                add_tiles(cb_ex2_id, cb_eps_id, i + j, 0, j);
                rsqrt_tile<false>(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, cb_inv_id, i + j);
            }
            tile_regs_release();
        }
        cb_inv.push_back(cn);
        cb_ex2.pop_front(cn);

        // Stage 4: in * inv_rms -> cb_tmp (overlaps weights/cos/sin DRAM loads!)
        cb_inv.wait_front(cn);
        cb_tmp.reserve_back(qk_tiles);
        mul_bcast_cols_init(cb_in_id, cb_inv_id);
        if constexpr (in_bfp8 != 0) {
            reconfig_data_format_skip_int8(cb_in_id, cb_inv_id);
        }
        if constexpr (D_tiles == 2) {
            for (uint32_t i = 0; i < cn; i += 2) {
                const uint32_t nu2 = (cn - i >= 2) ? 2 : 1;
                tile_regs_acquire();
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t ui = i + k;
                    mul_tiles_bcast_cols(cb_in_id, cb_inv_id, ui * 2 + 0, ui, k * 2 + 0);
                    mul_tiles_bcast_cols(cb_in_id, cb_inv_id, ui * 2 + 1, ui, k * 2 + 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < nu2 * 2; ++t) {
                    pack_tile<true>(t, cb_tmp_id, i * 2 + t);
                }
                tile_regs_release();
            }
        } else {
            // Flat 4-tile packing across all qk_tiles eliminates 4+1 wasted DST acquires when D_tiles=5 (-33% barriers!)
            uint32_t ui = 0, d = 0;
            for (uint32_t t0 = 0; t0 < qk_tiles; t0 += 4) {
                const uint32_t nd = (qk_tiles - t0 < 4) ? (qk_tiles - t0) : 4;
                tile_regs_acquire();
                for (uint32_t j = 0; j < nd; ++j) {
                    mul_tiles_bcast_cols(cb_in_id, cb_inv_id, t0 + j, ui, j);
                    if (++d == D_tiles) {
                        d = 0;
                        ++ui;
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nd; ++j) {
                    pack_tile<true>(j, cb_tmp_id, t0 + j);
                }
                tile_regs_release();
            }
        }
        cb_tmp.push_back(qk_tiles);
        cb_inv.pop_front(cn);
        cb_in.pop_front(qk_tiles);

        // Stage 5: cb_tmp * nw -> cb_norm (wait weights/cos/sin/tmat once on first pass!)
        if (!weights_ready) {
            cb_qnw.wait_front(D_tiles);
            cb_knw.wait_front(D_tiles);
            cb_tmat.wait_front(1);
            cb_cos.wait_front(cs_cb_tiles);
            cb_sin.wait_front(cs_cb_tiles);
            weights_ready = true;
        }
        cb_tmp.wait_front(qk_tiles);
        cb_norm.reserve_back(qk_tiles);
        mul_bcast_rows_init(cb_tmp_id, cb_nw_id);
        if constexpr (in_bfp8 != 0) {
            reconfig_data_format_skip_int8(cb_tmp_id, cb_nw_id);
        }
        if constexpr (D_tiles == 2) {
            for (uint32_t i = 0; i < cn; i += 2) {
                const uint32_t nu2 = (cn - i >= 2) ? 2 : 1;
                tile_regs_acquire();
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t ui = i + k;
                    mul_tiles_bcast_rows(cb_tmp_id, cb_nw_id, ui * 2 + 0, 0, k * 2 + 0);
                    mul_tiles_bcast_rows(cb_tmp_id, cb_nw_id, ui * 2 + 1, 1, k * 2 + 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < nu2 * 2; ++t) {
                    pack_tile<true>(t, cb_norm_id, i * 2 + t);
                }
                tile_regs_release();
            }
        } else {
            uint32_t d = 0;
            for (uint32_t t0 = 0; t0 < qk_tiles; t0 += 4) {
                const uint32_t nd = (qk_tiles - t0 < 4) ? (qk_tiles - t0) : 4;
                tile_regs_acquire();
                for (uint32_t j = 0; j < nd; ++j) {
                    mul_tiles_bcast_rows(cb_tmp_id, cb_nw_id, t0 + j, d, j);
                    if (++d == D_tiles) {
                        d = 0;
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nd; ++j) {
                    pack_tile<true>(j, cb_norm_id, t0 + j);
                }
                tile_regs_release();
            }
        }
        cb_norm.push_back(qk_tiles);
        cb_tmp.pop_front(qk_tiles);

        // Stage 6: rot = norm @ trans_mat -> cb_rot
        cb_norm.wait_front(qk_tiles);
        cb_rot.reserve_back(qk_tiles);
        matmul_init(cb_norm_id, cb_tmat_id);
        for (uint32_t i = 0; i < qk_tiles; i += 4) {
            const uint32_t n = (qk_tiles - i < 4) ? (qk_tiles - i) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                matmul_tiles(cb_norm_id, cb_tmat_id, i + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile<true>(j, cb_rot_id, i + j);
            }
            tile_regs_release();
        }
        cb_rot.push_back(qk_tiles);

        // Stage 7: norm * cos + rot * sin -> streaming cb_out (BF16 or hardware-packed BFP8_B!)
        cb_rot.wait_front(qk_tiles);
        if constexpr (out_bfp8 != 0) {
            pack_reconfig_data_format(cb_out_id);
        }
        if constexpr (D_tiles == 2) {
            for (uint32_t i = 0; i < cn; i += 2) {
                const uint32_t nu2 = (cn - i >= 2) ? 2 : 1;
                const uint32_t nt = nu2 * 2;
                cb_out.reserve_back(nt);
                tile_regs_acquire();
                mul_init(cb_norm_id, cb_cos_id);
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t ui = i + k;
                    const uint32_t tr_rel = (unit_start + c0 + ui) / BH - tr_first;
                    mul_tiles(cb_norm_id, cb_cos_id, ui * 2 + 0, tr_rel * 2 + 0, k * 2 + 0);
                    mul_tiles(cb_norm_id, cb_cos_id, ui * 2 + 1, tr_rel * 2 + 1, k * 2 + 1);
                }
                mul_init(cb_rot_id, cb_sin_id);
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t ui = i + k;
                    const uint32_t tr_rel = (unit_start + c0 + ui) / BH - tr_first;
                    mul_tiles(cb_rot_id, cb_sin_id, ui * 2 + 0, tr_rel * 2 + 0, k * 2 + 0);
                    mul_tiles(cb_rot_id, cb_sin_id, ui * 2 + 1, tr_rel * 2 + 1, k * 2 + 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t t = 0; t < nt; ++t) {
                    pack_tile(t, cb_out_id);
                }
                tile_regs_release();
                cb_out.push_back(nt);
            }
        } else {
            // Flat 4-tile packing across qk_tiles for Stage 7 too (-33% DST barriers & mul_init calls!)
            uint32_t ui = 0, d = 0;
            for (uint32_t t0 = 0; t0 < qk_tiles; t0 += 4) {
                const uint32_t nd = (qk_tiles - t0 < 4) ? (qk_tiles - t0) : 4;
                uint32_t cs_idx[4];
                for (uint32_t j = 0; j < nd; ++j) {
                    const uint32_t tr_rel = (unit_start + c0 + ui) / BH - tr_first;
                    cs_idx[j] = tr_rel * D_tiles + d;
                    if (++d == D_tiles) {
                        d = 0;
                        ++ui;
                    }
                }
                cb_out.reserve_back(nd);
                tile_regs_acquire();
                mul_init(cb_norm_id, cb_cos_id);
                for (uint32_t j = 0; j < nd; ++j) {
                    mul_tiles(cb_norm_id, cb_cos_id, t0 + j, cs_idx[j], j);
                }
                mul_init(cb_rot_id, cb_sin_id);
                for (uint32_t j = 0; j < nd; ++j) {
                    mul_tiles(cb_rot_id, cb_sin_id, t0 + j, cs_idx[j], j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nd; ++j) {
                    pack_tile(j, cb_out_id);
                }
                tile_regs_release();
                cb_out.push_back(nd);
            }
        }
        if constexpr (out_bfp8 != 0) {
            pack_reconfig_data_format(cb_ss_id);
        }
        cb_rot.pop_front(qk_tiles);
        cb_norm.pop_front(qk_tiles);

        // Align internal CB pointers back to 0 when cn < max_chunk so the next pass (K or next chunk)
        // never wraps across a non-multiple CB boundary during pack_tile<true>/indexed reads.
        if (cn < max_chunk) {
            const uint32_t pad_u = max_chunk - cn;
            const uint32_t pad_t = pad_u * D_tiles;
            auto reset_cb = [](CircularBuffer& cb, uint32_t n) {
                cb.reserve_back(n);
                cb.push_back(n);
                cb.wait_front(n);
                cb.pop_front(n);
            };
            reset_cb(cb_ss, pad_u);
            reset_cb(cb_ex2, pad_u);
            reset_cb(cb_inv, pad_u);
            reset_cb(cb_tmp, pad_t);
            reset_cb(cb_norm, pad_t);
            reset_cb(cb_rot, pad_t);
        }
    };

    for (uint32_t c0 = 0; c0 < unit_count; c0 += max_chunk) {
        const uint32_t cn = (unit_count - c0 < max_chunk) ? (unit_count - c0) : max_chunk;
        process_half(cb_q_id, cb_q, cb_qnw_id, cb_q_out_id, cb_q_out, c0, cn);
        process_half(cb_k_id, cb_k, cb_knw_id, cb_k_out_id, cb_k_out, c0, cn);
        if constexpr (out_bfp8 != 0 && v_passthrough == 0) {
            // Hardware-pack V from BF16 -> BFP8_B in 2-unit bursts overlapped with K_out writes!
            copy_init(cb_v_id);
            pack_reconfig_data_format(cb_v_out_id);
            for (uint32_t i = 0; i < cn; i += 2) {
                const uint32_t nu2 = (cn - i >= 2) ? 2 : 1;
                const uint32_t nt = nu2 * D_tiles;
                cb_v.wait_front(nt);
                cb_v_out.reserve_back(nt);
                for (uint32_t t0 = 0; t0 < nt; t0 += 4) {
                    const uint32_t nd = (nt - t0 < 4) ? (nt - t0) : 4;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < nd; ++j) {
                        copy_tile(cb_v_id, t0 + j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < nd; ++j) {
                        pack_tile(j, cb_v_out_id);
                    }
                    tile_regs_release();
                }
                cb_v_out.push_back(nt);
                cb_v.pop_front(nt);
            }
            pack_reconfig_data_format(cb_ss_id);
        }
    }

    if (weights_ready) {
        cb_qnw.pop_front(D_tiles);
        cb_knw.pop_front(D_tiles);
        cb_tmat.pop_front(1);
        cb_cos.pop_front(cs_cb_tiles);
        cb_sin.pop_front(cs_cb_tiles);
    }
    cb_scaler.pop_front(1);
    cb_eps.pop_front(1);
}
