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
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t row_count = get_arg_val<uint32_t>(0);
    const uint32_t split_tc_start = get_arg_val<uint32_t>(1);
    const uint32_t split_tc_count = get_arg_val<uint32_t>(2);
    const uint32_t split_part = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_d_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_xbuf_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_xsig_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_xack_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ss_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ex2_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_inv_id = get_compile_time_arg_val(10);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(11);
    constexpr uint32_t cb_hout_id = get_compile_time_arg_val(12);
    constexpr uint32_t Wt = get_compile_time_arg_val(13);
    constexpr uint32_t blk = get_compile_time_arg_val(14);
    constexpr uint32_t out_bfp8 = get_compile_time_arg_val(15);
    constexpr uint32_t d_bfp8 = get_compile_time_arg_val(16);
    constexpr uint32_t use_split_rem = get_compile_time_arg_val(17);
    constexpr uint32_t cb_ss_send_id = get_compile_time_arg_val(18);
    constexpr uint32_t cb_ss_peer_id = get_compile_time_arg_val(19);

    CircularBuffer cb_x(cb_x_id);
    CircularBuffer cb_d(cb_d_id);
    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);
    CircularBuffer cb_xbuf(cb_xbuf_id);
    CircularBuffer cb_xsig(cb_xsig_id);
    CircularBuffer cb_xack(cb_xack_id);
    CircularBuffer cb_ss(cb_ss_id);
    CircularBuffer cb_ex2(cb_ex2_id);
    CircularBuffer cb_inv(cb_inv_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_hout(cb_hout_id);

    compute_kernel_hw_startup(cb_x_id, cb_d_id, cb_xbuf_id);

    cb_scaler.wait_front(1);
    cb_eps.wait_front(1);
    bool w_ready = false;
    constexpr uint32_t half_wt = (Wt + 1) / 2;

    for (uint32_t r = 0; r < row_count; ++r) {
        // 1. x_new = x + delta -> packed ONCE to cb_xbuf; signal BRISC via cb_xsig to write x_new back in-place!
        cb_xbuf.reserve_back(Wt);
        add_init(cb_x_id, cb_d_id);
        if constexpr (d_bfp8 != 0) {
            if (r > 0) {
                reconfig_data_format_srcb_skip_int8(cb_d_id);
            }
        }
        for (uint32_t tc = 0; tc < Wt; tc += blk) {
            const uint32_t n = (Wt - tc < blk) ? (Wt - tc) : blk;
            cb_x.wait_front(n);
            cb_d.wait_front(n);
            cb_xsig.reserve_back(1);

            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                add_tiles(cb_x_id, cb_d_id, i, i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_xbuf_id);
            }
            tile_regs_release();

            cb_xsig.push_back(1);
            cb_x.pop_front(n);
            cb_d.pop_front(n);
        }
        cb_xbuf.push_back(Wt);
        cb_xbuf.wait_front(Wt);

        // 2. Accumulate sum_{tc=0..Wt-1} x_new[tc]^2 into single FP32 DST[0] -> 1 tile cb_ss
        cb_ss.reserve_back(1);
        mul_init(cb_xbuf_id, cb_xbuf_id);
        if constexpr (d_bfp8 != 0) {
            reconfig_data_format_srcb_skip_int8(cb_xbuf_id);
        }
        tile_regs_acquire();
        for (uint32_t tc = 0; tc < Wt; ++tc) {
            mul_tiles(cb_xbuf_id, cb_xbuf_id, tc, tc, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ss_id);
        tile_regs_release();
        cb_ss.push_back(1);

        // 3. Single-tile row reduction: mean(x_new^2) = sum_cols(cb_ss) * (1/D) -> cb_ex2
        cb_ss.wait_front(1);
        cb_ex2.reserve_back(1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, cb_ex2_id);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ex2_id);
        tile_regs_release();
        reduce_uninit(cb_ss_id);
        cb_ex2.push_back(1);
        cb_ss.pop_front(1);

        // 4. inv_rms = rsqrt(mean(x_new^2) + eps) -> cb_inv
        cb_ex2.wait_front(1);
        cb_inv.reserve_back(1);
        add_init(cb_ex2_id, cb_eps_id);
        tile_regs_acquire();
        add_tiles(cb_ex2_id, cb_eps_id, 0, 0, 0);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv_id);
        tile_regs_release();
        cb_inv.push_back(1);
        cb_ex2.pop_front(1);

        // 5. h_out = (x_new * inv_rms) * weight in 2 pipelined halves
        cb_inv.wait_front(1);
        for (uint32_t h0 = 0; h0 < Wt; h0 += half_wt) {
            const uint32_t h_len = (Wt - h0 < half_wt) ? (Wt - h0) : half_wt;
            cb_tmp.reserve_back(h_len);
            if constexpr (out_bfp8 != 0) {
                if (h0 > 0) {
                    pack_reconfig_data_format(cb_tmp_id);
                }
            }
            mul_bcast_cols_init(cb_xbuf_id, cb_inv_id);
            for (uint32_t off = 0; off < h_len; off += blk) {
                const uint32_t n = (h_len - off < blk) ? (h_len - off) : blk;
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    mul_tiles_bcast_cols(cb_xbuf_id, cb_inv_id, h0 + off + i, 0, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_tmp_id);
                }
                tile_regs_release();
            }
            cb_tmp.push_back(h_len);

            if (!w_ready) {
                cb_w.wait_front(Wt);
                w_ready = true;
            }
            cb_tmp.wait_front(h_len);
            if constexpr (out_bfp8 != 0) {
                pack_reconfig_data_format(cb_hout_id);
            }
            mul_bcast_rows_init(cb_tmp_id, cb_w_id);
            for (uint32_t off = 0; off < h_len; off += blk) {
                const uint32_t n = (h_len - off < blk) ? (h_len - off) : blk;
                cb_hout.reserve_back(n);
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    mul_tiles_bcast_rows(cb_tmp_id, cb_w_id, off + i, h0 + off + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_hout_id);
                }
                tile_regs_release();
                cb_hout.push_back(n);
            }
            cb_tmp.pop_front(h_len);
        }
        if constexpr (out_bfp8 != 0) {
            if (r + 1 < row_count || (use_split_rem != 0 && split_tc_count > 0)) {
                pack_reconfig_data_format(cb_xbuf_id);
            }
        }
        cb_inv.pop_front(1);
        cb_xack.wait_front(1);
        cb_xack.pop_front(1);
        cb_xbuf.pop_front(Wt);
    }

    if constexpr (use_split_rem != 0) {
        if (split_tc_count > 0) {
            CircularBuffer cb_ss_send(cb_ss_send_id);
            CircularBuffer cb_ss_peer(cb_ss_peer_id);

            // Phase 2 Stage 1: x_new = x + delta for [split_tc_start .. +split_tc_count)
            cb_xbuf.reserve_back(split_tc_count);
            add_init(cb_x_id, cb_d_id);
            if constexpr (d_bfp8 != 0) {
                reconfig_data_format_srcb_skip_int8(cb_d_id);
            }
            for (uint32_t tc = 0; tc < split_tc_count; tc += blk) {
                const uint32_t n = (split_tc_count - tc < blk) ? (split_tc_count - tc) : blk;
                cb_x.wait_front(n);
                cb_d.wait_front(n);
                cb_xsig.reserve_back(1);

                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    add_tiles(cb_x_id, cb_d_id, i, i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_xbuf_id);
                }
                tile_regs_release();

                cb_xsig.push_back(1);
                cb_x.pop_front(n);
                cb_d.pop_front(n);
            }
            cb_xbuf.push_back(split_tc_count);
            cb_xbuf.wait_front(split_tc_count);

            // Phase 2 Stage 2: partial sum of squares -> cb_ss + cb_ss_send (exchanged across 3 peers by NCRISC)
            cb_ss.reserve_back(1);
            cb_ss_send.reserve_back(1);
            mul_init(cb_xbuf_id, cb_xbuf_id);
            if constexpr (d_bfp8 != 0) {
                reconfig_data_format_srcb_skip_int8(cb_xbuf_id);
            }
            tile_regs_acquire();
            for (uint32_t tc = 0; tc < split_tc_count; ++tc) {
                mul_tiles(cb_xbuf_id, cb_xbuf_id, tc, tc, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ss_id);
            pack_tile(0, cb_ss_send_id);
            tile_regs_release();
            cb_ss.push_back(1);
            cb_ss_send.push_back(1);

            // Phase 2 Stage 2.5: bit-identical (S0 + S1) + S2 combine across all 3 triplet cores
            cb_ss.wait_front(1);
            cb_ss_peer.wait_front(2);
            cb_tmp.reserve_back(1);
            add_init(cb_ss_id, cb_ss_peer_id);
            tile_regs_acquire();
            if (split_part == 0) {
                add_tiles(cb_ss_id, cb_ss_peer_id, 0, 0, 0);
            } else if (split_part == 1) {
                add_tiles(cb_ss_peer_id, cb_ss_id, 0, 0, 0);
            } else {
                add_tiles(cb_ss_peer_id, cb_ss_peer_id, 0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_tmp_id);
            tile_regs_release();
            cb_tmp.push_back(1);
            cb_tmp.wait_front(1);

            cb_ss.reserve_back(1);
            tile_regs_acquire();
            if (split_part == 2) {
                add_tiles(cb_tmp_id, cb_ss_id, 0, 0, 0);
            } else {
                add_tiles(cb_tmp_id, cb_ss_peer_id, 0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ss_id);
            tile_regs_release();
            cb_ss.pop_front(1);
            cb_ss.push_back(1);
            cb_tmp.pop_front(1);
            cb_ss_peer.pop_front(2);

            // Phase 2 Stage 3: row reduction mean(x_new^2) = sum_cols(cb_ss) * (1/D) -> cb_ex2
            cb_ss.wait_front(1);
            cb_ex2.reserve_back(1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, cb_ex2_id);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ex2_id);
            tile_regs_release();
            reduce_uninit(cb_ss_id);
            cb_ex2.push_back(1);
            cb_ss.pop_front(1);

            // Phase 2 Stage 4: inv_rms = rsqrt(mean(x_new^2) + eps) -> cb_inv
            cb_ex2.wait_front(1);
            cb_inv.reserve_back(1);
            add_init(cb_ex2_id, cb_eps_id);
            tile_regs_acquire();
            add_tiles(cb_ex2_id, cb_eps_id, 0, 0, 0);
            rsqrt_tile_init<false>();
            rsqrt_tile<false>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inv_id);
            tile_regs_release();
            cb_inv.push_back(1);
            cb_ex2.pop_front(1);

            // Phase 2 Stage 5: h_out = (x_new * inv_rms) * weight[split_tc_start..] (single pass, split_tc_count <= half_wt)
            cb_inv.wait_front(1);
            cb_tmp.reserve_back(split_tc_count);
            mul_bcast_cols_init(cb_xbuf_id, cb_inv_id);
            for (uint32_t off = 0; off < split_tc_count; off += blk) {
                const uint32_t n = (split_tc_count - off < blk) ? (split_tc_count - off) : blk;
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    mul_tiles_bcast_cols(cb_xbuf_id, cb_inv_id, off + i, 0, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_tmp_id);
                }
                tile_regs_release();
            }
            cb_tmp.push_back(split_tc_count);

            if (!w_ready) {
                cb_w.wait_front(Wt);
                w_ready = true;
            }
            cb_tmp.wait_front(split_tc_count);
            if constexpr (out_bfp8 != 0) {
                pack_reconfig_data_format(cb_hout_id);
            }
            mul_bcast_rows_init(cb_tmp_id, cb_w_id);
            for (uint32_t off = 0; off < split_tc_count; off += blk) {
                const uint32_t n = (split_tc_count - off < blk) ? (split_tc_count - off) : blk;
                cb_hout.reserve_back(n);
                tile_regs_acquire();
                for (uint32_t i = 0; i < n; ++i) {
                    mul_tiles_bcast_rows(cb_tmp_id, cb_w_id, off + i, split_tc_start + off + i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) {
                    pack_tile(i, cb_hout_id);
                }
                tile_regs_release();
                cb_hout.push_back(n);
            }
            cb_tmp.pop_front(split_tc_count);

            cb_inv.pop_front(1);
            cb_xack.wait_front(1);
            cb_xack.pop_front(1);
            cb_xbuf.pop_front(split_tc_count);
        }
    }

    if (w_ready) {
        cb_w.pop_front(Wt);
    }
    cb_scaler.pop_front(1);
    cb_eps.pop_front(1);
}
