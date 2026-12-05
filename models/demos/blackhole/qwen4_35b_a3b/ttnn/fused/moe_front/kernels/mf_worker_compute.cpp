// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front, worker c, compute kernel.
//   1  the 17 partial tiles of K tile c: x_c @ W_c[n] (one matmul_block per output tile, the 32-bit dest, 3 groups: the
//   8
//      router tiles, the 4 gate + 4 up tiles, the scalar-gate tile), packed to the partial pages as each group is done
//   2  do_shared: block tile c = (sum_k mid_k @ Wd_k[c]) * sigmoid-gate (column broadcast): the down product of the 4
//   mid
//      tiles (accumulated in dest), rounded to bf16 as the stock chain does, then multiplied by the gate column.
// Named compile-time args: cb_x, cb_wr, cb_ws, cb_wdn, cb_q, cb_mid, cb_dn, cb_out, wr_tiles, ws_tiles, wdn_tiles,
// do_shared. No runtime args.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t c_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t c_wr = get_named_compile_time_arg_val("cb_wr");
    constexpr uint32_t c_ws = get_named_compile_time_arg_val("cb_ws");
    constexpr uint32_t c_wdn = get_named_compile_time_arg_val("cb_wdn");
    constexpr uint32_t c_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t c_mid = get_named_compile_time_arg_val("cb_mid");
    constexpr uint32_t c_dn = get_named_compile_time_arg_val("cb_dn");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t wr_tiles = get_named_compile_time_arg_val("wr_tiles");
    constexpr uint32_t ws_tiles = get_named_compile_time_arg_val("ws_tiles");  // gate 4 + up 4 + scalar gate 1
    constexpr uint32_t wdn_tiles = get_named_compile_time_arg_val("wdn_tiles");
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr uint32_t mid_tiles = 4;  // mid 0..3; page 4 of the mid CB is the sigmoid gate

    compute_kernel_hw_startup(c_x, c_wr, c_q);
    DataflowBuffer x(c_x);
    DataflowBuffer wr(c_wr);
    DataflowBuffer ws(c_ws);
    DataflowBuffer wdn(c_wdn);
    DataflowBuffer q(c_q);
    DataflowBuffer mid(c_mid);
    DataflowBuffer dn(c_dn);
    DataflowBuffer out(c_out);

    {
        DeviceZoneScopedN("wc_waitx");
        x.wait_front(1);
    }
    {
        // group 0: the 8 router tiles
        DeviceZoneScopedN("wc_router");
        wr.wait_front(wr_tiles);
        reconfig_data_format(c_wr, c_x);
        pack_reconfig_data_format(c_q);
        matmul_block_init(c_x, c_wr, 0, 1, 1, 1);
        q.reserve_back(wr_tiles);
        tile_regs_acquire();
        for (uint32_t n = 0; n < wr_tiles; ++n) {
            matmul_block(c_x, c_wr, 0, n, n, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < wr_tiles; ++n) {
            pack_tile(n, c_q);
        }
        tile_regs_release();
        q.push_back(wr_tiles);
        wr.pop_front(wr_tiles);
    }
    if constexpr (do_shared) {
        // groups 1 and 2: gate 0..3 + up 0..3 (8 tiles), then the scalar gate tile
        DeviceZoneScopedN("wc_shared");
        ws.wait_front(ws_tiles);
        reconfig_data_format(c_ws, c_x);
        matmul_block_init(c_x, c_ws, 0, 1, 1, 1);
        q.reserve_back(ws_tiles - 1);
        tile_regs_acquire();
        for (uint32_t n = 0; n < ws_tiles - 1; ++n) {
            matmul_block(c_x, c_ws, 0, n, n, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < ws_tiles - 1; ++n) {
            pack_tile(n, c_q);
        }
        tile_regs_release();
        q.push_back(ws_tiles - 1);
        q.reserve_back(1);
        tile_regs_acquire();
        matmul_block(c_x, c_ws, 0, ws_tiles - 1, 0, 0, 1, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_q);
        tile_regs_release();
        q.push_back(1);
        ws.pop_front(ws_tiles);
    }
    x.pop_front(1);

    if constexpr (do_shared) {
        {
            DeviceZoneScopedN("wc_waitmid");
            mid.wait_front(mid_tiles + 1);
            wdn.wait_front(wdn_tiles);
        }
        DeviceZoneScopedN("wc_down");
        reconfig_data_format(c_wdn, c_mid);
        pack_reconfig_data_format(c_dn);
        matmul_block_init(c_mid, c_wdn, 0, 1, 1, 1);
        dn.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < mid_tiles; ++k) {
            matmul_block(c_mid, c_wdn, k, k, 0, 0, 1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_dn);
        tile_regs_release();
        dn.push_back(1);
        dn.wait_front(1);
        // block = down * gate (column 0 of the gate tile broadcast along each row = one scalar per token)
        reconfig_data_format(c_dn, c_mid);
        pack_reconfig_data_format(c_out);
        mul_bcast_cols_init(c_dn, c_mid);
        out.reserve_back(1);
        tile_regs_acquire();
        mul_tiles_bcast_cols(c_dn, c_mid, 0, mid_tiles, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        out.push_back(1);
        dn.pop_front(1);
        mid.pop_front(mid_tiles + 1);
        wdn.pop_front(wdn_tiles);
    }
}
