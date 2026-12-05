// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front, worker c, compute kernel.
//   1  the worker's partial tiles: for each of its nw output tiles j, sum over its 4 K tiles of x_k @ W[k][j] (one
//      matmul_block per (j, k), accumulated in the 32-bit dest), packed to the partial pages (nw = 4 or 5; 0 = this
//      worker has no partial, e.g. a shared-expert worker of a router-only variant)
//   0  do_xrm: untilize the 4 x tiles into cb_xu (32 rows x 256 B; the dm kernel writes them to the RM activation)
//   2  do_shared: block tile c = (sum_k mid_k @ Wd_k[c]) * sigmoid-gate (column broadcast): the down product of the 4
//      mid tiles (accumulated in dest), rounded to bf16 as the stock chain does, then multiplied by the gate column.
// Named compile-time args: cb_x, cb_xu, cb_wr, cb_ws, cb_wdn, cb_q, cb_mid, cb_dn, cb_out, wdn_tiles, do_shared,
// do_xrm.  Runtime args: 0 nw (the number of partial tiles of this worker, 0 = none), 1 use_ws (the first-matmul
// weights are in cb_ws, else in cb_wr), 2 rot (the output tile done first, kg mod nw): one kernel binary for all
// workers (role = runtime args), so the program has the fewest core ranges to launch.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    constexpr uint32_t c_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t c_wr = get_named_compile_time_arg_val("cb_wr");
    constexpr uint32_t c_ws = get_named_compile_time_arg_val("cb_ws");
    constexpr uint32_t c_wdn = get_named_compile_time_arg_val("cb_wdn");
    constexpr uint32_t c_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t c_mid = get_named_compile_time_arg_val("cb_mid");
    constexpr uint32_t c_dn = get_named_compile_time_arg_val("cb_dn");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("cb_out");
    const uint32_t nw = get_arg_val<uint32_t>(0);
    const uint32_t c_w = get_arg_val<uint32_t>(1) ? c_ws : c_wr;
    const uint32_t rot = get_arg_val<uint32_t>(2);  // the output tile computed (and sent) first: kg mod nw
    constexpr uint32_t wdn_tiles = get_named_compile_time_arg_val("wdn_tiles");
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr bool do_xrm = get_named_compile_time_arg_val("do_xrm") != 0;
    constexpr uint32_t c_xu = get_named_compile_time_arg_val("cb_xu");
    constexpr uint32_t kt = 4;         // K tiles of x per worker
    constexpr uint32_t mid_tiles = 4;  // mid 0..3; page 4 of the mid CB is the sigmoid gate

    compute_kernel_hw_startup(c_x, c_wr, c_q);
    DataflowBuffer x(c_x);
    DataflowBuffer w(c_w);
    DataflowBuffer wdn(c_wdn);
    DataflowBuffer q(c_q);
    DataflowBuffer mid(c_mid);
    DataflowBuffer dn(c_dn);
    DataflowBuffer out(c_out);
    DataflowBuffer xu(c_xu);

    if (nw > 0 || do_xrm) {
        {
            DeviceZoneScopedN("wc_waitx");
            x.wait_front(kt);
        }
        if constexpr (do_xrm) {
            DeviceZoneScopedN("wc_untilize");
            xu.reserve_back(kt);
            pack_untilize_init<kt, kt>(c_x, c_xu);
            pack_untilize_block<kt, kt>(c_x, 1, c_xu);
            pack_untilize_uninit(c_q);
            xu.push_back(kt);
        }
    }
    if (nw > 0) {
        DeviceZoneScopedN("wc_partial");
        reconfig_data_format(c_w, c_x);
        pack_reconfig_data_format(c_q);
        matmul_block_init(c_x, c_w, 0, 1, 1, 1);
        q.reserve_back(nw);
        uint32_t j = rot;
        for (uint32_t i = 0; i < nw; ++i, j = (j + 1 == nw) ? 0 : j + 1) {
            w.wait_front((i + 1) * kt);  // the weight tiles of the i-th streamed output tile j (pushed as they land)
            tile_regs_acquire();
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_block(c_x, c_w, k, j * kt + k, 0, 0, 1, 1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_q);
            tile_regs_release();
            q.push_back(1);  // the dm kernel sends the partial page i as soon as it is packed
        }
        w.pop_front(nw * kt);
    }
    if (nw > 0 || do_xrm) {
        x.pop_front(kt);
    }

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
