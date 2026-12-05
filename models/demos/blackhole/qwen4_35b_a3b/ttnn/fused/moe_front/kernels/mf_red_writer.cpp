// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front reducer of output tile n (0..7 router logits, 8..11 gate, 12..15 up, 16 scalar gate), data-movement kernel
// on NOC 0.  The summed bf16 tile (page = tile + 16 B flag tail) is
//   router n < 8 (do_topk): sent as one page to slot n of the router-gather core's landing CB, which multicasts the 8
//   tiles to
//        the worker rectangle in one go (the 32 token workers pick their row out of the 8 landed tiles)
//   gate / up / scalar gate (do_shared): sent as one page to slot n - 8 of the gather core's landing CB
//   do_dbg: also written as page n of the debug tensor (stage-1 check of the matmul + reduction alone).
// Named compile-time args: cb_rs, cb_gin, cb_rgin, rs_page, do_dbg, do_topk, do_shared.
// Compile-time args: TensorAccessorArgs(dbg).
// Runtime args: 0 n, 1 dbg addr, 2 gather noc x, 3 gather noc y, 4 router-gather noc x, 5 router-gather noc y.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(1);
    const uint32_t gx = get_arg_val<uint32_t>(2);
    const uint32_t gy = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_rs = get_named_compile_time_arg_val("cb_rs");
    constexpr uint32_t cb_gin = get_named_compile_time_arg_val("cb_gin");
    constexpr uint32_t cb_rgin = get_named_compile_time_arg_val("cb_rgin");
    constexpr uint32_t rs_page = get_named_compile_time_arg_val("rs_page");
    constexpr bool do_dbg = get_named_compile_time_arg_val("do_dbg") != 0;
    constexpr bool do_topk = get_named_compile_time_arg_val("do_topk") != 0;
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr uint32_t router_tiles = 8;
    constexpr auto dbg_args = TensorAccessorArgs<0>();

    const Noc noc;
    DataflowBuffer rs(cb_rs);
    DataflowBuffer gin(cb_gin);
    DataflowBuffer rgin(cb_rgin);
    {
        DeviceZoneScopedN("dw_wait");
        rs.wait_front(1);
    }
    DeviceZoneScopedN("dw_send");
    invalidate_l1_cache();  // the tile was packed by the compute kernel (not through this RISC's cache)
    const uint32_t tile = rs.get_read_ptr();
    if constexpr (do_dbg) {
        const auto dbg = TensorAccessor(dbg_args, dbg_addr);
        noc.async_write(rs, dbg, 2048, {.offset_bytes = 0}, {.page_id = n});
    }
    if (n < router_tiles) {
        if constexpr (do_topk) {
            *mf_flag_word(tile, rs_page) = 1;
            mf_send(
                noc,
                tile,
                rs_page,
                get_arg_val<uint32_t>(4),
                get_arg_val<uint32_t>(5),
                rgin.get_write_ptr() + n * rs_page);
        }
    } else if constexpr (do_shared) {
        *mf_flag_word(tile, rs_page) = 1;
        mf_send(noc, tile, rs_page, gx, gy, gin.get_write_ptr() + (n - router_tiles) * rs_page);
    }
    noc.async_write_barrier();
    rs.pop_front(1);
}
