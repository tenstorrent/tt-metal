// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front reducer of output tile n (0..7 router logits, 8..11 gate, 12..15 up, 16 scalar gate), data-movement kernel
// on NOC 0.  The summed bf16 tile is
//   router n < 8 (do_topk): scattered row by row to the 32 token workers: row t (32 logits = experts 32 n .. 32 n + 31)
//   is an
//        80 B page (64 B + flag tail) into slot n of token worker t's landing CB
//   gate / up / scalar gate (do_shared): sent as one page (tile + flag tail) to slot n - 8 of the gather core's landing
//   CB do_dbg: also written as page n of the debug tensor (stage-1 check of the matmul + reduction alone).
// Named compile-time args: cb_rs, cb_rows, cb_gin, cb_lg, rs_page, lg_page, do_dbg, do_topk, do_shared.
// Compile-time args: TensorAccessorArgs(dbg).
// Runtime args: 0 n, 1 dbg addr, 2 gather noc x, 3 gather noc y, 4.. (noc x, noc y) of the 32 token workers.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t dbg_addr = get_arg_val<uint32_t>(1);
    const uint32_t gx = get_arg_val<uint32_t>(2);
    const uint32_t gy = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_rs = get_named_compile_time_arg_val("cb_rs");
    constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
    constexpr uint32_t cb_gin = get_named_compile_time_arg_val("cb_gin");
    constexpr uint32_t cb_lg = get_named_compile_time_arg_val("cb_lg");
    constexpr uint32_t rs_page = get_named_compile_time_arg_val("rs_page");
    constexpr uint32_t lg_page = get_named_compile_time_arg_val("lg_page");
    constexpr bool do_dbg = get_named_compile_time_arg_val("do_dbg") != 0;
    constexpr bool do_topk = get_named_compile_time_arg_val("do_topk") != 0;
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr uint32_t tokens = 32;
    constexpr uint32_t router_tiles = 8;
    constexpr auto dbg_args = TensorAccessorArgs<0>();

    const Noc noc;
    DataflowBuffer rs(cb_rs);
    DataflowBuffer rows(cb_rows);
    DataflowBuffer gin(cb_gin);
    DataflowBuffer lg(cb_lg);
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
            volatile uint32_t* stage = reinterpret_cast<volatile uint32_t*>(rows.get_write_ptr());
            const volatile uint32_t* t = reinterpret_cast<const volatile uint32_t*>(tile);
            for (uint32_t r = 0; r < tokens; ++r) {
                mf_tile_row_to_words(t, r, stage + r * (lg_page / 4));
                stage[r * (lg_page / 4) + 16] = 1;  // flag word of the 16 B tail
            }
            const uint32_t src = rows.get_write_ptr();
            const uint32_t dst = lg.get_write_ptr() + n * lg_page;
            for (uint32_t r = 0; r < tokens; ++r) {
                mf_send(
                    noc,
                    src + r * lg_page,
                    lg_page,
                    get_arg_val<uint32_t>(4 + 2 * r),
                    get_arg_val<uint32_t>(5 + 2 * r),
                    dst);
            }
        }
    } else if constexpr (do_shared) {
        *mf_flag_word(tile, rs_page) = 1;
        mf_send(noc, tile, rs_page, gx, gy, gin.get_write_ptr() + (n - router_tiles) * rs_page);
    }
    noc.async_write_barrier();
    rs.pop_front(1);
}
