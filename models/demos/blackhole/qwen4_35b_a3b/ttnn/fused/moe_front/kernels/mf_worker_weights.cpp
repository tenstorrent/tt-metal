// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front, worker c, NOC 1 kernel (the reader slot).
//   1  stream the worker's weights from DRAM: a router worker its 16 router tiles (K group x 4 router output tiles,
//   bf16) FIRST and
//      alone (the router chain is the critical path: nothing competes for the DRAM banks until they have landed); a
//      shared worker its 16 / 20 gate / up / scalar-gate tiles (bf8); every worker its 4 down tiles (bf8).  One
//      contiguous read each, pushed as it lands (the weight tensors are HEIGHT_SHARDED over the DRAM banks so a
//      worker's tiles are contiguous:
//      ``prepare_*`` in __init__.py).
//   2  token workers (c < 32 = the router workers, do_topk): wait the 8 logit tiles (landed in one multicast by the
//      router-gather core: tile n = experts 32 n .. 32 n + 31 of all 32 tokens), top-8 of row c of the 8 tiles read in
//      place + fixed-point softmax (mf_topk8.h),
//      write token c's row of idx / scores to the drain-core L1 shards moe_compute reads and to the DRAM row-major
//      tensors the fast reduce reads.
// A token worker leaves a status record (timeouts, polls of the logit wait) in page MF_STATUS_TOKEN + c of the status
// tensor. Named compile-time args: cb_wr, cb_ws, cb_wdn, cb_lg, cb_ob, cb_sb, wdn_tiles, lg_page, do_shared,
// do_topk, spin_limit, shared_delay_cycles, live_tokens (32 = every token routes by its own row; < 32: the dead-row
// fold). Compile-time args: TensorAccessorArgs(wr), (ws), (wd), (idx dram), (scores dram), (status). Runtime args:
// 0 wr addr, 1 ws addr, 2 wd addr, 3 c, 4 idx dram addr, 5 scores dram addr, 6 drain noc
// x, 7 drain noc y, 8 idx l1 addr, 9 scores l1 addr, 10 status addr, 11 wr page, 12 ws page, 13 wr tiles (this worker),
// 14 ws tiles, 15 rot (the output tile streamed / computed / sent first: kg mod nw).

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"
#include "mf_topk8.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    const uint32_t wr_addr = get_arg_val<uint32_t>(0);
    const uint32_t ws_addr = get_arg_val<uint32_t>(1);
    const uint32_t wd_addr = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);
    const uint32_t idx_addr = get_arg_val<uint32_t>(4);
    const uint32_t sc_addr = get_arg_val<uint32_t>(5);
    const uint32_t drain_x = get_arg_val<uint32_t>(6);
    const uint32_t drain_y = get_arg_val<uint32_t>(7);
    const uint32_t idx_l1 = get_arg_val<uint32_t>(8);
    const uint32_t sc_l1 = get_arg_val<uint32_t>(9);
    const uint32_t status_addr = get_arg_val<uint32_t>(10);
    const uint32_t wr_page = get_arg_val<uint32_t>(11);
    const uint32_t ws_page = get_arg_val<uint32_t>(12);
    constexpr uint32_t cb_wr = get_named_compile_time_arg_val("cb_wr");
    constexpr uint32_t cb_ws = get_named_compile_time_arg_val("cb_ws");
    constexpr uint32_t cb_wdn = get_named_compile_time_arg_val("cb_wdn");
    constexpr uint32_t cb_lg = get_named_compile_time_arg_val("cb_lg");
    constexpr uint32_t cb_ob = get_named_compile_time_arg_val("cb_ob");
    constexpr uint32_t cb_sb = get_named_compile_time_arg_val("cb_sb");
    constexpr uint32_t spin_limit = get_named_compile_time_arg_val("spin_limit");
    constexpr uint32_t shared_delay = get_named_compile_time_arg_val("shared_delay_cycles");
    const uint32_t wr_tiles = get_arg_val<uint32_t>(13);  // router tiles of this worker (16 | 0)
    const uint32_t ws_tiles = get_arg_val<uint32_t>(14);  // shared first-matmul tiles of this worker (16 | 20 | 0)
    const uint32_t rot = get_arg_val<uint32_t>(15);       // the output tile this worker produces first (kg mod nw)
    constexpr uint32_t wdn_tiles = get_named_compile_time_arg_val("wdn_tiles");
    constexpr uint32_t lg_page = get_named_compile_time_arg_val("lg_page");
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr bool do_topk = get_named_compile_time_arg_val("do_topk") != 0;
    constexpr uint32_t tokens = 32;
    constexpr uint32_t slots = 8;
    constexpr uint32_t live_tokens =
        get_named_compile_time_arg_val("live_tokens");  // tokens >= this route like token 0
    constexpr auto wr_args = TensorAccessorArgs<0>();
    constexpr auto ws_args = TensorAccessorArgs<wr_args.next_compile_time_args_offset()>();
    constexpr auto wd_args = TensorAccessorArgs<ws_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<wd_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto status_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t t_start = get_timestamp_32b();
    const Noc noc;
    DataflowBuffer lg(cb_lg);
    const bool token = do_topk && c < tokens;
    if (token) {
        mf_clear_flags(lg.get_write_ptr(), lg_page, slots);  // the reducers send several microseconds later
    }

    {
        DeviceZoneScopedN("ww_weights");
        const auto wr = TensorAccessor(wr_args, wr_addr);
        const auto ws = TensorAccessor(ws_args, ws_addr);
        const auto wd = TensorAccessor(wd_args, wd_addr);
        DataflowBuffer bwr(cb_wr);
        DataflowBuffer bws(cb_ws);
        DataflowBuffer bwdn(cb_wdn);
        const uint32_t wr_bytes = get_tile_size(cb_wr);
        const uint32_t ws_bytes = get_tile_size(cb_ws);
        // One read per output tile (kt K tiles), all in flight at once, each pushed as it lands: the compute kernel
        // starts on output tile 0 while the others are still streaming (transaction id 1 + j; 6 = the down tiles).
        constexpr uint32_t kt = 4;
        NocOptVals trid;
        NocOptVals trid_wd;
        trid_wd.trid = 6;
        if (wr_tiles > 0) {  // the router tiles first and alone
            bwr.reserve_back(wr_tiles);
            const uint32_t dst = bwr.get_write_ptr();
            const uint32_t nj = wr_tiles / kt;
            uint32_t j = rot;  // rotated: the output tile the compute kernel (and the partial send) starts with
            for (uint32_t i = 0; i < nj; ++i, j = (j + 1 == nj) ? 0 : j + 1) {
                trid.trid = 1 + j;
                noc.async_read<NocOptions::TXN_ID>(
                    wr,
                    CoreLocalMem<uint32_t>(dst + j * kt * wr_bytes),
                    kt * wr_bytes,
                    {.page_id = wr_page + j * kt},
                    {},
                    trid);
            }
            j = rot;
            for (uint32_t i = 0; i < nj; ++i, j = (j + 1 == nj) ? 0 : j + 1) {
                trid.trid = 1 + j;
                noc.async_read_barrier<NocOptions::TXN_ID>(trid);
                bwr.push_back(kt);
            }
        }
        if (ws_tiles > 0 || do_shared) {
            // The shared weights (and the down tiles) are not on the router critical path: let the router tiles have
            // the DRAM banks to themselves for the first microseconds.
            DeviceZoneScopedN("ww_delay");
            while (static_cast<uint32_t>(get_timestamp_32b() - t_start) < shared_delay) {
            }
        }
        if (ws_tiles > 0) {
            bws.reserve_back(ws_tiles);
            const uint32_t dst = bws.get_write_ptr();
            const uint32_t nj = ws_tiles / kt;
            uint32_t j = rot;
            for (uint32_t i = 0; i < nj; ++i, j = (j + 1 == nj) ? 0 : j + 1) {
                trid.trid = 1 + j;
                noc.async_read<NocOptions::TXN_ID>(
                    ws,
                    CoreLocalMem<uint32_t>(dst + j * kt * ws_bytes),
                    kt * ws_bytes,
                    {.page_id = ws_page + j * kt},
                    {},
                    trid);
            }
        }
        if constexpr (do_shared) {
            bwdn.reserve_back(wdn_tiles);
            noc.async_read<NocOptions::TXN_ID>(
                wd,
                CoreLocalMem<uint32_t>(bwdn.get_write_ptr()),
                wdn_tiles * ws_bytes,
                {.page_id = c * wdn_tiles},
                {},
                trid_wd);
        }
        if (ws_tiles > 0) {
            const uint32_t nj = ws_tiles / kt;
            uint32_t j = rot;
            for (uint32_t i = 0; i < nj; ++i, j = (j + 1 == nj) ? 0 : j + 1) {
                trid.trid = 1 + j;
                noc.async_read_barrier<NocOptions::TXN_ID>(trid);
                bws.push_back(kt);
            }
        }
        if constexpr (do_shared) {
            noc.async_read_barrier<NocOptions::TXN_ID>(trid_wd);
            bwdn.push_back(wdn_tiles);
        }
    }

    if (token) {
        DeviceZoneScopedN("ww_topk");
        MfWait w;
        {
            DeviceZoneScopedN("wt_wait");
            w = mf_wait_flags(lg.get_write_ptr(), lg_page, slots, spin_limit);
        }
        // the top-8 of row c of the 8 landed logit tiles, read in place (dead-row fold: a token c >= live_tokens takes
        // the logits of row 0, so it routes like row 0; its idx / scores slot is still c.  live_tokens = 32: row c, as
        // before)
        const uint32_t src_row = (live_tokens >= tokens || c < live_tokens) ? c : 0;
        uint16_t ids[8], vals[8], scores[8];
        {
            DeviceZoneScopedN("wt_sel");
            mf::top8_tiles<slots>(
                reinterpret_cast<const volatile uint32_t*>(lg.get_write_ptr()), lg_page / 4, src_row, ids, vals);
        }
        {
            DeviceZoneScopedN("wt_sm");
            mf::softmax8(vals, scores);
        }
        mf_clear_flags(lg.get_write_ptr(), lg_page, slots);  // consumed: leave the tails clean for the next launch
        {
            DeviceZoneScopedN("wt_out");
            // Staging in the 192 B `ob`: idx at a 64 B aligned address, scores 64 B after it, so the DRAM writes below
            // have a 64 B aligned L1 source (the DRAM pages sit at 64 B aligned addresses).
            DataflowBuffer ob(cb_ob);
            const uint32_t src = (ob.get_write_ptr() + 63u) & ~63u;
            volatile uint16_t* o = reinterpret_cast<volatile uint16_t*>(src);
            volatile uint16_t* os = reinterpret_cast<volatile uint16_t*>(src + 64);
            for (uint32_t j = 0; j < 8; ++j) {
                o[j] = ids[j];
                os[j] = scores[j];
            }
            mf_send(noc, src, 16, drain_x, drain_y, idx_l1 + c * 16);
            mf_send(noc, src + 64, 16, drain_x, drain_y, sc_l1 + c * 16);
            const auto idx_t = TensorAccessor(idx_args, idx_addr);
            const auto sc_t = TensorAccessor(sc_args, sc_addr);
            noc.async_write(CoreLocalMem<uint32_t>(src), idx_t, 16, {}, {.page_id = c});
            noc.async_write(CoreLocalMem<uint32_t>(src + 64), sc_t, 16, {}, {.page_id = c});
            DataflowBuffer sb(cb_sb);
            const auto status = TensorAccessor(status_args, status_addr);
            mf_write_status(noc, status, MF_STATUS_TOKEN + c, sb.get_write_ptr(), w, 0);
            noc.async_write_barrier();
        }
    }
    noc.async_write_barrier();  // the x rows (do_xrm) of every worker; the token worker's own writes are covered as
                                // well
}
