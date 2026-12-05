// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front, worker c, NOC 1 kernel (the reader slot).
//   1  stream the worker's weights from its DRAM bank: the router tiles (8) first, then gate / up / scalar gate (9,
//   bf8),
//      then the shared down tiles (4); one contiguous read each, pushed as it lands (the worker block is
//      HEIGHT_SHARDED over the banks so a worker's tiles are contiguous: ``prepare_*`` in __init__.py)
//   2  token workers (c < 32, do_topk): wait the 8 logit slots (reducer n -> experts 32 n .. 32 n + 31 of token c),
//   top-8
//      + fixed-point softmax (mf_topk8.h), write token c's row of idx / scores to the drain-core L1 shards moe_compute
//      reads and to the DRAM row-major tensors the fast reduce reads.
// Named compile-time args: cb_wr, cb_ws, cb_wdn, cb_lg, cb_ob, cb_sb, wr_tiles, ws_tiles, wdn_tiles, lg_page,
// do_shared, do_topk, spin_limit. Compile-time args: TensorAccessorArgs(wr), TensorAccessorArgs(ws),
// TensorAccessorArgs(idx dram), TensorAccessorArgs(scores dram), TensorAccessorArgs(status). Runtime args: 0 wr addr, 1
// ws addr, 2 c, 3 idx dram addr, 4 scores dram addr, 5 drain noc x, 6 drain noc y, 7 idx l1 addr, 8 scores l1 addr, 9
// status addr. A token worker leaves a status record (timeouts, polls of the logit wait) in page MF_STATUS_TOKEN + c of
// the status tensor.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"
#include "mf_topk8.h"

void kernel_main() {
    const uint32_t wr_addr = get_arg_val<uint32_t>(0);
    const uint32_t ws_addr = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_arg_val<uint32_t>(3);
    const uint32_t sc_addr = get_arg_val<uint32_t>(4);
    const uint32_t drain_x = get_arg_val<uint32_t>(5);
    const uint32_t drain_y = get_arg_val<uint32_t>(6);
    const uint32_t idx_l1 = get_arg_val<uint32_t>(7);
    const uint32_t sc_l1 = get_arg_val<uint32_t>(8);
    const uint32_t status_addr = get_arg_val<uint32_t>(9);
    constexpr uint32_t cb_wr = get_named_compile_time_arg_val("cb_wr");
    constexpr uint32_t cb_ws = get_named_compile_time_arg_val("cb_ws");
    constexpr uint32_t cb_wdn = get_named_compile_time_arg_val("cb_wdn");
    constexpr uint32_t cb_lg = get_named_compile_time_arg_val("cb_lg");
    constexpr uint32_t cb_ob = get_named_compile_time_arg_val("cb_ob");
    constexpr uint32_t cb_sb = get_named_compile_time_arg_val("cb_sb");
    constexpr uint32_t spin_limit = get_named_compile_time_arg_val("spin_limit");
    constexpr uint32_t wr_tiles = get_named_compile_time_arg_val("wr_tiles");
    constexpr uint32_t ws_tiles = get_named_compile_time_arg_val("ws_tiles");
    constexpr uint32_t wdn_tiles = get_named_compile_time_arg_val("wdn_tiles");
    constexpr uint32_t lg_page = get_named_compile_time_arg_val("lg_page");
    constexpr bool do_shared = get_named_compile_time_arg_val("do_shared") != 0;
    constexpr bool do_topk = get_named_compile_time_arg_val("do_topk") != 0;
    constexpr uint32_t tokens = 32;
    constexpr uint32_t slots = 8;
    constexpr auto wr_args = TensorAccessorArgs<0>();
    constexpr auto ws_args = TensorAccessorArgs<wr_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<ws_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto status_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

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
        DataflowBuffer bwr(cb_wr);
        DataflowBuffer bws(cb_ws);
        DataflowBuffer bwdn(cb_wdn);
        const uint32_t wr_bytes = get_tile_size(cb_wr);
        const uint32_t ws_bytes = get_tile_size(cb_ws);
        bwr.reserve_back(wr_tiles);
        NocOptVals trid1, trid2, trid3;
        trid1.trid = 1;
        trid2.trid = 2;
        trid3.trid = 3;
        noc.async_read<NocOptions::TXN_ID>(
            wr, CoreLocalMem<uint32_t>(bwr.get_write_ptr()), wr_tiles * wr_bytes, {.page_id = c * wr_tiles}, {}, trid1);
        if constexpr (do_shared) {
            bws.reserve_back(ws_tiles);
            bwdn.reserve_back(wdn_tiles);
            const uint32_t per_worker = ws_tiles + wdn_tiles;
            noc.async_read<NocOptions::TXN_ID>(
                ws,
                CoreLocalMem<uint32_t>(bws.get_write_ptr()),
                ws_tiles * ws_bytes,
                {.page_id = c * per_worker},
                {},
                trid2);
            noc.async_read<NocOptions::TXN_ID>(
                ws,
                CoreLocalMem<uint32_t>(bwdn.get_write_ptr()),
                wdn_tiles * ws_bytes,
                {.page_id = c * per_worker + ws_tiles},
                {},
                trid3);
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(trid1);
        bwr.push_back(wr_tiles);
        if constexpr (do_shared) {
            noc.async_read_barrier<NocOptions::TXN_ID>(trid2);
            bws.push_back(ws_tiles);
            noc.async_read_barrier<NocOptions::TXN_ID>(trid3);
            bwdn.push_back(wdn_tiles);
        }
    }

    if (token) {
        DeviceZoneScopedN("ww_topk");
        const MfWait w = mf_wait_flags(lg.get_write_ptr(), lg_page, slots, spin_limit);
        uint16_t ids[8], vals[8], scores[8];
        mf::top8_slots<slots, lg_page / 4>(reinterpret_cast<const volatile uint32_t*>(lg.get_write_ptr()), ids, vals);
        mf::softmax8(vals, scores);
        mf_clear_flags(lg.get_write_ptr(), lg_page, slots);  // consumed: leave the tails clean for the next launch
        // Staging in the 192 B `ob`: idx at a 64 B aligned address, scores 64 B after it, so the DRAM writes below have
        // a 64 B aligned L1 source (the DRAM pages sit at 64 B aligned addresses).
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
