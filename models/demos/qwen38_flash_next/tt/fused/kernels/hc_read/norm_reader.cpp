// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), stream norm, reader. Each worker owns tpc consecutive residual tiles of
// one stream: it reads them and their (1 + w) / streams norm-scale tiles (fp32, row 0) and makes the SUM reduce scaler.
// The stream's reducer (its first worker) then waits until all cps partial sums of squares landed in cb_gather; every
// worker waits for its stream's 1 / rms tile in cb_rin (written by the reducer's writer).
//
// It also reads its tpc rows of W_di (ndi tiles each, contiguous pages) for the di partial, overlapped with the norm.
//
// fuse_write (Task 113, the boundary's write stage): the residual tiles go to cb_res instead of cb_x, with the block
// output's tiles of the same hidden columns (cb_block) and the write's gains tile with the worker's stream column
// copied into column 0 (cb_gain, as tt/fused/kernels/hc_write/reader.cpp); the compute makes h' = h + 2 g y into cb_x.
//
// fuse_gate (the merged read, QWEN38_HC_READ_V2: program B's gate stage in this program): once W_di landed, the
// worker's W_up columns are read (nlr rows x tpc columns, as gate_reader.cpp), overlapping the di reduction; act
// arrives from the di roots' multicasts (nlr tiles into cb_act, sem_act raised once per tile), not from DRAM; xn is
// the compute's own (never written out). The owner of a hidden column (its stream-0 worker) then waits for the other
// streams' gated tiles in cb_sgather, as gate_reader.cpp.
//
// Named compile-time args: tpc, cps, ndi, cb_x, cb_w, cb_scaler, cb_gather, cb_rin, cb_wdi, sem_gather, sem_r,
// fuse_write, cb_res, cb_block, cb_gain, fuse_gate, nlr, width_tiles, streams, cb_act, cb_wup, cb_sgather, sem_act,
// sem_s, gate_arg.
// Compile-time args: TensorAccessorArgs of residual, norm scale, W_di, block output, gains, W_up, chained from 0
// (without fuse_write the block output's and gains' are placeholders, never read; without fuse_gate W_up's is).
// Runtime args: 0 residual addr, 1 norm-scale addr, 2 first tile, 3 is reducer, 4 W_di addr; fuse_write: 5 block
// output addr, 6 gains addr, 7 the worker's stream, 8 its first hidden column (tile); fuse_gate: at gate_arg (named:
// after the write's args) the W_up addr, then is owner.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t h_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const bool is_reducer = get_arg_val<uint32_t>(3) != 0;
    const uint32_t wdi_addr = get_arg_val<uint32_t>(4);

    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t cps = get_named_compile_time_arg_val("cps");
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
    constexpr uint32_t cb_rin = get_named_compile_time_arg_val("cb_rin");
    constexpr uint32_t sem_gather = get_named_compile_time_arg_val("sem_gather");
    constexpr uint32_t sem_r = get_named_compile_time_arg_val("sem_r");
    constexpr uint32_t ndi = get_named_compile_time_arg_val("ndi");
    constexpr uint32_t cb_wdi = get_named_compile_time_arg_val("cb_wdi");
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    const auto h = TensorAccessor(h_args, h_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    constexpr auto wdi_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto wdi = TensorAccessor(wdi_args, wdi_addr);
    constexpr auto y_args = TensorAccessorArgs<wdi_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr bool fuse_write = get_named_compile_time_arg_val("fuse_write") != 0;
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t tile_row_words = 16;  // bf16 words in one row of a 16x16 face
    constexpr uint32_t face_words = 256;     // bf16 words in a 16x16 face

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);

    // The residual's tiles: the norm's input itself (cb_x), or with fuse_write the write's (cb_res; the compute
    // produces cb_x from them).
    constexpr uint32_t cb_h = fuse_write ? cb_res : cb_x;
    const uint32_t x_bytes = get_tile_size(cb_h);
    const uint32_t w_bytes = get_tile_size(cb_w);
    cb_reserve_back(cb_h, tpc);
    cb_reserve_back(cb_w, tpc);
    const uint32_t x_l1 = get_write_ptr(cb_h);
    const uint32_t w_l1 = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < tpc; ++i) {
        noc_async_read_page(first + i, h, x_l1 + i * x_bytes);
        noc_async_read_page(first + i, w, w_l1 + i * w_bytes);
    }
    if constexpr (fuse_write) {
        const auto y = TensorAccessor(y_args, get_arg_val<uint32_t>(5));
        const auto g = TensorAccessor(g_args, get_arg_val<uint32_t>(6));
        const uint32_t stream = get_arg_val<uint32_t>(7);
        const uint32_t column = get_arg_val<uint32_t>(8);
        const uint32_t y_bytes = get_tile_size(cb_block);
        cb_reserve_back(cb_block, tpc);
        cb_reserve_back(cb_gain, 1);
        const uint32_t y_l1 = get_write_ptr(cb_block);
        const uint32_t g_l1 = get_write_ptr(cb_gain);
        for (uint32_t i = 0; i < tpc; ++i) {
            noc_async_read_page(column + i, y, y_l1 + i * y_bytes);
        }
        noc_async_read_page(0, g, g_l1);
        noc_async_read_barrier();
        // Column `stream` of the gains tile into column 0 of every row; the compute broadcasts column 0 along the
        // rows. The gains live in columns 0..streams-1 (< 16): face 0 for rows 0-15, face 2 for rows 16-31.
        volatile tt_l1_ptr uint16_t* words = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(g_l1);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t row_start = (r >> 4) * 2 * face_words + (r & 15) * tile_row_words;
            words[row_start] = words[row_start + stream];
        }
        cb_push_back(cb_block, tpc);
        cb_push_back(cb_gain, 1);
    } else {
        noc_async_read_barrier();
    }
    cb_push_back(cb_h, tpc);
    cb_push_back(cb_w, tpc);

    // W_di rows first..first+tpc-1: pages first*ndi .. (first+tpc)*ndi - 1 (row-major tiles). Issued now, waited for
    // after the norm's hand-offs below, so the stream norm runs while W_di streams in.
    const uint32_t wdi_bytes = get_tile_size(cb_wdi);
    cb_reserve_back(cb_wdi, tpc * ndi);
    const uint32_t wdi_l1 = get_write_ptr(cb_wdi);
    for (uint32_t t = 0; t < tpc * ndi; ++t) {
        noc_async_read_page(first * ndi + t, wdi, wdi_l1 + t * wdi_bytes);
    }

    if (is_reducer) {  // the stream's partials are written straight into cb_gather by its workers' writers
        volatile tt_l1_ptr uint32_t* gathered =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather));
        noc_semaphore_wait(gathered, cps);
        noc_semaphore_set(gathered, 0);
        cb_reserve_back(cb_gather, cps);
        cb_push_back(cb_gather, cps);
    }
    volatile tt_l1_ptr uint32_t* r_landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_r));
    noc_semaphore_wait(r_landed, 1);
    noc_semaphore_set(r_landed, 0);
    cb_reserve_back(cb_rin, 1);
    cb_push_back(cb_rin, 1);

    {
        DeviceZoneScopedN("A-read-wdi");
        noc_async_read_barrier();
    }
    cb_push_back(cb_wdi, tpc * ndi);

    constexpr bool fuse_gate = get_named_compile_time_arg_val("fuse_gate") != 0;
    constexpr auto wup_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    if constexpr (fuse_gate) {
        constexpr uint32_t nlr = get_named_compile_time_arg_val("nlr");
        constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
        constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
        constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
        constexpr uint32_t cb_wup = get_named_compile_time_arg_val("cb_wup");
        constexpr uint32_t cb_sgather = get_named_compile_time_arg_val("cb_sgather");
        constexpr uint32_t sem_act = get_named_compile_time_arg_val("sem_act");
        constexpr uint32_t sem_s = get_named_compile_time_arg_val("sem_s");
        constexpr uint32_t gate_arg = get_named_compile_time_arg_val("gate_arg");
        const auto wup = TensorAccessor(wup_args, get_arg_val<uint32_t>(gate_arg));
        const bool is_owner = get_arg_val<uint32_t>(gate_arg + 1) != 0;

        // W_up [nlr, width] tiles, row-major: row r, column first + i is page r * width_tiles + first + i. Issued after
        // W_di landed so the two weights do not split the DRAM bandwidth while di is on the critical path.
        ASSERT(first + tpc <= width_tiles);
        const uint32_t wup_bytes = get_tile_size(cb_wup);
        cb_reserve_back(cb_wup, nlr * tpc);
        const uint32_t wup_l1 = get_write_ptr(cb_wup);
        for (uint32_t r = 0; r < nlr; ++r) {
            for (uint32_t i = 0; i < tpc; ++i) {
                noc_async_read_page(r * width_tiles + first + i, wup, wup_l1 + (r * tpc + i) * wup_bytes);
            }
        }
        {
            DeviceZoneScopedN("V2-read-wup");
            noc_async_read_barrier();
        }
        cb_push_back(cb_wup, nlr * tpc);

        // act: each di root multicast its tile into slot j of cb_act, then raised sem_act.
        cb_reserve_back(cb_act, nlr);
        {
            DeviceZoneScopedN("V2-wait-act");
            volatile tt_l1_ptr uint32_t* act_landed =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_act));
            noc_semaphore_wait(act_landed, nlr);
            noc_semaphore_set(act_landed, 0);
        }
        cb_push_back(cb_act, nlr);

        if (is_owner) {  // the other streams' gated tiles are written straight into cb_sgather by their writers
            DeviceZoneScopedN("B-wait-streams");
            volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_s));
            noc_semaphore_wait(landed, streams - 1);
            noc_semaphore_set(landed, 0);
            cb_reserve_back(cb_sgather, (streams - 1) * tpc);
            cb_push_back(cb_sgather, (streams - 1) * tpc);
        }
    }
}
