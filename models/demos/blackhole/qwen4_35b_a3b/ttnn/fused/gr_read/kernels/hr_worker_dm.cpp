// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), worker c (hidden column c of all four branches), data-movement kernel on NOC 0 (the writer
// slot): everything but the weights (the NOC 1 kernel streams those, so the latency-critical exchanges never share
// links with them).  Order: residual tiles (b, c) and the four 64 B gamma pages (transaction id 3); gamma pages -> row
// 0 of a tile each (the row the compute kernel's ROW broadcast reads); push x / gamma; wait for the 4 r tiles (stats
// reducers' multicast); once the compute kernel has the 9 partial tiles, send tile n to slot c of reducer n's landing
// CB and raise that reducer's semaphore; wait for the 8 lr tiles (reducers' multicast), push them; write the block
// tile. gamma is a ROW_MAJOR [256, 32] bf16 tensor ((1 + w) / 4 flat, one page per 32 values). Named compile-time args:
// cb_x, cb_gs, cb_g, cb_r, cb_lr, cb_zero, cb_q, cb_part, cb_out, sem_part, hidden_tiles, branches, lr_tiles, npart.
// Compile-time args: TensorAccessorArgs for residual, gamma, block. Runtime args: 0 residual addr, 1 gamma addr, 2
// block addr, 3 c, 4.. npart (noc x, noc y) of the reducer cores.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "hr_common.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(1);
    const uint32_t block_addr = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_gs = get_named_compile_time_arg_val("cb_gs");
    constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t sem_part = get_named_compile_time_arg_val("sem_part");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t lr_tiles = get_named_compile_time_arg_val("lr_tiles");
    constexpr uint32_t npart = get_named_compile_time_arg_val("npart");
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
    constexpr auto block_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();

    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const auto block = TensorAccessor(block_args, block_addr);
    const Noc noc;
    DataflowBuffer x(cb_x);
    DataflowBuffer gs(cb_gs);
    DataflowBuffer g(cb_g);
    DataflowBuffer r(cb_r);
    DataflowBuffer lr(cb_lr);
    DataflowBuffer q(cb_q);
    DataflowBuffer part(cb_part);
    DataflowBuffer out(cb_out);
    const uint32_t x_bytes = get_tile_size(cb_x);
    const uint32_t q_bytes = get_tile_size(cb_q);
    constexpr uint32_t gamma_bytes = 64;
    constexpr uint32_t r_bytes = get_named_compile_time_arg_val("r_page");  // pages carry a flag tail (hr_common.h)
    constexpr uint32_t lr_bytes = get_named_compile_time_arg_val("lr_page");

    x.reserve_back(branches);
    gs.reserve_back(branches);
    g.reserve_back(branches);
    r.reserve_back(branches);
    lr.reserve_back(lr_tiles);
    hr_clear_flags(r.get_write_ptr(), r_bytes, branches);
    hr_clear_flags(lr.get_write_ptr(), lr_bytes, lr_tiles);
    NocOptVals trid3;
    trid3.trid = 3;
    {
        DeviceZoneScopedN("wr_x");
        for (uint32_t b = 0; b < branches; ++b) {
            noc.async_read<NocOptions::TXN_ID>(
                residual, x, x_bytes, {.page_id = hidden_tiles * b + c}, {.offset_bytes = b * x_bytes}, trid3);
            noc.async_read<NocOptions::TXN_ID>(
                gamma, gs, gamma_bytes, {.page_id = hidden_tiles * b + c}, {.offset_bytes = b * gamma_bytes}, trid3);
        }
        dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
        noc.async_read_barrier<NocOptions::TXN_ID>(trid3);
        // gamma page b -> row 0 of tile b: columns 0..15 are words 0..15 of face 0, columns 16..31 words 256..271 of
        // face 1
        const CoreLocalMem<volatile uint16_t> src(gs.get_write_ptr());
        const CoreLocalMem<volatile uint16_t> dst(g.get_write_ptr());
        for (uint32_t b = 0; b < branches; ++b) {
            for (uint32_t i = 0; i < 16; ++i) {
                dst[b * 1024 + i] = src[b * 32 + i];
                dst[b * 1024 + 256 + i] = src[b * 32 + 16 + i];
            }
        }
        x.push_back(branches);
        g.push_back(branches);
    }
    {
        DeviceZoneScopedN("wr_r");
        hr_wait_flags(r.get_write_ptr(), r_bytes, branches);
        r.push_back(branches);
    }
    {
        DeviceZoneScopedN("wr_waitq");
        q.wait_front(npart);
    }
    {
        DeviceZoneScopedN("wr_part");
        Semaphore<> landed(sem_part);
        const uint32_t src = q.get_read_ptr();
        const uint32_t land = part.get_write_ptr() + c * q_bytes;
        for (uint32_t n = 0; n < npart;
             ++n) {  // each semaphore raise follows its tile on the same path (in-order delivery)
            hr_send(
                noc,
                src + n * q_bytes,
                q_bytes,
                get_arg_val<uint32_t>(4 + 2 * n),
                get_arg_val<uint32_t>(5 + 2 * n),
                land);
            landed.up(noc, get_arg_val<uint32_t>(4 + 2 * n), get_arg_val<uint32_t>(5 + 2 * n), 1);
        }
        noc.async_write_barrier();
        noc.async_atomic_barrier();
        q.pop_front(npart);
    }
    {
        DeviceZoneScopedN("wr_lr");
        hr_wait_flags(lr.get_write_ptr(), lr_bytes, lr_tiles);
        lr.push_back(lr_tiles);
    }
    {
        DeviceZoneScopedN("wr_out");
        out.wait_front(1);
        noc.async_write(out, block, get_tile_size(cb_out), {.offset_bytes = 0}, {.page_id = c});
        noc.async_write_barrier();
        out.pop_front(1);
    }
}
