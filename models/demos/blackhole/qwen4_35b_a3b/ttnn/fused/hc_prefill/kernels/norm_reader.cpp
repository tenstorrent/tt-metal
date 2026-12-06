// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill norm, reader: one core = one branch b and a run of row tiles.  Once: the AVG scaler (1/2048), the eps
// tile, and the 64 gamma row tiles of branch b (gamma = ROW_MAJOR [256, 32] bf16, page = 32 values; page -> row 0 of a
// tile: columns 0..15 are words 0..15 of face 0, columns 16..31 words 256..271 of face 1, the row the compute kernel's
// ROW broadcast reads).  Then per row tile the 64 residual tiles (b, rt, 0..63), one barrier, pushed as one unit. No
// cross-core traffic: every core reads DRAM only. Named compile-time args: cb_x, cb_gs, cb_g, cb_scaler, cb_eps,
// hidden_tiles, eps_bits.  Compile-time args: TensorAccessorArgs(residual), TensorAccessorArgs(gamma). Runtime args: 0
// residual addr, 1 gamma addr, 2 branch, 3 first row tile, 4 row-tile count, 5 row tiles of R (mt).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp"

void kernel_main() {
    const uint32_t residual_addr = get_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(1);
    const uint32_t branch = get_arg_val<uint32_t>(2);
    const uint32_t rt0 = get_arg_val<uint32_t>(3);
    const uint32_t rt_count = get_arg_val<uint32_t>(4);
    const uint32_t mt = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_gs = get_named_compile_time_arg_val("cb_gs");
    constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
    constexpr auto residual_args = TensorAccessorArgs<0>();
    constexpr auto gamma_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();

    const auto residual = TensorAccessor(residual_args, residual_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const uint32_t tile_bytes = get_tile_size(cb_x);
    const Noc noc;
    DataflowBuffer x(cb_x);
    DataflowBuffer gs(cb_gs);
    DataflowBuffer g(cb_g);

    gs.reserve_back(hidden_tiles);
    for (uint32_t ht = 0; ht < hidden_tiles; ++ht) {
        noc.async_read(gamma, gs, 64, {.page_id = hidden_tiles * branch + ht}, {.offset_bytes = ht * 64});
    }
    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
        1.0f / 2048.0f);
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);
    g.reserve_back(hidden_tiles);
    noc.async_read_barrier();
    {
        const CoreLocalMem<volatile uint16_t> src(gs.get_write_ptr());
        const CoreLocalMem<volatile uint16_t> dst(g.get_write_ptr());
        for (uint32_t ht = 0; ht < hidden_tiles; ++ht) {
            for (uint32_t i = 0; i < 16; ++i) {
                dst[ht * 1024 + i] = src[ht * 32 + i];
                dst[ht * 1024 + 256 + i] = src[ht * 32 + 16 + i];
            }
        }
    }
    g.push_back(hidden_tiles);

    for (uint32_t k = 0; k < rt_count; ++k) {
        const uint32_t first_page = (branch * mt + rt0 + k) * hidden_tiles;
        x.reserve_back(hidden_tiles);
        for (uint32_t ht = 0; ht < hidden_tiles; ++ht) {
            noc.async_read(residual, x, tile_bytes, {.page_id = first_page + ht}, {.offset_bytes = ht * tile_bytes});
        }
        noc.async_read_barrier();
        x.push_back(hidden_tiles);
    }
}
