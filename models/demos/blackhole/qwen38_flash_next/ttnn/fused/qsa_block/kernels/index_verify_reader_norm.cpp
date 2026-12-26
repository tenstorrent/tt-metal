// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_verify, norm core reader: the reduce scaler and eps tiles, the gamma rows, the index query tile row, the raw
// window [raw history | raw key rows] and the pool select for the compute, and the raw key rows for the writer.
// Compile-time args: 0 eps bits, then TensorAccessorArgs: projections, raw history, pool select, gamma_q, gamma_k.
// Runtime args: 0 projections, 1 raw history, 2 pool select, 3 gamma_q, 4 gamma_k addresses, 5 first tile of the index
// query, 6 first tile of the raw key (both in projections).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "index_verify_cbs.h"

using namespace index_verify;

void kernel_main() {
    const uint32_t projections_addr = get_arg_val<uint32_t>(0);
    const uint32_t history_addr = get_arg_val<uint32_t>(1);
    const uint32_t select_addr = get_arg_val<uint32_t>(2);
    const uint32_t gamma_query_addr = get_arg_val<uint32_t>(3);
    const uint32_t gamma_key_addr = get_arg_val<uint32_t>(4);
    const uint32_t query_first_tile = get_arg_val<uint32_t>(5);
    const uint32_t raw_key_first_tile = get_arg_val<uint32_t>(6);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr auto projections_args = TensorAccessorArgs<1>();
    constexpr auto history_args = TensorAccessorArgs<projections_args.next_compile_time_args_offset()>();
    constexpr auto select_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto gamma_query_args = TensorAccessorArgs<select_args.next_compile_time_args_offset()>();
    constexpr auto gamma_key_args = TensorAccessorArgs<gamma_query_args.next_compile_time_args_offset()>();
    const auto projections = TensorAccessor(projections_args, projections_addr);
    const auto history = TensorAccessor(history_args, history_addr);
    const auto select = TensorAccessor(select_args, select_addr);
    const auto gamma_query = TensorAccessor(gamma_query_args, gamma_query_addr);
    const auto gamma_key = TensorAccessor(gamma_key_args, gamma_key_addr);
    const Noc noc;

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);

    CircularBuffer(cb_gamma_q).reserve_back(head_tiles);
    CircularBuffer(cb_gamma_k).reserve_back(head_tiles);
    CircularBuffer(cb_x).reserve_back(head_tiles);
    CircularBuffer(cb_win).reserve_back(window_tiles);
    CircularBuffer(cb_rawout).reserve_back(head_tiles);
    CircularBuffer(cb_sel).reserve_back(select_tiles);
    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_read(
            projections,
            CircularBuffer(cb_x),
            projections.get_aligned_page_size(),
            {.page_id = query_first_tile + c},
            {.offset_bytes = c * tile_bytes});
        noc.async_read(
            gamma_query,
            CircularBuffer(cb_gamma_q),
            gamma_query.get_aligned_page_size(),
            {.page_id = c},
            {.offset_bytes = c * tile_bytes});
    }
    noc.async_read_barrier();
    CircularBuffer(cb_gamma_q).push_back(head_tiles);
    CircularBuffer(cb_x).push_back(head_tiles);

    for (uint32_t c = 0; c < head_tiles; ++c) {
        noc.async_read(
            history,
            CircularBuffer(cb_win),
            history.get_aligned_page_size(),
            {.page_id = c},
            {.offset_bytes = c * tile_bytes});
        noc.async_read(
            projections,
            CircularBuffer(cb_win),
            projections.get_aligned_page_size(),
            {.page_id = raw_key_first_tile + c},
            {.offset_bytes = (head_tiles + c) * tile_bytes});
        noc.async_read(
            projections,
            CircularBuffer(cb_rawout),
            projections.get_aligned_page_size(),
            {.page_id = raw_key_first_tile + c},
            {.offset_bytes = c * tile_bytes});
        noc.async_read(
            gamma_key,
            CircularBuffer(cb_gamma_k),
            gamma_key.get_aligned_page_size(),
            {.page_id = c},
            {.offset_bytes = c * tile_bytes});
    }
    for (uint32_t t = 0; t < select_tiles; ++t) {
        noc.async_read(
            select,
            CircularBuffer(cb_sel),
            select.get_aligned_page_size(),
            {.page_id = t},
            {.offset_bytes = t * tile_bytes});
    }
    noc.async_read_barrier();
    CircularBuffer(cb_rawout).push_back(head_tiles);
    CircularBuffer(cb_gamma_k).push_back(head_tiles);
    CircularBuffer(cb_sel).push_back(select_tiles);
    CircularBuffer(cb_win).push_back(window_tiles);
}
