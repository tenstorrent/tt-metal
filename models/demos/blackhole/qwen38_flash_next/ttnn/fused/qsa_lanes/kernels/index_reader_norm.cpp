// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes index program, norm core reader: the reduce scaler and eps tiles, the gamma rows, the index query tile row,
// the raw window (each lane's history tile row, then the raw key tile row) and its select tiles: block i of lane u is
// the mean of its four positions (P_u & ~3) + 4 i .., found at history row p - (P_u - 3) or raw key row u * rows + p -
// P_u. Compile-time args: 0 eps bits, 1 lanes, 2 rows, then TensorAccessorArgs projections, raw history, gamma_q,
// gamma_k,
//   positions, active.
// Runtime args: 0 projections, 1 raw history, 2 gamma_q, 3 gamma_k, 4 positions, 5 active addresses, 6 first tile of
// the
//   index query, 7 first tile of the raw key (both in projections).
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "index_lanes.h"

using namespace index_verify;

template <typename Tensor>
FORCE_INLINE void read_tiles(const Tensor& tensor, uint32_t first, uint32_t count, uint32_t dst) {
    for (uint32_t c = 0; c < count; ++c) {
        noc_async_read(tensor.get_noc_addr(first + c), dst + c * tile_bytes, tile_bytes);
    }
}

void kernel_main() {
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr uint32_t lanes = get_compile_time_arg_val(1), rows = get_compile_time_arg_val(2);
    constexpr uint32_t depth = lanes + 1;  // window tile rows
    constexpr auto projections_args = TensorAccessorArgs<3>();
    constexpr auto history_args = TensorAccessorArgs<projections_args.next_compile_time_args_offset()>();
    constexpr auto gamma_query_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
    constexpr auto gamma_key_args = TensorAccessorArgs<gamma_query_args.next_compile_time_args_offset()>();
    constexpr auto positions_args = TensorAccessorArgs<gamma_key_args.next_compile_time_args_offset()>();
    constexpr auto active_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto projections = TensorAccessor(projections_args, get_arg_val<uint32_t>(0));
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(1));
    const auto gamma_query = TensorAccessor(gamma_query_args, get_arg_val<uint32_t>(2));
    const auto gamma_key = TensorAccessor(gamma_key_args, get_arg_val<uint32_t>(3));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(4));
    const auto active = TensorAccessor(active_args, get_arg_val<uint32_t>(5));
    const uint32_t query_first = get_arg_val<uint32_t>(6), key_first = get_arg_val<uint32_t>(7);

    cb_reserve_back(cb_x, head_tiles);
    cb_reserve_back(cb_gamma_q, head_tiles);
    cb_reserve_back(cb_gamma_k, head_tiles);
    cb_reserve_back(cb_win, depth * head_tiles);
    cb_reserve_back(cb_rawout, head_tiles);
    cb_reserve_back(cb_sel, depth);
    const uint32_t window = get_write_ptr(cb_win), select = get_write_ptr(cb_sel);
    read_tiles(projections, query_first, head_tiles, get_write_ptr(cb_x));
    read_tiles(gamma_query, 0, head_tiles, get_write_ptr(cb_gamma_q));
    read_tiles(history, 0, lanes * head_tiles, window);
    read_tiles(projections, key_first, head_tiles, window + lanes * head_tiles * tile_bytes);
    read_tiles(projections, key_first, head_tiles, get_write_ptr(cb_rawout));
    read_tiles(gamma_key, 0, head_tiles, get_write_ptr(cb_gamma_k));
    for (uint32_t done = 0; done < depth * tile_bytes; done += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), select + done, MEM_ZEROS_SIZE);
    }
    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);
    generate_bcast_col_scalar(CircularBuffer(cb_eps), eps_bits);
    const uint32_t* scalars = index_lanes::read_scalars(positions, active);  // barriers the reads above
    cb_push_back(cb_gamma_q, head_tiles);
    cb_push_back(cb_x, head_tiles);
    cb_push_back(cb_rawout, head_tiles);
    cb_push_back(cb_gamma_k, head_tiles);

    const auto quarter = [&](uint32_t tile, uint32_t row, uint32_t column) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
            select + tile * tile_bytes + chunk_offset(row, column >> 4) + (column & 15) * 2) = 0x3E80;  // 0.25
    };
    for (uint32_t u = 0; u < lanes; ++u) {
        const uint32_t into = scalars[u] & (index_lanes::block_tokens - 1);  // P_u's place in its block
        for (uint32_t t = 0; t < into; ++t) {
            quarter(u, 2 * u, index_lanes::history_rows - into + t);
        }
        for (uint32_t j = 0; j < rows; ++j) {
            const uint32_t block = (into + j) / index_lanes::block_tokens;
            if (block < 2) {
                quarter(lanes, 2 * u + block, u * rows + j);
            }
        }
    }
    invalidate_l1_cache();
    cb_push_back(cb_sel, depth);
    cb_push_back(cb_win, depth * head_tiles);
}
