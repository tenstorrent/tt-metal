// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <optional>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tile_constants.h"
#include "api/dataflow/noc_semaphore.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args_metal2.hpp"

template <
    uint32_t tile_bytes,
    uint32_t matmul_K_t,
    uint32_t matmul_N_t,
    uint32_t C_out_t,
    typename WeightReader,
    typename WeightCB>
FORCE_INLINE void read_weight_block(
    Noc noc,
    const WeightReader& weight_reader,
    const WeightCB& cb_weight,
    uint32_t c_in_offset_t,
    uint32_t c_out_offset_t) {
    uint32_t weight_write_offset = 0;
    for (uint32_t row = c_in_offset_t; row < c_in_offset_t + matmul_K_t; row++) {
        for (uint32_t col = c_out_offset_t; col < c_out_offset_t + matmul_N_t; col++) {
            const uint32_t weight_idx = row * C_out_t + col;
            noc.async_read(
                weight_reader, cb_weight, tile_bytes, {.page_id = weight_idx}, {.offset_bytes = weight_write_offset});
            weight_write_offset += tile_bytes;
        }
    }
    noc.async_read_barrier();
}

// The id of an optional DFB, or `unbound` when the program does not bind it. A pointer test on the
// token itself fails -Werror both ways (the address is never null / a null `this`), so it is done here.
template <typename Token>
constexpr uint32_t dfb_id_or(const Token* token, uint32_t unbound) {
    return token != nullptr ? static_cast<uint32_t>(*token) : unbound;
}

void kernel_main() {
    constexpr uint32_t N = get_arg(args::N);
    constexpr uint32_t T_out = get_arg(args::T_out);
    constexpr uint32_t H_out = get_arg(args::H_out);
    constexpr uint32_t W_out = get_arg(args::W_out);
    constexpr uint32_t T_block_size = get_arg(args::T_block_size);
    constexpr uint32_t H_block_size = get_arg(args::H_block_size);
    constexpr uint32_t W_block_size = get_arg(args::W_block_size);
    constexpr uint32_t C_out_num_blocks = get_arg(args::C_out_num_blocks);
    constexpr uint32_t matmul_M_t = get_arg(args::matmul_M_t);
    constexpr uint32_t matmul_K_t = get_arg(args::matmul_K_t);
    constexpr uint32_t matmul_N_t = get_arg(args::matmul_N_t);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t partials_tile_bytes = get_arg(args::partials_tile_bytes);
    constexpr uint32_t C_out_block_bytes = get_arg(args::C_out_block_bytes);
    constexpr bool use_bias = get_arg(args::use_bias) == 1;
    constexpr bool enable_streaming_output = get_arg(args::enable_streaming_output) == 1;
    // Padded-output mode
    // 0 == compact (page index unchanged).
    constexpr uint32_t output_pad_h = get_arg(args::output_pad_h);
    constexpr uint32_t output_pad_w = get_arg(args::output_pad_w);
    constexpr bool operand_split = get_arg(args::operand_split) == 1;

    const uint32_t c_in_block_start = get_arg(args::c_in_block_start);
    const uint32_t c_in_block_end = get_arg(args::c_in_block_end);
    const uint32_t c_out_block_start = get_arg(args::c_out_block_start);
    const uint32_t c_out_block_end = get_arg(args::c_out_block_end);
    const uint32_t t_out_start = get_arg(args::t_out_start);
    const uint32_t t_out_end = get_arg(args::t_out_end);
    const uint32_t h_out_start = get_arg(args::h_out_start);
    const uint32_t h_out_end = get_arg(args::h_out_end);
    const uint32_t w_out_start = get_arg(args::w_out_start);
    const uint32_t w_out_end = get_arg(args::w_out_end);
    const uint32_t is_reducer = get_arg(args::is_reducer);
    const uint32_t num_workers = get_arg(args::num_workers);
    // Reducer and worker coordinates are meaningful only when num_workers > 0.
    const uint32_t reducer_core_x = get_arg(args::reducer_core_x);
    const uint32_t reducer_core_y = get_arg(args::reducer_core_y);
    const auto worker_core_xs = get_arg(args::worker_core_xs);
    const auto worker_core_ys = get_arg(args::worker_core_ys);

    // Idle row tails have weight landing storage, but are excluded from the sender's ACK count.
    // Return before constructing pipes: an idle core must not reset a live multicast semaphore.
    if (c_in_block_start == c_in_block_end) {
        return;
    }

    // The reduction DFBs are bound only with more than one C_in block; their id is 32 otherwise.
    constexpr uint32_t cb_reduction_tiled = dfb_id_or(dfb::get_token_if_present<"reduction">(), 32);
    constexpr uint32_t cb_partials_ready = dfb_id_or(dfb::get_token_if_present<"partials_ready">(), 32);
    constexpr uint32_t cb_worker_ack_back = dfb_id_or(dfb::get_token_if_present<"worker_ack">(), 32);

    Noc noc;
    DataflowBuffer cb_out(dfb::result_rm);
    DataflowBuffer cb_weight(dfb::weight_tiled);
    std::optional<DataflowBufferAnyPattern> cb_weight_lo, cb_bias, partials_ready, worker_ack, cb_reduction;
    if constexpr (operand_split) {
        cb_weight_lo.emplace(*dfb::get_token_if_present<"weight_lo_tiled">());
    }
    if constexpr (use_bias) {
        cb_bias.emplace(*dfb::get_token_if_present<"bias_tiled">());
    }
    if constexpr (cb_reduction_tiled != 32) {
        partials_ready.emplace(cb_partials_ready);
        worker_ack.emplace(cb_worker_ack_back);
        cb_reduction.emplace(cb_reduction_tiled);
    }
    Semaphore<> sem(sem::reduction);
    constexpr auto weight_mcast = MCAST_ARGS(weights_mcast);
    auto weight_sender = weight_mcast.optional_sender(noc);
    auto weight_receiver = weight_mcast.optional_receiver(noc);

    const auto out_writer = TensorAccessor(tensor::output);
    const auto weight_reader = TensorAccessor(tensor::weight);

    constexpr uint32_t output_tiles = matmul_M_t * matmul_N_t;
    constexpr uint32_t weight_tiles = matmul_K_t * matmul_N_t;
    constexpr uint32_t weight_bytes = weight_tiles * tile_bytes;
    constexpr uint32_t C_out_t = C_out_num_blocks * matmul_N_t;
    constexpr uint32_t H_out_p = H_out + 2 * output_pad_h;
    constexpr uint32_t W_out_p = W_out + 2 * output_pad_w;
    constexpr uint32_t T_out_H_out_W_out = T_out * H_out_p * W_out_p;

    uint32_t weight_round = 0;
    // Process each batch element
    for (uint32_t batch_idx = 0; batch_idx < N; batch_idx++) {
        for (uint32_t c_in_block = c_in_block_start; c_in_block < c_in_block_end; c_in_block++) {
            const uint32_t c_in_offset_t = c_in_block * matmul_K_t;
            // Iterate only over assigned C_out blocks
            for (uint32_t c_out_block = c_out_block_start; c_out_block < c_out_block_end; c_out_block++) {
                const uint32_t c_out_offset_t = c_out_block * matmul_N_t;

                cb_weight.reserve_back(weight_tiles);
                const uint32_t weight_l1 = cb_weight.get_write_ptr();
                if constexpr (weight_mcast.active) {
                    if (weight_sender) {
                        read_weight_block<tile_bytes, matmul_K_t, matmul_N_t, C_out_t>(
                            noc, weight_reader, cb_weight, c_in_offset_t, c_out_offset_t);
                        weight_sender->send(weight_l1, weight_l1, weight_bytes);
                    } else {
                        // All members of a weight group share the same batch/channel loop and CB
                        // layout. A chain receiver finishes forwarding before compute can use it.
                        weight_receiver->receive_and_forward(weight_l1, weight_bytes, weight_round++);
                    }
                } else {
                    read_weight_block<tile_bytes, matmul_K_t, matmul_N_t, C_out_t>(
                        noc, weight_reader, cb_weight, c_in_offset_t, c_out_offset_t);
                    if constexpr (operand_split) {
                        const auto weight_lo_reader = TensorAccessor(*tensor::get_token_if_present<"weight_lo">());
                        cb_weight_lo->reserve_back(weight_tiles);
                        read_weight_block<tile_bytes, matmul_K_t, matmul_N_t, C_out_t>(
                            noc, weight_lo_reader, *cb_weight_lo, c_in_offset_t, c_out_offset_t);
                        cb_weight_lo->push_back(weight_tiles);
                    }
                }
                cb_weight.push_back(weight_tiles);

                if constexpr (use_bias) {
                    if (is_reducer) {
                        const auto bias_reader = TensorAccessor(*tensor::get_token_if_present<"bias">());
                        cb_bias->reserve_back(matmul_N_t);
                        uint32_t bias_write_offset = 0;
                        for (uint32_t i = c_out_offset_t; i < c_out_offset_t + matmul_N_t; i++) {
                            noc.async_read(
                                bias_reader, *cb_bias, tile_bytes, {.page_id = i}, {.offset_bytes = bias_write_offset});
                            bias_write_offset += tile_bytes;
                        }
                        noc.async_read_barrier();
                        cb_bias->push_back(matmul_N_t);
                    }
                }

                // Write output for assigned ranges
                for (uint32_t t_block = t_out_start; t_block < t_out_end; t_block += T_block_size) {
                    const uint32_t t_block_end = std::min(t_block + T_block_size, t_out_end);

                    for (uint32_t h_block = h_out_start; h_block < h_out_end; h_block += H_block_size) {
                        const uint32_t h_block_end = std::min(h_block + H_block_size, h_out_end);

                        for (uint32_t w_block = w_out_start; w_block < w_out_end; w_block += W_block_size) {
                            const uint32_t w_block_end = std::min(w_block + W_block_size, w_out_end);

                            if (!is_reducer) {
                                // I'm a worker.
                                // Wait for compute to finish.
                                partials_ready->wait_front(output_tiles);

                                // Reset our semaphore.
                                sem.set(0);

                                // Signal to reducer that we have data ready.
                                sem.up(noc, reducer_core_x, reducer_core_y, 1);

                                // Wait for reducer to ack that it has read our data.
                                sem.wait(1);

                                // Handshake with compute so it can continue.
                                partials_ready->pop_front(output_tiles);
                                worker_ack->reserve_back(1);
                                worker_ack->push_back(1);
                            } else {
                                // I'm a reducer.
                                if (num_workers > 0) {
                                    // Wait for all workers to finish.
                                    sem.wait(num_workers);

                                    // Reset our semaphore.
                                    sem.set(0);

                                    // partials_ready aliases interm and is never consumed on a reducer, so its read
                                    // pointer is interm's base: where every worker's compute keeps its partials.
                                    const uint32_t worker_output_read_ptr = partials_ready->get_read_ptr();
                                    for (uint32_t worker_idx = 0; worker_idx < num_workers; worker_idx++) {
                                        // Read data from worker into reduction buffer.
                                        cb_reduction->reserve_back(output_tiles);
                                        const uint16_t worker_x = worker_core_xs[worker_idx];
                                        const uint16_t worker_y = worker_core_ys[worker_idx];
                                        UnicastEndpoint ep;
                                        noc.async_read(
                                            ep,
                                            *cb_reduction,
                                            output_tiles * partials_tile_bytes,
                                            {.noc_x = worker_x, .noc_y = worker_y, .addr = worker_output_read_ptr},
                                            {.offset_bytes = 0});
                                        noc.async_read_barrier();
                                        cb_reduction->push_back(output_tiles);

                                        sem.up(noc, worker_x, worker_y, 1);
                                    }
                                }

                                // Streaming output drains one single-tile C_out row at a time to overlap writes with
                                // the remaining compute tail.
                                constexpr uint32_t row_tiles = matmul_N_t;
                                if constexpr (!enable_streaming_output) {
                                    cb_out.wait_front(output_tiles);
                                }
                                uint32_t patch_idx = 0;
                                uint32_t cb_read_offset = 0;
                                uint32_t rows_waited = 0;
                                for (uint32_t t = t_block; t < t_block_end; ++t) {
                                    for (uint32_t h = h_block; h < h_block_end; ++h) {
                                        for (uint32_t w = w_block; w < w_block_end; ++w) {
                                            if constexpr (enable_streaming_output) {
                                                if (patch_idx % tt::constants::TILE_HEIGHT == 0) {
                                                    rows_waited++;
                                                    cb_out.wait_front(rows_waited * row_tiles);
                                                }
                                            }
                                            uint32_t out_page_idx = batch_idx * T_out_H_out_W_out +
                                                                    t * H_out_p * W_out_p +
                                                                    (h + output_pad_h) * W_out_p + (w + output_pad_w);
                                            noc.async_write(
                                                cb_out,
                                                out_writer,
                                                C_out_block_bytes,
                                                {.offset_bytes = cb_read_offset},
                                                {.page_id = out_page_idx,
                                                 .offset_bytes = c_out_block * C_out_block_bytes});
                                            cb_read_offset += C_out_block_bytes;
                                            if constexpr (enable_streaming_output) {
                                                patch_idx++;
                                            }
                                        }
                                    }
                                }
                                if constexpr (enable_streaming_output) {
                                    cb_out.wait_front(output_tiles);
                                }
                                noc.async_write_barrier();
                                cb_out.pop_front(output_tiles);
                            }
                        }
                    }
                }
            }
        }
    }
    // Drain outstanding output and multicast writes before retiring on every writer core.
    noc.async_write_barrier();
    noc.async_atomic_barrier();
}
