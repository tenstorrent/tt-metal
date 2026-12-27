// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// router_output_writer: writes the router's outputs to DRAM and runs the core's routing planner instance
// Runs on: router cores, RISCV_0 (BRISC), NoC 1
// Responsibilities:
//  - builds tokens 0 .. 7 of the joint routing rows, waits for the other shares, writes the owner page to the routing
//    rows in DRAM, then +1 on the planners' rows counter; writes the compute's route words to DRAM
//  - padded chunk: reads actual_start / actual_end from DRAM, publishes the live row tiles, zero routes for padding
//  - router iterations: +1 on the ports' and router core 0's iteration words; router core 0 tells the matmul cores go
//  - once every router core's rows are in, routing_planner::plan (reads the exchange's DRAM slots; writes counts /
//    regions / token index / table / plan to DRAM)
// Note: fabric-written DRAM is read on NoC 1, the fabric routers' NoC: the other chips' routing packets land in the
//  DRAM slots through its endpoint (a read through the other NoC's DRAM endpoint can return stale data)
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/router_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/routing_planner.hpp"

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

// Named compile-time args (head_router_program.cpp, the router's dataflow kernels)
namespace names = moe_head_named_args;
constexpr uint32_t expert_tiles = get_named_compile_time_arg_val(names::kExpertTiles);  // (score tiles a token column)
constexpr uint32_t top_k = get_named_compile_time_arg_val(names::kTopK);
// (router iterations: my row tile of each, router_row_tiles_per_iteration router cores a row block's rows; 1: one -
// then the iteration args below are absent)
constexpr uint32_t router_iterations = get_named_compile_time_arg_val(names::kRouterIterations);
constexpr bool iterating = router_iterations > 1;
constexpr uint32_t router_row_tiles_per_iteration = get_named_compile_time_arg_val(names::kRouterRowTilesPerIteration);
constexpr uint32_t router_go_flag_id = get_named_compile_time_arg_val(names::kRouterGoFlagId);
constexpr uint32_t router_iteration_args = get_named_compile_time_arg_val(names::kRouterIterationArgs);
// (a padded forward: my SP row's real rows now, which of my iterations' row tiles hold a real token)
constexpr bool padded_chunk = get_named_compile_time_arg_val(names::kPaddedChunk) != 0;
constexpr uint32_t routing_exchange_router_cores = get_named_compile_time_arg_val(names::kRoutingExchangeRouterCores);
constexpr uint32_t routing_exchange_router_row_tiles =
    get_named_compile_time_arg_val(names::kRoutingExchangeRouterRowTiles);
constexpr uint32_t route_words_per_token = get_named_compile_time_arg_val(names::kRouteWordsPerToken);
constexpr uint32_t route_page_bytes = get_named_compile_time_arg_val(names::kRouterRoutePageBytes);
// (the accessors' positional compile-time args: the routing rows in DRAM, then the routing kernels', then the route
// words' from the named offset)
constexpr auto rows_accessor_args = TensorAccessorArgs<0>();
constexpr auto route_words_accessor_args =
    TensorAccessorArgs<get_named_compile_time_arg_val(names::kRouterRouteAccessorOffset)>();
constexpr uint32_t cb_bias = 5;  // (the score bias^T: the input feeder pushes it once the done words are zero)

// This kernel's args (head_router_program.cpp output_writer_rt), read once by kernel_main
struct OutputWriterArgs {
    uint32_t rows_address;         // [0] the routing rows (DRAM)
    uint32_t owner_page;           // [1] my owner page of them (the first row block's)
    uint32_t scale_bits;           // [2] the route scale's fp32 bits
    uint32_t rows_l1;              // [3] the joint routing rows (L1)
    uint32_t done_words;           // [4] the top-K's done words (router_common.hpp router_done_words)
    uint32_t best_page_l1;         // [5] the cb_best page: the top K of every token column, sorted descending
    uint32_t route_words_l1;       // [6] the compute's route words (L1; also the padded metadata's scratch)
    uint32_t route_words_address;  // [7] the route words (DRAM, the first row block's page)
    uint32_t first_token;          // [8] my row tile's first token
    uint32_t scores_l1;            // [9] exact scores in HOLD
    // router iterations (router_iteration_args args from [10]; iterating only)
    bool router_core_zero;             // am I router core 0
    uint32_t iteration_word;           // my chip's iteration word ("rit")
    uint32_t router_core_zero_noc_xy;  // router core 0's NoC x | y << 16
    uint32_t active_logits_ports;      // the ports that relay logits
    uint32_t ports;                    // every port core of the chip, then their NoC x | y << 16
    const volatile tt_l1_ptr uint32_t* port_noc_xy;
    uint32_t engine_phase_words;  // the matmul cores' phase words address
    uint32_t engine_columns;      // the matmul cores' columns, then their NoC x's
    const volatile tt_l1_ptr uint32_t* engine_column_noc_x;
    uint32_t engine_rows;  // the matmul cores' rows, then their NoC y's
    const volatile tt_l1_ptr uint32_t* engine_row_noc_y;
    // the routing exchange (after the iteration args): the planners' rows counter, my planner instance's region
    // (0: none here), the planner cores' NoC (x, y) [routing_exchange_router_cores], then routing_planner's args
    uint32_t planner_rows_word;
    uint32_t planner_region_base;
    const volatile tt_l1_ptr uint32_t* planner_core_noc;
    routing_planner::PlannerArgs planner;
    RouterPaddingArgs padding;  // (common [2] ..; padded_chunk only)
    uint32_t planner_core_noc_x(uint32_t core) const { return planner_core_noc[2 * core]; }
    uint32_t planner_core_noc_y(uint32_t core) const { return planner_core_noc[2 * core + 1]; }
};
OutputWriterArgs read_output_writer_args(const volatile tt_l1_ptr uint32_t* args) {
    OutputWriterArgs result{};
    result.rows_address = args[0];
    result.owner_page = args[1];
    result.scale_bits = args[2];
    result.rows_l1 = args[3];
    result.done_words = args[4];
    result.best_page_l1 = args[5];
    result.route_words_l1 = args[6];
    result.route_words_address = args[7];
    result.first_token = args[8];
    result.scores_l1 = args[9];
    if constexpr (iterating) {
        uint32_t index = 10;
        result.router_core_zero = args[index++] != 0;
        result.iteration_word = args[index++];
        result.router_core_zero_noc_xy = args[index++];
        result.active_logits_ports = args[index++];
        result.ports = args[index++];
        result.port_noc_xy = args + index;
        index += result.ports;
        result.engine_phase_words = args[index++];
        result.engine_columns = args[index++];
        result.engine_column_noc_x = args + index;
        index += result.engine_columns;
        result.engine_rows = args[index++];
        result.engine_row_noc_y = args + index;
    }
    constexpr uint32_t routing_at = 10 + router_iteration_args;
    result.planner_rows_word = args[routing_at];
    result.planner_region_base = args[routing_at + 1];
    result.planner_core_noc = args + routing_at + 2;
    if (result.planner_region_base) {  // (no instance here: no planner args follow)
        result.planner = routing_planner::read_planner_args(
            args + routing_at + 2 + 2 * routing_exchange_router_cores, moe_block_args::common_pointer(2));
        // (my NCRISC helps stage and place entries if the host says: it polls this word)
        routing_planner::set_planner_helper_word(result.planner, result.done_words + router_done_words::kPlannerHelper);
    }
    if constexpr (padded_chunk) {
        result.padding = read_router_padding_args(moe_block_args::common_pointer(2));
    }
    return result;
}

// One row block of this kernel's work: kernel_main below runs it once per block (row_block.hpp).
void process_row_block(const OutputWriterArgs& args, uint32_t block) {
    // (padded_chunk: a padded chunk's actual_start / actual_end, for the route words: into the route words' L1 (256 B)
    // - the compute writes them only after kRowsWritten, by when they are read - early, read once the rows are
    // written, long after)
    [[maybe_unused]] uint32_t metadata_l1 = 0;
    [[maybe_unused]] PaddedRows my_padded_rows{};  // (my SP row's real rows, read below)
    if constexpr (padded_chunk) {
        metadata_l1 = padded_metadata_slot(args.route_words_l1);
        padded_metadata_read(args.padding.forward, metadata_l1);
    }
    // (row blocks: block b's owner rows row_block::kRouterPageStride pages on, its route words
    // row_block::kRouteWordsStride bytes on - row_block.hpp)
    const uint32_t owner_page = args.owner_page + block * row_block::kRouterPageStride;
    // the top K of every token column, sorted descending in rows 0 .. top_k - 1 of the best page;
    // tokens 0 .. 7 here, 8 .. 15 the NCRISC, 16 .. 23 the compute's MATH thread, 24 .. 31 its PACK (done words
    // router_done_words::rows_done(share))
    const auto rows_accessor =
        TensorAccessor(rows_accessor_args, args.rows_address, tt::constants::TILE_HEIGHT * sizeof(uint32_t) * top_k);
    // (router iterations: am I router core 0, my chip's iteration word, router core 0's NoC, the logits ports' count,
    // the ports, the matmul cores' phase words, the matmul cores' NoC x's and y's: OutputWriterArgs)
    // my iteration's row tile's first token (router iterations: my row tile of iteration `iteration`)
    auto iteration_first_token = [&](uint32_t iteration) {
        return iterating ? args.first_token + iteration * tt::constants::TILE_HEIGHT * router_row_tiles_per_iteration
                         : args.first_token;
    };
    // (padded_chunk) a padded forward: my SP row's real rows now, and which of my iterations' row tiles hold a real
    // token (bit iteration, bit 31 valid) - an all-padding tile's top-K and joint rows are not computed (its route
    // words are zero). Published at done word kLiveRowTiles once the NCRISC zeroed the words (the arena is call
    // scratch: its cb_bias push comes after), for it and, through each iteration's ready page, the compute's three
    // threads alike
    [[maybe_unused]] uint32_t live_tiles = 0;
    if constexpr (padded_chunk) {
        noc_async_read_barrier();
        invalidate_l1_cache();
        my_padded_rows = padded_rows_of(metadata_l1, args.padding.forward);
        live_tiles = router_done_words::kLiveRowTilesValid;
        for (uint32_t iteration = 0; iteration < router_iterations; ++iteration) {
            if (my_padded_rows.count(
                    args.padding.first_row + block * row_block::kPaddedRowStride + iteration_first_token(iteration),
                    tt::constants::TILE_HEIGHT)) {
                live_tiles |= 1u << iteration;
            }
        }
    }
    auto live_iteration = [&]([[maybe_unused]] uint32_t iteration) -> bool {
        return !padded_chunk || ((live_tiles >> iteration) & 1);
    };
    auto write_route_words = [&]([[maybe_unused]] uint32_t iteration) {  // dispatch prep: my owned tokens' route
                                                                         // words (the compute's, kRouteWordsReady)
        volatile tt_l1_ptr uint32_t* route_words_ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.done_words + router_done_words::kRouteWordsReady);
        while (*route_words_ready == 0) {
            invalidate_l1_cache();
        }
        *route_words_ready = 0;                                         // (re-arm)
        const uint32_t first_token = iteration_first_token(iteration);  // (my row tile of iteration `iteration`)
        if constexpr (padded_chunk) {
            // (padding tokens - their rows not real - get no route: not dispatched)
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* token_words =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.route_words_l1);
            // (token column's row in my SP row: first_row + column)
            const uint32_t first_row = args.padding.first_row + block * row_block::kPaddedRowStride + first_token;
            for (uint32_t column = 0; column < 32; ++column) {
                if (!my_padded_rows.real(first_row + column)) {
                    for (uint32_t i = 0; i < route_words_per_token; ++i) {
                        token_words[route_words_per_token * column + i] = 0;
                    }
                }
            }
        }
        const auto route_words_accessor = TensorAccessor(
            route_words_accessor_args,
            args.route_words_address + block * row_block::kRouteWordsStride,
            route_page_bytes);
        noc_async_write(
            args.route_words_l1,
            route_words_accessor.get_noc_addr(0) + first_token * sizeof(uint32_t) * route_words_per_token,
            tt::constants::TILE_HEIGHT * sizeof(uint32_t) * route_words_per_token);
        noc_async_write_barrier();
    };
    cb_wait_front(cb_bias, expert_tiles);
    if constexpr (padded_chunk) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.done_words + router_done_words::kLiveRowTiles) =
            live_tiles;
    }
    for (uint32_t iteration = 0; iteration < router_iterations; ++iteration) {
        if (iteration + 1 < router_iterations) {
            // Credit the next transfer while the SFPU sorts this iteration.
            volatile tt_l1_ptr uint32_t* consumed =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.done_words + router_done_words::kInputsConsumed);
            while (*consumed == 0) {
                invalidate_l1_cache();
            }
            *consumed = 0;
            // (every port: the chips sending me logits may send iteration + 1)
            for (uint32_t port = 0; port < args.ports; ++port) {
                const uint32_t port_noc_xy = args.port_noc_xy[port];
                noc_semaphore_inc(
                    get_noc_addr(
                        moe_head_port_words::kNocXyX.get(port_noc_xy),
                        moe_head_port_words::kNocXyY.get(port_noc_xy),
                        args.iteration_word + 16),
                    1);
            }
            // Peer credits above still guard the remote arrival zones. Only shared
            // local slots need the chip-wide barrier and the engine broadcast.
            if constexpr (!get_named_compile_time_arg_val(names::kBufferedLogits)) {
                noc_semaphore_inc(
                    get_noc_addr(
                        moe_head_port_words::kNocXyX.get(args.router_core_zero_noc_xy),
                        moe_head_port_words::kNocXyY.get(args.router_core_zero_noc_xy),
                        args.iteration_word),
                    1);
                if (args.router_core_zero) {  // (router core 0: every router core and logits port done with it -> every
                                              // matmul core's go)
                    volatile tt_l1_ptr uint32_t* iteration_count =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.iteration_word);
                    while (*iteration_count <
                           (router_row_tiles_per_iteration + args.active_logits_ports) * (iteration + 1)) {
                        invalidate_l1_cache();
                    }
                    for (uint32_t column = 0; column < args.engine_columns; ++column) {
                        for (uint32_t row = 0; row < args.engine_rows; ++row) {
                            noc_semaphore_inc(
                                get_noc_addr(
                                    args.engine_column_noc_x[column],
                                    args.engine_row_noc_y[row],
                                    args.engine_phase_words + router_go_flag_id),
                                1);
                        }
                    }
                    if (iteration + 2 == router_iterations) {  // (re-arm: the last count came)
                        noc_semaphore_inc(
                            get_noc_addr(args.iteration_word),
                            0u - (router_row_tiles_per_iteration + args.active_logits_ports) * (router_iterations - 1));
                    }
                }
            }
            noc_async_atomic_barrier();
        }
        volatile tt_l1_ptr uint32_t* top_k_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.done_words + router_done_words::kTopKDone);
        while (*top_k_done == 0) {
            invalidate_l1_cache();
        }
        *top_k_done = 0;  // (re-arm)
        {
            {
                DeviceZoneScopedN("SE-RROWS");
                if (live_iteration(iteration)) {  // (an all-padding tile: no rows)
                    set_l1_data_cache<true>();    // (write-through; the packed tiles read after an invalidate)
                    invalidate_l1_cache();
                    routing_rows::build<top_k, expert_tiles>(
                        args.best_page_l1,
                        args.scores_l1,
                        args.rows_l1,
                        args.scale_bits,
                        router_shares::first_column(router_shares::kBrisc),
                        router_shares::end_column(router_shares::kBrisc));
                    set_l1_data_cache<false>();
                }
            }
            // (the other shares' done words: NCRISC, MATH, PACK)
            for (uint32_t share = router_shares::kNcrisc; share < router_shares::kCount; ++share) {
                volatile tt_l1_ptr uint32_t* share_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                    args.done_words + router_done_words::rows_done(share));
                while (*share_done == 0) {
                    invalidate_l1_cache();
                }
                *share_done = 0;  // (re-arm)
            }
            // (every share of the rows written)
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.done_words + router_done_words::kRowsWritten) = 1;
        }
        noc_async_write(
            args.rows_l1,
            rows_accessor.get_noc_addr(
                iterating ? owner_page + iteration * router_row_tiles_per_iteration : owner_page),
            tt::constants::TILE_HEIGHT * sizeof(uint32_t) * top_k);  // (my row tile of iteration `iteration`)
        noc_async_write_barrier();
        for (uint32_t core = 0; core < routing_exchange_router_cores; ++core) {
            noc_semaphore_inc(
                get_noc_addr(args.planner_core_noc_x(core), args.planner_core_noc_y(core), args.planner_rows_word), 1);
        }
        if (iteration + 1 < router_iterations) {  // (not the last iteration: its route words now - the L1 is reused -
                                                  // then this core is free)
            write_route_words(iteration);
            noc_async_atomic_barrier();
            // Let the feeder publish the next ready page only after both
            // output buffers are free. Its input transfers may already have landed.
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.done_words + router_done_words::kOutputsWritten) = 1;
        }
    }
    {  // the routing exchange + planner: every router core's rows written, then the routing planner (always here)
        DeviceZoneScopedN("SE-RPLAN");
        noc_semaphore_wait(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.planner_rows_word), routing_exchange_router_row_tiles);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(args.planner_rows_word) = 0;  // (re-arm: all increments landed)
        if (args.planner_region_base) {  // (no instance here: fewer planner instances than router cores)
            routing_planner::plan(args.planner, args.planner_region_base);
        }
    }
    write_route_words(router_iterations - 1);  // (the last iteration's after the planner: off the routing chain)
    // Dispatch scans the capacity-sized route table. Clear this core's skipped tiles
    // on the last live block so a shorter replay cannot resend the previous pack.
    if constexpr (row_block::ACTIVE_BLOCKS < row_block::TOTAL_BLOCKS) {
        if (row_block::is_last()) {
            constexpr uint32_t bytes = tt::constants::TILE_HEIGHT * sizeof(uint32_t) * route_words_per_token;
            static_assert(bytes <= MEM_ZEROS_SIZE);
            for (uint32_t b = row_block::ACTIVE_BLOCKS; b < row_block::TOTAL_BLOCKS; ++b) {
                const auto routes = TensorAccessor(
                    route_words_accessor_args,
                    args.route_words_address + b * row_block::kRouteWordsStride,
                    route_page_bytes);
                for (uint32_t i = 0; i < router_iterations; ++i) {
                    const auto dest =
                        routes.get_noc_addr(0) + iteration_first_token(i) * sizeof(uint32_t) * route_words_per_token;
                    noc_async_write(MEM_ZEROS_BASE, dest, bytes);
                }
            }
            noc_async_write_barrier();
        }
    }
}

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table; a compute kernel waits for its page)
    const OutputWriterArgs args = read_output_writer_args(moe_block_args::arg_pointer(0));
    for (uint32_t block = 0; block < row_block::ACTIVE_BLOCKS; ++block) {
        row_block::begin(block);
        process_row_block(args, block);
        row_block::end(block);
    }
}
