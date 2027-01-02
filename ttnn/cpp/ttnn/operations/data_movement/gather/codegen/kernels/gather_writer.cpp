// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gather writer (BRISC): dual-RISC pattern.
// 1) Reads full input data row (Wt_input tiles) from DRAM into dfb::input, or with
//    read_needed_only just the tiles the reader's "needed" mask sets.
// 2) Writes completed output tiles from dfb::output to DRAM.
//
// This runs on BRISC while the reader (NCRISC) reads index tiles and does
// the element-level gather. Both RISCs do DRAM reads concurrently.
//
// Pipelined: batches tile reads and writes for NOC overlap.
// Multicore: strided row assignment, same as reader.

#include "codegen_gather_common.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"
#include <cstdint>
#include <optional>

void kernel_main() {
    // Runtime args
    const uint32_t core_loop_count = get_arg(args::core_loop_count);
    const uint32_t core_id = get_arg(args::core_id);

    // Compile-time args
    constexpr uint32_t Wt_input = get_arg(args::Wt_input);
    constexpr uint32_t Wt_index = get_arg(args::Wt_index);
    constexpr uint32_t num_cores = get_arg(args::num_cores);
    // Both come from gather_output_dfb_tiles()/kGatherWriteBatchTiles, the same values the factory
    // sizes dfb::output with; the Phase 2 wrap clamp below is only correct against the real depth.
    constexpr uint32_t OUT_DFB_DEPTH = get_arg(args::OUT_DFB_DEPTH);
    constexpr uint32_t WRITE_BATCH = get_arg(args::WRITE_BATCH);

    constexpr uint32_t READ_BATCH = kGatherReadBatchTiles;
    // Read-pointer position within the output DFB ring (see the Phase 2 clamp below).
    uint32_t out_dfb_pos = 0;

    // Input tensor accessor (for DRAM reads)
    constexpr uint32_t input_tile_bytes = get_tile_size(dfb::input);
    const auto input_accessor = TensorAccessor(tensor::input);

    // Output tensor accessor (for DRAM writes)
    constexpr uint32_t output_tile_bytes = get_tile_size(dfb::output);
    const auto output_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer input_buffer(dfb::input);
    DataflowBuffer output_buffer(dfb::output);

    // Same host flag as the reader: each row then reads just the input tiles its "needed" mask sets.
    // The reader never touches the other slots of the row.
    constexpr bool read_needed_only = get_arg(args::read_needed_only) != 0;
    std::optional<DataflowBufferAnyPattern> needed_buffer;
    if constexpr (read_needed_only) {
        needed_buffer.emplace(*dfb::get_token_if_present<"needed">());
    }

    for (uint32_t core_loop = 0; core_loop < core_loop_count; core_loop++) {
        const uint32_t h = core_loop * num_cores + core_id;

        // --- Phase 1: Read the input data row (Wt_input tiles, or the masked ones) from DRAM ---
        // Batched: issue READ_BATCH reads before barrier
        uint32_t tiles_read = 0;
        if constexpr (read_needed_only) {
            needed_buffer->wait_front(1);
            const volatile tt_l1_ptr uint32_t* mask =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(needed_buffer->get_read_ptr());
            input_buffer.reserve_back(Wt_input);
            for (uint32_t m = 0; m < (Wt_input + 31) / 32; ++m) {
                for (uint32_t bits = mask[m]; bits != 0; bits &= bits - 1) {
                    const uint32_t w = (m << 5) + __builtin_ctz(bits);
                    noc.async_read(
                        input_accessor,
                        input_buffer,
                        input_tile_bytes,
                        {.page_id = h * Wt_input + w, .offset_bytes = 0},
                        {.offset_bytes = w * input_tile_bytes});
                }
            }
            noc.async_read_barrier();
            input_buffer.push_back(Wt_input);
            needed_buffer->pop_front(1);
            tiles_read = Wt_input;
        }
        while (tiles_read < Wt_input) {
            uint32_t batch = (Wt_input - tiles_read < READ_BATCH) ? (Wt_input - tiles_read) : READ_BATCH;
            input_buffer.reserve_back(batch);
            uint32_t l1_offset = 0;
            for (uint32_t b = 0; b < batch; b++) {
                noc.async_read(
                    input_accessor,
                    input_buffer,
                    input_tile_bytes,
                    {.page_id = h * Wt_input + tiles_read + b, .offset_bytes = 0},
                    {.offset_bytes = l1_offset});
                l1_offset += input_tile_bytes;
            }
            noc.async_read_barrier();
            input_buffer.push_back(batch);
            tiles_read += batch;
        }

        // --- Phase 2: Write completed output tiles to DRAM ---
        // Batched: issue WRITE_BATCH writes before flush
        uint32_t tiles_written = 0;
        while (tiles_written < Wt_index) {
            uint32_t batch = (Wt_index - tiles_written < WRITE_BATCH) ? (Wt_index - tiles_written) : WRITE_BATCH;
            // pop_front wraps the read pointer only when a pop lands exactly on the
            // ring end (dataflow_api.h pop contract), and a flat multi-tile read must
            // not cross it: clamp each batch to the remaining distance to the wrap.
            const uint32_t to_wrap = OUT_DFB_DEPTH - out_dfb_pos;
            if (batch > to_wrap) {
                batch = to_wrap;
            }
            output_buffer.wait_front(batch);
            uint32_t l1_offset = 0;
            for (uint32_t b = 0; b < batch; b++) {
                noc.async_write(
                    output_buffer,
                    output_accessor,
                    output_tile_bytes,
                    {.offset_bytes = l1_offset},
                    {.page_id = h * Wt_index + tiles_written + b, .offset_bytes = 0});
                l1_offset += output_tile_bytes;
            }
            // Popping the slot only needs the write off the local NoC, not landed at the
            // destination; completion is claimed once for the whole kernel below.
            noc.async_writes_flushed();
            output_buffer.pop_front(batch);
            tiles_written += batch;
            out_dfb_pos += batch;
            if (out_dfb_pos == OUT_DFB_DEPTH) {
                out_dfb_pos = 0;
            }
        }
    }

    noc.async_write_barrier();
}
