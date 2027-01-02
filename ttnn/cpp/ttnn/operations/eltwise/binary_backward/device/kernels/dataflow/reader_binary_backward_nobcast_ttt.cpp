// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Fork of ternary_reader_nobcast_ttt.cpp with per-slot LOAD_{INPUT,OTHER}_OPERAND guards.
// Partial-mask callers skip the load for the operand whose grad chain is elided (mul_bw / div_bw).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#ifndef LOAD_INPUT_OPERAND
#define LOAD_INPUT_OPERAND 1
#endif
#ifndef LOAD_OTHER_OPERAND
#define LOAD_OTHER_OPERAND 1
#endif

void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t start_id = get_arg(args::start_id);

    Noc noc;
    DataflowBuffer dfb0(dfb::grad_out);
    const uint32_t tile_bytes_0 = dfb0.get_entry_size();
    const auto s0 = TensorAccessor(tensor::grad_output);
#if LOAD_INPUT_OPERAND
    DataflowBuffer dfb1(dfb::input);
    const uint32_t tile_bytes_1 = dfb1.get_entry_size();
    const auto s1 = TensorAccessor(tensor::input);
#endif
#if LOAD_OTHER_OPERAND
    DataflowBuffer dfb2(dfb::other);
    const uint32_t tile_bytes_2 = dfb2.get_entry_size();
    const auto s2 = TensorAccessor(tensor::other);
#endif
    constexpr uint32_t onetile = 1;

    for (uint32_t tile_id = start_id; tile_id < start_id + num_tiles; tile_id++) {
        dfb0.reserve_back(onetile);
        noc.async_read(s0, dfb0, tile_bytes_0, {.page_id = tile_id}, {.offset_bytes = 0});
#if LOAD_INPUT_OPERAND
        dfb1.reserve_back(onetile);
        noc.async_read(s1, dfb1, tile_bytes_1, {.page_id = tile_id}, {.offset_bytes = 0});
#endif
#if LOAD_OTHER_OPERAND
        dfb2.reserve_back(onetile);
        noc.async_read(s2, dfb2, tile_bytes_2, {.page_id = tile_id}, {.offset_bytes = 0});
#endif
        noc.async_read_barrier();

        dfb0.push_back(onetile);
#if LOAD_INPUT_OPERAND
        dfb1.push_back(onetile);
#endif
#if LOAD_OTHER_OPERAND
        dfb2.push_back(onetile);
#endif
    }
}
