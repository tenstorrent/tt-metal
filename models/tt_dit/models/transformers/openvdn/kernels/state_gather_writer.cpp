// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for state_gather_compute.cpp: the unit's 16 tiles, bf16 hi parts (cb_out) and lo parts (cb_out_lo), to two
// `[F, h, 128, 128]` bf16 tensors (unit t h + head, pages 16 unit ..).
//
// Compile-time args: the tensor accessor args of the hi and the lo parts. Common runtime args:
// their addresses. Runtime args: unit.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_out_lo = 17;
constexpr uint32_t TILES = 16;
}  // namespace

void kernel_main() {
    const uint32_t state_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lo_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t unit = get_arg_val<uint32_t>(0);
    constexpr auto state_args = TensorAccessorArgs<0>();
    constexpr auto lo_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer out(cb_out);
    DataflowBuffer out_lo(cb_out_lo);
    const auto state = TensorAccessor(state_args, state_addr);
    const auto lo = TensorAccessor(lo_args, lo_addr);
    const uint32_t bytes = out.get_entry_size();
    for (uint32_t i = 0; i < TILES; ++i) {
        out.wait_front(1);
        noc.async_write(out, state, bytes, {}, {.page_id = unit * TILES + i});
        out_lo.wait_front(1);
        noc.async_write(out_lo, lo, bytes, {}, {.page_id = unit * TILES + i});
        noc.async_writes_flushed();
        out.pop_front(1);
        out_lo.pop_front(1);
    }
    noc.async_write_barrier();
}
