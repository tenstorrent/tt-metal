// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute-core trivial consumer (BRISC): wait_front / [optional hold DELAY cycles, emulating mm1 holding the
// slot] / [check cores: copy the block to DRAM] / pop_front, once per round.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "xs_common.hpp"

using namespace xs;

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t DELAY = get_named_compile_time_arg_val("consumer_delay_cycles");
    Table table;
    table.load();
    const uint32_t check = get_arg_val<uint32_t>(0);
    const uint32_t out_tile0 = get_arg_val<uint32_t>(1);
    CircularBuffer cb_x(cb_x_id);
    const uint32_t tile_bytes = get_tile_size(cb_x_id);
    const auto out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t n_rounds = table.rounds();
    for (uint32_t t = 0; t < n_rounds; ++t) {
        cb_x.wait_front(XBLK);
        if constexpr (DELAY > 0) {
            riscv_wait(DELAY);
        }
        if (check) {
            const uint32_t l1 = cb_x.get_read_ptr();
            for (uint32_t i = 0; i < XBLK; ++i) {
                noc_async_write(l1 + i * tile_bytes, out.get_noc_addr(out_tile0 + t * XBLK + i), tile_bytes);
            }
            noc_async_write_barrier();
        }
        cb_x.pop_front(XBLK);
    }
}
