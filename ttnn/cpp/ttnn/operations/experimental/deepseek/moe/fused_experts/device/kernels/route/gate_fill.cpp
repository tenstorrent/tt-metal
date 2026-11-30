// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

// persistent_moe_request's gate-cache fill (RISCV_0 of a route_decode partial core): while the request waits for
// the MoE, this core copies its shard of the next layer's gate -- column `col`'s tiles [part * k_slice, +k_slice) --
// from DRAM into its shard of the L1 gate cache, where the next layer's route_decode multiplies it in place.
//
// With the router fused into the request, this core's matmul reads the cache first: the fill waits for its reader's
// go (sem_go; kNoWait: none).
//
// Compile-time args: 0: k_slice   1: num_cols   2: tile_bytes   3: sem_go   4+: TensorAccessorArgs(source gate)
// Runtime args: 0: source gate address   1: cache address (this core's shard)   2: col   3: part

void kernel_main() {
    constexpr uint32_t k_slice = get_compile_time_arg_val(0);
    constexpr uint32_t num_cols = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t sem_go = get_compile_time_arg_val(3);
    constexpr uint32_t kNoWait = 0xFFFFFFFFu;
    constexpr auto gate_args = TensorAccessorArgs<4>();

    const auto gate = TensorAccessor(gate_args, get_arg_val<uint32_t>(0));
    const uint32_t cache = get_arg_val<uint32_t>(1);
    const uint32_t col = get_arg_val<uint32_t>(2);
    const uint32_t part = get_arg_val<uint32_t>(3);
    if constexpr (sem_go != kNoWait) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_go)), 1);
    }
    DeviceZoneScopedN("ROUTE_GATE_FILL");
    for (uint32_t t = 0; t < k_slice; ++t) {
        noc_async_read_tile((part * k_slice + t) * num_cols + col, gate, cache + t * tile_bytes);
    }
    noc_async_read_barrier();
}
