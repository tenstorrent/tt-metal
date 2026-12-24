// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/common.hpp"

// Sender core, RISCV_1: this chip's own copy of its link's groups to the reducer cores.
void kernel_main() {
    constexpr uint32_t cb_o_stage = get_named_compile_time_arg_val("cb_o_stage");
    constexpr uint32_t link_cores = get_named_compile_time_arg_val("link_cores");
    constexpr uint32_t reducers = get_named_compile_time_arg_val("reducers_per_link");
    constexpr uint32_t group_bytes = get_named_compile_time_arg_val("group_bytes");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t ring_index = get_named_compile_time_arg_val("ring_index");

    const uint32_t scratch = get_arg_val<uint32_t>(0);
    const uint32_t even = get_arg_val<uint32_t>(1);
    const uint32_t odd = get_arg_val<uint32_t>(2);
    const auto step = value_proj_decode::next_step(get_arg_val<uint32_t>(3));
    const uint32_t slot = scratch + (step.half * ring_size + ring_index) * group_bytes;
    const uint32_t sem = step.half ? odd : even;

    noc_semaphore_wait_min(
        value_proj_decode::sem_ptr(get_semaphore(get_named_compile_time_arg_val("link_sem"))), link_cores);
    const uint32_t src = get_read_ptr(cb_o_stage);
    for (uint32_t r = 0; r < reducers; ++r) {
        const uint32_t x = get_arg_val<uint32_t>(4 + 2 * r);
        const uint32_t y = get_arg_val<uint32_t>(5 + 2 * r);
        noc_async_write(src + r * group_bytes, get_noc_addr(x, y, slot), group_bytes);
        noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
