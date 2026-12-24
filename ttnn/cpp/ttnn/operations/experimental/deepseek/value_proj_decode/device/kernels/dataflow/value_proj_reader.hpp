// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/operations/experimental/deepseek/value_proj_decode/device/kernels/dataflow/common.hpp"

namespace value_proj_decode {

// Weight core, RISCV_1: publishes the resident weights, then the input: this core's head of it, one K slice from each
// of the input's cores, or (VALUE_PROJ_TOKEN_TILES, behind flash_mqa_decode) every head's rows of each token, which the
// attention's tree roots multicast here. REDUCES: then hands compute the chips' groups once all have landed.
inline void run_reader(uint32_t arg) {
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_w_uv = get_named_compile_time_arg_val("cb_w_uv");
    constexpr uint32_t cb_w_o = get_named_compile_time_arg_val("cb_w_o");
    constexpr uint32_t k_uv = get_named_compile_time_arg_val("k_uv");
    constexpr uint32_t k_o = get_named_compile_time_arg_val("k_o");

    cb_push_back(cb_w_uv, k_uv * get_named_compile_time_arg_val("uv_n"));
    cb_push_back(cb_w_o, k_o * get_named_compile_time_arg_val("o_n"));

#ifdef VALUE_PROJ_TOKEN_TILES
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t first_token_sem = get_named_compile_time_arg_val("token_sem");
    for (uint32_t t = 0; t < tokens; ++t) {
        noc_semaphore_wait(sem_ptr(get_semaphore(first_token_sem + t)), 1);
        cb_push_back(cb_a, k_uv);
    }
#else
    constexpr uint32_t a_cores = get_named_compile_time_arg_val("a_cores");
    constexpr uint32_t slice_bytes = get_named_compile_time_arg_val("a_k_tiles") * get_tile_size(cb_a);
    const uint32_t in_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t head = get_arg_val<uint32_t>(arg++);
    cb_reserve_back(cb_a, k_uv);
    uint32_t dst = get_write_ptr(cb_a);
    for (uint32_t s = 0; s < a_cores; ++s) {
        const uint32_t x = get_arg_val<uint32_t>(arg++);
        const uint32_t y = get_arg_val<uint32_t>(arg++);
        noc_async_read(get_noc_addr(x, y, in_addr + head * slice_bytes), dst, slice_bytes);
        dst += slice_bytes;
    }
    noc_async_read_barrier();
    cb_push_back(cb_a, k_uv);
#endif

#ifdef REDUCES
    constexpr uint32_t cb_parts = get_named_compile_time_arg_val("cb_parts");
    constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
    constexpr uint32_t ring_size = get_named_compile_time_arg_val("ring_size");
    constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
    const uint32_t even = get_arg_val<uint32_t>(arg++);
    const uint32_t odd = get_arg_val<uint32_t>(arg++);
    const auto step = next_step(get_arg_val<uint32_t>(arg++));

    noc_semaphore_wait_min(sem_ptr(step.half ? odd : even), step.arrivals(ring_size));
    cb_reserve_back(cb_meta, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta)) = step.half;
    cb_push_back(cb_meta, 1);
    cb_push_back(cb_parts, (step.half + 1) * ring_size * group_tiles);
#endif
}

}  // namespace value_proj_decode
