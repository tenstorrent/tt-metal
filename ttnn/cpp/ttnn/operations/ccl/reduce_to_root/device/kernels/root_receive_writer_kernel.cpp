// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"

inline void write_data(
    const Noc& noc,
    uint32_t dst_addr_l,
    uint32_t dst_addr_s,
    uint32_t dst_addr_m,
    uint32_t page_bytes,
    uint32_t core_noc_x,
    uint32_t core_noc_y,
    uint32_t cb_int_cb_l,
    uint32_t cb_int_cb_s,
    uint32_t cb_int_cb_m,
    uint32_t onetile,
    uint32_t input_num_tiles) {
    CircularBuffer cb_l(cb_int_cb_l);
    CircularBuffer cb_s(cb_int_cb_s);
    CircularBuffer cb_m(cb_int_cb_m);

    cb_l.wait_front(input_num_tiles);
    noc.async_write(
        cb_l,
        UnicastEndpoint{},
        input_num_tiles * page_bytes,
        {},
        {.noc_x = core_noc_x, .noc_y = core_noc_y, .addr = dst_addr_l});
    cb_l.pop_front(input_num_tiles);

    //  for tensor s
    cb_s.wait_front(onetile);
    noc.async_write(
        cb_s,
        UnicastEndpoint{},
        onetile * page_bytes,
        {},
        {.noc_x = core_noc_x, .noc_y = core_noc_y, .addr = dst_addr_s});
    cb_s.pop_front(onetile);

    // for tensor m
    cb_m.wait_front(onetile);
    noc.async_write(
        cb_m,
        UnicastEndpoint{},
        onetile * page_bytes,
        {},
        {.noc_x = core_noc_x, .noc_y = core_noc_y, .addr = dst_addr_m});
    noc.async_write_barrier();
    cb_m.pop_front(onetile);
}
void kernel_main() {
    uint32_t final_dst_addr_l = get_arg_val<uint32_t>(0);
    uint32_t final_dst_addr_s = get_arg_val<uint32_t>(1);
    uint32_t final_dst_addr_m = get_arg_val<uint32_t>(2);
    const uint32_t core_noc_x = get_arg_val<uint32_t>(3);
    const uint32_t core_noc_y = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_int_cb_l = get_compile_time_arg_val(0);
    constexpr uint32_t cb_int_cb_s = get_compile_time_arg_val(1);
    constexpr uint32_t cb_int_cb_m = get_compile_time_arg_val(2);
    constexpr uint32_t input_num_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(4);

    // receives l, m, s tensors from the compute kernel and writes to the final output buffers
    constexpr uint32_t onetile = 1;
    Noc noc;
    write_data(
        noc,
        final_dst_addr_l,
        final_dst_addr_s,
        final_dst_addr_m,
        page_bytes,
        core_noc_x,
        core_noc_y,
        cb_int_cb_l,
        cb_int_cb_s,
        cb_int_cb_m,
        onetile,
        input_num_tiles);
}
