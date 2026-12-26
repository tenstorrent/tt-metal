// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Data movement for sfpu_probe_compute.cpp, one core. READ: tiles of A (and B when BINARY) into cb_a (cb_b), one at a
// time; else the output tiles from cb_out to the output tensor.
// Compile-time args: READ, BINARY, then the tensor accessor args of A, B (reader) or of the output (writer).
// Runtime args: A and B addresses (reader) or the output address (writer), tiles.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr bool READ = get_compile_time_arg_val(0) != 0;
    constexpr bool BINARY = get_compile_time_arg_val(1) != 0;
    Noc noc;
    if constexpr (READ) {
        const uint32_t a_addr = get_arg_val<uint32_t>(0);
        const uint32_t b_addr = get_arg_val<uint32_t>(1);
        const uint32_t tiles = get_arg_val<uint32_t>(2);
        constexpr auto a_args = TensorAccessorArgs<2>();
        constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto a = TensorAccessor(a_args, a_addr);
        const auto b = TensorAccessor(b_args, b_addr);
        DataflowBuffer a_buf(0);
        DataflowBuffer b_buf(1);
        const uint32_t bytes = a_buf.get_entry_size();
        for (uint32_t i = 0; i < tiles; ++i) {
            a_buf.reserve_back(1);
            noc.async_read(a, a_buf, bytes, {.page_id = i}, {.offset_bytes = 0});
            if constexpr (BINARY) {
                b_buf.reserve_back(1);
                noc.async_read(b, b_buf, bytes, {.page_id = i}, {.offset_bytes = 0});
            }
            noc.async_read_barrier();
            a_buf.push_back(1);
            if constexpr (BINARY) {
                b_buf.push_back(1);
            }
        }
    } else {
        const uint32_t o_addr = get_arg_val<uint32_t>(0);
        const uint32_t tiles = get_arg_val<uint32_t>(1);
        constexpr auto o_args = TensorAccessorArgs<2>();
        const auto o = TensorAccessor(o_args, o_addr);
        DataflowBuffer o_buf(16);
        const uint32_t bytes = o_buf.get_entry_size();
        for (uint32_t i = 0; i < tiles; ++i) {
            o_buf.wait_front(1);
            noc.async_write(o_buf, o, bytes, {}, {.page_id = i});
            noc.async_writes_flushed();
            o_buf.pop_front(1);
        }
        noc.async_write_barrier();
    }
}
