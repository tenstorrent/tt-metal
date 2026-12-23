// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
// Writes the final l, s and m tiles to this core's shards of the output tensors.

#include <cstdint>
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_l_tiles = get_arg(args::num_l_tiles);
    constexpr uint32_t page_bytes = get_arg(args::page_bytes);

    Noc noc;
    DataflowBuffer out_l_dfb(dfb::out_l);
    DataflowBuffer out_s_dfb(dfb::out_s);
    DataflowBuffer out_m_dfb(dfb::out_m);
    const LocalTensorAccessor<uint32_t> output_l(tensor::output_l);
    const LocalTensorAccessor<uint32_t> output_s(tensor::output_s);
    const LocalTensorAccessor<uint32_t> output_m(tensor::output_m);

    out_l_dfb.wait_front(num_l_tiles);
    noc.async_write(out_l_dfb, output_l, num_l_tiles * page_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    out_s_dfb.wait_front(1);
    noc.async_write(out_s_dfb, output_s, page_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    out_m_dfb.wait_front(1);
    noc.async_write(out_m_dfb, output_m, page_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_write_barrier();
    out_l_dfb.pop_front(num_l_tiles);
    out_s_dfb.pop_front(1);
    out_m_dfb.pop_front(1);
}
