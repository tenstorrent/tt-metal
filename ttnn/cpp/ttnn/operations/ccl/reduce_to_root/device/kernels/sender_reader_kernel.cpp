// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
// Gathers this core's l, s and m tiles into the packet the sender writer ships.

#include <cstdint>
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t page_bytes = get_arg(args::page_bytes);
    constexpr uint32_t l_bytes = get_arg(args::num_l_tiles) * page_bytes;

    Noc noc;
    DataflowBuffer packet_dfb(dfb::packet);
    const LocalTensorAccessor<uint32_t> input_l(tensor::input_l);
    const LocalTensorAccessor<uint32_t> input_s(tensor::input_s);
    const LocalTensorAccessor<uint32_t> input_m(tensor::input_m);

    packet_dfb.reserve_back(1);
    noc.async_read(input_l, packet_dfb, l_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(input_s, packet_dfb, page_bytes, {.offset_bytes = 0}, {.offset_bytes = l_bytes});
    noc.async_read(input_m, packet_dfb, page_bytes, {.offset_bytes = 0}, {.offset_bytes = l_bytes + page_bytes});
    noc.async_read_barrier();
    packet_dfb.push_back(1);
}
