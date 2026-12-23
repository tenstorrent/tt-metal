// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include <cstdint>
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    ///////////////////////////////////////////////////
    // COMPILE TIME ARGS
    ///////////////////////////////////////////////////
    constexpr uint32_t input_page_size = get_arg(args::input_page_size);
    constexpr uint32_t cb_page_size = get_arg(args::cb_page_size);

    constexpr uint32_t inputs_per_cb_page = cb_page_size / input_page_size;

    static_assert(cb_page_size % input_page_size == 0);

    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    uint32_t input_page_id_start = get_arg(args::input_page_id_start);
    uint32_t input_page_id_end = get_arg(args::input_page_id_end);

    auto tensor0_addrgen = TensorAccessor(tensor::input);

    Noc noc_obj;
    DataflowBuffer dfb0(dfb::in0);

    for (uint32_t page_id = input_page_id_start; page_id < input_page_id_end;) {
        dfb0.reserve_back(1);
        uint32_t l1_write_addr = dfb0.get_write_ptr();

        // fill CB page
        for (uint32_t input = 0; input < inputs_per_cb_page; input++) {
            if (page_id + input >= input_page_id_end) [[unlikely]] {
                break;
            }
            auto cb_input_page = l1_write_addr + input * input_page_size;
            noc_obj.async_read(
                tensor0_addrgen,
                CoreLocalMem<uint8_t>(cb_input_page),
                input_page_size,
                {.page_id = page_id + input},
                {});
        }
        page_id += inputs_per_cb_page;
        noc_obj.async_read_barrier();
        dfb0.push_back(1);
    }
}
