// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Two-input non-width reader: alternates blocks of sticks from each input in output order.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/common/kernels/codegen/sequencers.h"

void kernel_main() {
    uint32_t num_sticks = get_arg(args::num_sticks);
    const uint32_t start_tensor = get_arg(args::start_tensor);
    const uint32_t start_tensor_id = get_arg(args::start_tensor_id);

    constexpr uint32_t BATCH = get_arg(args::batch);
    constexpr uint32_t ppb_0 = get_arg(args::ppb_0);
    constexpr uint32_t ppb_1 = get_arg(args::ppb_1);
    constexpr uint32_t CB_PAGE_SIZE = get_arg(args::out_page_size);
    // DRAM and L1 pages have different alignment, so each accessor keeps its own buffer's pitch.
    constexpr uint32_t IN0_PAGE_SIZE = decltype(tensor::in0)::args_t::AlignedPageSize;
    constexpr uint32_t IN1_PAGE_SIZE = decltype(tensor::in1)::args_t::AlignedPageSize;

    SeqConcatState seq = seq_concat_init(
        start_tensor, start_tensor_id, get_arg(args::page_id_0), get_arg(args::page_id_1), ppb_0, ppb_1);

    const auto s0 = TensorAccessor(tensor::in0);
    const auto s1 = TensorAccessor(tensor::in1);

    Noc noc;
    DataflowBuffer input_cb(dfb::out);

    uint32_t sticks_left = num_sticks;

    while (sticks_left > 0) {
        uint32_t batch = (sticks_left < BATCH) ? sticks_left : BATCH;
        input_cb.reserve_back(batch);
        uint32_t l1_offset = 0;

        for (uint32_t t = 0; t < batch; t++) {
            const bool from_first = seq.curr_tensor == 0;
            const uint32_t stick_id = seq_concat_next(seq);
            if (from_first) {
                noc.async_read(s0, input_cb, IN0_PAGE_SIZE, {.page_id = stick_id}, {.offset_bytes = l1_offset});
            } else {
                noc.async_read(s1, input_cb, IN1_PAGE_SIZE, {.page_id = stick_id}, {.offset_bytes = l1_offset});
            }
            l1_offset += CB_PAGE_SIZE;
        }
        noc.async_read_barrier();
        input_cb.push_back(batch);
        sticks_left -= batch;
    }
}
