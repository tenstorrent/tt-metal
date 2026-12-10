// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader for repeat_interleave on RM interleaved tensors.
//
// Source-page addressing is the shared SEQ_REPEAT_INTERLEAVE sequencer, the same one the unified
// tile reader selects. This kernel exists for the transport loop, not the mapping: an RM slot is a
// whole stick, so the read is stick_size bytes out of a page whose pitch is the buffer's aligned
// page size, whereas the unified reader transfers the whole page.
//
// Valid only when the interleaved dim is a whole-stick (outer or H) dim. The last (W, within-stick)
// dim needs a different addressing scheme that no sequencer implements.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

#include "ttnn/operations/data_movement/common/kernels/codegen/sequencers.h"

void kernel_main() {
    const uint32_t num_out_pages = get_arg(args::num_pages);
    const uint32_t out_start_page = get_arg(args::start_id);

    constexpr uint32_t stick_size = get_arg(args::stick_size);
    constexpr uint32_t l1_slot_stride = get_arg(args::l1_slot_stride);
    constexpr uint32_t NUM_REPEATS = get_arg(args::num_repeats);
    constexpr uint32_t LOWER_PAGES = get_arg(args::lower_pages);
    constexpr uint32_t REP_DIM_PAGES = get_arg(args::rep_dim_pages);
    constexpr uint32_t BATCH = get_arg(args::batch);

    const auto s = TensorAccessor(tensor::src);

    Noc noc;
    DataflowBuffer cb_in(dfb::out);

    auto seq = seq_repeat_interleave_init(out_start_page, NUM_REPEATS, LOWER_PAGES, REP_DIM_PAGES);

    uint32_t pages_left = num_out_pages;

    while (pages_left > 0) {
        uint32_t batch = (pages_left < BATCH) ? pages_left : BATCH;
        cb_in.reserve_back(batch);
        uint32_t l1_offset = 0;

        for (uint32_t t = 0; t < batch; t++) {
            const uint32_t src_page = seq_repeat_interleave_next(seq);
            noc.async_read(s, cb_in, stick_size, {.page_id = src_page, .offset_bytes = 0}, {.offset_bytes = l1_offset});
            l1_offset += l1_slot_stride;
        }
        noc.async_read_barrier();
        cb_in.push_back(batch);
        pages_left -= batch;
    }
}
