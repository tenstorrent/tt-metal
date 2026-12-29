// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Repeat-local reader for HIGHER-DIM replication on RM interleaved tensors.
//
// Geometry is compile-time so SEQ_REPEAT's per-stick div/mod strength-reduces.
//
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/common/kernels/codegen/sequencers.h"

void kernel_main() {
    const uint32_t num_out_pages = get_arg(args::num_pages);
    const uint32_t out_start_page = get_arg(args::start_id);

    constexpr uint32_t xfer_size = get_arg(args::xfer_size);
    constexpr uint32_t l1_stride = get_arg(args::l1_stride);
    constexpr uint32_t NUM_REPEATS = get_arg(args::num_repeats);
    constexpr uint32_t LOWER_PAGES = get_arg(args::lower_pages);
    constexpr uint32_t REP_DIM_PAGES = get_arg(args::rep_dim_pages);
    constexpr uint32_t BATCH = get_arg(args::batch);

    const auto s = TensorAccessor(tensor::src);

    Noc noc;
    DataflowBuffer cb_in(dfb::out);

    SeqRepeatState seq = seq_repeat_init(out_start_page, NUM_REPEATS, LOWER_PAGES, REP_DIM_PAGES);
    uint32_t pages_left = num_out_pages;

    while (pages_left > 0) {
        uint32_t batch = (pages_left < BATCH) ? pages_left : BATCH;
        cb_in.reserve_back(batch);
        uint32_t l1_offset = 0;

        for (uint32_t t = 0; t < batch; t++) {
            const uint32_t src_page = seq_repeat_next(seq);
            noc.async_read(s, cb_in, xfer_size, {.page_id = src_page, .offset_bytes = 0}, {.offset_bytes = l1_offset});
            l1_offset += l1_stride;
        }
        noc.async_read_barrier();
        cb_in.push_back(batch);
        pages_left -= batch;
    }
}
