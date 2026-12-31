// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of writer_unary_interleaved_start_id.cpp (reduction op copy). The output CB index → dfb:: binding,
// the destination TensorAccessor → tensor:: binding (dst_addr runtime arg gone), count/start → named RTAs.
// One wait / pop covers one share of the ring: one entry, or a block with one entry from every compute thread.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);

    Noc noc;
    DataflowBuffer cb(dfb::out);

    // QSR: read entry size from the DFB object; the legacy get_local_cb_interface().fifo_page_size is stale for
    // Metal-2.0 DFBs.
    const uint32_t page_bytes = cb.get_entry_size();

    const auto s = TensorAccessor(tensor::output);

    // The entries of a share are stride_bytes apart. The last share may hold padding entries past the last page.
    const uint32_t share = cb.get_consumer_share();
    const uint32_t stride_bytes = page_bytes * cb.get_consumer_stride_tiles();
    const uint32_t end_id = start_id + num_pages;
    for (uint32_t i = start_id; i < end_id; i += share) {
        cb.wait_front(share);
        for (uint32_t k = 0; k < share && i + k < end_id; ++k) {
            noc.async_write(cb, s, page_bytes, {.offset_bytes = k * stride_bytes}, {.page_id = i + k});
        }
        noc.async_writes_flushed();
        cb.pop_front(share);
    }
    noc.async_write_barrier();
}
