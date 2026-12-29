// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t total_size_bytes = get_arg(args::total_size_bytes);

    Noc noc;
    const LocalTensorAccessor<uint8_t> src(tensor::src);
    const LocalTensorAccessor<uint8_t> dst(tensor::dst);

    // dst - src comes from the bound shard addresses so a program-cache hit with new buffers stays correct.
    const uint32_t chunk_size_bytes = dst.local_mem() - src.local_mem();
    // The host rejects a zero chunk on every call; with it the loop below would never finish.
    ASSERT(chunk_size_bytes != 0);

    // Copy from the top of src to the top of dst (backwards) in chunk_size_bytes chunks, remainder last.
    uint32_t offset = total_size_bytes;
    while (offset > 0) {
        const uint32_t bytes = offset > chunk_size_bytes ? chunk_size_bytes : offset;
        offset -= bytes;
        noc.async_read(src, dst, bytes, {.offset_bytes = offset}, {.offset_bytes = offset});
        noc.async_read_barrier();
    }
}
