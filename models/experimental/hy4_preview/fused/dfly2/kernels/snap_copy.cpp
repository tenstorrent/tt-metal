// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The DFly2 drafter's selection snapshot (fused/dfly2/state.py Snapshots; spec hy4_specs/dfly2_device_spec.md 3.4
// R2): a copy of the selection table a paired layer's cut just wrote (fused/indexer_scan Cut: uint32 [1 + 8, 2048]
// ROW_MAJOR in DRAM, row 0 the counts, row 1 + u user u's stripe rows) into that layer's snapshot, a DRAM tensor of
// the same shape, on every chip. One data-movement core a chip, page by page through two L1 slots of a buffer of the
// program: a page is read, then written; a slot is read into again only after the write from it has left.
//
// Compile-time args: 0 pages, 1 bytes of a page, 2 the buffer (a CB of two pages), then the TensorAccessorArgs of
// the table and of the snapshot. Runtime args: 0 the table's address, 1 the snapshot's address.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t cb = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(0), page_bytes);
    const auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(1), page_bytes);
    const uint32_t buffer = get_write_ptr(cb);
    for (uint32_t p = 0; p < pages; ++p) {
        const uint32_t slot = buffer + (p & 1) * page_bytes;
        if (p >= 2) {
            noc_async_write_barrier();  // (the write out of this slot two pages ago has left it)
        }
        noc_async_read(src.get_noc_addr(p), slot, page_bytes);
        noc_async_read_barrier();
        noc_async_write(slot, dst.get_noc_addr(p), page_bytes);
    }
    noc_async_write_barrier();
}
