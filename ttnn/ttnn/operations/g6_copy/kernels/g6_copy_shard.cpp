// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// copy_shard: the source is an L1-sharded tensor, so this core's shard is ALREADY in its L1, in the
// CB the host backs on the source buffer (cb_descriptor_from_sharded_tensor, zero-copy). No NoC
// fetch of the source. The same source is built twice per core (NCRISC on NoC0 and BRISC on NoC1),
// each moving its own half of the shard's pages (RT args), so both NoCs issue in parallel.
//
// DST_MODE (compile-time):
//   DST_LOCAL_SHARD (0) — the destination has the source's memory config: its shard sits at the same
//       place on the same core, in the CB backed on the destination buffer. One self-aimed L1 -> L1
//       read (kernel-lib local_addr) of this RISC's byte range, then one barrier.
//   DST_PAGES (1) — the destination is interleaved: the shard holds the contiguous page range
//       [first_page, first_page + num_pages) of the tensor (height sharded), and each page is written
//       to its interleaved home through the destination TensorAccessor; one write barrier.
//
// Compile-time args: 0 DST_MODE, 1 cb_source_shard, 2 cb_destination_shard (DST_LOCAL_SHARD only),
//                    3 source page stride in L1 (bytes), 4 bytes per page written (DST_PAGES),
//                    5.. TensorAccessorArgs of the destination.
// Common RT args: 0 destination buffer address (DST_PAGES).
// RT args: DST_LOCAL_SHARD — 0 byte offset in the shard, 1 bytes.
//          DST_PAGES       — 0 first slot in the shard, 1 first page of the tensor, 2 pages.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

constexpr uint32_t DST_LOCAL_SHARD = 0;
constexpr uint32_t DST_PAGES = 1;

void kernel_main() {
    constexpr uint32_t dst_mode = get_compile_time_arg_val(0);
    constexpr uint32_t cb_source_shard = get_compile_time_arg_val(1);
    constexpr uint32_t cb_destination_shard = get_compile_time_arg_val(2);
    constexpr uint32_t src_page_stride = get_compile_time_arg_val(3);
    constexpr uint32_t write_page_bytes = get_compile_time_arg_val(4);
    [[maybe_unused]] constexpr auto dst_args = TensorAccessorArgs<5>();

    const uint32_t src_base = get_read_ptr(cb_source_shard);

    if constexpr (dst_mode == DST_LOCAL_SHARD) {
        const uint32_t offset = get_arg_val<uint32_t>(0);
        const uint32_t bytes = get_arg_val<uint32_t>(1);
        if (bytes == 0) {
            return;
        }
        Noc noc;
        UnicastEndpoint self_ep;
        noc.async_read(
            self_ep,
            CoreLocalMem<uint32_t>(get_write_ptr(cb_destination_shard) + offset),
            bytes,
            dataflow_kernel_lib::local_addr(src_base + offset, noc.get_noc_id()),
            {});
        noc.async_read_barrier();
    } else {
        const uint32_t first_slot = get_arg_val<uint32_t>(0);
        const uint32_t first_page = get_arg_val<uint32_t>(1);
        const uint32_t num_pages = get_arg_val<uint32_t>(2);
        if (num_pages == 0) {
            return;
        }
        const auto dst = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(0));
        uint32_t l1_addr = src_base + first_slot * src_page_stride;
        for (uint32_t i = 0; i < num_pages; ++i) {
            noc_async_write(l1_addr, dst.get_noc_addr(first_page + i), write_page_bytes);
            l1_addr += src_page_stride;
        }
        // The acks prove the bytes are in the destination before the next program reads them.
        noc_async_write_barrier();
    }
}
