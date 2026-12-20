// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// eltwise_kernel.patch_rows: copies the tiles of src [.., Rs, C] (row-tiles 0 .. N0-1 to dst row-tiles D0 ..,
// row-tiles N0 .. to D1 ..) into an existing dst [.., Rd, C] in place (same dtype, tiled, interleaved). Per position
// p = rt * Ct + c of src (dealt over the cores as _plan). Data movement only, one RISC.
// ROW_BLOCK_TILES (eltwise_kernel.patch_row_blocks): src row-tile rt to dst row-tile
// ROW_BLOCK_STARTS[rt / ROW_BLOCK_TILES] + rt % ROW_BLOCK_TILES instead (N0, D0, D1 unused).
// D_SPLIT: dst held as two row parts (split_pages.hpp; the second part's address is common arg 2).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "split_pages.hpp"
#include "work_split.hpp"

#ifndef D_SPLIT
#define D_SPLIT 0
#endif

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const auto [start_pos, num_pos] = core_work();

    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t N0 = get_compile_time_arg_val(2);
    constexpr uint32_t D0 = get_compile_time_arg_val(3);
    constexpr uint32_t D1 = get_compile_time_arg_val(4);
    constexpr uint32_t BATCH = get_compile_time_arg_val(5);
    constexpr auto s_args = TensorAccessorArgs<6>();
    constexpr auto d_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto s_src = TensorAccessor(s_args, src_addr);
    const auto s_dst = TensorAccessor(d_args, dst_addr);
    const auto s_dst_hi = TensorAccessor(d_args, D_SPLIT ? get_common_arg_val<uint32_t>(2) : dst_addr);
    const uint32_t page = get_local_cb_interface(cb).fifo_page_size;

    Noc noc;
    CircularBuffer cbuf(cb);
    cbuf.reserve_back(BATCH);
    const uint32_t end = start_pos + num_pos;
    for (uint32_t p0 = start_pos; p0 < end; p0 += BATCH) {
        const uint32_t nb = end - p0 < BATCH ? end - p0 : BATCH;
        for (uint32_t i = 0; i < nb; ++i) {
            noc.async_read(s_src, cbuf, page, {.page_id = p0 + i}, {.offset_bytes = i * page});
        }
        noc.async_read_barrier();
        for (uint32_t i = 0; i < nb; ++i) {
            const uint32_t p = p0 + i;
            const uint32_t rt = p / Ct;
            const uint32_t c = p - rt * Ct;
#ifdef ROW_BLOCK_TILES
            constexpr uint32_t starts[] = {ROW_BLOCK_STARTS};
            const uint32_t drt = starts[rt / ROW_BLOCK_TILES] + rt % ROW_BLOCK_TILES;
#else
            const uint32_t drt = rt < N0 ? D0 + rt : D1 + (rt - N0);
#endif
            uint32_t dp = drt * Ct + c;
            const auto& dst = split_part<D_SPLIT>(s_dst, s_dst_hi, dp);
            noc.async_write(cbuf, dst, page, {.offset_bytes = i * page}, {.page_id = dp});
        }
        noc.async_write_barrier();
    }
}
