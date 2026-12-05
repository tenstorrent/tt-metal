// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PROVENANCE: derived from qsa_q4/kernels/segment_rows.cpp (B2-QSA P2, NEW file; the original stays the default).
// Change: the indexer's causal / length mask is applied here instead of by a separate ttnn.add(scores, neg_mask)
// program (4.4 us). The mask row is 0 for the first cb columns and the most negative finite bf16 (0xFF7F) beyond, cb =
// number of complete compressed blocks = (P + 1) >> 2 of THIS row's position P; since |score| << 3.4e38 the bf16 sum x
// + NEG is exactly NEG, so the add is a select: columns >= cb are overwritten by 0xFF7F, columns < cb are unchanged
// (the add of +0 only differs for x = -0.0, which the top-k orders the same). P comes from the same u32 [1, 1, 1, 32]
// position row the index_tail kernels read (one 128 B read, appended to the scratch page). Data movement only; one core
// per row; no semaphore, no CB handshake (cb 0 is reserved once and never pushed). Compile-time args:
// TensorAccessorArgs src, dst, positions. Runtime args: 0 src, 1 dst addresses, 2 row, 3 source byte offset, 4 bytes to
// copy, 5 positions address. CB 0: scratch of (bytes + 128) rounded up (bytes must be a multiple of 64).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t row = get_arg_val<uint32_t>(2);
    const uint32_t src_offset = get_arg_val<uint32_t>(3);
    const uint32_t bytes = get_arg_val<uint32_t>(4);
    const uint32_t pos_addr = get_arg_val<uint32_t>(5);
    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);
    const auto pos = TensorAccessor(pos_args, pos_addr);
    const Noc noc;
    CircularBuffer(0).reserve_back(1);
    const uint32_t scratch_l1 = CircularBuffer(0).get_write_ptr();
    const CoreLocalMem<volatile uint32_t> scratch(scratch_l1);
    noc.async_read(src, scratch, bytes, {.page_id = row, .offset_bytes = src_offset}, {});
    noc.async_read(
        pos,
        CoreLocalMem<volatile uint32_t>(scratch_l1 + bytes),
        pos.get_aligned_page_size(),
        {.page_id = 0, .offset_bytes = 0},
        {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const uint32_t width = bytes >> 1;
    const uint32_t complete_blocks = (CoreLocalMem<volatile uint32_t>(scratch_l1 + bytes)[row] + 1) >> 2;
    const CoreLocalMem<volatile uint16_t> scores(scratch_l1);
    for (uint32_t c = complete_blocks; c < width; ++c) {
        scores[c] = 0xFF7F;
    }
    noc.async_write(scratch, dst, bytes, {}, {.page_id = row, .offset_bytes = 0});
    noc.async_write_barrier();
}
