// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace {

template <uint32_t source_slices_per_row, uint32_t output_slices_per_row, uint32_t slice_bytes>
FORCE_INLINE void copy_row_to_scratch(DataflowBuffer& src_cb, DataflowBuffer& scratch_cb, const Noc& noc) {
    static_assert(source_slices_per_row == 64 || source_slices_per_row == 128);
    static_assert(output_slices_per_row >= 1 && output_slices_per_row <= source_slices_per_row);
    constexpr uint32_t transfer_bytes = slice_bytes;
    static_assert(transfer_bytes <= NOC_MAX_BURST_SIZE);

    const uint32_t src_base = src_cb.get_read_ptr();
    const uint32_t dst_base = scratch_cb.get_write_ptr();
    const uint32_t noc_id = noc.get_noc_id();
    const auto local_src = [noc_id](uint32_t addr) {
        return noc_traits_t<UnicastEndpoint>::src_args_type{
            .noc_x = static_cast<uint32_t>(my_x[noc_id]), .noc_y = static_cast<uint32_t>(my_y[noc_id]), .addr = addr};
    };

    noc.set_async_read_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
        UnicastEndpoint{}, transfer_bytes, local_src(src_base));

    for (uint32_t dst_slice = 0; dst_slice < output_slices_per_row; ++dst_slice) {
        // pack_untilize emits 16-element slices in face-pair order:
        // [top-left, bottom-left, top-right, bottom-right] for each tile column.
        const uint32_t tile_col = dst_slice >> 2;
        const uint32_t face_col = dst_slice & 0x1;
        const uint32_t face_row_offset = (dst_slice & 0x2) ? source_slices_per_row / 2 : 0;
        const uint32_t src_slice = (2 * tile_col) + face_col + face_row_offset;
        const uint32_t src_addr = src_base + src_slice * slice_bytes;
        const uint32_t dst_addr = dst_base + dst_slice * slice_bytes;
        noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(dst_addr),
            transfer_bytes,
            local_src(src_addr),
            {.offset_bytes = 0});
    }
    noc.async_read_barrier();
}

template <
    uint32_t source_slices_per_row,
    uint32_t output_slices_per_row,
    uint32_t slice_bytes,
    typename TensorAccessorT>
FORCE_INLINE void issue_reordered_row_write(
    DataflowBuffer& src_cb,
    DataflowBuffer& scratch_cb,
    const Noc& noc,
    const TensorAccessorT& tensor,
    uint32_t row,
    uint32_t row_bytes) {
    src_cb.wait_front(1);
    scratch_cb.reserve_back(1);
    copy_row_to_scratch<source_slices_per_row, output_slices_per_row, slice_bytes>(src_cb, scratch_cb, noc);
    src_cb.pop_front(1);

    scratch_cb.push_back(1);
    scratch_cb.wait_front(1);
    noc.async_write(scratch_cb, tensor, row_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
}

template <typename TensorAccessorT>
FORCE_INLINE void issue_contiguous_row_write(
    DataflowBuffer& src_cb, const Noc& noc, const TensorAccessorT& tensor, uint32_t row, uint32_t row_bytes) {
    src_cb.wait_front(1);
    noc.async_write(src_cb, tensor, row_bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = 0});
}

template <
    uint32_t source_slices_per_row,
    uint32_t output_slices_per_row,
    uint32_t slice_bytes,
    typename TensorAccessorT>
FORCE_INLINE void write_row_indices(
    DataflowBuffer& indices_cb,
    DataflowBuffer& indices_scratch_cb,
    const Noc& noc,
    const TensorAccessorT& indices,
    uint32_t row,
    uint32_t row_bytes) {
    if constexpr (source_slices_per_row == 32) {
        issue_contiguous_row_write(indices_cb, noc, indices, row, row_bytes);
        noc.async_writes_flushed();
        indices_cb.pop_front(1);
    } else {
        issue_reordered_row_write<source_slices_per_row, output_slices_per_row, slice_bytes>(
            indices_cb, indices_scratch_cb, noc, indices, row, row_bytes);
        noc.async_writes_flushed();
        indices_scratch_cb.pop_front(1);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t start_row = get_arg(args::start_row);
    const uint32_t num_rows = get_arg(args::num_rows);
    constexpr bool row_split = ROW_SPLIT;
#if ROW_SPLIT
    const bool has_split = get_arg(args::has_split) != 0;
    const bool second_half = get_arg(args::second_half) != 0;
    // The second half ships its survivor to the first, which merges it and writes the row.
    const bool receives_survivor = has_split && !second_half;
    const bool sends_survivor = has_split && second_half;
    const uint32_t partner_noc_x = get_arg(args::partner_noc_x);
    const uint32_t partner_noc_y = get_arg(args::partner_noc_y);
    const uint32_t split_row = get_arg(args::split_row);
#else
    constexpr bool has_split = false;
    constexpr uint32_t split_row = 0;
#endif

    constexpr uint32_t indices_page_bytes = get_arg(args::indices_row_bytes);
    constexpr uint32_t source_slices_per_row = get_arg(args::source_slices_per_row);
    constexpr uint32_t output_slices_per_row = get_arg(args::output_slices_per_row);
    constexpr uint32_t indices_slice_bytes = get_arg(args::indices_slice_bytes);

    const auto indices = TensorAccessor(tensor::indices);
    DataflowBuffer indices_cb(dfb::indices);
    // K' 512 writes the packed row as it is and binds no reorder scratch; its (unused) handle names the indices.
    constexpr uint32_t indices_scratch_id = source_slices_per_row != 32
                                                ? static_cast<uint32_t>(*dfb::get_token_if_present<"indices_scratch">())
                                                : static_cast<uint32_t>(dfb::indices);
    DataflowBuffer indices_scratch_cb(indices_scratch_id);
    Noc noc;
#if ROW_SPLIT
    constexpr uint32_t survivor_tiles = get_arg(args::survivor_tiles);
    constexpr uint32_t survivor_bytes = get_arg(args::survivor_bytes);
    DataflowBuffer landing_cb(dfb::landing);
    DataflowBuffer send_cb(dfb::send);
    Semaphore<> credit_sem(sem::credit);
    Semaphore<> data_sem(sem::data);
    // The landing buffer is one survivor entry set cycled whole, so its base is the same address on every core --
    // every DFB here is placed over the whole grid, so each core gets the same layout.
    const uint32_t landing_base = landing_cb.get_write_ptr();
#endif

    const uint32_t num_whole_rows = has_split ? num_rows - 1 : num_rows;
    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const bool is_split = has_split && local_row == num_whole_rows;
        const uint32_t row = is_split ? split_row : start_row + local_row;

#if ROW_SPLIT
        if (is_split && receives_survivor) {
            // The slot is free once the compute has consumed it: tell the partner to write.
            landing_cb.reserve_back(survivor_tiles);
            credit_sem.up(noc, partner_noc_x, partner_noc_y, 1);
            // The partner increments data_sem only after its write is drained, so the slot is complete here.
            data_sem.wait_min(1);
            landing_cb.push_back(survivor_tiles);
        }

        if (is_split && sends_survivor) {
            credit_sem.wait_min(1);
            send_cb.wait_front(survivor_tiles);
            noc.async_write(
                send_cb,
                UnicastEndpoint{},
                survivor_bytes,
                {.offset_bytes = 0},
                {.noc_x = partner_noc_x, .noc_y = partner_noc_y, .addr = landing_base});
            noc.async_write_barrier();
            send_cb.pop_front(survivor_tiles);
            data_sem.up(noc, partner_noc_x, partner_noc_y, 1);
            noc.async_atomic_barrier();
            continue;
        }
#endif
        write_row_indices<source_slices_per_row, output_slices_per_row, indices_slice_bytes>(
            indices_cb, indices_scratch_cb, noc, indices, row, indices_page_bytes);
    }

    noc.async_write_barrier();
    if constexpr (row_split) {
        noc.async_atomic_barrier();
    }
}
