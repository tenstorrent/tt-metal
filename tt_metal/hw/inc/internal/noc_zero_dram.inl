// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/tensor/noc_traits.h"


// TODO: this overload zeros a single page per call, so bulk callers loop page-by-page.
// A page-range overload could zero a bank at a time instead of one write per page.
template <typename DSpecT, typename Scratch>
inline void Noc::async_write_zeros(
    const ::TensorAccessor<DSpecT>& accessor,
    uint32_t size_bytes,
    const dst_args_t<::TensorAccessor<DSpecT>>& args,
    const Scratch& scratch) const {
    static_assert(
        DSpecT::is_dram, "noc.async_write_zeros<TensorAccessor, Scratch> requires a DRAM-backed accessor.");
    static_assert(
        noc_zero_l1_endpoint_v<Scratch>,
        "noc.async_write_zeros scratch must be a local-L1 endpoint: CircularBuffer, DataflowBuffer, "
        "CoreLocalMem, Scratchpad or LocalTensorAccessor.");
    ASSERT(args.offset_bytes + size_bytes <= accessor.get_aligned_page_size());
    // Largest single noc_async_write the loop below will issue from scratch.
    // Caller's pre-zeroed prefix must cover at least this many bytes.
    const uint32_t max_chunk =
        (size_bytes > (uint32_t)NOC_MAX_BURST_SIZE) ? (uint32_t)NOC_MAX_BURST_SIZE : size_bytes;
    if constexpr (is_dataflow_buffer_v<Scratch>) {
        // DFB exposes get_entry_size(); assert one reserved entry is big enough. Scratchpad also has
        // an extent, checked in the branch below unless the scratchpad was made with BoundsCheckPolicy::Off.
        // CircularBuffer, CoreLocalMem and LocalTensorAccessor expose no size, so for those three scratch
        // capacity stays the caller's responsibility (in LLK debug mode, a LocalTensorAccessor checks that the
        // bytes read from it hold tensor data).
        ASSERT(scratch.get_entry_size() >= max_chunk);
    } else if constexpr (is_scratchpad_v<Scratch>) {
        ASSERT(noc_traits_t<Scratch>::holds_bytes(scratch, 0, max_chunk));
    }
    uint32_t src_addr = get_src_ptr<AddressType::LOCAL_L1>(scratch, src_args_t<Scratch>{}, max_chunk);
    // Addressed directly rather than through get_dst_ptr, so note the write here.
    tt_buf_rw::note_if_bound<tt_buf_rw::kWrite, ::TensorAccessor<DSpecT>>();
    uint64_t dst = tensor_accessor::detail::transfer_noc_addr(accessor, args.page_id, args.offset_bytes, noc_id_);
    uint32_t remaining = size_bytes;
    while (remaining > 0) {
        uint32_t curr = (remaining > (uint32_t)NOC_MAX_BURST_SIZE) ? (uint32_t)NOC_MAX_BURST_SIZE : remaining;
        noc_async_write_impl(src_addr, dst, curr, noc_id_);
        dst += curr;
        remaining -= curr;
    }
}

inline void Noc::write_zeros_dram_barrier() const { noc_async_write_barrier(noc_id_); }
