// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"
#include "ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/all_to_all_combine_hits.hpp"

namespace detail {

// Slot value in the expert lookup table for experts that do not live on this device.
constexpr uint8_t NOT_LOCAL = 0xFF;

// (experts // devices, batch, seq, hidden_size)
template <uint32_t Batch, uint32_t Seq, bool LocallyReduced>
inline uint32_t get_data_page_idx(const uint32_t e, const uint32_t token) {
    if constexpr (LocallyReduced) {
        return token;
    } else {
        return e * Batch * Seq + token;
    }
}

// Where page i of a batch lands in the mapping scratch. Banked: a DRAM-interleaved page q sits in bank
// q % NUM_DRAM_BANKS right after page q - NUM_DRAM_BANKS, so the batch's pages of one bank are one contiguous range,
// read with one NOC read and kept together (MaxPagesPerBank pages per bank). Otherwise page i is at slot i.
template <bool Banked, uint32_t AlignedPageSizeBytes, uint32_t MaxPagesPerBank>
constexpr uint32_t mapping_page_l1_offset(const uint32_t i) {
    if constexpr (Banked) {
        return ((i % NUM_DRAM_BANKS) * MaxPagesPerBank + i / NUM_DRAM_BANKS) * AlignedPageSizeBytes;
    } else {
        return i * AlignedPageSizeBytes;
    }
}

// Fill lut[expert] with the expert's slot among this device's experts (in ascending expert order, the order of the
// input tensor's expert dim), or NOT_LOCAL. The mapping is read PagesPerBatch pages per NOC barrier: page by page, or,
// for an interleaved DRAM mapping, one read per DRAM bank (NUM_DRAM_BANKS reads instead of PagesPerBatch).
template <
    uint32_t DeviceIdx,
    uint32_t NumMappingPages,
    uint32_t MappingPageSizeBytes,
    uint32_t AlignedMappingPageSizeBytes,
    uint32_t PagesPerBatch,
    uint32_t NumLocalExperts,
    bool Banked,
    typename AddrGen>
void build_local_expert_table(
    const Noc& noc, const AddrGen& mapping_addrgen, CircularBuffer& mapping_cb, volatile tt_l1_ptr uint8_t* lut) {
    // Banked needs the whole batch to fit the scratch in its per-bank layout (PagesPerBatch pages).
    static_assert(!Banked || PagesPerBatch % NUM_DRAM_BANKS == 0, "banked mapping reads need whole bank rounds");
    constexpr uint32_t max_pages_per_bank = PagesPerBatch / NUM_DRAM_BANKS;
    const uint32_t mapping_l1_addr = mapping_cb.get_write_ptr();
    uint32_t num_local = 0;
    for (uint32_t first = 0; first < NumMappingPages; first += PagesPerBatch) {
        const uint32_t count = std::min(PagesPerBatch, NumMappingPages - first);
        if constexpr (Banked) {
            for (uint32_t r = 0; r < NUM_DRAM_BANKS && r < count; ++r) {
                const uint32_t pages_in_bank = (count - 1 - r) / NUM_DRAM_BANKS + 1;
                noc_async_read(
                    mapping_addrgen.get_noc_addr(first + r),
                    mapping_l1_addr +
                        mapping_page_l1_offset<Banked, AlignedMappingPageSizeBytes, max_pages_per_bank>(r),
                    pages_in_bank * AlignedMappingPageSizeBytes);
            }
            noc_async_read_barrier();
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                noc.async_read(
                    mapping_addrgen,
                    mapping_cb,
                    MappingPageSizeBytes,
                    {.page_id = first + i, .offset_bytes = 0},
                    {.offset_bytes = i * AlignedMappingPageSizeBytes});
            }
            noc.async_read_barrier();
        }
        invalidate_l1_cache();

        for (uint32_t i = 0; i < count; ++i) {
            auto mapping_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                mapping_l1_addr + mapping_page_l1_offset<Banked, AlignedMappingPageSizeBytes, max_pages_per_bank>(i));
            const bool is_local = mapping_ptr[DeviceIdx] == 1u && num_local < NumLocalExperts;
            lut[first + i] = is_local ? num_local++ : NOT_LOCAL;
        }
    }
}

// Hand one (token, k) hit to the writer: its expert-output row in data_cb, then its record in hits_cb.
template <uint32_t DataSizeBytes, typename AddrGen>
inline void emit_hit(
    const Noc& noc,
    const AddrGen& data_addrgen,
    CircularBuffer& data_cb,
    CircularBuffer& hits_cb,
    const uint32_t data_page_idx,
    const uint32_t token,
    const uint32_t k) {
    data_cb.reserve_back(1);
    noc.async_read(
        data_addrgen, data_cb, DataSizeBytes, {.page_id = data_page_idx, .offset_bytes = 0}, {.offset_bytes = 0});

    hits_cb.reserve_back(1);
    auto hit_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hits_cb.get_write_ptr());
    hit_ptr[0] = token;
    hit_ptr[1] = k;

    noc.async_read_barrier();
    data_cb.push_back(1);
    hits_cb.push_back(1);
}

template <uint32_t K>
inline bool selected_earlier(volatile tt_l1_ptr uint16_t* metadata_ptr, const uint32_t k, const uint16_t expert) {
    for (uint32_t j = 0; j < k; ++j) {
        if (metadata_ptr[j] == expert) {
            return true;
        }
    }
    return false;
}
}  // namespace detail

void kernel_main() {
    constexpr uint32_t mapping_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t expert_lut_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t metadata_cb_id = get_compile_time_arg_val(2);
    constexpr uint32_t data_cb_id = get_compile_time_arg_val(3);
    constexpr uint32_t hits_cb_id = get_compile_time_arg_val(4);
    constexpr uint32_t num_local_experts = get_compile_time_arg_val(5);
    constexpr uint32_t batch_size = get_compile_time_arg_val(6);
    constexpr uint32_t seq_size = get_compile_time_arg_val(7);
    constexpr uint32_t num_mapping_pages = get_compile_time_arg_val(8);
    constexpr uint32_t linearized_mesh_coord = get_compile_time_arg_val(9);
    constexpr uint32_t data_size_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t selected_experts_k = get_compile_time_arg_val(11);
    constexpr uint32_t mapping_page_size_bytes = get_compile_time_arg_val(12);
    constexpr uint32_t aligned_mapping_page_size_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t mapping_pages_per_read = get_compile_time_arg_val(14);
    constexpr uint32_t metadata_page_size_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t aligned_metadata_page_size_bytes = get_compile_time_arg_val(16);
    constexpr uint32_t metadata_pages_per_read = get_compile_time_arg_val(17);
    constexpr bool locally_reduced = get_compile_time_arg_val(18);
    constexpr auto data_args = TensorAccessorArgs<19>();
    constexpr auto mapping_args = TensorAccessorArgs<data_args.next_compile_time_args_offset()>();
    constexpr auto metadata_args = TensorAccessorArgs<mapping_args.next_compile_time_args_offset()>();

    static_assert(num_local_experts < detail::NOT_LOCAL, "expert slots must fit the uint8 lookup table");

    const auto mapping_tensor_addr = get_arg_val<uint32_t>(0);
    const auto metadata_tensor_addr = get_arg_val<uint32_t>(1);
    const auto data_tensor_addr = get_arg_val<uint32_t>(2);
    const auto token_start_idx = get_arg_val<uint32_t>(3);
    const auto token_end_idx = get_arg_val<uint32_t>(4);

    const auto metadata_addrgen = TensorAccessor(metadata_args, metadata_tensor_addr);
    const auto mapping_addrgen = TensorAccessor(mapping_args, mapping_tensor_addr);
    const auto data_addrgen = TensorAccessor(data_args, data_tensor_addr);

    Noc noc;
    CircularBuffer mapping_cb(mapping_cb_id);
    CircularBuffer expert_lut_cb(expert_lut_cb_id);
    CircularBuffer metadata_cb(metadata_cb_id);
    CircularBuffer data_cb(data_cb_id);
    CircularBuffer hits_cb(hits_cb_id);

    // mapping, lookup table and metadata are scratch space of this kernel only: reserved once, never pushed.
    mapping_cb.reserve_back(1);
    expert_lut_cb.reserve_back(1);
    metadata_cb.reserve_back(1);
    auto expert_lut = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(expert_lut_cb.get_write_ptr());
    const uint32_t metadata_l1_addr = metadata_cb.get_write_ptr();

    // An interleaved DRAM mapping is read one bank at a time: page q sits in bank q % NUM_DRAM_BANKS at
    // (q / NUM_DRAM_BANKS) * AlignedPageSize, the buffer's own page stride (the accessor's compile-time
    // AlignedPageSize). The banked reads and the scratch layout step by aligned_mapping_page_size_bytes, so they are
    // used only when the two are equal; any other layout (L1, sharded, runtime page size, another stride, a batch
    // that is not whole bank rounds) is read page by page.
    constexpr bool banked_mapping =
        mapping_args.is_dram && !mapping_args.is_sharded && !mapping_args.page_size_is_crta &&
        mapping_args.AlignedPageSize == aligned_mapping_page_size_bytes && mapping_pages_per_read % NUM_DRAM_BANKS == 0;
    detail::build_local_expert_table<
        linearized_mesh_coord,
        num_mapping_pages,
        mapping_page_size_bytes,
        aligned_mapping_page_size_bytes,
        mapping_pages_per_read,
        num_local_experts,
        banked_mapping>(noc, mapping_addrgen, mapping_cb, expert_lut);

    for (uint32_t first = token_start_idx; first < token_end_idx; first += metadata_pages_per_read) {
        const uint32_t count = std::min(metadata_pages_per_read, token_end_idx - first);
        for (uint32_t i = 0; i < count; ++i) {
            noc.async_read(
                metadata_addrgen,
                metadata_cb,
                metadata_page_size_bytes,
                {.page_id = first + i, .offset_bytes = 0},
                {.offset_bytes = i * aligned_metadata_page_size_bytes});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t token = first + i;
            auto metadata_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(metadata_l1_addr + i * aligned_metadata_page_size_bytes);

            if constexpr (locally_reduced) {
                // One row per token: the selected local expert with the lowest slot, and its k.
                uint8_t best_slot = detail::NOT_LOCAL;
                uint32_t best_k = 0;
                for (uint32_t k = 0; k < selected_experts_k; ++k) {
                    const uint16_t expert = metadata_ptr[k];
                    const uint8_t slot = expert < num_mapping_pages ? expert_lut[expert] : detail::NOT_LOCAL;
                    if (slot < best_slot) {
                        best_slot = slot;
                        best_k = k;
                    }
                }
                if (best_slot != detail::NOT_LOCAL) {
                    const uint32_t data_page_idx =
                        detail::get_data_page_idx<batch_size, seq_size, locally_reduced>(best_slot, token);
                    detail::emit_hit<data_size_bytes>(
                        noc, data_addrgen, data_cb, hits_cb, data_page_idx, token, best_k);
                }
            } else {
                for (uint32_t k = 0; k < selected_experts_k; ++k) {
                    const uint16_t expert = metadata_ptr[k];
                    const uint8_t slot = expert < num_mapping_pages ? expert_lut[expert] : detail::NOT_LOCAL;
                    // An expert selected twice is sent once, to its first k.
                    if (slot == detail::NOT_LOCAL ||
                        detail::selected_earlier<selected_experts_k>(metadata_ptr, k, expert)) {
                        continue;
                    }
                    const uint32_t data_page_idx =
                        detail::get_data_page_idx<batch_size, seq_size, locally_reduced>(slot, token);
                    detail::emit_hit<data_size_bytes>(noc, data_addrgen, data_cb, hits_cb, data_page_idx, token, k);
                }
            }
        }
    }

    hits_cb.reserve_back(1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hits_cb.get_write_ptr())[0] = detail::END_OF_HITS;
    hits_cb.push_back(1);
}
