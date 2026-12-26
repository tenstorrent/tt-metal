// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "topk_large_indices_metadata.hpp"

namespace {

// Page 0 of a 1-element uint32 tensor the host refreshes in place between trace replays. The L1 line is
// invalidated before the load, or a reused scratch address returns the previous replay's value.
template <typename AccessorT>
FORCE_INLINE uint32_t read_scalar_u32(Noc& noc, const AccessorT& accessor, uint32_t scratch) {
    noc.async_read(accessor, CoreLocalMem<uint8_t>(scratch), sizeof(uint32_t), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    return CoreLocalMem<volatile uint32_t>(scratch)[0];
}

}  // namespace

void kernel_main() {
    const uint32_t start_row = get_arg(args::start_row);
    const uint32_t num_rows = get_arg(args::num_rows);
    constexpr bool row_split = ROW_SPLIT;
#if ROW_SPLIT
    const uint32_t split_row = get_arg(args::split_row);
    const bool has_split = get_arg(args::has_split) != 0;
    const bool second_half = get_arg(args::second_half) != 0;
#else
    constexpr uint32_t split_row = 0;
    constexpr bool has_split = false;
    constexpr bool second_half = false;
#endif
    uint32_t search_len = get_arg(args::search_length);
    const uint32_t input_page_bytes = get_arg(args::input_row_bytes);

    constexpr uint32_t chunk_bytes = get_arg(args::chunk_bytes);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t tiles_per_chunk = get_arg(args::tiles_per_chunk);
    constexpr uint32_t element_bytes = sizeof(uint16_t);  // input is validated as BFLOAT16
    constexpr uint32_t llk_k = chunk_bytes / element_bytes;
    // THE metadata-mode selector for this kernel. One flag, not one per metadata argument: the host
    // validates the metadata tensors as a group, so inside this mode every metadata read is legal.
    constexpr bool metadata_mode = get_arg(args::metadata_mode) != 0;
    constexpr uint32_t meta_offset = get_arg(args::meta_offset);
    // The real-token-end bound is bound only when the caller supplied it.
    constexpr auto* valid_end_token = tensor::get_token_if_present<"valid_end">();
    constexpr uint32_t neginf_bf16_pair = 0xFF80FF80u;

    // The binding strides rows by their bank-aligned size; input_row_bytes is the unaligned row the clamps use.
    const auto input = TensorAccessor(tensor::input);
    const uint32_t input_width = input_page_bytes / element_bytes;
    DataflowBuffer input_cb(dfb::input);
    Noc noc;

    TopkMetadataBounds bounds;
    TopkSegmentBounds whole;
    TopkSegmentBounds split;
    if constexpr (metadata_mode) {
        DataflowBuffer meta_cb_obj(*dfb::get_token_if_present<"meta">());
        meta_cb_obj.reserve_back(1);
        const uint32_t scratch = meta_cb_obj.get_write_ptr();
        const uint32_t metadata_length =
            read_scalar_u32(noc, TensorAccessor(*tensor::get_token_if_present<"meta">()), scratch);
        // Validate before addition so the offset cannot wrap and no malformed metadata can produce a NoC read
        // outside the input row. ASSERT is watcher-gated, so it compiles to nothing in a normal build; pair it
        // with a clamp, as bounded_kv_actual_isl / bounded_cache_batch_idx do, or the bound would hold only
        // under the watcher. Clamping to input_width also matches the score kernel's coupled derivation, which
        // saturates its own extent (kv_len_tiles is clamped to k_len_tiles) rather than reading past the row.
        const bool metadata_valid = meta_offset <= input_width && metadata_length <= input_width - meta_offset &&
                                    (metadata_length != 0 || meta_offset != 0);
        ASSERT(metadata_valid);
        search_len = metadata_valid ? metadata_length + meta_offset : input_width;
        // Test the token's type, not its address: -Waddress rejects a null check on a bound token's address.
        if constexpr (!std::is_same_v<
                          std::remove_cv_t<decltype(valid_end_token)>,
                          const ::tensor_accessor::NullTensorBindingToken*>) {
            // Same scratch page as the read above: the helper invalidates the L1 line before loading.
            const uint32_t valid_end = read_scalar_u32(noc, TensorAccessor(*valid_end_token), scratch);
            const uint32_t capped = ((valid_end + 31) / 32) * 32;
            if (capped < search_len) {
                search_len = capped;
            }
        }
        bounds = calculate_topk_bounds(search_len, llk_k);
        whole = whole_row_bounds(bounds);
        CoreLocalMem<TopkMetadataBounds> mailbox(scratch);
        mailbox->num_chunks = whole.num_chunks;
        mailbox->tail_elements = whole.tail_elements;
        if constexpr (row_split) {
            // The compute also needs this core's half of the split row.
            split = half_bounds(bounds, llk_k, second_half);
            CoreLocalMem<TopkMetadataBounds> split_mailbox(scratch + sizeof(TopkMetadataBounds));
            split_mailbox->num_chunks = split.num_chunks;
            split_mailbox->tail_elements = split.tail_elements;
        }
        clobber_all_memory();
        meta_cb_obj.push_back(1);
    } else {
        bounds = calculate_topk_bounds(search_len, llk_k);
        whole = whole_row_bounds(bounds);
        if constexpr (row_split) {
            split = half_bounds(bounds, llk_k, second_half);
        }
    }

    // One loop for both: without a split row, has_split is false and every row takes the whole-row bounds.
    const uint32_t num_whole_rows = has_split ? num_rows - 1 : num_rows;
    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const bool is_split = has_split && local_row == num_whole_rows;
        const uint32_t row = is_split ? split_row : start_row + local_row;
        const TopkSegmentBounds& segment = is_split ? split : whole;
        const uint32_t tail_chunk_bytes = segment.tail_elements * element_bytes;
        if (segment.empty) {
            // Nothing valid in this half: hand the compute one chunk of -inf so its survivors lose the merge.
            input_cb.reserve_back(tiles_per_chunk);
            auto* chunk_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_cb.get_write_ptr());
            for (uint32_t word = 0; word < tiles_per_chunk * tile_bytes / sizeof(uint32_t); ++word) {
                chunk_words[word] = neginf_bf16_pair;
            }
            // Order the fill ahead of the push, as the metadata mailbox above does.
            clobber_all_memory();
            input_cb.push_back(tiles_per_chunk);
            continue;
        }
        for (uint32_t chunk = 0; chunk < segment.num_chunks; ++chunk) {
            const uint32_t row_chunk = segment.first_chunk + chunk;
            const uint32_t active_chunk_bytes = (chunk + 1 == segment.num_chunks) ? tail_chunk_bytes : chunk_bytes;
            input_cb.reserve_back(tiles_per_chunk);
            for (uint32_t tile = 0; tile < tiles_per_chunk; ++tile) {
                const uint32_t tile_offset = tile * tile_bytes;
                const uint32_t read_bytes =
                    tile_offset < active_chunk_bytes
                        ? (active_chunk_bytes - tile_offset < tile_bytes ? active_chunk_bytes - tile_offset
                                                                         : tile_bytes)
                        : 0;
                if (read_bytes != 0) {
                    noc.async_read(
                        input,
                        input_cb,
                        read_bytes,
                        {.page_id = row, .offset_bytes = row_chunk * chunk_bytes + tile_offset},
                        {.offset_bytes = tile_offset});
                }
            }
            noc.async_read_barrier();
            if (active_chunk_bytes < chunk_bytes) {
                // Pad the single partial tile's inactive tail with -inf in L1 on DM0 so Quasar's
                // topk_xl_copy_tile runs the ordinary full-tile unpack MOP instead of slower
                // strided-unpack masking on Tensix. Any trailing empty tile in a K=2048 chunk gets
                // elements_this_tile == 0 and clears SrcA directly to -inf without reading L1.
                const uint32_t pad_end = active_chunk_bytes <= tile_bytes
                                             ? (chunk_bytes < tile_bytes ? chunk_bytes : tile_bytes)
                                             : chunk_bytes;
                const uint32_t base_addr = input_cb.get_write_ptr();
                uint32_t offset = active_chunk_bytes;
                if ((offset & sizeof(uint16_t)) != 0U) {
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(base_addr + offset) =
                        static_cast<uint16_t>(neginf_bf16_pair);
                    offset += sizeof(uint16_t);
                }
                auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_addr + offset);
                const uint32_t word_count = (pad_end - offset) / sizeof(uint32_t);
                for (uint32_t w = 0; w < word_count; ++w) {
                    words[w] = neginf_bf16_pair;
                }
                clobber_all_memory();
            }
            input_cb.push_back(tiles_per_chunk);
        }
    }
}
