// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"

using namespace ttnn::operations::ccl::common;

void kernel_main() {
    constexpr uint32_t input_tensor_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t indices_tensor_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t mapping_tensor_cb_id = get_compile_time_arg_val(2);

    constexpr uint32_t input_pages = get_compile_time_arg_val(5);
    constexpr uint32_t indices_pages = get_compile_time_arg_val(6);
    constexpr uint32_t mapping_pages = get_compile_time_arg_val(7);

    constexpr uint32_t metadata_page_size = get_compile_time_arg_val(14);

    constexpr uint32_t num_devices = get_compile_time_arg_val(15);
    constexpr uint32_t selected_experts_k = get_compile_time_arg_val(18);
    constexpr uint32_t tokens_per_device = get_compile_time_arg_val(20);
    // When the tokens select fewer (token, k) pairs than the mapping has rows (decode), read only the selected rows
    // instead of the whole expert -> device table.
    constexpr bool read_selected_mapping_rows = tokens_per_device * selected_experts_k < mapping_pages;

    constexpr uint32_t src_mesh_id = get_compile_time_arg_val(23);
    constexpr uint32_t src_chip_id = get_compile_time_arg_val(24);

    constexpr uint32_t mesh_rows = get_compile_time_arg_val(25);
    constexpr uint32_t mesh_cols = get_compile_time_arg_val(26);  // ew_dim

    constexpr uint32_t aligned_input_page_size = get_compile_time_arg_val(27);  // the input CB's page size
    constexpr uint32_t aligned_indices_page_size = get_compile_time_arg_val(28);
    constexpr uint32_t aligned_mapping_page_size = get_compile_time_arg_val(29);
    constexpr uint32_t aligned_metadata_page_size = get_compile_time_arg_val(31);

    constexpr uint32_t metadata_buffer_id = get_compile_time_arg_val(34);

    constexpr bool write_page_by_page = get_compile_time_arg_val(35);
    constexpr uint32_t linearized_mesh_coord = get_compile_time_arg_val(36);

    constexpr auto input_args = TensorAccessorArgs<37>();
    constexpr auto indices_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto mapping_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();
    constexpr auto output_args = TensorAccessorArgs<mapping_args.next_compile_time_args_offset()>();
    constexpr auto metadata_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();

#ifdef AXIS
    constexpr ReplicateGroup axis = ReplicateGroup(AXIS);
    constexpr uint32_t dispatch_devices = axis == ReplicateGroup::COLS ? mesh_rows : mesh_cols;
    constexpr uint32_t dispatch_index =
        axis == ReplicateGroup::COLS ? linearized_mesh_coord / mesh_cols : linearized_mesh_coord % mesh_cols;
#else
    constexpr ReplicateGroup axis = ReplicateGroup::NONE;
    constexpr uint32_t dispatch_devices = num_devices;
    constexpr uint32_t dispatch_index = linearized_mesh_coord;
#endif
    uint32_t rt_ags = 0;
    uint32_t input_tensor_address = get_arg_val<uint32_t>(rt_ags++);
    uint32_t indices_tensor_address = get_arg_val<uint32_t>(rt_ags++);
    uint32_t mapping_tensor_address = get_arg_val<uint32_t>(rt_ags++);
    uint32_t output_tensor_address = get_arg_val<uint32_t>(rt_ags++);
    uint32_t metadata_tensor_address = get_arg_val<uint32_t>(rt_ags++);

    uint32_t global_semaphore_address = get_arg_val<uint32_t>(rt_ags++);
    uint32_t token_start_idx = get_arg_val<uint32_t>(rt_ags++);
    uint32_t token_end_idx = get_arg_val<uint32_t>(rt_ags++);

    const auto input_addr_gen = TensorAccessor(input_args, input_tensor_address);
    const auto indices_addr_gen = TensorAccessor(indices_args, indices_tensor_address);
    const auto mapping_addr_gen = TensorAccessor(mapping_args, mapping_tensor_address);
    const auto metadata_addr_gen = TensorAccessor(metadata_args, metadata_tensor_address);

    ASSERT(indices_pages == input_pages);
    if constexpr (read_selected_mapping_rows) {
        // Few tokens (decode): the writer looks up only the mapping rows of the experts these tokens selected, so
        // read the selected experts first and then only their rows, each at its usual place in the mapping buffer.
        const uint32_t num_tokens = token_end_idx - token_start_idx;
        // The indices CB holds tokens_per_core pages and a core gets at most tokens_per_core tokens (program factory),
        // so all of them fit; the CB is empty here, so the reserve does not wait on the writer.
        ASSERT(num_tokens <= get_local_cb_interface(indices_tensor_cb_id).fifo_num_pages);
        cb_reserve_back(indices_tensor_cb_id, num_tokens);
        const uint32_t indices_l1_addr = get_write_ptr(indices_tensor_cb_id);
        for (uint32_t i = 0; i < num_tokens; i++) {
            noc_async_read_page(token_start_idx + i, indices_addr_gen, indices_l1_addr + i * aligned_indices_page_size);
        }
        // When the input buffer holds every token of this core (decode: 2 per core in 2 pages), read the tokens
        // under the same barrier as their expert ids instead of one barrier per token.
        const bool tokens_fit = num_tokens <= get_local_cb_interface(input_tensor_cb_id).fifo_num_pages;
        if (tokens_fit) {
            cb_reserve_back(input_tensor_cb_id, num_tokens);
            const uint32_t input_l1_addr = get_write_ptr(input_tensor_cb_id);
            for (uint32_t i = 0; i < num_tokens; i++) {
                noc_async_read_page(token_start_idx + i, input_addr_gen, input_l1_addr + i * aligned_input_page_size);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        cb_reserve_back(mapping_tensor_cb_id, mapping_pages);
        const uint32_t mapping_l1_addr = get_write_ptr(mapping_tensor_cb_id);
        // A row selected by several tokens is read once (one bit per mapping row).
        constexpr uint32_t row_bitmap_words = (mapping_pages + 31) / 32;
        uint32_t rows_read[row_bitmap_words];
        for (uint32_t w = 0; w < row_bitmap_words; w++) {
            rows_read[w] = 0;
        }
        for (uint32_t i = 0; i < num_tokens; i++) {
            auto token_indices =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(indices_l1_addr + i * aligned_indices_page_size);
            for (uint32_t k = 0; k < selected_experts_k; k++) {
                const uint32_t expert = token_indices[k];
                if (expert >= mapping_pages) {  // the writer reads no row for an out-of-range id either
                    continue;
                }
                const uint32_t bit = 1u << (expert % 32);
                if (rows_read[expert / 32] & bit) {
                    continue;
                }
                rows_read[expert / 32] |= bit;
                noc_async_read_page(expert, mapping_addr_gen, mapping_l1_addr + expert * aligned_mapping_page_size);
            }
        }
        noc_async_read_barrier();
        cb_push_back(mapping_tensor_cb_id, mapping_pages);
        cb_push_back(indices_tensor_cb_id, num_tokens);

        if (tokens_fit) {
            cb_push_back(input_tensor_cb_id, num_tokens);
        } else {
            for (uint32_t i = token_start_idx; i < token_end_idx; i++) {
                cb_reserve_back(input_tensor_cb_id, 1);
                noc_async_read_page(i, input_addr_gen, get_write_ptr(input_tensor_cb_id));
                noc_async_read_barrier();
                cb_push_back(input_tensor_cb_id, 1);
            }
        }
    } else {
        // read the expert mapping table
        cb_reserve_back(mapping_tensor_cb_id, mapping_pages);
        for (uint32_t i = 0; i < mapping_pages; i++) {
            uint32_t l1_write_addr = get_write_ptr(mapping_tensor_cb_id) + i * aligned_mapping_page_size;
            noc_async_read_page(i, mapping_addr_gen, l1_write_addr);
        }
        noc_async_read_barrier();
        cb_push_back(mapping_tensor_cb_id, mapping_pages);

        // read the input tokens and the selected experts for each token
        for (uint32_t i = token_start_idx; i < token_end_idx; i++) {
            cb_reserve_back(indices_tensor_cb_id, 1);
            cb_reserve_back(input_tensor_cb_id, 1);

            uint32_t l1_write_addr = get_write_ptr(indices_tensor_cb_id);
            noc_async_read_page(i, indices_addr_gen, l1_write_addr);

            l1_write_addr = get_write_ptr(input_tensor_cb_id);
            noc_async_read_page(i, input_addr_gen, l1_write_addr);

            noc_async_read_barrier();
            cb_push_back(indices_tensor_cb_id, 1);
            cb_push_back(input_tensor_cb_id, 1);
        }
    }

    // wait for all other devices to finish dispatching their input tokens and metadata
    uint32_t my_device_offset = tokens_per_device * dispatch_index;
    if constexpr (write_page_by_page) {
        // if the writer is directly sending the metadata to its output buffer, we just wait for the semaphore to be set
        noc_semaphore_wait((uint32_t*)global_semaphore_address, (token_end_idx - token_start_idx) * dispatch_devices);
        noc_semaphore_set((uint32_t*)global_semaphore_address, 0);
    } else {
        // if the writer is sending the metadata to the intermediate buffer, we need to write our metadata to the final
        // buffer
        noc_semaphore_wait((uint32_t*)global_semaphore_address, dispatch_devices);
        noc_semaphore_set((uint32_t*)global_semaphore_address, 0);

        for (uint32_t t = token_start_idx; t < token_end_idx; t++) {
            for (uint32_t d = 0; d < dispatch_devices; d++) {
                uint32_t page = d * tokens_per_device + t;
                uint32_t l1_write_addr = get_write_ptr(metadata_buffer_id) + page * aligned_indices_page_size;
                uint64_t metadata_write_addr = metadata_addr_gen.get_noc_addr(page);
                noc_async_write(l1_write_addr, metadata_write_addr, metadata_page_size);
            }
        }
        noc_async_write_barrier();
    }
}
