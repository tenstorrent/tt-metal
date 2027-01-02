// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/relay_chunk_scan/device/kernels/state_layout.hpp"

namespace kda_relay {

// The entry index occupies a separate DRAM-aligned slot beside the start word.
// Without a slab, every rank stores every head, starting at tile zero.
struct Slab {
    static constexpr bool enabled = get_named_compile_time_arg_val("slab");
    static constexpr uint32_t stored_heads = get_named_compile_time_arg_val("stored_heads");
    static constexpr uint32_t index_word = get_named_compile_time_arg_val("slab_index_word");

    static uint32_t index(uint32_t address) {
        return enabled ? dataflow_kernel_lib::addr_to_l1_ptr(address)[index_word] : 0;
    }
    static bool valid(uint32_t index) { return !enabled || index < get_named_compile_time_arg_val("slab_index_limit"); }
    static bool zero_entry(uint32_t start, uint32_t index) { return enabled && (start == 0 || !valid(index)); }
    static uint32_t entry_base(uint32_t index) {
        constexpr uint32_t scale = get_named_compile_time_arg_val("slab_scale");
        constexpr uint32_t offset = get_named_compile_time_arg_val("slab_offset");
        return enabled ? (index * scale + offset) * stored_heads * state_tiles : 0;
    }
    static uint32_t owner(uint32_t head) { return head / stored_heads; }
    static uint32_t stored(uint32_t head) { return enabled ? head % stored_heads : head; }
};

}  // namespace kda_relay
