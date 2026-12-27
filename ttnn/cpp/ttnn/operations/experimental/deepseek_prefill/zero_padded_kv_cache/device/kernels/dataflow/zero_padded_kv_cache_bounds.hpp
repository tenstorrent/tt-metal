// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include <cstdint>

struct ZeroPadBounds {
    uint32_t slot;
    uint32_t valid_global;
};

// Each dataflow kernel owns its metadata scratch. Both one-word tensors have
// the same accessor, with independent addresses patched on each cache hit.
template <bool HasMeta, uint32_t MetaOffset>
inline ZeroPadBounds zero_pad_bounds(Noc& noc, uint32_t meta_cb) {
    if constexpr (HasMeta) {
        constexpr auto args = TensorAccessorArgs<MetaOffset>();
        CircularBuffer scratch(meta_cb);
        scratch.reserve_back(1);
        auto read_word = [&](uint32_t address) {
            const auto src = TensorAccessor(args, address);
            noc.async_read(src, scratch, sizeof(uint32_t), {.page_id = 0}, {.offset_bytes = 0});
            noc.async_read_barrier();
            return static_cast<uint32_t>(CoreLocalMem<volatile uint32_t>(scratch.get_write_ptr())[0]);
        };
        const uint32_t slot = read_word(get_common_arg_val<uint32_t>(10));
        const uint32_t valid_global = read_word(get_common_arg_val<uint32_t>(11));
        scratch.push_back(1);
        return {slot, valid_global};
    } else {
        return {get_common_arg_val<uint32_t>(9), get_common_arg_val<uint32_t>(3)};
    }
}
