// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"

// Per-input page sizes of the ring-attention all-gather: compile-time args
// [PageSizeBase, PageSizeBase + NumInputs), one per gathered input.
namespace ring_attention_all_gather {

template <uint32_t PageSizeBase, uint32_t NumInputs, uint32_t I = 1>
constexpr bool uniform_input_page_sizes() {
    if constexpr (I >= NumInputs) {
        return true;
    } else {
        return get_compile_time_arg_val(PageSizeBase + I) == get_compile_time_arg_val(PageSizeBase) &&
               uniform_input_page_sizes<PageSizeBase, NumInputs, I + 1>();
    }
}

// Calls fn(std::integral_constant<uint32_t, page size of input `input_idx`>{}). One instantiation when every
// input shares a page size.
template <uint32_t PageSizeBase, uint32_t NumInputs, uint32_t I = 0, typename Fn>
FORCE_INLINE void with_input_page_size([[maybe_unused]] uint32_t input_idx, Fn&& fn) {
    using PageSize = std::integral_constant<uint32_t, get_compile_time_arg_val(PageSizeBase + I)>;
    if constexpr (I + 1 >= NumInputs || uniform_input_page_sizes<PageSizeBase, NumInputs>()) {
        fn(PageSize{});
    } else if (input_idx == I) {
        fn(PageSize{});
    } else {
        with_input_page_size<PageSizeBase, NumInputs, I + 1>(input_idx, fn);
    }
}

template <uint32_t PageSizeBase, uint32_t NumInputs>
FORCE_INLINE uint32_t input_page_size(uint32_t input_idx) {
    uint32_t page_size = 0;
    with_input_page_size<PageSizeBase, NumInputs>(
        input_idx, [&](auto size) { page_size = decltype(size)::value; });
    return page_size;
}

}  // namespace ring_attention_all_gather
