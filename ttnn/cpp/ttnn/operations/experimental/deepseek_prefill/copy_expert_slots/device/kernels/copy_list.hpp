// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <utility>

// One page of the copies tensor: the copies one lane sends, in order.
struct Copy {
    uint32_t hops;
    uint32_t kind;
    uint32_t src_addr;
    uint32_t dst_addr;
};

struct CopyList {
    uint32_t count;
    Copy copies[];
};

template <uint32_t kFirst, std::size_t... I>
constexpr std::array<uint32_t, sizeof...(I)> make_array_from_ct_args(std::index_sequence<I...>) {
    return {get_compile_time_arg_val(kFirst + I)...};
}
