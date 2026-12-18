// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace ink::decoder {
struct Plan {
    unsigned worker = get_arg_val<uint32_t>(0);
    unsigned rows = get_arg_val<uint32_t>(1);
    unsigned blocks = get_arg_val<uint32_t>(2);
    bool full = get_arg_val<uint32_t>(3);
    bool control = get_arg_val<uint32_t>(4);
    bool save = get_arg_val<uint32_t>(5);
    bool chunk = get_arg_val<uint32_t>(6);
    unsigned groups() const { return full || control ? 3 : 1; }
};
inline bool split_input(bool mlp) {
#ifdef INK_LOW_QKV
    if (!mlp) {
        return true;
    }
#endif
#ifdef INK_MOE_LOW_X
    if (mlp) {
        return true;
    }
#endif
    return false;
}
constexpr unsigned link = 7;
constexpr unsigned peers = link + 6;
constexpr unsigned args = peers + 72;
}  // namespace ink::decoder
