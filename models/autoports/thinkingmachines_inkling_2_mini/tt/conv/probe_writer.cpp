// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "dm.hpp"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    ink::conv::convolve(
        get_arg_val<uint32_t>(0),
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3),
        TensorAccessor(a, get_arg_val<uint32_t>(4)),
        TensorAccessor(a, get_arg_val<uint32_t>(5)),
        TensorAccessor(a, get_arg_val<uint32_t>(6)),
        TensorAccessor(b, get_arg_val<uint32_t>(7)),
        TensorAccessor(c, get_arg_val<uint32_t>(8)),
        TensorAccessor(d, get_arg_val<uint32_t>(9)));
}
