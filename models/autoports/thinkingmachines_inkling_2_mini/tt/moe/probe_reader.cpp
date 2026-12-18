// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "reader.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    ink::moe::reader<true>(
        get_arg_val<uint32_t>(4),
        TensorAccessor(a, get_arg_val<uint32_t>(0)),
        TensorAccessor(b, get_arg_val<uint32_t>(1)),
        TensorAccessor(c, get_arg_val<uint32_t>(2)),
#ifdef INK_MOE_OUTER
        TensorAccessor(d, get_arg_val<uint32_t>(3)),
        TensorAccessor(b, get_arg_val<uint32_t>(5)));
#else
        TensorAccessor(d, get_arg_val<uint32_t>(3)));
#endif
}
