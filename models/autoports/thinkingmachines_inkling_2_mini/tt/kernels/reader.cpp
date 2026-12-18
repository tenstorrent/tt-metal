// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "stream.hpp"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto w = TensorAccessor(args, get_arg_val<uint32_t>(0));
    if (get_arg_val<uint32_t>(1) < 70) {
        ink::stream<1, 72, 8>(w, get_arg_val<uint32_t>(1) * 72);
    }
}
