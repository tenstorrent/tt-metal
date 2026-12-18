// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "dm.hpp"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    auto weights = TensorAccessor(args, get_arg_val<uint32_t>(2));
    if (get_arg_val<uint32_t>(3)) {
        ink::control::reader(get_arg_val<uint32_t>(0) % 24, get_arg_val<uint32_t>(1), weights);
    }
}
