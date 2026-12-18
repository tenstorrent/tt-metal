// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../controller/dm.hpp"
#include "shape.hpp"
void kernel_main() {
    const ink::wide::Job p;
    constexpr auto a = TensorAccessorArgs<0>();
    auto qkv = TensorAccessor(a, get_arg_val<uint32_t>(8));
    auto ctrl = TensorAccessor(a, get_arg_val<uint32_t>(9));
    if (p.first >= p.tasks()) {
        return;
    }
    if (!p.mlp) {
        for (unsigned col = p.local; col < 72; col += 24) {
            ink::stream<1, 72, 8>(qkv, col < 70 ? col * 72 : 0);
        }
    }
    if (p.controlled) {
        for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
            for (unsigned half = 0; half < 2; ++half) {
                ink::control::reader(p.local, p.branch(task), ctrl);
            }
        }
    }
}
