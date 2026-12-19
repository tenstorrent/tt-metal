// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/residual.hpp"

namespace ink::wide {
// Both input planes use the same projection weights. Pack the two
// independent FP32 accumulators, then add them in the decoder's order.
template <bool QKV = false>
inline void combine(DataflowBuffer& pair, DataflowBuffer& out, unsigned tiles) {
    pair.push_back(2 * tiles);
    pair.wait_front(2 * tiles);
    [[maybe_unused]] const auto src_address = pair.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    using namespace rv;
    const auto src = reinterpret_cast<const float*>(src_address);
    auto dst = reinterpret_cast<float*>(out.get_write_ptr() << 4);
    for (unsigned j = 0; j < tiles * 1024; j += lanes) {
#ifdef INK_HALF_QKV
        if constexpr (QKV) {
#ifdef INK_SIX_QKV
            constexpr float low_scale = 0x1p-28f;
#else
            constexpr float low_scale = 0x1p-31f;
#endif
            save(
                dst + j, add(mul(read(src + j), splat(0x1p-21f)), mul(read(src + j + tiles * 1024), splat(low_scale))));
            continue;
        }
#endif
#ifdef INK_HALF_WO
        if constexpr (!QKV) {
            save(dst + j, add(mul(read(src + j), splat(0x1p-27f)), mul(read(src + j + tiles * 1024), splat(0x1p-34f))));
            continue;
        }
#endif
        save(dst + j, add(read(src + j), read(src + j + tiles * 1024)));
    }
#endif
    pair.pop_front(2 * tiles);
}
}  // namespace ink::wide
