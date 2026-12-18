// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/residual.hpp"
#include "shape.hpp"
namespace ink::conv {
inline void compute(unsigned rows, bool chunk, bool add_base) {
#ifdef INK_TP_CONV
    constexpr unsigned source = 4, tiles = 4;
#else
    constexpr unsigned source = 17, tiles = 1;
#endif
    DataflowBuffer x(source), in(32), out(33);
    in.wait_front(3);
    x.wait_front(tiles);
    out.reserve_back(1);
    auto tile = x.get_tile_address(0);
    auto aux = in.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    using namespace rv;
    auto src = reinterpret_cast<const float*>(tile);
    auto a = reinterpret_cast<const Input*>(aux);
    auto y = reinterpret_cast<Output*>(out.get_write_ptr() << 4);
    for (unsigned i = 0; i < rows; ++i) {
        if (a->pos[i] == UINT32_MAX) {
            continue;
        }
        for (unsigned j = 0; j < 32; j += 16) {
            const float* row = src + i * 16 + j * 16;
            auto v = read(row);
#ifdef INK_TP_CONV
            // Keep exactly the same rank tree as fabric_reduce. Only live rows
            // participate, so no reads from unused tile faces are necessary.
#ifdef INK_TP_SIGNS
            v = add(sub(v, read(row + 1024)), sub(read(row + 2048), read(row + 3072)));
#else
            v = add(add(v, read(row + 1024)), add(read(row + 2048), read(row + 3072)));
#endif
#endif
            save(y->raw[i] + j, v);
            auto c = mul(v, read(a->taps[0] + j));
            for (unsigned d = 1; d <= 3 && d <= a->pos[i]; ++d) {
                const auto z = chunk && i >= d ? y->raw[i - d] : a->history[i][d - 1];
                c = madd(read(z + j), read(a->taps[d] + j), c);
            }
            c = mul(add(c, v), splat(0.44721359549995794f));
            if (add_base) {
                c = add(c, read(a->base[i] + j));
            }
            save(y->sum[i] + j, c);
        }
    }
#endif
    out.push_back(1);
    x.pop_front(tiles);
    in.pop_front(3);
}
}  // namespace ink::conv
