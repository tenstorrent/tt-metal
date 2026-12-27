// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Prep core of q head H, NCRISC (NoC1): q columns in, normed and rotated queries to the collector; the block's own k, v in; the SDPA cores'
// partial sums in; 4 tiles of attention output to the collector.
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/common.hpp"
void kernel_main() {
    const uint32_t h = get_arg_val<uint32_t>(0), col_x = get_arg_val<uint32_t>(1), col_y = get_arg_val<uint32_t>(2), gains = get_arg_val<uint32_t>(3);
    const uint32_t n = d::launch(), x = h / 4;
    const auto g = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), gains, 2 * d::TP16);
    for (uint32_t i = 0; i < 8 * LAYERS; ++i) {
        noc_async_read(g.get_noc_addr(i), d::addrp(d::P_GAIN) + i * 2 * d::TP16, 2 * d::TP16);
    }
    noc_async_read_barrier();
    d::await_inputs(n);
    for (uint32_t i = 0; i < d::PIECES * 4 * 2048 / 4; ++i) {  // lower halves of the block's k, v tiles
        d::at(d::addrp(d::P_V32))[i] = 0;
        d::at(d::addrp(d::P_K32))[i] = 0;
    }
    for (uint32_t i = 0; i < d::TP16 / 4; ++i) {
        d::at(d::addrp(d::P_Z))[i] = 0;
        for (uint32_t p = 0; p < d::PIECES; ++p) {
            d::at(d::addrp(d::P_GM + p))[i] = 0;
        }
    }
    for (uint32_t r = 0; r < ROWS; ++r) {  // rows of one group see each other
        for (uint32_t k = r / d::T * d::T, e = k + d::T; k < e; ++k) {
            if (d::leader(r) == d::leader(k)) {
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(d::addrp(d::P_GM + r / d::T))[16 * (r % d::T) + k % d::T] = 0x3F80;
            }
        }
    }
    uint32_t src[d::NS], ns = 0;  // SDPA cores with blocks
    for (uint32_t i = 0; i < d::NS; ++i) {
        if (d::blocks_on(i, 0) || (d::TWO && d::blocks_on(i, d::PIECES - 1))) {
            src[ns++] = i;
        }
    }
    d::wait_ge(d::F_ROPE, n);
    d::push(d::T_EV);
    uint32_t it = (n - 1) * LAYERS;
    for (uint32_t l = 0; l < LAYERS; ++l) {
        ++it;
        d::wait_ge(d::F_QK + 2 * h, it);
        d::wait_ge(d::F_QK + 2 * h + 1, it);
        d::mark(5 * l);
        d::push(d::T_EV);
        d::take(d::T_OUT);
        const uint32_t q = d::addr(d::Q + 4 * h);
        noc_async_write(q, get_noc_addr(col_x, col_y, q), 4 * d::TB16);
        d::flag(col_x, col_y, d::F_Q + h, it);
        d::mark(5 * l + 1);
        for (uint32_t s : {16 + 2 * x, 17 + 2 * x, 20 + 2 * x, 21 + 2 * x}) {
            d::wait_ge(d::F_QK + s, it);
        }
        d::push(d::T_EV);
        for (uint32_t i = 0; i < ns; ++i) {
            d::wait_ge(d::F_R + src[i], it);
        }
        d::mark(5 * l + 2);
        d::push(d::T_EV);
        d::take(d::T_OUT);
        const uint32_t out = d::addrp(d::P_OUT);
        noc_async_write(out, get_noc_addr(col_x, col_y, d::addr(d::ACT_F + 4 * h)), 4 * d::TB16);
        d::flag(col_x, col_y, d::F_OUT + h, it);
        d::mark(5 * l + 3);
    }
    noc_async_full_barrier();
}
