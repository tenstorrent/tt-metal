// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/front.hpp"
#include "../controller/compute.hpp"
#include "../attention/sdpa_compute.hpp"
#include "../conv/compute.hpp"
#include "../kernels/fabric_worker.h"
#include "../moe/compute.hpp"
#include "args.hpp"
#ifdef INK_STRIPE
#include "../stripe/compute.hpp"
#endif

namespace ink::decoder {
static __attribute__((noinline)) void prepare(const Plan& p, bool mlp) {
    unsigned n = p.blocks + (mlp && p.save);
#ifdef INK_STRIPE
#ifdef INK_DIRECT
#ifdef INK_HALF_FACES
    constexpr bool tile = true;
#else
    const bool tile = p.rows == 16;
#endif
#else
    constexpr bool tile = false;
#endif
    if (p.worker < 24 * (mlp ? 1 : p.groups())) {
        stripe::compute(p.worker % 24, n, p.control, p.rows, tile, mlp);
    }
    if (!tile) {
        channel_input(p.worker, p.rows, n, 0, mlp);
    }
#else
    if (p.control && (!mlp || p.worker < 24)) {
        control::compute<true>(p.worker % 24, p.rows, n);
    }
    channel_input(p.worker, p.rows, n, p.control ? 0 : mlp ? 1 : p.groups());
#endif
}
static __attribute__((noinline)) void finish(const Plan& p, bool mlp) {
#ifndef INK_TP_CONV
    fabric_reduce();
#endif
    conv::compute(p.rows, p.chunk, mlp || !p.save);
}
}  // namespace ink::decoder
void kernel_main() {
    using namespace ink;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    const decoder::Plan p;
    decoder::prepare(p, false);
    if (p.worker < 70) {
#ifdef INK_RESIDENT
        reconfig_data_format<SrcOrder::Reverse>(0, 48);
        pack_reconfig_data_format(16);
        project<0, 48, 16, 72, 24>();
#else
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
        pack_reconfig_data_format(16);
        project<0, 1, 16, 72, 8>();
#endif
    } else {
        DataflowBuffer x(0);
        x.wait_front(72);
        x.pop_front(72);
    }
    attn::prologue_compute(p.worker, p.rows, p.full, p.chunk);
    attn::sdpa_compute(p.worker, p.rows, p.full);
    reconfig_data_format<SrcOrder::Reverse>(3, 1);
    pack_reconfig_data_format(16);
    project<3, 1, 16, 24, 8>();
    decoder::finish(p, false);
    decoder::prepare(p, true);
    DataflowBuffer signal(34);
    signal.reserve_back(1);
    signal.push_back(1);
    moe::compute(p.worker);
    decoder::finish(p, true);
}
