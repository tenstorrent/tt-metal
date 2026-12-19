// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/compute.hpp"
#include "../wide/planes.hpp"
#include "shape.hpp"
#ifdef INK_LOCAL_QKV
#ifdef INK_WIDE_QKV_TILE
#define INK_GROUP_QKV
#endif
#include "../decoder/local.hpp"
#endif

void kernel_main() {
    const ink::distributed::Job p;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
#ifdef INK_HALF_QKV
    constexpr bool half_qkv = true;
#else
    constexpr bool half_qkv = false;
#endif
    for (unsigned slot = p.first(); p.own(slot); ++slot) {
        for (unsigned half = 0; half < 2; ++half) {
#if defined(INK_LOCAL_CTRL) && defined(INK_CTRL_REUSE)
            const bool initialize = slot == p.first() && half == 0;
#else
            constexpr bool initialize = true;
#endif
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, !p.mlp, true, 0, 0, false, half_qkv, initialize);
        }
    }
#ifndef INK_ROW_PRODUCER
    if (p.mlp) {
        return;
    }
    DataflowBuffer x(0), w(1), out(17), pair(18);
#ifdef INK_ROW_OWNER
    constexpr unsigned tiles = 144;
#else
    constexpr unsigned tiles = 216;
#endif
    w.wait_front(tiles);
    reconfig_data_format<SrcOrder::Reverse>(0, 1);
    pack_reconfig_data_format(18);
#ifdef INK_LOCAL_QKV
    // CB60 belongs to controller masks until every local task retires.
    // Both streams consume full two-slot rings.
    reconfig_data_format<SrcOrder::Reverse>(0, 60);
#if defined(INK_GROUP_QKV) && defined(INK_ROW_PULL)
    matmul_block_init(0, 60, 0, 4, 2, 1);
#elif defined(INK_GROUP_QKV)
    matmul_block_init<true>(0, 60, 0, 4, 1, 1);
#elif defined(INK_QKV_PAIR) && defined(INK_ROW_PULL)
    matmul_block_init<true>(0, 60, 0, 1, 2, 1);
#else
    matmul_block_init(0, 60);
#endif
#ifdef INK_HALF_QKV
    // CB20 contains the same raw 16-bit words as the replicated path.
    // Switch formats only after all controller products have retired.
    ink::attn::half_inputs<false>();
#endif
    bool init_masks = true;
#elif defined(INK_ROW_BLOCK)
#ifdef INK_ROW_PULL
    matmul_block_init<true>(0, 1, 0, 1, 2, 1);
#else
    matmul_block_init<true>(0, 1, 0, 1, 2, 72);
#endif
#else
    matmul_block_init(0, 1);
#endif
#ifdef INK_ALTERNATE_X
    ink::attn::half_inputs<false>();
#endif
#ifdef INK_ROW_OWNER
    for (unsigned i = p.begin(); i < p.end(); ++i) {
        x.wait_front(144);
        {
            const auto k = p.column(i) - p.column(p.begin());
#else
    for (unsigned slot = 0; p.task(slot) < p.tasks(); ++slot) {
        x.wait_front(144);
        for (unsigned k = 0; k < 3; ++k) {
            if (!p.projects(slot, p.local + k * 24)) {
                continue;
            }
#endif
            out.reserve_back(1);
            tile_regs_acquire();
#ifdef INK_LOCAL_QKV
#ifdef INK_ROW_PULL
            ink::local::resident<true>(k, init_masks);
#else
            ink::local::resident(k, init_masks);
#endif
            init_masks = false;
#elif defined(INK_ROW_BLOCK)
#ifdef INK_ROW_PULL
            for (unsigned j = 0; j < 72; ++j) {
                matmul_block<true>(0, 1, 2 * j, 72 * k + j, 0, 0, 1, 2, 1);
            }
#else
            // Planar high and low activations are 72 tiles apart.
            matmul_block_k<true>(0, 1, 0, 72 * k, 0, 0, 1, 2, 72, 72, 1);
#endif
#else
            for (unsigned j = 0; j < 72; ++j) {
#ifdef INK_ROW_PULL
                matmul_block(0, 1, j * 2, k * 72 + j, 0, 0, 1, 1, 1);
                matmul_block(0, 1, j * 2 + 1, k * 72 + j, 1, 0, 1, 1, 1);
#else
                matmul_block(0, 1, j, k * 72 + j, 0, 0, 1, 1, 1);
                matmul_block(0, 1, j + 72, k * 72 + j, 1, 0, 1, 1, 1);
#endif
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            pair.reserve_back(2);
            pack_tile(0, 18);
            pack_tile(1, 18);
            tile_regs_release();
            ink::wide::combine<true>(pair, out, 1);
            out.push_back(1);
        }
        x.pop_front(144);
    }
    w.pop_front(tiles);
#endif
}
