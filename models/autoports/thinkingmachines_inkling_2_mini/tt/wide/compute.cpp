// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/compute.hpp"
#include "shape.hpp"
#include "planes.hpp"
#ifdef INK_LOCAL_QKV
#ifdef INK_WIDE_QKV_TILE
#define INK_GROUP_QKV
#endif
#include "../decoder/local.hpp"
#endif
void kernel_main() {
    const ink::wide::Job p;
    if (p.first >= p.tasks()) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    DataflowBuffer x(0), w(1), out(17);
#ifdef INK_LOCAL_QKV
    bool init_masks = true;
#endif
    if (!p.mlp) {
#if !defined(INK_QKV_PLANES) && !defined(INK_WIDE_HIDE_W)
        w.wait_front(216);
#endif
    }
    for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
        for (unsigned half = 0; half < 2; ++half) {
#if defined(INK_LOCAL_CTRL) && defined(INK_CTRL_REUSE)
            const bool initialize = task == p.first && half == 0;
#ifdef INK_HALF_QKV
            constexpr bool half_qkv = true;
#else
            constexpr bool half_qkv = false;
#endif
#ifdef INK_LOW_QKV
            constexpr bool low = true;
#elif defined(INK_MOE_LOW_X)
            const bool low = p.mlp;
#else
            constexpr bool low = false;
#endif
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, !p.mlp, low, 0, 0, false, half_qkv, initialize);
#elif defined(INK_LOW_QKV)
#ifdef INK_HALF_QKV
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, true, true, 0, 0, false, true);
#else
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, true, true);
#endif
#elif defined(INK_HALF_MLP)
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, false, true, 0, 0, false, true);
#elif defined(INK_MOE_LOW_X)
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, !p.mlp, p.mlp);
#else
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16, !p.mlp);
#endif
        }
        if (p.mlp) {
            continue;
        }
#if defined(INK_WIDE_HIDE_W) && !defined(INK_QKV_PLANES)
        if (task == p.first) {
            w.wait_front(216);
        }
#endif
        x.wait_front(ink::wide::inputs);
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
#ifdef INK_LOW_QKV
        pack_reconfig_data_format(18);
        DataflowBuffer pair(18);
#else
        pack_reconfig_data_format(17);
#endif
#ifdef INK_LOCAL_QKV
        reconfig_data_format<SrcOrder::Reverse>(0, 60);
#ifdef INK_GROUP_QKV
        matmul_block_init<true>(0, 60, 0, 4, 1, 1);
#else
        matmul_block_init(0, 60);
#endif
#ifdef INK_HALF_QKV
        ink::attn::half_inputs<false>();
#endif
#elif defined(INK_WIDE_BLOCK_K) && defined(INK_LOW_QKV) && !defined(INK_QKV_PLANES)
        matmul_block_init<true>(0, 1, 0, 1, 2, 72);
#else
        matmul_block_init(0, 1);
#endif
#ifdef INK_ALTERNATE_X
        ink::attn::half_inputs<false>();
#endif
        for (unsigned slot = 0; slot < 3; ++slot) {
            if (!p.owns(task, p.local + slot * 24)) {
                continue;
            }
            out.reserve_back(1);
            tile_regs_acquire();
#ifdef INK_LOCAL_QKV
            ink::local::resident(slot, init_masks);
            init_masks = false;
#elif defined(INK_QKV_PLANES)
            for (unsigned pass = 0; pass < INK_QKV_PLANES; ++pass) {
                for (unsigned k = 0; k < 72; k += 24) {
                    w.wait_front(24);
                    for (unsigned j = 0; j < 24; ++j) {
                        matmul_block(0, 1, k + j, j, 0, 0, 1, 1, 1);
                        matmul_block(0, 1, k + j + 72, j, 1, 0, 1, 1, 1);
                    }
                    w.pop_front(24);
                }
            }
#elif defined(INK_WIDE_BLOCK_K) && defined(INK_LOW_QKV)
            // Apply the same weight tile to the high and low rows.
            // Accumulate each plane independently in ascending K order.
            matmul_block_k<true>(0, 1, 0, slot * 72, 0, 0, 1, 2, 72, 72, 1);
#else
            for (unsigned j = 0; j < 72; ++j) {
                matmul_block(0, 1, j, slot * 72 + j, 0, 0, 1, 1, 1);
#ifdef INK_LOW_QKV
                matmul_block(0, 1, j + 72, slot * 72 + j, 1, 0, 1, 1, 1);
#endif
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
#ifdef INK_LOW_QKV
            pair.reserve_back(2);
            pack_tile(0, 18);
            pack_tile(1, 18);
            tile_regs_release();
            ink::wide::combine<true>(pair, out, 1);
#else
            pack_tile(0, 17);
            tile_regs_release();
#endif
            out.push_back(1);
        }
        x.pop_front(ink::wide::inputs);
    }
    if (!p.mlp) {
#ifndef INK_QKV_PLANES
        w.pop_front(216);
#endif
    }
}
