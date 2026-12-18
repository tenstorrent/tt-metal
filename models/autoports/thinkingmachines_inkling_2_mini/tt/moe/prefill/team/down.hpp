// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"

namespace ink::moe::prefill::resident {
#ifdef TRISC_PACK
template <bool Restore>
inline void pair_move(
    const volatile Compact* plan,
    uint32_t part,
    uint32_t blocks,
    uint32_t first,
    uint32_t n,
    float* tile,
    float* high,
    float* low) {
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t b = plan->list[part][first + j];
        const uint32_t length = plan->length[b];
        for (uint32_t i = 0; i < length; ++i) {
            const uint32_t token = plan->token[b][i];
            const uint32_t dst = local_block(token, part, blocks) * 2048 + (token % 32 / 16) * 512 + (token % 16) * 16;
            for (uint32_t c = 0; c < 2; ++c) {
                auto* slot = tile + (2 * j + c) * 1024 + i * 16;
                auto copy = [&](float* a, float* b) {
                    float* to = Restore ? a : b;
                    float* from = Restore ? b : a;
                    __riscv_vse32_v_f32m4(to, __riscv_vle32_v_f32m4(from, 16), 16);
                };
                copy(slot, high + dst + c * 1024);
                copy(slot + 256, high + dst + c * 1024 + 256);
                copy(slot + 512, low + dst + c * 1024);
                copy(slot + 768, low + dst + c * 1024 + 256);
            }
        }
    }
}
#endif

inline void project_pair(
    DataflowBuffer& meta, DataflowBuffer& factors, [[maybe_unused]] uint32_t addr, [[maybe_unused]] uint32_t blocks) {
    DataflowBuffer activation(56), weights(48), prior(51), partial(49), result(16), residual(17);
    const uint32_t part = get_arg_val<uint32_t>(0) % 3;
    const uint32_t count = meta.read_tile_value<uint32_t>(0, 1 + part);
    result.reserve_back(output_pages);
    residual.reserve_back(72);
#ifdef TRISC_PACK
    auto* plan = reinterpret_cast<const volatile Compact*>(addr);
    auto* high = reinterpret_cast<float*>(result.get_write_ptr() << 4);
    auto* low = reinterpret_cast<float*>(residual.get_write_ptr() << 4);
    auto prepare = [&](uint32_t first, uint32_t n) {
        prior.reserve_back(2 * n);
        pair_move<true>(plan, part, blocks, first, n, reinterpret_cast<float*>(prior.get_write_ptr() << 4), high, low);
        prior.push_back(2 * n);
    };
    bool pending = false;
#endif
    bool load = true;
    for (uint32_t g = 0; g < count; g += 4) {
        activation.wait_front(36);
        const auto retire = factors.read_tile_value<uint32_t>(0, flags_base + g / 4);
        for (uint32_t j = 0; j < 4 && g + j < count;) {
            // n=2 is safe only for two disjoint blocks of the same expert.
            // Keep each pair aligned to an even index to avoid CB wrapping.
            const uint32_t n = (j % 2 == 0 && (retire & (1u << j)) == 0) ? 2 : 1;
            const uint32_t pages = 2 * n;
#ifdef TRISC_PACK
            if (!pending) {
                prepare(g + j, n);
            }
            pending = false;
#endif
            tile_regs_acquire();
            prior.wait_front(pages);
            reconfig_data_format_srca(51);
            copy_init(51);
            for (uint32_t i = 0; i < pages; ++i) {
                copy_tile(51, i, i);
            }
            prior.pop_front(pages);
            reconfig_data_format<SrcOrder::Reverse>(56, 48);
#ifdef INK_MOE_ROW_MOP
            matmul_block_init<true>(56, 48, 0, 2, n, 9);
#else
            matmul_block_init(56, 48);
#endif
            if (load) {
                weights.wait_front(18);
            }
#ifdef INK_MOE_ROW_MOP
            matmul_block_k<true>(56, 48, j * 9, 0, 0, 0, 2, n, 9, 9, 2);
#else
            for (uint32_t i = 0; i < pages; ++i) {
                for (uint32_t k = 0; k < 9; ++k) {
                    matmul_block(56, 48, (j + i / 2) * 9 + k, 2 * k + i % 2, i, 0, 1, 1, 1);
                }
            }
#endif
            load = (retire & (1u << (j + n - 1))) != 0;
            if (load) {
                weights.pop_front(18);
            }
            tile_regs_commit();
#if defined(INK_MOE_PRIOR) && defined(TRISC_PACK)
            if (!load) {
                const uint32_t next = g + j + n;
                const auto* list = plan->list[part];
                const bool pair =
                    (next % 2 == 0 && next + 1 < count && plan->expert[list[next]] == plan->expert[list[next + 1]]);
                prepare(next, pair ? 2 : 1);
                pending = true;
            }
#endif
            // CB49 and CB51 share eight slots. Their producers advance
            // by identical counts. PACK has already retired the prior at
            // the current offset before overwriting it with the partial.
            partial.reserve_back(pages);
            tile_regs_wait();
            pack_reconfig_data_format(49);
            for (uint32_t i = 0; i < pages; ++i) {
                pack_tile(i, 49);
            }
            tile_regs_release();
            partial.push_back(pages);
            partial.wait_front(pages);
            [[maybe_unused]] const uint32_t ptr = partial.get_tile_address(0);
#ifdef TRISC_PACK
            pair_move<false>(plan, part, blocks, g + j, n, reinterpret_cast<float*>(ptr), high, low);
#endif
            partial.pop_front(pages);
            j += n;
        }
        activation.pop_front(36);
    }
    factors.pop_front(1);
    meta.pop_front(compact_pages);
#ifdef TRISC_PACK
    const auto words = local_pages(blocks, part) * 1024;
    for (uint32_t i = 0; i < words; i += 16) {
        auto hi = __riscv_vle32_v_f32m4(high + i, 16);
        auto lo = __riscv_vle32_v_f32m4(low + i, 16);
        __riscv_vse32_v_f32m4(high + i, __riscv_vfadd_vv_f32m4(hi, lo, 16), 16);
    }
#endif
    result.push_back(output_pages);
}
}  // namespace ink::moe::prefill::resident
