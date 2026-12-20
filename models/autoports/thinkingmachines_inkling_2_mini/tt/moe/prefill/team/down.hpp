// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"

namespace ink::moe::prefill::resident {
#ifdef TRISC_PACK
#ifdef INK_MOE_PLAN_ADDR
// Keep the four contiguous face pointers live through the gather/scatter
// loop. Separating a single stripe bounds register pressure in TRISC2.
template <bool Restore>
__attribute__((noinline)) void tile_move(
    const volatile uint16_t* tokens,
    uint32_t n,
    float* __restrict__ tile,
    float* __restrict__ high,
    float* __restrict__ low) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t dst = tokens[i] & 0xfff0;
        float* d = tile + i * 16;
        if constexpr (Restore) {
            auto a = __riscv_vle32_v_f32m4(high + dst, 16);
            auto b = __riscv_vle32_v_f32m4(high + dst + 256, 16);
            auto c = __riscv_vle32_v_f32m4(low + dst, 16);
            auto e = __riscv_vle32_v_f32m4(low + dst + 256, 16);
            __riscv_vse32_v_f32m4(d, a, 16);
            __riscv_vse32_v_f32m4(d + 256, b, 16);
            __riscv_vse32_v_f32m4(d + 512, c, 16);
            __riscv_vse32_v_f32m4(d + 768, e, 16);
        } else {
            auto a = __riscv_vle32_v_f32m4(d, 16);
            auto b = __riscv_vle32_v_f32m4(d + 256, 16);
            auto c = __riscv_vle32_v_f32m4(d + 512, 16);
            auto e = __riscv_vle32_v_f32m4(d + 768, 16);
            __riscv_vse32_v_f32m4(high + dst, a, 16);
            __riscv_vse32_v_f32m4(high + dst + 256, b, 16);
            __riscv_vse32_v_f32m4(low + dst, c, 16);
            __riscv_vse32_v_f32m4(low + dst + 256, e, 16);
        }
    }
}
#endif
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
#ifdef INK_MOE_PLAN_ADDR
        (void)blocks;
        for (uint32_t c = 0; c < 2; ++c) {
            tile_move<Restore>(plan->token[b], length, tile + (2 * j + c) * 1024, high + c * 1024, low + c * 1024);
        }
#else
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
#endif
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
#ifndef INK_MOE_RESTORE_DM
    auto prepare = [&](uint32_t first, uint32_t n) {
        lap<4>();
        prior.reserve_back(2 * n);
        pair_move<true>(plan, part, blocks, first, n, reinterpret_cast<float*>(prior.get_write_ptr() << 4), high, low);
        prior.push_back(2 * n);
        lap<5>();
    };
    bool pending = false;
#endif
#endif
#if defined(INK_MOE_SCATTER_DM) || defined(INK_MOE_RESTORE_DM)
    DataflowBuffer done(55);
#endif
#ifdef INK_MOE_SCATTER_DM
    uint32_t in_flight = 0;
#endif
#if defined(INK_MOE_SUM) || defined(INK_MOE_DIRECT_LOW)
    // The second row's destination pair now holds the first row's
    // local partials. Each W2 restore must obey the same grouping.
    constexpr bool pair_rows = false;
#else
    constexpr bool pair_rows = true;
#endif
    bool load = true;
    for (uint32_t g = 0; g < count; g += 4) {
        activation.wait_front(36);
        const auto retire = factors.read_tile_value<uint32_t>(0, flags_base + g / 4);
        for (uint32_t j = 0; j < 4 && g + j < count;) {
            // Keep pairs at even indices to avoid wrapping the shared ring.
#ifdef INK_MOE_DISJOINT
            const bool distinct = (retire & (16u << j)) != 0;
#else
            constexpr bool distinct = false;
#endif
            const uint32_t n = (pair_rows && j % 2 == 0 && (distinct || (retire & (1u << j)) == 0)) ? 2 : 1;
            const uint32_t pages = 2 * n;
#if defined(TRISC_PACK) && !defined(INK_MOE_RESTORE_DM)
            if (!pending) {
                prepare(g + j, n);
            }
            pending = false;
#endif
            tile_regs_acquire();
#ifndef INK_MOE_W2_PARTIALS
            prior.wait_front(pages);
            reconfig_data_format_srca(51);
            copy_init(51);
            for (uint32_t i = 0; i < pages; ++i) {
                copy_tile(51, i, i);
#ifdef INK_MOE_DIRECT_LOW
                copy_tile(51, i, i + 2);
#endif
            }
            prior.pop_front(pages);
#endif
#ifdef INK_MOE_PLANES
            init_precise<56, 48, 2>();
#else
            reconfig_data_format<SrcOrder::Reverse>(56, 48);
#ifdef INK_MOE_ROW_MOP
            matmul_block_init<true>(56, 48, 0, 2, distinct ? 1 : n, 9);
#else
            matmul_block_init(56, 48);
#endif
#endif
            if (load) {
                weights.wait_front(18);
            }
#ifdef INK_MOE_PLANES
            for (uint32_t row = 0; row < n; ++row) {
                for (uint32_t k = 0; k < 9; ++k) {
                    precise_product<56, 48, 2>((j + row) * 9 + k, 2 * k, 2 * row);
                }
            }
#elif defined(INK_MOE_ROW_MOP)
#ifdef INK_MOE_DISJOINT
            if (distinct) {
                // Separate weights, independent tokens. Keep both results
                // in DEST while the reader advances to the next expert.
                matmul_block_k<true>(56, 48, j * 9, 0, 0, 0, 2, 1, 9, 9, 2);
                weights.pop_front(18);
                weights.wait_front(18);
                matmul_block_k<true>(56, 48, (j + 1) * 9, 0, 2, 0, 2, 1, 9, 9, 2);
            } else
#endif
            {
                matmul_block_k<true>(56, 48, j * 9, 0, 0, 0, 2, n, 9, 9, 2);
            }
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
#ifdef INK_MOE_DIRECT_LOW
            ink_select_low_tile(0);
            ink_select_low_tile(1);
#endif
#ifdef INK_MOE_W2_PARTIALS
#ifndef INK_MOE_DIRECT_LOW
#error "Separate W2 dots require direct low products"
#endif
            // The low faces now live in tiles 0 and 1. Reuse destinations
            // 2 and 3 to add the gathered FP32 sums after the expert dots.
            prior.wait_front(2);
            reconfig_data_format_srca(51);
            copy_init(51);
            copy_tile(51, 0, 2);
            copy_tile(51, 1, 3);
            prior.pop_front(2);
            add_binary_tile_init();
            add_binary_tile(2, 0, 0);
            add_binary_tile(3, 1, 1);
#endif
            tile_regs_commit();
#if defined(INK_MOE_PRIOR) && defined(TRISC_PACK) && !defined(INK_MOE_RESTORE_DM)
#ifdef INK_MOE_SCATTER_DM
            if (!load && in_flight == 0 && j + n < 4) {
#else
            if (!load && !distinct) {
#endif
                const uint32_t next = g + j + n;
                const auto* list = plan->list[part];
                const bool pair =
                    (pair_rows && next % 2 == 0 && next + 1 < count &&
                     plan->expert[list[next]] == plan->expert[list[next + 1]]);
                // A different expert in either pair could alias a pending
                // token in the other. Defer that restore until after scatter.
#ifdef INK_MOE_DISJOINT
                if (pair || next % 2 || next + 1 == count)
#endif
                {
                    prepare(next, pair ? 2 : 1);
                    pending = true;
                }
            }
#endif
            // CB49 and CB51 share eight slots. Their producers advance
            // by identical counts. PACK has already retired the prior at
            // the current offset before overwriting it with the partial.
            lap<6>();
            partial.reserve_back(pages);
            tile_regs_wait();
            lap<7>();
            pack_reconfig_data_format(49);
            for (uint32_t i = 0; i < pages; ++i) {
                pack_tile(i, 49);
            }
            tile_regs_release();
            partial.push_back(pages);
#ifdef INK_MOE_SCATTER_DM
            lap<8>();
            ++in_flight;
            if (load || in_flight == 2 || j + n == 4) {
                // UNPACK relays each BRISC completion to MATH and PACK.
                // PACK must wait before restoring any dependent rows.
                do {
                    done.wait_front(1);
                    (void)done.get_tile_address(0);
                    done.pop_front(1);
                } while (--in_flight);
            }
            lap<9>();
#else
            partial.wait_front(pages);
            [[maybe_unused]] const uint32_t ptr = partial.get_tile_address(0);
#ifdef TRISC_PACK
            lap<8>();
            pair_move<false>(plan, part, blocks, g + j, n, reinterpret_cast<float*>(ptr), high, low);
#endif
            lap<9>();
            partial.pop_front(pages);
#ifdef INK_MOE_RESTORE_DM
            done.reserve_back(1);
            done.push_back(1);
#endif
#endif
            j += n;
        }
        activation.pop_front(36);
    }
    factors.pop_front(1);
    meta.pop_front(compact_pages);
#ifdef TRISC_PACK
    lap<10>();
    const auto words = local_pages(blocks, part) * 1024;
    for (uint32_t i = 0; i < words; i += 16) {
        auto hi = __riscv_vle32_v_f32m4(high + i, 16);
        auto lo = __riscv_vle32_v_f32m4(low + i, 16);
        __riscv_vse32_v_f32m4(high + i, __riscv_vfadd_vv_f32m4(hi, lo, 16), 16);
    }
#endif
    lap<11>();
    result.push_back(output_pages);
}
}  // namespace ink::moe::prefill::resident
