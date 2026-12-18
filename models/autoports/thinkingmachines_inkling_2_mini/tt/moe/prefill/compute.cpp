// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../compute.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "layout.hpp"
#if defined(INK_MOE_PAIRED) && defined(INK_MOE_LOW_X)
#include "residual.hpp"
#endif

#ifdef TRISC_PACK
#include <riscv_vector.h>
#endif

namespace ink::moe::prefill {
template <uint32_t Input, uint32_t Output = 0>
inline void tilize_rows() {
    DataflowBuffer raw(Input), x(Output);
    raw.wait_front(72);
    x.reserve_back(72);
    reconfig_data_format_srca(Input);
    pack_reconfig_data_format(Output);
    fast_tilize_init(Input, 72, Output);
    fast_tilize_block(Input, 72, Output);
    fast_tilize_uninit(Input, Output, 72);
    x.push_back(72);
    raw.pop_front(72);
    x.wait_front(72);
}

#ifdef TRISC_PACK
#ifdef INK_MOE_EXACT
template <bool Restore>
inline void copy_partial(
    const volatile Plan* plan, uint32_t block, float* tile, float* dense, uint32_t tiles, uint32_t part) {
    const uint32_t length = plan->length[block];
    dense += (part / row_tiles) * tiles * 1024;
    part %= row_tiles;
    for (uint32_t i = 0; i < 32 && part * 32 + i < length; ++i) {
        const uint32_t pos = plan->items[block][part * 32 + i].token;
        auto* slot = tile + (i / 16) * 512 + (i % 16) * 16;
        auto* row = dense + (pos / 16) * 512 + (pos % 16) * 16;
        for (uint32_t term = 0; term < terms * row_tiles / activation_tiles; ++term) {
            for (uint32_t f = 0; f < 2; ++f) {
                auto* src = (Restore ? row : slot) + f * 256;
                auto* dst = (Restore ? slot : row) + f * 256;
                __riscv_vse32_v_f32m4(dst, __riscv_vle32_v_f32m4(src, 16), 16);
            }
            slot += 512;
            row += tiles * 1024;
        }
    }
}
#else
inline void scatter_add(const volatile Plan* plan, const float* partial, float* output, uint32_t wave) {
    // A slot holds a 32x32 tile for one expert. Token order is compact
    // within each slot, but the dense output uses original token positions.
    for (uint32_t slot = 0; slot < 8; ++slot) {
        const uint32_t block = wave * 8 + slot;
        const uint32_t length = plan->length[block];
        for (uint32_t i = 0; i < length; ++i) {
            const uint32_t pos = plan->items[block][i].token;
            const float* src = partial + slot * 1024 + (i / 16) * 512 + (i % 16) * 16;
            float* dst = output + (pos / 16) * 512 + (pos % 16) * 16;
            for (uint32_t face = 0; face < 2; ++face) {
                auto x = __riscv_vle32_v_f32m4(src + face * 256, 16);
                auto y = __riscv_vle32_v_f32m4(dst + face * 256, 16);
                __riscv_vse32_v_f32m4(dst + face * 256, __riscv_vfadd_vv_f32m4(x, y, 16), 16);
            }
        }
    }
}
#endif
#endif
#ifdef INK_MOE_PAIRED
template <uint32_t Dest>
inline void project_pair() {
    DataflowBuffer weights(1);
    for (uint32_t k = 0; k < 72; k += 8) {
        weights.wait_front(8);
        for (uint32_t j = 0; j < 8; ++j) {
            matmul_block(0, 1, k + j, j, Dest, 0, 1, 1, 1);
            matmul_block(0, 1, k + j + 72, j, Dest + 1, 0, 1, 1, 1);
        }
        weights.pop_front(8);
    }
}
#endif
}  // namespace ink::moe::prefill

void kernel_main() {
    using namespace ink::moe;
    using namespace ink::moe::prefill;
    const uint32_t worker = get_arg_val<uint32_t>(0);
    const uint32_t rows = get_arg_val<uint32_t>(1);
    DataflowBuffer x(0), meta(50), activation(47), weights(48), partial(49), result(16);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    for (uint32_t part = 0; part < router_rows && worker * router_rows + part < rows; part += router_step) {
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A) || defined(INK_MOE_SHARE_INPUT)
        tilize_rows<7, router_input>();
#else
        tilize_rows<6>();
#endif
        for (uint32_t col = 0; col < 4; ++col) {
            reconfig_data_format<SrcOrder::Reverse>(router_input, 1);
            matmul_block_init(router_input, 1);
            tile_regs_acquire();
            project_into<router_input, 1, 8>(0);
#ifdef INK_MOE_LOW_X
            ink_residual_tile<false>(0);
#endif
            sigmoid_tile_init();
            sigmoid_tile(0);
            load_scalar_tile<43>(1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 1);
            store_tiles<44, 2>();
        }
        DataflowBuffer(router_input).pop_front(72);
    }
    meta.wait_front(plan_pages);
    const uint32_t waves = meta.read_tile_value<uint32_t>(0, 0);
    [[maybe_unused]] const uint32_t plan_addr = meta.get_tile_address(0);
    const uint32_t tiles = (rows + 31) / 32;
#ifdef INK_MOE_OUTER
    DataflowBuffer factors(52);
    factors.wait_front(1);
#endif
    result.reserve_back(terms * tiles);
    for (uint32_t wave = 0; wave < waves; ++wave) {
        tilize_rows<7>();
#ifdef INK_MOE_PAIRED
#ifdef INK_MOE_STAGED
        tilize_rows<55>();
#else
        tilize_rows<7>();
#endif
        x.wait_front(144);
#endif
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
        matmul_block_init(0, 1);
        tile_regs_acquire();
#ifdef INK_MOE_PAIRED
        project_pair<0>();
        project_pair<2>();
#else
        project_into<0, 1, 8>(0);
        project_into<0, 1, 8>(1);
#endif
#if defined(INK_MOE_LOW_X) && defined(INK_MOE_PAIRED)
        ink_full_residual_tile<false>(0);
        ink_full_residual_tile<false>(2);
#elif defined(INK_MOE_LOW_X)
        ink_residual_tile<false>(0);
        ink_residual_tile<false>(1);
#endif
#ifdef INK_MOE_OUTER
        const auto gate_factor = factors.read_tile_value<uint32_t>(0, 2 * wave);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, gate_factor);
#if defined(INK_MOE_PAIRED) && defined(INK_MOE_LOW_X)
        mul_unary_tile(2, gate_factor);
#else
        mul_unary_tile(1, gate_factor);
#ifdef INK_MOE_PAIRED
        mul_unary_tile(2, gate_factor);
        mul_unary_tile(3, gate_factor);
#endif
#endif
#endif
        situ_glu_tile_init();
#if defined(INK_MOE_PAIRED) && !defined(INK_MOE_LOW_X)
        situ_glu_tile(0, 2, 0);
        situ_glu_tile(1, 3, 1);
        load_scalar_tile<45>(2);
        load_scalar_tile<45>(3);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 3, 1);
#else
        situ_glu_tile(0, input_tiles, 0);
        load_scalar_tile<45>(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
#endif
#ifdef INK_MOE_OUTER
        const auto down_factor = factors.read_tile_value<uint32_t>(0, 2 * wave + 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, down_factor);
#if defined(INK_MOE_PAIRED) && !defined(INK_MOE_LOW_X)
        mul_unary_tile(1, down_factor);
#endif
#endif
#if defined(INK_MOE_LOW_A) && defined(INK_MOE_PAIRED)
        ink_full_residual_tile<true>(0);
#elif defined(INK_MOE_LOW_A)
        ink_residual_tile<true>(0);
#endif
        store_tiles<46, activation_tiles>();
        x.pop_front(72 * input_tiles);

        activation.wait_front(72 * activation_tiles);
#ifdef INK_MOE_REUSE_DOWN
        const uint32_t retire = factors.read_tile_value<uint32_t>(0, 768 + wave);
#endif
#ifndef INK_MOE_EXACT
        reconfig_data_format<SrcOrder::Reverse>(47, 48);
        matmul_block_init(47, 48);
#endif
        for (uint32_t slot = 0; slot < 8; ++slot) {
            for (uint32_t part = 0; part < activation_tiles; ++part) {
#ifdef INK_MOE_EXACT
                // Restore each token's accumulator before its first dot product
                // for this expert. This preserves the decoder's FP32 sum order.
                DataflowBuffer prior(51);
                prior.reserve_back(1);
#ifdef TRISC_PACK
                auto* dense = reinterpret_cast<float*>(result.get_write_ptr() << 4);
                auto* plan = reinterpret_cast<const volatile Plan*>(plan_addr);
                copy_partial<true>(
                    plan, wave * 8 + slot, reinterpret_cast<float*>(prior.get_write_ptr() << 4), dense, tiles, part);
#endif
                prior.push_back(1);
#endif
                tile_regs_acquire();
#ifdef INK_MOE_EXACT
                load_scalar_tile<51>(0);
                reconfig_data_format<SrcOrder::Reverse>(47, 48);
                matmul_block_init(47, 48);
#endif
                weights.wait_front(9);
                for (uint32_t j = 0; j < 9; ++j) {
#ifdef INK_MOE_COLUMNS
                    const uint32_t tile = (j * 8 + slot) * activation_tiles + part;
#else
                    const uint32_t tile = slot * 9 + j;
#endif
                    matmul_block(47, 48, tile, j, 0, 0, 1, 1, 1);
                }
#ifdef INK_MOE_REUSE_DOWN
                if (part + 1 == activation_tiles && (retire & (1u << slot)))
#endif
                {
                    weights.pop_front(9);
                }
                store_tiles<49>();
#ifdef INK_MOE_EXACT
                partial.wait_front(1);
                [[maybe_unused]] const auto ptr = partial.get_tile_address(0);
#ifdef TRISC_PACK
                copy_partial<false>(plan, wave * 8 + slot, reinterpret_cast<float*>(ptr), dense, tiles, part);
#endif
                partial.pop_front(1);
#endif
            }
        }
        activation.pop_front(72 * activation_tiles);
#ifndef INK_MOE_EXACT
        // UNPACK waits for all eight packs to retire before sending the
        // address to PACK. Only PACK reuses this memory on the next wave.
        partial.wait_front(8);
        [[maybe_unused]] const uint32_t src = partial.get_tile_address(0);
#ifdef TRISC_PACK
        scatter_add(
            reinterpret_cast<const volatile Plan*>(plan_addr),
            reinterpret_cast<const float*>(src),
            reinterpret_cast<float*>(result.get_write_ptr() << 4),
            wave);
#endif
        partial.pop_front(8);
#endif
    }
#ifdef INK_MOE_OUTER
    factors.pop_front(1);
#endif
    meta.pop_front(plan_pages);
#if defined(TRISC_PACK) && defined(INK_MOE_LOW_A)
    auto* high = reinterpret_cast<float*>(result.get_write_ptr() << 4);
    auto* low = high + tiles * 1024;
    for (uint32_t i = 0; i < tiles * 1024; i += 16) {
        auto hi = __riscv_vle32_v_f32m4(high + i, 16);
        auto lo = __riscv_vle32_v_f32m4(low + i, 16);
        __riscv_vse32_v_f32m4(high + i, __riscv_vfadd_vv_f32m4(hi, lo, 16), 16);
    }
#endif
    result.push_back(terms * tiles);
}
