// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/situ_glu.h"
#ifdef INK_MOE_SITU
#include "situ.hpp"
#endif
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef INK_MOE_PLANES
#include "planes.hpp"
#ifdef INK_MOE_FOLD
#include "fold.hpp"
#endif
#endif
#ifdef INK_MOE_OUTER
#include "precision.hpp"
#endif
#if defined(INK_MOE_PUSH) || defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
#include "overlap.hpp"
#endif

namespace ink::moe {
template <uint32_t X, uint32_t W, uint32_t Block, bool Expert = false>
inline void project_into(uint32_t dst, uint32_t k_tiles = 72) {
    DataflowBuffer weights(W);
    for (uint32_t k = 0; k < k_tiles; k += Block) {
#ifdef INK_MOE_PUSH
        if constexpr (X == 47) {
            // CB47 has been reserved in full. B1 publishes its final
            // stripes while the first set is already in the down matmul.
            if (k_tiles > prefix) {
                if constexpr (prefix > pushed) {
                    if (k == pushed) {
                        DataflowBuffer(47).wait_front(prefix);
                    }
                }
                if (k == prefix) {
                    DataflowBuffer(47).wait_front(72);
                }
            }
        }
#endif
        weights.wait_front(Block);
        for (uint32_t j = 0; j < Block; ++j) {
#ifdef INK_MOE_PLANES
            if constexpr (Expert) {
                precise_product<X, W>(k + j, j, dst);
            } else
#endif
            {
                matmul_block(X, W, k + j, j, dst, 0, 1, 1, 1);
            }
        }
        weights.pop_front(Block);
    }
}

// Slots 0..3 correspond to consecutive pairs of K classes in the
// checkpoint expansion. Grouped decode restores these same slot IDs.
inline void merge_router_groups() {
#ifdef INK_ROUTE_SIGNS
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    sub_binary_tile(2, 3, 2);
    add_binary_tile_init();
#else
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
#endif
    add_binary_tile(0, 2, 0);
}

template <uint32_t X, uint32_t W, uint32_t Block>
inline void project_router() {
#ifdef INK_HALF_MLP
    ink::attn::half_inputs();
#endif
    // Each plane has its own weight stream and reads the same input.
#ifdef INK_ROUTE_SUM
    static_assert(INK_ROUTE_PLANES == 8);
    for (unsigned p = 0; p < INK_ROUTE_PLANES; ++p) {
        project_into<X, W, Block>(p / 2);
    }
    merge_router_groups();
#elif defined(INK_ROUTE_PLANES)
    for (unsigned p = 0; p < INK_ROUTE_PLANES; ++p) {
        project_into<X, W, Block>(0);
    }
#else
    project_into<X, W, Block>(0);
#endif
}

template <uint32_t Id>
inline void load_scalar_tile(uint32_t dst) {
    DataflowBuffer b(Id);
    b.wait_front(1);
    reconfig_data_format_srca(Id);
    copy_init(Id);
    copy_tile(Id, 0, dst);
    b.pop_front(1);
}

template <uint32_t Id, uint32_t Count = 1>
inline void store_tiles() {
    DataflowBuffer out(Id);
    tile_regs_commit();
    out.reserve_back(Count);
    tile_regs_wait();
#ifdef INK_MOE_CAPTURE
    if constexpr (Id == 46) {
        // Capture the two activation terms, scaled up projection and
        // route weight before the normal BF16 pack releases DEST.
        DataflowBuffer snapshot(61);
        snapshot.reserve_back(4);
        pack_reconfig_data_format(61);
        for (unsigned i = 0; i < 4; ++i) {
            pack_tile(i, 61);
        }
        snapshot.push_back(4);
    }
#endif
    pack_reconfig_data_format(Id);
    for (uint32_t i = 0; i < Count; ++i) {
        pack_tile(i, Id);
    }
    tile_regs_release();
    out.push_back(Count);
}

template <uint32_t Id, uint32_t Block = 8>
inline void gate_and_up() {
#if defined(INK_MOE_ORDER_PAIR) || defined(INK_MOE_CACHE_PAIR)
    // Gate and up at the same K share a copy of the input faces.
    // Each read burst contains four adjacent K pairs.
    static_assert(Block == 8 && (Id == 1 || Id == 51));
    DataflowBuffer weights(Id);
    init_precise<0, Id, 2>();
    tile_regs_acquire();
    for (unsigned k = 0; k < 72; k += 4) {
        weights.wait_front(8);
        for (unsigned j = 0; j < 4; ++j) {
            precise_product<0, Id, 2>(k + j, 2 * j, 0);
        }
        weights.pop_front(8);
    }
#else
#ifdef INK_MOE_PLANES
    init_precise<0, Id>();
#else
    reconfig_data_format<SrcOrder::Reverse>(0, Id);
    matmul_block_init(0, Id);
#endif
    tile_regs_acquire();
    project_into<0, Id, Block, true>(0);
    project_into<0, Id, Block, true>(1);
#endif
}

inline void compute(uint32_t worker) {
    DataflowBuffer x(0), count(50), activation(47);
    x.wait_front(72);
#ifdef INK_MOE_GROUP
#if !defined(INK_ROUTE_SUM) || !defined(INK_MOE_BLOCK) || INK_ROUTE_PLANES != 8
#error "A group needs two router planes per worker in the down projection buffer"
#endif
    if (worker < 16) {
        reconfig_data_format<SrcOrder::Reverse>(0, 48);
        matmul_block_init(0, 48);
#ifdef INK_HALF_MLP
        ink::attn::half_inputs();
#endif
        tile_regs_acquire();
        project_into<0, 48, 24>(0);
        project_into<0, 48, 24>(0);
        // Only the writer consumes CB44. Keep CB49 on the PACK to
        // UNPACK path for accumulation across multiple expert waves.
        // Send a whole rotation so the score pair still starts at zero.
        DataflowBuffer scores(44);
        tile_regs_commit();
        scores.reserve_back(2);
        tile_regs_wait();
        pack_reconfig_data_format(44);
        pack_tile(0, 44);
        pack_tile(0, 44);
        tile_regs_release();
        scores.push_back(2);
    }
    if (worker < 4) {
        // The index of each term is its old accumulator index.
        // A full rotation leaves the routing scratch at the same base.
        DataflowBuffer partials(42);
        partials.wait_front(6);
        tile_regs_acquire();
        reconfig_data_format_srca(42);
        copy_init(42);
        for (unsigned i = 0; i < 4; ++i) {
            copy_tile(42, 1 + i, i);
        }
        partials.pop_front(6);
        merge_router_groups();
#else
    if (worker < 4) {
#ifdef INK_MOE_BLOCK
        reconfig_data_format<SrcOrder::Reverse>(0, 48);
        matmul_block_init(0, 48);
        tile_regs_acquire();
        project_router<0, 48, 24>();
#else
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
        matmul_block_init(0, 1);
        tile_regs_acquire();
        project_router<0, 1, 8>();
#endif
#endif
#ifdef INK_MOE_LOW_X
        merge_input_tile<true>(0);
#endif
        sigmoid_tile_init();
        sigmoid_tile(0);
        load_scalar_tile<43>(1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 1);
        store_tiles<44, 2>();
    }
    count.wait_front(1);
    const uint32_t waves = count.read_tile_value<uint32_t>(0, 0);
#ifdef INK_MOE_SINGLE
#ifndef INK_MOE_SITU
#error "INK_MOE_SINGLE requires INK_MOE_SITU"
#endif
#ifdef INK_MOE_FOLD_SHORT
#if !defined(INK_MOE_FOLD) || defined(INK_MOE_RESIDENT)
#error "Short gate needs at most three rows per expert"
#endif
    [[maybe_unused]] constexpr bool single = true;
#else
    const bool single = count.read_tile_value<uint32_t>(0, 34) == 1;
#endif
#elif defined(INK_MOE_SITU)
    constexpr bool single = false;
#endif
#ifdef INK_MOE_TRIM
    const uint32_t tail = count.read_tile_value<uint32_t>(0, 1);
#endif
#ifndef INK_MOE_OUTER
    count.pop_front(1);
#endif
#ifdef INK_MOE_ORDER_PAIR
    clear_masks<32>();
#elif defined(INK_MOE_CACHE)
    clear_masks<24>();
#endif
    for (uint32_t wave = 0; wave < waves; ++wave) {
#ifdef INK_MOE_TRIM
        const uint32_t live = wave + 1 == waves ? tail : 8;
        if (worker < 9 * live) {
#endif
#if defined(INK_MOE_FOLD) && !defined(INK_MOE_RESIDENT)
#if (defined(INK_MOE_PUSH) && !defined(INK_MOE_FOLD_PUSH)) || !defined(INK_MOE_TRIM) || !defined(INK_MOE_LOW_A) || \
    !defined(INK_MOE_LOW_X)
#error "Folded decode needs trimmed ordered stripes with both activation terms"
#endif
            const unsigned code = count.read_tile_value<uint32_t>(0, 64 + wave * 8 + worker / 9);
#ifdef INK_MOE_FOLD_BOTH
            fold::narrow_both(code, worker);
#else
#ifdef INK_MOE_FOLD_MATES
            const unsigned role = count.read_tile_value<uint32_t>(0, 35 + wave) >> 16;
#else
            constexpr unsigned role = 0;
#endif
            if (worker < 9 * INK_MOE_WRITER_ROWS) {
                fold::narrow_gate<51>(code, role);
            } else {
                fold::narrow_gate<1>(code, role);
            }
#endif
#else
#ifdef INK_MOE_WRITER_ROWS
        if (worker < 9 * INK_MOE_WRITER_ROWS) {
            gate_and_up<51>();
#if defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
        } else if (split_w13(worker)) {
            // Both weight streams have the same BF16 tile format.
            reconfig_data_format<SrcOrder::Reverse>(0, 51);
            matmul_block_init(0, 51);
            tile_regs_acquire();
            project_into<0, 51, 8>(0);
            project_into<0, 48, 24>(1);
#endif
        } else
#endif
        {
#ifdef INK_MOE_W13
            gate_and_up<48, 24>();
#else
            gate_and_up<1>();
#endif
        }
#endif
#ifdef INK_MOE_FOLD_GLU
            const auto gate_factor = count.read_tile_value<uint32_t>(0, 2 + 2 * wave);
            const auto down_factor = count.read_tile_value<uint32_t>(0, 3 + 2 * wave);
            load_scalar_tile<45>(2);
            ink_folded_gate(gate_factor, down_factor);
#else
#ifdef INK_MOE_LOW_X
#ifdef INK_MOE_DIRECT_LOW
        ink_select_low_tile(0);
        ink_select_low_tile(1);
#endif
        merge_input_tile<false>(0);
        merge_input_tile<false>(1);
#endif
#ifdef INK_MOE_OUTER
        const auto gate_factor = count.read_tile_value<uint32_t>(0, 2 + 2 * wave);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, gate_factor);
        mul_unary_tile(1, gate_factor);
#endif
        // Uses 4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25).
#ifdef INK_MOE_SITU
        ink_situ_tile(single);
#else
        situ_glu_tile_init();
        situ_glu_tile(0, 1, 0);
#endif
        load_scalar_tile<45>(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
#ifdef INK_MOE_OUTER
        const auto down_factor = count.read_tile_value<uint32_t>(0, 3 + 2 * wave);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, down_factor);
#endif
#ifdef INK_MOE_LOW_A
        ink_residual_tile<true>(0);
#endif
#endif
#ifdef INK_MOE_FOLD_ACT
            fold::emit_activation(code);
#else
        store_tiles<46>();
#endif
#ifdef INK_MOE_TRIM
        }
#endif

#if defined(INK_MOE_PUSH) && defined(INK_MOE_TRIM)
        // On a trimmed last wave there may be no second wait in
        // project_into. The generic receive path always pushes 72 tiles.
        activation.wait_front(live * 9 <= prefix ? 72 : pushed);
#elif defined(INK_MOE_PUSH)
        activation.wait_front(pushed);
#else
        activation.wait_front(72);
#endif
#if defined(INK_MOE_FOLD) && !defined(INK_MOE_RESIDENT)
        fold::narrow_down(wave, waves, live);
        activation.pop_front(72);
#elif defined(INK_MOE_W2_PARTIALS) && !defined(INK_MOE_RESIDENT)
#if !defined(INK_MOE_TRIM) || !defined(INK_MOE_LOW_A) || !defined(INK_MOE_PLANES) || defined(INK_MOE_PUSH) || \
    defined(INK_MOE_SUM)
#error "W2 partials require a full wave publication and ordered trimmed planes"
#endif
        // Each expert starts from a fresh matmul destination. The first
        // completed dot is the first sum, so no SFPU op reads a blank tile.
        DataflowBuffer weights(48);
        for (uint32_t e = 0; e < live; ++e) {
            tile_regs_acquire();
            const bool has_sum = wave != 0 || e != 0;
            if (has_sum) {
                load_scalar_tile<49>(1);
            }
            init_precise<47, 48>();
            weights.wait_front(9);
            for (uint32_t k = 0; k < 9; ++k) {
                precise_product<47, 48>(9 * e + k, k, 0);
            }
            weights.pop_front(9);
#ifdef INK_MOE_DIRECT_LOW
            ink_select_low_tile(0);
#endif
            if (has_sum) {
                add_binary_tile_init();
                add_binary_tile(1, 0, 0);
            }
            if (wave + 1 == waves && e + 1 == live) {
                ink_residual_tile<false>(0);
                store_tiles<16>();
            } else {
                store_tiles<49>();
            }
        }
        activation.pop_front(72);
#else
        tile_regs_acquire();
#if defined(INK_MOE_SUM) && INK_MOE_SUM != 3
        if (wave == 0) {
            // Matmul can start from cleared DST. The first SFPU
            // addition needs the previous sum explicitly written.
            DataflowBuffer initial(49);
            initial.reserve_back(1);
#ifdef TRISC_PACK
            auto* p = reinterpret_cast<uint32_t*>(initial.get_write_ptr() << 4);
            const auto zero = __riscv_vmv_v_x_u32m8(0, 32);
            for (unsigned j = 0; j < 1024; j += 32) {
                __riscv_vse32_v_u32m8(p + j, zero, 32);
            }
#endif
            initial.push_back(1);
        }
        load_scalar_tile<49>(0);
#else
        if (wave != 0) {
#ifdef INK_MOE_DIRECT_LOW
            DataflowBuffer prior(49);
            prior.wait_front(1);
            reconfig_data_format_srca(49);
            copy_init(49);
            copy_tile(49, 0, 0);
            copy_tile(49, 0, 2);
            prior.pop_front(1);
#else
            load_scalar_tile<49>(0);
#endif
        }
#endif
#ifdef INK_MOE_PLANES
        init_precise<47, 48>();
#else
        reconfig_data_format<SrcOrder::Reverse>(47, 48);
        matmul_block_init(47, 48);
#endif
#ifdef INK_MOE_TRIM
        project_into<47, 48, 9, true>(0, 9 * live);
#else
        project_into<47, 48, 9, true>(0);
#endif
        activation.pop_front(72);
#ifdef INK_MOE_DIRECT_LOW
        ink_select_low_tile(0);
#endif
        if (wave + 1 == waves) {
#ifdef INK_MOE_LOW_A
            ink_residual_tile<false>(0);
#endif
            store_tiles<16>();
        } else {
            store_tiles<49>();
        }
#endif
    }
#ifdef INK_MOE_OUTER
    count.pop_front(1);
#endif
    x.pop_front(72);
}
}  // namespace ink::moe
