// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef INK_MOE_FOLD
#include "../team/fold.hpp"
#elif defined(INK_MOE_TEAM)
#include "../team/down.hpp"
#else
#include "compact.hpp"
#endif

namespace ink::moe::prefill::resident {
#ifdef TRISC_PACK
template <bool Restore>
inline void move(const volatile Compact* plan, uint32_t block, uint32_t n, float* tile, float* high, float* low) {
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t length = plan->length[block + j];
        for (uint32_t i = 0; i < length; ++i) {
            const uint32_t token = plan->token[block + j][i];
            const uint32_t dst = (token / 16) * 512 + (token % 16) * 16;
            float* slot = tile + j * 1024 + i * 16;
            auto copy = [&](float* a, float* b) {
                float* to = Restore ? a : b;
                float* from = Restore ? b : a;
                __riscv_vse32_v_f32m4(to, __riscv_vle32_v_f32m4(from, 16), 16);
            };
            copy(slot, high + dst);
            copy(slot + 256, high + dst + 256);
            copy(slot + 512, low + dst);
            copy(slot + 768, low + dst + 256);
        }
    }
}
#endif

inline bool gate_up(DataflowBuffer& factors, uint32_t i, bool load) {
#ifdef INK_MOE_W13_ROWS
    tilize_rows<7, 0>();
    tilize_rows<7, 57>();
#elif !defined(INK_MOE_FOLD_GRID)
    tilize_rows<7>();
#endif
#ifdef INK_MOE_PHASES
    lap<1>();
#endif
#ifdef INK_MOE_FOLD_COLUMNS
    const unsigned columns = ColumnSpan{get_arg_val<uint32_t>(0)}.columns();
    const bool retire = folded_columns(factors, i, load, columns);
    DataflowBuffer ready(62), scales(45);
    ready.wait_front(4);
    scales.wait_front(1);
    for (unsigned c = 0; c < columns; ++c) {
        tile_regs_acquire();
        reconfig_data_format_srca(62);
        copy_init(62);
        copy_tile(62, 2 * c, 0);
        copy_tile(62, 2 * c + 1, 1);
#elif defined(INK_MOE_FOLD)
    const bool retire = folded_gate(factors, i, load);
#elif defined(INK_MOE_PLANES)
#ifdef INK_MOE_W13_COLUMNS
    // Keep the same plane order in both FP32 projections.
    init_precise<0, 1, 2>();
    tile_regs_acquire();
    DataflowBuffer weights(1);
    for (uint32_t k = 0; k < 72; k += 8) {
        if (load) {
            weights.wait_front(2 * k + 16);
        }
        for (uint32_t j = 0; j < 8; ++j) {
            precise_product<0, 1, 2>(k + j, 2 * (k + j), 0);
        }
    }
#else
    init_precise<0, 1>();
    tile_regs_acquire();
    DataflowBuffer weights(1);
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t k = 0; k < 72; k += 8) {
            const uint32_t base = half * 72 + k;
            if (load) {
                weights.wait_front(base + 8);
            }
            for (uint32_t j = 0; j < 8; ++j) {
                precise_product<0, 1>(k + j, base + j, half);
            }
        }
    }
#endif
    const bool retire = (factors.read_tile_value<uint32_t>(0, factors_flags + i) & 256u) != 0;
    if (retire) {
        weights.pop_front(144);
    }
#else
    reconfig_data_format<SrcOrder::Reverse>(0, 1);
#ifdef INK_MOE_W13_COLUMNS
    matmul_block_init<true>(0, 1, 0, 2, 1, 72);
    tile_regs_acquire();
    DataflowBuffer weights(1);
    const bool retire = (factors.read_tile_value<uint32_t>(0, factors_flags + i) & 256u) != 0;
#ifdef INK_MOE_W13_STREAM
    // On the last use of this stripe, release each 16-tile group
    // immediately for the reader's next gate/up burst.
    if (retire) {
        for (uint32_t k = 0; k < 72; k += 8) {
            if (load) {
                weights.wait_front(16);
            }
            matmul_block_k<true>(0, 1, k, 0, 0, 0, 2, 1, 72, 8, 2);
            weights.pop_front(16);
        }
    } else
#endif
        if (load) {
        for (uint32_t k = 0; k < 72; k += 8) {
            weights.wait_front(2 * k + 16);
            matmul_block_k<true>(0, 1, k, 2 * k, 0, 0, 2, 1, 72, 8, 2);
        }
    } else {
        matmul_block_k<true>(0, 1, 0, 0, 0, 0, 2, 1, 72, 72, 2);
    }
#ifndef INK_MOE_W13_STREAM
    if (retire) {
        weights.pop_front(144);
    }
#endif
#else
#ifdef INK_MOE_ROW_MOP
    matmul_block_init<true>(0, 1);
#else
    matmul_block_init(0, 1);
#endif
    tile_regs_acquire();
    DataflowBuffer weights(1);
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t k = 0; k < 72; k += 8) {
            const uint32_t base = half * 72 + k;
            if (load) {
                weights.wait_front(base + 8);
            }
#ifdef INK_MOE_ROW_MOP
            matmul_block_k<true>(0, 1, k, base, half, 0, 1, 1, 1, 8, 1);
#else
            for (uint32_t j = 0; j < 8; ++j) {
                matmul_block(0, 1, k + j, base + j, half, 0, 1, 1, 1);
            }
#endif
        }
    }
    const bool retire = (factors.read_tile_value<uint32_t>(0, factors_flags + i) & 256u) != 0;
    if (retire) {
        weights.pop_front(144);
    }
#endif
#endif
#ifdef INK_MOE_PHASES
        lap<2>();
#endif
#ifdef INK_MOE_W13_ROWS
        // The two high products and two low products cover all 32 rows.
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
#else
#ifdef INK_MOE_DIRECT_LOW
    ink_select_low_tile(0);
    ink_select_low_tile(1);
#endif
    merge_input_tile<false>(0);
    merge_input_tile<false>(1);
#endif
        const auto gate_factor = factors.read_tile_value<uint32_t>(0, 2 * i);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, gate_factor);
        mul_unary_tile(1, gate_factor);
#ifdef INK_MOE_W13_ROWS
        paired_situ_tile();
#elif defined(INK_MOE_SITU)
    ink_situ_tile();
#else
    situ_glu_tile_init();
    situ_glu_tile(0, 1, 0);
#endif
#ifdef INK_MOE_FOLD_COLUMNS
        reconfig_data_format_srca(45);
        copy_init(45);
        copy_tile(45, 0, 2);
#else
    load_scalar_tile<45>(2);
#endif
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        const auto down_factor = factors.read_tile_value<uint32_t>(0, 2 * i + 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, down_factor);
#ifdef INK_MOE_W13_ROWS
        paired_terms_tile();
        store_tiles<46, 2>();
        DataflowBuffer(57).pop_front(72);
#else
    ink_residual_tile<true>(0);
    store_tiles<46>();
#endif
#ifdef INK_MOE_FOLD_COLUMNS
    }
    scales.pop_front(1);
    ready.pop_front(4);
#endif
#ifndef INK_MOE_FOLD_GRID
    DataflowBuffer(0).pop_front(72);
#endif
#ifdef INK_MOE_PHASES
    lap<3>();
#endif
    return retire;
}

inline void compute([[maybe_unused]] uint32_t blocks) {
    DataflowBuffer meta(54), factors(52);
    meta.wait_front(compact_pages);
    factors.wait_front(1);
    const uint32_t waves = meta.read_tile_value<uint32_t>(0, 0);
    [[maybe_unused]] const auto plan_addr = meta.get_tile_address(0);
#ifdef INK_MOE_PHASES
    lap<0>();
#endif
#ifdef INK_MOE_FOLD_SPARSE
    clear_masks<24>();
#elif defined(INK_MOE_SEPARATE_LOW) && !defined(INK_MOE_FIRST_LOW)
    clear_masks<40>();
#elif defined(INK_MOE_WEIGHT_MASK)
    clear_masks<32>();
#elif defined(INK_MOE_CACHE)
    clear_masks<16>();
#endif
#ifdef INK_MOE_FOLD_STREAM
    fold::start_products();
#endif
    bool next_pair = true;
    for (uint32_t i = 0; i < waves; ++i) {
#ifdef INK_MOE_W13_ROWS
        // Flag 256 marks the last slot of each expert, including
        // a run split across teams. Use the last slot of the pair
        // for both the shared scales and the weight release.
        if (!(factors.read_tile_value<uint32_t>(0, factors_flags + i) & 256u)) {
            ++i;
        }
#endif
        next_pair = gate_up(factors, i, next_pair);
    }
#ifdef INK_MOE_FOLD
    folded_down(meta, factors, plan_addr, blocks);
#ifdef INK_MOE_FOLD_STREAM
    fold::end_products();
#endif
#elif defined(INK_MOE_TEAM)
    project_pair(meta, factors, plan_addr, blocks);
#else
    DataflowBuffer activation(56), weights(48), prior(51), partial(49), result(16), residual(17);
    result.reserve_back(output_pages);
    residual.reserve_back(72);
#ifdef TRISC_PACK
    auto* plan = reinterpret_cast<const volatile Compact*>(plan_addr);
    auto* high = reinterpret_cast<float*>(result.get_write_ptr() << 4);
    auto* low = reinterpret_cast<float*>(residual.get_write_ptr() << 4);
#ifdef INK_MOE_PRIOR
    bool pending = false;
    auto prepare = [&](uint32_t b, uint32_t rows) {
        prior.reserve_back(rows);
        move<true>(plan, b, rows, reinterpret_cast<float*>(prior.get_write_ptr() << 4), high, low);
        prior.push_back(rows);
    };
#endif
#endif
    bool next_down = true;
    for (uint32_t group = 0; group < waves * 2; ++group) {
        activation.wait_front(36);
        // The first UNPACK wait and this broadcast also order PACK's
        // first access to the zeroed high and low accumulator buffers.
        const uint32_t flags = factors.read_tile_value<uint32_t>(0, factors_flags + group / 2);
        const uint32_t retire = (flags >> (4 * (group % 2))) & 15;
        for (uint32_t index = 0; index < 4;) {
            // Stop at the first expert boundary or the end of the group.
            // A token visits an expert only once, so these blocks write
            // disjoint destinations. No change to the ordered reduction.
            const uint32_t remaining = (retire | 8u) >> index;
            const uint32_t n = remaining & 1 ? 1 : remaining & 2 ? 2 : remaining & 4 ? 3 : 4;
            [[maybe_unused]] const uint32_t block = group * 4 + index;
#ifdef INK_MOE_PRIOR
#ifdef TRISC_PACK
            if (!pending) {
                prepare(block, n);
            }
            pending = false;
#endif
#else
            prior.reserve_back(n);
#ifdef TRISC_PACK
            move<true>(plan, block, n, reinterpret_cast<float*>(prior.get_write_ptr() << 4), high, low);
#endif
            prior.push_back(n);
#endif
            tile_regs_acquire();
            prior.wait_front(n);
            reconfig_data_format_srca(51);
            copy_init(51);
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(51, j, j);
            }
            prior.pop_front(n);
            reconfig_data_format<SrcOrder::Reverse>(56, 48);
#ifdef INK_MOE_ROW_MOP
            matmul_block_init<true>(56, 48, 0, 1, n, 9);
#else
            matmul_block_init(56, 48);
#endif
            if (next_down) {
                weights.wait_front(9);
            }
#ifdef INK_MOE_ROW_MOP
            matmul_block_k<true>(56, 48, index * 9, 0, 0, 0, 1, n, 9, 9, 1);
#else
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t k = 0; k < 9; ++k) {
                    matmul_block(56, 48, (index + j) * 9 + k, k, j, 0, 1, 1, 1);
                }
            }
#endif
            next_down = (retire & (1u << (index + n - 1))) != 0;
            if (next_down) {
                weights.pop_front(9);
            }
            tile_regs_commit();
#if defined(INK_MOE_PRIOR) && defined(TRISC_PACK)
            // Repeated blocks of the same expert never share tokens.
            // Begin gathering the next sub-batch during the last dot
            // products instead of waiting until after the scatter.
            if (!next_down) {
                const uint32_t next = block + n;
                uint32_t rows = 1;
                while (rows < 4 && plan->expert[next + rows] == plan->expert[next]) {
                    ++rows;
                }
                prepare(next, rows);
                pending = true;
            }
#endif
            partial.reserve_back(n);
            tile_regs_wait();
            pack_reconfig_data_format(49);
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(j, 49);
            }
            tile_regs_release();
            partial.push_back(n);
            partial.wait_front(n);
            [[maybe_unused]] const uint32_t ptr = partial.get_tile_address(0);
#ifdef TRISC_PACK
            move<false>(plan, block, n, reinterpret_cast<float*>(ptr), high, low);
#endif
            partial.pop_front(n);
            index += n;
        }
        activation.pop_front(36);
    }
    factors.pop_front(1);
    meta.pop_front(compact_pages);
#ifdef TRISC_PACK
    for (uint32_t i = 0; i < blocks * 1024; i += 16) {
        auto hi = __riscv_vle32_v_f32m4(high + i, 16);
        auto lo = __riscv_vle32_v_f32m4(low + i, 16);
        __riscv_vse32_v_f32m4(high + i, __riscv_vfadd_vv_f32m4(hi, lo, 16), 16);
    }
#endif
    result.push_back(output_pages);
#endif
}
}  // namespace ink::moe::prefill::resident
