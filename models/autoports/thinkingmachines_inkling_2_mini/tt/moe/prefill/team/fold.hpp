// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "layout.hpp"
#ifdef INK_MOE_FOLD_OVERLAP
#include "fold_pipeline.hpp"
#endif
#ifdef INK_MOE_FOLD_W2
#include "fold_pair.hpp"
#endif

#ifdef INK_MOE_FOLD_BURSTS
#if !defined(INK_MOE_FOLD_TEAMS) || !defined(INK_MOE_FOLD_OVERLAP) || defined(INK_MOE_FOLD_W2)
#error "Down bursts require the grouped triple pipeline"
#endif
namespace ckernel {
// Same tile order and MATH loop as matmul_block_k. Only the left
// operand's K stride changes, from one tile to six.
ALWI void down_burst([[maybe_unused]] unsigned triple, unsigned call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(48, 56, call_line);
    UNPACK(({
        for (unsigned k = 0; k < 9; ++k) {
            llk_unpack_AB_matmul(56, 48, 6 * k + triple, 2 * k, 2, 1, 9);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(56, 48, 0, 0, 2, 1, 9)));
}
}  // namespace ckernel
#endif

namespace ink::moe::prefill::resident {
// A compact W13 or W2 block already carries rows in token order.
// Reuse the resident weights across its consecutive triples.
inline unsigned triple(unsigned first, unsigned n) {
    unsigned code = first + 1;
    if (first + 1 < n) {
        code |= (first + 2) << 5;
    }
    if (first + 2 < n) {
        code |= (first + 3) << 10;
    }
    return code;
}

#ifdef INK_MOE_QUADS
// On a full 16-token block, compute all unmasked low terms in one
// pass. Four more passes then cover every high K class of all rows.
inline unsigned quad(unsigned first) { return triple(first, 16) | ((first + 4) << 15); }
#endif

#ifdef INK_MOE_FOLD_COLUMNS
#if INK_MOE_FOLD_COOP != 1 || !defined(INK_MOE_FOLD_TEAMS) || defined(INK_MOE_FOLD_STREAM) || defined(INK_MOE_FOLD_W2)
#error "Two-column pairs require private inputs, shared W2 and four-page product rings"
#endif

inline bool folded_columns(DataflowBuffer& factors, unsigned i, bool load, unsigned columns) {
    const auto flags = factors.read_tile_value<uint32_t>(0, factors_flags + i);
    const unsigned n = flags & 31;
    DataflowBuffer a(1), b(57), raw(59), expanded(60), ready(62);
    raw.wait_front(72);
    [[maybe_unused]] const auto input = raw.get_tile_address(0);
    ready.reserve_back(4);
    reconfig_data_format<SrcOrder::Reverse>(60, 1);
    matmul_block_init<true>(60, 1, 0, 2, 1, 8);
    unsigned first = 0;
    do {
        const unsigned code = triple(first, n);
        tile_regs_acquire();
        for (unsigned k = 0; k < 72; k += 8) {
#ifdef INK_MOE_FOLD_ASSIST
            const unsigned src = (INK_MOE_FOLD_ASSIST >> (k / 8)) & 1 ? 58 : 60;
#ifdef INK_MOE_FOLD_LEAD
#if INK_MOE_FOLD_ASSIST != 85
#error "Early W13 expansion requires BRISC chunks 0, 2, 4 and 6"
#endif
            if (src == 60 && !(first && k == 8))
#else
            if (src == 60)
#endif
#else
            constexpr unsigned src = 60;
#endif
            {
                expanded.reserve_back(8);
#ifdef TRISC_PACK
            fold::expand<false>(
                reinterpret_cast<const uint32_t*>(input + k * 64),
                reinterpret_cast<uint32_t*>(expanded.get_write_ptr() << 4),
                code,
                8);
#endif
            expanded.push_back(8);
            }
            DataflowBuffer(src).wait_front(8);
            if (load && !first) {
                a.wait_front(2 * k + 16);
                if (columns == 2) {
                    b.wait_front(2 * k + 16);
                }
            }
            matmul_block_k<true>(src, 1, 0, 2 * k, 0, 0, 2, 1, 8, 8, 2);
            if (columns == 2) {
                matmul_block_k<true>(src, 57, 0, 2 * k, 2, 0, 2, 1, 8, 8, 2);
            }
            DataflowBuffer(src).pop_front(8);
        }
#if defined(INK_MOE_FOLD_LEAD) && defined(TRISC_PACK)
        // Chunk 8 of this triple has already been published. Fill
        // the next free half of CB60 with the next triple's first
        // PACK-owned chunk while UNPACK and MATH retire the tail.
        if (first + 3 < n) {
            expanded.reserve_back(8);
            fold::expand<false>(
                reinterpret_cast<const uint32_t*>(input + 8 * 64),
                reinterpret_cast<uint32_t*>(expanded.get_write_ptr() << 4),
                triple(first + 3, n),
                8);
            expanded.push_back(8);
        }
#endif
        lap<4>();
#ifdef INK_MOE_FOLD_OVERLAP
        // Retain the whole ring boundary for W2 on every worker.
        constexpr unsigned pages = 4;
        [[maybe_unused]] const auto addr = fold::capture<pages>();
#else
        const unsigned pages = 2 * columns;
        [[maybe_unused]] const auto addr = columns == 2 ? fold::capture<4>() : fold::capture<2>();
#endif
#ifdef TRISC_PACK
        // Each pair keeps the single-column reduction and high/low
        // order. Both columns use the same routing weights and factors.
        for (unsigned c = 0; c < columns; ++c) {
            fold::gate(
                reinterpret_cast<const float*>(addr + c * 8192),
                reinterpret_cast<float*>((ready.get_write_ptr() << 4) + c * 8192),
                code,
                first);
        }
#endif
        DataflowBuffer(fold::products).pop_front(pages);
        lap<5>();
        first += 3;
    } while (first < n);
    if (flags & 256) {
        a.pop_front(144);
        if (columns == 2) {
            b.pop_front(144);
        }
    }
    raw.pop_front(72);
    ready.push_back(4);
    return flags & 256;
}
#endif

inline bool folded_gate(DataflowBuffer& factors, unsigned i, bool load) {
    const auto flags = factors.read_tile_value<uint32_t>(0, factors_flags + i);
    DataflowBuffer weights(1);
#ifdef INK_MOE_FOLD_STREAM
    pack_reconfig_data_format(fold::products);
#endif
#ifdef INK_MOE_QUADS
    DataflowBuffer ready(62);
#else
    DataflowBuffer(62).reserve_back(2);
#endif
#ifdef INK_MOE_FOLD_COOP
    DataflowBuffer raw(59);
    raw.wait_front(72);
    const auto input = raw.get_tile_address(0);
    reconfig_data_format<SrcOrder::Reverse>(60, 1);
    matmul_block_init<true>(60, 1, 0, 2, 1, 12);
#elif defined(INK_MOE_FOLD_GRID)
#ifdef INK_MOE_FOLD_PUBLISH
    constexpr unsigned input = 57;
#else
    constexpr unsigned input = 7;
#endif
    DataflowBuffer expanded(input);
    reconfig_data_format<SrcOrder::Reverse>(input, 1);
    matmul_block_init<true>(input, 1, 0, 2, 1, 72);
#else
    const auto input = DataflowBuffer(0).get_tile_address(0);
    reconfig_data_format<SrcOrder::Reverse>(60, 1);
    matmul_block_init<true>(60, 1, 0, 2, 1, 8);
#endif
    const unsigned n = flags & 31;
#ifdef INK_MOE_QUADS
    const bool full = n == 16;
    if (full) {
        tile_regs_acquire();
        for (unsigned k = 0; k < 72; k += 8) {
            if (load) {
                weights.wait_front(2 * k + 16);
            }
            matmul_block_k<true>(0, 1, k, k * 2, 0, 0, 2, 1, 8, 8, 2);
        }
        // CB62 is exactly two FP32 tiles. After this full rotation
        // gate_ready writes only upper faces and retains every low row.
        store_tiles<62, 2>();
        ready.wait_front(2);
        ready.pop_front(2);
        load = false;
    }
    const unsigned step = full ? 4 : 3;
    ready.reserve_back(2);
#else
    constexpr unsigned step = 3;
#endif
    // Padding slots still consume the published weight burst.
    unsigned first = 0;
    do {
#ifdef INK_MOE_QUADS
        const unsigned code = full ? quad(first) : triple(first, n);
#else
        const unsigned code = triple(first, n);
#endif
#ifdef INK_MOE_FOLD_COOP
        tile_regs_acquire();
        if (load && !first) {
            weights.wait_front(144);
        }
#ifdef INK_MOE_FOLD_ORDER
        DataflowBuffer expanded(57);
        for (unsigned part = 0; part < 6; ++part) {
            const unsigned k = 12 * part;
            if (INK_MOE_FOLD_ORDER & (1u << part)) {
                expanded.wait_front(12);
                matmul_block_k<true>(57, 1, 0, 2 * k, 0, 0, 2, 1, 12, 12, 2);
                expanded.pop_front(12);
            } else {
                fold::product<false, 12, 2, 1>(input + k * 64, code, 2 * k, 0);
            }
        }
#else
        constexpr unsigned count = 72 / INK_MOE_FOLD_COOP;
        for (unsigned k = 0; k < count; k += 12) {
            fold::product<false, 12, 2, 1>(input + k * 64, code, 2 * k, 0);
        }
#if INK_MOE_FOLD_COOP > 1
        constexpr unsigned tail = 72 - count;
        DataflowBuffer expanded(57);
        expanded.wait_front(tail);
        matmul_block_k<true>(57, 1, 0, 2 * count, 0, 0, 2, 1, tail, tail, 2);
        expanded.pop_front(tail);
#endif
#endif
#elif defined(INK_MOE_FOLD_GRID)
        expanded.wait_front(72);
        tile_regs_acquire();
        if (load && !first) {
            weights.wait_front(144);
        }
        matmul_block_k<true>(input, 1, 0, 0, 0, 0, 2, 1, 72, 72, 2);
        expanded.pop_front(72);
#else
        tile_regs_acquire();
        for (unsigned k = 0; k < 72; k += 8) {
            if (load && !first) {
                weights.wait_front(2 * k + 16);
            }
            fold::product<false, 8, 2, 1>(input + k * 2048, code, k * 2, 0);
        }
#endif
        lap<4>();
        fold::gate_ready(code, first);
        lap<5>();
        first += step;
    } while (first < n);
#ifdef INK_MOE_FOLD_COOP
    raw.pop_front(72);
#endif
    if (flags & 256) {
        weights.pop_front(144);
    }
    fold::restore();
    return flags & 256;
}

inline void folded_down(
    DataflowBuffer& meta, DataflowBuffer& factors, unsigned addr, [[maybe_unused]] unsigned blocks) {
    DataflowBuffer activation(56), weights(48), out(16);
    const unsigned part = get_arg_val<uint32_t>(0) % 3;
    const unsigned count = meta.read_tile_value<uint32_t>(0, 1 + part);
    const auto* plan = reinterpret_cast<const volatile Compact*>(addr);
    out.reserve_back(output_pages);
#ifdef INK_MOE_FOLD_OVERLAP
    PendingDown pipeline;
    pipeline.begin();
#endif
#ifdef INK_MOE_FOLD_STREAM
    pack_reconfig_data_format(fold::products);
#endif
#ifdef INK_MOE_FOLD_LOCAL
    reconfig_data_format<SrcOrder::Reverse>(56, 48);
#if defined(INK_MOE_FOLD_W2) && INK_MOE_FOLD_W2 == 2
    DataflowBuffer ready(62);
    ready.reserve_back(2);
    matmul_block_init<true>(56, 48, 0, 2, 2, 1);
#else
    matmul_block_init<true>(56, 48, 0, 2, 1, 9);
#endif
#else
    reconfig_data_format<SrcOrder::Reverse>(60, 48);
    matmul_block_init<true>(60, 48, 0, 2, 1, 3);
#endif
    lap<6>();
    bool load = true;
    for (unsigned g = 0; g < count; g += 4) {
#ifndef INK_MOE_FOLD_LOCAL
        activation.wait_front(36);
#endif
        const auto retire = factors.read_tile_value<uint32_t>(0, flags_base + g / 4);
#ifndef INK_MOE_FOLD_LOCAL
        const auto input = activation.get_tile_address(0);
#endif
        for (unsigned j = 0; j < 4 && g + j < count; ++j) {
            const unsigned b = plan->list[part][g + j];
            const unsigned n = plan->length[b];
            if (load) {
                weights.wait_front(18);
            }
#if defined(INK_MOE_FOLD_W2) && INK_MOE_FOLD_W2 == 2
            for (unsigned first = 0; first < n; first += 6) {
                activation.wait_front(18);
                tile_regs_acquire();
                ckernel::paired_down();
                activation.pop_front(18);
                lap<7>();
                paired_capture();
                lap<8>();
#ifdef TRISC_PACK
                auto* dest = reinterpret_cast<float*>(out.get_write_ptr() << 4);
                for (unsigned j = 0; j < 2 && first + 3 * j < n; ++j) {
                    const auto addr = DataflowBuffer(61 + j).get_write_ptr() << 4;
                    const auto* values = reinterpret_cast<const float*>(addr);
                    for (unsigned t = 0; t < 3 && first + 3 * j + t < n; ++t) {
                        const unsigned token = plan->token[b][first + 3 * j + t];
                        const unsigned offset =
                            local_block(token, part, blocks) * 2048 + token % 32 / 16 * 512 + token % 16 * 16;
                        adjacent(values, dest, offset, t);
                        adjacent(values + 1024, dest + 1024, offset, t);
                    }
                }
#endif
                lap<9>();
            }
#else
#ifdef INK_MOE_QUADS
            const bool full = n == 16;
            const unsigned step = full ? 4 : 3;
            DataflowBuffer ready(62);
            [[maybe_unused]] unsigned dense = 0;
            if (full) {
                tile_regs_acquire();
                for (unsigned k = 0; k < 9; k += 3) {
                    matmul_block_k<true>(56, 48, j * 9 + k, k * 2, 0, 0, 2, 1, 3, 3, 2);
                }
                store_tiles<62, 2>();
                ready.wait_front(2);
                dense = ready.get_tile_address(0);
            }
#else
            constexpr unsigned step = 3;
#endif
#ifdef INK_MOE_FOLD_BURSTS
            activation.wait_front(72);
#endif
            for (unsigned first = 0; first < n; first += step) {
#ifdef INK_MOE_QUADS
                const unsigned code = full ? quad(first) : triple(first, n);
#else
                const unsigned code = triple(first, n);
#endif
#ifdef INK_MOE_FOLD_BURSTS
                tile_regs_acquire();
                ckernel::down_burst(first / 3);
#elif defined(INK_MOE_FOLD_LOCAL)
                activation.wait_front(9);
                tile_regs_acquire();
                matmul_block_k<true>(56, 48, 0, 0, 0, 0, 2, 1, 9, 9, 2);
                activation.pop_front(9);
#else
                tile_regs_acquire();
                for (unsigned k = 0; k < 9; k += 3) {
                    fold::product<false, 3, 2, 48>(input + (j * 9 + k) * 2048, code, 2 * k, 0);
                }
#endif
                lap<7>();
#ifdef INK_MOE_FOLD_OVERLAP
                pipeline.issue(plan, part, blocks, b, first, fold::length(code));
#else
                [[maybe_unused]] const unsigned src = fold::capture<2>();
                lap<8>();
#ifdef TRISC_PACK
                auto* dest = reinterpret_cast<float*>(out.get_write_ptr() << 4);
                const auto* values = reinterpret_cast<const float*>(src);
                for (unsigned t = 0; t < fold::length(code); ++t) {
                    const unsigned token = plan->token[b][first + t];
                    const unsigned offset =
                        local_block(token, part, blocks) * 2048 + token % 32 / 16 * 512 + token % 16 * 16;
#ifdef INK_MOE_QUADS
                    if (full) {
                        const auto* low = reinterpret_cast<const float*>(dense) + 512 + 16 * first;
                        fold::accumulate_dense(values, dest, offset, t, low);
                        fold::accumulate_dense(values + 1024, dest + 1024, offset, t, low + 1024);
                        continue;
                    }
#endif
#ifdef INK_MOE_FOLD_W2
                    adjacent(values, dest, offset, t);
                    adjacent(values + 1024, dest + 1024, offset, t);
#else
                    fold::accumulate(values, dest, offset, t);
                    fold::accumulate(values + 1024, dest + 1024, offset, t);
#endif
                }
#endif
#ifndef INK_MOE_FOLD_STREAM
                DataflowBuffer(fold::products).pop_front(2);
#endif
#endif
                lap<9>();
            }
#ifdef INK_MOE_FOLD_BURSTS
            activation.pop_front(72);
#endif
#ifdef INK_MOE_QUADS
            if (full) {
                ready.pop_front(2);
            }
#endif
#endif
            load = (retire & (1u << j)) != 0;
            if (load) {
                weights.pop_front(18);
            }
        }
#ifndef INK_MOE_FOLD_LOCAL
        activation.pop_front(36);
#endif
    }
#if defined(INK_MOE_FOLD_W2) && INK_MOE_FOLD_W2 == 2
    ready.push_back(2);
    ready.wait_front(2);
    ready.pop_front(2);
#endif
#ifdef INK_MOE_FOLD_OVERLAP
    pipeline.finish(plan, part, blocks);
#endif
    factors.pop_front(1);
    meta.pop_front(compact_pages);
    lap<10>();
    out.push_back(output_pages);
}
}  // namespace ink::moe::prefill::resident
