// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ordered_pv.hpp"
#include "resident.hpp"

#if (defined(INK_SPLIT_PV) || defined(INK_DEFER_STATS)) && (!defined(INK_CROSS_PAGES) || !defined(INK_FLOAT_CASTS))
#error "Pipelined probability terms require all pages to use the tiled path"
#endif
#if defined(INK_EDGE_PV)
#if !defined(INK_THREE_PV) || !defined(INK_CROSS_PAGES) || !defined(INK_BIAS_TILES)
#error "Direct sparse PV uses retired projection tiles and resident high terms"
#endif
#ifdef TRISC_PACK
namespace ckernel {
// Default tilized packing selects mask zero for every row of every
// face. Wait for the last pack using the previous mask before changing
// the configuration, as in _llk_pack_reduce_mask_clear_.
template <unsigned Mask>
inline void probability_columns() {
    TTI_SETDMAREG(0, Mask, 0, LO_16(p_gpr_pack::TMP0));
    TTI_SETDMAREG(0, 0, 0, HI_16(p_gpr_pack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    TTI_WRCFG(p_gpr_pack::TMP0, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC0_mask_ADDR32);
    TTI_NOP;
    TTI_NOP;
}
template <unsigned Plane>
inline void sparse_probability() {
    probability_columns<0x101u << Plane>();
    pack_tile<true>(0, 27, Plane);
    pack_tile<true>(1, 27, 8 + Plane);
    pack_tile<true>(2, 27, 16 + Plane);
#ifdef INK_EDGE4_PV
    pack_tile<true>(3, 27, 24 + Plane);
#endif
}
}  // namespace ckernel
#endif
#endif

namespace ink::attn::wide {
#if defined(INK_DEFER_STATS) && defined(TRISC_PACK) && defined(__riscv_vector)
__attribute__((noinline)) inline void delayed_statistics(
    unsigned step, unsigned address, unsigned crossing, unsigned page_base) {
    auto& state = *reinterpret_cast<Ordered*>(address);
    unsigned stripe = step % 32;
    // The address came from the previous three-TRISC handshake. These
    // five contiguous FP32 tiles stay live through the value product.
    auto stats = reinterpret_cast<const uint32_t*>(page_base) + 4 * 1024;
    for (unsigned i = 0; i < 32; ++i) {
        auto peak = stats[tile_offset(i, 1)];
        state.next[i] = peak;
#ifdef INK_QUERY_MASS
        state.peak[stripe][i] = peak;
#else
        state.peak[i][stripe] = peak;
#endif
        auto mass = scalar_bits(query_sum(read(reinterpret_cast<const float*>(stats + tile_offset(i, 0)))));
        if (step < 32) {
#ifdef INK_QUERY_MASS
            state.mass[stripe][i] = mass;
#else
            state.mass[i][stripe] = mass;
#endif
        } else {
            state.new_mass[i] = mass;
        }
    }
    if (step >= 32) {
        rescale_dense(state, stripe);
        if (step == 32) {
            for (unsigned i = 0; i < crossing; ++i) {
                state.scale[i] = 0;
            }
        }
    }
}
#endif
#if defined(INK_EARLY_GATE) && defined(TRISC_PACK) && defined(__riscv_vector)
#if !defined(INK_CROSS_PAGES) || !defined(INK_FLOAT_ATTN)
#error "The early gate uses the complete ordered page schedule"
#endif
// PACK can evaluate up to four independent gates while MATH finishes
// one page of QK and softmax. The first gate tile remains live in
// q_input until the final context row has retired.
__attribute__((noinline)) inline void early_gate(unsigned address, unsigned base, unsigned rows) {
    auto& input = *reinterpret_cast<QueryData*>(address);
    for (unsigned i = base; i < base + 4 && i < rows; ++i) {
#pragma GCC unroll 1
        for (unsigned j = 0; j < 128; j += lanes) {
            auto g = input.gate[j / 32] + tile_offset(i, (j % 32) / 16);
            save(g, gate(read(g)));
        }
    }
}
#endif
#ifdef INK_VECTOR_UPDATE
#if !defined(INK_STORE_PLANES) || !defined(INK_DEFER_STATS) || defined(INK_KEEP_STRIPE) || !defined(INK_CROSS_PAGES)
#error "A delayed vector update requires ordered stores, all page tiles and separate statistics"
#endif
// In the tiled path CB18 is idle. Use it for the four previous PV tiles
// while the next QK is pending. Only PACK reads the vectors and it is
// also the next producer. The scale is live until delayed_statistics.
inline void vector_update([[maybe_unused]] unsigned address, [[maybe_unused]] unsigned step) {
    DataflowBuffer prior(acc_a);
    prior.wait_front(4);
    [[maybe_unused]] auto base = prior.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    dense_accumulate(*reinterpret_cast<Ordered*>(address), reinterpret_cast<const float*>(base), step % 32);
#endif
    prior.pop_front(4);
}
#endif
// A whole 32-row query block is aligned within a page. All rows
// agree on the destination stripe and whether it needs rescaling.
inline unsigned paired_probabilities(
    unsigned step,
    [[maybe_unused]] unsigned address,
    [[maybe_unused]] unsigned crossing,
    Meter& meter,
    [[maybe_unused]] unsigned input,
    [[maybe_unused]] unsigned rows) {
    const unsigned stripe = step % 32;
    const bool fresh = step < 32;
    DataflowBuffer scales(max_a), pr(masks), totals(acc_b);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& state = *reinterpret_cast<Ordered*>(address);
#endif
    // Keep QK in DST 0..3. Tile 4 receives maxima and denominators,
    // tile 5 holds broadcasts. The first nine pages may use tiles 4..7
    // for their learned distance offsets before peak reduction.
    matmul_four<query, keys, acc_b, 4, true, true>();
    meter.stage(0);
    if (!fresh) {
        scales.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        auto column = reinterpret_cast<uint32_t*>(scales.get_write_ptr() << 4);
        for (unsigned i = 0; i < 32; ++i) {
#ifdef INK_QUERY_MASS
            auto prev = state.peak[stripe][i];
            state.prev[i] = prev;
            state.old_mass[i] = state.mass[stripe][i];
#else
            auto prev = state.peak[i][stripe];
            state.prev[i] = prev;
            state.old_mass[i] = state.mass[i][stripe];
#endif
#ifdef INK_CROSS_PAGES
            // For the older rows the 33rd physical page is only their
            // 32nd live one. Discard both statistics of the dummy page.
            if (step == 32 && i < crossing) {
                state.prev[i] = prev = __builtin_bit_cast(unsigned, -1.e30f);
                state.old_mass[i] = 0;
            }
#endif
            column[tile_offset(i, 0)] = prev;
            column[tile_offset(i, 1)] = prev;
        }
#endif
        scales.push_back(1);
        scales.wait_front(1);
        sdpa_load_fp32<BroadcastType::COL>(max_a, 0, 5);
        scales.pop_front(1);
    }
#ifdef INK_BIAS_TILES
#ifdef INK_CROSS_PAGES
    constexpr unsigned first_slot = 22;
    const bool learned = step < 9 || (step == 9 && crossing);
#else
    constexpr unsigned first_slot = 23;
    const bool learned = step < 9;
#endif
    if (learned) {
        for (unsigned j = 0; j < 4; ++j) {
            sdpa_load_fp32(24, (first_slot + step) * 4 + j, j + 4);
        }
    }
#endif
    meter.stage(1);
#ifdef INK_VECTOR_UPDATE
    if (step > 32) {
        vector_update(address, step - 1);
    }
#endif
    binop_with_scalar_tile_init();
#ifdef INK_ROW_SCALE
    // Pages after the first 32 are outside the learned horizon.
    // Scale the raw peak and each shifted row inside its own SFPU loop.
    if (fresh)
#endif
    {
        for (unsigned j = 0; j < 4; ++j) {
            mul_unary_tile(j, __builtin_bit_cast(uint32_t, 0.08838834764831845f / (1u << 18)));
        }
    }
#ifdef INK_BIAS_TILES
    if (learned) {
        add_binary_tile_init();
        for (unsigned j = 0; j < 4; ++j) {
            add_binary_tile(j, j + 4, j);
        }
        binop_with_scalar_tile_init();
    }
#endif
    meter.stage(2);
    if (fresh) {
        ink_row_peak_tile<true>();
    } else {
        ink_row_peak_tile();
    }
#ifndef INK_CONTROL_ROW
    sub_binary_tile_init();
    for (unsigned j = 0; j < 4; ++j) {
        sub_binary_tile(j, 5, j);
    }
    binop_with_scalar_tile_init();
    for (unsigned j = 0; j < 4; ++j) {
        ink_exp5_tile(j);
    }
#ifdef INK_FLOAT_CASTS
    ink_accumulate_probability_tile<0>();
    ink_accumulate_probability_tile<1>();
    ink_accumulate_probability_tile<2>();
    ink_accumulate_probability_tile<3>();
#endif
#endif
#if defined(INK_EARLY_GATE) && defined(TRISC_PACK) && defined(__riscv_vector)
    if (step < 8) {
        early_gate(input, step * 4, rows);
    }
#endif
    meter.stage(3);
    tile_regs_commit();
    pr.reserve_back(vector_tiles);
    totals.reserve_back(5);
#ifdef INK_EDGE_PV
    DataflowBuffer sparse(27);
    sparse.reserve_back(32);
#endif
    tile_regs_wait();
    meter.stage(4);
#ifdef INK_THREE_PV
#if !defined(INK_CONTROL_ROW) || !defined(INK_DEFER_STATS) || defined(INK_SPLIT_PV)
#error "Three direct probability tiles require row softmax and separate conversion"
#endif
    // All encoded words are either zero or normal when the high
    // halfword is interpreted as BF16. The packer is lossless here.
    pack_reconfig_data_format(masks);
    for (unsigned j = 0; j < 3; ++j) {
        pack_tile<true>(j, masks, j);
        pack_tile<true>(j + 5, masks, j + 4);
    }
#ifdef INK_EDGE4_PV
    pack_tile<true>(3, masks, 3);
#endif
#if defined(INK_EDGE_PV) && defined(TRISC_PACK)
    // The first three high tiles are still in DST0..2. Produce eight
    // independent column masks for each, then restore default packing.
    ckernel::sparse_probability<0>();
    ckernel::sparse_probability<1>();
    ckernel::sparse_probability<2>();
    ckernel::sparse_probability<3>();
    ckernel::sparse_probability<4>();
    ckernel::sparse_probability<5>();
    ckernel::sparse_probability<6>();
    ckernel::sparse_probability<7>();
    ckernel::probability_columns<0xffff>();
#endif
    pack_reconfig_data_format(acc_b);
    pack_tile<true>(3, acc_b, 3);
    pack_tile<true>(4, acc_b, 4);
#else
    for (unsigned j = 0; j < 5; ++j) {
        pack_tile(j, acc_b);
    }
#endif
    tile_regs_release();
#ifdef INK_EDGE_PV
    // Eight masks per high tile. Reserve a fourth group even when unused.
    sparse.push_back(32);
    sparse.wait_front(32);
#endif
    totals.push_back(5);
    totals.wait_front(5);
    [[maybe_unused]] auto base = totals.get_tile_address(0);
    meter.stage(5);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    [[maybe_unused]] auto output = reinterpret_cast<uint16_t*>(pr.get_write_ptr() << 4);
    [[maybe_unused]] auto raw = reinterpret_cast<const uint32_t*>(base);
#if defined(INK_FLOAT_CASTS) && !defined(INK_SPLIT_PV)
    split_probability_words(raw, output);
#endif
#ifndef INK_DEFER_STATS
    auto stats = raw + 4096;
    for (unsigned i = 0; i < 32; ++i) {
        auto peak = stats[tile_offset(i, 1)];
        state.next[i] = peak;
        state.peak[i][stripe] = peak;
        unsigned j = tile_offset(i, 0);
#ifdef INK_FLOAT_CASTS
        auto mass = scalar_bits(query_sum(read(reinterpret_cast<const float*>(stats + j))));
#else
        auto mass = finish_row<true>(output + j, reinterpret_cast<const float*>(raw + j), splat(0));
#endif
        if (fresh) {
            state.mass[i][stripe] = mass;
        } else {
            state.new_mass[i] = mass;
        }
    }
    if (!fresh) {
        rescale_dense(state, stripe);
#ifdef INK_CROSS_PAGES
        if (step == 32) {
            for (unsigned i = 0; i < crossing; ++i) {
                state.scale[i] = 0;
            }
        }
#endif
    }
#endif
#endif
#ifndef INK_SPLIT_PV
    pr.push_back(vector_tiles);
#endif
#if !defined(INK_SPLIT_PV) && !defined(INK_DEFER_STATS)
    totals.pop_front(5);
#endif
    meter.stage(6);
    return base;
}

inline void paired_values(
    unsigned step,
    [[maybe_unused]] unsigned address,
    [[maybe_unused]] unsigned crossing,
    Meter& meter,
    [[maybe_unused]] unsigned page_base) {
    DataflowBuffer pr(masks), scales(max_a);
    const unsigned start = step % 32 * 4;
#ifdef INK_KEEP_STRIPE
    bool keep = false;
#endif
#ifndef INK_SPLIT_PV
    pr.wait_front(vector_tiles);
#endif
#ifdef INK_DEFER_STATS
    // Queue all PV terms. While MATH finishes the weighted values, PACK
    // reduces the 32 page denominators and writes the rescaling column.
    matmul_four<masks, values, 24, 4, false, true>();
    meter.stage(7);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    delayed_statistics(step, address, crossing, page_base);
#endif
    meter.stage(8);
#ifdef INK_VECTOR_UPDATE
    if (step >= 32) {
        DataflowBuffer next(acc_a);
        next.reserve_back(4);
        meter.stage(9);
        tile_regs_commit();
        tile_regs_wait();
        meter.stage(10);
        for (unsigned j = 0; j < 4; ++j) {
            pack_tile(j, acc_a);
        }
        tile_regs_release();
        next.push_back(4);
        DataflowBuffer(acc_b).pop_front(5);
#ifdef INK_EDGE_PV
        DataflowBuffer(27).pop_front(32);
#endif
        pr.pop_front(vector_tiles);
        meter.stage(11);
        return;
    }
#endif
    if (step >= 32) {
#else
    if (step < 32) {
        matmul_four<masks, values, 24, 4, false>(step);
    } else {
        matmul_four<masks, values, 24, 4, false, true>();
#endif
        scales.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        auto& state = *reinterpret_cast<Ordered*>(address);
        auto column = reinterpret_cast<uint32_t*>(scales.get_write_ptr() << 4);
#ifdef INK_KEEP_STRIPE
        unsigned changed = 0;
#endif
        for (unsigned i = 0; i < 32; ++i) {
            column[tile_offset(i, 0)] = state.scale[i];
            column[tile_offset(i, 1)] = state.scale[i];
#ifdef INK_KEEP_STRIPE
            changed |= state.scale[i] ^ 0x3f800000u;
#endif
        }
#ifdef INK_KEEP_STRIPE
        // All three TRISCs consume the same decision before release.
        column[2] = changed;
#endif
#endif
        scales.push_back(1);
        scales.wait_front(1);
#ifdef INK_KEEP_STRIPE
        keep = read_tile_value(max_a, 0, 2) == 0;
        if (!keep)
#endif
        {
            sdpa_load_fp32<BroadcastType::COL>(max_a, 0, 7);
        }
        scales.pop_front(1);
#ifdef INK_KEEP_STRIPE
        if (!keep)
#endif
        {
            update_stripe<0>(start);
            update_stripe<2>(start);
        }
#ifdef INK_DEFER_STATS
    }
    {
#endif
        meter.stage(9);
        tile_regs_commit();
        tile_regs_wait();
        meter.stage(10);
#ifdef INK_KEEP_STRIPE
        if (keep) {
            pack_reconfig_l1_acc(1);
        }
#endif
        for (unsigned j = 0; j < 4; ++j) {
            pack_tile<true>(j, 24, start + j);
        }
#ifdef INK_KEEP_STRIPE
        if (keep) {
            pack_reconfig_l1_acc(0);
        }
#endif
        tile_regs_release();
    }
#if defined(INK_SPLIT_PV) || defined(INK_DEFER_STATS)
#ifdef INK_EDGE_PV
    DataflowBuffer(27).pop_front(32);
#endif
    DataflowBuffer(acc_b).pop_front(5);
#endif
    pr.pop_front(vector_tiles);
    meter.stage(11);
}
}  // namespace ink::attn::wide
