// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#define EXP_APPROX_MODE false
#define SDPA_FP32_SCORE_MATH 1
#define SDPA_FP32_ONLINE_STATE 1
#include "api/compute/compute_kernel_hw_startup.h"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "wide_vector.hpp"
#include "meter.hpp"
#ifdef INKLING_FIXED_SPLITS
#include "wide_exact.hpp"
#if defined(INKLING_SFPU_EXP) || defined(INK_FLOAT_EXP8)
#include "ordered_exp.hpp"
#endif
#ifdef INKLING_FP16_KV
#include "sdpa_compute.hpp"
#if defined(INK_FLOAT_CASTS) && defined(TRISC_PACK) && defined(__riscv_vector)
namespace ink::attn::wide {
#ifdef INK_THREE_PV
constexpr unsigned first_split_word = 3072;
#else
constexpr unsigned first_split_word = 0;
#endif
#ifdef INK_EDGE4_PV
#ifndef INK_EDGE_PV
#error "Four directly masked operands require hardware edge masking"
#endif
// Recover the signed correction from the final FP32 tile only. For
// a scaled high >= 2048, the smallest nonzero error comes from one
// FP32 step of at least 2^-13 (binary16 0x0800). This leaves room to
// encode the largest corrections without changing the packed high.
__attribute__((noinline)) inline void split_probability_words(
    const uint32_t* __restrict__ words, uint16_t* __restrict__ out) {
#pragma GCC unroll 1
    for (unsigned j = first_split_word; j < 4096; j += 32) {
        auto both = __riscv_vle32_v_u32m8(words + j, 32);
        auto large = __riscv_vmsgeu_vx_u32m8_b4(both, 0x68000000u, 32);
        auto low = __riscv_vnsrl_wx_u16m4(both, 0, 32);
        auto mag = __riscv_vand_vx_u16m4(low, 0x3fff, 32);
        auto range = __riscv_vmsltu_vx_u16m4_b4(__riscv_vsub_vx_u16m4(mag, 1, 32), 0x401, 32);
        auto recover = __riscv_vmand_mm_b4(large, range, 32);
        auto tail = __riscv_vmerge_vxm_u16m4(__riscv_vmv_v_x_u16m4(0, 32), 0x3fff, recover, 32);
        auto abs_low = __riscv_vadd_vv_u16m4(mag, tail, 32);
        auto sign = __riscv_vsll_vx_u16m4(__riscv_vand_vx_u16m4(low, 0x4000, 32), 1, 32);
        __riscv_vse16_v_u16m4(out + j + 4096, __riscv_vor_vv_u16m4(abs_low, sign, 32), 32);
    }
}
#elif defined(INK_WORD4) || defined(INK_WORD8)
// Each input contains the scaled high and low FP16 probability words.
// Launch independent loads first to overlap memory and integer narrowing.
__attribute__((noinline)) inline void split_probability_words(
    const uint32_t* __restrict__ words, uint16_t* __restrict__ out) {
#pragma GCC unroll 1
    for (unsigned j = first_split_word; j < 4096; j += 64) {
#ifdef INK_WORD8
        auto a = __riscv_vle32_v_u32m8(words + j, 32);
        auto b = __riscv_vle32_v_u32m8(words + j + 32, 32);
        auto put = [&](unsigned i, vuint32m8_t bits) {
            auto hi = __riscv_vnsrl_wx_u16m4(bits, 16, 32);
            auto lo = __riscv_vnsrl_wx_u16m4(bits, 0, 32);
            __riscv_vse16_v_u16m4(out + j + i, hi, 32);
            __riscv_vse16_v_u16m4(out + j + i + 4096, lo, 32);
        };
        put(0, a);
        put(32, b);
#else
        auto a = __riscv_vle32_v_u32m4(words + j, 16);
        auto b = __riscv_vle32_v_u32m4(words + j + 16, 16);
        auto c = __riscv_vle32_v_u32m4(words + j + 32, 16);
        auto d = __riscv_vle32_v_u32m4(words + j + 48, 16);
        auto put = [&](unsigned i, vuint32m4_t bits) {
            auto hi = __riscv_vnsrl_wx_u16m2(bits, 16, 16);
            auto lo = __riscv_vnsrl_wx_u16m2(bits, 0, 16);
            __riscv_vse16_v_u16m2(out + j + i, hi, 16);
            __riscv_vse16_v_u16m2(out + j + i + 4096, lo, 16);
        };
        put(0, a);
        put(16, b);
        put(32, c);
        put(48, d);
#endif
    }
}
#else
inline void split_probability_words(const uint32_t* words, uint16_t* out) {
    for (unsigned j = first_split_word; j < 4096; j += lanes) {
        auto bits = __riscv_vle32_v_u32m4(words + j, lanes);
        __riscv_vse16_v_u16m2(out + j, __riscv_vnsrl_wx_u16m2(bits, 16, lanes), lanes);
        __riscv_vse16_v_u16m2(out + j + 4096, __riscv_vnsrl_wx_u16m2(bits, 0, lanes), lanes);
    }
}
#endif
}  // namespace ink::attn::wide
#endif
#ifdef INK_TILE_FLOAT
#include "paired_page.hpp"
#endif
#ifdef INKLING_SFPU_ACCUM
#include "ordered_pv.hpp"
#ifdef INK_RESIDENT_ATTN
#include "resident.hpp"
#endif
#endif
#endif
#endif

namespace ink::attn::wide {
#ifdef INKLING_SFPU_ACCUM
inline void stripe_pv(unsigned distance, [[maybe_unused]] unsigned state_address) {
    DataflowBuffer pr(masks);
    if (distance >= 32) {
        DataflowBuffer scale(max_a);
        scale.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        auto& context = *reinterpret_cast<Ordered*>(state_address);
        auto column = reinterpret_cast<uint32_t*>(scale.get_write_ptr() << 4);
        [[maybe_unused]] unsigned changed = 0;
        for (unsigned i = 0; i < 32; ++i) {
            column[tile_offset(i, 0)] = context.scale[i];
            column[tile_offset(i, 1)] = context.scale[i];
#ifdef INK_STABLE_PV
            changed |= context.scale[i] ^ 0x3f800000u;
#endif
        }
#ifdef INK_STABLE_PV
        // Only column zero is part of the broadcast operand.
        column[2] = changed;
#endif
#endif
        scale.push_back(1);
    }
    pr.wait_front(4);
    ordered_pv(distance);
    pr.pop_front(4);
}
#endif
// The pack RISC reads the received inputs directly in L1. Do not release
// these slots on unpack until pack has finished the RVV stores.
inline void finish_vectors() {
    DataflowBuffer ack(staging);
    ack.reserve_back(1);
    ack.push_back(1);
    ack.wait_front(1);
    ack.pop_front(1);
}
#ifdef INK_KV_WINDOW
// Both buffers are idle between attention windows. Use the first eight
// of nine KV-output tiles and a 16-tile reservation in the K queue.
__attribute__((noinline)) inline void expand_window(const Parameters& p, unsigned page) {
    static_assert(result_tiles >= Window::tiles);
    DataflowBuffer input(keys), out(kv_output);
    Window batch(p, page);
    for (unsigned i = p.worker; i < batch.count; i += cores) {
        input.wait_front(16);
        out.reserve_back(result_tiles);
        [[maybe_unused]] auto ptr = input.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        auto high = reinterpret_cast<const uint16_t*>(ptr);
        auto codes = reinterpret_cast<const int8_t*>(ptr + Window::tiles * 2048);
        auto low = reinterpret_cast<uint16_t*>(out.get_write_ptr() << 4);
#pragma GCC unroll 1
        for (unsigned j = 0; j < Window::tiles * 1024; j += group_size) {
            expand_byte_group(high + j, codes + j, low + j);
        }
#endif
        out.push_back(result_tiles);
        finish_vectors();
        input.pop_front(16);
    }
#ifdef INK_SHARE_TILED
    if (batch.pad(p.worker)) {
        input.wait_front(16);
        input.pop_front(16);
    }
#endif
}
#endif
inline void cache(const Parameters& p) {
    DataflowBuffer in(kv_input), out(kv_output);
    for (unsigned task = p.worker; task < p.kv_count(); task += cores) {
        in.wait_front(input_tiles);
        out.reserve_back(result_tiles);
        auto addr = in.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        cache_rows(
            *reinterpret_cast<Inputs*>(addr),
            *reinterpret_cast<Output*>(out.get_write_ptr() << 4),
            p,
            CacheTask(p, task));
#endif
        out.push_back(result_tiles);
        finish_vectors();
        in.pop_front(input_tiles);
    }
}
// Keep query computation out of the outer loop to avoid GCC vector stack spills.
__attribute__((noinline)) void attention(const Parameters& p, const QueryTask& t, Meter& meter) {
    DataflowBuffer data(q_input), q(query), r(rel_query), projected(bias), mask(masks), tmp(staging), result(gated);
    data.wait_front(11);
    q.reserve_back(vector_tiles);
    r.reserve_back(1);
    auto addr = data.get_tile_address(0);
    meter.lap(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& src = *reinterpret_cast<QueryData*>(addr);
    normalize(
        src,
        reinterpret_cast<uint16_t*>(q.get_write_ptr() << 4),
        reinterpret_cast<uint16_t*>(r.get_write_ptr() << 4),
        t);
#endif
    r.push_back(1);
    q.push_back(vector_tiles);
    meter.lap(2);
    pack_reconfig_data_format(bias);
#if defined(INK_FLOAT_ATTN) && !defined(INK_UNSPLIT_QK)
    r.wait_front(1);
#ifdef INK_CACHE_REL
    cache_query_planes<rel_query, 1>();
#endif
    for (unsigned j = 0; j < 8; ++j) {
        matmul_four<rel_query, profiles, bias, 1, true>();
    }
#ifdef INK_CACHE_REL
    DataflowBuffer(58).pop_front(cache_tiles);
#endif
#else
    matmul_blocks(rel_query, profiles, bias, 1, 32, 1, 1, 8, 1, 1, 4, true);
#endif
    r.pop_front(1);
#ifdef INK_CACHE_PLANES
    cache_query_planes();
#endif
    projected.wait_front(32);
    auto vectors = projected.get_tile_address(0);
    meter.lap(3);
#ifdef INKLING_FIXED_SPLITS
    DataflowBuffer storage(24), score(scores), pr(masks), current(acc_a);
    storage.reserve_back(ordered_pages);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto& context = *reinterpret_cast<Ordered*>(storage.get_write_ptr() << 4);
#ifdef INK_RESIDENT_ATTN
    // Incomplete query blocks still use full FP32 accumulator tiles.
    // Initialize only the padding skipped by the masked page routine.
    if (p.full && (p.start + t.offset) / 128 >= 32) {
        for (unsigned i = t.rows; i < 32; ++i) {
            for (unsigned s = 0; s < 32; ++s) {
                context.mass[i][s] = 0;
                context.peak[i][s] = 0;
                for (unsigned j = 0; j < 128; j += lanes) {
                    save(ordered_vector(context, i, s, j), splat(0));
                }
            }
        }
    }
#endif
#endif
#ifdef INK_FRESH_ATTN
    const bool aligned = t.rows == 32 && (p.start + t.offset) % 128 <= 96;
#ifdef INK_BIAS_TILES
    constexpr bool retile = true;
    if (aligned) {
#if defined(TRISC_PACK) && defined(__riscv_vector)
        bias_tiles(p, t, context, reinterpret_cast<const float*>(vectors));
#endif
        finish_vectors();
    }
#else
    constexpr bool retile = false;
#endif
#endif
#ifdef INK_TILE_FLOAT
#ifdef INK_CROSS_PAGES
    constexpr bool same_page = true;
    unsigned start = p.start + t.offset;
    unsigned crossing = start < t.last * 128 ? t.last * 128 - start : 0;
#else
    const bool same_page = t.rows == 32 && (p.start + t.offset) % 128 <= 96;
    constexpr unsigned crossing = 0;
#endif
#ifdef INK_BIAS_TILES
    constexpr bool initial_pages = true;
    if (same_page) {
#if defined(TRISC_PACK) && defined(__riscv_vector)
        bias_tiles(p, t, context, reinterpret_cast<const float*>(vectors));
#endif
        finish_vectors();
    }
#else
    constexpr bool initial_pages = false;
#endif
#endif
    for (unsigned step = 0; step <= t.last - t.first; ++step) {
#ifdef INK_KV_WINDOW
        if (Window::begin(p, t, t.last - step, step)) {
            expand_window(p, t.last - step);
        }
#endif
#ifdef INK_TILE_FLOAT
        if (same_page && (initial_pages || step >= 9)) {
            q.wait_front(vector_tiles);
            meter.begin();
            auto base = paired_probabilities(step, storage.get_write_ptr() << 4, crossing, meter, addr, t.rows);
            meter.lap(6);
            paired_values(step, storage.get_write_ptr() << 4, crossing, meter, base);
            meter.lap(7);
            continue;
        }
#endif
        unsigned page = t.last - step;
#ifdef INK_RESIDENT_ATTN
#ifdef INK_FRESH_ATTN
        if (aligned && (retile || step >= 9) && step < 32) {
            q.wait_front(vector_tiles);
            resident_probability(step, storage.get_write_ptr() << 4, true);
            meter.lap(6);
            stripe_pv(step, storage.get_write_ptr() << 4);
            meter.lap(7);
            continue;
        }
#endif
        // Even the oldest row has already initialized this stripe.
        const bool resident = p.full && (p.start + t.offset) / 128 >= page + 32;
        if (resident) {
            q.wait_front(vector_tiles);
            resident_probability(step % 32, storage.get_write_ptr() << 4);
            meter.lap(6);
            stripe_pv(step, storage.get_write_ptr() << 4);
            meter.lap(7);
            continue;
        }
#endif
#ifdef INKLING_FP16_KV
        q.wait_front(vector_tiles);
        matmul_four<query, keys, scores, 4, true>();
        score.wait_front(4);
#else
        pack_reconfig_data_format(scores);
        matmul_blocks(query, keys, scores, 1, 4, 4, 1, 1, 4, 1, 4, true);
        score.wait_front(4);
#endif
        auto scores_address = score.get_tile_address(0);
        meter.lap(5);
        pr.reserve_back(vector_tiles);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        probabilities_ordered(
            p,
            t,
            page,
            context,
            reinterpret_cast<const float*>(vectors),
            reinterpret_cast<float*>(scores_address),
            reinterpret_cast<uint16_t*>(pr.get_write_ptr() << 4));
#endif
#if defined(INKLING_SFPU_EXP) || defined(INK_FLOAT_EXP8)
#if defined(INKLING_SFPU_MASKED) || defined(INK_FLOAT_EXP8)
        {
#else
        if (dense(p, t, page)) {
#endif
#ifdef INKLING_SFPU_SHIFT
            DataflowBuffer peaks(max_a);
            peaks.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            auto column = reinterpret_cast<uint32_t*>(peaks.get_write_ptr() << 4);
            for (unsigned i = 0; i < 32; ++i) {
                column[tile_offset(i, 0)] = context.next[i];
                column[tile_offset(i, 1)] = context.next[i];
            }
#endif
            peaks.push_back(1);
            peaks.wait_front(1);
#else
            // Pack wrote shifted scores in-place. Do not let unpack load them
            // until the RVV stores have completed.
            finish_vectors();
#endif
            DataflowBuffer exponents(acc_b);
#if defined(INK_FLOAT_CASTS) || defined(INK_TILE_FLOAT)
            constexpr unsigned exponent_tiles = 5;
#elif defined(INKLING_SFPU_CAST)
            constexpr unsigned exponent_tiles = 1;
#else
            constexpr unsigned exponent_tiles = 4;
#endif
            exponents.reserve_back(exponent_tiles);
#ifndef INKLING_SFPU_CAST
            pack_reconfig_data_format(acc_b);
#endif
            tile_regs_acquire();
            for (unsigned j = 0; j < 4; ++j) {
                sdpa_load_fp32(scores, j, j);
            }
#ifdef INKLING_SFPU_SHIFT
            sdpa_load_fp32<BroadcastType::COL>(max_a, 0, 5);
            peaks.pop_front(1);
#if defined(INKLING_SFPU_MASKED) || defined(INK_FLOAT_EXP8)
            if (dense(p, t, page))
#endif
            {
                binop_with_scalar_tile_init();
                for (unsigned j = 0; j < 4; ++j) {
                    mul_unary_tile(j, __builtin_bit_cast(uint32_t, 0.08838834764831845f / (1u << 18)));
                }
            }
            sub_binary_tile_init();
            for (unsigned j = 0; j < 4; ++j) {
                sub_binary_tile(j, 5, j);
            }
#endif
            binop_with_scalar_tile_init();
            for (unsigned j = 0; j < 4; ++j) {
                ink_exp5_tile(j);
            }
#if defined(INKLING_SFPU_CAST) || defined(INK_FLOAT_CASTS)
            ink_accumulate_probability_tile<0>();
            ink_accumulate_probability_tile<1>();
            ink_accumulate_probability_tile<2>();
            ink_accumulate_probability_tile<3>();
#endif
            tile_regs_commit();
            tile_regs_wait();
#ifdef INKLING_SFPU_CAST
            pack_reconfig_data_format(masks);
            for (unsigned j = 0; j < 4; ++j) {
                pack_tile(j, masks);
            }
            pack_reconfig_data_format(acc_b);
            pack_tile(4, acc_b);
#else
            for (unsigned j = 0; j < exponent_tiles; ++j) {
#if defined(INK_TILE_FLOAT) && !defined(INK_FLOAT_CASTS)
                // The tiled peak path consumes a five-tile buffer.
                // Keep the same rotation for this four-tile fallback.
                pack_tile(j % 4, acc_b);
#else
                pack_tile(j, acc_b);
#endif
            }
#endif
            tile_regs_release();
            exponents.push_back(exponent_tiles);
            exponents.wait_front(exponent_tiles);
            auto ptr = exponents.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INK_FLOAT_CASTS
            split_probability_words(
                reinterpret_cast<const uint32_t*>(ptr), reinterpret_cast<uint16_t*>(pr.get_write_ptr() << 4));
            ptr += 4 * 4096;
#endif
#if defined(INKLING_SFPU_MASKED) || defined(INK_FLOAT_EXP8)
            if (!dense(p, t, page)) {
                masked_finish(
                    p,
                    t,
                    page,
                    context,
                    reinterpret_cast<const float*>(ptr),
                    reinterpret_cast<uint16_t*>(pr.get_write_ptr() << 4));
            } else
#endif
            {
                dense_finish(
                    context,
                    reinterpret_cast<const float*>(ptr),
                    reinterpret_cast<uint16_t*>(pr.get_write_ptr() << 4),
                    ((p.start + t.offset) / 128 - page) % 32);
            }
#endif
            exponents.pop_front(exponent_tiles);
        }
#endif
        pr.push_back(vector_tiles);
        meter.lap(6);
        score.pop_front(4);
#ifdef INKLING_SFPU_ACCUM
        unsigned first = p.start + t.offset;
        if (p.full && t.rows == 32 && first % 128 <= 96) {
            unsigned distance = first / 128 - page;
            stripe_pv(distance, storage.get_write_ptr() << 4);
            meter.lap(7);
            continue;
        }
#endif
#ifdef INKLING_FP16_KV
        pr.wait_front(vector_tiles);
#ifdef INK_STORE_PLANES
        if (step < 32 && (p.start + t.offset) % 128 + t.rows <= 128) {
            matmul_four<masks, values, 24, 4, false>(step);
            pr.pop_front(vector_tiles);
            meter.lap(7);
            continue;
        }
#endif
        matmul_four<masks, values, acc_a, 4, false>();
#else
        pack_reconfig_data_format(acc_a);
        matmul_blocks(masks, values, acc_a, 1, 4, 4, 1, 1, 4, 1, 4, false);
#endif
        pr.pop_front(vector_tiles);
        current.wait_front(4);
        auto pv_address = current.get_tile_address(0);
        meter.lap(7);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        accumulate_ordered(p, t, page, context, reinterpret_cast<const float*>(pv_address));
#endif
        current.pop_front(4);
        meter.lap(8);
    }
#ifdef INK_VECTOR_UPDATE
    if (t.last - t.first >= 32) {
        vector_update(storage.get_write_ptr() << 4, t.last - t.first);
    }
#endif
#if defined(INKLING_SFPU_ACCUM) || defined(INK_STORE_PLANES)
    storage.push_back(ordered_pages);
    storage.wait_front(ordered_pages);
#endif
    result.reserve_back(output_tiles);
#ifdef INK_CAPTURE_CONTEXT
    DataflowBuffer tap(26);
    tap.reserve_back(4);
    [[maybe_unused]] auto captured = reinterpret_cast<float*>(tap.get_write_ptr() << 4);
#else
    [[maybe_unused]] constexpr float* captured = nullptr;
#endif
#if defined(TRISC_PACK) && defined(__riscv_vector)
    combine_ordered(p, t, context, src, reinterpret_cast<uint16_t*>(result.get_write_ptr() << 4), captured);
#endif
#ifdef INK_CAPTURE_CONTEXT
    tap.push_back(4);
#endif
    result.push_back(output_tiles);
#if defined(INKLING_SFPU_ACCUM) || defined(INK_STORE_PLANES)
    // The CB24 push above fences the tiled PV writes before combine.
    // Keep this task's gate and sink alive until RVV has read the last
    // row. Otherwise unpack releases q_input for the next query early.
    finish_vectors();
#else
    storage.push_back(ordered_pages);
    storage.wait_front(ordered_pages);
#endif
    storage.pop_front(ordered_pages);
    projected.pop_front(32);
#ifdef INK_CACHE_PLANES
    DataflowBuffer(58).pop_front(cache_tiles);
#endif
    q.pop_front(vector_tiles);
#else
    mask.reserve_back(40);
    tmp.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    shift(
        reinterpret_cast<float*>(vectors),
        reinterpret_cast<uint16_t*>(mask.get_write_ptr() << 4),
        reinterpret_cast<uint16_t*>(tmp.get_write_ptr() << 4) + 16,
        p,
        t);
#endif
    mask.push_back(40);
    tmp.push_back(1);
    tmp.wait_front(1);
    tmp.pop_front(1);
    projected.pop_front(32);
    meter.lap(4);
    unsigned prev_max = max_a, cur_max = max_b, prev_sum = sum_a, cur_sum = sum_b, prev_acc = acc_a, cur_acc = acc_b;
    constexpr uint32_t unit = 0x3f800000;
#ifdef INKLING_ROW_STATS
    DataflowBuffer stats(22);
    stats.reserve_back(2);
#endif
    for (unsigned page = t.first; page <= t.last; ++page) {
        pack_reconfig_data_format(scores);
        matmul_blocks(query, keys, scores, 1, 4, 4, 1, 1, 4, 1, 4, true);
        meter.lap(5);
        if (page >= t.masked) {
            add_mask_block_fp32(scores, masks, 4);
            mask.pop_front(4);
        }
        reduce_max_row_fp32<scores, 1>(cur_max, prev_max, 4, page != t.first);
        sub_exp_block_bcast_cols_inplace<scores, 1, unit>(cur_max, cur_sum, 4);
        meter.lap(6);
        pack_reconfig_data_format(cur_acc);
        matmul_blocks(scores, values, cur_acc, 1, 4, 4, 1, 1, 4, 1, 4, false);
        DataflowBuffer(scores).pop_front(4);
        meter.lap(7);
        if (page != t.first) {
            reconfig_data_format(prev_max, cur_max);
            sub_exp_block<unit>(prev_max, cur_max, factor, 1);
            DataflowBuffer(prev_max).pop_front(1);
            online_mul_add_fp32<1, 1, true, false>(prev_sum, factor, cur_sum);
            online_mul_add_fp32<1, 4, true, true>(prev_acc, factor, cur_acc);
        }
#ifdef INKLING_ROW_STATS
        if (page - t.first < 32) {
            DataflowBuffer hi(cur_max), total(cur_sum);
            hi.wait_front(1);
            total.wait_front(1);
            auto m = hi.get_tile_address(0);
            auto d = total.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            auto output = reinterpret_cast<uint16_t*>(stats.get_write_ptr() << 4);
            for (unsigned i = 0; i < 32; ++i) {
                unsigned col = page - t.first;
                unsigned off = tile_offset(i, col / 16) + col % 16;
                output[off] = reinterpret_cast<uint32_t*>(m)[tile_offset(i, 0)] >> 16;
                auto den = reinterpret_cast<float*>(d);
                auto mass = sum(add(read(den + tile_offset(i, 0)), read(den + tile_offset(i, 1))));
                output[1024 + off] = __riscv_vmv_x_s_u32m4_u32(__riscv_vreinterpret_v_f32m4_u32m4(mass)) >> 16;
            }
#endif
        }
#endif
        std::swap(prev_max, cur_max);
        std::swap(prev_sum, cur_sum);
        std::swap(prev_acc, cur_acc);
        meter.lap(8);
    }
    if (t.last - t.masked + 1 < 10) {
        mask.pop_front(40 - 4 * (t.last - t.masked + 1));
    }
    q.pop_front(vector_tiles);
    DataflowBuffer acc(prev_acc), sm(prev_sum), peak(prev_max);
    acc.wait_front(4);
    sm.wait_front(1);
    peak.wait_front(1);
    auto accumulated = acc.get_tile_address(0);
    auto denominator = sm.get_tile_address(0);
    auto maxima = peak.get_tile_address(0);
    result.reserve_back(output_tiles);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    finish(
        src,
        t,
        reinterpret_cast<float*>(accumulated),
        reinterpret_cast<float*>(denominator),
        reinterpret_cast<float*>(maxima),
        reinterpret_cast<uint16_t*>(result.get_write_ptr() << 4));
#endif
#ifdef INKLING_ROW_STATS
    stats.push_back(2);
#endif
    result.push_back(output_tiles);
    finish_vectors();
    acc.pop_front(4);
    sm.pop_front(1);
    peak.pop_front(1);
#endif
    data.pop_front(11);
    meter.lap(9);
}
}  // namespace ink::attn::wide
void kernel_main() {
    using namespace ink::attn::wide;
    compute_kernel_hw_startup<SrcOrder::Reverse>(query, keys, scores);
    Parameters p{
        get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), bool(get_arg_val<uint32_t>(3))};
#ifdef INKLING_DYNAMIC
    DataflowBuffer control(25);
    control.wait_front(1);
    p.start = read_tile_value(25, 0, 0);
    p.length = read_tile_value(25, 0, 1);
#ifdef INK_PACK_PROMPTS
    p.starts = read_tile_value(25, 0, 2);
#endif
    control.pop_front(1);
    if (!p.length) {
        return;
    }
#endif
    Meter meter;
#if defined(INK_STRIDE_PV) && defined(TRISC_PACK) && defined(__riscv_vector)
    // Before the first reservation, only PACK owns this dedicated L1
    // ring. The other two TRISCs must wait for the first push to read it.
    auto sparse = reinterpret_cast<uint32_t*>(DataflowBuffer(59).get_write_ptr() << 4);
    auto zero = __riscv_vmv_v_x_u32m8(0, 32);
    for (unsigned i = 0; i < 16 * 512; i += 32) {
        __riscv_vse32_v_u32m8(sparse + i, zero, 32);
    }
#endif
    cache(p);
    meter.lap(0);
    DataflowBuffer unit(ones);
    unit.wait_front(1);
    for (unsigned task = p.worker; task < p.q_count(); task += cores) {
        attention(p, QueryTask(p, task), meter);
        meter.publish();
    }
    unit.pop_front(1);
}
