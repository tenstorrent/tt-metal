// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "softmax.hpp"
#include "burst.hpp"
#ifdef INK_BURST_KV
#include "api/compute/experimental/matmul_custom.h"
#endif
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "clock.hpp"
#if defined(INK_RVV_QK) || defined(INK_RVV_PV)
#include "vector_product.hpp"
#endif
#if defined(INK_FLOAT_ATTN) && !defined(INK_UNSPLIT_QK)
#include "high_product.hpp"
#endif
#ifdef INK_STREAM_QK
#include "stream_qk.hpp"
#endif

namespace ink::attn {
template <unsigned A, unsigned B, unsigned Out, unsigned K, bool Transpose, bool Keep = false>
inline void matmul_four(unsigned start = 0, [[maybe_unused]] bool paired_tiles = false) {
#ifdef INK_RVV_QK
    if constexpr (K == 4 && Transpose) {
        vector_product<A, B, Out, Transpose>();
        return;
    }
#endif
#ifdef INK_RVV_PV
    if constexpr (K == 4 && !Transpose) {
        vector_product<A, B, Out, Transpose>();
        return;
    }
#endif
#ifdef INK_STORE_PLANES
    constexpr bool direct_store = (Out == 24 && A == 8 && !Transpose);
#else
    constexpr bool direct_store = false;
#endif
    DataflowBuffer b(B), out(Out);
#ifdef INK_TYPED_PLANES
    matmul_block_init<true>(A, B, Transpose, 4, 1, K);
#else
    matmul_block_init(A, B, Transpose, 4, 1, K);
#endif
#if defined(INKLING_FP16_KV) && (!defined(INK_PAIRED_ATTN) || defined(INK_FLOAT_ATTN))
    if constexpr (K == 4) {
        half_inputs();
    } else
#endif
    {
        reconfig_data_format(B, A);
    }
#ifdef INK_BURST_PAIR
    const bool burst_values = paired_tiles && B == 22 && !Transpose;
    if (burst_values) {
        matmul_set_in1_column_stride(B, 2);
    }
#endif
    pack_reconfig_data_format(Out);
#if defined(INK_BYTE_KV) && !defined(INK_KV_WINDOW)
    [[maybe_unused]] unsigned high = 0, low = 0;
#if defined(INK_FUSED_SLIDING)
    // Both terms are already expanded. Retain the original UNPACK
    // and PACK address handshakes and 32-tile ready condition.
    constexpr bool stage_codes = false;
#elif defined(INK_PIPE_BYTES)
#if defined(INK_HEAD_CACHE) || defined(INK_CACHE_PLANES)
    constexpr bool stage_codes = K == 4 && !Transpose;
#else
    constexpr bool stage_codes = K == 4;
#endif
#else
    constexpr bool stage_codes = false;
#endif
    if constexpr (K == 4) {
        b.wait_front(32);
        high = b.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        const auto& layout = get_local_cb_interface(B);
        low = high + 32768;
        if (low == (layout.fifo_limit << 4)) {
            low -= layout.fifo_size << 4;
        }
        if constexpr (!stage_codes) {
#if defined(INK_FUSED_SLIDING)
            static_assert(B == 21 || B == 22);
#elif defined(INK_FUSED_KEY_HELPER)
            // CB21 arrived fully expanded. Preserve all address handshakes.
            if constexpr (B != 21) {
                expand_page(reinterpret_cast<const uint16_t*>(high), reinterpret_cast<uint16_t*>(low));
            }
#elif defined(INK_PROBE_KEY_HELPER)
            // Keep the UNPACK/PACK address handshake for both runtime modes.
            if (B != 21 || !get_arg_val<uint32_t>(3)) {
                expand_page(reinterpret_cast<const uint16_t*>(high), reinterpret_cast<uint16_t*>(low));
            }
#else
            expand_page(reinterpret_cast<const uint16_t*>(high), reinterpret_cast<uint16_t*>(low));
#endif
        }
#endif
    } else
#endif
    {
        b.wait_front(K * 4);
    }
    if constexpr (!direct_store && !Keep) {
        out.reserve_back(4);
    }
    tile_regs_acquire();
#if defined(INK_BURST_KV) && !defined(INK_PAIRED_ATTN)
    if (paired_tiles && B == 22 && !Transpose) {
        matmul_set_in1_column_stride(B, 2);
        for (unsigned k = 0; k < 4; ++k) {
            matmul_block(A, B, k, burst::value_row(k), 0, false, 4, 1, 4);
        }
        matmul_set_in1_column_stride(B, 1);
    } else
#endif
    {
#if defined(INK_FLOAT_ATTN) && !defined(INK_UNSPLIT_QK)
        const auto plane_base = PlaneInput<A, B, Transpose>::base();
#endif
        for (unsigned k = 0; k < K; ++k) {
#if defined(INK_FLOAT_ATTN) && !defined(INK_UNSPLIT_QK)
#ifdef INK_BURST_PAIR
            high_product<A, B, Transpose>(
                direct_store ? k : start + k, burst_values ? burst::value_row(k) : k * 4, plane_base);
#else
            high_product<A, B, Transpose>(direct_store ? k : start + k, k * 4, plane_base);
#if defined(INK_BYTE_KV) && !defined(INK_KV_WINDOW) && defined(TRISC_PACK) && defined(__riscv_vector)
            if constexpr (stage_codes) {
                // Unpack can stream this group of high planes while PACK
                // expands the associated four tiles of the low operand.
                expand_page<4>(
                    reinterpret_cast<const uint16_t*>(high) + k * 4096, reinterpret_cast<uint16_t*>(low) + k * 4096);
            }
#endif
#endif
#else
            matmul_block(A, B, start + k, k * 4, 0, Transpose, 4, 1, K);
#endif
        }
    }
#ifdef INK_SPLIT_PV
    if constexpr (A == 8 && !Transpose && K == 4) {
        DataflowBuffer pr(A);
        pr.push_back(vector_tiles);
        pr.wait_front(vector_tiles);
    }
#endif
#ifdef INK_PAIRED_ATTN
    if constexpr (K == 4) {
#ifdef INK_BURST_PAIR
        // For V, DRAM tiles j and j+8 arrive side by side. Rows are at
        // indices 0,8,1,9 and column stride two restores the output order.
        auto lower_term = [&](unsigned first) {
            if (burst_values) {
                matmul_block_k<true>(A, B, first, 0, 0, Transpose, 4, 1, 4, 2, 8);
                matmul_block_k<true>(A, B, first + 2, 1, 0, Transpose, 4, 1, 4, 2, 8);
            } else {
                matmul_block_k<true>(A, B, first, 0, 0, Transpose, 4, 1, 4, 4, 4);
            }
        };
        lower_term(4);
        b.pop_front(16);
        b.wait_front(16);
        lower_term(0);
        lower_term(4);
#else
        // A and B each have a second tile group. Keep the same FP32
        // destination across high×high, low×high, high×low. Release each
        // 16-tile group individually for the 48-page resident alias.
        // The half control also includes low×low before releasing DST.
#ifdef INK_TYPED_PLANES
        matmul_block_k<true>(A, B, 4, 0, 0, Transpose, 4, 1, 4, 4, 4);
#elif defined(INK_HEAD_LOOP)
        matmul_block_k<false>(A, B, 4, 0, 0, Transpose, 4, 1, 4, 4, 4);
#else
        for (unsigned k = 0; k < 4; ++k) {
            matmul_block(A, B, 4 + k, k * 4, 0, Transpose, 4, 1, 4);
        }
#endif
#if defined(INK_BYTE_KV) && !defined(INK_KV_WINDOW)
        // Do not release the high operand until PACK has used its exponents.
        // This also fences the in-place conversion before unpack reads low.
        DataflowBuffer completed(59);
        completed.reserve_back(8);
        completed.push_back(8);
        completed.wait_front(8);
        completed.pop_front(8);
#endif
        b.pop_front(16);
        b.wait_front(16);
#ifdef INK_TYPED_PLANES
        matmul_block_k<true>(A, B, 0, 0, 0, Transpose, 4, 1, 4, 4, 4);
#elif defined(INK_HEAD_LOOP)
        matmul_block_k<false>(A, B, 0, 0, 0, Transpose, 4, 1, 4, 4, 4);
#else
        for (unsigned k = 0; k < 4; ++k) {
            matmul_block(A, B, k, k * 4, 0, Transpose, 4, 1, 4);
        }
#endif
#ifdef INK_FLOAT_ATTN
#ifdef INK_TYPED_PLANES
        matmul_block_k<true>(A, B, 4, 0, 0, Transpose, 4, 1, 4, 4, 4);
#elif defined(INK_HEAD_LOOP)
        matmul_block_k<false>(A, B, 4, 0, 0, Transpose, 4, 1, 4, 4, 4);
#else
        for (unsigned k = 0; k < 4; ++k) {
            matmul_block(A, B, 4 + k, k * 4, 0, Transpose, 4, 1, 4);
        }
#endif
#endif
#endif
    }
#endif
    if constexpr (Keep) {
        // The caller consumes the product directly in DST and owns
        // the subsequent commit, pack and destination release.
        b.pop_front(K * 4);
        return;
    }
    tile_regs_commit();
    b.pop_front(K * 4);
    tile_regs_wait();
    for (unsigned j = 0; j < 4; ++j) {
        unsigned tile = paired_tiles && B == 21 && Transpose ? burst::score(j) : j;
        if constexpr (direct_store) {
            pack_tile<true>(tile, Out, start * 4 + j);
        } else {
            pack_tile(tile, Out);
        }
    }
    tile_regs_release();
    if constexpr (!direct_store) {
        out.push_back(4);
    }
}

#ifdef INKLING_TEAM_REDUCE
inline void reduce_users(unsigned worker, unsigned batch, bool full) {
    Reduction task(worker, batch);
    if (!task.stop) {
        return;
    }
    DataflowBuffer gathered(30), out(31);
    out.reserve_back(4);
#if defined(INK_EARLY_PAD) && defined(TRISC_PACK) && defined(__riscv_vector)
    // The publisher has no work until its first set of partials arrives.
    // Only touch unused rows, which no remote partner supplies.
    if (task.stop == batch) {
        pad_context(reinterpret_cast<uint16_t*>(out.get_write_ptr() << 4), batch);
    }
#endif
    for (unsigned u = task.first; u < task.stop; ++u) {
        gathered.wait_front(combination_pages);
        clock_mark(9);
        auto src = gathered.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        combine(
            *reinterpret_cast<Combination*>(src),
            reinterpret_cast<uint16_t*>(out.get_write_ptr() << 4),
            task.head,
            batch,
            u,
            full);
#endif
        clock_mark(10);
        // Reuse the probability buffer, whose sole producer is pack.
        // Fence RVV loads before unpack returns the partials to DMA.
        DataflowBuffer consumed(25);
        consumed.reserve_back(vector_tiles);
        consumed.push_back(vector_tiles);
        consumed.wait_front(vector_tiles);
        consumed.pop_front(vector_tiles);
        gathered.pop_front(combination_pages);
    }
    out.push_back(4);
}
#endif

inline void sdpa_compute(unsigned worker, unsigned batch, bool full) {
    if (worker >= 64) {
#ifdef INKLING_TEAM_REDUCE
        reduce_users(worker, batch, full);
#else
        if (worker < 70) {
            DataflowBuffer gathered(30), out(31);
            out.reserve_back(4);
#ifdef INKLING_FIXED_SPLITS
            unsigned users = batch;
#else
            unsigned users = 1;
#endif
            for (unsigned u = 0; u < users; ++u) {
                gathered.wait_front(combination_pages);
                auto src = gathered.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
                combine(
                    *reinterpret_cast<Combination*>(src),
                    reinterpret_cast<uint16_t*>(out.get_write_ptr() << 4),
                    worker - 64,
                    batch,
                    u,
                    full);
#endif
#ifdef INKLING_FIXED_SPLITS
                // CB18 is otherwise unused on reducer cores. Fence direct RVV loads
                // before unpack permits DMA into the same seven-page input slot.
                DataflowBuffer consumed(18);
                consumed.reserve_back(query_tiles);
                consumed.push_back(query_tiles);
                consumed.wait_front(query_tiles);
                consumed.pop_front(query_tiles);
#endif
                gathered.pop_front(combination_pages);
            }
            out.push_back(4);
        }
#endif
        return;
    }
    DataflowBuffer meta(20), query(18), scores(24), p(25), pv(27), partial(28);
    meta.wait_front(9);
    clock_mark(2);
    unsigned user = (worker % 32) / physical_splits(batch);
    unsigned pos = read_tile_value(20, 0, user);
    if (user >= batch) {
        pos = UINT32_MAX;
    }
    Schedule plan(pos, worker, batch, full);
    partial.reserve_back(partial_pages);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    const bool single = split_heads(batch, full, pos);
    const unsigned first_head = single ? (worker % 32) % 3 : 0;
    const unsigned end_head = single ? first_head + 1 : 3;
    auto* states = reinterpret_cast<PartialSet*>(partial.get_write_ptr() << 4);
#ifndef INKLING_FIXED_SPLITS
    clear_partial(*states);
#endif
#endif
    if (plan.count) {
        query.wait_front(query_tiles);
#ifdef INK_HEAD_CACHE
        cache_head_planes();
#endif
        clock_mark(3);
#ifdef INKLING_PIPELINED_QK
        bool prefetched = false;
        unsigned short_reads = 0;
#endif
        for (unsigned i = 0; i < plan.count; ++i) {
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INKLING_FIXED_SPLITS
            unsigned count = 32 / plan.step;
            auto& state = states[i % count];
#ifdef INK_NEW_PARTIAL
            // The first update has zero prior mass and no previous values.
            const bool fresh = i < count;
#else
            constexpr bool fresh = false;
            if (i < count) {
                clear_partial(state);
            }
#endif
#else
            auto& state = *states;
            constexpr bool fresh = false;
#endif
#endif
#ifdef INK_STREAM_QK
            const bool stream = batch == 1 && full;
            if (stream && i) {
                auto address = partial.get_write_ptr() << 4;
                if (i == 1) {
                    seed_stream(address);
                }
                stream_probability(address);
                p.wait_front(vector_tiles);
                matmul_four<25, 22, 27, 4, false>(0, burst::values(full, pos, plan.page(i)));
                p.pop_front(vector_tiles);
                pv.wait_front(4);
                clock_mark(6);
                auto current = pv.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
                accumulate(state, reinterpret_cast<const float*>(current), 0, 3, false);
#endif
                pv.pop_front(4);
                clock_mark(7);
                continue;
            }
#endif
#ifdef INKLING_PIPELINED_QK
            if (!prefetched) {
                matmul_four<18, 21, 24, 4, true>(0, burst::keys(full));
            }
            if (plan.relative(i)) {
                matmul_four<18, 23, 24, 1, true>(vector_tiles);
                scores.wait_front(8);
            } else {
                scores.wait_front(4);
                ++short_reads;
            }
#else
            matmul_four<18, 21, 24, 4, true>(0, burst::keys(full));
            if (plan.relative(i)) {
                matmul_four<18, 23, 24, 1, true>(vector_tiles);
            } else {
                // The score ring always advances by eight tiles, including pages with zero bias.
                scores.reserve_back(4);
                scores.push_back(4);
            }
            scores.wait_front(8);
#endif
            clock_mark(4);
            auto score_addr = scores.get_tile_address(0);
            p.reserve_back(vector_tiles);
#if defined(TRISC_PACK) && defined(__riscv_vector)
#ifdef INKLING_PIPELINED_QK
            if (!plan.relative(i)) {
                // A local page always overlaps the learned relative extent.
                // Older global pages are complete and have no relative mask.
                probabilities(
                    state,
                    reinterpret_cast<float*>(score_addr),
                    reinterpret_cast<uint16_t*>(p.get_write_ptr() << 4),
                    0,
                    128,
                    false,
                    first_head,
                    end_head,
                    fresh);
            } else
#endif
            {
                unsigned page = plan.page(i) * 128;
                unsigned begin = page < plan.first ? plan.first - page : 0;
                unsigned end = (pos - page) < 128 ? (pos - page) + 1 : 128;
                probabilities(
                    state,
                    reinterpret_cast<float*>(score_addr),
                    reinterpret_cast<uint16_t*>(p.get_write_ptr() << 4),
                    begin,
                    end,
                    plan.relative(i),
                    first_head,
                    end_head,
                    fresh);
            }
#endif
            p.push_back(vector_tiles);
            clock_mark(5);
#ifdef INKLING_PIPELINED_QK
            scores.pop_front(plan.relative(i) ? 8 : 4);
            // Unpack and math can start QK(i+1) while pack is still
            // evaluating probabilities for i. The two score slots alternate.
#ifdef INK_REL_AHEAD
#ifndef INKLING_DUAL_KV
#error "Relative page prefetch requires independent V reads"
#endif
            // Newest pages come first, so relative pages always start
            // at the beginning of the eight-tile score ring. Issue
            // their QK here and add the bias on the next iteration.
            prefetched = i + 1 < plan.count;
#else
            prefetched = i + 1 < plan.count && !plan.relative(i + 1);
#endif
#ifdef INK_STREAM_QK
            prefetched &= !stream;
#endif
            if (prefetched) {
                matmul_four<18, 21, 24, 4, true>(0, burst::keys(full));
            }
#else
            scores.pop_front(8);
#endif
            p.wait_front(vector_tiles);
            matmul_four<25, 22, 27, 4, false>(0, burst::values(full, pos, plan.page(i)));
            p.pop_front(vector_tiles);
            pv.wait_front(4);
            clock_mark(6);
            auto pv_addr = pv.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
            accumulate(state, reinterpret_cast<const float*>(pv_addr), first_head, end_head, fresh);
#endif
            pv.pop_front(4);
            clock_mark(7);
        }
#ifdef INKLING_PIPELINED_QK
        // Restore contiguous score+bias storage before a subsequent chunk.
        if (short_reads % 2) {
            scores.reserve_back(4);
            scores.push_back(4);
            scores.wait_front(4);
            scores.pop_front(4);
        }
#endif
#ifdef INK_HEAD_CACHE
        DataflowBuffer(58).pop_front(head_cache_tiles);
#endif
        query.pop_front(query_tiles);
    }
#ifdef INKLING_DUAL_KV
    else {
        DataflowBuffer empty(22);
        empty.wait_front(16);
        empty.pop_front(16);
    }
#endif
    clock_mark(8);
    partial.push_back(partial_pages);
    meta.pop_front(9);
#ifdef INKLING_TEAM_REDUCE
    reduce_users(worker, batch, full);
#endif
}
}  // namespace ink::attn
