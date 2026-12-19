// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../index_cache.hpp"
#include "io.hpp"
#include "refine_math.hpp"
#include "rank_window.hpp"
#ifdef NEMO_TEAM_REFINE
#include "refine_team.hpp"
#endif

namespace pf::refine {
inline uint32_t score(uint32_t q, uint32_t k, uint32_t weights, uint32_t backup) {
    int64_t mixed = 0;
    for (uint32_t h = 0; h < 4; ++h) {
#ifdef FAST_REFINE
        const auto a = words(q + 256 * PITCH * h);
        const auto b = words(k);
        int64_t dot = 0;
        for (uint32_t j = 0; j < 64; ++j) {
            const uint32_t xs = a[j], ys = b[channel<8>(j)];
#pragma GCC unroll 2
            for (uint32_t lane = 0; lane < 2; ++lane) {
                const uint32_t x = xs >> (16 * lane), y = ys >> (16 * lane);
                const int shift = int((x >> 7) & 255) + int((y >> 7) & 255) - 242;
                const uint32_t prod = ((x & 127) | 128) * ((y & 127) | 128);
                const auto sign = ((x ^ y) >> 15) & 1;
                if (uint32_t(shift) <= 15) {
                    // 255^2 << 15 fits a signed word. Use unsigned shifts
                    // for negative products, then widen the signed result.
                    const uint32_t signed_prod = (prod ^ (0u - sign)) + sign;
                    dot += static_cast<int32_t>(signed_prod << shift);
                } else if (shift > 24) {
                    return backup;
                } else if (shift > -16) {
                    const int64_t mag = shift < 0 ? prod >> -shift : int64_t(prod) << shift;
                    dot += sign ? -mag : mag;
                }
            }
        }
#else
        const auto a = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(q + 256 * PITCH * h);
        const auto b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(k);
        int64_t dot = 0;
        for (uint32_t j = 0; j < 128; ++j) {
            const uint32_t x = a[j], y = b[channel<16>(j)];
            // BF16 = mantissa * 2^(biased_exponent - 127 - 7).
            // Accumulate exact mantissa products before discarding bits
            // below 2^-26. The bounds prevent signed overflow at every step.
            const int shift = int((x >> 7) & 255) + int((y >> 7) & 255) - 242;
            if (shift > 24) {
                return backup;
            }
            if (shift <= -16) {
                continue;
            }
            const uint32_t prod = ((x & 127) | 128) * ((y & 127) | 128);
            const int64_t mag = shift < 0 ? prod >> -shift : int64_t(prod) << shift;
            dot += (x ^ y) & 0x8000 ? -mag : mag;
        }
#endif
        if (dot > 0) {
            const uint32_t w = words(weights + 4 * mix_offset(PITCH * h))[0] & 65535;
            const int shift = int((w >> 7) & 255) - 134;
            if (shift > 1) {
                return backup;
            }
            if (shift <= -55) {
                continue;
            }
            const int64_t raw = dot * ((w & 127) | 128);
            const int64_t mag = shift < 0 ? raw >> -shift : raw << shift;
            mixed += w & 0x8000 ? -mag : mag;
        }
    }
    return ordered_key(mixed);
}

#ifdef LOCAL_REFINE
// The original shortlist order is immaterial because the next pass
// sorts positions chronologically. Break score ties in source order.
inline bool repair(
    volatile tt_l1_ptr uint32_t* keys,
    volatile tt_l1_ptr uint32_t* picked,
    volatile tt_l1_ptr uint32_t* near,
    uint32_t n,
    uint32_t kept,
    uint32_t threshold,
    uint32_t gap) {
    const uint32_t take = TOP - kept;
    if (take > n) {
        return false;
    }
    for (uint32_t i = 1; i < n; ++i) {
        const auto index = near[i], key = keys[index];
        auto j = i;
        while (j && keys[near[j - 1]] < key) {
            near[j] = near[j - 1];
            --j;
        }
        near[j] = index;
    }
    // A rescored entry can cross the interval in either direction.
    // Rebuild the full histogram whenever that could change membership
    // outside the interval. All other keys are unchanged.
    if (take) {
        const auto low = keys[near[take - 1]];
        if (low < threshold && threshold - low > gap) {
            return false;
        }
    }
    if (take < n) {
        const auto high = keys[near[take]];
        if (high > threshold && high - threshold > gap) {
            return false;
        }
    }
    for (uint32_t i = 0; i < take; ++i) {
        picked[kept + i] = near[i];
    }
    return true;
}
#endif
#ifdef NEMO_TEAM_REFINE
// BRISC clears the three doorbells before MERGE_READY. NCRISC seals its
// descriptor and waits for both halves. The three compute threads have
// already published all score tiles and can do scalar work before QK.
template <uint32_t Half>
inline void cooperate(uint32_t scratch, uint32_t n, uint32_t scores, uint32_t q, uint32_t w, uint32_t batch) {
    using namespace team;
    const auto base = scratch - Half * ROW;
    auto gate = ptr(base + GATES);
    describe(scratch, n, scores, q, w, batch);
    asm volatile("fence" ::: "memory");
    if constexpr (Half) {
        noc_semaphore_set(gate, 1);
        noc_semaphore_wait(gate + 1, 1);
        invalidate_l1_cache();
        run(base, 1);
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(gate, 2);
        noc_semaphore_wait(gate + 2, 1);
    } else {
        noc_semaphore_wait(gate, 1);
        invalidate_l1_cache();
        noc_semaphore_set(gate + 1, 1);
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, base);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, base);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, base);
        run(base, 0);
        asm volatile("fence" ::: "memory");
        (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        (void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
        (void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
        noc_semaphore_wait(gate, 2);
        noc_semaphore_set(gate + 2, 1);
    }
    invalidate_l1_cache();
}
#endif
// Sparse decode consumes all selected IDs. Here a prefill worker sees
// several shard lists. Revisit close competitors before publishing the
// final IDs. Stop shrinking an overfull window on an exact tie.
template <uint32_t Half>
inline bool cutoff(
    uint32_t row,
    uint32_t scores,
    uint32_t ids,
    uint32_t n,
    uint32_t picked,
    [[maybe_unused]] bool parallel = false,
    Window window = {}) {
    constexpr uint32_t block = get_compile_time_arg_val(5);
    const auto keys = words(scores);
    auto threshold = window.threshold;
    for (uint32_t i = 0; !window.count && i < TOP; ++i) {
        const auto v = keys[words(picked)[i]];
        threshold = threshold < v ? threshold : v;
    }
    auto close = [&](uint32_t i, uint32_t gap) {
        const auto x = keys[i];
        return (x < threshold ? threshold - x : x - threshold) <= gap;
    };
    uint32_t gap = 8192;
#ifdef LOCAL_REFINE
    auto near = words(get_read_ptr(Q_RM) + (row % 2) * 8192 + 3072);
#endif
    uint32_t close_count = window.count;
    while (!window.count) {
        close_count = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (close(i, gap)) {
                if (++close_count > 96) {
                    break;
                }
#ifdef LOCAL_REFINE
                near[close_count - 1] = i;
#endif
            }
        }
        if (close_count <= 96) {
            break;
        }
        gap >>= 1;
        if (!gap) {
#ifdef LOCAL_REFINE
#ifdef NEMO_TEAM_REFINE
            if (parallel) {
                // A large exact tie must still meet its sibling at the gate.
                cooperate<Half>(get_read_ptr(Q_RM) + Half * team::ROW, 0, scores, 0, 0, 0);
            }
#endif
            return true;  // No scores changed.
#else
            return false;
#endif
        }
    }
#ifdef LOCAL_REFINE
    auto list = words(picked);
    uint32_t kept = window.kept;
    for (uint32_t i = 0; !window.count && i < TOP; ++i) {
        const auto index = list[i];
        if (!close(index, gap)) {
            list[kept++] = index;
        }
    }
#endif
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(5), 256);
    const auto pt = words(get_read_ptr(TEMP) + 8192);
    const auto q = get_read_ptr(IQ_RM) + 256 * row;
    const auto w = get_read_ptr(WEIGHTS) + 32 * row;
    // The reader cannot start assembling Q until IDS is published.
#ifdef FOUR_HEAD_REFINE
    // One private 8 KiB half per mover, including a 4 KiB batch.
    const auto scratch = get_read_ptr(Q_RM) + (row % 2) * 8192;
    prepare(q, scratch);
#ifndef LOCAL_REFINE
    auto near = words(scratch + 3072);
    close_count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (close(i, gap)) {
            near[close_count++] = i;
        }
    }
#endif
#ifdef TILED_SCAN
    constexpr uint32_t packet = 8;
#else
    constexpr uint32_t packet = 16;
#endif
#ifdef NEMO_TEAM_REFINE
    // After provisional ranking the last 32 KiB of this half's CUTOFF
    // buffer can hold all 96 keys. A fallback rank rebuilds its histogram.
    const auto full_batch = scores + 2 * SHARDS * TOP * 4;
#endif
    for (uint32_t base = 0; base < close_count; base += packet) {
        const auto size = close_count - base < packet ? close_count - base : packet;
#ifdef NEMO_TEAM_REFINE
        const auto batch = parallel ? full_batch + 256 * base : scratch + 4096;
#else
        const auto batch = scratch + 4096;
#endif
        for (uint32_t j = 0; j < size; ++j) {
            const auto token = words(ids)[near[base + j]];
            const auto slot = pt[token / block] * block + token % block;
#ifdef TILED_SCAN
            index_cache::read_key(ik, slot, batch + j * 512);
#else
            noc_async_read(ik.get_noc_addr(slot), batch + j * 256, 256);
#endif
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
#ifdef NEMO_TEAM_REFINE
        if (parallel) {
            continue;
        }
#endif
        for (uint32_t j = 0; j < size; ++j) {
            const auto i = near[base + j];
#ifdef TILED_SCAN
            // A whole number of 32-token pages preserves the parity of
            // each token after translation to a physical slot.
            const auto key = batch + j * 512 + (words(ids)[i] & 1u) * 32;
#else
            const auto key = batch + j * 256;
#endif
            keys[i] = four_scores(q, key, w, keys[i], scratch);
        }
    }
#ifdef NEMO_TEAM_REFINE
    if (parallel) {
        cooperate<Half>(scratch, close_count, scores, q, w, full_batch);
    }
#endif
#else
    const auto scratch = get_read_ptr(Q_RM) + (row % 2) * 512;
#ifdef LOCAL_REFINE
    for (uint32_t j = 0; j < close_count; ++j) {
        const auto i = near[j];
#else
    for (uint32_t i = 0; i < n; ++i) {
        if (!close(i, gap)) {
            continue;
        }
#endif
        const auto token = words(ids)[i];
        const auto slot = pt[token / block] * block + token % block;
#ifdef TILED_INDEX_CACHE
        const auto key = index_cache::read_key(ik, slot, scratch);
#else
        const auto key = scratch;
        noc_async_read(ik.get_noc_addr(slot), key, 256);
#endif
        noc_async_read_barrier();
        invalidate_l1_cache();
        keys[i] = score(q, key, w, keys[i]);
    }
#endif
#ifdef LOCAL_REFINE
    return repair(keys, list, near, close_count, kept, threshold, gap);
#else
    return false;
#endif
}
}  // namespace pf::refine
