// SPDX-License-Identifier: Apache-2.0
#include "radix.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"

#ifdef NEMO_BATCH_DUPLEX
#include "duplex.hpp"
#endif

#ifdef NEMO_INDEX_LEAD
namespace dsa {
// Query fanout uses the opposite NoC from the local key reads. The tagged
// histogram needs 8 and 9 for setup, then 12-14 for prefix and delivery.
// Semaphore 10 is free. IQ_RM and INFO have a single use at B1.
inline void index_query(uint32_t id, uint32_t bx, uint32_t info) {
    static_assert(N == 64 && QUERY_GROUP == 8 && get_compile_time_arg_val(0) == 1);
    static_assert(COUNT_MASK == (1u << 18) - 1);
    cb_reserve_back(IQ_RM, 4);
    const auto iq = get_write_ptr(IQ_RM);
    zero(iq, 8192);
    noc_async_read_barrier();

    constexpr uint32_t ready = 10;
    const auto leader = id / QUERY_GROUP * QUERY_GROUP;
    if (!id) {
        // Six IQ stripes and the normalized IK (including head weights).
        // The W1 join can only contribute one, so 28 requires all seven.
        wait_for(3, 28);
        for (uint32_t i = QUERY_GROUP; i < N; i += QUERY_GROUP) {
            signal(peer(i), ready);
        }
        noc_async_atomic_barrier();
    } else {
        wait_for(ready, 1);
    }
    const auto source = id == leader ? bx : peer(leader);
    noc_async_read(at(source, id == leader ? words(info)[5] : info + 64), info + 64, 32);
    for (uint32_t h = 0; h < 4; ++h) {
        const auto src = id == leader ? words(info)[4] + h * 256 : iq + h * 1024;
        noc_async_read(at(source, src), iq + h * 1024, 256);
    }
    noc_async_read_barrier();
    if (id == leader) {
        for (uint32_t j = 1; j < QUERY_GROUP; ++j) {
            signal(peer(id + j), ready);
        }
        noc_async_atomic_barrier();
    }
    cb_push_back(IQ_RM, 4);
    invalidate_l1_cache();
}
}  // namespace dsa
#endif

void kernel_main() {
    using namespace dsa;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    [[maybe_unused]] constexpr uint32_t stride = get_compile_time_arg_val(1);
    const auto id = get_arg_val<uint32_t>(0) % N;
    [[maybe_unused]] const auto group = get_arg_val<uint32_t>(0) / N;
    [[maybe_unused]] const auto bx = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const auto y = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const auto entry = index_clock();
#ifdef INDEX_TIMING
    uint32_t samples[16] = {};
    [[maybe_unused]] uint32_t previous = entry;
#endif
    Epoch epoch{};
    cb_reserve_back(RADIX, 1);
#ifdef PHASE_TAGS
#ifdef NEMO_BATCH_TAGS
    static_assert(batch == 16 && HEADS == 16 && GROUPS == 4);
    // Initial row and column handshakes already contribute SIDE
    // increments to semaphores 8 and 9. The count barrier and the
    // selected-ID barrier must each wait for N *additional* senders.
    epoch.row = SIDE;
    epoch.column = SIDE;
#else
    static_assert(batch == 1);
#endif
    initialize_histograms(id, get_write_ptr(RADIX));
#endif
#ifdef TP_INDEX
    cb_reserve_back(TP_BUFFER, 1);
#endif
#ifdef DIGIT_LOOKUP
#ifdef NEMO_BATCH_DIGITS
    static_assert(batch == 16 && HEADS == 16 && GROUPS == 4 && rounds(batch) == 1);
#else
    static_assert(batch == 1 && GROUPS == 1);
#endif
    prepare_digits(get_write_ptr(RADIX));
#endif
    static_assert(batch % GROUPS == 0);
    for (uint32_t t = 0; t < rounds(batch); ++t) {
        cb_wait_front(INFO, 1);
        invalidate_l1_cache();
        const auto info = words(get_read_ptr(INFO));
        const uint32_t count = info[0];
#ifdef OWNER_INDEX
        const auto b = info[3];
        const auto score = (HEADS == 16 || t == 0) && count > TOPK;
#else
        const auto b = t * GROUPS + group;
        const auto score = count > TOPK;
#endif
        uint32_t origin = 0;
        uint32_t span = count;
#ifdef TP_INDEX
        origin = info[1];
        span = info[2];
        const auto sender = get_arg_val<uint32_t>(68);
        if (count < TP_MINIMUM && id == 0) {
            // A single notification closes the idle link at short positions.
            noc_semaphore_inc(at(sender, get_semaphore(TP_READY)), N + 1);
            noc_async_atomic_barrier();
        }
#endif
#ifdef NEMO_INDEX_LEAD
        if (score) {
            index_query(id, bx, get_read_ptr(INFO));
        }
#endif
        const auto tiles = score ? stripe_tiles(span, id) : 0;
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, tiles);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tiles);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, tiles);
        if (tiles > 0) {
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, info[16]);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, info[17]);
        }
#ifdef NEMO_LOG_KEY_VC
        const uint32_t key_channels = info[7];
#endif
        cb_pop_front(INFO, 1);
        const auto start = index_clock();
        [[maybe_unused]] auto ready = start, local = start, arrived = start;
        if (score) {
            ready = topk(id, span, epoch, b, origin, span != count);
            arrived = local = index_clock();
#ifdef TP_INDEX
            if (span != count) {
                signal(sender, TP_READY);
                noc_async_atomic_barrier();
                wait_for(TP_ARRIVED, 1);
                invalidate_l1_cache();
                arrived = index_clock();
                merge_ranks(id, epoch);
            }
#endif
        }
        [[maybe_unused]] const auto ranked = index_clock();
        // One dummy zero row makes the inactive case a finite softmax.
        const auto length = count ? count : 1;
#if NEMO_KV_PIPELINE & 4
        cb_wait_front(SCORES, 1);
        [[maybe_unused]] auto qk = index_clock();
#else
        cb_wait_front(SCORES, GROUPS);
        [[maybe_unused]] const auto qk = index_clock();
#endif
#if defined(DSA_OWNER_HEADS) && defined(INDEX_TIMING)
        uint32_t sent = qk, prob = qk, combined = qk;
#endif
        cb_reserve_back(LOGITS, 2);
        cb_reserve_back(P, GROUPS);
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
            const auto stripe = id * GROUPS + lane;
            const auto start = 32 * stripe;
            const auto valid = length <= start ? 0 : (length >= start + 32 ? 32 : length - start);
#if NEMO_KV_PIPELINE & 4
            // Keep the source CB pinned through the final write barrier.
            if (lane) {
                cb_wait_front(SCORES, lane + 1);
                if (lane + 1 == GROUPS) {
                    qk = index_clock();
                }
            }
#endif
            const auto s = get_read_ptr(SCORES) + 4096 * lane;
            // Scatter FP32 head rows. Each worker owns a contiguous interval on
            // the softmax core. Padding is overwritten before it enters the max.
            if (valid < 32) {
                auto p = words(s);
                for (uint32_t c = valid; c < 32; ++c) {
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        p[(c / 16) * 256 + h * 16 + c % 16] = 0xf149f2ca;  // -1e30
                    }
                }
            }
            const auto logits = get_write_ptr(LOGITS) + stripe * 128;
            for (uint32_t h = 0; h < HEADS; ++h) {
                noc_async_write(s + h * 64, at(peer(h), logits), 64);
                noc_async_write(s + h * 64 + 1024, at(peer(h), logits + 64), 64);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(SCORES, GROUPS);
        for (uint32_t h = 0; h < HEADS; ++h) {
            signal(peer(h), 5);
        }
        noc_async_atomic_barrier();
        if (id < HEADS) {
            wait_for(5, N * (t + 1));
#if defined(DSA_OWNER_HEADS) && defined(INDEX_TIMING)
            sent = index_clock();
#endif
            cb_push_back(LOGITS, 2);
            cb_wait_front(PROBS, 2);
#if defined(DSA_OWNER_HEADS) && defined(INDEX_TIMING)
            prob = index_clock();
#endif
#ifdef NEMO_BATCH_DUPLEX
            advance_duplex(3);
            scatter_heads<false, 0>(id);
            wait_for(4, 4);
            cb_pop_front(PROBS, 2);
#else
#if !(NEMO_PROBABILITY & 1)
            const auto probs = get_read_ptr(PROBS);
            const auto dst = get_write_ptr(P) + id * 32;
            for (uint32_t i = 0; i < N * GROUPS; ++i) {
                const auto target = peer(i / GROUPS);
                const auto packet = dst + (i % GROUPS) * 2048;
                noc_async_write(probs + i * 64, at(target, packet), 32);
                noc_async_write(probs + i * 64 + 32, at(target, packet + 512), 32);
            }
            noc_async_write_barrier();
            cb_pop_front(PROBS, 2);
#endif
#if NEMO_PROBABILITY & 2
            for (uint32_t i = 0; i < N; i += 8) {
#else
            for (uint32_t i = 0; i < N; ++i) {
#endif
                signal(peer(i), 6);
            }
            noc_async_atomic_barrier();
#endif
        }
        // The unused rows of P cannot affect the active head rows of PV.
#ifdef NEMO_PROBABILITY
        static_assert(batch == 1 && N == 64 && GROUPS == 1 && HEADS == 4);
#endif
#if NEMO_PROBABILITY & 2
        if (id % 8 == 0) {
            wait_for(6, HEADS);
            for (uint32_t j = 1; j < 8; ++j) {
                signal(peer(id + j), 6);
            }
            noc_async_atomic_barrier();
        } else {
            wait_for(6, 1);
        }
#else
        wait_for(6, HEADS * (t + 1));
#endif
#if NEMO_PROBABILITY & 1
        // Only one row. Every head holds its two PROBS tiles at the
        // common CB base until all consumers have finished both reads.
        const auto remote = get_read_ptr(PROBS) + id * 64;
        for (uint32_t h = 0; h < HEADS; ++h) {
            const auto src = at(peer(h), remote);
            const auto dst = get_write_ptr(P) + h * 32;
            noc_async_read_one_packet(src, dst, 32);
            noc_async_read_one_packet(src + 32, dst + 512, 32);
        }
        noc_async_read_barrier();
        // Counter 7 on cores 0..3 is disjoint from PV reduction (4..11).
        static_assert(!combines(0) && !combines(HEADS - 1) && combines(4));
        for (uint32_t h = 0; h < HEADS; ++h) {
            signal(peer(h), 7);
        }
        noc_async_atomic_barrier();
#endif
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
        const auto recv = index_clock();
#endif
        cb_push_back(P, GROUPS);
        cb_wait_front(PV, 8 * GROUPS);
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
        const auto weighted = index_clock();
#endif
        cb_reserve_back(PARTIALS, 8 * COMBINATIONS);
#ifdef NEMO_BATCH_DUPLEX
        advance_duplex(5);
        scatter_heads<true, 0>(id);
        wait_for(4, 6);
        cb_pop_front(PV, 8 * GROUPS);
#else
        // Group each quartet of heads exactly as in the B1 PV reduction.
        // Eight stripes fill a tile, ordered by stripe and then by head.
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
            const auto stripe = id * GROUPS + lane;
            const auto dst =
                get_write_ptr(PARTIALS) + (stripe / 8) * 2048 + (stripe % 8 / 4) * 1024 + (stripe % 4) * 128;
            for (uint32_t d = 0; d < 8; ++d) {
                const auto src = get_read_ptr(PV) + (lane * 8 + d) * 2048;
                for (uint32_t quartet = 0; quartet < HEADS / 4; ++quartet) {
#ifdef DSA_OWNER_HEADS
                    const auto target = peer(d + 8 * (quartet / 2));
                    const auto out = dst + 16384 * (quartet % 2);
#else
                    const auto target = peer(d + 4);
                    const auto out = dst;
#endif
                    noc_async_write(src + 128 * quartet, at(target, out), 128);
                    noc_async_write(src + 128 * quartet + 512, at(target, out + 512), 128);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(PV, 8 * GROUPS);
#if NEMO_PROBABILITY & 1
        if (id < HEADS) {
            wait_for(7, N);
            cb_pop_front(PROBS, 2);
        }
#endif
        constexpr uint32_t first = HEADS == 16 ? 0 : 4, end = HEADS == 16 ? 16 : 12;
        for (uint32_t d = first; d < end; ++d) {
            signal(peer(d), 7);
        }
        noc_async_atomic_barrier();
#endif
        if (combines(id)) {
            wait_for(7, N * (t + 1));
#if defined(DSA_OWNER_HEADS) && defined(INDEX_TIMING)
            combined = index_clock();
#endif
            cb_push_back(PARTIALS, 8 * COMBINATIONS);
            cb_wait_front(OUT, COMBINATIONS);
#ifdef DSA_OWNER_HEADS
            // Every worker returns two four-head slices. Group leader's
            // first 8 KiB is the still-live Q inbox, second 8 KiB the result.
            for (uint32_t r = 0; r < 2; ++r) {
                const auto out = get_write_ptr(TP_BUFFER) + 8192 + 2048 * ((id / 8) * 2 + r);
                for (uint32_t h = 0; h < 4; ++h) {
                    const auto src = get_read_ptr(OUT) + r * 2048 + h * 32;
                    const auto flat = out + h * 512 + (id % 8) * 64;
                    noc_async_write(src, at(peer(t), flat), 32);
                    noc_async_write(src + 512, at(peer(t), flat + 32), 32);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(OUT, 2);
            signal(get_arg_val<uint32_t>(68), TP_READY);
            if (t + 1 < rounds(batch)) {
                signal(peer(0), 3);
            }
#else
            for (uint32_t h = 0; h < 4; ++h) {
                const auto src = get_read_ptr(OUT) + h * 32;
                const auto flat = y + b * stride + h * 512 + (id - 4) * 64;
                noc_async_write(src, at(bx, flat), 32);
                noc_async_write(src + 512, at(bx, flat + 32), 32);
            }
            noc_async_write_barrier();
            cb_pop_front(OUT, 1);
            if (t + 1 == rounds(batch)) {
                signal(bx, 4);
            } else {
                signal(peer(0), 3);
            }
#endif
            noc_async_atomic_barrier();
        }
#ifdef INDEX_TIMING
        const auto stop = index_clock();
        if constexpr (batch == 1) {
            samples[0] = start - entry;
            samples[1] = ready - start;
            samples[2] = local - ready;
            samples[3] = arrived - local;
            samples[4] = ranked - arrived;
            samples[5] = stop - ranked;
            samples[6] = stop - entry;
#ifdef ROW_PREFIX
            samples[7] = epoch.hist_time;
            samples[8] = epoch.refine_time;
            samples[9] = epoch.distribute_time;
            samples[10] = qk - ranked;
            samples[11] = recv - qk;
            samples[12] = weighted - recv;
            samples[13] = stop - weighted;
            samples[14] = epoch.score_wait;
#endif
        } else if (!t) {
            samples[0] = start - entry;
            samples[1] = ready - start;
            samples[2] = ranked - ready;
            samples[3] = qk - ranked;
            samples[4] = stop - qk;
            samples[5] = stop - entry;
#ifdef DSA_OWNER_HEADS
            samples[6] = epoch.hist_time;
            samples[7] = epoch.refine_time;
            samples[8] = epoch.distribute_time;
            samples[9] = sent - qk;
            samples[10] = prob - sent;
            samples[11] = recv - prob;
            samples[12] = weighted - recv;
            samples[13] = combined - weighted;
            samples[14] = stop - combined;
#endif
        } else {
            const auto off = 6 + 3 * (t - 1);
            samples[off] = start - previous;
            samples[off + 1] = qk - start;
            samples[off + 2] = stop - qk;
        }
        previous = stop;
#ifdef NEMO_LOG_KEY_VC
        // B1 already reports the full elapsed interval in column 6.
        static_assert(batch == 1);
        samples[15] = key_channels;
#else
        samples[15] = stop - entry;
#endif
        if (t + 1 == rounds(batch)) {
            const auto address = get_write_ptr(RADIX);
            auto marks = words(address);
            for (uint32_t j = 0; j < 16; ++j) {
                marks[j] = samples[j];
            }
            const auto timing = TensorAccessor(TensorAccessorArgs<3>(), get_arg_val<uint32_t>(69), 64);
            noc_async_write(address, timing.get_noc_addr(get_arg_val<uint32_t>(0)), 64);
            noc_async_write_barrier();
        }
#endif
    }
}
