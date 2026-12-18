// SPDX-License-Identifier: Apache-2.0
#include "radix.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"

void kernel_main() {
    using namespace dsa;
    constexpr uint32_t batch = get_compile_time_arg_val(0), stride = get_compile_time_arg_val(1);
    const auto id = get_arg_val<uint32_t>(0) % N;
    const auto group = get_arg_val<uint32_t>(0) / N;
    const auto bx = get_arg_val<uint32_t>(1);
    const auto y = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const auto entry = index_clock();
#ifdef INDEX_TIMING
    uint32_t samples[16] = {};
    [[maybe_unused]] uint32_t previous = entry;
#endif
    Epoch epoch{};
    cb_reserve_back(RADIX, 1);
#ifdef TP_INDEX
    cb_reserve_back(TP_BUFFER, 1);
#endif
    static_assert(batch % GROUPS == 0);
    for (uint32_t t = 0; t < batch / GROUPS; ++t) {
        cb_wait_front(INFO, 1);
        invalidate_l1_cache();
        const auto info = words(get_read_ptr(INFO));
        const uint32_t count = info[0];
#ifdef OWNER_INDEX
        const auto b = info[3];
        const auto score = t == 0 && count > TOPK;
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
        const auto tiles = score ? stripe_tiles(span, id) : 0;
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, tiles);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tiles);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, tiles);
        if (tiles > 0) {
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, info[16]);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, info[17]);
        }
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
        cb_wait_front(SCORES, GROUPS);
        [[maybe_unused]] const auto qk = index_clock();
        cb_reserve_back(LOGITS, 2);
        cb_reserve_back(P, GROUPS);
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
            const auto stripe = id * GROUPS + lane;
            const auto start = 32 * stripe;
            const auto valid = length <= start ? 0 : (length >= start + 32 ? 32 : length - start);
            const auto s = get_read_ptr(SCORES) + 4096 * lane;
            // Scatter FP32 head rows. Each worker owns a contiguous interval on
            // the softmax core. Padding is overwritten before it enters the max.
            if (valid < 32) {
                auto p = words(s);
                for (uint32_t c = valid; c < 32; ++c) {
                    for (uint32_t h = 0; h < 4; ++h) {
                        p[(c / 16) * 256 + h * 16 + c % 16] = 0xf149f2ca;  // -1e30
                    }
                }
            }
            const auto logits = get_write_ptr(LOGITS) + stripe * 128;
            for (uint32_t h = 0; h < 4; ++h) {
                noc_async_write(s + h * 64, at(peer(h), logits), 64);
                noc_async_write(s + h * 64 + 1024, at(peer(h), logits + 64), 64);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(SCORES, GROUPS);
        for (uint32_t h = 0; h < 4; ++h) {
            signal(peer(h), 5);
        }
        noc_async_atomic_barrier();
        if (id < 4) {
            wait_for(5, N * (t + 1));
            cb_push_back(LOGITS, 2);
            cb_wait_front(PROBS, 2);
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
            for (uint32_t i = 0; i < N; ++i) {
                signal(peer(i), 6);
            }
            noc_async_atomic_barrier();
        }
        // The unused rows of P cannot affect the first four rows of PV.
        wait_for(6, 4 * (t + 1));
        cb_push_back(P, GROUPS);
        cb_wait_front(PV, 8 * GROUPS);
        cb_reserve_back(PARTIALS, 8);
        // One worker contributes four rows of each 32-column slice. Eight
        // workers fill a tile, ordered by worker, then head.
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
            const auto stripe = id * GROUPS + lane;
            const auto dst =
                get_write_ptr(PARTIALS) + (stripe / 8) * 2048 + (stripe % 8 / 4) * 1024 + (stripe % 4) * 128;
            for (uint32_t d = 0; d < 8; ++d) {
                const auto src = get_read_ptr(PV) + (lane * 8 + d) * 2048;
                noc_async_write(src, at(peer(d + 4), dst), 128);
                noc_async_write(src + 512, at(peer(d + 4), dst + 512), 128);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(PV, 8 * GROUPS);
        for (uint32_t d = 0; d < 8; ++d) {
            signal(peer(d + 4), 7);
        }
        noc_async_atomic_barrier();
        if (4 <= id && id < 12) {
            wait_for(7, N * (t + 1));
            cb_push_back(PARTIALS, 8);
            cb_wait_front(OUT, 1);
            for (uint32_t h = 0; h < 4; ++h) {
                const auto src = get_read_ptr(OUT) + h * 32;
                const auto flat = y + b * stride + h * 512 + (id - 4) * 64;
                noc_async_write(src, at(bx, flat), 32);
                noc_async_write(src + 512, at(bx, flat + 32), 32);
            }
            noc_async_write_barrier();
            cb_pop_front(OUT, 1);
            if (t + 1 == batch / GROUPS) {
                signal(bx, 4);
            } else {
                signal(peer(0), 3);
            }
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
        } else if (!t) {
            samples[0] = start - entry;
            samples[1] = ready - start;
            samples[2] = ranked - ready;
            samples[3] = qk - ranked;
            samples[4] = stop - qk;
            samples[5] = stop - entry;
        } else {
            const auto off = 6 + 3 * (t - 1);
            samples[off] = start - previous;
            samples[off + 1] = qk - start;
            samples[off + 2] = stop - qk;
        }
        previous = stop;
        samples[15] = stop - entry;
        if (t + 1 == batch / GROUPS) {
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
