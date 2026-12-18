// SPDX-License-Identifier: Apache-2.0
#include "radix.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"

void kernel_main() {
    using namespace dsa;
    constexpr uint32_t batch = get_compile_time_arg_val(0), stride = get_compile_time_arg_val(1);
    const auto id = get_arg_val<uint32_t>(0);
    const auto bx = get_arg_val<uint32_t>(1);
    const auto y = get_arg_val<uint32_t>(2);
    Epoch epoch{};
    cb_reserve_back(RADIX, 1);
    for (uint32_t b = 0; b < batch; ++b) {
        cb_wait_front(INFO, 1);
        invalidate_l1_cache();
        const auto info = words(get_read_ptr(INFO));
        const uint32_t count = info[0];
        const auto tiles = count > TOPK ? stripe_tiles(count, id) : 0;
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, tiles);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tiles);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, tiles);
        if (tiles > 0) {
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, info[16]);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, info[17]);
        }
        cb_pop_front(INFO, 1);
        if (count > TOPK) {
            topk(id, count, epoch, b);
        }
        // One dummy zero row makes the inactive case a finite softmax.
        const auto length = count ? count : 1;
        const auto start = 32 * id;
        const auto valid = length <= start ? 0 : (length >= start + 32 ? 32 : length - start);
        cb_wait_front(SCORES, 1);
        const auto s = get_read_ptr(SCORES);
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
        cb_reserve_back(LOGITS, 2);
        cb_reserve_back(P, 1);
        const auto logits = get_write_ptr(LOGITS) + id * 128;
        for (uint32_t h = 0; h < 4; ++h) {
            noc_async_write(s + h * 64, at(peer(h), logits), 64);
            noc_async_write(s + h * 64 + 1024, at(peer(h), logits + 64), 64);
        }
        noc_async_write_barrier();
        cb_pop_front(SCORES, 1);
        for (uint32_t h = 0; h < 4; ++h) {
            signal(peer(h), 5);
        }
        noc_async_atomic_barrier();
        if (id < 4) {
            wait_for(5, N * (b + 1));
            cb_push_back(LOGITS, 2);
            cb_wait_front(PROBS, 2);
            const auto probs = get_read_ptr(PROBS);
            const auto dst = get_write_ptr(P) + id * 32;
            for (uint32_t i = 0; i < N; ++i) {
                noc_async_write(probs + i * 64, at(peer(i), dst), 32);
                noc_async_write(probs + i * 64 + 32, at(peer(i), dst + 512), 32);
            }
            noc_async_write_barrier();
            cb_pop_front(PROBS, 2);
            for (uint32_t i = 0; i < N; ++i) {
                signal(peer(i), 6);
            }
            noc_async_atomic_barrier();
        }
        // The unused rows of P cannot affect the first four rows of PV.
        wait_for(6, 4 * (b + 1));
        cb_push_back(P, 1);
        cb_wait_front(PV, 8);
        cb_reserve_back(PARTIALS, 8);
        // One worker contributes four rows of each 32-column slice. Eight
        // workers fill a tile, ordered by worker, then head.
        const auto dst = get_write_ptr(PARTIALS) + (id / 8) * 2048 + (id % 8 / 4) * 1024 + (id % 4) * 128;
        for (uint32_t d = 0; d < 8; ++d) {
            const auto src = get_read_ptr(PV) + d * 2048;
            noc_async_write(src, at(peer(d + 4), dst), 128);
            noc_async_write(src + 512, at(peer(d + 4), dst + 512), 128);
        }
        noc_async_write_barrier();
        cb_pop_front(PV, 8);
        for (uint32_t d = 0; d < 8; ++d) {
            signal(peer(d + 4), 7);
        }
        noc_async_atomic_barrier();
        if (4 <= id && id < 12) {
            wait_for(7, N * (b + 1));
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
            if (b + 1 == batch) {
                signal(bx, 4);
            } else {
                signal(peer(0), 3);
            }
            noc_async_atomic_barrier();
        }
    }
}
