// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "multi.hpp"
#ifdef NEMO_SHARED_BUS
#include "multi_pull.hpp"
#endif
#ifdef NEMO_EARLY_TP
#include "../batch/early_tp.hpp"
#endif
constexpr uint32_t row_arg = 8;
constexpr uint32_t peer_arg = 8 + batch;
uint64_t addr(uint32_t xy, uint32_t address) { return get_noc_addr(xy >> 16, xy & 65535, address); }
uint64_t row(uint32_t u, uint32_t offset) { return addr(get_arg_val<uint32_t>(row_arg + u), offset); }
#ifdef NEMO_DISTRIBUTE_ACTS
// For each term the row permutation is bijective, so a fast producer
// cannot overwrite another user's activation, even across both halves.
constexpr uint32_t owner(uint32_t u, uint32_t e) {
    static_assert(batch == 16 && routers == 1 && NEMO_MOE_PIPELINE);
    return (u + 3 * e) % batch;
}
#endif
void wait(uint32_t id, uint32_t n) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)), n);
}
void signal(uint32_t xy, uint32_t sem) { noc_semaphore_inc(addr(xy, get_semaphore(sem)), 1); }
template <uint32_t cb, uint32_t kt>
void gather(uint32_t src) {
    constexpr uint32_t bytes = routed && cb == 2 ? latent_bytes : 64;
    cb_reserve_back(cb, kt * batch);
    for (uint32_t u = 0; u < batch; ++u) {
        noc_async_read(row(u, src), get_write_ptr(cb) + kt * bytes * u, kt * bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb, kt * batch);
}
template <uint32_t cb, uint32_t size = 64>
void scatter(uint32_t dst) {
    cb_wait_front(cb, batch);
    for (uint32_t u = 0; u < batch; ++u) {
        noc_async_write(get_read_ptr(cb) + u * size, row(u, dst), size);
    }
    noc_async_write_barrier();
    cb_pop_front(cb, batch);
}

#if NEMO_MOE_STRIPE
// Each core gathers its share of the shortcut columns and
// transposes the 16-element faces into a contiguous M-row block.
void stripe_inputs(uint32_t src, uint32_t slot) {
    constexpr uint32_t peers = role == gate ? 16 : 24;
    constexpr uint32_t part = reader_tiles * 64 / peers, first = peer_arg + routers;
#ifdef NEMO_ROUTE_INPUT
    static_assert(batch == 16 && groups == 2 && activation_offset == 0);
    constexpr bool separate = NEMO_ROUTE_INPUT & 2;
    constexpr uint32_t stripe = part * m, span = reader_tiles * m * 64;
    constexpr uint32_t passes = separate ? groups : 1;
    const uint32_t dst = get_write_ptr(0);
    cb_reserve_back(0, groups * reader_tiles);
    for (uint32_t pass = 0; pass < passes; ++pass) {
#if NEMO_ROUTE_STAGE == 2
        static_assert(passes == 2);
        for (uint32_t j = 0; j < peers; ++j) {
            uint32_t i = (j + slot) % peers;
            auto from = addr(get_arg_val<uint32_t>(first + i), NEMO_STAGE_ADDR + pass * stripe);
            noc_async_read(from, dst + pass * span + i * stripe, stripe);
        }
        noc_async_read_barrier();
#else
        const uint32_t start = pass * m;
        const uint32_t stop = start + batch / passes;
        [[maybe_unused]] const uint32_t base = get_write_ptr(10);
        for (uint32_t u = start; u < stop; ++u) {
#if NEMO_ROUTE_INPUT & 1
            noc_async_read_one_packet_set_state(row(u, src), 32);
            const auto to = dst + u / m * span + stripe * slot + u % m * 32;
#pragma GCC unroll 4
            for (uint32_t off = 0; off < part; off += 32) {
                noc_async_read_one_packet_with_state(src + part * slot + off, to + off * m);
            }
#else
            noc_async_read(row(u, src + part * slot), base + part * u, part);
#endif
        }
        noc_async_read_barrier();
#if !(NEMO_ROUTE_INPUT & 1)
        for (uint32_t u = start; u < stop; ++u) {
            const auto to = dst + u / m * span + stripe * slot + u % m * 32;
            for (uint32_t off = 0; off < part; off += 32) {
                noc_async_write_one_packet(base + part * u + off, get_noc_addr(to + off * m), 32);
            }
        }
        noc_async_write_barrier();
#endif
        for (uint32_t g = start / m; g < stop / m; ++g) {
            const uint32_t p = dst + g * span + stripe * slot;
            for (uint32_t j = 1; j < peers; ++j) {
                const uint32_t i = (j + slot) % peers;
                noc_async_write(p, addr(get_arg_val<uint32_t>(first + i), p), stripe);
            }
        }
        noc_async_write_barrier();
        // Semaphores 2 and 6 on these projection workers are independent.
        // A late producer of group zero cannot be bypassed by an early
        // producer of group one. Router semaphores are on other workers.
        const uint32_t sem = pass ? 6 : 2;
        for (uint32_t i = 0; i < peers; ++i) {
            signal(get_arg_val<uint32_t>(first + i), sem);
        }
        noc_async_atomic_barrier();
        wait(sem, peers);
#endif
        cb_push_back(0, groups * reader_tiles / passes);
    }
#else
    const uint32_t base = get_write_ptr(10);
    cb_reserve_back(0, activation_offset + groups * reader_tiles);
    for (uint32_t u = 0; u < batch; ++u) {
        noc_async_read(row(u, src + part * slot), base + part * u, part);
    }
    noc_async_read_barrier();
    for (uint32_t u = 0; u < batch; ++u) {
        const uint32_t dst = get_write_ptr(0) + activation_offset * 64 * m +
                             (u / m * reader_tiles * 64 + part * slot) * m + (u % m) * 32;
        for (uint32_t off = 0; off < part; off += 32) {
            noc_async_write_one_packet(base + part * u + off, get_noc_addr(dst + off * m), 32);
        }
    }
    noc_async_write_barrier();
    for (uint32_t g = 0; g < groups; ++g) {
        uint32_t p = get_write_ptr(0) + activation_offset * 64 * m + (g * reader_tiles * 64 + part * slot) * m;
        for (uint32_t j = 1; j < peers; ++j) {
            uint32_t i = (j + slot) % peers;
            noc_async_write(p, addr(get_arg_val<uint32_t>(first + i), p), part * m);
        }
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < peers; ++i) {
        signal(get_arg_val<uint32_t>(first + i), 2);
    }
    noc_async_atomic_barrier();
    wait(2, peers);
    cb_push_back(0, activation_offset + groups * reader_tiles);
#endif
}

void stripe_results(uint32_t dst) {
    constexpr uint32_t face = role == gate ? 64 : latent_bytes / 2;
#ifdef NEMO_BATCH_LEAD
    static_assert(role == gate && batch == 16 && groups == 2 && routers == 1);
    cb_wait_front(16, 1);
#else
    cb_wait_front(16, groups);
#endif
    for (uint32_t u = 0; u < batch; ++u) {
#ifdef NEMO_BATCH_LEAD
        if (u == m) {
            noc_async_write_barrier();
            signal(get_arg_val<uint32_t>(peer_arg), 6);
            noc_async_atomic_barrier();
            cb_wait_front(16, groups);
        }
#endif
        const uint32_t p = get_read_ptr(16) + (u / m * 2 * m + u % m) * face;
        noc_async_write_one_packet(p, row(u, dst), face);
        noc_async_write_one_packet(p + m * face, row(u, dst + face), face);
    }
    noc_async_write_barrier();
    cb_pop_front(16, groups);
#ifdef NEMO_GATE_CAPTURE
    static_assert(role == gate);
    cb_wait_front(30, groups);
    const auto raw = NEMO_GATE_CAPTURE + dst - get_arg_val<uint32_t>(3);
    for (uint32_t u = 0; u < batch; ++u) {
        const auto src = get_read_ptr(30) + (u / m * 2 * m + u % m) * face;
        noc_async_write_one_packet(src, row(u, raw), face);
        noc_async_write_one_packet(src + m * face, row(u, raw + face), face);
    }
    noc_async_write_barrier();
    cb_pop_front(30, groups);
#endif
}
#endif

#ifdef NEMO_PARALLEL_SHORTCUT
#include "topk.hpp"
// The sixteen expert-only W1 stripes have no work until the gate has
// selected columns. Each handles one shortcut and one top-10 selection.
// The coordinator broadcasts the two completed stages separately.
void shortcut(uint32_t u, uint32_t src, uint32_t scores, uint32_t selected) {
    static_assert(role == expert && routers == 1);
    if (u >= batch) {
        return;
    }
    const auto coord = get_arg_val<uint32_t>(peer_arg);
    constexpr auto g = TensorAccessorArgs<3>();
    constexpr auto b = TensorAccessorArgs<g.next_compile_time_args_offset()>();
    const auto bias = TensorAccessor(b, get_arg_val<uint32_t>(peer_arg + 3), 2048);
    constexpr auto tmp = 46u;
    cb_reserve_back(tmp, 3);
    const auto buf = get_write_ptr(tmp);
#ifndef NEMO_ROUTE_STAGE
    const auto gamma = TensorAccessor(g, get_arg_val<uint32_t>(peer_arg + 2), 6144);
    constexpr auto res = 35u, norm = 37u, scale = 38u, x = 42u;
    cb_reserve_back(res, 9);
    cb_reserve_back(norm, 3);
    cb_reserve_back(scale, 1);
    noc_async_read(row(u, get_arg_val<uint32_t>(peer_arg + 1)), get_write_ptr(res), 36864);
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(norm), 6144);
#endif
    noc_async_read(bias.get_noc_addr(0), buf, 2048);
#ifdef NEMO_PADDED_ROUTE
    constexpr auto p = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto positions = TensorAccessor(p, get_arg_val<uint32_t>(peer_arg + 4), 128);
    // The 6144 B scratch contains a bias tile, a score tile and the
    // 128 B route record. The next two cache lines are private to us.
    noc_async_read(positions.get_noc_addr(0), buf + 4224, 128);
#endif
#ifdef NEMO_ROUTE_STAGE
    noc_async_read_barrier();
#else
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(scale));
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(scale, 1);
    noc_async_read_barrier();
    cb_push_back(res, 9);
    cb_push_back(norm, 3);
#ifdef NEMO_GATE_FRACTION
    constexpr uint32_t pages = 9;
#else
    constexpr uint32_t pages = 6;
#endif
    cb_wait_front(x, pages);
    noc_async_write(get_read_ptr(x), row(u, src), pages * 2048);
    noc_async_write_barrier();
    cb_pop_front(x, pages);
#endif
    signal(coord, 1);
    noc_async_atomic_barrier();
    wait(2, 1);
#ifdef NEMO_BATCH_LEAD
    auto announce = [&]() {
        if (!u) {
            // The first three 9-bit IDs are distinct or all zero. Bit 27
            // makes the all-zero record distinguishable from no record.
            const auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 4096);
            const uint32_t first = (1u << 27) | ids[0] | (ids[1] << 9) | (ids[2] << 18);
            noc_semaphore_inc(addr(coord, get_semaphore(6)), first);
        }
    };
#endif
#ifdef NEMO_PADDED_ROUTE
    invalidate_l1_cache();
    if (reinterpret_cast<const volatile tt_l1_ptr int32_t*>(buf + 4224)[u] < 0) {
        // An inactive lane emits no token. Its weights are zero, and
        // every slot uses the same cacheable stripe, including W2.
        auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 4096);
        for (uint32_t i = 0; i < 32; ++i) {
            record[i] = 0;
        }
        asm volatile("fence" ::: "memory");
#ifdef NEMO_BATCH_LEAD
        announce();
#endif
#ifdef NEMO_BISECT
        // The companion checks the same positions. An inactive lane
        // still issues its single request and expects no reply.
        cb_reserve_back(15, 1);
        cb_push_back(15, 1);
#endif
    } else
#endif
    {
        noc_async_read(row(u, scores), buf + 2048, 2048);
        noc_async_read_barrier();
#ifdef NEMO_BATCH_LEAD
        select_experts<0>(buf, announce);
#elif defined(NEMO_BISECT)
        // Raw FP32 sigmoids and Q25 offsets in CB46. The B1 selector
        // publishes CB15, ranks IDs 0..255 and stably merges CB16.
        static_assert(batch == 16);
        select_experts<0>(buf, []() {});
#else
        select_experts(buf);
#endif
    }
    noc_async_write(buf + 4096, row(u, selected), 128);
    noc_async_write_barrier();
    signal(coord, 7);
    noc_async_atomic_barrier();
}
#endif

void kernel_main() {
    Timeline<29, 4 + role> tape;
    tape.mark(0);
    uint32_t slot = get_arg_val<uint32_t>(0);
    uint32_t src = get_arg_val<uint32_t>(1);
    uint32_t output = get_arg_val<uint32_t>(2);
    uint32_t scores = get_arg_val<uint32_t>(3);
    uint32_t selected = get_arg_val<uint32_t>(4);
    uint32_t latent_addr = get_arg_val<uint32_t>(5);
    uint32_t acts = get_arg_val<uint32_t>(6);
    uint32_t target = get_arg_val<uint32_t>(7);
    uint32_t leader = get_arg_val<uint32_t>(row_arg);
#ifdef NEMO_PARALLEL_SHORTCUT
    shortcut(slot / 4 * 2 + slot % 4 - 2, src, scores, selected);
#endif
    if constexpr (role != expert) {
        wait(1, role == shared ? 1 : routers);
#if NEMO_MOE_STRIPE
        stripe_inputs(src, role == gate ? slot / 4 * 2 + slot % 4 : slot);
#else
        gather<0, reader_tiles>(src);
#endif
        tape.mark(1);
    }
    if constexpr (role == shared) {
#ifdef NEMO_SHARED_BUS
        // X has arrived. Fill complete W2 or expansion queues over NoC0
        // while the NoC1 reader finishes W1. All three W2 columns fit
        // before the shared activation exchange can release the consumer.
        static_assert(batch == 16 && role == shared && NEMO_SHARED_BUS <= 3);
        const auto base = get_arg_val<uint32_t>(peer_arg + 32);
        const auto stripe = get_noc_addr_from_bank_id<true>(slot / 4, base) + (slot % 4) * 264 * 2048;
#if NEMO_SHARED_BUS & 1
        for (uint32_t c = 0; c < 3; ++c) {
            pull<3, 32, 2048>(stripe + (96 + 32 * c) * 2048);
            tape.mark(7 + c);
        }
#endif
#if NEMO_SHARED_BUS & 2
        for (uint32_t c = 0; c < 3; ++c) {
            pull<5, 24, 2048>(stripe + (192 + 24 * c) * 2048);
            tape.mark(10 + c);
        }
#endif
#endif
        cb_reserve_back(2, 32 * batch);
        cb_wait_front(16, batch);
        tape.mark(2);
        for (uint32_t i = 0; i < 32; ++i) {
            auto dst = addr(get_arg_val<uint32_t>(peer_arg + i), get_write_ptr(2) + slot * shared_bytes * batch);
            noc_async_write(get_read_ptr(16), dst, shared_bytes * batch);
        }
        noc_async_write_barrier();
        cb_pop_front(16, batch);
        for (uint32_t i = 0; i < 32; ++i) {
            signal(get_arg_val<uint32_t>(peer_arg + i), 2);
        }
        noc_async_atomic_barrier();
        wait(2, 32);
        tape.mark(3);
        cb_push_back(2, 32 * batch);
        for (uint32_t i = 0; i < 3; ++i) {
            scatter<17>(output + slot * 192 + i * 64);
        }
        signal(leader, 0);
        tape.mark(4);
        noc_async_atomic_barrier();
#if defined(NEMO_SPLIT_EXPANSION) && defined(NEMO_MOE_TILED_OUT)
        static_assert(batch == 16);
        // Wide rows have independent normalized inputs and remain
        // resident until the final acknowledgement on semaphore 7.
        for (uint32_t g = 0; g < 2; ++g) {
            wait(5 + g, 1);
            if (g) {
                tape.mark(5);
            }
            cb_reserve_back(4, 24);
            if (slot < 24) {
                const auto start = get_write_ptr(4) + 512 * slot;
                for (uint32_t i = 0; i < 8; ++i) {
                    const auto src = row(g * 8 + i, latent_addr + 64 * slot);
                    noc_async_read_one_packet(src, start + 32 * i, 32);
                    noc_async_read_one_packet(src + 32, start + 256 + 32 * i, 32);
                }
                noc_async_read_barrier();
                for (uint32_t j = 1; j < 32; ++j) {
                    auto peer = get_arg_val<uint32_t>(peer_arg + (slot + j) % 32);
                    noc_async_write_one_packet(start, addr(peer, start), 512);
                }
                noc_async_write_barrier();
                for (uint32_t j = 0; j < 32; ++j) {
                    signal(get_arg_val<uint32_t>(peer_arg + j), 2 + g);
                }
                noc_async_atomic_barrier();
            }
            // Distinct epochs even when a peer is slow to enter g=0.
            // The initial FFN exchange already contributed 32 on sem 2.
            wait(2 + g, g ? 24 : 56);
            cb_push_back(4, 24);
            cb_wait_front(18, 3);
            for (uint32_t i = 0; i < 8; ++i) {
                for (uint32_t c = 0; c < 3; ++c) {
                    const auto src = get_read_ptr(18) + 512 * c + 32 * i;
                    const auto dst = row(8 * g + i, target + slot * 192 + 64 * c);
                    noc_async_write_one_packet(src, dst, 32);
                    noc_async_write_one_packet(src + 256, dst + 32, 32);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(18, 3);
        }
#else
        wait(6, 1);
        tape.mark(5);
#ifdef NEMO_MOE_TILED_OUT
        // The first 24 workers each transpose one normalized column. All
        // workers on this 32-core grid own an identical 24-column CB4.
        constexpr uint32_t tiles = batch / 8;
        cb_reserve_back(4, tiles * 24);
        if (slot < 24) {
            const auto start = get_write_ptr(4) + 512 * slot;
            for (uint32_t u = 0; u < batch; ++u) {
                uint32_t to = start + 512 * 24 * (u / 8) + 32 * (u % 8);
                noc_async_read_one_packet(row(u, latent_addr + 64 * slot), to, 32);
                noc_async_read_one_packet(row(u, latent_addr + 64 * slot + 32), to + 256, 32);
            }
            noc_async_read_barrier();
            for (uint32_t g = 0; g < tiles; ++g) {
                const auto from = start + 512 * 24 * g;
                for (uint32_t j = 1; j < 32; ++j) {
                    auto peer = get_arg_val<uint32_t>(peer_arg + (slot + j) % 32);
                    noc_async_write_one_packet(from, addr(peer, from), 512);
                }
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < 32; ++j) {
                signal(get_arg_val<uint32_t>(peer_arg + j), 2);
            }
            noc_async_atomic_barrier();
        }
        // The first 32 counts acknowledged the shared FFN input exchange.
        wait(2, 32 + 24);
        cb_push_back(4, tiles * 24);
        cb_wait_front(18, tiles * 3);
        for (uint32_t u = 0; u < batch; ++u) {
            for (uint32_t c = 0; c < 3; ++c) {
                uint32_t from = get_read_ptr(18) + 512 * (c * tiles + u / 8) + 32 * (u % 8);
                uint32_t to = target + slot * 192 + c * 64;
                noc_async_write_one_packet(from, row(u, to), 32);
                noc_async_write_one_packet(from + 256, row(u, to + 32), 32);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(18, tiles * 3);
#else
        gather<4, 24>(latent_addr);
        for (uint32_t i = 0; i < 3; ++i) {
            scatter<18>(target + slot * 192 + i * 64);
        }
#endif
#endif
        signal(leader, 7);
        tape.mark(6);
    }
    if constexpr (role == latent || role == gate) {
#if NEMO_MOE_STRIPE
        stripe_results(role == gate ? scores + (slot / 4 * 2 + slot % 4) * 128 : latent_addr + slot * latent_bytes);
        tape.mark(2);
#else
        if constexpr (role == latent) {
            scatter<16, latent_bytes>(latent_addr + slot * latent_bytes);
            tape.mark(2);
        } else {
            scatter<16, 128>(scores + (slot / 4 * 2 + slot % 4) * 128);
            tape.mark(2);
        }
#endif
#ifdef NEMO_SELECT_EARLY
        // Only the latent workers move their notification. Their write
        // barrier stays before the final join on the coordinator.
        static_assert(role == latent && batch == 16 && routers == 1);
        signal(get_arg_val<uint32_t>(peer_arg), 7);
#else
        for (uint32_t r = 0; r < routers; ++r) {
            signal(get_arg_val<uint32_t>(peer_arg + r), 2);
        }
#endif
        noc_async_atomic_barrier();
    }
#ifdef NEMO_SKIP_INACTIVE
    cb_wait_front(6, 1);
    invalidate_l1_cache();
    const auto ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(6));
    uint32_t idle = 0;
    // Active ten-way top-k indices are distinct. The masked router
    // fills both of the first two indices with expert zero.
    for (uint32_t u = 0; u < batch; ++u) {
        idle |= uint32_t(ids[32 * u] == ids[32 * u + 1]) << u;
    }
    cb_pop_front(6, 1);
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, idle);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, idle);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, idle);
#endif
    if constexpr (routed) {
        wait(4, routers);
        tape.mark(3);
        gather<2, 24>(latent_addr);
        cb_reserve_back(7, 1);
        for (uint32_t u = 0; u < batch; ++u) {
            noc_async_read(row(u, selected + 64), get_write_ptr(7) + u * 64, 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto weights = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(7));
        for (uint32_t u = 0; u < batch; ++u) {
#if NEMO_BATCH_IDLE == 2
            // Keep the completion notification even if no term is emitted.
            const uint32_t terms = (idle & (1u << u)) ? 0 : 10;
#else
            constexpr uint32_t terms = 10;
#endif
            for (uint32_t e = 0; e < terms; ++e) {
#ifdef NEMO_FIRST_STRIPE
                // All prior writes have retired, including the first
                // term on an idle lane. Skipped terms have zero weight.
                if (u == 0 && e == NEMO_FIRST_STRIPE) {
                    signal(get_arg_val<uint32_t>(peer_arg), 1);
                }
#endif
#if defined(NEMO_SKIP_INACTIVE) && NEMO_BATCH_IDLE != 2
                if (e && (idle & (1u << u))) {
                    continue;
                }
#endif
#if NEMO_PUBLISH & 2
                constexpr auto target = ckernel::ThreadId::PackThreadId;
#else
                constexpr auto target = ckernel::ThreadId::MathThreadId;
#endif
#if NEMO_PUBLISH
#ifdef NEMO_SKIP_INACTIVE
                const bool last = (idle & (1u << u)) || e == 9;
#else
                const bool last = e == 9;
#endif
                if (!(NEMO_PUBLISH & 1) || !e) {
                    ckernel::mailbox_write(target, weights[u * 16 + e]);
                }
                cb_wait_front(17, 1);
                // CB17 proves that the score for this output has been
                // consumed. Prime the next term before waiting on the NoC.
                if ((NEMO_PUBLISH & 1) && !last) {
                    ckernel::mailbox_write(target, weights[u * 16 + e + 1]);
                }
#else
                ckernel::mailbox_write(target, weights[u * 16 + e]);
                cb_wait_front(17, 1);
#endif
#ifdef NEMO_DISTRIBUTE_ACTS
                const auto dest = owner(u, e);
#else
                const auto dest = u;
#endif
                noc_async_write(get_read_ptr(17), row(dest, acts + e * 2048 + slot * 64), 64);
#if NEMO_PUBLISH & 4
                if (!last) {
                    noc_async_writes_flushed();
                } else
#endif
                {
                    noc_async_write_barrier();
                }
                cb_pop_front(17, 1);
#if NEMO_HALF_ROW
                if (e == 4 || e == 9) {
                    uint32_t group = u * 2 + e / 5;
                    noc_semaphore_inc(
                        addr(get_arg_val<uint32_t>(peer_arg), get_semaphore(1 + group / 5)), 1u << (6 * (group % 5)));
                }
#endif
            }
#if NEMO_HALF_ROW && defined(NEMO_DISTRIBUTE_ACTS) && defined(NEMO_SKIP_INACTIVE)
            // Masked rows omit at least terms 4 and 9. Retain both
            // counter contributions after any dummy term has drained.
            if (idle & (1u << u)) {
                for (uint32_t group = u * 2; group < u * 2 + 2; ++group) {
                    noc_semaphore_inc(
                        addr(get_arg_val<uint32_t>(peer_arg), get_semaphore(1 + group / 5)), 1u << (6 * (group % 5)));
                }
            }
#endif
            tape.mark(4 + u / 2);
#if NEMO_MOE_PIPELINE
#if !NEMO_HALF_ROW
            noc_semaphore_inc(addr(get_arg_val<uint32_t>(peer_arg), get_semaphore(3 + u / 4)), 1u << (8 * (u % 4)));
#endif
#else
            signal(get_arg_val<uint32_t>(peer_arg), 5);
            noc_async_atomic_barrier();
            wait(5, u + 1);
#endif
        }
    }
    if constexpr (role == latent) {
#ifdef NEMO_EARLY_TP
        auto deliver = [&](uint32_t first) {
            cb_wait_front(17, 2);
            const uint32_t dst = output + 6144 + slot * 64;
            for (uint32_t i = 0; i < 2; ++i) {
#if NEMO_BATCH_IDLE == 2
                static_assert(MEM_ZEROS_SIZE >= 64 && MEM_ZEROS_BASE % 32 == 0);
                const auto src = (idle & (1u << (first + i))) ? MEM_ZEROS_BASE : get_read_ptr(17) + i * 64;
#else
                const auto src = get_read_ptr(17) + i * 64;
#endif
                noc_async_write_one_packet(src, row(first + i, dst), 64);
            }
            // CB17 holds all 16 rows. No page wraps during this call.
            cb_pop_front(17, 2);
        };
        auto notify = [&](uint32_t id) {
            noc_async_write_barrier();
            signal(leader, id);
        };
#endif
        for (uint32_t u = 0; u < batch; ++u) {
#if NEMO_HALF_ROW
            constexpr uint32_t parts = 2;
#else
            constexpr uint32_t parts = 1;
#endif
            for (uint32_t i = 0; i < parts; ++i) {
                constexpr uint32_t tiles = 320 / parts;
#ifdef NEMO_FIRST_STRIPE
                static_assert(parts == 1 && 0 < NEMO_FIRST_STRIPE && NEMO_FIRST_STRIPE < 10);
                if (u == 0) {
                    constexpr uint32_t early = 32 * NEMO_FIRST_STRIPE;
                    wait(5, 1);
                    cb_reserve_back(2, early);
                    noc_async_read(row(0, acts), get_write_ptr(2), early * 64);
                    noc_async_read_barrier();
                    cb_push_back(2, early);
                    wait(5, 2);
                    cb_reserve_back(2, tiles - early);
                    noc_async_read(row(0, acts + early * 64), get_write_ptr(2), (tiles - early) * 64);
                    noc_async_read_barrier();
                    cb_push_back(2, tiles - early);
                    continue;
                }
                wait(5, u + 2);
#else
                wait(5, u * parts + i + 1);
#endif
                cb_reserve_back(2, tiles);
#ifdef NEMO_DISTRIBUTE_ACTS
                // Rotate request order across readers, preserving the term
                // order in CB2. Only term zero can be live on a masked lane.
                constexpr uint32_t terms = 10 / parts;
                const auto dst = get_write_ptr(2);
#ifdef NEMO_SKIP_INACTIVE
                const bool masked = idle & (1u << u);
                if (masked) {
#if NEMO_BATCH_IDLE != 2
                    if (!i) {
                        noc_async_read_one_packet(row(owner(u, 0), acts), dst, 2048);
                    }
#endif
                } else
#endif
                {
                    for (uint32_t j = 0; j < terms; ++j) {
                        const auto offset = (slot + j) % terms;
                        const auto e = i * terms + offset;
                        noc_async_read_one_packet(row(owner(u, e), acts + e * 2048), dst + offset * 2048, 2048);
                    }
                }
                noc_async_read_barrier();
#elif NEMO_BATCH_IDLE && defined(NEMO_EARLY_TP)
                // The ordinary masked path consumes only the first product.
                // Full bypass consumes no activation, but the two-row FIFO
                // and every readiness notification still advance a whole row.
                static_assert(batch == 16 && parts == 1 && NEMO_SKIP_INACTIVE && NEMO_EARLY_TP);
                const uint32_t used = idle & (1u << u) ? (NEMO_BATCH_IDLE == 1 ? 32 : 0) : tiles;
                if (used) {
                    noc_async_read(row(u, acts), get_write_ptr(2), used * 64);
                    noc_async_read_barrier();
                }
#else
                noc_async_read(row(u, acts + i * tiles * 64), get_write_ptr(2), tiles * 64);
                noc_async_read_barrier();
#endif
                cb_push_back(2, tiles);
            }
            tape.mark(4 + u / 2);
#if defined(NEMO_SPLIT_EXPANSION) && defined(NEMO_EARLY_TP)
            static_assert(NEMO_SPLIT_EXPANSION >= 10 && NEMO_SPLIT_EXPANSION <= 16);
            if (u + 1 == NEMO_SPLIT_EXPANSION) {
                early_tp::send_columns<0, 8>(deliver, notify);
            }
#endif
        }
#ifdef NEMO_EARLY_TP
        static_assert(batch == 16);
#ifdef NEMO_SPLIT_EXPANSION
        early_tp::send_columns<8, 16>(deliver, notify);
#else
        early_tp::send_columns(deliver, notify);
#endif
#else
        scatter<17>(output + 6144 + slot * 64);
        signal(leader, 0);
#endif
    }
    noc_async_atomic_barrier();
    tape.mark(15);
    auto target_xy = leader;
    tape.finish(target_xy >> 16, target_xy & 65535, role == expert ? slot - 2 : slot);
}
