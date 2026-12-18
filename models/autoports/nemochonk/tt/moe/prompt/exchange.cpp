// SPDX-License-Identifier: Apache-2.0
// Each down core stores one column of tiled latent inputs. Up cores each
// produce one column of activations. With lead B, down can publish
// n+B only after reading all up columns in burst n. No up worker can issue
// n+B until all down workers publish it. Keep both rings longer than B.
#include "api/dataflow/dataflow_api.h"
#include "events.hpp"
#if defined(MOE_PAYLOAD) &&                                                                       \
    (defined(NEMO_PROBE_REORDER) || defined(NEMO_PROBE_SCATTER) || defined(NEMO_PROBE_NODEBUG) || \
     defined(NEMO_PROBE_UP_GATHER) || defined(NEMO_PROBE_DOWN_GATHER))
#error Timing only
#endif
#include "ckernel.h"
#include "ckernel_defs.h"
constexpr uint32_t k = get_compile_time_arg_val(0);
constexpr uint32_t capacity = get_compile_time_arg_val(1);
constexpr uint32_t burst = MOE_BURST;
constexpr uint32_t stride = (MOE_GROUP + 17) / 16 * 16;
constexpr uint32_t bytes = MOE_GROUP * 64;
constexpr uint32_t right = MOE_GROUP == 8 ? 256 : 512;
constexpr bool rolling = MOE_GROUP > 8;
constexpr uint32_t column_tiles = MOE_MCAST ? 16 : 196608 / bytes;
constexpr uint32_t ahead = rolling ? MOE_AHEAD : 0;
static_assert((ahead + 1) * burst <= column_tiles);
constexpr uint32_t tile_offset(uint32_t g) { return (rolling ? g % column_tiles : g) * bytes; }
constexpr uint32_t row_offset(uint32_t r) { return r / 16 * 1024 + (r % 16) * 32; }
auto counter(uint32_t c) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + 16 * c); }
uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }
void publish() {
    for (uint32_t i = 0; i < k; ++i) {
        uint32_t xy = get_arg_val<uint32_t>(4 + i);
        // A fast column may complete the next burst before peers finish
        // this one. Keep a monotonically increasing count per producer.
        uint32_t address = rolling || k == 24 ? get_write_ptr(24) + 16 * get_arg_val<uint32_t>(0) : get_semaphore(3);
        noc_semaphore_inc(remote(xy, address), 1);
    }
    noc_async_atomic_barrier();
}
#ifdef MOE_PAYLOAD
#include "projection_io.hpp"
#endif
void kernel_main() {
    events::stamp(0);
#ifdef MOE_PAYLOAD
    projection::run();
#endif
    events::stamp(1);
    uint32_t slot = get_arg_val<uint32_t>(0);
    uint32_t planner = get_arg_val<uint32_t>(1);
    if constexpr (rolling) {
        for (uint32_t c = 0; c < k; ++c) {
            noc_semaphore_set(counter(c), 0);
        }
        noc_semaphore_inc(remote(planner, get_semaphore(5)), 1);
        noc_async_atomic_barrier();
    }
    constexpr auto a = TensorAccessorArgs<5>();
    const auto latent = TensorAccessor(a, get_arg_val<uint32_t>(2), 1536);
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(3), 2048);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    events::stamp(2);
    uint32_t list = get_write_ptr(20);
    noc_async_read(remote(planner, list), list, 2 * stride * (1 + capacity));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list);
    const uint32_t groups = records[0];
    events::stamp(3);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, groups);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, groups);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, groups);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t tiles = get_write_ptr(16);
#ifdef MOE_PAYLOAD
    // CB26 is idle once the latent projection has completed.
    const uint32_t column = get_write_ptr(26);
#else
    const uint32_t column = k == 32 ? get_write_ptr(23) : 0;
#endif
#if MOE_MCAST
    // CB0 has a common static base, but the producer and consumers
    // advance independent FIFO pointers after the initial load.
    const uint32_t inputs = get_write_ptr(0);
    static_assert(ahead == 2 && MOE_GROUP == 16 && MOE_ISSUE == 1);
#endif
    auto reorder = [&](uint32_t start, uint32_t count) {
#ifdef NEMO_PROBE_REORDER
        // Prime each ring entry once and then reuse it.
        if (start < column_tiles) {
#endif
            for (uint32_t g = start; g < start + count; ++g) {
                auto entry = records + stride * (g + 1);
                uint32_t n = entry[1];
                for (uint32_t i = 0; i < n; ++i) {
                    auto src = get_noc_addr(column + 64 * (entry[2 + i] / 10));
                    uint32_t dst = tiles + tile_offset(g) + row_offset(i);
                    noc_async_read_one_packet(src, dst, 32);
                    noc_async_read_one_packet(src + 32, dst + right, 32);
                }
                if ((g & 15) == 15) {
                    noc_async_read_barrier();
                }
            }
            noc_async_read_barrier();
#ifdef NEMO_PROBE_REORDER
        }
#endif
#if MOE_MCAST
        // start >= 8 is issued after all 32 up workers completed
        // the W1 burst starting at start-8. All destinations are free.
        const uint32_t lo = get_arg_val<uint32_t>(4);
        const uint32_t hi = get_arg_val<uint32_t>(35);
        const uint32_t a = noc_index == 0 ? lo : hi;
        const uint32_t b = noc_index == 0 ? hi : lo;
        for (uint32_t g = start; g < start + count; ++g) {
            const uint32_t target = inputs + ((g % 8) * 24 + slot) * bytes;
            auto packet = get_noc_multicast_addr(a >> 16, a & 65535, b >> 16, b & 65535, target);
            noc_async_write_multicast(tiles + tile_offset(g), packet, bytes, 32);
        }
        noc_async_write_barrier();
#endif
        publish();
    };
    if constexpr (k == 32) {
        if constexpr (!rolling) {
            for (uint32_t c = 0; c < 32; ++c) {
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + 16 * c), 0);
            }
        }
        constexpr uint32_t rows = get_compile_time_arg_val(2);
        for (uint32_t i = 0; i < rows; ++i) {
            noc_async_read_one_packet(latent.get_noc_addr(i) + slot * 64, column + i * 64, 64);
        }
        noc_async_read_barrier();
        if constexpr (!rolling) {
            reorder(0, groups);
        } else {
            for (uint32_t start = 0; start < ahead * burst && start < groups; start += burst) {
                reorder(start, groups - start < burst ? groups - start : burst);
            }
        }
    } else if constexpr (!rolling) {
        noc_semaphore_wait(ready, 24);
    }
#ifdef NEMO_STREAM_TAIL
    uint32_t panel = 0;
    constexpr uint32_t panels = (get_compile_time_arg_val(2) + 127) / 128;
#endif
    events::stamp(4);
    for (uint32_t start = 0; start < groups; start += burst) {
        if (start == burst) {
            events::stamp(5);
        }
        if (start == groups / burst / 2 * burst) {
            events::stamp(6);
        }
        const uint32_t count = groups - start < burst ? groups - start : burst;
        if constexpr (rolling && k == 32 && ahead == 0) {
            reorder(start, count);
        }
        if constexpr (rolling || k == 32) {
            for (uint32_t c = 0; c < k; ++c) {
                noc_semaphore_wait_min(counter(c), 1 + start / burst);
            }
        }
        constexpr uint32_t issue = MOE_ISSUE;
        static_assert(burst % issue == 0);
        const uint32_t first = (slot * MOE_ROTATE) % k;
        for (uint32_t i = 0; i < count; i += issue) {
            // Reserve a whole issue unit, including the final partial packet.
            // The tail has no following writer and publishes only valid pages.
            cb_reserve_back(0, issue * k);
            const uint32_t chunk = count - i < issue ? count - i : issue;
#if MOE_MCAST
            if constexpr (k == 24) {
                cb_push_back(0, k);
                continue;
            }
#endif
#if defined(NEMO_PROBE_GATHER) || defined(NEMO_PROBE_UP_GATHER) || defined(NEMO_PROBE_DOWN_GATHER)
#ifdef MOE_PAYLOAD
#error Timing only
#endif
            if (start == 0
#ifdef NEMO_PROBE_UP_GATHER
                || k != 24
#endif
#ifdef NEMO_PROBE_DOWN_GATHER
                || k != 32
#endif
            ) {
#endif
                for (uint32_t j = 0; j < chunk; ++j) {
                    uint32_t dst = get_write_ptr(0) + j * k * bytes;
                    uint32_t offset = tiles + tile_offset(start + i + j);
                    uint32_t c = first;
                    for (uint32_t t = 0; t < k; ++t) {
                        uint32_t xy = get_arg_val<uint32_t>(4 + c);
                        noc_async_read_one_packet(remote(xy, offset), dst + c * bytes, bytes);
                        if (++c == k) {
                            c = 0;
                        }
                    }
                }
                noc_async_read_barrier();
#if defined(NEMO_PROBE_GATHER) || defined(NEMO_PROBE_UP_GATHER) || defined(NEMO_PROBE_DOWN_GATHER)
            }
#endif
            cb_push_back(0, chunk * k);
        }
        if constexpr (k == 24) {
            cb_wait_front(16, rolling ? count : start + count);
#if !defined(MOE_PAYLOAD) && !defined(NEMO_PROBE_NODEBUG)
            if (slot == 0) {
                for (uint32_t g = start; g < start + count; ++g) {
                    auto entry = records + stride * (g + 1);
                    for (uint32_t i = 0; i < entry[1]; ++i) {
                        auto src = tiles + tile_offset(g) + row_offset(i);
                        auto dst = out.get_noc_addr(entry[2 + i]) + 1600;
                        noc_async_write_one_packet(src, dst, 32);
                        noc_async_write_one_packet(src + right, dst + 32, 32);
                        noc_async_write_one_packet(list + 2 * stride * (g + 1), dst + 64, 32);
                    }
                }
                noc_async_write_barrier();
            }
#endif
            publish();
            if constexpr (rolling) {
                cb_pop_front(16, count);
            }
        } else {
            auto advance = [&]() {
                if constexpr (ahead > 0) {
                    const uint32_t next = start + ahead * burst;
                    if (next < groups) {
                        reorder(next, groups - next < burst ? groups - next : burst);
                    }
                }
            };
            if constexpr (!MOE_COMBINED_WRITES) {
                advance();
            }
            for (uint32_t i = 0; i < count; ++i) {
                cb_wait_front(17, MOE_COMBINED_WRITES ? i + 1 : 1);
#ifndef NEMO_PROBE_SCATTER
                auto entry = records + stride * (1 + start + i);
                uint32_t n = entry[1];
                for (uint32_t r = 0; r < n; ++r) {
                    auto dst = out.get_noc_addr(entry[2 + r]) + slot * 64;
#if !defined(MOE_PAYLOAD) && !defined(NEMO_PROBE_NODEBUG)
                    if (slot == 0) {
                        uint32_t x = tiles + tile_offset(start + i) + row_offset(r);
                        noc_async_write_one_packet(x, dst + 1536, 32);
                        noc_async_write_one_packet(x + right, dst + 1568, 32);
                    }
#endif
                    auto src = get_read_ptr(17) + (MOE_COMBINED_WRITES ? i * bytes : 0) + row_offset(r);
                    noc_async_write_one_packet(src, dst, 32);
                    noc_async_write_one_packet(src + right, dst + 32, 32);
                }
                if constexpr (!MOE_COMBINED_WRITES) {
                    noc_async_write_barrier();
                }
#endif
                if constexpr (!MOE_COMBINED_WRITES) {
                    cb_pop_front(17, 1);
                }
            }
            if constexpr (MOE_COMBINED_WRITES) {
                // The output CB holds a complete burst. Finish one
                // column's next tile gathers before fencing the writes.
                advance();
                noc_async_write_barrier();
                cb_pop_front(17, count);
            }
#ifdef NEMO_STREAM_TAIL
            while (panel < panels && records[1 + panel] <= start + count) {
                projection::signal(
                    projection::workers, projection::helpers, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
                ++panel;
            }
#endif
        }
    }
    events::stamp(7);
    if (slot == 0) {
        events::flush(k == 24 ? 2 : 3);
    }
#if defined(MOE_PAYLOAD) && !defined(NEMO_STREAM_TAIL)
    if constexpr (k == 32) {
        projection::signal(projection::workers, projection::helpers, 6);
    }
#endif
}
