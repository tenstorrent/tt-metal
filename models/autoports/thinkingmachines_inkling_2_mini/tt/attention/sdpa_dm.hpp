// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "prologue_dm.hpp"
#include "sdpa.hpp"
#include "burst.hpp"
#if defined(INK_FUSED_KEY_HELPER) || defined(INK_PROBE_KEY_HELPER)
#include "key_route.hpp"
#endif
#ifdef INK_TAGGED_KV
#include "tagged_kv.hpp"
#endif
#if defined(INK_PREFETCH_LOCAL) && defined(INKLING_FAST_DECODE) && !defined(INK_PAIRED_ATTN)
#include "local_page.hpp"
#endif

namespace ink::attn {
#ifdef INK_BURST_KV
static_assert(NUM_DRAM_BANKS == 8);
#endif
inline void read_query(const Grid& grid, unsigned user, unsigned group, bool single) {
    DataflowBuffer query(18);
    query.reserve_back(query_tiles);
    unsigned base = query.get_write_ptr();
    unsigned row = DataflowBuffer(result_cb).get_read_ptr() + user * 256;
    for (unsigned h = 0; h < 3; ++h) {
        if (single && h != (grid.worker % 32) % 3) {
            continue;
        }
        unsigned head = group * 3 + h;
        for (unsigned j = 0; j < 8; ++j) {
            noc_async_read(
                grid.remote(head, row + j * 32), base + (j / 2) * (head_elements * 2) + head_offset(h, j % 2) * 2, 32);
#ifdef INK_PAIRED_ATTN
            noc_async_read(
                grid.remote(head, row + __builtin_offsetof(Output, low) + j * 32),
                base + (4 + j / 2) * (head_elements * 2) + head_offset(h, j % 2) * 2,
                32);
#endif
        }
        // High and low terms occupy matching rows in two 16-column faces.
        unsigned r = base + vector_tiles * (head_elements * 2);
        noc_async_read(grid.remote(head + 6, row), r + head_offset(h, 0) * 2, 32);
#ifdef INK_LOW_REL
        noc_async_read(grid.remote(head + 6, row + 32), r + head_offset(h, 1) * 2, 32);
#else
        auto t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r + head_offset(h, 1) * 2);
        for (unsigned j = 0; j < 8; ++j) {
            t[j] = 0;
        }
#endif
    }
    noc_async_read_barrier();
    query.push_back(query_tiles);
}

#ifdef INK_HEAD_ARRIVAL
#if !defined(INKLING_TEAM_REDUCE) || !defined(INKLING_FAST_DECODE) || !defined(INKLING_DUAL_KV)
#error "Independent arrivals require the fixed-split, two-reader direct broadcast path"
#endif
inline bool head_arrival(const Grid& grid, unsigned batch) { return batch <= 2 && grid.last && !grid.epoch_base; }

// Counters at workers 64..69 are independent of the barrier leader
// (worker 71). Every producer arrives once, including inactive splits.
// The leader still releases all writers after the final WO multicast.
inline void publish_partials(const Grid& grid, unsigned batch, [[maybe_unused]] bool full) {
    const unsigned local = grid.worker % 32;
    const unsigned base = 64 + grid.worker / 32 * 3;
#ifdef INK_HEAD_SEND
    if (batch == 1) {
        // The nine metadata pages stay in the same physical slot through
        // the final release. The first partial requires this metadata.
        const auto pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(20).get_read_ptr());
        const bool single = split_heads(batch, full, pos);
        const unsigned split = single ? local / 3 : local;
        if (split < active_splits(pos, full)) {
            const auto start = DataflowBuffer(28).get_read_ptr();
            const auto dst = DataflowBuffer(30).get_write_ptr() + __builtin_offsetof(Combination, parts);
            for (unsigned h = 0; h < 3; ++h) {
                if (!single || local % 3 == h) {
                    noc_async_write(
                        start + h * sizeof(Partial),
                        grid.remote(base + h, dst + split * sizeof(Partial)),
                        sizeof(Partial));
                }
            }
            noc_async_write_barrier();
        }
    }
#endif
    for (unsigned j = 0; j < 3; ++j) {
        noc_semaphore_inc(grid.remote(base + (local + j) % 3, get_semaphore(grid.sem_base)), 1);
    }
    noc_async_atomic_barrier();
}
#endif

#ifdef INKLING_FIXED_SPLITS
inline void read_slices(const Grid& grid, unsigned batch, bool full, bool contiguous) {
#ifdef INKLING_TEAM_REDUCE
    Reduction task(grid.worker, batch);
    unsigned h = task.head, first = task.first, stop = task.stop;
#else
    unsigned h = grid.worker - 64, first = 0, stop = batch;
#endif
    DataflowBuffer cb(30);
    unsigned parts = DataflowBuffer(28).get_read_ptr();
    unsigned gate = DataflowBuffer(result_cb).get_read_ptr();
    unsigned sink = DataflowBuffer(16).get_read_ptr();
    unsigned n = physical_splits(batch);
    // The reducer streams users through one 32-part slot. The pack RISC releases
    // that slot only after consuming all of the current user's partials.
    for (unsigned u = first; u < stop; ++u) {
        cb.reserve_back(combination_pages);
        auto a = reinterpret_cast<volatile tt_l1_ptr Combination*>(cb.get_write_ptr());
        if (u == first) {
            noc_async_read(
                grid.remote(16 + h, gate + __builtin_offsetof(Output, positions)),
                reinterpret_cast<uint32_t>(&a->positions[0]),
                64);
        }
        noc_async_read(
            grid.remote(ProloguePlan::gate(h, u, contiguous), gate + u * 256),
            reinterpret_cast<uint32_t>(&a->gates[u][0]),
            256);
#ifdef INKLING_LOW_GATE
        noc_async_read(
            grid.remote(ProloguePlan::gate(h, u, contiguous), gate + __builtin_offsetof(Output, gate_low) + u * 256),
            reinterpret_cast<uint32_t>(&a->low_gate[0][0]),
            256);
#endif
        noc_async_read(grid.remote(51, sink + tile_offset(u, 0) * 4), reinterpret_cast<uint32_t>(&a->sinks[u][0]), 64);
        noc_async_read_barrier();
        if (u == first) {
#ifdef INK_HEAD_ARRIVAL
            if (head_arrival(grid, batch)) {
                auto counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(grid.sem_base));
                noc_semaphore_wait_min(counter, 32);
                noc_semaphore_set(counter, 0);
            } else
#endif
            {
                grid.await(3);
            }
        }
#ifdef INK_HEAD_SEND
        if (batch == 1 && head_arrival(grid, batch)) {
            cb.push_back(combination_pages);
            continue;
        }
#endif
        unsigned count = active_splits(a->positions[u], full);
        for (unsigned s = 0; s < count; ++s) {
            const unsigned source = split_heads(batch, full, a->positions[u]) ? s * 3 + h % 3 : u * n + s % n;
            auto from =
                grid.remote((h / 3) * 32 + source, parts + (s / n) * sizeof(PartialSet) + (h % 3) * sizeof(Partial));
            noc_async_read(from, reinterpret_cast<uint32_t>(&a->parts[s]), sizeof(Partial));
        }
        noc_async_read_barrier();
        cb.push_back(combination_pages);
    }
}
#endif
inline void read_combination(const Grid& grid, unsigned batch) {
    unsigned h = grid.worker - 64;
    DataflowBuffer cb(30);
    cb.reserve_back(combination_pages);
    auto a = reinterpret_cast<volatile tt_l1_ptr Combination*>(cb.get_write_ptr());
    const unsigned parts = DataflowBuffer(28).get_read_ptr();
    const unsigned gate = DataflowBuffer(result_cb).get_read_ptr();
    const unsigned sink = DataflowBuffer(16).get_read_ptr();
    noc_async_read(
        grid.remote(16 + h, gate + __builtin_offsetof(Output, positions)),
        reinterpret_cast<uint32_t>(&a->positions[0]),
        64);
    for (unsigned u = 0; u < batch; ++u) {
        noc_async_read(grid.remote(16 + h, gate + u * 256), reinterpret_cast<uint32_t>(&a->gates[u][0]), 256);
#if defined(INKLING_LOW_GATE) && !defined(INKLING_FIXED_SPLITS)
        noc_async_read(
            grid.remote(16 + h, gate + __builtin_offsetof(Output, gate_low) + u * 256),
            reinterpret_cast<uint32_t>(&a->low_gate[u][0]),
            256);
#endif
        noc_async_read(grid.remote(51, sink + tile_offset(u, 0) * 4), reinterpret_cast<uint32_t>(&a->sinks[u][0]), 64);
    }
    noc_async_read_barrier();
    grid.await(3);
    for (unsigned s = 0; s < 32; ++s) {
        auto from = grid.remote((h / 3) * 32 + s, parts + (h % 3) * sizeof(Partial));
        noc_async_read(from, reinterpret_cast<uint32_t>(&a->parts[s]), sizeof(Partial));
    }
    noc_async_read_barrier();
    cb.push_back(combination_pages);
}

template <typename KV>
inline void read_page_values(
    const KV& kv, unsigned worker, unsigned group, unsigned pos, unsigned absolute_page, unsigned p, bool full) {
    DataflowBuffer values(22);
    for (unsigned term = 0; term < kv_terms; ++term) {
        values.reserve_back(16);
        unsigned v = values.get_write_ptr();
        unsigned first_tile = kv_tile(p, group + 2, 0, term);
#ifdef INK_BYTE_KV
        if (term) {
            for (unsigned idx = 0; idx < 16; ++idx) {
                unsigned j = (idx + worker + 4) % 16;
                noc_async_read(kv.get_noc_addr(first_tile + j / 2, (j % 2) * 1024), v + j * 2048, 1024);
            }
            // Masked high rows are zero, so every signed byte decodes to zero.
            noc_async_read_barrier();
            values.push_back(16);
            continue;
        }
#endif
        if (burst::values(full, pos, absolute_page)) {
            for (unsigned i = 0; i < 8; ++i) {
#ifdef INK_ROTATE_KV
                unsigned j = (worker + 12 + absolute_page / 32 - i) % 8;
#else
                unsigned j = (worker + 4 + i) % 8;
#endif
                noc_async_read(kv.get_noc_addr(first_tile + j), v + j * 4096, 4096);
            }
            noc_async_read_barrier();
            values.push_back(16);
            continue;
        }
        unsigned valid = absolute_page == pos / 128 ? (pos % 128) + 1 : 128;
        unsigned whole_tiles = (valid / 32) * 4;
        for (unsigned idx = 0; idx < whole_tiles; ++idx) {
#ifdef INKLING_DUAL_KV
#ifdef INK_ROTATE_KV
            // V walks banks in reverse, counter to K. Rotate once per
            // 32-page epoch so short queue stalls do not persist.
            unsigned j = whole_tiles == 16 ? (worker + 20 + absolute_page / 32 - idx) % 16 : idx;
#else
            unsigned j = whole_tiles == 16 ? (idx + worker + 4) % 16 : idx;
#endif
#else
            unsigned j = idx;
#endif
            noc_async_read(kv.get_noc_addr(first_tile + j), v + j * 2048, 2048);
        }
        if (valid < 128) {
            // Future values in a partially allocated page may contain NaNs. Even a masked
            // probability of zero cannot suppress those in the following matrix multiply.
            const Noc noc;
            if (valid % 32) {
                for (unsigned j = whole_tiles; j < whole_tiles + 4; ++j) {
                    for (unsigned half = 0; half < 2; ++half) {
                        const unsigned rows = valid % 32;
                        unsigned n = rows <= 16 * half ? 0 : rows >= 16 * (half + 1) ? 16 : rows - 16 * half;
                        for (unsigned f = 0; f < 2; ++f) {
                            unsigned offset = 1024 * half + 512 * f;
                            unsigned dst = v + j * 2048 + offset;
                            if (n) {
                                noc_async_read(kv.get_noc_addr(first_tile + j, offset), dst, n * 32);
                            }
                            if (n < 16) {
                                noc.async_write_zeros(CoreLocalMem<uint32_t>(dst + n * 32), (16 - n) * 32);
                            }
                        }
                    }
                }
                whole_tiles += 4;
            }
            if (whole_tiles < 16) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(v + whole_tiles * 2048), (16 - whole_tiles) * 2048);
            }
            noc.write_zeros_l1_barrier();
        }
        noc_async_read_barrier();
        values.push_back(16);
    }
}

#ifdef INKLING_DUAL_KV
// Writer owns the V stream on the other NoC. Both writer and unpack observe
// the reader's metadata, but only unpack pops it, after consuming V.
template <typename KV>
inline void sdpa_values(const Grid& grid, unsigned batch, bool full, const KV& kv) {
#ifdef INK_FUSED_SLIDING
    // The reader publishes CB22, including the idle worker slot.
    return;
#endif
#if defined(INK_PREFETCH_LOCAL) && defined(INKLING_FAST_DECODE) && !defined(INK_PAIRED_ATTN)
    if (batch == 1 && !full) {
        return;
    }
#endif
    unsigned worker = grid.worker;
    if (worker >= 64) {
        return;
    }
    DataflowBuffer meta(20);
    meta.wait_front(9);
    unsigned user = (worker % 32) / physical_splits(batch);
    auto address = meta.get_read_ptr();
    auto positions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    unsigned pos = user < batch ? positions[user] : UINT32_MAX;
    Schedule plan(pos, worker, batch, full);
    if (!plan.count) {
        // Issue one empty slot even on inactive workers. This orders
        // unpack's metadata release after the writer's observation.
        DataflowBuffer empty(22);
        empty.reserve_back(16);
        empty.push_back(16);
        return;
    }
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address + 64);
    for (unsigned i = 0; i < plan.count; ++i) {
#ifdef INK_TAGGED_KV
        if (i == 1 && full && batch == 1) {
            older_pages<22>(kv, plan, worker, ids);
            break;
        }
#endif
        unsigned page = plan.page(i);
        read_page_values(kv, worker, worker / 32, pos, page, ids[page], full);
    }
}
#endif
template <typename Index, typename Pages, typename KV, typename Profile>
inline void sdpa_read(
    const Grid& grid,
    unsigned batch,
    bool full,
    const Index& positions,
    const Pages& pages,
    const KV& kv,
    const Profile& profiles,
    bool contiguous = false) {
    unsigned worker = grid.worker;
#ifndef INKLING_FAST_DECODE
    grid.await(2);
#endif
    if (worker >= 64) {
#ifdef INKLING_FAST_DECODE
        grid.await(2);
#endif
        if (worker < 70) {
#ifdef INKLING_FIXED_SPLITS
            read_slices(grid, batch, full, contiguous);
#else
            read_combination(grid, batch);
#endif
        }
        return;
    }
    unsigned user = (worker % 32) / physical_splits(batch);
    unsigned group = worker / 32;
    DataflowBuffer meta(20);
    meta.reserve_back(9);
    auto address = meta.get_write_ptr();
    stage_positions(positions, address, batch);
    noc_async_read_barrier();
    unsigned pos = user < batch ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address)[user] : UINT32_MAX;
    Schedule plan(pos, worker, batch, full);
    if (plan.count) {
        // Fetch only page IDs in the range touched by this worker, padded to whole 32-byte vectors.
        const unsigned start = plan.first / 128 / 8 * 8;
        const unsigned end = (pos / 128 / 8 + 1) * 8;
        noc_async_read(
            pages.get_noc_addr(contiguous ? 0 : user, start * 4), address + 64 + start * 4, (end - start) * 4);
        noc_async_read_barrier();
    }
#if defined(INK_PREFETCH_LOCAL) && defined(INKLING_FAST_DECODE) && !defined(INK_PAIRED_ATTN)
    const bool eager = batch == 1 && !full;
    if (eager && plan.count) {
        unsigned page = plan.page(0);
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address + 64);
        prefetch_local_page(grid, group, pos, page, ids[page], kv, profiles);
    } else {
        grid.await(2);
    }
#elif defined(INKLING_FAST_DECODE)
    // Positions and page IDs are independent of the K/V update. Defer the
    // barrier until the first read which actually depends on that update.
    grid.await(2);
#endif
#ifdef INK_FUSED_SLIDING
    DataflowBuffer sliding_k(21), sliding_v(22);
    if (plan.count) {
        // The first and only K/V pair on each live worker. The
        // resident controller alias must be dead before either DMA.
        sliding_k.reserve_back(32);
        sliding_v.reserve_back(32);
        constexpr unsigned route = workers + INK_FUSED_SLIDING;
        noc_semaphore_inc(grid.remote(route, get_semaphore(0)), 1);
        noc_semaphore_inc(grid.remote(route + 1, get_semaphore(0)), 1);
    }
#endif
    meta.push_back(9);
    if (!plan.count) {
#ifdef INK_FUSED_SLIDING
        sliding_v.reserve_back(16);
        sliding_v.push_back(16);
#endif
#if defined(INK_PREFETCH_LOCAL) && defined(INKLING_FAST_DECODE) && defined(INKLING_DUAL_KV) && !defined(INK_PAIRED_ATTN)
        if (eager) {
            DataflowBuffer empty(22);
            empty.reserve_back(16);
            empty.push_back(16);
        }
#endif
#ifdef INKLING_TEAM_REDUCE
        read_slices(grid, batch, full, contiguous);
#endif
        return;
    }
    read_query(grid, user, group, split_heads(batch, full, pos));
#if defined(INK_PREFETCH_LOCAL) && defined(INKLING_FAST_DECODE) && !defined(INK_PAIRED_ATTN)
    if (eager) {
        return;  // At B1, only the six dedicated workers reduce.
    }
#endif
#ifdef INK_FUSED_SLIDING
    // Every local page overlaps the relative bank. Keep K and V
    // completions on separate counters because they use different
    // NoCs. Both are clear after the front, and reset before V
    // release, well before the next MLP rendezvous.
    DataflowBuffer rel(23);
    rel.reserve_back(4);
    for (unsigned j = 0; j < 4; ++j) {
        int delta = static_cast<int>(pos - plan.page(0) * 128) - static_cast<int>(32 * j);
        unsigned profile = (delta < 0 || delta > 1054) ? 1055 : delta;
        noc_async_read(profiles.get_noc_addr(profile), rel.get_write_ptr() + j * 2048, 2048);
    }
    auto have_k = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    auto have_v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait_min(have_k, 1);
    noc_semaphore_set(have_k, 0);
    sliding_k.push_back(16);
    sliding_k.push_back(16);
    noc_async_read_barrier();
    rel.push_back(4);
    noc_semaphore_wait_min(have_v, 1);
    noc_semaphore_set(have_v, 0);
    sliding_v.push_back(16);
    sliding_v.push_back(16);
#else
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address + 64);
    DataflowBuffer keys(21), rel(23);
    for (unsigned i = 0; i < plan.count; ++i) {
#ifdef INK_TAGGED_KV
        if (i == 1 && full && batch == 1) {
            older_pages<21>(kv, plan, worker, ids);
            break;
        }
#endif
        unsigned absolute_page = plan.page(i);
#if defined(INK_PROBE_KEY_HELPER) || defined(INK_FUSED_KEY_HELPER)
#ifdef INK_FUSED_KEY_HELPER
#if !defined(INK_RESIDENT) || !defined(INKLING_DUAL_KV) || !defined(INK_SAT_BYTES) || !defined(INK_HEAD_CACHE)
#error "The fused helper requires the resident 48-tile bank, dual reads and cached SAT heads"
#endif
        constexpr bool assisted = true;
        constexpr unsigned route = workers + INK_FUSED_KEY_HELPER;
#else
#if !defined(INKLING_SDPA) || !defined(INKLING_DUAL_KV) || !defined(INK_SAT_BYTES) || !defined(INK_HEAD_CACHE)
#error "The diagnostic helper requires compact cached heads and a separate V reader"
#endif
        const bool assisted = get_arg_val<uint32_t>(grid.coord_offset + workers);
        constexpr unsigned route = workers + 1;
#endif
        if (assisted) {
            // One credit grants two successive 16-tile slots. The writer
            // issues the split transfers before publishing the completion.
            keys.reserve_back(32);
            noc_semaphore_inc(grid.remote(route, get_semaphore(key_route::signal + (worker / 16) % 2)), 1);
            if (plan.relative(i)) {
                rel.reserve_back(4);
                for (unsigned j = 0; j < 4; ++j) {
                    int delta = static_cast<int>(pos - absolute_page * 128) - static_cast<int>(32 * j);
                    unsigned profile = (delta < 0 || delta > 1054) ? 1055 : delta;
                    noc_async_read(profiles.get_noc_addr(profile), rel.get_write_ptr() + j * 2048, 2048);
                }
                noc_async_read_barrier();
            }
            auto received = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(key_route::signal));
            noc_semaphore_wait_min(received, i + 1);
            if (i + 1 == plan.count) {
                noc_semaphore_set(received, 0);
            }
#ifdef INK_FUSED_KEY_HELPER
            // Each 16-tile advance wraps exactly at the 48-tile boundary.
            keys.push_back(16);
            keys.push_back(16);
#else
            keys.push_back(32);
#endif
            if (plan.relative(i)) {
                rel.push_back(4);
            }
            continue;
        }
#endif
        unsigned p = ids[absolute_page];
        for (unsigned term = 0; term < kv_terms; ++term) {
            keys.reserve_back(16);
            unsigned k = keys.get_write_ptr();
#ifdef INK_BYTE_KV
            if (term) {
                unsigned first = kv_tile(p, group, 0, term);
                for (unsigned idx = 0; idx < 16; ++idx) {
                    unsigned j = (worker + idx) % 16;
                    noc_async_read(
                        kv.get_noc_addr(first + j / 2, (j % 2) * 1024), k + (j % 4 * 4 + j / 4) * 2048, 1024);
                }
            } else
#endif
                if (burst::keys(full)) {
                unsigned first = kv_tile(p, group, 0, term);
                for (unsigned i = 0; i < 8; ++i) {
#ifdef INK_ROTATE_KV
                    unsigned j = (worker + absolute_page / 32 + i) % 8;
#else
                    unsigned j = (worker + i) % 8;
#endif
                    noc_async_read(kv.get_noc_addr(first + j), k + burst::key_pair(j) * 2048, 4096);
                }
            } else {
                for (unsigned idx = 0; idx < 16; ++idx) {
#ifdef INKLING_DUAL_KV
#ifdef INK_ROTATE_KV
                    unsigned j = (idx + worker + absolute_page / 32) % 16;
#else
                    unsigned j = (idx + worker) % 16;
#endif
#else
                    unsigned j = idx;
#endif
                    noc_async_read(
                        kv.get_noc_addr(kv_tile(p, group, 0, term) + j), k + (j % 4 * 4 + j / 4) * 2048, 2048);
                }
            }
            if (term + 1 == kv_terms && plan.relative(i)) {
                rel.reserve_back(4);
                for (unsigned j = 0; j < 4; ++j) {
                    int delta = static_cast<int>(pos - absolute_page * 128) - static_cast<int>(32 * j);
                    unsigned profile = (delta < 0 || delta > 1054) ? 1055 : delta;
                    noc_async_read(profiles.get_noc_addr(profile), rel.get_write_ptr() + j * 2048, 2048);
                }
            }
            noc_async_read_barrier();
            keys.push_back(16);
        }
        if (plan.relative(i)) {
            rel.push_back(4);
        }
#ifndef INKLING_DUAL_KV
        read_page_values(kv, worker, group, pos, absolute_page, p, full);
#endif
    }
#endif
#ifdef INKLING_TEAM_REDUCE
    read_slices(grid, batch, full, contiguous);
#endif
}

#ifdef INKLING_TEAM_REDUCE
inline void sdpa_write(const Grid& grid, unsigned batch, [[maybe_unused]] bool full) {
#else
inline void sdpa_write(const Grid& grid) {
#endif
    unsigned worker = grid.worker;
    if (worker < 64) {
        DataflowBuffer(28).wait_front(partial_pages);
    }
#ifdef INKLING_FAST_DECODE
    DataflowBuffer cb(3);
    cb.reserve_back(24);
    // Every recipient is ready once the partials are available, so each
    // reducer can multicast immediately after computing its own head.
#ifdef INKLING_TEAM_REDUCE
    const bool direct = batch <= 2 && grid.rectangles && grid.last && !grid.epoch_base;
#else
    const bool direct = grid.rectangles && grid.last && !grid.epoch_base;
#endif
#endif
#ifdef INK_HEAD_ARRIVAL
    if (head_arrival(grid, batch)) {
        if (worker < 64) {
            publish_partials(grid, batch, full);
        }
    } else
#endif
    {
        grid.barrier(3);
    }
#ifdef INKLING_TEAM_REDUCE
    if (worker < 64) {
        Reduction task(worker, batch);
        if (task.stop) {
            DataflowBuffer slots(31);
            slots.wait_front(4);
            uint32_t ptr = slots.get_read_ptr();
            // All buffers hold exactly four tiles. Pairs write disjoint
            // face rows and finish before the publisher leaves barrier 4.
            for (unsigned j = 0; j < 8; ++j) {
                unsigned row = ptr + 2 * (j / 2 * 1024 + tile_offset(task.first, j % 2));
                noc_async_write(row, grid.remote(64 + task.head, row), 64);
#ifdef INKLING_LOW_WO
                noc_async_write(row + 1024, grid.remote(64 + task.head, row + 1024), 64);
#endif
            }
            noc_async_write_barrier();
            slots.pop_front(4);
        }
    }
#endif
    if (worker >= 64 && worker < 70) {
        DataflowBuffer(31).wait_front(4);
    }
#ifdef INKLING_FAST_DECODE
    if (!direct) {
        grid.barrier(4);
    }
#else
    DataflowBuffer cb(3);
    cb.reserve_back(24);
    grid.barrier(4);
#endif
    if (grid.rectangles) {
        if (worker >= 64 && worker < 70) {
            broadcast<false>(
                grid.rectangles, DataflowBuffer(31).get_read_ptr(), cb.get_write_ptr() + (worker - 64) * 8192);
        }
    } else {
        for (unsigned h = 0; h < 6; ++h) {
            auto from = grid.remote(64 + h, DataflowBuffer(31).get_read_ptr());
            noc_async_read(from, cb.get_write_ptr() + h * 8192, 8192);
        }
        noc_async_read_barrier();
    }
#ifdef INKLING_FAST_DECODE
    if (direct) {
        auto done = grid;
#ifdef INK_HEAD_ARRIVAL
        done.final_epoch = 3;
#else
        done.final_epoch = 4;
#endif
        done.barrier(done.final_epoch);
    } else {
        grid.barrier(5);
    }
#else
    grid.barrier(5);
#endif
    cb.push_back(24);
    if (worker < 64) {
        DataflowBuffer(28).pop_front(partial_pages);
    } else if (worker < 70) {
        DataflowBuffer(31).pop_front(4);
    }
    release_prologue(worker);
}
}  // namespace ink::attn
