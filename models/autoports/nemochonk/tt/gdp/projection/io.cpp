// SPDX-License-Identifier: Apache-2.0
#include "sync.hpp"
#include "cache.hpp"
#include "../markers.hpp"
#ifdef NEMO_X_STRIPES
#include "../x_stripes.hpp"
#endif
#ifdef NEMO_LOCAL_W2
#include "../connection/local_w2.hpp"
#endif

// Grouping describes DRAM pages only. One GDP row spans six 784-element
// groups, so the two halves of a tile can land on different pages.
void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    stamps.clear_totals(13);
#ifdef NEMO_W1_STALLS
    for (uint32_t i = 116; i < 121; ++i) {
        stamps.data[i] = 0;
    }
#define W1_TIMER(slot, op) stamps.accumulate(116 + slot, [&]() { op; })
#else
#define W1_TIMER(slot, op) op
#endif
    constexpr uint32_t nominal = get_compile_time_arg_val(0), k_down = get_compile_time_arg_val(1);
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t first = get_compile_time_arg_val(4), stop = get_compile_time_arg_val(5);
    constexpr uint32_t groups = get_compile_time_arg_val(7), proj_width = get_compile_time_arg_val(8);
    constexpr auto args = TensorAccessorArgs<9>();
    const uint32_t index = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
#ifdef NEMO_HELPER_DOWN
    constexpr uint32_t input = 15;
    static_assert(first == 1 && stop == 2 && down == 3 && k_down == 12);
#ifdef NEMO_LOCAL_W2
    const uint32_t local_base = local_w2_base();
#endif
    cb_reserve_back(19, 36);
    auto w = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(2));
    noc_async_read(w + get_arg_val<uint32_t>(4), get_write_ptr(19), 36 * 2048);
    noc_async_read_barrier();
    cb_push_back(19, 36);
#elif defined(NEMO_L1_GATE)
    constexpr uint32_t input = 3;
#endif
    uint32_t sync = 6;
#ifdef NEMO_L1_X
    const uint32_t helpers = get_arg_val<uint32_t>(6);
    sync += 1 + helpers;
#endif
#ifdef NEMO_L1_GATE
    const uint32_t scan_xy = sync;
    sync += 6;
#endif
#ifdef NEMO_WAVE_PULL_X
    const bool pull_x = get_arg_val<uint32_t>(sync++) != 0;
#endif
#ifdef NEMO_NEIGHBOR_X
    const uint32_t peer = get_arg_val<uint32_t>(sync++);
    const uint32_t arrival = get_semaphore(1);
    auto peer_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival);
#ifdef NEMO_DIRECTED_X
    const uint32_t target = get_arg_val<uint32_t>(sync++);
    const uint64_t notify = get_noc_addr(target >> 16, target & 65535, arrival);
#else
    const uint64_t notify = get_noc_addr(peer >> 16, peer & 65535, arrival);
#endif
#if defined(NEMO_PUBLISH_X) || defined(NEMO_HEAD_READY)
#ifdef NEMO_PUBLISH_X
    // An early publication from the predecessor must never substitute
    // for the successor acknowledging its final read of our first slot.
    const uint32_t retired = get_semaphore(2);
#else
    // Without a global barrier, even the last cached slice must remain
    // available to the successor. Keep that credit separate from arrivals.
    const uint32_t retired = get_semaphore(6);
#endif
    auto released = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(retired);
    const uint64_t ack = get_noc_addr(peer >> 16, peer & 65535, retired);
    constexpr uint32_t posted = 1;
#elif defined(NEMO_DIRECTED_X)
    const uint64_t ack = get_noc_addr(peer >> 16, peer & 65535, arrival);
    // An acknowledgment from the successor can arrive before the last
    // predecessor payload. It must not count as a published slice.
    constexpr uint32_t posted = 2;
#else
    [[maybe_unused]] const uint64_t ack = notify;
    constexpr uint32_t posted = 1;
#endif
#ifdef NEMO_AHEAD_X
    static_assert(NEMO_NEIGHBOR_X == 2 && first == 0 && stop == 1);
#ifndef NEMO_OVERLAP_X
#ifdef NEMO_JOINT_X
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
#endif
#ifdef NEMO_PUBLISH_X
    uint32_t prefetched = 0;
#else
    bool prefetched = false;
#endif
    const auto entry_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(sync)));
#endif
#endif
#if defined(NEMO_ROTATE_W1) || (defined(NEMO_AHEAD_X) && !defined(NEMO_HEAD_READY) && !defined(NEMO_PUBLISH_X))
    constexpr uint32_t notifications = 4 * posted + 1;  // four X blocks and a final read acknowledgment
#else
    [[maybe_unused]] constexpr uint32_t notifications = 4;
#endif
#endif
#ifdef NEMO_WAVE_W1
    static_assert(first == 0 && stop == 1 && up == 4 && NEMO_GDP_K_BLOCK == 2 && NEMO_WAVE_W1 <= 2);
    uint32_t prefetched = 0;
    const auto entry_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(sync)));
#endif
    for (uint32_t pass = first; pass < stop; ++pass) {
#ifdef NEMO_GDP_K_BLOCK
#ifdef NEMO_SHORT_W2
        static_assert(first == 1 && stop == 2 && k_down == 12 && down == 3);
        constexpr uint32_t m = 1;
#else
        const uint32_t m = pass ? 2 : NEMO_GDP_K_BLOCK;
#endif
#else
        constexpr uint32_t m = nominal;
#endif
#ifndef NEMO_GDP_K_BLOCK
        // The blocked projections fetch both activation streams directly from L1.
        const uint32_t kgroups = pass ? groups : 1;
        const uint32_t ktiles = pass ? k_down : 96;
        const uint32_t src_page = ktiles * 64 / kgroups;
        const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + pass * 2), src_page);
#endif
        const uint32_t ngroups = pass ? 1 : groups;
        const uint32_t cols = pass ? down : up;
        [[maybe_unused]] const uint32_t dst_page = pass ? 6144 : proj_width * 2 / ngroups;
#ifdef NEMO_LOCAL_W2
        (void)args;
#elif !defined(NEMO_DIRECT_W1)
        const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(3 + pass * 2), dst_page);
#else
        static_assert(first == 0 && stop == 1 && groups == 6 && proj_width == 6 * 784);
        (void)args;
#endif
        const uint32_t event = 1 + pass * 6;
#ifdef NEMO_GDP_PANELS
        static_assert(nominal == 2);
#ifdef NEMO_GDP_EDGES
        constexpr bool pipeline_both = true;
#else
        constexpr bool pipeline_both = false;
#endif
#ifdef NEMO_PANEL_DETAIL
#ifdef NEMO_WAVE_W1
        // Five fields × 64 waves use the same 320 words as the long
        // panel timeline. The next start supplies the barrier exit.
        static_assert(NEMO_PANEL_DETAIL == 32);
        constexpr uint32_t panels = 64;
#else
        constexpr uint32_t panels = NEMO_PANEL_DETAIL;
#endif
        stamps.mark(Markers::detail);
#endif
        if (pass || pipeline_both) {
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
            static_assert(first == 1 && stop == 2);
            stamps.wave(0, 0);
#endif
#ifdef NEMO_SHORT_W2
            await_panel(sync, 1);
#else
            await_panel(sync, m / 2);
#endif
        } else
#endif
        {
            await_input(sync);
        }
        stamps.mark(event);
        for (uint32_t start = 0; start < rows; start += m * 32) {
#ifdef NEMO_GDP_PANELS
#ifdef NEMO_PANEL_DETAIL
            const uint32_t panel = start / (32 * NEMO_GDP_K_BLOCK);
            if (start) {
                stamps.mark(Markers::detail + panel);
            }
#endif
            if ((pass || pipeline_both) && start) {
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
                stamps.wave(0, start);
#endif
#ifdef NEMO_SHORT_W2
                stamps.accumulate(13, [&]() { await_panel(sync, 1 + start / 32); });
#else
                const uint32_t last = start / 64 + m / 2;
                stamps.accumulate(13, [&]() { await_panel(sync, last * 64 <= rows ? last : (rows + 63) / 64); });
#endif
            }
#endif
#ifdef NEMO_PANEL_DETAIL
            stamps.mark(Markers::detail + panels + panel);
#endif
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
            stamps.wave(1, start);
#endif
#ifdef NEMO_TILED_X
            if (pass == 0) {
                cb_reserve_back(2, m * 96);
                for (uint32_t j = 0; j < m * 32; ++j) {
                    noc_async_read(src.get_noc_addr(start + j), get_write_ptr(2) + j * 6144, 6144);
                }
                noc_async_read_barrier();
                cb_push_back(2, m * 96);
            } else
#elif defined(NEMO_L1_GATE)
            if (pass) {
#ifdef NEMO_GDP_WIDE_GATE
                static_assert(input == 15 && first == 1);
                constexpr uint32_t page_bytes = 8192;
#else
                constexpr uint32_t page_bytes = 4096;
                cb_reserve_back(input, m * k_down);
#endif
                for (uint32_t i = 0; i < m && start + i * 32 < rows; ++i) {
#ifdef NEMO_GDP_WIDE_GATE
                    // Reuse the original 48 KiB W2 input space for one
                    // FP32 tile row. CB17 still holds both output rows.
                    cb_reserve_back(input, k_down);
                    const uint32_t offset = 0;
#else
                    const uint32_t offset = i * 6;
#endif
                    for (uint32_t j = 0; j < 6; ++j) {
                        uint32_t h = (j + index) % 6;
                        uint32_t xy = get_arg_val<uint32_t>(scan_xy + h);
                        uint32_t off = get_write_ptr(52) + ((start / 32 + i) % 24) * page_bytes;
                        auto addr = get_noc_addr(xy >> 16, xy & 65535, off);
                        noc_async_read(addr, get_write_ptr(input) + (offset + h) * page_bytes, page_bytes);
                    }
#ifdef NEMO_GDP_WIDE_GATE
                    noc_async_read_barrier();
                    cb_push_back(input, k_down);
#endif
                }
#ifndef NEMO_GDP_WIDE_GATE
                noc_async_read_barrier();
                cb_push_back(input, m * k_down);
#endif
            } else
#endif
#ifdef NEMO_GDP_K_BLOCK
            {
#ifdef NEMO_CACHE_X
                // The local CB52 pointer is also the remote address of
                // every helper's X ring. Its full-panel push wraps to base.
                constexpr uint32_t slices = 16;
                const auto cache_base = get_write_ptr(52);
                auto fetch_x = [&](uint32_t row, uint32_t block, uint32_t dst, bool wait = true) {
                    for (uint32_t r = 0; r < slices; ++r) {
                        const uint32_t i = (index + r) % slices;
                        const uint32_t page = row / 32 + i / 4;
                        if (page * 32 >= rows) {
                            continue;
                        }
                        const uint32_t helper = (block * 4 + i % 4 + page * 8) % 32;
                        const uint32_t xy = get_arg_val<uint32_t>(7 + helper);
                        auto addr = get_noc_addr(xy >> 16, xy & 65535, cache_base + (page % 16) * 6144);
                        noc_async_read(addr, dst + i * 6144, 6144);
                    }
                    if (wait) {
                        noc_async_read_barrier();
                    }
                };
#ifdef NEMO_NEIGHBOR_X
                const auto cache_tail = get_write_ptr(18);
#ifdef NEMO_HEAD_READY
                if (start) {
                    W1_TIMER(2, noc_semaphore_wait_min(released, start / 128));
                }
#elif defined(NEMO_ROTATE_W1)
                if (start) {
                    noc_semaphore_wait_min(peer_ready, start / 128 * notifications);
                }
#endif
#endif
                for (uint32_t col = 0; col < up; col += columns_per_slice) {
#ifdef NEMO_GDP_CADENCE
                    static_assert(up == 4 && columns_per_slice == 2 && NEMO_PANEL_DETAIL == 32);
                    if (col) {
                        stamps.mark(384 + panel);
                    }
#endif
#if defined(NEMO_NEIGHBOR_X) && NEMO_NEIGHBOR_X == 1
                    if (col == 2) {
                        noc_semaphore_wait_min(peer_ready, 1 + start / 128);
                    }
#endif
                    for (uint32_t step = 0; step < 8; ++step) {
#ifdef NEMO_GDP_CADENCE
                        if (!col && (step == 1 || step == 2)) {
                            stamps.mark(320 + (step - 1) * 32 + panel);
                        }
#endif
#if defined(NEMO_NEIGHBOR_X) && NEMO_NEIGHBOR_X >= 2
                        // Mode 3 starts both peers on block 0 directly from
                        // the helpers. Other pairs cache their own half first.
                        // Each CB still receives its K slices in order.
                        const bool direct = NEMO_NEIGHBOR_X == 3 && !col && step < 2;
                        const uint32_t block = direct ? step : step ^ (index % 2);
#else
                        const uint32_t block = step;
#endif
                        const uint32_t cb = activation_slot(cache_position(block, index % 2));
                        if (col && cb != 2) {
                            continue;
                        }
#ifdef NEMO_OVERLAP_X
                        if (start && !col && step < 2) {
                            // The previous panel has already filled both K0 and K1.
                            continue;
                        }
#elif defined(NEMO_PUBLISH_X)
                        if (!col && step < prefetched) {
                            continue;
                        }
#elif defined(NEMO_AHEAD_X)
                        if (!col && !step && prefetched) {
                            // This is the normal publication point. Never let
                            // early loads count towards the prior peer barrier.
                            prefetched = false;
                            cb_push_back(cb, 3 * slices);
                            W1_TIMER(4, {
                                noc_semaphore_inc(notify, posted);
                                noc_async_atomic_barrier();
                            });
                            continue;
                        }
#endif
                        W1_TIMER(0, cb_reserve_back(cb, 3 * slices));
                        const auto dst = get_write_ptr(cb);
#ifdef NEMO_NEIGHBOR_X
                        const bool from_peer = col || NEMO_NEIGHBOR_X == 2 || (NEMO_NEIGHBOR_X == 3 && block);
                        if (cb == 2 && from_peer) {
                            constexpr uint32_t bytes = slices * 6144;
                            uint32_t offset = block < 2 ? cache_base : cache_tail + (block / 2 - 1) * bytes;
                            const uint32_t threshold = start / 128 * notifications + (block / 2 + 1) * posted;
#ifdef NEMO_JOINT_X
                            if (!col && step < 7) {
                                // Steps 1, 3 and 5 always feed CB2. The next locally
                                // owned slice can fill CB18 independently. Retire the
                                // tagged transfer first to release its consumer early.
                                const uint32_t owned = (step + 1) ^ (index % 2);
                                W1_TIMER(0, cb_reserve_back(18, 3 * slices));
                                auto helper_read = [&]() {
                                    W1_TIMER(1, fetch_x(start, owned, get_write_ptr(18), false));
                                };
                                auto partner_read = [&]() {
                                    W1_TIMER(2, noc_semaphore_wait_min(peer_ready, threshold));
                                    W1_TIMER(
                                        3, noc_async_read(get_noc_addr(peer >> 16, peer & 65535, offset), dst, bytes));
                                };
                                auto helper_done = [&]() {
                                    cb_push_back(18, 3 * slices);
                                    W1_TIMER(4, {
                                        noc_semaphore_inc(notify, posted);
                                        noc_async_atomic_barrier();
                                    });
                                };
                                noc_async_read_set_trid(1);
                                if (NEMO_JOINT_X == 2 || (NEMO_JOINT_X == 3 && !(index % 2))) {
                                    helper_read();
                                    noc_async_read_set_trid(0);
                                    partner_read();
                                    W1_TIMER(1, noc_async_read_barrier_with_trid(1));
                                    helper_done();
                                    W1_TIMER(3, noc_async_read_barrier());
                                    cb_push_back(2, 3 * slices);
                                } else {
                                    partner_read();
                                    noc_async_read_set_trid(0);
                                    helper_read();
                                    W1_TIMER(3, noc_async_read_barrier_with_trid(1));
                                    cb_push_back(2, 3 * slices);
                                    W1_TIMER(1, noc_async_read_barrier());
                                    helper_done();
                                }
                                ++step;
                                continue;
                            }
#endif
                            if (!col) {
                                W1_TIMER(2, noc_semaphore_wait_min(peer_ready, threshold));
                            }
                            W1_TIMER(3, {
                                noc_async_read(get_noc_addr(peer >> 16, peer & 65535, offset), dst, bytes);
                                noc_async_read_barrier();
                            });
                            cb_push_back(cb, 3 * slices);
#ifdef NEMO_AHEAD_X
#ifdef NEMO_HEAD_READY
                            const bool release = block >= 6;
#else
                            const bool release = block < 2;
#endif
                            if (release && col + columns_per_slice >= up) {
                                noc_semaphore_inc(ack, 1);
                                noc_async_atomic_barrier();
                            }
#endif
                            continue;
                        }
#endif
#ifdef NEMO_TWIN_X
                        if (!col) {
                            // Exactly one of these slices lives in CB2.
                            // Read from all 32 helpers before waiting.
                            const uint32_t other = activation_slot(cache_position(block + 1, index % 2));
                            cb_reserve_back(other, 3 * slices);
                            const auto dst2 = get_write_ptr(other);
                            for (uint32_t r = 0; r < 2 * slices; ++r) {
                                const uint32_t j = (index + r) % (2 * slices);
                                const uint32_t i = j / 2, page = start / 32 + i / 4;
                                if (page * 32 >= rows) {
                                    continue;
                                }
                                const uint32_t helper = ((block + j % 2) * 4 + i % 4 + page * 8) % 32;
                                const uint32_t xy = get_arg_val<uint32_t>(7 + helper);
                                auto addr = get_noc_addr(xy >> 16, xy & 65535, cache_base + (page % 16) * 6144);
                                noc_async_read(addr, (j % 2 ? dst2 : dst) + i * 6144, 6144);
                            }
                            noc_async_read_barrier();
                            cb_push_back(cb, 3 * slices);
                            cb_push_back(other, 3 * slices);
                            ++block;
                            continue;
                        }
#endif
                        W1_TIMER(1, fetch_x(start, block, dst));
                        cb_push_back(cb, 3 * slices);
#ifdef NEMO_NEIGHBOR_X
                        if (cb != 2 && (block >= 6 || NEMO_NEIGHBOR_X >= 2)) {
                            W1_TIMER(4, {
                                noc_semaphore_inc(notify, posted);
                                noc_async_atomic_barrier();
                            });
                        }
#endif
                    }
                }
#ifdef NEMO_AHEAD_X
#ifdef NEMO_GDP_CADENCE
                stamps.mark(416 + panel);
#endif
                const uint32_t next = start + 128;
                const uint32_t required = next + 128 <= rows ? next / 64 + 2 : (rows + 63) / 64;
#ifdef NEMO_OVERLAP_X
                if (next < rows) {
                    // Entry is at least 384 rows ahead of consumption. The
                    // next pair is independent of this panel's output write.
                    await_panel(sync, required);
                    const uint32_t previous = next / 128 * notifications;
                    noc_semaphore_wait_min(peer_ready, previous);
                    cb_reserve_back(52, 3 * slices);
                    fetch_x(next, index % 2, cache_base);
                    cb_push_back(52, 3 * slices);
                    noc_semaphore_inc(notify, 1);
                    noc_async_atomic_barrier();
                    cb_reserve_back(2, 3 * slices);
                    noc_semaphore_wait_min(peer_ready, previous + 1);
                    noc_async_read(get_noc_addr(peer >> 16, peer & 65535, cache_base), get_write_ptr(2), slices * 6144);
                    noc_async_read_barrier();
                    cb_push_back(2, 3 * slices);
                }
#elif defined(NEMO_PUBLISH_X)
                // Skip any speculative operation that would delay the normal
                // release. Step 0 is our owned slice on both cache parities.
                prefetched = 0;
                if (next < rows && *entry_ready >= required && *released >= next / 128 &&
                    cb_pages_reservable_at_back(52, 3 * slices)) {
                    cb_reserve_back(52, 3 * slices);
                    W1_TIMER(1, fetch_x(next, index % 2, cache_base));
                    cb_push_back(52, 3 * slices);
                    W1_TIMER(4, {
                        noc_semaphore_inc(notify, posted);
                        noc_async_atomic_barrier();
                    });
                    prefetched = 1;
                    if (NEMO_PUBLISH_X == 3 && *peer_ready >= next / 128 * notifications + posted &&
                        cb_pages_reservable_at_back(2, 3 * slices)) {
                        cb_reserve_back(2, 3 * slices);
                        W1_TIMER(3, {
                            noc_async_read(
                                get_noc_addr(peer >> 16, peer & 65535, cache_base), get_write_ptr(2), slices * 6144);
                            noc_async_read_barrier();
                        });
                        cb_push_back(2, 3 * slices);
                        prefetched = 2;
                    }
                }
#else
#ifdef NEMO_HEAD_READY
                auto reuse_ready = [&]() { return *released >= next / 128; };
#else
                auto reuse_ready = [&]() { return *peer_ready >= next / 128 * notifications; };
#endif
                if (next < rows && *entry_ready >= required && reuse_ready()) {
                    // The peer has finished all reads of the first slot. Its
                    // owner pops it directly after the final local multiply.
                    W1_TIMER(0, cb_reserve_back(52, 3 * slices));
                    W1_TIMER(1, fetch_x(next, index % 2, cache_base));
                    prefetched = true;
                }
#endif
#endif
#ifdef NEMO_ROTATE_W1
                if (start + 128 < rows) {
                    // Our partner may recycle its cache as soon as its local
                    // computation completes and this acknowledgment arrives.
                    noc_semaphore_inc(notify, 1);
                    noc_async_atomic_barrier();
                }
#endif
#else
#ifdef NEMO_ORDERED_K
                cb_reserve_back(2, 192);
#endif
#ifdef NEMO_WAVE_W1
                // Offer the next K0/K1 to compute while the current result
                // is still being packed. Never block publication on entry.
                const uint32_t first_block = prefetched;
                prefetched = 0;
#ifdef NEMO_WAVE_PULL_X
                // On resident readers the weight RISC can stream the
                // next panel independently of output and notification.
                const uint32_t limit = pull_x ? 0 : 8 + NEMO_WAVE_W1;
#elif defined(NEMO_WAVE_K2)
                // A fourth slot keeps the last live slice and up to
                // three from the next wave. Entry readiness is checked
                // before every future read, including the third.
                static_assert(NEMO_WAVE_W1 == 2);
                constexpr uint32_t limit = 11;
#else
                constexpr uint32_t limit = 8 + NEMO_WAVE_W1;
#endif
                for (uint32_t step = first_block; step < limit; ++step) {
                    if (step >= 8) {
                        // Two-panel launches count all helper arrivals per byte.
                        // A single streaming leader instead sends one credit per panel.
                        const uint32_t required =
                            rows == 128 ? get_arg_val<uint32_t>(sync + 1) * 0x01010000u : start / 64 + 2;
                        if (start + 64 >= rows || *entry_ready < required) {
                            break;
                        }
                        ++prefetched;
                    }
                    const uint32_t block = step % 8;
                    const uint32_t row = start + (step / 8) * 64;
#else
                for (uint32_t block = 0; block < 8; ++block) {
                    const uint32_t row = start;
#endif
                    constexpr uint32_t slices = 4 * NEMO_GDP_K_BLOCK;
#ifndef NEMO_ORDERED_K
                    cb_reserve_back(2, 3 * slices);
#endif
#ifdef NEMO_X_STRIPES
                    static_assert(slices == 8 && first == 0 && stop == 1);
                    // Reassemble the original CB2 directly. Each packet
                    // in this burst touches a different helper.
                    for (uint32_t r = 0; r < slices * NEMO_X_STRIPES; ++r) {
                        const uint32_t i = (index + r) % (slices * NEMO_X_STRIPES);
                        const uint32_t line = i / NEMO_X_STRIPES;
                        const uint32_t stripe = i % NEMO_X_STRIPES;
                        const uint32_t page = row / 32 + line / 4;
                        const uint32_t helper = x_helper(block * 4 + line % 4, page, stripe);
                        const uint32_t xy = get_arg_val<uint32_t>(7 + helper);
                        const uint32_t src = get_write_ptr(52) + (page % 16) * 6144 + stripe * x_stripe_bytes;
                        noc_async_read(
                            get_noc_addr(xy >> 16, xy & 65535, src),
                            get_write_ptr(2) + i * x_stripe_bytes,
                            x_stripe_bytes);
                    }
#else
                    for (uint32_t r = 0; r < slices; ++r) {
                        uint32_t i = (index + r) % slices;
                        uint32_t page = row / 32 + i / 4;
                        if (page * 32 >= rows) {
                            continue;
                        }
                        uint32_t helper = (block * 4 + i % 4 + page * 8) % 32;
                        uint32_t xy = get_arg_val<uint32_t>(7 + helper);
#ifdef NEMO_GDP_INPUT
                        static_assert(slices == 8 && first == 0 && stop == 1);
                        constexpr uint32_t x_page = 12288;
#else
                        constexpr uint32_t x_page = 6144;
#endif
                        auto addr = get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(52) + (page % 16) * x_page);
#ifdef NEMO_ORDERED_K
                        // Consecutive groups of 3 K tiles per M row.
                        const uint32_t dst = (i / 4) * 32 + 4 * block + i % 4;
#else
                        const uint32_t dst = i;
#endif
                        noc_async_read(addr, get_write_ptr(2) + dst * x_page, x_page);
                    }
#endif
#ifndef NEMO_ORDERED_K
                    noc_async_read_barrier();
                    cb_push_back(2, 3 * slices);
#endif
                }
#ifdef NEMO_ORDERED_K
                noc_async_read_barrier();
                cb_push_back(2, 192);
#endif
#endif
            }
#else
                for (uint32_t i = 0; i < m; ++i) {
                    cb_reserve_back(0, ktiles);
                    uint32_t p = get_write_ptr(0);
#ifdef NEMO_L1_X
                    if (pass == 0) {
                        // Rotate source order to spread simultaneous reads over all helpers.
                        for (uint32_t j = 0; j < 32; ++j) {
                            uint32_t t = (index + j) % 32;
                            uint32_t row = start + i * 32 + t;
                            if (row >= rows) {
                                continue;
                            }
                            uint32_t xy = get_arg_val<uint32_t>(7 + row % helpers);
                            auto addr = get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(52) + (row / helpers) * 6144);
                            noc_async_read(addr, p + t * 6144, 6144);
                        }
                    } else
#endif
                        for (uint32_t t = 0; t < 32 && start + i * 32 + t < rows; ++t) {
                            for (uint32_t g = 0; g < kgroups; ++g) {
                                auto address = src.get_noc_addr((start + i * 32 + t) * kgroups + g);
                                noc_async_read(address, p, src_page);
                                p += src_page;
                            }
                        }
                    // Padded rows are independent GEMM rows and never published.
                    noc_async_read_barrier();
                    cb_push_back(0, ktiles);
                }
#endif
            if (!start) {
                stamps.mark(event + 1);
            }
#ifdef NEMO_PACK_STRIPES
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
            stamps.wave(2, start);
#endif
#ifdef NEMO_PANEL_DETAIL
            stamps.mark(Markers::detail + 2 * panels + panel);
#endif
            // Usually all 5 tiles of an input projection land in one DRAM
            // page. Split only the stripes that straddle a head boundary.
            const uint32_t stripe = pass ? 17 : 16;
            const uint32_t bytes = cols * 64;
#ifndef NEMO_LOCAL_W2
            const uint32_t page = index * bytes / dst_page;
            const uint32_t off = index * bytes % dst_page;
            const uint32_t span = dst_page - off < bytes ? dst_page - off : bytes;
#endif
#ifdef NEMO_PAIR_PUBLISH
            static_assert(first == 0 && stop == 1 && NEMO_GDP_K_BLOCK == 4);
#endif
#if defined(NEMO_PAIR_PUBLISH) || defined(NEMO_WAVE_W1)
            cb_wait_front(stripe, m * cols);
            const uint32_t line_stride = 32 * bytes;
#else
            // Pop each tile row separately, so the read pointer advances.
            [[maybe_unused]] constexpr uint32_t line_stride = 0;
#endif
            for (uint32_t i = 0; i < m; ++i) {
#if !defined(NEMO_PAIR_PUBLISH) && !defined(NEMO_WAVE_W1)
                stamps.accumulate(14, [&]() { cb_wait_front(stripe, cols); });
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
                stamps.wave(3 + i, start);
#endif
#endif
#ifdef NEMO_PANEL_DETAIL
                if (!i) {
                    stamps.mark(Markers::detail + 3 * panels + panel);
                }
#endif
                if (!start && !i) {
                    stamps.mark(event + 2);
                }
#ifdef NEMO_LOCAL_W2
                // Entry lead plus reduction lag is seven panels. All
                // helpers retire n before entry for n+8, hence before
                // any W2 writer can see the scan output for n+8.
                // Rotate writes so simultaneous stripes use distinct ports.
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t j = (index + t) % 32;
                    const auto row = local_w2_row(local_base, start + 32 * i + j);
                    noc_async_write_one_packet(get_read_ptr(stripe) + j * bytes, row + index * bytes, bytes);
                }
#elif defined(NEMO_DIRECT_W1)
                for (uint32_t j = 0; j < 32 && start + i * 32 + j < rows && page < ngroups; j += 8) {
                    const uint32_t row = start + i * 32 + j;
                    const uint32_t slot = row / 8;
                    const uint32_t receiver = sync + 4 + slot % NEMO_DIRECT_W1 * 6 + page;
                    const uint32_t dst = get_write_ptr(52) + w1_offset(slot);
                    const uint32_t src = get_read_ptr(stripe) + i * line_stride + j * bytes;
#ifdef NEMO_W1_PACKETS
                    static_assert(up == 4);
                    // Seven 8x256 B stripes cover one 1568 B head. The two
                    // adjacent preparers each receive the full boundary stripe.
                    auto send = [&](uint32_t id, uint32_t head) {
                        const uint32_t xy = get_arg_val<uint32_t>(id);
                        const uint32_t addr = dst + (index - 6 * head) * 2048;
                        noc_async_write_one_packet(src, get_noc_addr(xy >> 16, xy & 65535, addr), 2048);
                    };
                    send(receiver, page);
                    if (span < bytes && page + 1 < ngroups) {
                        send(receiver + 1, page + 1);
                    }
#else
#ifdef NEMO_W1_EDGES
                    static_assert(up == 4 && NEMO_WAVE_W1 == 2);
                    // Heads are 6*256+32 bytes apart. Stripes 6*h and
                    // 6*h+6 cover the edges. Send each as one packet.
                    if (index % 6 == 0) {
                        const uint32_t a = get_write_ptr(52) + edge_offset(slot);
                        auto packet = [&](uint32_t id, uint32_t edge) {
                            const uint32_t xy = get_arg_val<uint32_t>(id);
                            noc_async_write_one_packet(src, get_noc_addr(xy >> 16, xy & 65535, a + edge), 2048);
                        };
                        packet(receiver, index ? 2048 : 0);
                        if (index && page + 1 < ngroups) {
                            packet(receiver + 1, 0);
                        }
                        continue;
                    }
#endif
                    // The unpublished rows of a ragged final chunk are padding.
                    auto send = [&](uint32_t id, uint32_t begin, uint32_t delta, uint32_t width) {
                        const uint32_t xy = get_arg_val<uint32_t>(id);
                        noc_async_write_one_packet_set_state(get_noc_addr(xy >> 16, xy & 65535, dst), width);
                        for (uint32_t r = 0; r < 8; ++r) {
                            noc_async_write_one_packet_with_state(src + begin + r * bytes, dst + delta + r * 1568);
                        }
                    };
                    send(receiver, 0, off, span);
                    if (span < bytes && page + 1 < ngroups) {
                        send(receiver + 1, span, 0, bytes - span);
                    }
#endif
                }
#else
                for (uint32_t t = 0; t < 32 && start + i * 32 + t < rows && page < ngroups; ++t) {
                    uint32_t line = (start + i * 32 + t) * ngroups + page;
                    uint32_t p = get_read_ptr(stripe) + i * line_stride + t * bytes;
                    noc_async_write(p, dest.get_noc_addr(line) + off, span);
                    if (span < bytes && page + 1 < ngroups) {
                        noc_async_write(p + span, dest.get_noc_addr(line + 1), bytes - span);
                    }
                }
#endif
#if !defined(NEMO_PAIR_PUBLISH) && !defined(NEMO_WAVE_W1)
                noc_async_write_barrier();
                cb_pop_front(stripe, cols);
#endif
            }
#if defined(NEMO_PAIR_PUBLISH) || defined(NEMO_WAVE_W1)
            noc_async_write_barrier();
            cb_pop_front(stripe, m * cols);
#endif
#else
            for (uint32_t c = 0; c < cols; ++c) {
                cb_wait_front(16, m);
                if (!start && !c) {
                    stamps.mark(event + 2);
                }
                for (uint32_t half = 0; half < 2; ++half) {
                    uint32_t off = (index * cols + c) * 64 + half * 32;
                    uint32_t page = off / dst_page;
                    if (page >= ngroups) {
                        continue;
                    }
                    uint32_t offset = off % dst_page;
                    for (uint32_t t = 0; t < m * 32 && start + t < rows; ++t) {
                        uint32_t p = get_read_ptr(16) + (t / 16) * 1024 + half * 512 + (t % 16) * 32;
                        noc_async_write(p, dest.get_noc_addr((start + t) * ngroups + page) + offset, 32);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(16, m);
            }
#endif
            if (!start) {
                stamps.mark(event + 3);
            }
#ifdef NEMO_GDP_EDGES
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
            stamps.wave(5, start);
#endif
#if defined(NEMO_GDP_STREAM) && defined(NEMO_PROFILE)
            // Streamed projections have disjoint workers. Sample every
            // quarter in the event slots belonging to the other pass.
            const uint32_t interval = rows == 4096 ? 1024 : 512;
            if (start < 4 * interval && (start + 32 * m) % interval == 0) {
                stamps.mark((pass ? 1 : 7) + start / interval);
            }
#endif
            // The non-streaming path can share one semaphore across passes.
#ifdef NEMO_PANEL_DETAIL
            stamps.mark(Markers::detail + 4 * panels + panel);
#endif
#ifdef NEMO_HEAD_READY
            static_assert(up == 4 && groups == 6 && first == 0 && stop == 1);
            publish_head(sync, start / head_rows, page, span < bytes);
#elif defined(NEMO_PAIR_PUBLISH)
            const uint32_t units = start + 64 < rows ? 2 : 1;
#ifdef NEMO_ROTATE_W1
            publish_rotating(sync, index, start / 128, units, start + 128 < rows);
#else
            publish_panel(sync, units + start / 64, 0, units);
#endif
#else
            stamps.accumulate(15, [&]() {
#ifdef NEMO_ROLLING_W1
                static_assert(first == 0 && stop == 1 && NEMO_GDP_K_BLOCK == 2);
                publish_rotating<6>(sync, index, start / 64, 1, start + 64 < rows);
#elif defined(NEMO_ROTATE_HELPER)
                // W2 uses semaphore 7 on the helper cores.
                publish_rotating<7>(sync, index, start / 64, 1, start + 64 < rows);
#elif defined(NEMO_SHORT_W2)
                    // All 32 writes were fenced before the stripe was popped.
                    publish_panel(sync, 1 + start / 32);
#else
                publish_panel(sync, 1 + start / 64, pass * ((rows + 63) / 64));
#endif
            });
#ifdef NEMO_GDP_K_BLOCK
            if (!pass && m == 4 && start + 64 < rows) {
                publish_panel(sync, 2 + start / 64);
            }
#endif
#endif
#if defined(NEMO_PANEL_DETAIL) && !defined(NEMO_WAVE_W1)
            stamps.mark(Markers::detail + 5 * panels + panel);
#endif
#if defined(NEMO_GDP_CADENCE) && defined(NEMO_HELPER_DOWN)
            stamps.wave(6, start);
#endif
#elif defined(NEMO_GDP_PANELS)
            if (!pass) {
                publish_panel(sync, 1 + start / 64);
            }
#endif
        }
        stamps.mark(event + 4);
#ifdef NEMO_GDP_PANELS
        if (!pass || pipeline_both) {
            const uint32_t peers = peer_args(sync);
            sync = peers + 2 + get_arg_val<uint32_t>(peers + 1);
            stamps.mark(event + 5);
            continue;
        }
#endif
        signal_next(sync);
        stamps.mark(event + 5);
        sync += 4 + get_arg_val<uint32_t>(sync + 3);
    }
#ifdef NEMO_HELPER_DOWN
    stamps.write(args, index + 96);
#ifdef NEMO_GDP_CADENCE
    stamps.save_waves(args, 32 + index);
#endif
#else
    stamps.write(args, index);
#ifdef NEMO_PANEL_DETAIL
    constexpr uint32_t pages = 6 * NEMO_PANEL_DETAIL / 16;
    stamps.write(args, Markers::w1_page + index * pages, Markers::detail / 16, pages);
#ifdef NEMO_GDP_CADENCE
    stamps.write(args, NEMO_GDP_CADENCE + 68 * 28 + 8 * index, 320 / 16, 8);
#endif
#ifdef NEMO_W1_STALLS
    stamps.write(args, Markers::stalls_page + index, 7, 1);
#endif
#endif
#endif
}
