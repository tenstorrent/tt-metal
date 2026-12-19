// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "wide_dm.hpp"

void kernel_main() {
    using namespace ink::attn;
    using namespace ink::attn::wide;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    constexpr auto e = TensorAccessorArgs<d.next_compile_time_args_offset()>();
    constexpr auto f = TensorAccessorArgs<e.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(4));
    const auto coeff = TensorAccessor(b, get_arg_val<uint32_t>(5));
    const auto raw = TensorAccessor(c, get_arg_val<uint32_t>(6));
    const auto pages = TensorAccessor(d, get_arg_val<uint32_t>(7));
    const auto kv = TensorAccessor(e, get_arg_val<uint32_t>(8));
    const auto profile = TensorAccessor(f, get_arg_val<uint32_t>(9));
#ifdef INK_KV_WINDOW
    constexpr auto g = TensorAccessorArgs<f.next_compile_time_args_offset()>();
    const auto scratch = TensorAccessor(g, get_arg_val<uint32_t>(11));
    unsigned ticket = 0;
#endif
    const Noc noc;
    auto p = params();
    DataflowBuffer meta(metadata);
    meta.reserve_back(metadata_pages);
    auto state = reinterpret_cast<volatile tt_l1_ptr State*>(meta.get_write_ptr());
#ifdef INKLING_DYNAMIC
    // Last eight words of the control row. Match source and destination mod 64 for DRAM.
    DataflowBuffer control(25);
    control.reserve_back(1);
    unsigned width = get_arg_val<uint32_t>(10);
    unsigned offset = width - 8;
    unsigned lane = offset % 16;
    unsigned dst = control.get_write_ptr();
    noc_async_read(pages.get_noc_addr(0, offset * 4), dst + lane * 4, 32);
    noc_async_read_barrier();
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    unsigned capacity = p.length;
    p.start = words[lane + 6];
    p.length = words[lane + 7];
    if (p.length <= capacity - 32 || p.length > capacity || p.start > 1048576 - p.length ||
        p.start + p.length > (width - 16) * 128) {
        p.length = 0;
    }
    state->start = p.start;
    state->length = p.length;
#ifdef INK_PACK_PROMPTS
    p.starts = words[lane + 4];
#ifdef INK_KV_WINDOW
    // Packed requests have a single common cold window. Every worker
    // still enters it once, even if its attention reads just one page.
    if (p.starts &&
        (p.start || p.length > 2048 || p.length % 128 || !(p.starts & 1) || (p.starts >> (p.length / 128)))) {
        p.length = 0;
        state->length = 0;
    }
#endif
    state->starts = p.starts;
    for (unsigned i = 0; i < 4; ++i) {
        state->pad[i] = words[lane + i];
    }
    words[2] = p.starts;
#endif
    words[0] = p.start;
    words[1] = p.length;
    control.push_back(1);
    if (!p.length) {
        meta.push_back(metadata_pages);
        return;
    }
#endif
    unsigned end = p.start + p.length;
    unsigned count = (end + 1023) / 1024 * 8;
    noc_async_read(pages.get_noc_addr(0), meta.get_write_ptr(), count * 4);
    noc_async_read_barrier();
    if (p.worker < 4) {
        for (unsigned lag = 1; lag <= 3; ++lag) {
            auto dst = reinterpret_cast<uint32_t>(&state->previous[p.worker][lag - 1][0]);
            if (p.start >= lag) {
                unsigned pos = p.start - lag;
                auto page = state->pages[pos / 128];
                noc_async_read(raw.get_noc_addr(state_row(page, p.worker, pos)), dst, history_bytes);
            } else {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(dst), history_bytes);
            }
        }
        noc_async_read_barrier();
    }
    meta.push_back(metadata_pages);
    for (unsigned task = p.worker; task < p.kv_count(); task += cores) {
        CacheTask t(p, task);
        DataflowBuffer cb(kv_input);
        cb.reserve_back(input_tiles);
        auto src = reinterpret_cast<volatile tt_l1_ptr Inputs*>(cb.get_write_ptr());
        for (unsigned j = 0; j < 4; ++j) {
            noc_async_read(
                coeff.get_noc_addr((12 + t.head) * 4 + j), reinterpret_cast<uint32_t>(&src->scale[j][0]), 256);
        }
        for (unsigned i = 0; i < t.last; ++i) {
            unsigned row = t.row(i);
            unsigned column = (t.head < 2 ? 52 : 61) + 4 * (t.head % 2);
            src->positions[i] = p.start + row;
            src->pages[i][((p.start + row) / 128) % 16] = state->pages[(p.start + row) / 128];
            for (unsigned j = 0; j < 8; ++j) {
                unsigned tile = (row / 32) * 70 + column + j / 2;
                noc_async_read(
                    x.get_noc_addr(tile, tile_offset(row, j % 2) * 4),
                    reinterpret_cast<uint32_t>(&src->x[i][j * 16]),
                    64);
            }
            if (p.full) {
                unsigned tile = (row / 32) * 70 + (t.head < 2 ? 60 : 69);
                noc_async_read(
                    x.get_noc_addr(tile, tile_offset(row, 0) * 4), reinterpret_cast<uint32_t>(&src->dynamic[i][0]), 64);
            }
#ifdef INK_PACK_PROMPTS
            if (p.starts) {
                // A new request has no lagged values before its first
                // tile. The staging worker need not be the head owner.
                for (unsigned lag = i + 1; lag <= 3; ++lag) {
                    noc.async_write_zeros(
                        CoreLocalMem<uint32_t>(reinterpret_cast<uint32_t>(&src->history[i][lag - 1][0])),
                        history_bytes);
                }
                continue;
            }
#endif
            for (unsigned lag = row + 1; lag <= 3; ++lag) {
                auto addr = reinterpret_cast<uint32_t>(&state->previous[t.head][lag - row - 1][0]);
                noc_async_read(
                    get_noc_addr(addr), reinterpret_cast<uint32_t>(&src->history[i][lag - 1][0]), history_bytes);
            }
        }
        noc_async_read_barrier();
#ifdef INK_PACK_PROMPTS
        if (p.starts) {
            noc.write_zeros_l1_barrier();
        }
#endif
        cb.push_back(input_tiles);
    }
    DataflowBuffer unit(ones);
    unit.reserve_back(1);
    auto identity = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(unit.get_write_ptr());
    for (unsigned j = 0; j < 512; ++j) {
        identity[j] = 0x3f803f80;
    }
    unit.push_back(1);
#ifdef INK_EARLY_QUERY
    if (p.worker >= p.q_count()) {
        wait_for(2);
    }
#else
    wait_for(2);
#endif
#ifdef INKLING_GROUPED
    // All workers in a triple process the same page range, including boundary pages,
    // and reserve the same slot in their double-buffered K and V streams.
    auto remote = [](unsigned i, unsigned addr) {
#ifdef INK_KV_WINDOW
        constexpr unsigned first_peer = 12;
#elif defined(INKLING_DYNAMIC)
        constexpr unsigned first_peer = 11;
#else
        constexpr unsigned first_peer = 10;
#endif
        unsigned xy = get_arg_val<uint32_t>(first_peer + i);
        return get_noc_addr(xy & 255, xy >> 8, addr);
    };
    unsigned epoch = 0;
#ifdef INK_KV_WINDOW
#ifdef INK_SPLIT_PAGES
#error "A window uses semaphore 2, and the shared reader uses 3"
#endif
    unsigned flag = get_semaphore(3);
#else
    unsigned flag = get_semaphore(2);
#endif
    auto counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag);
#ifdef INK_SPLIT_PAGES
    const unsigned owner = p.worker % 3;
    const unsigned done = get_semaphore(3);
    auto received = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done);
#endif
#endif
#ifdef INK_SPLIT_PAGES
    const bool copy_key = owner == 0, copy_value = owner == 1;
#else
    constexpr bool copy_key = true, copy_value = true;
#endif
    for (unsigned task = p.worker; task < p.q_count(); task += cores) {
        QueryTask t(p, task);
        DataflowBuffer q(q_input);
        q.reserve_back(11);
        auto src = reinterpret_cast<volatile tt_l1_ptr QueryData*>(q.get_write_ptr());
        unsigned base = (t.offset / 32) * 70;
        for (unsigned j = 0; j < 4; ++j) {
            noc_async_read(x.get_noc_addr(base + 4 * t.head + j), reinterpret_cast<uint32_t>(&src->q[j][0]), 4096);
            noc_async_read(
                x.get_noc_addr(base + 24 + 4 * t.head + j), reinterpret_cast<uint32_t>(&src->gate[j][0]), 4096);
        }
        noc_async_read(x.get_noc_addr(base + 48 + t.head / 2), reinterpret_cast<uint32_t>(&src->rel[0]), 4096);
        noc_async_read(x.get_noc_addr(base + 51), reinterpret_cast<uint32_t>(&src->sinks[0]), 4096);
        noc_async_read(coeff.get_noc_addr(4 * t.head), reinterpret_cast<uint32_t>(&src->scale[0]), 256);
        noc_async_read(coeff.get_noc_addr(4 * (t.head + 6)), reinterpret_cast<uint32_t>(&src->rel_scale[0]), 256);
        for (unsigned j = 0; j < 32; ++j) {
            src->tau[j] = p.full ? tau_bits(p.start + t.offset + j) : 0x3f800000;
        }
        noc_async_read_barrier();
        q.push_back(11);
        DataflowBuffer bank(profiles);
        bank.reserve_back(32);
        for (unsigned j = 0; j < 32; ++j) {
            noc_async_read(profile.get_noc_addr(1023 - j * 32), bank.get_write_ptr() + j * 2048, 2048);
        }
        noc_async_read_barrier();
        bank.push_back(32);
#ifdef INK_EARLY_QUERY
        // Both inputs are independent of the cache writes. The first
        // KV request still follows the 96-worker publication barrier.
        if (task == p.worker) {
            wait_for(2);
        }
#endif
        DataflowBuffer k(keys), v(values);
        for (unsigned step = 0; step <= t.last - t.first; ++step) {
#ifdef INKLING_FIXED_SPLITS
            unsigned page = t.last - step;
#else
            unsigned page = t.first + step;
#endif
#ifdef INK_KV_WINDOW
            if (Window::begin(p, t, page, step)) {
                ++ticket;
                // All prior reads are complete. The writers rendezvous before
                // overwriting the scratch, then again after publishing it.
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), ticket);
                Window batch(p, page);
                for (unsigned i = p.worker; i < batch.count; i += cores) {
                    unsigned id = state->pages[batch.page(i)], group = Window::head(i);
                    unsigned high = kv_tile(id, group, 0) + Window::column(i);
                    unsigned low = kv_tile(id, group, 0, 1) + Window::column(i) / 2;
                    k.reserve_back(16);
                    unsigned ptr = k.get_write_ptr();
                    for (unsigned j = 0; j < Window::tiles; ++j) {
                        noc_async_read(kv.get_noc_addr(high + j), ptr + j * 2048, 2048);
                    }
                    for (unsigned j = 0; j < Window::tiles / 2; ++j) {
                        noc_async_read(kv.get_noc_addr(low + j), ptr + (Window::tiles + j) * 2048, 2048);
                    }
                    noc_async_read_barrier();
                    k.push_back(16);
                }
#ifdef INK_SHARE_TILED
                if (batch.pad(p.worker)) {
                    k.reserve_back(16);
                    k.push_back(16);
                }
#endif
                wait_for(2 + 2 * ticket);
            }
#endif
            unsigned physical = state->pages[page];
            unsigned head = t.head / 3;
            for (unsigned term = 0; term < kv_terms; ++term) {
                k.reserve_back(16);
                v.reserve_back(16);
#ifdef INKLING_GROUPED
                ++epoch;
#ifdef INK_SPLIT_PAGES
                // K and V have separate owners. Each owner waits for two
                // remote reservations before publishing to either peer.
                if (owner != 0) {
                    noc_semaphore_inc(remote(0, flag), 1);
                }
                if (owner != 1) {
                    noc_semaphore_inc(remote(1, flag), 1);
                }
                if (owner == 2) {
                    noc_semaphore_wait_min(received, 2 * epoch);
                    k.push_back(16);
                    v.push_back(16);
                    continue;
                }
#else
                if (p.worker % 3) {
                    noc_semaphore_inc(remote(0, flag), 1);
                    noc_semaphore_wait_min(counter, epoch);
                    k.push_back(16);
                    v.push_back(16);
                    continue;
                }
#endif
#endif
                for (unsigned tile = 0; tile < 16; ++tile) {
#ifdef INK_SPLIT_PAGES
                    unsigned j = (tile + p.worker / 3 + owner * 4) % 16;
#elif defined(INK_SHARED_PAGES)
                    // One reader per three workers. Stagger the starting bank.
                    unsigned j = (tile + p.worker / 3) % 16;
#else
                    unsigned j = tile;
#endif
#ifdef INK_BYTE_KV
                    if (term) {
#ifdef INK_KV_WINDOW
                        noc_async_read(
                            scratch.get_noc_addr(Window::destination(page, head) + j),
                            k.get_write_ptr() + (j % 4 * 4 + j / 4) * 2048,
                            2048);
                        noc_async_read(
                            scratch.get_noc_addr(Window::destination(page, head + 2) + j),
                            v.get_write_ptr() + j * 2048,
                            2048);
#else
                        if (copy_key) {
                            noc_async_read(
                                kv.get_noc_addr(kv_tile(physical, head, 0, term) + j / 2, (j % 2) * 1024),
                                k.get_write_ptr() + (j % 4 * 4 + j / 4) * 2048,
                                1024);
                        }
                        if (copy_value) {
                            noc_async_read(
                                kv.get_noc_addr(kv_tile(physical, head + 2, 0, term) + j / 2, (j % 2) * 1024),
                                v.get_write_ptr() + j * 2048,
                                1024);
                        }
#endif
                        continue;
                    }
#endif
                    if (copy_key) {
                        noc_async_read(
                            kv.get_noc_addr(kv_tile(physical, head, 0, term) + j),
                            k.get_write_ptr() + (j % 4 * 4 + j / 4) * 2048,
                            2048);
                    }
                    if (copy_value) {
                        noc_async_read(
                            kv.get_noc_addr(kv_tile(physical, head + 2, 0, term) + j),
                            v.get_write_ptr() + j * 2048,
                            2048);
                    }
                }
                noc_async_read_barrier();
                // Masking cannot eliminate a NaN already present in a dot product.
                unsigned limit = end;
#ifdef INK_PACK_PROMPTS
                // Each packed prompt can end part way through its last page.
                // Its unwritten cache rows may still contain nonfinite values.
                if (p.starts) {
                    limit = ink::segments::page_end(state->pad, page * 128);
                }
#endif
#if defined(INK_BYTE_KV) && !defined(INK_KV_WINDOW)
                // Blank high rows force zero low words in the decoder.
                if (!term)
#endif
                    if (page == limit / 128 && limit % 128) {
                        for (unsigned j = (limit % 128) / 32 * 4; j < 16; ++j) {
                            for (unsigned half = 0; half < 4; ++half) {
                                unsigned first = page * 128 + (j / 4) * 32 + (half / 2) * 16;
                                unsigned n = first >= limit ? 0 : limit - first;
                                if (n < 16) {
                                    unsigned offset = half * 512 + n * 32;
                                    if (copy_key) {
                                        noc.async_write_zeros(
                                            CoreLocalMem<uint32_t>(
                                                k.get_write_ptr() + (j % 4 * 4 + j / 4) * 2048 + offset),
                                            (16 - n) * 32);
                                    }
                                    if (copy_value) {
                                        noc.async_write_zeros(
                                            CoreLocalMem<uint32_t>(v.get_write_ptr() + j * 2048 + offset),
                                            (16 - n) * 32);
                                    }
                                }
                            }
                        }
                        noc.write_zeros_l1_barrier();
                    }
#ifdef INKLING_GROUPED
                noc_semaphore_wait_min(counter, 2 * epoch);
#ifdef INK_SPLIT_PAGES
                const unsigned src = owner ? v.get_write_ptr() : k.get_write_ptr();
                noc_async_write(src, remote(1 - owner, src), 32768);
                noc_async_write(src, remote(2, src), 32768);
                noc_async_write_barrier();
                noc_semaphore_inc(remote(1 - owner, done), 1);
                noc_semaphore_inc(remote(2, done), 1);
                noc_semaphore_wait_min(received, epoch);
#else
                for (unsigned i = 1; i <= 2; ++i) {
                    noc_async_write(k.get_write_ptr(), remote(i, k.get_write_ptr()), 32768);
                    noc_async_write(v.get_write_ptr(), remote(i, v.get_write_ptr()), 32768);
                }
                noc_async_write_barrier();
                for (unsigned i = 1; i <= 2; ++i) {
                    noc_semaphore_inc(remote(i, flag), 1);
                }
#endif
#endif
                k.push_back(16);
                v.push_back(16);
            }
        }
    }
}
