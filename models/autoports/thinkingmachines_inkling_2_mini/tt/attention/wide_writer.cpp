// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "wide_dm.hpp"

void kernel_main() {
    using namespace ink::attn;
    using namespace ink::attn::wide;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto raw = TensorAccessor(a, get_arg_val<uint32_t>(4));
    const auto kv = TensorAccessor(b, get_arg_val<uint32_t>(5));
    const auto out = TensorAccessor(c, get_arg_val<uint32_t>(6));
#ifdef INKLING_LOW_WO
    constexpr auto low_args = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto low = TensorAccessor(low_args, get_arg_val<uint32_t>(7));
#endif
#ifdef INK_CAPTURE_CONTEXT
    constexpr auto tap_args = TensorAccessorArgs<low_args.next_compile_time_args_offset()>();
    const auto context = TensorAccessor(tap_args, get_arg_val<uint32_t>(8));
#endif
#ifdef INK_KV_WINDOW
    constexpr auto scratch_args = TensorAccessorArgs<low_args.next_compile_time_args_offset()>();
    const auto scratch = TensorAccessor(scratch_args, get_arg_val<uint32_t>(8));
    unsigned ticket = 0;
#endif
    auto p = params();
    DataflowBuffer meta(metadata);
    meta.wait_front(metadata_pages);
    auto state = reinterpret_cast<volatile tt_l1_ptr State*>(meta.get_read_ptr());
#ifdef INKLING_DYNAMIC
    p.start = state->start;
    p.length = state->length;
#ifdef INK_PACK_PROMPTS
    p.starts = state->starts;
#endif
    if (!p.length) {
        meta.pop_front(metadata_pages);
        return;
    }
#endif
    // Every reader has copied the prefix ring before the first worker may overwrite it.
    rendezvous(p.worker, 1);
    for (unsigned task = p.worker; task < p.kv_count(); task += cores) {
        CacheTask t(p, task);
        DataflowBuffer cb(kv_output);
        cb.wait_front(result_tiles);
        auto y = reinterpret_cast<volatile tt_l1_ptr Output*>(cb.get_read_ptr());
        for (unsigned i = t.first; i < t.last; ++i) {
            unsigned pos = p.start + t.row(i);
            unsigned page = state->pages[pos / 128];
            unsigned limit = p.length;
#ifdef INK_PACK_PROMPTS
            if (p.starts) {
                limit = ink::segments::page_end(state->pad, t.row(i));
                if (t.row(i) >= limit) {
                    continue;
                }
            }
#endif
            if (t.row(i) + 3 >= limit || pos % 128 >= 125) {
                noc_async_write(
                    reinterpret_cast<uint32_t>(&y->raw[i][0]),
                    raw.get_noc_addr(state_row(page, t.head, pos)),
                    history_bytes);
            }
#ifdef INK_WIDE_CACHE_ROWS
            // A CacheTask contributes at most eleven positions. Split
            // unaligned tasks at face boundaries, and exclude padding
            // in the last page of every independent prompt.
            if (i != t.first && pos % 16 != 0) {
                continue;
            }
            unsigned rows = t.last - i;
            if (rows > 16 - pos % 16) {
                rows = 16 - pos % 16;
            }
            if (rows > limit - t.row(i)) {
                rows = limit - t.row(i);
            }
            for (unsigned j = 0; j < 8; ++j) {
                unsigned tile = kv_tile(page, t.head, pos) + j / 2;
                const unsigned bank = 2 * j + pos % 16 / 8;
                noc_async_write<512>(
                    reinterpret_cast<uint32_t>(&y->y[bank][pos % 8 * 16]),
                    kv.get_noc_addr(tile, tile_offset(pos, j % 2) * 2),
                    rows * 32);
#ifdef INK_BYTE_KV
                noc_async_write<256>(
                    reinterpret_cast<uint32_t>(&y->low[j][pos % 16 * 8]),
                    kv.get_noc_addr(
                        kv_tile(page, t.head, pos, 1) + j / 4, (j / 2 % 2) * 1024 + tile_offset(pos, j % 2)),
                    rows * 16);
#else
                noc_async_write<512>(
                    reinterpret_cast<uint32_t>(&y->low[bank][pos % 8 * 16]),
                    kv.get_noc_addr(tile + 64, tile_offset(pos, j % 2) * 2),
                    rows * 32);
#endif
            }
#else
            for (unsigned j = 0; j < 8; ++j) {
                unsigned tile = kv_tile(page, t.head, pos) + j / 2;
                noc_async_write(
                    reinterpret_cast<uint32_t>(&y->y[i][j * 16]),
                    kv.get_noc_addr(tile, tile_offset(pos, j % 2) * 2),
                    32);
#ifdef INK_BYTE_KV
                noc_async_write(
                    reinterpret_cast<uint32_t>(&y->low[i][16 * j]),
                    kv.get_noc_addr(
                        kv_tile(page, t.head, pos, 1) + j / 4, (j / 2 % 2) * 1024 + tile_offset(pos, j % 2)),
                    16);
#elif defined(INK_PAIRED_ATTN)
                noc_async_write(
                    reinterpret_cast<uint32_t>(&y->low[i][j * 16]),
                    kv.get_noc_addr(tile + 64, tile_offset(pos, j % 2) * 2),
                    32);
#endif
            }
#endif
        }
        noc_async_write_barrier();
        cb.pop_front(result_tiles);
    }
    rendezvous(p.worker, 2);
    for (unsigned task = p.worker; task < p.q_count(); task += cores) {
#ifdef INK_KV_WINDOW
        for (unsigned round = 0; round < Window::rounds(p, task); ++round) {
            ++ticket;
            auto arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            noc_semaphore_wait_min(arrived, ticket);
            rendezvous(p.worker, 1 + 2 * ticket);
            Window batch(p, Window::newest(p) - round * Window::pages);
            DataflowBuffer expanded(kv_output);
            for (unsigned i = p.worker; i < batch.count; i += cores) {
                expanded.wait_front(result_tiles);
                unsigned dst = Window::destination(batch.page(i), Window::head(i)) + Window::column(i);
                unsigned ptr = expanded.get_read_ptr();
                for (unsigned j = 0; j < Window::tiles; ++j) {
                    noc_async_write(ptr + j * 2048, scratch.get_noc_addr(dst + j), 2048);
                }
                noc_async_write_barrier();
                expanded.pop_front(result_tiles);
            }
            rendezvous(p.worker, 2 + 2 * ticket);
        }
#endif
        QueryTask t(p, task);
        DataflowBuffer cb(gated);
        cb.wait_front(output_tiles);
#ifdef INK_CAPTURE_CONTEXT
        DataflowBuffer tap(26);
        tap.wait_front(4);
#endif
        for (unsigned j = 0; j < 4; ++j) {
            unsigned tile = (t.offset / 32) * 24 + t.head * 4 + j;
            noc_async_write(cb.get_read_ptr() + 2048 * j, out.get_noc_addr(tile), 2048);
#ifdef INK_CAPTURE_CONTEXT
            noc_async_write(tap.get_read_ptr() + 4096 * j, context.get_noc_addr(tile), 4096);
#endif
#ifdef INKLING_LOW_WO
            noc_async_write(cb.get_read_ptr() + 2048 * (4 + j), low.get_noc_addr(tile), 2048);
#endif
        }
        noc_async_write_barrier();
#ifdef INKLING_ROW_STATS
        DataflowBuffer stats(22);
        stats.wait_front(2);
        for (unsigned k = 0; k < 2; ++k) {
            unsigned tile = p.q_count() * 4 + t.offset / 32 * 24 + t.head * 4 + k;
            noc_async_write(stats.get_read_ptr() + k * 2048, out.get_noc_addr(tile), 2048);
        }
        noc_async_write_barrier();
        stats.pop_front(2);
#endif
#ifdef INK_CAPTURE_CONTEXT
        tap.pop_front(4);
#endif
        cb.pop_front(output_tiles);
#ifdef INKLING_PROFILE
        DataflowBuffer measured(23);
        measured.wait_front(1);
        unsigned counter_tile = p.q_count() * 4 + t.offset / 32 * 24 + t.head * 4 + 2;
        noc_async_write(measured.get_read_ptr(), out.get_noc_addr(counter_tile), 2048);
        noc_async_write_barrier();
        measured.pop_front(1);
#endif
    }
    meta.pop_front(metadata_pages);
}
