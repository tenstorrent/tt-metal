// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"

void kernel_main() {
    using namespace sparse_dispatch;
    using namespace sparse_dispatch_2d_layout::codec;
    namespace arg = lay::land_arg;
    constexpr uint32_t cb_incoming = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kIncomingCb);
    constexpr uint32_t cb_input = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kInputCb);
    constexpr uint32_t cb_queue = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kQueueCb);
    constexpr uint32_t cb_encoded = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kEncodedCb);
    constexpr uint32_t cb_output = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kOutputCb);
    constexpr uint32_t incoming_tiles = worker_pages * pieces * kIncomingTiles;
    constexpr auto out_args = TensorAccessorArgs<accessor_offset>();

    moe_block_args::load();
    const auto out = TensorAccessor(out_args, moe_block_args::arg(arg::kOut), piece_size * pieces);
    const uint32_t first = moe_block_args::arg(arg::kWorker);
    const uint32_t home = moe_block_args::arg(arg::kHome);
    const uint32_t ports = moe_block_args::arg(arg::kPorts);
    const uint32_t dir = relay::network(first);

    // Reserve the indexed landing area once. The queue signals readiness per page.
    cb_reserve_back(cb_incoming, incoming_tiles);
    const uint32_t base = get_write_ptr(cb_incoming) + kOffset;
    // Unreceived pages occupy the front. Each completed page moves to the
    // back, where we consume it in submission order without rereading popped commands.
    uint32_t page_order[worker_pages];
    uint32_t pending = worker_pages, next_output = worker_pages;
    for (uint32_t j = 0; j < worker_pages; j++) {
        page_order[j] = j;
        for (uint32_t part = 0; part < pieces; ++part) {
            auto p = last_words(base + (j * pieces + part) * kPage);
            for (uint32_t i = 0; i < 16; i += 4) {
                p[i] = kEmptyWord;
            }
        }
    }
    cb_push_back(cb_incoming, incoming_tiles);
    noc_semaphore_inc(relay_counter(), 1);
    noc_async_atomic_barrier();

    const auto publish = [&](uint32_t i) {
        // Ports read the encoded pages in place. Publish a wave only once all
        // pieces have a range flag in the last high halfword.
        cb_wait_front(cb_encoded, (i + 1) * pieces * kRawTiles);
        invalidate_l1_cache();
        for (uint32_t part = 0; part < pieces; ++part) {
            auto flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_read_ptr(cb_encoded) + (i * pieces + part) * kRawPage + kTileBytes + wire);
            uint32_t invalid = 0;
#pragma GCC unroll 8
            for (uint32_t j = 0; j < 32; j++) {
                invalid |= flags[j] & 0xffff0000u;
            }
            flags[31] = (flags[31] & 0xffffu) | invalid;
        }
        noc_semaphore_inc(wave_counter(i), 1);
    };

    // Keep one wave in flight. Publish the preceding wave while the first
    // piece of the next one is coming from DRAM, then drain the last wave.
    for (uint32_t i = 0; i < enc_rows; i++) {
        const uint32_t slot = home * S + sparse_dispatch::prefix + first + relay::kWorkers * i;
        for (uint32_t part = 0; part < pieces; ++part) {
            cb_reserve_back(cb_input, kRawTiles);
            noc_async_read(out.get_noc_addr(slot, part * piece_size), get_write_ptr(cb_input), piece_size);
            if (i != 0 && part == 0) {
                publish(i - 1);
            }
            noc_async_read_barrier();
            cb_push_back(cb_input, kRawTiles);
        }
    }
    publish(enc_rows - 1);
    noc_async_atomic_barrier();

    auto push = [](uint32_t page) {
        cb_reserve_back(cb_queue, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_queue)) = page;
        cb_push_back(cb_queue, 1);
    };
    const auto write_next = [&]() {
        const uint32_t page = page_order[--next_output];
        const uint32_t slot =
            (page / enc_rows) * S + sparse_dispatch::prefix + first + relay::kWorkers * (page % enc_rows);
        for (uint32_t part = 0; part < pieces; ++part) {
            noc_async_write(
                get_read_ptr(cb_output) + part * kRawPage,
                out.get_noc_addr(slot, part * piece_size, dir),
                piece_size,
                dir);
        }
        noc_async_writes_flushed(dir);
        cb_pop_front(cb_output, kRawTiles * pieces);
    };
    bool drained = false;
    for (;;) {
        if (!drained) {
            noc_async_read(relay_counter(), get_semaphore(relay_read_sem), 4);
        }
        invalidate_l1_cache();
        for (uint32_t pos = 0; pos < pending;) {
            const uint32_t page = page_order[pos];
            bool complete = true;
            for (uint32_t part = 0; part < pieces; ++part) {
                complete &= complete_piece(base + (page * pieces + part) * kPage);
            }
            if (complete) {
                push(page);
                page_order[pos] = page_order[--pending];
                page_order[pending] = page;
            } else {
                ++pos;
            }
        }
        while (next_output > pending && cb_pages_available_at_front(cb_output, kRawTiles * pieces)) {
            write_next();
        }
        // Include a final scan after all incoming delivery fences.
        if (drained) {
            break;
        }
        drained = poll_counter() >= relay::kWorkers + ports;
    }
    push(worker_pages);
    while (next_output > pending) {
        cb_wait_front(cb_output, kRawTiles * pieces);
        write_next();
    }
    noc_async_write_barrier(dir);
}
