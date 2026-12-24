// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"

void kernel_main() {
    using namespace sparse_dispatch;
    namespace arg = lay::land_arg;
    constexpr uint32_t cb_incoming = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kIncomingCb);
    constexpr uint32_t cb_input = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kInputCb);
    constexpr uint32_t cb_encoded = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kEncodedCb);
    constexpr auto input_args = TensorAccessorArgs<accessor_offset>();
    constexpr auto out_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();

    moe_block_args::load();
    const auto input = TensorAccessor(input_args, moe_block_args::arg(arg::kInput), piece_size * pieces);
    const auto out =
        TensorAccessor(out_args, moe_block_args::arg(arg::kOut), bf16 ? pieces * piece_size : packed_bytes);
    const uint32_t first = moe_block_args::arg(arg::kWorker);
    const uint32_t home = moe_block_args::arg(arg::kHome);
    const uint32_t ports = moe_block_args::arg(arg::kPorts);
    const uint32_t dir = relay::network(first);

    // Reserve the indexed landing area once.
    cb_reserve_back(cb_incoming, incoming_tiles);
    const uint32_t base = get_write_ptr(cb_incoming);
    cb_push_back(cb_incoming, incoming_tiles);
    // Keep only outstanding pages in the active part of the list.
    uint32_t page_order[worker_pages];
    for (uint32_t pass = 0; pass < passes; ++pass) {
        const uint32_t row_offset = pass * pass_rows;
        const uint32_t active_waves = pass + 1 == passes ? total_waves - pass * waves : waves;
        uint32_t pending = worker_pages;
        for (uint32_t j = 0; j < worker_pages; j++) {
            page_order[j] = j;
            for (uint32_t part = 0; part < pieces; ++part) {
                auto* p = last_words(base + (j * pieces + part) * landing_stride);
                for (uint32_t i = 0; i < kNocStreams * kStreamWords; i += kStreamWords) {
                    p[i] = kEmptyWord;
                }
            }
        }
        noc_semaphore_inc(ready_counter(), 1);
        noc_async_atomic_barrier();

        const auto publish = [&](uint32_t i) {
            cb_wait_front(cb_encoded, (i + 1) * pieces * geometry.piece_pages());
            noc_semaphore_inc(wave_counter(i), 1);
        };

        // Keep one wave in flight. Publish the preceding wave while the first
        // piece of the next one is coming from DRAM, then drain the last wave.
        for (uint32_t i = 0; i < active_waves; i++) {
            const uint32_t row = first + relay::kWorkers * i;
            for (uint32_t part = 0; part < pieces; ++part) {
                const uint32_t cb = bf16 ? cb_encoded : cb_input;
                cb_reserve_back(cb, geometry.piece_pages());
                const uint32_t dst = get_write_ptr(cb);
                if (row_offset + row < S) {
                    noc_async_read(input.get_noc_addr(row_offset + row, part * piece_size), dst, piece_size);
                }
                if (i != 0 && part == 0) {
                    publish(i - 1);
                }
                noc_async_read_barrier();
                if constexpr (bf16) {
                    // These words travel after all data on their respective NoC streams.
                    auto* trailer = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + piece_size);
                    for (uint32_t j = 0; j < codec::kCompletionBytes / sizeof(uint32_t); ++j) {
                        trailer[j] = 0;
                    }
                }
                cb_push_back(cb, geometry.piece_pages());
            }
        }
        publish(active_waves - 1);
        noc_async_atomic_barrier();

        constexpr uint32_t stored_piece_bytes = bf16 ? piece_size : wire;
        auto store = [&](uint32_t addr, uint32_t slot) {
            for (uint32_t part = 0; part < pieces; ++part) {
                noc_async_write(
                    addr + part * landing_stride,
                    out.get_noc_addr(row_offset + slot, part * stored_piece_bytes, dir),
                    stored_piece_bytes,
                    dir);
            }
        };
        for (uint32_t wave = 0; wave < active_waves; ++wave) {
            const uint32_t row = first + relay::kWorkers * wave;
            if (row_offset + row < S) {
                store(get_read_ptr(cb_encoded) + wave * pieces * landing_stride, home * S + row);
            }
        }
        bool drained = false;
        for (;;) {
            if (!drained) {
                noc_async_read(relay_counter(), get_semaphore(relay_read_sem), sizeof(uint32_t));
            }
            invalidate_l1_cache();
            for (uint32_t pos = 0; pos < pending;) {
                const uint32_t page = page_order[pos];
                bool complete = true;
                for (uint32_t part = 0; part < pieces; ++part) {
                    complete &= complete_piece(base + (page * pieces + part) * landing_stride);
                }
                if (complete) {
                    const uint32_t slot = (page / waves) * S + first + relay::kWorkers * (page % waves);
                    store(base + page * pieces * landing_stride, slot);
                    page_order[pos] = page_order[--pending];
                } else {
                    ++pos;
                }
            }
            // Include a final scan after all incoming delivery fences.
            if (drained) {
                break;
            }
            // Each pass ends with one fabric flush per link. Reusing the arena also
            // needs one release per local reader after its last forwarding read.
            drained = poll_counter() >= ports * (2 * pass + 1 + (pass + 1 < passes));
        }
        noc_async_write_barrier(dir);
        if (pass + 1 < passes) {
            cb_pop_front(cb_encoded, waves * pieces * geometry.piece_pages());
        }
    }
}
