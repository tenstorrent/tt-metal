// SPDX-License-Identifier: Apache-2.0
#include "../../terminal/prompt_residual.hpp"
#include "../projection/sync.hpp"
#include "../markers.hpp"
#ifdef NEMO_X_STRIPES
#include "../x_stripes.hpp"
#endif
#ifdef NEMO_MIX_BETWEEN
#include "between.hpp"
#endif

#ifndef NEMO_GDP_AHEAD
#define NEMO_GDP_AHEAD 384
#endif

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    stamps.clear_totals(12);
    constexpr uint32_t entry = get_compile_time_arg_val(0), exit = get_compile_time_arg_val(1);
    constexpr uint32_t workers = get_compile_time_arg_val(2), packets = get_compile_time_arg_val(3);
    constexpr auto a = TensorAccessorArgs<4>();
#ifdef NEMO_GDP_INPUT
    static_assert(entry && exit && workers == 32);
    constexpr uint32_t face_row = 64;
#else
    constexpr uint32_t face_row = 32;
#endif
    constexpr uint32_t x_page = 192 * face_row;
    const auto res = TensorAccessor(a, get_arg_val<uint32_t>(0), residual_bytes);
    const auto gamma = TensorAccessor(a, get_arg_val<uint32_t>(1), 6144);
#ifndef NEMO_SKIP_DIAGNOSTICS
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(2), x_page);
    const auto update = TensorAccessor(a, get_arg_val<uint32_t>(3), 6144);
#else
    static_assert(entry && exit && workers == 32);
#endif
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(4), residual_bytes);
    const uint32_t first = get_arg_val<uint32_t>(5), rows = get_arg_val<uint32_t>(6);
    const uint32_t links = get_arg_val<uint32_t>(7);
#ifdef DSA_FIRST_256
    static_assert(entry && exit && workers == 32);
    // The first TP bundle has eight rows per worker. Entry still
    // normalizes twelve rows starting immediately after that bundle.
    constexpr uint32_t prior_rows = 256;
#else
    [[maybe_unused]] const auto prior_rows = rows;
#endif
#ifdef NEMO_ROW_READY
    // CB53 holds one private, cache-line-aligned arrival counter per row.
    // Peer writes cannot start until registration and the global barrier.
    for (uint32_t i = 0; i < 2048; i += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(53) + i, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
#endif
    // Register only after local semaphores and CBs have been installed.
    for (uint32_t j = 0; j < links; ++j) {
        uint32_t xy = get_arg_val<uint32_t>(8 + j);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(5)), 1);
    }
    noc_async_atomic_barrier();
    auto read_res = [&](uint32_t i) {
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(res.get_noc_addr(3 * i + j), get_write_ptr(3) + j * residual_bytes, residual_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
    };
#ifdef NEMO_TILED_X
    const auto tiled = TensorAccessor(a, get_arg_val<uint32_t>(8 + links), 6144);
#endif
    auto load_reduction = [&](uint32_t i) {
#ifdef NEMO_GDP_CADENCE
        if (i % 64 < workers) {
            stamps.wave(3, i);
        }
#endif
#ifdef NEMO_ROW_READY
#ifdef NEMO_GDP_STREAM
        const uint32_t index = i / workers % 16, generation = i / 512;
#else
        const uint32_t index = i / workers, generation = 0;
#endif
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(53) + index * 64);
        stamps.accumulate(14, [&]() { noc_semaphore_wait(ready, (1 + generation) * (1 + 3 * packets)); });
#ifdef NEMO_GDP_CADENCE
        stamps.wave(4 + i % 64 / 32, i);
#endif
        if (i + workers >= prior_rows) {
            stamps.mark(2);
        }
#endif
        cb_reserve_back(4, 12);
        cb_push_back(4, 12);
        read_res(i);
    };
    auto reduce_row = [&](uint32_t i) {
#ifdef NEMO_COMBINE_PIPELINE
        // The rank bundle for row i+2*workers is released only after
        // this row's writes finish. Slot phase is global across panels.
        [[maybe_unused]] const uint32_t offset = ((i / workers) & 1) * 6144;
#else
        load_reduction(i);
        [[maybe_unused]] constexpr uint32_t offset = 0;
#endif
        stamps.accumulate(15, [&]() { cb_wait_front(12, 9); });
#ifndef NEMO_SKIP_DIAGNOSTICS
        noc_async_write(get_write_ptr(13) + offset, update.get_noc_addr(i), 6144);
#endif
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_write(get_read_ptr(12) + j * residual_bytes, out.get_noc_addr(i * 3 + j), residual_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(12, 9);
#ifdef NEMO_GDP_CADENCE
        if (i % 64 >= workers) {
            stamps.wave(6, i);
        }
#endif
#ifdef NEMO_GDP_STREAM
#ifdef NEMO_PROFILE
        const uint32_t interval = rows == 4096 ? 1024 : 512;
        if (i < 4 * interval && i % interval >= interval - 32) {
            stamps.mark(8 + i / interval);
        }
#endif
        if (i % 128 >= 96) {
            for (uint32_t j = 0; j < links; ++j) {
                const uint32_t xy = get_arg_val<uint32_t>(8 + j);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(5)), 1);
            }
            noc_async_atomic_barrier();
        }
#endif
    };
    if constexpr (entry) {
        cb_reserve_back(5, 3);
        noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
        cb_reserve_back(6, 1);
        auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
        for (uint32_t j = 0; j < 512; ++j) {
            s[j] = j % 128 < 8 ? 0x3f803f80 : 0;
        }
        cb_push_back(6, 1);
        noc_async_read_barrier();
        cb_push_back(5, 3);
        auto emit = [&](uint32_t i) {
#ifdef NEMO_PAIR_ENTRY
            // Queue both mixes. The second reserve waits for the first
            // residual's release, before this reader scatters its output.
            static_assert(workers == 32);
            if (i % 64 < workers) {
                read_res(i);
                if (i + workers < rows) {
                    read_res(i + workers);
                }
            }
#elif defined(DSA_NEXT_ENTRY)
            // W1 of window n+1 is independent of the TP output of
            // window n. Exit still reads its original row below.
            read_res(i + prior_rows);
#else
            read_res(i);
#endif
            stamps.accumulate(12, [&]() { cb_wait_front(10, 3); });
#ifndef NEMO_SKIP_DIAGNOSTICS
            noc_async_write(get_read_ptr(10), x.get_noc_addr(i), x_page);
#endif
#ifdef NEMO_GDP_K_BLOCK
            // Consecutive groups of three K tiles live on different helpers.
            // Offset by eight helpers along M for balanced slice reads.
            uint32_t page = i / 32;
            uint32_t dest = get_write_ptr(52) + (page % 16) * x_page + ((i / 16 % 2) * 32 + i % 16) * face_row;
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t j = (r + first) % 32;
#ifdef NEMO_X_STRIPES
                static_assert(workers == 32);
                // Visit one helper per iteration just as in the original
                // loop, but gather each stripe from its own source group.
                const uint32_t xy = get_arg_val<uint32_t>(8 + links + x_helper(j, page, 0));
#else
                const uint32_t xy = get_arg_val<uint32_t>(8 + links + (j + page * 8) % 32);
#endif
                auto dst = get_noc_addr(xy >> 16, xy & 65535, dest);
#ifdef NEMO_STATEFUL_X
                noc_async_write_one_packet_set_state(dst, face_row);
#endif
                for (uint32_t k = 0; k < 3; ++k) {
#ifdef NEMO_X_STRIPES
                    // At 3072 bytes the middle tile straddles the
                    // boundary between stripes at row 16.
                    const uint32_t stripe = NEMO_X_STRIPES == 3 ? k : (k + i / 16 % 2) / 2;
                    const uint32_t group = (j + 32 - 4 * stripe) % 32;
                    const uint32_t src = get_read_ptr(10) + group * 192 + k * 64;
#else
                    uint32_t src = get_read_ptr(10) + (j * 6 + k * 2) * face_row;
#endif
#ifdef NEMO_STATEFUL_X
                    noc_async_write_one_packet_with_state(src, dest + k * 64 * face_row);
                    noc_async_write_one_packet_with_state(src + face_row, dest + (k * 64 + 16) * face_row);
#else
                    noc_async_write(src, dst + k * 64 * face_row, face_row);
                    noc_async_write(src + face_row, dst + (k * 64 + 16) * face_row, face_row);
#endif
                }
            }
#elif defined(NEMO_L1_X)
            noc_async_write(get_read_ptr(10), get_noc_addr(get_write_ptr(52) + (i / workers) * 6144), 6144);
#endif
#ifdef NEMO_TILED_X
            // Three consecutive K tiles share one 6144-byte DRAM page.
            // Each producer owns one complete row of every K tile.
            const uint32_t src = get_read_ptr(10);
            for (uint32_t j = 0; j < 32; ++j) {
                uint64_t dst = tiled.get_noc_addr((i / 32) * 32 + j) + (i / 16 % 2) * 1024 + (i % 16) * 32;
                for (uint32_t k = 0; k < 3; ++k) {
                    noc_async_write(src + j * 192 + k * 64, dst + k * 2048, 32);
                    noc_async_write(src + j * 192 + k * 64 + 32, dst + k * 2048 + 512, 32);
                }
            }
#endif
            noc_async_write_barrier();
#ifdef DSA_TILED_UP
            // CB52 is immutable once written. Release this row to the local BRISC.
            cb_reserve_back(14, 1);
            cb_push_back(14, 1);
#endif
            cb_pop_front(10, 3);
        };
#ifdef NEMO_GDP_PANELS
        static_assert(workers == 32);
        auto emit_panel = [&](uint32_t start) {
#ifdef NEMO_GDP_CADENCE
            stamps.wave(0, start);
#endif
            for (uint32_t i = start + first; i < start + 64 && i < rows; i += workers) {
                emit(i);
            }
#ifdef NEMO_GDP_K_BLOCK
#if defined(NEMO_GDP_STREAM) && defined(NEMO_PROFILE)
            const uint32_t interval = rows == 4096 ? 1024 : 512;
            if (start < 4 * interval && (start + 64) % interval == 0) {
                stamps.mark(4 + start / interval);
            }
#endif
#ifdef NEMO_GDP_CADENCE
            stamps.wave(1, start);
#endif
            stamps.accumulate(13, [&]() {
#ifdef NEMO_ROTATE_HELPER
                // The residual for P is consumed before mixing P+8, so its
                // activation ring slot cannot be reused during a W1 read.
                publish_rotating<6>(8 + links + workers, first, start / 64, 1, start + 64 < rows);
#else
                publish_panel(8 + links + workers, 1 + start / 64);
#endif
            });
#ifdef NEMO_GDP_CADENCE
            stamps.wave(2, start);
#endif
#else
            publish_panel(8 + links, 1 + start / 64);
#endif
        };
#ifdef NEMO_GDP_STREAM
#ifdef NEMO_MIX_BETWEEN
        static_assert(entry && exit && workers == 32 && NEMO_GDP_AHEAD == 384);
        mix_between_rows(
            [&](uint32_t start) {
                if (start == NEMO_GDP_AHEAD) {
                    stamps.mark(1);
                }
                emit_panel(start);
            },
            [](bool) {},
            [&](uint32_t row) { reduce_row(row + first); });
#else
#ifdef NEMO_WAVE128
        // Reuse each normalized 128-row slot only after both of the
        // corresponding down projections have consumed the scan output.
        constexpr uint32_t wave = 128;
#else
        constexpr uint32_t wave = 64;
#endif
        // The compute kernel consumes entry and reduction rows in this order.
        for (uint32_t start = 0; start < NEMO_GDP_AHEAD; start += 64) {
            emit_panel(start);
        }
        stamps.mark(1);
        uint32_t next = first;
        for (uint32_t start = 0; start < rows; start += wave) {
            for (uint32_t i = start + NEMO_GDP_AHEAD; i < start + NEMO_GDP_AHEAD + wave && i < rows; i += 64) {
                emit_panel(i);
            }
#ifdef NEMO_GDP_EXTRA_LAG
            // Match wide.cpp exactly, including the terminal drain.
            const uint32_t published = start > NEMO_GDP_EXTRA_LAG ? start - NEMO_GDP_EXTRA_LAG : 0;
            const uint32_t end = start + wave >= rows ? rows : published;
#else
            const uint32_t end = start + wave >= rows ? rows : start;
#endif
#ifdef NEMO_COMBINE_PIPELINE
            if (next < end) {
                load_reduction(next);
            }
#endif
            for (; next < end; next += workers) {
#ifdef NEMO_COMBINE_PIPELINE
                if (next + workers < end) {
                    load_reduction(next + workers);
                }
#endif
                reduce_row(next);
            }
        }
#endif
#else
        for (uint32_t start = 0; start < rows; start += 64) {
            emit_panel(start);
        }
#endif
#else
        for (uint32_t i = first; i < rows; i += workers) {
            emit(i);
        }
#ifdef NEMO_TILED_X
        signal_next(9 + links);
#else
        signal_next(8 + links);
#endif
#endif
    }
#ifndef NEMO_GDP_STREAM
    stamps.mark(1);
    if constexpr (exit) {
#ifndef NEMO_ROW_READY
        uint32_t count = (rows + workers - first - 1) / workers;
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
        noc_semaphore_wait(ready, count * (1 + 3 * packets));
        stamps.mark(2);
#endif
        for (uint32_t i = first; i < prior_rows; i += workers) {
            reduce_row(i);
        }
    }
#endif
    stamps.mark(3);
    stamps.write(a, 48 + first);
#ifdef NEMO_GDP_CADENCE
    stamps.save_waves(a, first);
#endif
}
