// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "fabric.hpp"
#include "attention_prefill_dataflow.hpp"

inline uint64_t prefill_peer(uint32_t core, uint32_t offset) {
#if PREFILL_WORKERS == 110 && KV_LANES > 1
    constexpr uint32_t xy[] = {
        get_compile_time_arg_val(0),
        get_compile_time_arg_val(1),
        get_compile_time_arg_val(2),
        get_compile_time_arg_val(3),
        get_compile_time_arg_val(4),
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),
        get_compile_time_arg_val(10)};
    return get_noc_addr(xy[core % 11] & 255, xy[core / 11] >> 8, offset);
#else
    return peer_addr(core, offset);
#endif
}

inline void prefill_barrier(uint32_t core) {
    if constexpr (cascade_prefill::worker_count == 100) {
        barrier(core);
    } else {
        constexpr uint32_t peers = cascade_prefill::worker_count - 1;
        auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        if (core == 0) {
            noc_semaphore_wait(arrived, peers);
            noc_semaphore_set(arrived, 0);
            noc_semaphore_set(ready, 1);
            noc_semaphore_set_multicast(get_semaphore(1), grid_addr(get_semaphore(1)), peers);
            noc_async_write_barrier();
        } else {
            const uint32_t lo = get_arg_val<uint32_t>(6);
            noc_semaphore_inc(get_noc_addr(lo & 255, lo >> 8, get_semaphore(0)), 1);
            noc_semaphore_wait(ready, 1);
            noc_semaphore_set(ready, 0);
        }
    }
}

void kernel_main() {
    using namespace cascade_prefill;
    const auto core = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> qkv = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 2048};
    const InterleavedAddrGen<true> k = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 2048};
    const InterleavedAddrGen<true> v = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 2048};
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 128};
    const InterleavedAddrGen<true> table = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 32768};
#ifdef SPLIT_KEY
#ifdef SPLIT_VALUE
    constexpr uint32_t append_tiles = 16;
    const InterleavedAddrGen<true> vlow = {.bank_base_address = get_arg_val<uint32_t>(11), .page_size = 2048};
#else
    constexpr uint32_t append_tiles = 12;
#endif
    const InterleavedAddrGen<true> low = {.bank_base_address = get_arg_val<uint32_t>(10), .page_size = 2048};
#else
    constexpr uint32_t append_tiles = 8;
#endif
    const auto info = get_write_ptr(0);
    const auto map_base = get_write_ptr(1);
    cb_reserve_back(0, 1);
    noc_async_read_page(0, meta, info);
    noc_async_read_barrier();
    const auto start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info)[1];
    const uint32_t valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info)[2];
    const uint32_t dynamic = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info)[6];
    const uint32_t capacity = get_arg_val<uint32_t>(9);
    const uint32_t length = valid_length(capacity, valid, dynamic);
    const auto pages = (start + length + 127) / 128;
    noc_async_read(table.get_noc_addr(0), map_base, ((pages + 15) / 16) * 64);
    noc_async_read_barrier();
    auto* map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_base);
    const uint32_t buf = get_write_ptr(2);
    for (uint32_t row = core * 32; row < length; row += worker_count * 32) {
        const uint32_t first = start + row;
        const uint32_t rows = minimum(length - row, 32);
        for (uint32_t i = 0; i < append_tiles; ++i) {
            const uint32_t col = i < 8 ? 32 + i : 64 + i;
            noc_async_read_page(row / 32 * cascade_query::stride + col, qkv, buf + i * 2048);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < append_tiles; ++i) {
#ifdef SPLIT_VALUE
            const auto& cache = i < 4 ? k : i < 8 ? v : i < 12 ? low : vlow;
#elif defined(SPLIT_KEY)
            const auto& cache = i < 4 ? k : i < 8 ? v : low;
#else
            const auto& cache = i < 4 ? k : v;
#endif
            const uint32_t src = buf + i * 2048;
            if (rows == 32 && first % 32 == 0) {
                const uint32_t tile = map[first / 128] * 16 + first % 128 / 32 * 4 + i % 4;
                noc_async_write_page(tile, cache, src);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t p = first + r;
                    const uint32_t tile = map[p / 128] * 16 + p % 128 / 32 * 4 + i % 4;
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc_async_write(src + half_row(r, h), cache.get_noc_addr(tile, half_row(p % 32, h)), 32);
                    }
                }
            }
        }
        noc_async_write_barrier();
    }
    if constexpr (lanes > 1 && !serial) {
        for (uint32_t level = 0; level < 5; ++level) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(22) + level * 32), 0);
        }
    }
    prefill_barrier(core);
#ifndef GQA_PV_PIPELINE
    cb_push_back(0, 1);
#endif

    // The output projection always reads the full traced capacity.
    // Erase inactive whole tiles while the active queries are computing.
#ifdef SPLIT_GQA_POST
    constexpr uint32_t planes = 2;
#else
    constexpr uint32_t planes = 1;
#endif
    const bool tail = capacity >= 128 && length < capacity;
    if (tail) {
        const uint32_t first_tile = ((length + 31) / 32) * 32 * planes + core;
        if (first_tile < capacity * planes) {
            zero_after(buf, 0);
            noc_async_read_barrier();
            for (uint32_t tile = first_tile; tile < capacity * planes; tile += worker_count) {
                noc_async_write_page(tile, out, buf);
            }
            noc_async_write_barrier();
        }
    }

#ifdef GQA_PV_PIPELINE
    // The active reader waits on this signal before publishing its
    // first Q tile. Only now may compute take over all of CB2.
    cb_push_back(0, 1);
#endif
    const bool solo = single_page(start, length);
    const uint32_t total = solo ? ((length + 31) / 32) * 8 : count(length);
    const uint32_t groups = solo ? 1 : lanes;
    const uint32_t local_heads = solo ? 1 : heads;
    for (uint32_t work = first_work(core); (serial || core < wave) && work < (serial ? 1 : work_limit(total, groups));
         work += next_work) {
        const uint32_t i = work / groups;
        const uint32_t lane = work % groups;
#ifdef GQA_V_WRITER
        {
            // With split K the reader streams two 32 KiB operands per
            // page. Use the other NoC for V. Serial tail cores execute
            // one writer iteration covering all of their logical lanes.
            const uint32_t item = work_item(core, i, total);
            const uint32_t row = solo ? item / 8 * 32 : first_row(item);
            const uint32_t first = start + row;
            const uint32_t end = start + minimum(solo ? row + 32 : end_row(item), length);
            const uint32_t streams = active(first);
            for (uint32_t l = lane; l < (serial ? streams : lane + 1) && l < streams; ++l) {
                for (uint32_t page = l; page * 128 < end; page += streams) {
                    cb_reserve_back(6, cascade_query::value_tiles);
                    const uint32_t vb = get_write_ptr(6);
                    const uint32_t base = map[page] * 16;
                    for (uint32_t j = 0; j < 16; ++j) {
                        noc_async_read_page(base + j, v, vb + j * 2048);
#ifdef SPLIT_VALUE
                        noc_async_read_page(base + j, vlow, vb + (16 + j) * 2048);
#endif
                    }
                    noc_async_read_barrier();
                    if (page * 128 + 128 > start + length) {
                        for (uint32_t j = 0; j < 16; ++j) {
                            const uint32_t off = page * 128 + j / 4 * 32;
                            zero_after(vb + j * 2048, start + length > off ? start + length - off : 0);
#ifdef SPLIT_VALUE
                            zero_after(vb + (16 + j) * 2048, start + length > off ? start + length - off : 0);
#endif
                        }
                        noc_async_read_barrier();
                    }
                    cb_push_back(6, cascade_query::value_tiles);
                }
            }
        }
#endif
        if (lanes > 1 && !serial && !solo) {
            const uint32_t row = first_row(work_item(core, i, total));
            const uint32_t n = active(start + row);
            const uint32_t pages = (start + minimum(end_row(work_item(core, i, total)), length) + 127) / 128;
            if (lane >= n) {
                continue;
            }
            for (uint32_t stride = 1, level = 0; stride < n; stride *= 2, ++level) {
                const uint32_t signal = get_write_ptr(22) + level * 32;
                if (lane & stride) {
                    cb_wait_front(21, 1);
                    noc_semaphore_inc(prefill_peer(core - stride, signal), 1);
                    cb_pop_front(21, 1);
                    if (total * lanes > wave) {
                        // The parent has consumed this child's entire online
                        // state before it can be recycled in the next wave.
                        auto* ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(22) + 128);
                        noc_semaphore_wait(ack, 1);
                        noc_semaphore_set(ack, 0);
                        cb_reserve_back(23, 1);
                        cb_push_back(23, 1);
                    }
                    break;
                }
                const uint32_t child = lane + stride;
                if (child < n) {
                    // The state alternates banks for every page and merge.
                    uint32_t steps = 1 + (pages - 1 - child) / n;
                    for (uint32_t s = 1; s < stride && child + s < n; s *= 2) {
                        ++steps;
                    }
                    const uint32_t state = steps % 2 ? 13 : 10;
                    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal), 1);
                    cb_reserve_back(17, heads);
                    cb_reserve_back(18, heads);
                    cb_reserve_back(19, heads * 4);
                    noc_async_read(prefill_peer(core + stride, get_read_ptr(state)), get_write_ptr(17), heads * 4096);
                    noc_async_read(
                        prefill_peer(core + stride, get_read_ptr(state + 1)), get_write_ptr(18), heads * 4096);
                    noc_async_read(
                        prefill_peer(core + stride, get_read_ptr(state + 2)), get_write_ptr(19), 4 * heads * 4096);
                    noc_async_read_barrier();
                    if (total * lanes > wave) {
                        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal), 0);
                        noc_semaphore_inc(prefill_peer(core + stride, get_write_ptr(22) + 128), 1);
                    }
                    cb_push_back(17, heads);
                    cb_push_back(18, heads);
                    cb_push_back(19, heads * 4);
                }
            }
            if (lane) {
                continue;
            }
        }
        cb_wait_front(8, local_heads * 4 * planes);
        const auto src = get_read_ptr(8);
        const uint32_t tile = work_item(core, i, total) * local_heads * 4;
        const uint32_t valid_tiles = minimum(local_heads * 4, ((length + 31) / 32) * 32 - tile);
        if (tail && (length % 32) && tile / 32 == length / 32) {
            for (uint32_t j = 0; j < valid_tiles * planes; ++j) {
                zero_after(src + j * 2048, length % 32);
            }
            noc_async_read_barrier();
        }
        for (uint32_t j = 0; j < valid_tiles; ++j) {
            // The post projection reads all high tiles of each row,
            // then the corresponding low tiles at offset 32.
            for (uint32_t p = 0; p < planes; ++p) {
                const uint32_t target = ((tile + j) / 32 * planes + p) * 32 + (tile + j) % 32;
                noc_async_write_page(target, out, src + (j * planes + p) * 2048);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(8, local_heads * 4 * planes);
    }
    if constexpr (lanes > 1) {
        prefill_barrier(core);
    }
}
