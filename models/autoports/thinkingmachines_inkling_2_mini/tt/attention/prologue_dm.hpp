// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "shape.hpp"
#include "multicast.hpp"

namespace ink::attn {

struct Grid {
    unsigned worker;
    unsigned coord_offset;
    unsigned sem_base;
    unsigned release_id = sem_base + 1;
    unsigned epoch_base = 0;
    bool last = true;
    unsigned rectangles = 0;
    unsigned final_epoch = 5;
    inline uint64_t remote(unsigned peer, uint32_t address) const {
        const unsigned xy = get_arg_val<uint32_t>(coord_offset + peer);
        return get_noc_addr(xy & 255, xy >> 8, address);
    }
    inline void await(unsigned epoch) const {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(release_id)), epoch_base + epoch);
    }
    // Writer-only arrival. Reader and writer may both observe the monotonic release.
    inline void barrier(unsigned epoch) const {
        unsigned count = get_semaphore(sem_base);
        noc_semaphore_inc(remote(workers - 1, count), 1);
        if (worker == workers - 1) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count), workers * (epoch_base + epoch));
            // Reset before fan-out: a worker leaving the last barrier may immediately reuse count.
            if (last && epoch == final_epoch) {
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count), 0);
            }
            if (rectangles) {
                unsigned flag = get_semaphore(release_id);
                noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), epoch_base + epoch);
                broadcast<true>(rectangles, flag, flag);
            } else {
                for (unsigned i = 0; i < workers; ++i) {
                    noc_semaphore_inc(remote(i, get_semaphore(release_id)), 1);
                }
            }
        }
        await(epoch);
        if (last && epoch == final_epoch) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(release_id)), 0);
        }
    }
};

struct ChunkPositions {
    unsigned start, valid;
    inline void store(uint32_t address) const {
        auto row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
        for (unsigned u = 0; u < 16; ++u) {
            row[u] = u < valid ? start + u : UINT32_MAX;
        }
    }
};
inline void stage_positions(ChunkPositions chunk, uint32_t address, unsigned batch) { chunk.store(address); }
template <typename Index>
inline void stage_positions(const Index& positions, uint32_t address, unsigned batch) {
    noc_async_read(positions.get_noc_addr(0), address, batch > 8 ? 64 : 32);
}

// 1 + 0.1 log((pos + 1)/8192) using log(m)=2 atanh((m-1)/(m+1)).
// Series argument lies in [0,1/3]. Convert to FP32 via its mantissa for 1 <= tau < 2.
inline uint32_t tau_bits(uint32_t pos) {
    if (pos < 8192 || pos == UINT32_MAX) {
        return 0x3f800000;
    }
    unsigned n = pos + 1;
    unsigned exp = 31 - __builtin_clz(n);
#ifdef INK_PRECISE_TAU
    // Q28 atanh, split the numerator into three short divisions so
    // no 64-bit integer division is needed on the dataflow processor.
    // For n <= 2^20 the remainder is always below 2^21.
    const auto base = 1u << exp;
    const auto divisor = n + base;
    const auto a = (n - base) << 12;
    const auto b = (a % divisor) << 10;
    const auto c = (b % divisor) << 6;
    const auto z = ((a / divisor) << 16) + ((b / divisor) << 6) + c / divisor;
    auto product = [](unsigned x, unsigned y) {
        return static_cast<unsigned>((static_cast<uint64_t>(x) * y + (1u << 27)) >> 28);
    };
    const auto square = product(z, z);
    constexpr unsigned unit = 1u << 28;
    unsigned p = unit / 15;
    p = unit / 13 + product(p, square);
    p = unit / 11 + product(p, square);
    p = unit / 9 + product(p, square);
    p = unit / 7 + product(p, square);
    p = unit / 5 + product(p, square);
    p = unit / 3 + product(p, square);
    p = unit + product(p, square);
    unsigned logarithm = (exp - 13) * 186065279u + 2 * product(p, z);
    return 0x3f800000u + (logarithm + 160u) / 320u;
#else
    unsigned mantissa = exp >= 15 ? n >> (exp - 15) : n << (15 - exp);
    unsigned z = ((mantissa - 32768) << 15) / (mantissa + 32768);
    unsigned square = (z * z) >> 15;
    unsigned p = 32768 / 7;
    p = 32768 / 5 + ((p * square) >> 15);
    p = 32768 / 3 + ((p * square) >> 15);
    p = 32768 + ((p * square) >> 15);
    unsigned logarithm = (exp - 13) * 22713 + ((p * z) >> 14);
    return 0x3f800000 + (logarithm * 256 + 5) / 10;
#endif
}

template <typename Coeff, typename Stick, typename Index, typename Pages>
inline void prologue_read(
    const Grid& grid,
    unsigned batch,
    bool full,
    const Coeff& coeff,
    const Stick& raw,
    const Index& positions,
    const Pages& pages,
    bool contiguous = false) {
    if (grid.worker >= ProloguePlan::count) {
        return;
    }
    ProloguePlan plan(grid.worker, batch, contiguous);
    unsigned worker = plan.role;
    DataflowBuffer src(input_cb);
    src.reserve_back(input_tiles);
#ifdef INKLING_PROLOGUE_GROUPS
    if (plan.first >= plan.last) {
        src.push_back(input_tiles);
        return;
    }
#endif
    const auto base = src.get_write_ptr();
    auto a = reinterpret_cast<volatile tt_l1_ptr Inputs*>(base);
    const bool relative = worker >= 6 && worker < 12;
    const bool kv = worker >= 12 && worker < 16;
    const unsigned role = worker - 12;
    const unsigned column = worker < 6 ? 4 * worker
                            : relative ? 48 + (worker - 6) / 2
                            : kv       ? (role < 2 ? 52 : 61) + 4 * (role % 2)
                                       : 24 + 4 * (worker - 16);
    stage_positions(positions, reinterpret_cast<uint32_t>(&a->positions[0]), batch);
    if (worker < 16) {
        for (unsigned j = 0; j < (kv ? 4 : 1); ++j) {
            noc_async_read(coeff.get_noc_addr(worker * 4 + j), reinterpret_cast<uint32_t>(&a->scale[j][0]), 256);
        }
    }
    noc_async_read_barrier();
    if (kv) {
        for (unsigned i = plan.first; i < plan.last; ++i) {
            unsigned pos = a->positions[i];
            if (pos == UINT32_MAX) {
                continue;
            }
            // DRAM reads require the same byte offset modulo 64 in DRAM and in L1.
            unsigned group = (pos / 128) & ~7u;
            unsigned base = group % 16;
            noc_async_read(
                pages.get_noc_addr(contiguous ? 0 : i, group * 4), reinterpret_cast<uint32_t>(&a->pages[i][base]), 32);
            if (group > 0 && (pos / 128) % 8 == 0 && pos % 128 < 3) {
                noc_async_read(
                    pages.get_noc_addr(contiguous ? 0 : i, group * 4 - 32),
                    reinterpret_cast<uint32_t>(&a->pages[i][8 - base]),
                    32);
            }
        }
        noc_async_read_barrier();
        for (unsigned i = plan.first; i < plan.last; ++i) {
            unsigned pos = a->positions[i];
            for (unsigned lag = contiguous ? i + 1 : 1; lag <= 3; ++lag) {
                unsigned dst = reinterpret_cast<uint32_t>(&a->history[i][lag - 1][0]);
                if (pos < lag || pos == UINT32_MAX) {
                    for (unsigned j = 0; j < history_bytes / sizeof(uint32_t); ++j) {
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst)[j] = 0;
                    }
                } else {
                    unsigned page = a->pages[i][((pos - lag) / 128) % 16];
                    noc_async_read(raw.get_noc_addr(state_row(page, role, pos - lag)), dst, history_bytes);
                }
            }
        }
    }
    grid.await(1);
    const auto address = DataflowBuffer(16).get_read_ptr();
    for (unsigned i = plan.first; i < plan.last; ++i) {
#ifdef INK_PREFETCH_LOCAL
        a->tau[i] = full && worker < 12 ? tau_bits(a->positions[i]) : 0x3f800000;
#else
        a->tau[i] = tau_bits(a->positions[i]);
#endif
        for (unsigned j = 0; j < (relative ? 1 : 8); ++j) {
            unsigned half = relative ? worker % 2 : j % 2;
            auto from = grid.remote(column + j / 2, address + tile_offset(i, half) * 4);
            noc_async_read(from, reinterpret_cast<uint32_t>(&a->x[i][j * 16]), 64);
        }
        if (kv && full) {
            auto from = grid.remote(role < 2 ? 60 : 69, address + tile_offset(i, 0) * 4);
            noc_async_read(from, reinterpret_cast<uint32_t>(&a->dynamic[i][0]), 64);
        }
    }
    noc_async_read_barrier();
    src.push_back(input_tiles);
}

template <typename Stick, typename Cache>
inline void prologue_write(
    const Grid& grid, unsigned batch, const Stick& raw, const Cache& kv, bool contiguous = false) {
    unsigned worker = grid.worker;
    if (worker < 70) {
        DataflowBuffer(16).wait_front(1);
    }
    grid.barrier(1);
    if (worker < ProloguePlan::count) {
        ProloguePlan plan(worker, batch, contiguous);
        worker = plan.role;
        DataflowBuffer out(result_cb);
        out.wait_front(result_tiles);
        const auto* y = reinterpret_cast<volatile tt_l1_ptr Output*>(out.get_read_ptr());
        if (worker >= 12 && worker < 16) {
            for (unsigned i = plan.first; i < plan.last; ++i) {
                unsigned pos = y->positions[i];
                if (pos == UINT32_MAX) {
                    continue;
                }
                unsigned page = y->pages[i];
                unsigned head = worker - 12;
                unsigned tile = kv_tile(page, head, pos);
                // Within a chunk only the last write to each ring slot survives. Eliminate WAW races.
                if (!contiguous || i + 3 >= batch || y->positions[i + 3] / 128 != pos / 128) {
                    noc_async_write(
                        reinterpret_cast<uint32_t>(&y->raw[i][0]),
                        raw.get_noc_addr(state_row(page, head, pos)),
                        history_bytes);
                }
                for (unsigned j = 0; j < 8; ++j) {
                    auto dest = kv.get_noc_addr(tile + j / 2, tile_offset(pos, j % 2) * 2);
                    noc_async_write(reinterpret_cast<uint32_t>(&y->y[i][16 * j]), dest, 32);
#ifdef INK_BYTE_KV
                    noc_async_write(
                        reinterpret_cast<uint32_t>(&y->low[i][16 * j]),
                        kv.get_noc_addr(
                            kv_tile(page, head, pos, 1) + j / 4, (j / 2 % 2) * 1024 + tile_offset(pos, j % 2)),
                        16);
#elif defined(INK_PAIRED_ATTN)
                    noc_async_write(
                        reinterpret_cast<uint32_t>(&y->low[i][16 * j]),
                        kv.get_noc_addr(tile + 64 + j / 2, tile_offset(pos, j % 2) * 2),
                        32);
#endif
                }
            }
            noc_async_write_barrier();
        }
    }
    grid.barrier(2);
}

inline void release_prologue(unsigned worker) {
    if (worker < ProloguePlan::count) {
        DataflowBuffer(result_cb).pop_front(result_tiles);
    }
    if (worker < 70) {
        DataflowBuffer(16).pop_front(1);
    }
}
}  // namespace ink::attn
