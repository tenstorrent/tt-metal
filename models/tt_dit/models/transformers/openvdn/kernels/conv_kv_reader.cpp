// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for conv_kv_compute.cpp (fused k / v conv features, see there for the work split and the layout).
//
// This core owns tile rows a .. a + n - 1 of NG channel groups (from g0) of one head of k or v, for every frame. Per
// frame it reads its own tiles from DRAM, face by face, into the frame slot's half planes (L = channels 0-15, R =
// 16-31 of a group, token-major, 32 B a token; window tile row i = frame tile row a - 3 + i), tells its neighbours
// (the cores holding rows a - 3 .. a + n + 2 of the same stream) that frame f is in place, waits for theirs, and
// copies the rows it needs from their planes: the 5x5 stencil reaches 86 tokens either side. Window tokens outside the
// frame (and the pad rows past S) are zero from the initial fill and never written. Then it tells the neighbours it
// has read their frame f (they may refill that slot 3 frames later) and hands the slot to the compute kernel.
//
// Planes CB: 4 KB units; plane (slot, group i, half) = PU units from unit ((slot NG + i) 2 + half) PU, slots 0..2;
// the units after the planes hold the compute kernel's ring.
// Semaphores, one per neighbour offset k (-3..3, the neighbour's place in the stream's core order): READY counts that
// neighbour's frames in place, DONE the frames it has read from us (cumulative, never reset).
//
// Compile-time args: frames, c_tiles (channel tiles of x), S, NG, PU, then the tensor accessor args of x, w.
// Runtime args: x address, w address, head, g0, a, n, first tile row of frame 0, frame stride in tile rows,
// neighbour count, then per neighbour: offset k, noc x, noc y, its first row, its row count.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_planes = 1;
constexpr uint32_t cb_w = 2;
constexpr uint32_t cb_frame = 3;
constexpr uint32_t SEM_READY = 0;  // ids 0..5
constexpr uint32_t SEM_DONE = 6;   // ids 6..11
constexpr uint32_t SLOTS = 3;
constexpr uint32_t UNIT = 4096;
constexpr uint32_t TOKEN_BYTES = 32;
constexpr uint32_t ROW_BYTES = 32 * TOKEN_BYTES;  // one tile row of a half plane
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t HALO = 3;  // tile rows either side
constexpr uint32_t MAX_NEIGHBOURS = 6;
}  // namespace

void kernel_main() {
    constexpr uint32_t frames = get_compile_time_arg_val(0);
    constexpr uint32_t c_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t S = get_compile_time_arg_val(2);
    constexpr uint32_t NG = get_compile_time_arg_val(3);
    constexpr uint32_t PU = get_compile_time_arg_val(4);
    constexpr uint32_t ZERO_UNITS = get_compile_time_arg_val(5);  // the whole planes CB, zeroed once
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t g0 = get_arg_val<uint32_t>(3);
    const uint32_t a = get_arg_val<uint32_t>(4);
    const uint32_t n = get_arg_val<uint32_t>(5);
    const uint32_t row_tile0 = get_arg_val<uint32_t>(6);
    const uint32_t stride_tiles = get_arg_val<uint32_t>(7);
    // Timing experiment (wrong results): DEBUG bit 2 drops the neighbour exchange.
    constexpr uint32_t DEBUG = get_compile_time_arg_val(6);
    const uint32_t n_nb = (DEBUG & 4) ? 0 : get_arg_val<uint32_t>(8);
    int32_t nb_k[MAX_NEIGHBOURS];
    uint32_t nb_x[MAX_NEIGHBOURS], nb_y[MAX_NEIGHBOURS], nb_a[MAX_NEIGHBOURS], nb_n[MAX_NEIGHBOURS];
    for (uint32_t i = 0; i < n_nb; ++i) {
        nb_k[i] = static_cast<int32_t>(get_arg_val<uint32_t>(9 + 5 * i));
        nb_x[i] = get_arg_val<uint32_t>(10 + 5 * i);
        nb_y[i] = get_arg_val<uint32_t>(11 + 5 * i);
        nb_a[i] = get_arg_val<uint32_t>(12 + 5 * i);
        nb_n[i] = get_arg_val<uint32_t>(13 + 5 * i);
    }

    const auto x = TensorAccessor(x_args, x_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const uint32_t planes = get_write_ptr(cb_planes);
    // A sum over neighbours could be met by a fast one while a slow one is a frame behind: one semaphore each.
    // Neighbour k's signals land in our semaphore sem_index(k); ours land in its sem_index(-k).
    const auto sem_index = [](int32_t k) -> uint32_t { return static_cast<uint32_t>(k < 0 ? k + 3 : k + 2); };
    uint32_t my_ready[MAX_NEIGHBOURS], my_done[MAX_NEIGHBOURS], their_ready[MAX_NEIGHBOURS], their_done[MAX_NEIGHBOURS];
    for (uint32_t i = 0; i < n_nb; ++i) {
        my_ready[i] = get_semaphore(SEM_READY + sem_index(nb_k[i]));
        my_done[i] = get_semaphore(SEM_DONE + sem_index(nb_k[i]));
        their_ready[i] = get_semaphore(SEM_READY + sem_index(-nb_k[i]));
        their_done[i] = get_semaphore(SEM_DONE + sem_index(-nb_k[i]));
    }
    // Plane address of window tile row i of (slot, group, half).
    const auto plane = [&](uint32_t slot, uint32_t gi, uint32_t half, uint32_t i) {
        return planes + ((slot * NG + gi) * 2 + half) * PU * UNIT + i * ROW_BYTES;
    };

    cb_reserve_back(cb_w, NG);
    const uint32_t w_l1 = get_write_ptr(cb_w);
    for (uint32_t gi = 0; gi < NG; ++gi) {
        noc_async_read(w.get_noc_addr(head * 4 + g0 + gi), w_l1 + gi * TILE_BYTES, TILE_BYTES);
    }
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t p = planes; p < planes + ZERO_UNITS * UNIT; p += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, p, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, NG);

    for (uint32_t f = 0; f < frames; ++f) {
        const uint32_t slot = f % SLOTS;
        {
            DeviceZoneScopedN("RD-SLOT");
            cb_reserve_back(cb_frame, 1);
            if (f >= SLOTS) {
                for (uint32_t i = 0; i < n_nb; ++i) {
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_done[i]), f - SLOTS + 1);
                }
            }
        }
        {
        DeviceZoneScopedN("RD-DRAM");
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t row = a + r;
            const uint32_t tile_row = row_tile0 + f * stride_tiles + row;
            // Faces 2 and 3 (tile rows 16..31) only where they hold tokens < S.
            const bool lower_half = 32 * row + 16 < S;
            for (uint32_t gi = 0; gi < NG; ++gi) {
                const uint32_t page = tile_row * c_tiles + head * 4 + g0 + gi;
                const uint32_t l = plane(slot, gi, 0, r + HALO);
                const uint32_t rr = plane(slot, gi, 1, r + HALO);
                noc_async_read(x.get_noc_addr(page, 0 * FACE_BYTES), l, FACE_BYTES);
                noc_async_read(x.get_noc_addr(page, 1 * FACE_BYTES), rr, FACE_BYTES);
                if (lower_half) {
                    noc_async_read(x.get_noc_addr(page, 2 * FACE_BYTES), l + FACE_BYTES, FACE_BYTES);
                    noc_async_read(x.get_noc_addr(page, 3 * FACE_BYTES), rr + FACE_BYTES, FACE_BYTES);
                }
            }
        }
        noc_async_read_barrier();
        }
        {
            DeviceZoneScopedN("RD-READY");
            for (uint32_t i = 0; i < n_nb; ++i) {
                noc_semaphore_inc(get_noc_addr(nb_x[i], nb_y[i], their_ready[i]), 1);
            }
            for (uint32_t i = 0; i < n_nb; ++i) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_ready[i]), f + 1);
            }
        }
        DeviceZoneScopedN("RD-HALO");
        for (uint32_t i = 0; i < n_nb; ++i) {
            // Rows of the neighbour inside our window [a - 3, a + n + 3).
            const int32_t lo_win = static_cast<int32_t>(a) - static_cast<int32_t>(HALO);
            const int32_t hi_win = static_cast<int32_t>(a + n + HALO);
            const int32_t lo = static_cast<int32_t>(nb_a[i]) > lo_win ? static_cast<int32_t>(nb_a[i]) : lo_win;
            const int32_t hi_nb = static_cast<int32_t>(nb_a[i] + nb_n[i]);
            const int32_t hi = hi_nb < hi_win ? hi_nb : hi_win;
            for (int32_t row = lo; row < hi; ++row) {
                const uint32_t mine = static_cast<uint32_t>(row - lo_win);
                const uint32_t theirs = static_cast<uint32_t>(row - static_cast<int32_t>(nb_a[i]) + HALO);
                for (uint32_t gi = 0; gi < NG; ++gi) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        noc_async_read(
                            get_noc_addr(nb_x[i], nb_y[i], plane(slot, gi, half, theirs)),
                            plane(slot, gi, half, mine),
                            ROW_BYTES);
                    }
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n_nb; ++i) {
            noc_semaphore_inc(get_noc_addr(nb_x[i], nb_y[i], their_done[i]), 1);
        }
        cb_push_back(cb_frame, 1);
    }
    noc_async_atomic_barrier();
}
