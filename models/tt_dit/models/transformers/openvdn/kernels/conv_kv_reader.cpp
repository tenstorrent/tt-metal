// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader for conv_kv_compute.cpp (fused k / v conv features, see there for the work split and the layout).
//
// This core owns tile rows a .. a + n - 1 of NG channel groups (from g0) of one head of k or v, for every frame. Per
// frame it reads its own tiles from DRAM, face by face, into the frame slot's half planes (L = channels 0-15, R =
// 16-31 of a group, token-major, 32 B a token; window tile row i = frame tile row a - 3 + i) and writes the rows its
// neighbours (the cores whose rows are within 3 tile rows of ours, same stream) need into their planes: the 5x5
// stencil reaches 86 tokens either side. Window tokens outside the frame (and the pad rows past S) are zero from the
// initial fill and never written. Once every neighbour has written its rows, the slot goes to the compute kernel.
//
// Planes CB: 1 KB units; plane (slot, group i, half) = PU units (its window rows) from unit
// ((slot NG + i) 2 + half) VARS PU, its masked copies after it, slots 0..2;
// the units after the planes hold the compute kernel's ring.
// Semaphores, one per neighbour offset k (-3..3, the neighbour's place in the stream's core order), cumulative:
// FREE counts the frames that neighbour may write into our slots for (we release a slot once our compute kernel is
// done with its previous frame), READY the frames it has written.
//
// Compile-time args: frames, c_tiles (channel tiles of x), S, NG, PU, the zero unit, debug, VARS, gw, then the tensor
// accessor args of x, w.
// Common runtime args: x, w addresses. Runtime args: head, g0, a, n, first tile row of frame 0, frame stride in tile rows,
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
constexpr uint32_t SEM_FREE = 6;   // ids 6..11
constexpr uint32_t SLOTS = 3;
constexpr uint32_t UNIT = 1024;  // one tile row of a half plane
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
    constexpr uint32_t ZERO_UNITS = get_compile_time_arg_val(5);  // the zero unit's index
    // VARS = 5: each plane is followed by 4 masked copies, for horizontal tap offsets -2, -1, +1, +2, in which the
    // image columns that offset would wrap into from the neighbouring image row ({40, 41}, {41}, {0}, {0, 1} for
    // gw = 42) are zero; the compute kernel reads tap (i, j) from copy j and needs no per-row masking.
    constexpr uint32_t VARS = get_compile_time_arg_val(7);
    constexpr uint32_t gw = get_compile_time_arg_val(8);
    constexpr auto x_args = TensorAccessorArgs<9>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t g0 = get_arg_val<uint32_t>(1);
    const uint32_t a = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t row_tile0 = get_arg_val<uint32_t>(4);
    const uint32_t stride_tiles = get_arg_val<uint32_t>(5);
    // Timing experiment (wrong results): DEBUG bit 2 drops the neighbour exchange.
    constexpr uint32_t DEBUG = get_compile_time_arg_val(6);
    const uint32_t n_nb = (DEBUG & 4) ? 0 : get_arg_val<uint32_t>(6);
    int32_t nb_k[MAX_NEIGHBOURS];
    uint32_t nb_x[MAX_NEIGHBOURS], nb_y[MAX_NEIGHBOURS], nb_a[MAX_NEIGHBOURS], nb_n[MAX_NEIGHBOURS];
    for (uint32_t i = 0; i < n_nb; ++i) {
        nb_k[i] = static_cast<int32_t>(get_arg_val<uint32_t>(7 + 5 * i));
        nb_x[i] = get_arg_val<uint32_t>(8 + 5 * i);
        nb_y[i] = get_arg_val<uint32_t>(9 + 5 * i);
        nb_a[i] = get_arg_val<uint32_t>(10 + 5 * i);
        nb_n[i] = get_arg_val<uint32_t>(11 + 5 * i);
    }

    const auto x = TensorAccessor(x_args, x_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    const uint32_t planes = get_write_ptr(cb_planes);
    // A sum over neighbours could be met by a fast one while a slow one is a frame behind: one semaphore each.
    // Neighbour k's signals land in our semaphore sem_index(k); ours land in its sem_index(-k).
    const auto sem_index = [](int32_t k) -> uint32_t { return static_cast<uint32_t>(k < 0 ? k + 3 : k + 2); };
    uint32_t my_ready[MAX_NEIGHBOURS], my_free[MAX_NEIGHBOURS], their_ready[MAX_NEIGHBOURS], their_free[MAX_NEIGHBOURS];
    for (uint32_t i = 0; i < n_nb; ++i) {
        my_ready[i] = get_semaphore(SEM_READY + sem_index(nb_k[i]));
        my_free[i] = get_semaphore(SEM_FREE + sem_index(nb_k[i]));
        their_ready[i] = get_semaphore(SEM_READY + sem_index(-nb_k[i]));
        their_free[i] = get_semaphore(SEM_FREE + sem_index(-nb_k[i]));
    }
    // Plane address of window tile row i of (slot, group, half).
    const auto plane = [&](uint32_t slot, uint32_t gi, uint32_t half, uint32_t i) {
        return planes + ((slot * NG + gi) * 2 + half) * VARS * PU * UNIT + i * ROW_BYTES;
    };
    const uint32_t window_rows = n + 2 * HALO;
    // The masked copies of frame f's planes (VARS = 5), once its rows and the neighbours' are in place.
    const auto make_masked = [&](uint32_t slot) {
        DeviceZoneScopedN("RD-MASK");
        for (uint32_t gi = 0; gi < NG; ++gi) {
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t src = plane(slot, gi, half, 0);
                for (uint32_t var = 1; var < VARS; ++var) {
                    noc_async_read(get_noc_addr(src), src + var * PU * UNIT, window_rows * ROW_BYTES);
                }
            }
        }
        noc_async_read_barrier();
        // Window token w is frame token p = 32 (a - 3) + w; zero the copies' tokens in the wrapped columns.
        const int32_t p0 = 32 * (static_cast<int32_t>(a) - static_cast<int32_t>(HALO));
        const int32_t w_end = static_cast<int32_t>(window_rows * 32);
        const int32_t y0 = p0 > 0 ? p0 / static_cast<int32_t>(gw) : 0;
        for (int32_t y = y0; y * static_cast<int32_t>(gw) < p0 + w_end && y * static_cast<int32_t>(gw) < static_cast<int32_t>(S); ++y) {
            for (uint32_t var = 1; var < VARS; ++var) {
                // var 1: offset -2 -> columns gw-2, gw-1; 2: -1 -> gw-1; 3: +1 -> 0; 4: +2 -> 0, 1.
                const uint32_t c_lo = var == 1 ? gw - 2 : var == 2 ? gw - 1 : 0;
                const uint32_t c_hi = var == 1 || var == 2 ? gw : var == 3 ? 1 : 2;
                for (uint32_t col = c_lo; col < c_hi; ++col) {
                    const int32_t w_tok = y * static_cast<int32_t>(gw) + static_cast<int32_t>(col) - p0;
                    if (w_tok < 0 || w_tok >= w_end) {
                        continue;
                    }
                    for (uint32_t gi = 0; gi < NG; ++gi) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            auto* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                plane(slot, gi, half, 0) + var * PU * UNIT + static_cast<uint32_t>(w_tok) * TOKEN_BYTES);
                            for (uint32_t k = 0; k < TOKEN_BYTES / 4; ++k) {
                                q[k] = 0;
                            }
                        }
                    }
                }
            }
        }
    };

    cb_reserve_back(cb_w, NG);
    const uint32_t w_l1 = get_write_ptr(cb_w);
    for (uint32_t gi = 0; gi < NG; ++gi) {
        noc_async_read(w.get_noc_addr(head * 4 + g0 + gi), w_l1 + gi * TILE_BYTES, TILE_BYTES);
    }
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    // Zero what no frame writes: window rows outside the frame's tile rows, and the lower halves (tile rows 16..31) of
    // own rows that hold only pad tokens there (neighbours get them from us); also the zero unit (compute's masked
    // rows, MASK 2). Every other window row is rewritten each frame (own rows, or the neighbours' pushes).
    constexpr uint32_t RT = (S + 31) / 32;
    for (uint32_t s = 0; s < SLOTS; ++s) {
        for (uint32_t gi = 0; gi < NG; ++gi) {
            for (uint32_t half = 0; half < 2; ++half) {
                for (uint32_t i = 0; i < window_rows; ++i) {
                    const int32_t row = static_cast<int32_t>(a + i) - static_cast<int32_t>(HALO);
                    uint32_t from = UNIT;
                    if (row < 0 || row >= static_cast<int32_t>(RT)) {
                        from = 0;
                    } else if (row >= static_cast<int32_t>(a) && row < static_cast<int32_t>(a + n) &&
                               32 * static_cast<uint32_t>(row) + 16 >= S) {
                        from = UNIT / 2;
                    }
                    const uint32_t p0 = plane(s, gi, half, i);
                    for (uint32_t p = p0 + from; p < p0 + UNIT; p += MEM_ZEROS_SIZE) {
                        noc_async_read(zeros, p, MEM_ZEROS_SIZE);
                    }
                }
            }
        }
    }
    for (uint32_t p = planes + ZERO_UNITS * UNIT; p < planes + (ZERO_UNITS + 1) * UNIT; p += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, p, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    // The pages' ones row (tap 30: tile rows 14 and 30, columns 16..31 = face 1 and face 3, row 14), for the compute's
    // exact copies (stream-layout k cores), whatever the host put there.
    for (uint32_t gi = 0; gi < NG; ++gi) {
        for (uint32_t face = 1; face < 4; face += 2) {
            auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + gi * TILE_BYTES + face * 512 + 14 * 32);
            for (uint32_t k = 0; k < 8; ++k) {
                p[k] = 0x3F803F80;
            }
        }
    }
    cb_push_back(cb_w, NG);

    // Push model: each core writes its own rows into its neighbours' planes (posted NoC writes; remote reads of the same
    // data were latency-bound at ~3 B/cycle). FREE[k] counts the frames neighbour k has released the slot for (sent
    // once its compute kernel is done with the slot's previous frame, and after the initial zero fill), READY[k] the
    // frames neighbour k has finished writing into ours. Software pipelined: frame f + 1's slot is released and its
    // DRAM reads issued before waiting for frame f's halo, so the DRAM latency overlaps the exchange.
    const auto release = [&](uint32_t f) {
        for (uint32_t i = 0; i < n_nb; ++i) {
            noc_semaphore_inc(get_noc_addr(nb_x[i], nb_y[i], their_free[i]), 1);
        }
    };
    const auto read_own = [&](uint32_t f) {
        DeviceZoneScopedN("RD-DRAM");
        const uint32_t slot = f % SLOTS;
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t row = a + r;
            const uint32_t tile_row = row_tile0 + f * stride_tiles + row;
            // Faces 2 and 3 (tile rows 16..31) only where they hold tokens < S.
            const bool lower_half = 32 * row + 16 < S;
            for (uint32_t gi = 0; gi < NG; ++gi) {
                const uint32_t page = tile_row * c_tiles + head * 4 + g0 + gi;
                const uint32_t l = plane(slot, gi, 0, r + HALO);
                const uint32_t rr = plane(slot, gi, 1, r + HALO);
                if constexpr (DEBUG & 256) {
                    continue;
                }
                noc_async_read(x.get_noc_addr(page, 0 * FACE_BYTES), l, FACE_BYTES);
                noc_async_read(x.get_noc_addr(page, 1 * FACE_BYTES), rr, FACE_BYTES);
                if (lower_half) {
                    noc_async_read(x.get_noc_addr(page, 2 * FACE_BYTES), l + FACE_BYTES, FACE_BYTES);
                    noc_async_read(x.get_noc_addr(page, 3 * FACE_BYTES), rr + FACE_BYTES, FACE_BYTES);
                }
            }
        }
    };
    cb_reserve_back(cb_frame, 1);
    release(0);
    read_own(0);
    for (uint32_t f = 0; f < frames; ++f) {
        const uint32_t slot = f % SLOTS;
        {
            DeviceZoneScopedN("RD-WAIT");
            noc_async_read_barrier();  // frame f's own rows
            // Tokens past S in the last tile row's lower faces (read whole when the tile row has any token < S
            // there): zero, they are the frame's bottom padding for the taps.
            for (uint32_t r = 0; r < n; ++r) {
                const uint32_t row = a + r;
                if (32 * row + 16 < S && 32 * (row + 1) > S) {
                    for (uint32_t gi = 0; gi < NG; ++gi) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            auto* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plane(slot, gi, half, r + HALO));
                            for (uint32_t k = (S - 32 * row) * TOKEN_BYTES / 4; k < ROW_BYTES / 4; ++k) {
                                q[k] = 0;
                            }
                        }
                    }
                }
            }
            for (uint32_t i = 0; i < n_nb; ++i) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_free[i]), f + 1);
            }
        }
        {
            DeviceZoneScopedN("RD-PUSH");
            for (uint32_t i = 0; i < n_nb; ++i) {
                // Our rows inside the neighbour's window [aj - 3, aj + nj + 3).
                const int32_t lo_win = static_cast<int32_t>(nb_a[i]) - static_cast<int32_t>(HALO);
                const int32_t hi_win = static_cast<int32_t>(nb_a[i] + nb_n[i] + HALO);
                const int32_t lo = static_cast<int32_t>(a) > lo_win ? static_cast<int32_t>(a) : lo_win;
                const int32_t hi_mine = static_cast<int32_t>(a + n);
                const int32_t hi = hi_mine < hi_win ? hi_mine : hi_win;
                for (int32_t row = lo; row < hi; ++row) {
                    const uint32_t mine = static_cast<uint32_t>(row - static_cast<int32_t>(a) + HALO);
                    const uint32_t theirs = static_cast<uint32_t>(row - lo_win);
                    for (uint32_t gi = 0; gi < NG; ++gi) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            noc_async_write(
                                plane(slot, gi, half, mine),
                                get_noc_addr(nb_x[i], nb_y[i], plane(slot, gi, half, theirs)),
                                ROW_BYTES);
                        }
                    }
                }
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < n_nb; ++i) {
                noc_semaphore_inc(get_noc_addr(nb_x[i], nb_y[i], their_ready[i]), 1);
            }
        }
        if (f + 1 < frames) {
            DeviceZoneScopedN("RD-SLOT");
            cb_reserve_back(cb_frame, 2);  // frames f (held) and f + 1
            release(f + 1);
            read_own(f + 1);
        }
        {
            DeviceZoneScopedN("RD-READY");
            for (uint32_t i = 0; i < n_nb; ++i) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_ready[i]), f + 1);
            }
        }
        if constexpr (VARS > 1) {
            make_masked(slot);
        }
        cb_push_back(cb_frame, 1);
    }
    noc_async_atomic_barrier();
}
