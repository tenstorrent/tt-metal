// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// F-QSA (a) K-split variant of main_tail_writer_rope_live.cpp (NEW file): the query head (role 0) gathers the lane's
// two rotated tiles' row (128 bytes) into the scratch CB 29 and writes it ONCE per virtual row (page head * S + (lane -
// lane_lo) * k + s) at byte 576 of the 544-wide sparse-query row (the norm core writes 704..1087). Key role unchanged,
// no synchronisation change. Extra runtime args of role 0: 6 k, 7 S. PROVENANCE: derived from
// qsa_block/kernels/main_tail_writer_rope.cpp (main 4ce3c493b43). Change (B2-QSA P2, NEW file; the original stays the
// default): the query head (role 0) writes only the lanes lane_lo .. lane_hi - 1 (runtime args 4, 5; role 0 has no
// staging cores so they are free), the other rows of the persistent zero-initialised sparse-query buffer stay zero. The
// key role is unchanged. No semaphore / CB protocol change.
//
// main_tail, rope core writer: a query head (role 0) writes, per lane, the rotated tiles' row into bytes 512..639 of
// the head's sparse-query row; the key (role 1) hands its rotated tiles to every staging core (pack tiles 8, 9).
// Compile-time args: 0 role, then TensorAccessorArgs query.
// Runtime args: 0 query address, 1 rows, 2 head, 3 staging core count, then the staging cores' (x, y) pairs.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "main_tail_cbs.h"

using namespace main_tail;

void kernel_main() {
    const uint32_t query_addr = get_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t rows = get_arg_val<uint32_t>(1);  // the page stride is srows (virtual rows)
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t staging_cores = get_arg_val<uint32_t>(3);
    const uint32_t lane_lo = get_arg_val<uint32_t>(4);
    const uint32_t lane_hi = get_arg_val<uint32_t>(5);
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr auto query_args = TensorAccessorArgs<1>();
    const auto query = TensorAccessor(query_args, query_addr);
    const Noc noc;
    Semaphore<> key_rotated_handoff(key_rotated_semaphore_id);

    CircularBuffer(cb_out).wait_front(rope_tiles);
    if constexpr (role == 0) {
        const uint32_t ks = get_arg_val<uint32_t>(
            6);  // role 0 has no staging cores, so args 6, 7 are free (read here: the key role has fewer args)
        const uint32_t srows = get_arg_val<uint32_t>(7);
        constexpr uint32_t cb_rowbuf = 29, k_bytes = 576, piece_bytes = rope_tiles * 2 * half_row_bytes;  // 128
        CircularBuffer(cb_rowbuf).reserve_back(1);
        const uint32_t buf_l1 = CircularBuffer(cb_rowbuf).get_write_ptr();
        const uint32_t tiles_l1 = CircularBuffer(cb_out).get_read_ptr();
        invalidate_l1_cache();  // the tiles were written by the compute RISCs
        for (uint32_t lane = lane_lo; lane < lane_hi; ++lane) {
            const uint32_t piece = buf_l1 + (lane - lane_lo) * piece_bytes;
            for (uint32_t t = 0; t < rope_tiles; ++t) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const CoreLocalMem<const volatile uint32_t> from(
                        tiles_l1 + t * tile_bytes + chunk_offset(lane, half));
                    const CoreLocalMem<volatile uint32_t> to(piece + (t * 2 + half) * half_row_bytes);
                    for (uint32_t w = 0; w < half_row_bytes / 4; ++w) {
                        to[w] = from[w];
                    }
                }
            }
            const CoreLocalMem<uint32_t> piece_mem(piece);
            for (uint32_t s = 0; s < ks; ++s) {
                noc.async_write(
                    piece_mem,
                    query,
                    piece_bytes,
                    {},
                    {.page_id = head * srows + (lane - lane_lo) * ks + s, .offset_bytes = k_bytes});
            }
        }
        noc.async_write_barrier();
    } else {
        for (uint32_t s = 0; s < staging_cores; ++s) {
            const uint32_t staging_x = get_arg_val<uint32_t>(4 + 2 * s), staging_y = get_arg_val<uint32_t>(5 + 2 * s);
            noc.async_write(
                CircularBuffer(cb_out),
                UnicastEndpoint{},
                rope_tiles * tile_bytes,
                {},
                {.noc_x = staging_x,
                 .noc_y = staging_y,
                 .addr = CircularBuffer(cb_pack).get_write_ptr() + head_tiles * tile_bytes});
        }
        noc.async_write_barrier();
        for (uint32_t s = 0; s < staging_cores; ++s) {
            key_rotated_handoff.up(noc, get_arg_val<uint32_t>(4 + 2 * s), get_arg_val<uint32_t>(5 + 2 * s), 1);
        }
    }
    CircularBuffer(cb_out).pop_front(rope_tiles);
    noc.async_atomic_barrier();
}
