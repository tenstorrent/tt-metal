// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// F-QSA (a) K-split variant of main_tail_writer_norm_live.cpp (NEW file, the _live copy stays the default). The sparse
// query is [1, 32, S, 544] (S = lanes * k virtual rows, row = [zeros 288 | q 256]); the query head (role 0) writes the
// lane's q to its k virtual rows (page head * S + (lane - lane_lo) * k + s). To keep the issue-bound writer cheap the
// lane's six norm tiles' chunks are first gathered into a contiguous 384-byte row piece in the scratch CB 29 (local L1
// copies, no synchronisation), then ONE 384-byte write per virtual row (S writes per head instead of 12 x lanes 32-byte
// writes). The rope core writes bytes 576..703 of the same rows (rope_ks writer), this core 704..1087. The key role and
// the handoff to the rope core are unchanged; no semaphore / CB protocol change (CB 29 is scratch: reserved once, never
// pushed). Extra runtime args of role 0: 8 k, 9 S. PROVENANCE: derived from qsa_q4/kernels/main_tail_writer_norm.cpp
// (copy of main 4ce3c493b43's). Change (B2-QSA P2, NEW file; the original stays the default): the query head (role 0)
// writes ONLY the lanes lane_lo .. lane_hi - 1 (runtime args 6, 7: this chip's live users) and NO zero bytes: the
// sparse-query buffer is a persistent, zero-initialised tensor of the chain, so the zero V half (bytes 0..511 of every
// row), the zero rows of the absent heads and the rows of the dead lanes stay zero from the initialisation. That is 12
// of the 16 NoC writes per lane for 16 of the 32 lanes (512 -> 192 writes on the head's norm core, the issue-bound
// critical path of main_tail). The key role and the handoff to the rope core are unchanged, no semaphore / CB protocol
// change (cb_zero is still produced and never consumed: the producer only pushes, the CB is not waited on).
//
// main_tail, norm core writer: hands the normalized row's RoPE tiles (0, 1 and swapped) to its rope core.  A query
// head (role 0) then writes, per lane, the head's sparse-query row: 512 zero bytes, the normalized tiles 2..7 at
// bytes 640..1023 (the rope core fills 512..639), and zero rows for the heads 6, 12, .. of its residue class.  The
// key (role 1) hands its tiles 2..7 to every staging core instead.
// Compile-time args: 0 role, then TensorAccessorArgs query.
// Runtime args: 0 query address, 1 rows, 2 head, 3 rope core x, 4 rope core y, 5 staging core count, then the staging
// cores' (x, y) pairs.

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
    const uint32_t rope_x = get_arg_val<uint32_t>(3);
    const uint32_t rope_y = get_arg_val<uint32_t>(4);
    const uint32_t staging_cores = get_arg_val<uint32_t>(5);
    const uint32_t lane_lo = get_arg_val<uint32_t>(6);  // role 0 only (it has no staging cores, so args 6, 7 are free)
    const uint32_t lane_hi = get_arg_val<uint32_t>(7);
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr auto query_args = TensorAccessorArgs<1>();
    const auto query = TensorAccessor(query_args, query_addr);
    const Noc noc;
    Semaphore<> rope_handoff(rope_semaphore_id), key_normalized_handoff(key_normalized_semaphore_id);

    CircularBuffer(cb_n).wait_front(head_tiles);
    {
        // the rope core's cb_in / cb_rot sit at the same L1 addresses as here (declared on both, unused on this core)
        noc.async_write(
            CircularBuffer(cb_n),
            UnicastEndpoint{},
            rope_tiles * tile_bytes,
            {},
            {.noc_x = rope_x, .noc_y = rope_y, .addr = CircularBuffer(cb_in).get_write_ptr()});
        noc.async_write(
            CircularBuffer(cb_n),
            UnicastEndpoint{},
            tile_bytes,
            {.offset_bytes = tile_bytes},
            {.noc_x = rope_x, .noc_y = rope_y, .addr = CircularBuffer(cb_rot).get_write_ptr()});
        noc.async_write(
            CircularBuffer(cb_n),
            UnicastEndpoint{},
            tile_bytes,
            {},
            {.noc_x = rope_x, .noc_y = rope_y, .addr = CircularBuffer(cb_rot).get_write_ptr() + tile_bytes});
        noc.async_write_barrier();
        rope_handoff.up(noc, rope_x, rope_y, 1);
    }

    if constexpr (role == 0) {
        const uint32_t ks =
            get_arg_val<uint32_t>(8);  // k virtual rows per lane (read here: the key role has fewer runtime args)
        const uint32_t srows = get_arg_val<uint32_t>(9);  // S = lanes * k (page stride of a head)
        constexpr uint32_t cb_rowbuf = 29, k_bytes = 576,
                           piece_bytes = (head_tiles - rope_tiles) * 2 * half_row_bytes;  // 384
        constexpr uint32_t piece_offset =
            k_bytes + rope_tiles * 2 * half_row_bytes;  // 704: after the rope core's 128 bytes
        CircularBuffer(cb_rowbuf).reserve_back(1);
        const uint32_t buf_l1 = CircularBuffer(cb_rowbuf).get_write_ptr();
        const uint32_t tiles_l1 = CircularBuffer(cb_n).get_read_ptr();
        invalidate_l1_cache();  // the tiles were written by the compute RISCs
        for (uint32_t lane = lane_lo; lane < lane_hi; ++lane) {
            const uint32_t piece = buf_l1 + (lane - lane_lo) * piece_bytes;
            for (uint32_t c = rope_tiles; c < head_tiles; ++c) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const CoreLocalMem<const volatile uint32_t> from(
                        tiles_l1 + c * tile_bytes + chunk_offset(lane, half));
                    const CoreLocalMem<volatile uint32_t> to(piece + ((c - rope_tiles) * 2 + half) * half_row_bytes);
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
                    {.page_id = head * srows + (lane - lane_lo) * ks + s, .offset_bytes = piece_offset});
            }
        }
        noc.async_write_barrier();
    } else {
        for (uint32_t s = 0; s < staging_cores; ++s) {
            const uint32_t staging_x = get_arg_val<uint32_t>(6 + 2 * s), staging_y = get_arg_val<uint32_t>(7 + 2 * s);
            noc.async_write(
                CircularBuffer(cb_n),
                UnicastEndpoint{},
                (head_tiles - rope_tiles) * tile_bytes,
                {.offset_bytes = rope_tiles * tile_bytes},
                {.noc_x = staging_x,
                 .noc_y = staging_y,
                 .addr = CircularBuffer(cb_pack).get_write_ptr() + (head_tiles + rope_tiles) * tile_bytes});
        }
        noc.async_write_barrier();
        for (uint32_t s = 0; s < staging_cores; ++s) {
            key_normalized_handoff.up(noc, get_arg_val<uint32_t>(6 + 2 * s), get_arg_val<uint32_t>(7 + 2 * s), 1);
        }
    }
    CircularBuffer(cb_n).pop_front(head_tiles);
    noc.async_atomic_barrier();
}
