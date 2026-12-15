// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NoC 0) reader for Dual-RISC ct2_sdpa_decode:
// - Exposes locally-sharded Q in cb_q_in (zero NoC read!)
// - Reads cur_pos once into cb_pos_compute for both BRISC and TRISC
// - Streams K chunks from DRAM in transposed tile order (col outer, row inner)
//   into double-buffered cb_k_in, skipping DRAM reads (local L1 zero) for tail tiles >= PSt.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

static inline void zero_l1_bytes(const Noc& noc, uint32_t dst_addr, uint32_t nbytes) {
    const uint8_t nid = noc.get_noc_id();
    const uint32_t lx = my_x[nid];
    const uint32_t ly = my_y[nid];
    uint32_t off = 0;
    while (off < nbytes) {
        const uint32_t chunk = (nbytes - off > 512u) ? 512u : (nbytes - off);
        noc.async_read(
            UnicastEndpoint{},
            CoreLocalMem<uint32_t>(dst_addr + off),
            chunk,
            {.noc_x = lx, .noc_y = ly, .addr = MEM_ZEROS_BASE},
            {});
        off += chunk;
    }
}

void kernel_main() {
    const uint32_t k_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_start = get_arg_val<uint32_t>(2);
    const uint32_t v_addr = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_q_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_pos_compute_id = get_compile_time_arg_val(2);
    constexpr uint32_t KV = get_compile_time_arg_val(3);
    constexpr uint32_t St = get_compile_time_arg_val(4);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(6);
    constexpr uint32_t U_batch = get_compile_time_arg_val(7);
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t k_tile_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t cb_v_brisc_id = get_compile_time_arg_val(10);
    constexpr uint32_t v_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t brisc_v_mask = get_compile_time_arg_val(12);
    constexpr uint32_t k_bufs = get_compile_time_arg_val(13);
    constexpr uint32_t v_brisc_bufs = get_compile_time_arg_val(14);

    constexpr auto k_args = TensorAccessorArgs<15>();
    constexpr auto pos_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();

    const auto sk = TensorAccessor(k_args, k_addr);
    const auto spos = TensorAccessor(pos_args, pos_addr);
    const auto sv = TensorAccessor(v_args, v_addr);
    const Noc noc;

    CircularBuffer cb_q_in(cb_q_in_id);
    CircularBuffer cb_k_in(cb_k_in_id);
    CircularBuffer cb_pos(cb_pos_compute_id);
    CircularBuffer cb_v_brisc(cb_v_brisc_id);

    // 1. Q is already locally sharded in L1 -> expose all U_batch * D_tiles immediately
    cb_q_in.reserve_back(U_batch * D_tiles);
    cb_q_in.push_back(U_batch * D_tiles);

    // 2. Read cur_pos once into cb_pos_compute for both BRISC and TRISC
    cb_pos.reserve_back(1);
    noc.async_read(spos, cb_pos, pos_bytes, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    int32_t pos_arr[4];
    const volatile tt_l1_ptr int32_t* pos_ptr =
        reinterpret_cast<const volatile tt_l1_ptr int32_t*>(cb_pos.get_write_ptr());
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        pos_arr[ub] = pos_ptr[b_start + ub];
    }
    cb_pos.push_back(1);

    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * D_tiles;
    constexpr uint32_t head_stride_tiles = St * D_tiles;

    // 3. Stream K chunks (and V for brisc_v_mask heads) one chunk per barrier for minimal TRISC latency
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        const int32_t pos = pos_arr[ub];
        if (pos < 0) {
            continue;
        }
        const uint32_t b = b_start + ub;
        const uint32_t upos = static_cast<uint32_t>(pos);
        const uint32_t PSt = (upos + 32u) >> 5;
        const uint32_t k_num_chunks = (PSt + Sk_chunk_t - 1u) / Sk_chunk_t;

        const uint32_t kv_xor = (KV >= 2u && (KV & 1u) == 0u) ? (b & 1u) : 0u;
        for (uint32_t kv_i = 0; kv_i < KV; ++kv_i) {
            const uint32_t kv = kv_i ^ kv_xor;
            const uint32_t k_head_base = (b * KV + kv) * head_stride_tiles;
            const bool do_v = (brisc_v_mask != 0u) && ((brisc_v_mask & (1u << kv_i)) != 0u);
            for (uint32_t c = 0; c < k_num_chunks; ++c) {
                const uint32_t row_t_base = c * Sk_chunk_t;
                const uint32_t valid_t = (row_t_base + Sk_chunk_t <= PSt) ? Sk_chunk_t : (PSt - row_t_base);
                const uint32_t chunk_tile_base = k_head_base + row_t_base * D_tiles;
                cb_k_in.reserve_back(k_chunk_tiles);
                const uint32_t k_wr_base = cb_k_in.get_write_ptr();
                const uint32_t row_rot = (b >> 2) & (Sk_chunk_t - 1u);
                const uint32_t col_rot = b & (D_tiles - 1u);
                for (uint32_t ri = 0; ri < Sk_chunk_t; ++ri) {
                    const uint32_t row = (ri + row_rot) & (Sk_chunk_t - 1u);
                    if (row >= valid_t) {
                        continue;
                    }
                    const uint32_t row_pid_base = chunk_tile_base + row * D_tiles;
                    for (uint32_t ci = 0; ci < D_tiles; ++ci) {
                        const uint32_t col = (ci + col_rot) & (D_tiles - 1u);
                        const uint32_t dst_addr = k_wr_base + (col * valid_t + row) * k_tile_bytes;
                        noc.async_read(sk, CoreLocalMem<uint32_t>(dst_addr), k_tile_bytes, {.page_id = row_pid_base + col}, {});
                    }
                }
                if (do_v) {
                    cb_v_brisc.reserve_back(k_chunk_tiles);
                    const uint32_t v_wr_base = cb_v_brisc.get_write_ptr();
                    const uint32_t v_row_rot = ((b >> 2) + 1u) & (Sk_chunk_t - 1u);
                    const uint32_t v_col_rot = (b + 2u) & (D_tiles - 1u);
                    for (uint32_t ri = 0; ri < Sk_chunk_t; ++ri) {
                        const uint32_t row = (ri + v_row_rot) & (Sk_chunk_t - 1u);
                        if (row >= valid_t) {
                            continue;
                        }
                        const uint32_t row_wr_base = v_wr_base + row * D_tiles * v_tile_bytes;
                        const uint32_t row_pid_base = chunk_tile_base + row * D_tiles;
                        for (uint32_t ci = 0; ci < D_tiles; ++ci) {
                            const uint32_t col = (ci + v_col_rot) & (D_tiles - 1u);
                            noc.async_read(
                                sv,
                                CoreLocalMem<uint32_t>(row_wr_base + col * v_tile_bytes),
                                v_tile_bytes,
                                {.page_id = row_pid_base + col},
                                {});
                        }
                    }
                }
                noc.async_read_barrier();
                cb_k_in.push_back(k_chunk_tiles);
                if (do_v) {
                    cb_v_brisc.push_back(k_chunk_tiles);
                }
            }
        }
    }
}
