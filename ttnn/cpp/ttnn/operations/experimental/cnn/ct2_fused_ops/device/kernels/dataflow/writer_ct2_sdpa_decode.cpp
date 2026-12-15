// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NoC 1) dataflow for Dual-RISC ct2_sdpa_decode:
// - Generates identity (1.0) and zero (0.0) constant tiles for TRISC
// - Reads cur_pos on NoC 1 in parallel with BRISC
// - For each active user:
//   1. Generates causal mask chunk (if cur_pos+1 not divisible by Sk_chunk_t*32)
//   2. Streams all KV heads' V chunks from DRAM on NoC 1 IN PARALLEL with BRISC reading K on NoC 0,
//      skipping DRAM reads (local L1 zero) for tail tiles >= PSt
//   3. Drains KV heads' outputs from cb_out_head, gathers each head's (H/KV) rows into local cb_user_out,
//      and writes all D_tiles complete tiles of out[b] in ONE burst.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t BF16_TILE_BYTES = 2048;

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

static inline void generate_causal_mask_tile(CircularBuffer& cb_mask, uint32_t H, uint32_t upos) {
    // Only the single boundary tile (valid_t - 1) needs masking; tiles < valid_t - 1 are unmasked
    // and tiles >= valid_t are pruned completely! Writes only rows 0..H-1 on faces 0 & 1 (128 u32s).
    const uint32_t pos_in_tile = upos & 31u;
    const uint32_t h_rows = (H <= 16u) ? H : 16u;

    cb_mask.reserve_back(1);
    const uint32_t tile_addr = cb_mask.get_write_ptr();
    uint16_t rL[16], rR[16];
    for (uint32_t c = 0; c < 16u; ++c) {
        rL[c] = (c <= pos_in_tile) ? 0x0000u : 0xFF80u;
        rR[c] = ((c + 16u) <= pos_in_tile) ? 0x0000u : 0xFF80u;
    }
    uint32_t wL[8], wR[8];
    for (uint32_t k = 0; k < 8u; ++k) {
        wL[k] = static_cast<uint32_t>(rL[2u * k]) | (static_cast<uint32_t>(rL[2u * k + 1u]) << 16);
        wR[k] = static_cast<uint32_t>(rR[2u * k]) | (static_cast<uint32_t>(rR[2u * k + 1u]) << 16);
    }
    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    volatile tt_l1_ptr uint32_t* f1 = f0 + 128;
    for (uint32_t row = 0; row < h_rows; ++row) {
        const uint32_t ro = row * 8u;
        for (uint32_t k = 0; k < 8u; ++k) {
            f0[ro + k] = wL[k];
            f1[ro + k] = wR[k];
        }
    }
    cb_mask.push_back(1);
}

void kernel_main() {
    const uint32_t v_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t b_start = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_v_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_mask_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_id_scale_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_zero_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_pos_ncrisc_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_out_head_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_user_out_id = get_compile_time_arg_val(6);
    constexpr uint32_t H = get_compile_time_arg_val(7);
    constexpr uint32_t KV = get_compile_time_arg_val(8);
    constexpr uint32_t St = get_compile_time_arg_val(9);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(10);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(11);
    constexpr uint32_t U_batch = get_compile_time_arg_val(12);
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t v_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t brisc_v_mask = get_compile_time_arg_val(15);
    constexpr uint32_t v_bufs = get_compile_time_arg_val(16);

    constexpr auto v_args = TensorAccessorArgs<17>();
    constexpr auto out_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const auto sv = TensorAccessor(v_args, v_addr);
    const auto sout = TensorAccessor(out_args, out_addr);
    const auto spos = TensorAccessor(pos_args, pos_addr);
    const Noc noc;

    CircularBuffer cb_v_in(cb_v_in_id);
    CircularBuffer cb_mask(cb_mask_in_id);
    CircularBuffer cb_id_scale(cb_id_scale_id);
    CircularBuffer cb_zero(cb_zero_id);
    CircularBuffer cb_pos(cb_pos_ncrisc_id);
    CircularBuffer cb_out_head(cb_out_head_id);
    CircularBuffer cb_user_out(cb_user_out_id);

    // 1. Kick off cur_pos read on NoC 1 + zero cb_user_out while CPU fills constant tiles!
    cb_pos.reserve_back(1);
    noc.async_read(spos, cb_pos, pos_bytes, {.page_id = 0}, {.offset_bytes = 0});

    cb_user_out.reserve_back(D_tiles);
    const uint32_t user_out_base = cb_user_out.get_write_ptr();
    zero_l1_bytes(noc, user_out_base, D_tiles * BF16_TILE_BYTES);

    cb_zero.reserve_back(1);
    zero_l1_bytes(noc, cb_zero.get_write_ptr(), BF16_TILE_BYTES);

    cb_id_scale.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_id_scale.get_write_ptr());
        for (uint32_t k = 0; k < 512; ++k) {
            p[k] = 0x3F803F80u;  // 1.0f BF16 x 2
        }
    }
    cb_id_scale.push_back(1);

    noc.async_read_barrier();
    cb_zero.push_back(1);

    invalidate_l1_cache();
    int32_t pos_arr[4];
    const volatile tt_l1_ptr int32_t* pos_ptr =
        reinterpret_cast<const volatile tt_l1_ptr int32_t*>(cb_pos.get_write_ptr());
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        pos_arr[ub] = pos_ptr[b_start + ub];
    }
    cb_pos.push_back(1);
    cb_pos.wait_front(1);
    cb_pos.pop_front(1);

    constexpr uint32_t v_chunk_tiles = Sk_chunk_t * D_tiles;
    constexpr uint32_t head_stride_tiles = St * D_tiles;
    constexpr uint32_t groups = H / KV;

    auto drain_one_head = [&](uint32_t kv_d) {
        invalidate_l1_cache();
        const uint32_t src_base = cb_out_head.get_read_ptr();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            const volatile tt_l1_ptr uint32_t* sp =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_base + d * BF16_TILE_BYTES);
            volatile tt_l1_ptr uint32_t* dp =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(user_out_base + d * BF16_TILE_BYTES);
            for (uint32_t g = 0; g < groups; ++g) {
                const uint32_t r = kv_d * groups + g;
                const uint32_t off_L = r * 8u;
                const uint32_t off_R = 128u + r * 8u;
                for (uint32_t w = 0; w < 8u; ++w) {
                    dp[off_L + w] = sp[off_L + w];
                    dp[off_R + w] = sp[off_R + w];
                }
            }
        }
        cb_out_head.pop_front(D_tiles);
    };

    // 2. Per-user loop
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        const uint32_t b = b_start + ub;
        const int32_t pos = pos_arr[ub];
        if (pos < 0) {
            // Inactive slot: write clean zeros to out[b]
            noc.async_writes_flushed();
            zero_l1_bytes(noc, user_out_base, D_tiles * BF16_TILE_BYTES);
            noc.async_read_barrier();
            const uint32_t out_pid_base = b * D_tiles;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(user_out_base + d * BF16_TILE_BYTES),
                    sout,
                    BF16_TILE_BYTES,
                    {},
                    {.page_id = out_pid_base + d});
            }
            continue;
        }

        const uint32_t upos = static_cast<uint32_t>(pos);
        const uint32_t PSt = (upos + 32u) >> 5;
        const uint32_t k_num_chunks = (PSt + Sk_chunk_t - 1u) / Sk_chunk_t;
        const bool need_mask = ((upos + 1u) & 31u) != 0u;

        // Stream remaining KV heads' V chunks on NoC 1, pushing single-tile mask immediately during kv=0, c=0 DRAM latency!
        // With odd St (15/31), adjacent KV heads start on opposite GDDR6 bank halves (0..3 vs 4..7);
        // XORing kv with (b & 1) keeps all 8 GDDR6 channels 100% balanced even on odd PSt (1, 3, 11, 13)!
        const uint32_t kv_xor = (KV >= 2u && (KV & 1u) == 0u) ? (b & 1u) : 0u;
        bool mask_pending = need_mask;
        uint32_t drained_kv = 0;
        bool writes_flushed_for_user = (ub == 0u);
        for (uint32_t kv_i = 0; kv_i < KV; ++kv_i) {
            if constexpr (brisc_v_mask != 0) {
                if ((brisc_v_mask & (1u << kv_i)) != 0u) {
                    while (drained_kv < KV && cb_out_head.pages_available_at_front(D_tiles)) {
                        if (!writes_flushed_for_user) {
                            noc.async_writes_flushed();
                            writes_flushed_for_user = true;
                        }
                        drain_one_head((drained_kv++) ^ kv_xor);
                    }
                    continue;
                }
            }
            const uint32_t kv = kv_i ^ kv_xor;
            const uint32_t v_head_base = (b * KV + kv) * head_stride_tiles;
            const uint32_t row_rot = ((b >> 2) + 1u) & (Sk_chunk_t - 1u);
            const uint32_t col_rot = (b + 2u) & (D_tiles - 1u);
            for (uint32_t c = 0; c < k_num_chunks; ++c) {
                const uint32_t row_t_base = c * Sk_chunk_t;
                const uint32_t valid_t = (row_t_base + Sk_chunk_t <= PSt) ? Sk_chunk_t : (PSt - row_t_base);
                const uint32_t chunk_tile_base = v_head_base + row_t_base * D_tiles;
                cb_v_in.reserve_back(v_chunk_tiles);
                const uint32_t v_wr_base = cb_v_in.get_write_ptr();
                for (uint32_t ri = 0; ri < Sk_chunk_t; ++ri) {
                    const uint32_t row = (ri + row_rot) & (Sk_chunk_t - 1u);
                    if (row >= valid_t) {
                        continue;
                    }
                    const uint32_t row_wr_base = v_wr_base + row * D_tiles * v_tile_bytes;
                    const uint32_t row_pid_base = chunk_tile_base + row * D_tiles;
                    for (uint32_t ci = 0; ci < D_tiles; ++ci) {
                        const uint32_t col = (ci + col_rot) & (D_tiles - 1u);
                        noc.async_read(
                            sv,
                            CoreLocalMem<uint32_t>(row_wr_base + col * v_tile_bytes),
                            v_tile_bytes,
                            {.page_id = row_pid_base + col},
                            {});
                    }
                }
                if (mask_pending) {
                    generate_causal_mask_tile(cb_mask, H, upos);
                    mask_pending = false;
                }
                while (drained_kv < KV && cb_out_head.pages_available_at_front(D_tiles)) {
                    if (!writes_flushed_for_user) {
                        noc.async_writes_flushed();
                        writes_flushed_for_user = true;
                    }
                    drain_one_head((drained_kv++) ^ kv_xor);
                }
                noc.async_read_barrier();
                cb_v_in.push_back(v_chunk_tiles);
            }
        }

        // Drain any remaining KV head outputs from cb_out_head into local cb_user_out
        if (!writes_flushed_for_user) {
            noc.async_writes_flushed();
        }
        while (drained_kv < KV) {
            cb_out_head.wait_front(D_tiles);
            drain_one_head((drained_kv++) ^ kv_xor);
        }

        // Burst-write all D_tiles complete tiles of out[b] to L1 interleaved (overlaps with next user's V reads!)
        const uint32_t out_pid_base = b * D_tiles;
        for (uint32_t d = 0; d < D_tiles; ++d) {
            noc.async_write(
                CoreLocalMem<uint32_t>(user_out_base + d * BF16_TILE_BYTES),
                sout,
                BF16_TILE_BYTES,
                {},
                {.page_id = out_pid_base + d});
        }
    }
    noc.async_write_barrier();

    cb_user_out.push_back(D_tiles);
    cb_user_out.wait_front(D_tiles);
    cb_user_out.pop_front(D_tiles);
}
