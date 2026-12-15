// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Decoder Tiled Argmax Reader (v3 - Dual-NOC DRAM Stream -> TRISC 32-wide SFPU SIMD -> 1-Tile Final Reduce!):
// BRISC streams [t_start, t_mid) on NOC0 into cb_in0 (CHUNK=4 double-buffered) while NCRISC streams
// [t_mid, t_end) on NOC1 into cb_in1. TRISC reduces all nt tiles into 1 BF16 value tile + 1 FP32 tile-index tile;
// BRISC reduces only 32 cols per valid row (85x less scalar work!) and merges across G cores.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

FORCE_INLINE int32_t bf16_to_order_key(uint16_t u) {
    return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u);
}

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t mt = get_arg_val<uint32_t>(2);
    const uint32_t g = get_arg_val<uint32_t>(3);
    const uint32_t reducer_noc_x = get_arg_val<uint32_t>(4);
    const uint32_t reducer_noc_y = get_arg_val<uint32_t>(5);
    const uint32_t t_start = get_arg_val<uint32_t>(6);
    const uint32_t t_mid = get_arg_val<uint32_t>(7);
    const uint32_t t_end = get_arg_val<uint32_t>(8);

    constexpr uint32_t B_dec = get_compile_time_arg_val(0);
    constexpr uint32_t Wt = get_compile_time_arg_val(1);
    constexpr uint32_t G = get_compile_time_arg_val(2);
    constexpr uint32_t sem_id = get_compile_time_arg_val(3);

    constexpr auto logits_args = TensorAccessorArgs<4>();
    constexpr auto out_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNK = 4u;
    constexpr uint32_t cb_id_in0 = tt::CBIndex::c_0;      // 2*CHUNK BF16 tiles (BRISC -> TRISC)
    constexpr uint32_t cb_id_res = tt::CBIndex::c_1;      // G * 256 bytes
    constexpr uint32_t cb_id_val_out = tt::CBIndex::c_16; // 1 BF16 tile from TRISC
    constexpr uint32_t cb_id_idx_out = tt::CBIndex::c_17; // 1 FP32 tile from TRISC

    const uint32_t tile_bytes = get_tile_size(cb_id_in0);
    const auto s_logits = TensorAccessor(logits_args, logits_addr);
    const auto s_out = TensorAccessor(out_args, out_addr);

    CircularBuffer cb_in0(cb_id_in0);
    CircularBuffer cb_res(cb_id_res);
    CircularBuffer cb_val_out(cb_id_val_out);
    CircularBuffer cb_idx_out(cb_id_idx_out);

    // Stream [t_start, t_mid) in bursts of CHUNK=4 tiles on NOC0 to TRISC
    const uint32_t n0 = t_mid - t_start;
    const uint32_t row_tile_base = mt * Wt + t_start;
    for (uint32_t i = 0; i < n0; i += CHUNK) {
        const uint32_t cnt = (i + CHUNK <= n0) ? CHUNK : (n0 - i);
        cb_in0.reserve_back(cnt);
        const uint32_t dst = cb_in0.get_write_ptr();
        for (uint32_t j = 0; j < cnt; ++j) {
            noc_async_read(s_logits.get_noc_addr(row_tile_base + i + j), dst + j * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        cb_in0.push_back(cnt);
    }

    const uint32_t b_base = mt * 32u;
    const uint32_t n_valid = (b_base + 32u <= B_dec) ? 32u : (B_dec - b_base);
    const uint32_t top_rows = (n_valid < 16u) ? n_valid : 16u;
    const uint32_t bot_rows = (n_valid > 16u) ? (n_valid - 16u) : 0u;

    int32_t best_key[32];
    uint32_t best_idx[32];
    for (uint32_t r = 0; r < n_valid; ++r) {
        best_key[r] = -0x7FFFFFFF;
        best_idx[r] = 0u;
    }

    if (t_end > t_start) {
        cb_val_out.wait_front(1);
        cb_idx_out.wait_front(1);
        const uint16_t* val_u16 = reinterpret_cast<const uint16_t*>(cb_val_out.get_read_ptr());
        const float* idx_f32 = reinterpret_cast<const float*>(cb_idx_out.get_read_ptr());

        // Reduce ONLY 32 columns per valid row from the single TRISC output tile!
        for (uint32_t r = 0; r < top_rows; ++r) {
            int32_t bk = -0x7FFFFFFF;
            uint32_t bi = 0xFFFFFFFFu;
            const uint32_t f0_off = r * 16u;
            const uint32_t f1_off = 256u + f0_off;
            for (uint32_t c = 0; c < 16u; ++c) {
                const int32_t k0 = bf16_to_order_key(val_u16[f0_off + c]);
                if (k0 >= bk) {
                    const uint32_t idx0 = (static_cast<uint32_t>(idx_f32[f0_off + c]) << 5) + c;
                    if (k0 > bk || idx0 < bi) {
                        bk = k0;
                        bi = idx0;
                    }
                }
                const int32_t k1 = bf16_to_order_key(val_u16[f1_off + c]);
                if (k1 >= bk) {
                    const uint32_t idx1 = (static_cast<uint32_t>(idx_f32[f1_off + c]) << 5) + 16u + c;
                    if (k1 > bk || idx1 < bi) {
                        bk = k1;
                        bi = idx1;
                    }
                }
            }
            best_key[r] = bk;
            best_idx[r] = bi;
        }
        for (uint32_t r = 0; r < bot_rows; ++r) {
            int32_t bk = -0x7FFFFFFF;
            uint32_t bi = 0xFFFFFFFFu;
            const uint32_t f2_off = 512u + r * 16u;
            const uint32_t f3_off = 768u + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                const int32_t k0 = bf16_to_order_key(val_u16[f2_off + c]);
                if (k0 >= bk) {
                    const uint32_t idx0 = (static_cast<uint32_t>(idx_f32[f2_off + c]) << 5) + c;
                    if (k0 > bk || idx0 < bi) {
                        bk = k0;
                        bi = idx0;
                    }
                }
                const int32_t k1 = bf16_to_order_key(val_u16[f3_off + c]);
                if (k1 >= bk) {
                    const uint32_t idx1 = (static_cast<uint32_t>(idx_f32[f3_off + c]) << 5) + 16u + c;
                    if (k1 > bk || idx1 < bi) {
                        bk = k1;
                        bi = idx1;
                    }
                }
            }
            best_key[16u + r] = bk;
            best_idx[16u + r] = bi;
        }

        cb_val_out.pop_front(1);
        cb_idx_out.pop_front(1);
    }

    const uint32_t res_base = cb_res.get_write_ptr();
    const uint32_t my_off = g * 256u;
    volatile tt_l1_ptr int32_t* my_buf = reinterpret_cast<volatile tt_l1_ptr int32_t*>(res_base + my_off);
    for (uint32_t r = 0; r < n_valid; ++r) {
        my_buf[2u * r] = best_key[r];
        my_buf[2u * r + 1u] = static_cast<int32_t>(best_idx[r]);
    }

    const uint32_t sem_addr = get_semaphore(sem_id);
    if (g > 0u) {
        uint64_t dst_l1 = get_noc_addr(reducer_noc_x, reducer_noc_y, res_base + my_off);
        noc_async_write(res_base + my_off, dst_l1, n_valid * 8u);
        noc_async_write_barrier();
        uint64_t dst_sem = get_noc_addr(reducer_noc_x, reducer_noc_y, sem_addr);
        noc_semaphore_inc(dst_sem, 1);
    } else {
        volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sem_ptr, G - 1u);
        *sem_ptr = 0u;

        for (uint32_t wg = 1u; wg < G; ++wg) {
            volatile tt_l1_ptr int32_t* wb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(res_base + wg * 256u);
            for (uint32_t r = 0; r < n_valid; ++r) {
                int32_t k = wb[2u * r];
                uint32_t idx = static_cast<uint32_t>(wb[2u * r + 1u]);
                if (k > best_key[r] || (k == best_key[r] && idx < best_idx[r])) {
                    best_key[r] = k;
                    best_idx[r] = idx;
                }
            }
        }

        volatile tt_l1_ptr uint32_t* out_l1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res_base);
        for (uint32_t r = 0; r < n_valid; ++r) {
            out_l1[r] = best_idx[r];
        }
        noc_async_write(res_base, s_out.get_noc_addr(0, b_base * 4u), n_valid * 4u);
        noc_async_write_barrier();
    }
}
