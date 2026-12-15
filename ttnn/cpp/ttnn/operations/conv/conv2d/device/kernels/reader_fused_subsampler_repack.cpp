// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Subsampler Repack + Valid-Length Mask:
// Input:  x3       [B, 1, Tp*16, 256] TILE BF16  (B*(Tp/2) tile-rows x 8 tile-cols)
//         sub_lens [B, 16] ROW_MAJOR int32       (sub_lens[b, 2] = valid_t in 0..Tp)
// Output: out      [B, 1, Tp, 4096] TILE BF16    (B*(Tp/32) tile-rows x 128 tile-cols; 128 = 16 freq * 8 c_tiles)
//
// Each work unit u = (b, t_tile, c_tile) reads 16 consecutive input tiles (32 KB) ONCE from DRAM,
// then produces all 16 output tiles (f = 0..15) in L1 with zeroing for t >= valid_t and writes them to DRAM.
// Bit-exact (0.000000 max error), replaces to_layout(RM) + reshape + to_layout(TILE) + multiply(row_mask)!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t lens_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t start_u = get_arg_val<uint32_t>(3);
    const uint32_t num_u = get_arg_val<uint32_t>(4);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);     // Tp / 32 (14)
    constexpr uint32_t Ct = get_compile_time_arg_val(2);     // 256 / 32 (8)
    constexpr uint32_t F = get_compile_time_arg_val(3);      // 16
    constexpr uint32_t lens_stride = get_compile_time_arg_val(4);  // 64 bytes (16 * int32)
    constexpr uint32_t IS_BFP8 = get_compile_time_arg_val(5);

    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto lens_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<lens_args.next_compile_time_args_offset()>();

#ifdef COMPILE_FOR_NCRISC
    constexpr uint32_t cb_id_in = tt::CBIndex::c_3;    // 16 BF16 tiles (32 KB, NCRISC)
    constexpr uint32_t cb_id_out = tt::CBIndex::c_4;   // 4 BF16 tiles ring buffer (8 KB, NCRISC)
    constexpr uint32_t cb_id_lens = tt::CBIndex::c_5;  // B * 64 bytes (NCRISC)
#else
    constexpr uint32_t cb_id_in = tt::CBIndex::c_0;    // 16 BF16 tiles (32 KB, BRISC)
    constexpr uint32_t cb_id_out = tt::CBIndex::c_1;   // 4 BF16 tiles ring buffer (8 KB, BRISC)
    constexpr uint32_t cb_id_lens = tt::CBIndex::c_2;  // B * 64 bytes (BRISC)
#endif

    const uint32_t tile_bytes = get_tile_size(cb_id_in);
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_lens = TensorAccessor(lens_args, lens_addr);
    const auto s_out = TensorAccessor(out_args, out_addr);

    CircularBuffer cb_in(cb_id_in);
    CircularBuffer cb_out(cb_id_out);
    CircularBuffer cb_lens(cb_id_lens);

    // Read all B sub_lens rows once (22 * 64B = 1.4 KB)
    const uint32_t lens_l1 = cb_lens.get_write_ptr();
    for (uint32_t b = 0; b < B; ++b) {
        noc_async_read(s_lens.get_noc_addr(b), lens_l1 + b * lens_stride, lens_stride);
    }
    noc_async_read_barrier();
    const volatile tt_l1_ptr int32_t* lens_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(lens_l1);

    const uint32_t in_base_l1 = cb_in.get_write_ptr();
    const uint32_t out_base_l1 = cb_out.get_write_ptr();
    const uint32_t in_rows_per_b = Ht * F;  // Tp / 2 = 224
    const uint32_t out_Wt = F * Ct;         // 128
    const uint32_t HtCt = Ht * Ct;          // 112

    uint32_t out_slot = 0;

    for (uint32_t ui = 0; ui < num_u; ++ui) {
        const uint32_t u = start_u + ui;
        const uint32_t b = u / HtCt;
        const uint32_t rem = u - b * HtCt;
        const uint32_t t_tile = rem / Ct;
        const uint32_t c_tile = rem - t_tile * Ct;

        const uint32_t valid_t = static_cast<uint32_t>(lens_ptr[b * 16 + 2]);
        const uint32_t t_base = t_tile * 32;

        // Fast path: if entire 32-row time tile is beyond valid_t, just emit 16 zero tiles!
        if (t_base >= valid_t) {
            // Wait for any pending writes before reusing slot 0
            noc_async_writes_flushed();
            uint32_t* zbuf = reinterpret_cast<uint32_t*>(out_base_l1);
            constexpr uint32_t n_words = IS_BFP8 ? 272u : 512u;
            for (uint32_t i = 0; i < n_words; ++i) {
                zbuf[i] = 0;
            }
            const uint32_t out_row_base = (b * Ht + t_tile) * out_Wt + c_tile;
            for (uint32_t f = 0; f < F; ++f) {
                noc_async_write(out_base_l1, s_out.get_noc_addr(out_row_base + f * Ct), tile_bytes);
            }
            out_slot = 1;
            continue;
        }

        // Read all 16 input tiles for (b, t_tile, c_tile) in one burst
        const uint32_t in_tr_base = b * in_rows_per_b + t_tile * 16;
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t page_id = (in_tr_base + k) * Ct + c_tile;
            noc_async_read(s_x.get_noc_addr(page_id), in_base_l1 + k * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();

        const uint32_t out_row_base = (b * Ht + t_tile) * out_Wt + c_tile;
        const uint32_t valid_rows = (valid_t >= t_base + 32) ? 32u : (valid_t - t_base);

        // Emit all 16 freq output tiles directly from L1
        for (uint32_t f = 0; f < F; ++f) {
            // Ring of 4 output tile buffers: wait flushed every 4 tiles so we never overwrite in-flight writes
            if ((out_slot & 3u) == 0) {
                noc_async_writes_flushed();
            }
            const uint32_t dst_addr = out_base_l1 + (out_slot & 3u) * tile_bytes;
            if constexpr (IS_BFP8) {
                uint8_t* d_exp = reinterpret_cast<uint8_t*>(dst_addr);
                uint32_t* d_man = reinterpret_cast<uint32_t*>(dst_addr + 64);
                const uint32_t f_off4 = f * 4;
                // Top half: k = 0..7 -> output rows r = 0..15 (Faces 0 & 1)
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t s_addr = in_base_l1 + k * tile_bytes;
                    const uint8_t* s_exp = reinterpret_cast<const uint8_t*>(s_addr);
                    const uint32_t* s_man = reinterpret_cast<const uint32_t*>(s_addr + 64);
                    const uint32_t r0 = 2 * k;
                    const uint32_t r1 = r0 + 1;
                    uint32_t* d0_f0 = d_man + r0 * 4;
                    uint32_t* d0_f1 = d_man + 64 + r0 * 4;
                    uint32_t* d1_f0 = d_man + r1 * 4;
                    uint32_t* d1_f1 = d_man + 64 + r1 * 4;
                    if (r0 < valid_rows) {
                        d_exp[r0] = s_exp[f];
                        d_exp[16 + r0] = s_exp[16 + f];
                        const uint32_t* s0_f0 = s_man + f_off4;
                        const uint32_t* s0_f1 = s_man + 64 + f_off4;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d0_f0[j] = s0_f0[j];
                            d0_f1[j] = s0_f1[j];
                        }
                    } else {
                        d_exp[r0] = 0;
                        d_exp[16 + r0] = 0;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d0_f0[j] = 0;
                            d0_f1[j] = 0;
                        }
                    }
                    if (r1 < valid_rows) {
                        d_exp[r1] = s_exp[32 + f];
                        d_exp[16 + r1] = s_exp[48 + f];
                        const uint32_t* s1_f0 = s_man + 128 + f_off4;
                        const uint32_t* s1_f1 = s_man + 192 + f_off4;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d1_f0[j] = s1_f0[j];
                            d1_f1[j] = s1_f1[j];
                        }
                    } else {
                        d_exp[r1] = 0;
                        d_exp[16 + r1] = 0;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d1_f0[j] = 0;
                            d1_f1[j] = 0;
                        }
                    }
                }
                // Bottom half: k = 8..15 -> output rows r = 16..31 (Faces 2 & 3)
                for (uint32_t k = 8; k < 16; ++k) {
                    const uint32_t s_addr = in_base_l1 + k * tile_bytes;
                    const uint8_t* s_exp = reinterpret_cast<const uint8_t*>(s_addr);
                    const uint32_t* s_man = reinterpret_cast<const uint32_t*>(s_addr + 64);
                    const uint32_t r0 = 2 * k;
                    const uint32_t r1 = r0 + 1;
                    const uint32_t lr0 = r0 - 16;
                    const uint32_t lr1 = r1 - 16;
                    uint32_t* d0_f2 = d_man + 128 + lr0 * 4;
                    uint32_t* d0_f3 = d_man + 192 + lr0 * 4;
                    uint32_t* d1_f2 = d_man + 128 + lr1 * 4;
                    uint32_t* d1_f3 = d_man + 192 + lr1 * 4;
                    if (r0 < valid_rows) {
                        d_exp[32 + lr0] = s_exp[f];
                        d_exp[48 + lr0] = s_exp[16 + f];
                        const uint32_t* s0_f0 = s_man + f_off4;
                        const uint32_t* s0_f1 = s_man + 64 + f_off4;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d0_f2[j] = s0_f0[j];
                            d0_f3[j] = s0_f1[j];
                        }
                    } else {
                        d_exp[32 + lr0] = 0;
                        d_exp[48 + lr0] = 0;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d0_f2[j] = 0;
                            d0_f3[j] = 0;
                        }
                    }
                    if (r1 < valid_rows) {
                        d_exp[32 + lr1] = s_exp[32 + f];
                        d_exp[48 + lr1] = s_exp[48 + f];
                        const uint32_t* s1_f0 = s_man + 128 + f_off4;
                        const uint32_t* s1_f1 = s_man + 192 + f_off4;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d1_f2[j] = s1_f0[j];
                            d1_f3[j] = s1_f1[j];
                        }
                    } else {
                        d_exp[32 + lr1] = 0;
                        d_exp[48 + lr1] = 0;
                        for (uint32_t j = 0; j < 4; ++j) {
                            d1_f2[j] = 0;
                            d1_f3[j] = 0;
                        }
                    }
                }
            } else {
            uint32_t* dst = reinterpret_cast<uint32_t*>(dst_addr);
            const uint32_t f_off = f * 8;

            // Top half: k = 0..7 -> output rows r = 0..15 (Faces 0 & 1)
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(in_base_l1 + k * tile_bytes);
                const uint32_t r0 = 2 * k;
                const uint32_t r1 = r0 + 1;
                uint32_t* d0_f0 = dst + r0 * 8;
                uint32_t* d0_f1 = dst + 128 + r0 * 8;
                uint32_t* d1_f0 = dst + r1 * 8;
                uint32_t* d1_f1 = dst + 128 + r1 * 8;
                if (r0 < valid_rows) {
                    const uint32_t* s0_f0 = src + f_off;
                    const uint32_t* s0_f1 = src + 128 + f_off;
                    for (uint32_t j = 0; j < 8; ++j) {
                        d0_f0[j] = s0_f0[j];
                        d0_f1[j] = s0_f1[j];
                    }
                } else {
                    for (uint32_t j = 0; j < 8; ++j) {
                        d0_f0[j] = 0;
                        d0_f1[j] = 0;
                    }
                }
                if (r1 < valid_rows) {
                    const uint32_t* s1_f0 = src + 256 + f_off;
                    const uint32_t* s1_f1 = src + 384 + f_off;
                    for (uint32_t j = 0; j < 8; ++j) {
                        d1_f0[j] = s1_f0[j];
                        d1_f1[j] = s1_f1[j];
                    }
                } else {
                    for (uint32_t j = 0; j < 8; ++j) {
                        d1_f0[j] = 0;
                        d1_f1[j] = 0;
                    }
                }
            }

            // Bottom half: k = 8..15 -> output rows r = 16..31 (Faces 2 & 3)
            for (uint32_t k = 8; k < 16; ++k) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(in_base_l1 + k * tile_bytes);
                const uint32_t r0 = 2 * k;
                const uint32_t r1 = r0 + 1;
                const uint32_t lr0 = r0 - 16;
                const uint32_t lr1 = r1 - 16;
                uint32_t* d0_f2 = dst + 256 + lr0 * 8;
                uint32_t* d0_f3 = dst + 384 + lr0 * 8;
                uint32_t* d1_f2 = dst + 256 + lr1 * 8;
                uint32_t* d1_f3 = dst + 384 + lr1 * 8;
                if (r0 < valid_rows) {
                    const uint32_t* s0_f0 = src + f_off;
                    const uint32_t* s0_f1 = src + 128 + f_off;
                    for (uint32_t j = 0; j < 8; ++j) {
                        d0_f2[j] = s0_f0[j];
                        d0_f3[j] = s0_f1[j];
                    }
                } else {
                    for (uint32_t j = 0; j < 8; ++j) {
                        d0_f2[j] = 0;
                        d0_f3[j] = 0;
                    }
                }
                if (r1 < valid_rows) {
                    const uint32_t* s1_f0 = src + 256 + f_off;
                    const uint32_t* s1_f1 = src + 384 + f_off;
                    for (uint32_t j = 0; j < 8; ++j) {
                        d1_f2[j] = s1_f0[j];
                        d1_f3[j] = s1_f1[j];
                    }
                } else {
                    for (uint32_t j = 0; j < 8; ++j) {
                        d1_f2[j] = 0;
                        d1_f3[j] = 0;
                    }
                }
            }
            }

            noc_async_write(dst_addr, s_out.get_noc_addr(out_row_base + f * Ct), tile_bytes);
            ++out_slot;
        }
    }

    noc_async_write_barrier();
}
