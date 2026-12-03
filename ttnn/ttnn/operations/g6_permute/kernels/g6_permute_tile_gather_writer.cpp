// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute generic regime tile_gather, writer: gather_block + store_block.
// Output element (t, y, x) of the block (t = tile within the block, y/x = row/col in that tile) reads
// staging element T[t] + Y[y] + X[x]: every case of the regime is separable, so three 32-entry tables
// (built once, T per block for kind 4) replace any index arithmetic in the inner loop.
//   table kinds: 0 staged tile index (x 1024 elements), 1 tile row R(v), 2 tile col C(v),
//                3 kind-4 staging row i (x 32 rows), 4 kind-4 staging row j, 5 kind-4 element.
// Output positions outside the logical shape take pad_bits when fill_pad (a permute that exposes new
// tile padding); a pure tile transpose copies the input's padding, as ttnn does.
// 2- and 4-byte dtypes move raw words (every bit survives). bfloat8_b (kinds 2 and 3) re-blocks each
// output face row: the shared exponent is the largest element exponent of its 16 values and every
// mantissa is shifted to it (exact for values that fit the new block, truncated otherwise).
// Raw dataflow: no kernel_lib helper gathers tile elements on a data-movement RISC.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_generic_common.hpp"

using namespace g6_permute_generic;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);
constexpr uint32_t kind = get_compile_time_arg_val(2);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(3);
constexpr uint32_t elem_bytes = get_compile_time_arg_val(4);  // 1 = bfloat8_b
constexpr uint32_t y_table = get_compile_time_arg_val(5);
constexpr uint32_t x_table = get_compile_time_arg_val(6);
constexpr uint32_t t_table = get_compile_time_arg_val(7);
constexpr uint32_t out_rows = get_compile_time_arg_val(8);
constexpr uint32_t out_cols = get_compile_time_arg_val(9);
constexpr uint32_t span_extent = get_compile_time_arg_val(10);  // logical size of the spanned output dim
constexpr uint32_t out_tile_stride = get_compile_time_arg_val(11);
constexpr bool fill_pad = get_compile_time_arg_val(12) != 0;
constexpr uint32_t pad_bits = get_compile_time_arg_val(13);
constexpr uint32_t row_stage_elems = get_compile_time_arg_val(14);  // kind 4
constexpr uint32_t rows_h = get_compile_time_arg_val(15);
constexpr uint32_t out_aligned_page_bytes = get_compile_time_arg_val(16);
constexpr auto output_args = TensorAccessorArgs<17>();

constexpr bool is_bfp8 = elem_bytes == 1;

FORCE_INLINE uint32_t table_entry(uint32_t table, uint32_t v) {
    switch (table) {
        case 0: return v * 1024;
        case 1: return tile_row_off(v);
        case 2: return tile_col_off(v);
        case 3: return v * 32 * row_stage_elems;
        case 4: return v * row_stage_elems;
        default: return v;
    }
}

template <typename E>
FORCE_INLINE void gather_tiles(
    uint32_t src_addr,
    uint32_t dst_addr,
    uint32_t nT,
    uint32_t ymax,
    uint32_t xmax,
    const uint32_t* T,
    const uint32_t* Y,
    const uint32_t* X,
    const uint32_t* R,
    const uint32_t* C) {
    const E* src = reinterpret_cast<const E*>(src_addr);
    const E pad = static_cast<E>(pad_bits);
    for (uint32_t t = 0; t < nT; ++t) {
        E* dt = reinterpret_cast<E*>(dst_addr) + t * 1024;
        const uint32_t tb = T[t];
        for (uint32_t y = 0; y < 32; ++y) {
            E* drow = dt + R[y];
            if (y < ymax) {
                const E* srow = src + tb + Y[y];
                uint32_t x = 0;
                for (; x < xmax; ++x) {
                    drow[C[x]] = srow[X[x]];
                }
                for (; x < 32; ++x) {
                    drow[C[x]] = pad;
                }
            } else {
                for (uint32_t x = 0; x < 32; ++x) {
                    drow[C[x]] = pad;
                }
            }
        }
    }
}

// bfloat8_b tile: 64 exponent bytes (face f, row r at f * 16 + r), then 1024 sign|mantissa bytes in
// face order. A table value V = staged_tile * 1024 + element.
FORCE_INLINE void gather_tiles_bfp8(
    uint32_t src_addr,
    uint32_t dst_addr,
    uint32_t nT,
    uint32_t ymax,
    uint32_t xmax,
    const uint32_t* T,
    const uint32_t* Y,
    const uint32_t* X) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_addr);
    for (uint32_t t = 0; t < nT; ++t) {
        uint8_t* dt = reinterpret_cast<uint8_t*>(dst_addr) + t * tile_bytes;
        const uint32_t tb = T[t];
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t y = (f >> 1) * 16 + r;
                const uint32_t x0 = (f & 1) * 16;
                uint32_t exps[16];
                uint32_t mants[16];
                int32_t e_out = -1000;
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t x = x0 + c;
                    uint32_t e = 0, m = 0;
                    if (y < ymax && x < xmax) {
                        const uint32_t v = tb + Y[y] + X[x];
                        const uint8_t* stile = src + (v >> 10) * tile_bytes;
                        const uint32_t el = v & 1023u;
                        e = stile[el >> 4];
                        m = stile[64 + el];
                        const uint32_t mag = m & 0x7Fu;
                        if (mag != 0) {
                            const int32_t eff = static_cast<int32_t>(e) - 6 + (31 - __builtin_clz(mag));
                            if (eff > e_out) {
                                e_out = eff;
                            }
                        }
                    }
                    exps[c] = e;
                    mants[c] = m;
                }
                uint8_t* dm = dt + 64 + f * 256 + r * 16;
                if (e_out < 0) {  // all zero (or no live value): exponent 0, signs kept
                    dt[f * 16 + r] = 0;
                    for (uint32_t c = 0; c < 16; ++c) {
                        dm[c] = static_cast<uint8_t>(mants[c] & 0x80u);
                    }
                    continue;
                }
                dt[f * 16 + r] = static_cast<uint8_t>(e_out);
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t mag = mants[c] & 0x7Fu;
                    const int32_t d = static_cast<int32_t>(exps[c]) - e_out;
                    uint32_t out;
                    if (d >= 0) {
                        out = mag << d;
                    } else {
                        out = (-d) >= 7 ? 0 : (mag >> (-d));
                    }
                    dm[c] = static_cast<uint8_t>((mants[c] & 0x80u) | (out & 0x7Fu));
                }
            }
        }
    }
}

void kernel_main() {
    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    Odometer odo;
    odo.load();
    const auto output = TensorAccessor(output_args, output_addr, out_aligned_page_bytes);
    const uint32_t scratch = align64(get_write_ptr(cb_scratch));

    uint32_t T[32], Y[32], X[32], R[32], C[32];
    for (uint32_t v = 0; v < 32; ++v) {
        T[v] = table_entry(t_table, v);
        Y[v] = table_entry(y_table, v);
        X[v] = table_entry(x_table, v);
        R[v] = tile_row_off(v);
        C[v] = tile_col_off(v);
    }

    for (; remaining > 0; --remaining) {
        if constexpr (kind == 4) {
            if (odo.acc[5] >= rows_h) {
                odo.advance();
                continue;
            }
        }
        uint32_t nT = 1;
        if constexpr (kind != 2) {
            nT = min_u32(32, span_extent - odo.acc[4]);
        }
        uint32_t ymax = 32, xmax = 32;
        if constexpr (fill_pad) {
            ymax = min_u32(32, out_rows - odo.acc[2]);
            xmax = min_u32(32, out_cols - odo.acc[3]);
        }
        if constexpr (kind == 4) {
            // Staged face rows sit at byte shift and 64 + shift of their 128-B slot (reader).
            const uint32_t shift = ((tile_row_off(odo.acc[6]) * elem_bytes) & 63u) / elem_bytes;
            for (uint32_t v = 0; v < 32; ++v) {
                T[v] = shift + (v >> 4) * (64 / elem_bytes) + (v & 15u);
            }
        }

        cb_wait_front(cb_stage, 1);
        // The previous block's writes read the scratch tiles.
        noc_async_writes_flushed();
        compiler_fence();
        const uint32_t staged = align64(get_read_ptr(cb_stage));
        if constexpr (is_bfp8) {
            gather_tiles_bfp8(staged, scratch, nT, ymax, xmax, T, Y, X);
        } else if constexpr (elem_bytes == 4) {
            gather_tiles<uint32_t>(staged, scratch, nT, ymax, xmax, T, Y, X, R, C);
        } else {
            gather_tiles<uint16_t>(staged, scratch, nT, ymax, xmax, T, Y, X, R, C);
        }
        compiler_fence();
        cb_pop_front(cb_stage, 1);

        uint32_t slot = scratch;
        uint32_t tile = odo.acc[1];
        for (uint32_t t = 0; t < nT; ++t) {
            noc_async_write(slot, output.get_noc_addr(tile), tile_bytes);
            slot += tile_bytes;
            tile += out_tile_stride;
        }
        odo.advance();
    }
    noc_async_write_barrier();
}
