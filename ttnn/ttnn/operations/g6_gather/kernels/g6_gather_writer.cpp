// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_gather writer (BRISC). Selects each output element with a RISC-V integer load/store (bits
// copied, never through unpacker/packer) and stores the result. Raw dataflow by design: no
// kernel_lib helper performs a data-dependent element select (op_design.md "Gap").
//   Regime A: extract_block (compact in place at the block head) + store_block
//   Regime B: select_row_group (in place over the idx page) + store_row_group

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_gather_common.hpp"

using namespace g6;

// Compiler-only memory fence: no load/store is moved across it.
FORCE_INLINE void compiler_fence() { asm volatile("" ::: "memory"); }

// Element offset, inside one row of the resident row group, of x column i (already clamped).
// The group holds [wt][fc][Rh rows][16]; for R <= 16 that collapses to (i & ~15) * R + (i & 15).
FORCE_INLINE uint32_t group_col_off(uint32_t i) {
    if constexpr (R <= FACE_DIM) {
        return (i & ~(FACE_DIM - 1)) * R + (i & (FACE_DIM - 1));
    } else {
        return (i / TILE_DIM) * (R * TILE_DIM) + ((i / FACE_DIM) & 1) * (rows_per_half * FACE_DIM) +
               (i & (FACE_DIM - 1));
    }
}

// Selects one 16-wide face row: out[c] = x_row[col(clamp(idx[c]))].
// Aliasing (in place, j*e <= j*4): all 16 idx (and x) loads precede the 16 stores; out[j..j+15]
// covers bytes [j*e, (j+16)*e), i.e. idx words < j+16, all read by then (rows run in ascending j).
// The compiler fence pins that order, also for bf16, whose uint16-over-uint32 stores strict
// aliasing would otherwise let the compiler move.
FORCE_INLINE void select_face_row(const elem_t* x_row, const uint32_t* idx, elem_t* out) {
    elem_t v[FACE_DIM];
#pragma GCC unroll 16
    for (uint32_t c = 0; c < FACE_DIM; ++c) {
        v[c] = x_row[group_col_off(clamp_index(idx[c]))];
    }
    compiler_fence();
#pragma GCC unroll 16
    for (uint32_t c = 0; c < FACE_DIM; ++c) {
        out[c] = v[c];
    }
}

// select_row_group: out over the idx page in place, `rows` face rows per (tile, face column) slot.
// x and idx/out share the slot layout [tile][fc][R-row slot][16], so row rr of the group reads x
// row rr (at x_rows + rr*16 [+ half]) and the column offset is position-independent.
FORCE_INLINE void select_row_group(const elem_t* x_rows, const uint32_t* idx, elem_t* out, uint32_t rows) {
    if constexpr (R == TILE_DIM) {
        constexpr uint32_t x_half_elems = 2 * FACE_ELEMS;  // second face-row half of a whole tile
        for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
            for (uint32_t half = 0; half < num_halves; ++half) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const elem_t* x_row = x_rows + half * x_half_elems;
                    for (uint32_t rr = 0; rr < FACE_DIM; ++rr) {
                        select_face_row(x_row, idx, out);
                        idx += FACE_DIM;
                        out += FACE_DIM;
                        x_row += FACE_DIM;
                    }
                }
            }
        }
    } else {
        constexpr uint32_t slot_elems = R * FACE_DIM;
        for (uint32_t slot = 0; slot < 2 * tensor_k_tiles; ++slot) {
            const uint32_t* idx_row = idx + slot * slot_elems;
            elem_t* out_row = out + slot * slot_elems;
            const elem_t* x_row = x_rows;
            for (uint32_t rr = 0; rr < rows; ++rr) {
                select_face_row(x_row, idx_row, out_row);
                idx_row += FACE_DIM;
                out_row += FACE_DIM;
                x_row += FACE_DIM;
            }
        }
    }
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    constexpr auto out_args = TensorAccessorArgs<num_common_ct_args>();
    const auto out_acc = TensorAccessor(out_args, out_addr, TILE_ELEMS * elem_bytes);

    if constexpr (regime == REGIME_WINDOW_LOOKUP) {
        for (uint32_t done = 0; done < num_units;) {
            const uint32_t nseg = (num_units - done) < segments_per_block ? (num_units - done) : segments_per_block;
            const uint32_t g0 = unit_start + done;
            const uint32_t g_end = g0 + nseg;
            cb_wait_front(cb_index, nseg);
            cb_wait_front(cb_x, nseg);
            const uint32_t win_l1 = get_read_ptr(cb_x);
            volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_index));

            // extract_block: element j moves from window j to byte j*e of the window area.
            // Ascending j is safe: dst j*e + e <= (j+1)*window_bytes, the next unread source.
            uint32_t j = 0;
            for (uint32_t g = g0; g < g_end; ++g) {
                const uint32_t p0 = (g % segs_per_tile) * segment_elems;
                for (uint32_t jj = 0; jj < segment_elems; ++jj, ++j) {
                    const uint32_t i = clamp_index(idx[j]);
                    const uint32_t off = x_elem_byte_off(p0 + jj, i) & (window_bytes - 1);
                    const elem_t v = *reinterpret_cast<volatile tt_l1_ptr elem_t*>(win_l1 + j * window_bytes + off);
                    *reinterpret_cast<volatile tt_l1_ptr elem_t*>(win_l1 + j * elem_bytes) = v;
                }
            }

            // store_block: one write per out tile the block touches.
            uint32_t l1 = win_l1;
            for (uint32_t g = g0; g < g_end;) {
                const uint32_t tile = g / segs_per_tile;
                const uint32_t seg = g % segs_per_tile;
                const uint32_t run = (segs_per_tile - seg) < (g_end - g) ? (segs_per_tile - seg) : (g_end - g);
                noc_async_write(l1, out_acc.get_noc_addr(tile, seg * out_seg_bytes), run * out_seg_bytes);
                l1 += run * out_seg_bytes;
                g += run;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_index, nseg);
            cb_pop_front(cb_x, nseg);
            done += nseg;
        }
    } else {
        const uint32_t row_first = unit_start * Q;
        const uint32_t row_end = (unit_start + num_units) * Q;
        for (uint32_t row = row_first; row < row_end;) {
            const uint32_t rows = group_rows(row, row_end, row_first);
            const uint32_t row_tile = row / TILE_DIM;
            [[maybe_unused]] const uint32_t fh = (row % TILE_DIM) / FACE_DIM;
            [[maybe_unused]] const uint32_t rr0 = row % FACE_DIM;
            cb_wait_front(cb_x, 1);
            cb_wait_front(cb_index, 1);
            compiler_fence();  // the NoC-landed rows are read through plain pointers from here on
            const uint32_t idx_l1 = get_read_ptr(cb_index);
            select_row_group(
                reinterpret_cast<const elem_t*>(get_read_ptr(cb_x)),
                reinterpret_cast<const uint32_t*>(idx_l1),
                reinterpret_cast<elem_t*>(idx_l1),
                rows);
            compiler_fence();  // every out[j] store is issued before the NoC reads the page

            // store_row_group: one write per (tile, face column) of the group's rows.
            uint32_t l1 = idx_l1;
            if constexpr (R == TILE_DIM) {
                for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                    noc_async_write(l1, out_acc.get_noc_addr(row_tile * tensor_k_tiles + kt), TILE_ELEMS * elem_bytes);
                    l1 += TILE_ELEMS * elem_bytes;
                }
            } else {
                const uint32_t out_bytes = rows * FACE_DIM * elem_bytes;
                for (uint32_t kt = 0; kt < tensor_k_tiles; ++kt) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        noc_async_write(
                            l1,
                            out_acc.get_noc_addr(
                                row_tile * tensor_k_tiles + kt, piece_elem_off(fh, fc, rr0) * elem_bytes),
                            out_bytes);
                        l1 += out_slot_bytes;
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_x, 1);
            cb_pop_front(cb_index, 1);
            row += rows;
        }
    }
    noc_async_write_barrier();
}
