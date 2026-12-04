// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_slice gather kernel (Refinement 7): the general path. Any rank (<= 8, left-padded), any positive step on any
// dim, any 1/2/4-byte element type, ROW_MAJOR or 32x32 TILE pages, any input and output placement the
// TensorAccessor addresses (DRAM / L1 interleaved, height / width / block / ND sharded). It answers every call the
// streaming page / stick programs (g6_slice_reader + g6_slice_writer, g6_slice_lean) do not take.
//
// One instance runs on each data-movement RISC of a core (BRISC and NCRISC), each over its own contiguous range of
// output pages with its own scratch (cb_in_scratch, cb_out_scratch). Per output page:
//   ROW_MAJOR: the page is one row segment [c0, c0 + out_pe) of an output row. Its elements come from one input row
//              (begin + index * step on every row dim); the input pages (row segments) that hold them are read one
//              byte window at a time (64-B aligned start), and the RISC copies the selected elements (stride `step`
//              on the last dim) into the output slot. A segment wider than one out slot is written in chunks.
//   TILE:      the page is one 32x32 output tile. Output rows map to input rows begin + h * step (grouped into bands
//              that share an input tile row), output columns to input columns; each band reads the distinct input
//              tiles it needs (up to in_slots per barrier) and the RISC copies each element at its face position.
// Output pages are written from a ring of out_slots slots (one write barrier per wrap).
//
// Raw NoC on purpose: no kernel_lib dataflow helper gathers strided elements across pages (no compute kernel exists
// in this op; there is no CB handshake: both scratch CBs are this kernel's private L1).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MAXR = 8;
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t READ_ALIGN = 64;

template <uint32_t E>
FORCE_INLINE void copy_elem(uint32_t dst, uint32_t src) {
    if constexpr (E == 4) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    } else if constexpr (E == 2) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    } else {
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    }
}

// Byte offset of element (r, c) inside a 32x32 tile of 16x16 faces stored face by face, row-major in a face.
template <uint32_t E>
FORCE_INLINE uint32_t tile_offset(uint32_t r, uint32_t c) {
    return ((((r >> 4) << 1) | (c >> 4)) * (FACE_DIM * FACE_DIM) + (r & 15) * FACE_DIM + (c & 15)) * E;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_scratch = get_compile_time_arg_val(1);
    constexpr uint32_t E = get_compile_time_arg_val(2);
    constexpr bool TILED = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t in_slot_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t in_slots = get_compile_time_arg_val(6);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t out_slot_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t out_slots = get_compile_time_arg_val(9);
    // ROW_MAJOR mode. 1 = batch (host: every output page is one whole output row drawn from one input page, inside one
    // read window and one out slot): in_slots rows are read under ONE barrier, then copied and written.
    // 2 = runs (host: whole unit-step rows, same aligned page size in and out): a run of consecutive rows contiguous in
    // both tensors (TensorAccessor::num_contiguous_pages: inside one shard) moves as one read and one write.
    constexpr uint32_t RM_MODE = get_compile_time_arg_val(10);
    constexpr bool RM_BATCH = RM_MODE == 1;
    constexpr bool RM_RUNS = RM_MODE == 2;
    constexpr auto in_args = TensorAccessorArgs<11>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    static_assert(E == 1 || E == 2 || E == 4, "1, 2 or 4-byte elements");
    static_assert(!RM_BATCH || (!TILED && out_slots == in_slots), "batch mode: ROW_MAJOR, one out slot per in slot");
    static_assert(!RM_RUNS || (!TILED && in_page_bytes == out_page_bytes), "runs mode: ROW_MAJOR, same aligned page");

    // Common runtime args: addresses (patched on a plan-cache hit), then the padded-rank geometry.
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    uint32_t out_shape[MAXR], begin[MAXR], step[MAXR], in_stride[MAXR];
    for (uint32_t d = 0; d < MAXR; ++d) {
        out_shape[d] = get_common_arg_val<uint32_t>(2 + d);
        begin[d] = get_common_arg_val<uint32_t>(2 + MAXR + d);
        step[d] = get_common_arg_val<uint32_t>(2 + 2 * MAXR + d);
        in_stride[d] = get_common_arg_val<uint32_t>(2 + 3 * MAXR + d);
    }
    // ROW_MAJOR: elements per input / output page and pages per row. TILE: input / output tile rows and columns.
    const uint32_t in_a = get_common_arg_val<uint32_t>(2 + 4 * MAXR);
    const uint32_t in_b = get_common_arg_val<uint32_t>(3 + 4 * MAXR);
    const uint32_t out_a = get_common_arg_val<uint32_t>(4 + 4 * MAXR);
    const uint32_t out_b = get_common_arg_val<uint32_t>(5 + 4 * MAXR);

    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);
    if (num_pages == 0) {
        return;
    }

    const auto src = TensorAccessor(in_args, in_addr, in_page_bytes);
    const auto dst = TensorAccessor(out_args, out_addr, out_page_bytes);
    // Slots start on a READ_ALIGN boundary (the host adds READ_ALIGN bytes of slack to each scratch CB).
    const uint32_t in_base = (get_write_ptr(cb_in_scratch) + READ_ALIGN - 1) & ~(READ_ALIGN - 1);
    const uint32_t out_base = (get_write_ptr(cb_out_scratch) + READ_ALIGN - 1) & ~(READ_ALIGN - 1);

    // Odometer over the output's lead dims: ROW_MAJOR dims 0..6 (the row), TILE dims 0..5 (the image).
    constexpr uint32_t LEAD = TILED ? MAXR - 2 : MAXR - 1;
    uint32_t idx[MAXR];
    uint32_t inner_a, inner_b;  // ROW_MAJOR: (segment, -); TILE: (tile row, tile column)
    {
        uint32_t p = start_page;
        if constexpr (TILED) {
            inner_b = p % out_b;
            p /= out_b;
            inner_a = p % out_a;
            p /= out_a;
        } else {
            inner_a = p % out_b;  // out_b = output pages per row
            p /= out_b;
            inner_b = 0;
        }
        for (int32_t d = LEAD - 1; d >= 0; --d) {
            idx[d] = p % out_shape[d];
            p /= out_shape[d];
        }
    }
    auto lead_in_index = [&]() -> uint32_t {
        uint32_t v = 0;
        for (uint32_t d = 0; d < LEAD; ++d) {
            v += (begin[d] + idx[d] * step[d]) * in_stride[d];
        }
        return v;
    };
    auto advance_lead = [&]() {
        for (int32_t d = LEAD - 1; d >= 0; --d) {
            if (++idx[d] < out_shape[d]) {
                return;
            }
            idx[d] = 0;
        }
    };

    const uint32_t W_out = out_shape[MAXR - 1];
    const uint32_t bw = begin[MAXR - 1], sw = step[MAXR - 1];
    uint32_t lead_in = lead_in_index();
    uint32_t written = 0;

    auto copy_run = [&](uint32_t s, uint32_t t, uint32_t cnt) {
        if (sw == 1 && E < 4 && ((s ^ t) & 3) == 0) {
            // Contiguous, same word phase: bytes to the word boundary, words, then the tail.
            uint32_t bytes = cnt * E;
            while (bytes && (s & 3)) {
                copy_elem<1>(t++, s++);
                --bytes;
            }
            for (; bytes >= 4; bytes -= 4, s += 4, t += 4) {
                copy_elem<4>(t, s);
            }
            for (; bytes; --bytes) {
                copy_elem<1>(t++, s++);
            }
        } else {
            for (uint32_t j = 0; j < cnt; ++j, s += sw * E, t += E) {
                copy_elem<E>(t, s);
            }
        }
    };

    // Input row index, updated per output row (odometer deltas; no multiply per row).
    uint32_t delta[MAXR], wrap[MAXR];
    for (uint32_t d = 0; d < LEAD; ++d) {
        delta[d] = step[d] * in_stride[d];
        wrap[d] = (out_shape[d] - 1) * delta[d];
    }
    auto next_row = [&]() {
        for (int32_t d = LEAD - 1; d >= 0; --d) {
            if (++idx[d] < out_shape[d]) {
                lead_in += delta[d];
                return;
            }
            idx[d] = 0;
            lead_in -= wrap[d];
        }
    };

    if constexpr (RM_RUNS) {
        constexpr uint32_t A = in_page_bytes;
        const uint32_t max_rows = in_slot_bytes / A;
        const bool unit_rows = LEAD > 0 && delta[LEAD - 1] == 1;  // consecutive output rows read consecutive input rows
        const bool stride_one = src.contiguous_page_stride() == 1 && dst.contiguous_page_stride() == 1;
        uint32_t slot = 0;
        for (uint32_t n = 0; n < num_pages;) {
            const uint32_t in_page = lead_in;  // one page per row (in_ppr == 1)
            const uint32_t out_page = start_page + n;
            uint32_t r = 1;
            if (unit_rows && stride_one) {
                r = out_shape[LEAD - 1] - idx[LEAD - 1];  // rows left in this innermost run
                r = (num_pages - n < r) ? num_pages - n : r;
                r = (max_rows < r) ? max_rows : r;
                const uint32_t ri = src.num_contiguous_pages(in_page, in_page + r);
                r = (ri < r) ? ri : r;
                const uint32_t ro = dst.num_contiguous_pages(out_page, out_page + r);
                r = (ro < r) ? ro : r;
            }
            const uint32_t buf = in_base + slot * in_slot_bytes;
            noc_async_write_barrier();  // this slot's previous write is done (two slots: one write in flight)
            noc_async_read(src.get_noc_addr(in_page), buf, r * A);
            noc_async_read_barrier();
            noc_async_write(buf, dst.get_noc_addr(out_page), r * A);
            for (uint32_t k = 0; k < r; ++k) {
                next_row();
            }
            n += r;
            slot ^= 1;
        }
    } else if constexpr (!TILED && RM_BATCH) {
        const uint32_t in_ppr = in_b;
        const uint32_t span = (W_out - 1) * sw + 1;  // input elements one output row spans
        const uint32_t lo = (bw * E) & ~(READ_ALIGN - 1);
        const uint32_t hi = (bw + span) * E;
        const uint32_t src_off = bw * E - lo;
        // A unit-step row whose begin is read-aligned lands where it is stored: read into the out slot, no copy.
        const bool direct = src_off == 0 && sw == 1;
        for (uint32_t n = 0; n < num_pages; n += in_slots) {
            const uint32_t b = (num_pages - n < in_slots) ? num_pages - n : in_slots;
            if (direct) {
                noc_async_write_barrier();  // the previous batch's writes left the out slots
            }
            const uint32_t land = direct ? out_base : in_base;
            const uint32_t land_stride = direct ? out_slot_bytes : in_slot_bytes;
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_read(src.get_noc_addr(lead_in * in_ppr, lo), land + j * land_stride, hi - lo);
                next_row();
            }
            noc_async_read_barrier();
            if (!direct) {
                noc_async_write_barrier();  // the previous batch's writes left the out slots
                for (uint32_t j = 0; j < b; ++j) {
                    copy_run(in_base + j * in_slot_bytes + src_off, out_base + j * out_slot_bytes, W_out);
                }
            }
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_write(out_base + j * out_slot_bytes, dst.get_noc_addr(start_page + n + j), W_out * E);
            }
        }
    } else if constexpr (!TILED) {
        const uint32_t in_pe = in_a, in_ppr = in_b, out_pe = out_a, out_ppr = out_b;
        constexpr uint32_t out_chunk_elems = out_slot_bytes / E;  // a multiple of READ_ALIGN / E (host)
        constexpr uint32_t in_window_elems = (in_slot_bytes - READ_ALIGN) / E;
        for (uint32_t n = 0; n < num_pages; ++n) {
            const uint32_t seg = inner_a;
            const uint32_t c_lo = seg * out_pe;
            const uint32_t c_hi = (c_lo + out_pe < W_out) ? c_lo + out_pe : W_out;
            const uint32_t out_page_id = start_page + n;  // output pages are walked in page order
            for (uint32_t c0 = c_lo; c0 < c_hi; c0 += out_chunk_elems) {
                const uint32_t c1 = (c0 + out_chunk_elems < c_hi) ? c0 + out_chunk_elems : c_hi;
                const uint32_t slot = out_base + (written % out_slots) * out_slot_bytes;
                if (written >= out_slots && written % out_slots == 0) {
                    noc_async_write_barrier();
                }
                // Gather elements c0..c1 of this output row into the slot.
                uint32_t k = c0;
                uint32_t ic = bw + c0 * sw;
                while (k < c1) {
                    const uint32_t p = ic / in_pe;
                    const uint32_t off = ic - p * in_pe;
                    uint32_t cnt = (in_pe - off + sw - 1) / sw;  // elements of this input page
                    if (cnt > c1 - k) {
                        cnt = c1 - k;
                    }
                    const uint32_t max_cnt = (in_window_elems - 1) / sw + 1;
                    if (cnt > max_cnt) {
                        cnt = max_cnt;
                    }
                    const uint32_t lo = (off * E) & ~(READ_ALIGN - 1);
                    const uint32_t hi = (off + (cnt - 1) * sw + 1) * E;
                    noc_async_read(src.get_noc_addr(lead_in * in_ppr + p, lo), in_base, hi - lo);
                    noc_async_read_barrier();
                    copy_run(in_base + off * E - lo, slot + (k - c0) * E, cnt);
                    k += cnt;
                    ic += cnt * sw;
                }
                noc_async_write(slot, dst.get_noc_addr(out_page_id, (c0 - c_lo) * E), (c1 - c0) * E);
                ++written;
            }
            if (++inner_a == out_ppr) {
                inner_a = 0;
                advance_lead();
                lead_in = lead_in_index();
            }
        }
    } else {
        const uint32_t in_ht = in_a, in_wt = in_b, out_ht = out_a, out_wt = out_b;
        const uint32_t H_out = out_shape[MAXR - 2];
        const uint32_t bh = begin[MAXR - 2], sh = step[MAXR - 2];
        uint8_t col_tile_idx[TILE_DIM];  // index into col_tiles of output column c
        uint8_t col_in_off[TILE_DIM];    // input column inside its tile
        uint32_t col_tiles[TILE_DIM];    // distinct input tile columns of this output tile column
        for (uint32_t n = 0; n < num_pages; ++n) {
            const uint32_t th = inner_a, tw = inner_b;
            const uint32_t h0 = th * TILE_DIM, w0 = tw * TILE_DIM;
            const uint32_t nrows = (H_out - h0 < TILE_DIM) ? H_out - h0 : TILE_DIM;
            const uint32_t ncols = (W_out - w0 < TILE_DIM) ? W_out - w0 : TILE_DIM;
            uint32_t ntiles = 0;
            for (uint32_t c = 0; c < ncols; ++c) {
                const uint32_t iw = bw + (w0 + c) * sw;
                const uint32_t t = iw / TILE_DIM;
                if (ntiles == 0 || col_tiles[ntiles - 1] != t) {
                    col_tiles[ntiles++] = t;
                }
                col_tile_idx[c] = ntiles - 1;
                col_in_off[c] = iw % TILE_DIM;
            }
            const uint32_t slot = out_base + (written % out_slots) * out_slot_bytes;
            if (written >= out_slots && written % out_slots == 0) {
                noc_async_write_barrier();
            }
            if (nrows < TILE_DIM || ncols < TILE_DIM) {
                // Partial tile: its padding is zero.
                for (uint32_t b = 0; b < out_page_bytes; b += 4) {
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + b) = 0;
                }
            }
            const uint32_t image_base = lead_in * in_ht;
            uint32_t r = 0;
            while (r < nrows) {
                const uint32_t tr = (bh + (h0 + r) * sh) / TILE_DIM;
                uint32_t r_end = r + 1;
                while (r_end < nrows && (bh + (h0 + r_end) * sh) / TILE_DIM == tr) {
                    ++r_end;
                }
                for (uint32_t t0 = 0; t0 < ntiles; t0 += in_slots) {
                    const uint32_t t1 = (t0 + in_slots < ntiles) ? t0 + in_slots : ntiles;
                    for (uint32_t t = t0; t < t1; ++t) {
                        noc_async_read(
                            src.get_noc_addr((image_base + tr) * in_wt + col_tiles[t]),
                            in_base + (t - t0) * in_slot_bytes,
                            in_page_bytes);
                    }
                    noc_async_read_barrier();
                    for (uint32_t rr = r; rr < r_end; ++rr) {
                        const uint32_t ir = (bh + (h0 + rr) * sh) % TILE_DIM;
                        for (uint32_t c = 0; c < ncols; ++c) {
                            const uint32_t ti = col_tile_idx[c];
                            if (ti < t0 || ti >= t1) {
                                continue;
                            }
                            copy_elem<E>(
                                slot + tile_offset<E>(rr, c),
                                in_base + (ti - t0) * in_slot_bytes + tile_offset<E>(ir, col_in_off[c]));
                        }
                    }
                }
                r = r_end;
            }
            noc_async_write(slot, dst.get_noc_addr(start_page + n), out_page_bytes);
            ++written;
            if (++inner_b == out_wt) {
                inner_b = 0;
                if (++inner_a == out_ht) {
                    inner_a = 0;
                    advance_lead();
                    lead_in = lead_in_index();
                }
            }
        }
    }
    noc_async_write_barrier();
}
