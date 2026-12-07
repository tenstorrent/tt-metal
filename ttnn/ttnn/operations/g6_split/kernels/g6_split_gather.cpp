// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split gather kernel — block operation `gather_page` (regime B of op_design.md, R2).
//
// Used when an output page is NOT a single whole input page:
//   * TILE, cut along H or W at an offset that is not a multiple of 32 (element shift inside
//     tiles; a bfloat8_b / bfloat4_b input yields bfloat16 for such pieces, like ttnn.split);
//   * ROW_MAJOR, cut along the last dim, or input/output page widths differ (sharded RM), or
//     rows too wide for the permute CB.
// Each instance owns a contiguous range of the global output-page enumeration
// (piece 0's pages, then piece 1's, ...). Two instances run per core — one on NCRISC/NoC0
// and one on BRISC/NoC1 — with disjoint ranges and their own L1 scratch CB.
//
// Per output page: read the source bytes (whole source tiles, or the aligned-down byte span
// of each source row segment) into scratch, assemble the output page in a stage buffer with
// RISC copies, write it. Pages that ARE whole input pages (shift 0, same dtype) skip the
// assembly and are read straight into the stage buffer.
//
// Raw dataflow API: kernel_lib has no helper for intra-page element gathers (tile face
// shuffles, row byte ranges) or for bfp -> bf16 decode on a data-movement core.
//
// CT args:
//   [0] cb_scratch        this instance's L1 scratch CB (scratch | stage0 | stage1 [| RM tables])
//   [1] layout            0 = TILE, 1 = ROW_MAJOR
//   [2] in_fmt            0 = plain element type, 1 = bfloat8_b, 2 = bfloat4_b
//   [3] es                element size in bytes of the plain element type (TILE shift / RM copy)
//   [4] scratch_bytes     [5] stage_bytes (one stage buffer)
//   [6] num_acc_groups    [7] split_is_last (1 = cut along the last dim)
//   TILE: [8] outer  [9] Ht_in  [10] Wt_in  [11] in_tile_bytes (aligned)  [12] split_is_h
//   RM:   [8] outer  [9] N_d    [10] inner_rows  [11] W_in  [12] pw_in  [13] ppr_in
//         [14] in_apsz  [15..18] pw of output group 0..3 (0 = whole piece row)
//   [19..26] piece table CT block (g6_split_pieces.hpp), lengths in ELEMENTS along the split dim
//   [27..] TensorAccessorArgs(x), then PIECE_ACC_GROUPS x TensorAccessorArgs (output groups)
// Common RT: [0] x address, [1..] piece table
// Per-core RT: [0] g_begin, [1] g_count (global output pages)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "g6_split_pieces.hpp"

namespace {

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t READ_ALIGN = 64;  // NoC source/destination alignment kept for every read

// L1 -> L1 copy by the RISC. Word loop when src/dst share 4-byte alignment; otherwise a
// funnel shift over aligned 32-bit loads (reads up to 3 bytes past the source run, which
// always lies inside the scratch / tile buffers).
FORCE_INLINE void copy_bytes(uint32_t dst, uint32_t src, uint32_t n) {
    volatile tt_l1_ptr uint8_t* d8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    volatile tt_l1_ptr uint8_t* s8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    uint32_t i = 0;
    while (i < n && ((dst + i) & 3)) {
        d8[i] = s8[i];
        ++i;
    }
    const uint32_t words = (n - i) >> 2;
    volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + i);
    const uint32_t s_at = src + i;
    if ((s_at & 3) == 0) {
        volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_at);
        for (uint32_t w = 0; w < words; ++w) {
            d32[w] = s32[w];
        }
    } else if (words) {
        const uint32_t sh = (s_at & 3) * 8;
        volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_at & ~3u);
        uint32_t cur = s32[0];
        for (uint32_t w = 0; w < words; ++w) {
            const uint32_t nxt = s32[w + 1];
            d32[w] = (cur >> sh) | (nxt << (32 - sh));
            cur = nxt;
        }
    }
    i += words << 2;
    while (i < n) {
        d8[i] = s8[i];
        ++i;
    }
}

FORCE_INLINE void zero_bytes(uint32_t dst, uint32_t n) {
    volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    for (uint32_t w = 0; w < n; ++w) {
        d[w] = 0;
    }
}

// Element (r, c) of a 32x32 tile in face order.
FORCE_INLINE uint32_t tile_elem(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * FACE_ELEMS + (r & 15) * FACE_DIM + (c & 15);
}

// Decode element (r, c) of a bfp tile at `tile` to bfloat16 bits (host-unpack semantics).
template <uint32_t in_fmt>
FORCE_INLINE uint16_t bfp_to_bf16(uint32_t tile, uint32_t r, uint32_t c) {
    volatile tt_l1_ptr uint8_t* t = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile);
    const uint32_t e = tile_elem(r, c);
    uint32_t exp = t[e >> 4];  // one shared exponent per 16-element face row
    uint32_t sign, man;
    if constexpr (in_fmt == 1) {
        const uint32_t v = t[64 + e];
        sign = v >> 7;
        man = v & 0x7f;
        if (man == 0) {
            return static_cast<uint16_t>(sign << 15);
        }
        while ((man & 0x40) == 0) {
            man <<= 1;
            --exp;
        }
        man = (man << 1) & 0x7f;
    } else {
        const uint32_t byte = t[64 + (e >> 1)];
        const uint32_t v = (e & 1) ? (byte >> 4) : (byte & 0xf);
        sign = v >> 3;
        man = v & 0x7;
        if (man == 0) {
            return static_cast<uint16_t>(sign << 15);
        }
        while ((man & 0x4) == 0) {
            man <<= 1;
            --exp;
        }
        man = ((man << 1) & 0x7) << 4;
    }
    return static_cast<uint16_t>((sign << 15) | ((exp & 0xff) << 7) | man);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t layout_rm = get_compile_time_arg_val(1);
    constexpr uint32_t in_fmt = get_compile_time_arg_val(2);
    constexpr uint32_t es = get_compile_time_arg_val(3);
    constexpr uint32_t scratch_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t stage_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t num_groups = get_compile_time_arg_val(6);
    constexpr uint32_t split_is_last = get_compile_time_arg_val(7);
    constexpr uint32_t g8 = get_compile_time_arg_val(8);
    constexpr uint32_t g9 = get_compile_time_arg_val(9);
    constexpr uint32_t g10 = get_compile_time_arg_val(10);
    constexpr uint32_t g11 = get_compile_time_arg_val(11);
    constexpr uint32_t g12 = get_compile_time_arg_val(12);
    constexpr uint32_t g13 = get_compile_time_arg_val(13);
    constexpr uint32_t g14 = get_compile_time_arg_val(14);
    constexpr uint32_t meta_bytes = 2048;  // host: GATHER_META_BYTES_RM
    constexpr uint32_t pw_group[4] = {
        get_compile_time_arg_val(15),
        get_compile_time_arg_val(16),
        get_compile_time_arg_val(17),
        get_compile_time_arg_val(18)};
    using Pieces = PieceTable<19, 1>;
    constexpr uint32_t K = Pieces::K;
    constexpr auto x_args = TensorAccessorArgs<19 + PIECE_TABLE_CT_ARGS>();
    constexpr auto acc0 = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto acc1 = TensorAccessorArgs<acc0.next_compile_time_args_offset()>();
    constexpr auto acc2 = TensorAccessorArgs<acc1.next_compile_time_args_offset()>();
    constexpr auto acc3 = TensorAccessorArgs<acc2.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_begin = get_arg_val<uint32_t>(0);
    const uint32_t g_count = get_arg_val<uint32_t>(1);
    if (g_count == 0) {
        return;
    }

    // Slots are READ_ALIGN-aligned relative to an aligned base (the host adds READ_ALIGN of slack).
    const uint32_t base = (get_write_ptr(cb_scratch) + READ_ALIGN - 1) & ~(READ_ALIGN - 1);
    const uint32_t scratch = base;
    const uint32_t stage_base = base + scratch_bytes;
    // RM only: two descriptor tables (pending copies, batched writes) of meta_bytes each.
    const uint32_t meta_base = stage_base + 2 * stage_bytes;
    uint32_t stage_sel = 0;
    auto next_stage = [&]() {
        // Writes from the stage used two pages ago must have left L1 before it is reused.
        noc_async_writes_flushed();
        const uint32_t s = stage_base + stage_sel * stage_bytes;
        stage_sel ^= 1;
        return s;
    };

    // ---- piece cursor over the global output-page enumeration ----
    uint32_t k = 0, q = 0, piece_off = 0, piece_len = 0, piece_pages = 0;
    uint32_t piece_addr = 0, piece_grp = 0, piece_apsz = 0;

    if constexpr (layout_rm == 0) {
        // ============================ TILE ============================
        constexpr uint32_t outer = g8, Ht_in = g9, Wt_in = g10, in_tile_bytes = g11, split_is_h = g12;
        const auto x_acc = TensorAccessor(x_args, x_addr, in_tile_bytes);
        uint32_t Ht_k = 0, Wt_k = 0;
        bool convert = false;
        auto enter = [&](uint32_t kk, uint32_t off) {
            k = kk;
            piece_off = off;
            piece_len = Pieces::len(kk);
            piece_addr = Pieces::addr(kk);
            piece_grp = Pieces::group(kk);
            piece_apsz = Pieces::apsz(kk);
            const uint32_t lt = (piece_len + TILE_DIM - 1) / TILE_DIM;
            Ht_k = split_is_h ? lt : Ht_in;
            Wt_k = split_is_h ? Wt_in : lt;
            piece_pages = outer * Ht_k * Wt_k;
            convert = (in_fmt != 0) && (off % TILE_DIM != 0);
        };
        {
            uint32_t g = g_begin, off = 0, kk = 0;
            enter(0, 0);
            while (g >= piece_pages) {
                g -= piece_pages;
                off += piece_len;
                enter(++kk, off);
            }
            q = g;
        }
        for (uint32_t n = 0; n < g_count; ++n) {
            if (q == piece_pages) {
                q = 0;
                enter(k + 1, piece_off + piece_len);
            }
            const uint32_t tc = q % Wt_k;
            const uint32_t rest = q / Wt_k;
            const uint32_t tr = rest % Ht_k;
            const uint32_t o = rest / Ht_k;
            uint32_t src0, s, src1_valid;
            uint32_t src1 = 0;
            if constexpr (split_is_h) {
                const uint32_t gr = piece_off + TILE_DIM * tr;
                s = gr % TILE_DIM;
                const uint32_t r0 = gr / TILE_DIM;
                src0 = (o * Ht_in + r0) * Wt_in + tc;
                src1_valid = (s != 0) && (r0 + 1 < Ht_in);
                src1 = src0 + Wt_in;
            } else {
                const uint32_t gc = piece_off + TILE_DIM * tc;
                s = gc % TILE_DIM;
                const uint32_t c0 = gc / TILE_DIM;
                src0 = (o * Ht_in + tr) * Wt_in + c0;
                src1_valid = (s != 0) && (c0 + 1 < Wt_in);
                src1 = src0 + 1;
            }
            const uint32_t stage = next_stage();
            if (s == 0 && !convert) {
                noc_async_read_page(src0, x_acc, stage);
                noc_async_read_barrier();
            } else {
                noc_async_read_page(src0, x_acc, scratch);
                if (src1_valid) {
                    noc_async_read_page(src1, x_acc, scratch + in_tile_bytes);
                }
                noc_async_read_barrier();
                if (convert) {
                    if constexpr (in_fmt != 0) {
                        volatile tt_l1_ptr uint16_t* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
                        for (uint32_t r = 0; r < TILE_DIM; ++r) {
                            for (uint32_t c = 0; c < TILE_DIM; ++c) {
                                uint32_t sr = r, sc = c;
                                if constexpr (split_is_h) {
                                    sr += s;
                                } else {
                                    sc += s;
                                }
                                const uint32_t t = (sr >= TILE_DIM || sc >= TILE_DIM) ? 1 : 0;
                                uint16_t v = 0;
                                if (t == 0 || src1_valid) {
                                    v = bfp_to_bf16<in_fmt>(scratch + t * in_tile_bytes, sr % TILE_DIM, sc % TILE_DIM);
                                }
                                out[tile_elem(r, c)] = v;
                            }
                        }
                    }
                } else {
                    // Plain element type: copy face-row runs (<= 16 contiguous elements).
                    for (uint32_t r = 0; r < TILE_DIM; ++r) {
                        for (uint32_t h = 0; h < 2; ++h) {
                            const uint32_t dst = stage + tile_elem(r, h * FACE_DIM) * es;
                            if constexpr (split_is_h) {
                                const uint32_t sr = r + s;
                                const uint32_t t = sr / TILE_DIM;
                                if (t == 1 && !src1_valid) {
                                    zero_bytes(dst, FACE_DIM * es);
                                } else {
                                    copy_bytes(
                                        dst,
                                        scratch + t * in_tile_bytes + tile_elem(sr % TILE_DIM, h * FACE_DIM) * es,
                                        FACE_DIM * es);
                                }
                            } else {
                                uint32_t c = 0;
                                while (c < FACE_DIM) {
                                    const uint32_t sc = h * FACE_DIM + c + s;
                                    const uint32_t t = sc / TILE_DIM;
                                    const uint32_t scl = sc % TILE_DIM;
                                    uint32_t run = FACE_DIM - (scl & 15);  // to the end of the source face row
                                    if (run > FACE_DIM - c) {
                                        run = FACE_DIM - c;
                                    }
                                    if (t == 1 && !src1_valid) {
                                        zero_bytes(dst + c * es, run * es);
                                    } else {
                                        copy_bytes(
                                            dst + c * es,
                                            scratch + t * in_tile_bytes + tile_elem(r, scl) * es,
                                            run * es);
                                    }
                                    c += run;
                                }
                            }
                        }
                    }
                }
            }
            with_piece_accessor<num_groups>(
                acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& acc) {
                    noc_async_write_page(q, acc, stage, piece_apsz);
                });
            ++q;
        }
    } else {
        // ========================== ROW_MAJOR ==========================
        constexpr uint32_t outer = g8, N_d = g9, inner_rows = g10, W_in = g11, pw_in = g12, ppr_in = g13;
        constexpr uint32_t in_apsz = g14;
        constexpr uint32_t stage_elems = stage_bytes / es;
        const auto x_acc = TensorAccessor(x_args, x_addr, in_apsz);
        uint32_t width_k = 0, rows_k = 0, pw_k = 0, ppr_k = 0;
        auto enter = [&](uint32_t kk, uint32_t off) {
            k = kk;
            piece_off = off;
            piece_len = Pieces::len(kk);
            piece_addr = Pieces::addr(kk);
            piece_grp = Pieces::group(kk);
            piece_apsz = Pieces::apsz(kk);
            width_k = split_is_last ? piece_len : W_in;
            rows_k = split_is_last ? outer : outer * piece_len * inner_rows;
            uint32_t pw = 0;
            for (uint32_t gi = 0; gi < 4; ++gi) {
                if (gi == piece_grp) {
                    pw = pw_group[gi];
                }
            }
            pw_k = (pw == 0 || pw > width_k) ? width_k : pw;
            ppr_k = (width_k + pw_k - 1) / pw_k;
            piece_pages = rows_k * ppr_k;
        };
        {
            uint32_t g = g_begin, off = 0, kk = 0;
            enter(0, 0);
            while (g >= piece_pages) {
                g -= piece_pages;
                off += piece_len;
                enter(++kk, off);
            }
            q = g;
        }
        // Batched: output chunks are packed into a stage buffer (each at a READ_ALIGN slot);
        // reads whose source offset matches the slot alignment land directly in the stage,
        // the rest go through scratch + a RISC copy. One read barrier per batch; the batch's
        // writes carry the stage's write trid so the next batch only waits for the stage it
        // reuses (two stages alternate).
        constexpr uint32_t MAX_ENTRIES = meta_bytes / 16;
        volatile tt_l1_ptr uint32_t* pend = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base);
        volatile tt_l1_ptr uint32_t* wr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base + meta_bytes);
        uint32_t bstage = stage_base, bsel = 0, fill = 0, cursor = 0, npend = 0, nwr = 0;
        noc_async_write_set_trid(1);
        auto finish_batch = [&]() {
            noc_async_read_barrier();
            for (uint32_t pi = 0; pi < npend; ++pi) {
                copy_bytes(pend[4 * pi + 1], pend[4 * pi + 0], pend[4 * pi + 2]);
            }
            for (uint32_t wi = 0; wi < nwr; ++wi) {
                const uint64_t dst = (static_cast<uint64_t>(wr[4 * wi + 1]) << 32) | wr[4 * wi + 0];
                noc_async_write(wr[4 * wi + 2], dst, wr[4 * wi + 3]);
            }
            npend = nwr = fill = cursor = 0;
            bsel ^= 1;
            bstage = stage_base + bsel * stage_bytes;
            // The stage about to be refilled was last written out two batches ago (trid bsel+1).
            noc_async_write_flushed_with_trid(bsel + 1);
            noc_async_write_set_trid(bsel + 1);
        };
        for (uint32_t n = 0; n < g_count; ++n) {
            if (q == piece_pages) {
                q = 0;
                enter(k + 1, piece_off + piece_len);
            }
            const uint32_t R = q / ppr_k;
            const uint32_t jseg = q - R * ppr_k;
            uint32_t src_row;
            if constexpr (split_is_last) {
                src_row = R;
            } else {
                const uint32_t r = R % inner_rows;
                const uint32_t oi = R / inner_rows;
                const uint32_t i = oi % piece_len;
                const uint32_t o = oi / piece_len;
                src_row = (o * N_d + piece_off + i) * inner_rows + r;
            }
            const uint32_t col0 = jseg * pw_k;
            uint32_t ncols = width_k - col0;
            if (ncols > pw_k) {
                ncols = pw_k;
            }
            const uint32_t src_col0 = (split_is_last ? piece_off : 0) + col0;
            uint64_t out_page_noc = 0;
            with_piece_accessor<num_groups>(
                acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& acc) {
                    out_page_noc = acc.get_noc_addr(q);
                });
            for (uint32_t c0 = 0; c0 < ncols; c0 += stage_elems) {
                uint32_t m = ncols - c0;
                if (m > stage_elems) {
                    m = stage_elems;
                }
                if (fill + m * es > stage_bytes || nwr == MAX_ENTRIES) {
                    finish_batch();
                }
                const uint32_t slot = bstage + fill;
                uint32_t done = 0;
                while (done < m) {
                    const uint32_t col = src_col0 + c0 + done;
                    const uint32_t pseg = col / pw_in;
                    const uint32_t in_col = col - pseg * pw_in;
                    uint32_t len = pw_in - in_col;
                    if (len > m - done) {
                        len = m - done;
                    }
                    const uint32_t byte_off = in_col * es;
                    const uint32_t lead = byte_off % READ_ALIGN;
                    const uint64_t page_noc = x_acc.get_noc_addr(src_row * ppr_in + pseg);
                    if (lead == (done * es) % READ_ALIGN) {
                        // Same alignment as the stage slot: read straight into place.
                        noc_async_read(page_noc + byte_off, slot + done * es, len * es);
                    } else {
                        uint32_t nbytes = len * es;
                        if (lead + nbytes > scratch_bytes) {
                            nbytes = (scratch_bytes - lead) / es * es;
                            len = nbytes / es;
                        }
                        if (cursor + lead + nbytes > scratch_bytes || npend == MAX_ENTRIES) {
                            // Scratch full: drain this batch's reads and copies, keep the stage.
                            noc_async_read_barrier();
                            for (uint32_t pi = 0; pi < npend; ++pi) {
                                copy_bytes(pend[4 * pi + 1], pend[4 * pi + 0], pend[4 * pi + 2]);
                            }
                            npend = 0;
                            cursor = 0;
                        }
                        noc_async_read(page_noc + (byte_off - lead), scratch + cursor, lead + nbytes);
                        pend[4 * npend + 0] = scratch + cursor + lead;
                        pend[4 * npend + 1] = slot + done * es;
                        pend[4 * npend + 2] = nbytes;
                        ++npend;
                        cursor += (lead + nbytes + READ_ALIGN - 1) / READ_ALIGN * READ_ALIGN;
                    }
                    done += len;
                }
                const uint64_t dst = out_page_noc + c0 * es;
                wr[4 * nwr + 0] = static_cast<uint32_t>(dst);
                wr[4 * nwr + 1] = static_cast<uint32_t>(dst >> 32);
                wr[4 * nwr + 2] = slot;
                wr[4 * nwr + 3] = m * es;
                ++nwr;
                fill += (m * es + READ_ALIGN - 1) / READ_ALIGN * READ_ALIGN;
            }
            ++q;
        }
        finish_batch();
        noc_async_write_set_trid(0);
    }
    noc_async_write_barrier();
}
