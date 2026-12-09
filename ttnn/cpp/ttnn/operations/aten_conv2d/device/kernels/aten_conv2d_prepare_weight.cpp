// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_conv2d_prepare_weight — the one device program of the weight preparation (data movement only, one kernel).
//
// torch's weight w[O, I/G, kh, kw] on the device, TILE, DRAM interleaved, in either form:
//   4-D [O, I/G, kh, kw]: plane (o, ci) is its own tile column-block; w[o, ci, i, j] sits at element (i, j) of tile
//       ((o * I/G + ci) * KHt + i / 32) * KWt + j / 32 (the rest of the tile is garbage);
//   2-D [O, I/G * kh * kw]: w[o, ci, i, j] at row o, column k = ci * kh * kw + i * kw + j.
// -> the core's prepared weight: [num_bands * K_band_tiles * 32, N_band_tiles * 32] TILE (op_design.md "Prepared tensor
// layouts"): row (b * K_band_tiles * 32 + t * tap_stride + p), column q holds w[co, ci, t / kw, t % kw] with
// cl = p - lead[b], gl = cl / Cin_g, ci = cl % Cin_g, co = b * band_cout + q, when the position faces a real channel of
// the same group; 0 otherwise (lead / pad positions, other groups' channels, channels past C_in / C_out).
//
// Work unit = (band b, N-tile nt, slot chunk c): its output tiles are K-tiles t * tap_tiles + c of every tap t, which
// all read the same source elements (32 output channels x the chunk's 32 slot positions). Per unit, per tap batch:
// zero the output tiles (NoC copies from the hardware zero region), stage the source data the unit needs (4-D: the
// kh x kw corner of every (co, ci) plane, in q batches; 2-D: the rectangle of source tiles covering the unit's
// (co, k) range), barrier, move each element with a RISC load / store (an element-granular permutation: no NoC or
// matrix-unit primitive expresses it), write the output tiles (whole tiles).
// No helper covers this (it is a one-off layout transform of the weight, run once per weight).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/operations/aten_conv2d/device/kernels/aten_conv2d_args.hpp"

namespace {

constexpr bool src_2d = get_named_compile_time_arg_val("src_2d") != 0;
constexpr uint32_t e = get_named_compile_time_arg_val("elem_bytes");
constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
constexpr uint32_t c_in = get_named_compile_time_arg_val("c_in");
constexpr uint32_t c_out = get_named_compile_time_arg_val("c_out");
constexpr uint32_t cin_g = get_named_compile_time_arg_val("cin_g");
constexpr uint32_t cout_g = get_named_compile_time_arg_val("cout_g");
constexpr uint32_t k_w = get_named_compile_time_arg_val("k_w");
constexpr uint32_t num_taps = get_named_compile_time_arg_val("num_taps");
constexpr uint32_t band_cin = get_named_compile_time_arg_val("band_cin");
constexpr uint32_t band_cout = get_named_compile_time_arg_val("band_cout");
constexpr uint32_t tap_tiles = get_named_compile_time_arg_val("tap_tiles");
constexpr uint32_t k_band_tiles = get_named_compile_time_arg_val("k_band_tiles");
constexpr uint32_t n_band_tiles = get_named_compile_time_arg_val("n_band_tiles");
constexpr uint32_t gather_align = get_named_compile_time_arg_val("gather_align");
// 4-D source: tiles per plane (KHt x KWt) and the staged bytes per plane (compact: the face-0 corner rows, rounded
// to the 64 B DRAM-read congruence; else the plane's whole tiles).
constexpr uint32_t src_kht = get_named_compile_time_arg_val("src_kht");
constexpr uint32_t src_kwt = get_named_compile_time_arg_val("src_kwt");
constexpr bool compact_plane = get_named_compile_time_arg_val("compact_plane") != 0;
constexpr uint32_t corner_bytes = get_named_compile_time_arg_val("corner_bytes");
constexpr uint32_t plane_bytes = get_named_compile_time_arg_val("plane_bytes");
constexpr uint32_t q_batch = get_named_compile_time_arg_val("q_batch");
// 2-D source: K tiles per source row block, and the staged rectangle's capacity in tiles.
constexpr uint32_t src_kt = get_named_compile_time_arg_val("src_kt");
constexpr uint32_t rect_tiles = get_named_compile_time_arg_val("rect_tiles");
constexpr uint32_t tap_batch = get_named_compile_time_arg_val("tap_batch");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");

constexpr uint32_t face_row_bytes = 16 * e;
constexpr uint32_t face_bytes = 256 * e;
constexpr uint32_t NONE = 0xFFFFFFFFu;

FORCE_INLINE uint32_t face_off(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * face_bytes + (r & 15) * face_row_bytes + (c & 15) * e;
}

FORCE_INLINE void copy_elem(uint32_t src, uint32_t dst) {
    if constexpr (e == 4) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    } else {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst) = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
    }
}

// Zero an L1 range over the NoC: the hardware zero region, then doubling local copies (one barrier each).
FORCE_INLINE void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint32_t first = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst, first);
    noc_async_read_barrier();
    for (uint32_t done = first; done < bytes;) {
        const uint32_t n = (bytes - done) < done ? (bytes - done) : done;
        noc_async_read(get_noc_addr(dst), dst + done, n);
        noc_async_read_barrier();
        done += n;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(aten_conv2d::prep_common_arg::SRC_ADDR);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(aten_conv2d::prep_common_arg::DST_ADDR);
    const uint32_t first_unit = get_arg_val<uint32_t>(aten_conv2d::prep_rt::FIRST_UNIT);
    const uint32_t num_units = get_arg_val<uint32_t>(aten_conv2d::prep_rt::NUM_UNITS);

    constexpr auto src_args = TensorAccessorArgs<0>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src_acc = TensorAccessor(src_args, src_addr, tile_bytes);
    const auto dst_acc = TensorAccessor(dst_args, dst_addr, tile_bytes);

    const uint32_t stage = get_write_ptr(cb_stage);
    const uint32_t out = get_write_ptr(cb_out);

    for (uint32_t unit = first_unit; unit < first_unit + num_units; ++unit) {
        const uint32_t c = unit % tap_tiles;
        const uint32_t rest = unit / tap_tiles;
        const uint32_t nt = rest % n_band_tiles;
        const uint32_t b = rest / n_band_tiles;
        const uint32_t lead = ((b * band_cin * e) % gather_align) / e;

        // Per output column q: its output channel and group (NONE: no channel); per slot position p': its input
        // channel within the group and group (NONE: lead / pad / past C_in).
        uint32_t co_q[32], gl_q[32], ci_p[32], gl_p[32];
        uint32_t co_lo = NONE, co_hi = 0, ci_lo = NONE, ci_hi = 0;
        for (uint32_t q = 0; q < 32; ++q) {
            const uint32_t qb = nt * 32 + q;
            const uint32_t co = b * band_cout + qb;
            co_q[q] = (qb < band_cout && co < c_out) ? co : NONE;
            gl_q[q] = qb / cout_g;
            if (co_q[q] != NONE) {
                co_lo = co < co_lo ? co : co_lo;
                co_hi = co > co_hi ? co : co_hi;
            }
        }
        for (uint32_t pp = 0; pp < 32; ++pp) {
            const uint32_t p = c * 32 + pp;
            ci_p[pp] = NONE;
            if (p >= lead && p - lead < band_cin && b * band_cin + (p - lead) < c_in) {
                const uint32_t cl = p - lead;
                ci_p[pp] = cl % cin_g;
                gl_p[pp] = cl / cin_g;
                ci_lo = ci_p[pp] < ci_lo ? ci_p[pp] : ci_lo;
                ci_hi = ci_p[pp] > ci_hi ? ci_p[pp] : ci_hi;
            }
        }
        const bool any = co_lo != NONE && ci_lo != NONE;

        for (uint32_t t0 = 0; t0 < num_taps; t0 += tap_batch) {
            const uint32_t t1 = (t0 + tap_batch) < num_taps ? (t0 + tap_batch) : num_taps;
            zero_l1(out, (t1 - t0) * tile_bytes);
            if (any) {
                if constexpr (src_2d) {
                    // The rectangle of source tiles covering rows [co_lo, co_hi] and columns
                    // [ci_lo * kk + t0, ci_hi * kk + t1 - 1].
                    const uint32_t ot0 = co_lo / 32, n_ot = co_hi / 32 - ot0 + 1;
                    const uint32_t kt0 = (ci_lo * num_taps + t0) / 32;
                    const uint32_t n_kt = (ci_hi * num_taps + t1 - 1) / 32 - kt0 + 1;
                    ASSERT(n_ot * n_kt <= rect_tiles);
                    for (uint32_t ot = 0; ot < n_ot; ++ot) {
                        for (uint32_t kt = 0; kt < n_kt; ++kt) {
                            noc_async_read(
                                src_acc.get_noc_addr((ot0 + ot) * src_kt + kt0 + kt),
                                stage + (ot * n_kt + kt) * tile_bytes,
                                tile_bytes);
                        }
                    }
                    noc_async_read_barrier();
                    for (uint32_t t = t0; t < t1; ++t) {
                        const uint32_t ob = out + (t - t0) * tile_bytes;
                        for (uint32_t q = 0; q < 32; ++q) {
                            const uint32_t co = co_q[q];
                            if (co == NONE) {
                                continue;
                            }
                            const uint32_t orow = (co / 32 - ot0) * n_kt;
                            for (uint32_t pp = 0; pp < 32; ++pp) {
                                if (ci_p[pp] == NONE || gl_p[pp] != gl_q[q]) {
                                    continue;
                                }
                                const uint32_t k = ci_p[pp] * num_taps + t;
                                copy_elem(
                                    stage + (orow + k / 32 - kt0) * tile_bytes + face_off(co & 31, k & 31),
                                    ob + face_off(pp, q));
                            }
                        }
                    }
                } else {
                    // 4-D: stage the corner of every (co, ci) plane the batch needs (slot q * 32 + pp).
                    for (uint32_t q0 = 0; q0 < 32; q0 += q_batch) {
                        const uint32_t q1 = (q0 + q_batch) < 32 ? (q0 + q_batch) : 32;
                        for (uint32_t q = q0; q < q1; ++q) {
                            if (co_q[q] == NONE) {
                                continue;
                            }
                            for (uint32_t pp = 0; pp < 32; ++pp) {
                                if (ci_p[pp] == NONE || gl_p[pp] != gl_q[q]) {
                                    continue;
                                }
                                const uint32_t plane = co_q[q] * cin_g + ci_p[pp];
                                const uint32_t dst = stage + ((q - q0) * 32 + pp) * plane_bytes;
                                if constexpr (compact_plane) {
                                    noc_async_read(src_acc.get_noc_addr(plane), dst, corner_bytes);
                                } else {
                                    for (uint32_t pt = 0; pt < src_kht * src_kwt; ++pt) {
                                        noc_async_read(
                                            src_acc.get_noc_addr(plane * src_kht * src_kwt + pt),
                                            dst + pt * tile_bytes,
                                            tile_bytes);
                                    }
                                }
                            }
                        }
                        noc_async_read_barrier();
                        for (uint32_t t = t0; t < t1; ++t) {
                            const uint32_t i = t / k_w, j = t - (t / k_w) * k_w;
                            const uint32_t off =
                                compact_plane ? i * face_row_bytes + j * e
                                              : ((i / 32) * src_kwt + j / 32) * tile_bytes + face_off(i & 31, j & 31);
                            const uint32_t ob = out + (t - t0) * tile_bytes;
                            for (uint32_t q = q0; q < q1; ++q) {
                                if (co_q[q] == NONE) {
                                    continue;
                                }
                                for (uint32_t pp = 0; pp < 32; ++pp) {
                                    if (ci_p[pp] == NONE || gl_p[pp] != gl_q[q]) {
                                        continue;
                                    }
                                    copy_elem(stage + ((q - q0) * 32 + pp) * plane_bytes + off, ob + face_off(pp, q));
                                }
                            }
                        }
                    }
                }
            }
            for (uint32_t t = t0; t < t1; ++t) {
                const uint32_t page = (b * k_band_tiles + t * tap_tiles + c) * n_band_tiles + nt;
                noc_async_write(out + (t - t0) * tile_bytes, dst_acc.get_noc_addr(page), tile_bytes);
            }
            noc_async_write_barrier();
        }
    }
}
