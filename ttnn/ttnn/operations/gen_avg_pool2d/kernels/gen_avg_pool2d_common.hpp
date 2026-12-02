// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_avg_pool2d — compile-time geometry + the deterministic schedule shared by reader, compute and
// writer. Every kernel walks the SAME unit / run / row sequence computed here, so the CB hand-offs
// between them line up by construction (op_design.md -> Block schedule).

#pragma once

#include <cstdint>

namespace gap {

// ---- compile-time args (order = gen_avg_pool2d_program_descriptor.py common_ct) ----
constexpr uint32_t regime = get_compile_time_arg_val(0);  // 0: R1_window, 1: R2_global
constexpr bool in_tile = get_compile_time_arg_val(1) != 0;
constexpr bool form_nhwc = get_compile_time_arg_val(2) != 0;
constexpr uint32_t N = get_compile_time_arg_val(3);
constexpr uint32_t H = get_compile_time_arg_val(4);
constexpr uint32_t W = get_compile_time_arg_val(5);
constexpr uint32_t C = get_compile_time_arg_val(6);
constexpr uint32_t kH = get_compile_time_arg_val(7);
constexpr uint32_t kW = get_compile_time_arg_val(8);
constexpr uint32_t sH = get_compile_time_arg_val(9);
constexpr uint32_t sW = get_compile_time_arg_val(10);
constexpr uint32_t pT = get_compile_time_arg_val(11);
constexpr uint32_t pB = get_compile_time_arg_val(12);
constexpr uint32_t pL = get_compile_time_arg_val(13);
constexpr uint32_t pR = get_compile_time_arg_val(14);
constexpr uint32_t Ho = get_compile_time_arg_val(15);
constexpr uint32_t Wo = get_compile_time_arg_val(16);
constexpr bool count_include_pad = get_compile_time_arg_val(17) != 0;
constexpr uint32_t scale_mode = get_compile_time_arg_val(18);  // 0 OVERRIDE, 1 UNIFORM_W, 2 SEPARABLE
constexpr uint32_t override_d = get_compile_time_arg_val(19);
constexpr uint32_t C_t = get_compile_time_arg_val(20);  // channel tiles per channel block
constexpr uint32_t n_cblk = get_compile_time_arg_val(21);
constexpr uint32_t block_wo = get_compile_time_arg_val(22);  // output sticks per W block
constexpr uint32_t n_woblk = get_compile_time_arg_val(23);
constexpr uint32_t R = get_compile_time_arg_val(24);  // flat tiles per output-row segment
constexpr uint32_t L = get_compile_time_arg_val(25);  // ring slots per phase
constexpr uint32_t max_run_rows = get_compile_time_arg_val(26);
constexpr uint32_t n_open = get_compile_time_arg_val(27);
constexpr uint32_t Ct_total = get_compile_time_arg_val(28);
constexpr uint32_t chunk = get_compile_time_arg_val(29);  // R2: G_blk (RM groups) / T_blk (TILE tile-rows)
constexpr uint32_t inv_D_bits = get_compile_time_arg_val(30);
constexpr uint32_t Wtr = get_compile_time_arg_val(31);  // nhwc TILE: tile-rows per (n, h) plane
constexpr uint32_t in_sticks_pages = get_compile_time_arg_val(32);
constexpr uint32_t ring_row_bytes = get_compile_time_arg_val(33);
constexpr uint32_t ring_rows = get_compile_time_arg_val(34);
constexpr uint32_t Dw_uniform = get_compile_time_arg_val(35);
constexpr bool fp32_dest = get_compile_time_arg_val(36) != 0;
constexpr uint32_t tile_in_bytes = get_compile_time_arg_val(37);
constexpr uint32_t wslab_depth = get_compile_time_arg_val(38);  // chunks per reader barrier
constexpr uint32_t wslab_pages = get_compile_time_arg_val(39);  // cb_wslabs capacity (pairs never wrap)
constexpr uint32_t out_mode = get_compile_time_arg_val(40);     // 0 RM, 1 TILE direct, 2 TILE stream
constexpr uint32_t tile_out_bytes = get_compile_time_arg_val(41);  // output tile bytes (TILE output)
constexpr uint32_t stream_depth = get_compile_time_arg_val(42);    // cb_tile_stream / cb_out_tiles groups
constexpr uint32_t group_depth = get_compile_time_arg_val(43);     // cb_groups depth (chunks)
// ---- input placement (Refinement 2): the input's page grid is [page rows, pages_per_row] ----
// RM: a page row is one stick (position); TILE: one tile-row. pages_per_row = 1 (RM interleaved / HEIGHT),
// ceil(C / page_elems) (RM BLOCK), Ct_total (TILE). A sharded core holds the page rectangle
// [r0, r1) x [k0, k1) (runtime args) at its zero-copy shard CB, shard_cols pages wide.
constexpr bool in_sharded = get_compile_time_arg_val(44) != 0;
constexpr uint32_t pages_per_row = get_compile_time_arg_val(45);
constexpr uint32_t page_elems = get_compile_time_arg_val(46);        // RM: channels per page
constexpr uint32_t shard_cols = get_compile_time_arg_val(47);        // shard width in pages
constexpr uint32_t shard_page_bytes = get_compile_time_arg_val(48);  // aligned page bytes (shard stride)
// ---- R1 row read mode (Refinement 3), RM interleaved DRAM input whose channel block is the whole page. In a DRAM
// bank, pages p, p + nb, p + 2nb, ... sit back to back, so one read fetches a "bank run" of a row's sticks:
//   ROW_READ_STICKS (0): one read per stick (any placement / channel block).
//   ROW_READ_RUNS   (1): one read per bank run into a staging slot, scattered L1 -> L1 into the ring.
//   ROW_READ_DIRECT (2): nb = run_P * sW: every stick of a bank run shares one ring phase, so the run lands straight
//                        in the ring, no staging and no scatter. A phase holds the block's L_b = ceil(span / sW)
//                        positions q in the permuted layout slot(q) = (q mod run_P)*K + q div run_P,
//                        K = ceil(L_b / run_P): bank run (p, i) = positions q = i + k*run_P = slots i*K + k.
//                        Output slot m = i*K + k holds output stick j = i + k*run_P (out_pos; slots with j >= eff
//                        are dummies the writer skips), so the W-slab of kw (phase kw mod sW, shift s = kw div sW
//                        = a + b*run_P) is two contiguous ring pieces (reader gather). Disjoint windows (kW <= sW)
//                        with eff % run_P == 0 have no dummies (the TILE-direct output's un-permute copy needs that);
//                        overlapping windows / padding / ragged blocks (Refinement 6) are RM-output only.
constexpr uint32_t ROW_READ_STICKS = 0;
constexpr uint32_t ROW_READ_RUNS = 1;
constexpr uint32_t ROW_READ_DIRECT = 2;
constexpr uint32_t row_read = get_compile_time_arg_val(49);
constexpr uint32_t stage_slot_bytes = get_compile_time_arg_val(50);  // ROW_READ_RUNS: one staging slot (bytes)
constexpr uint32_t run_P = get_compile_time_arg_val(51);             // ROW_READ_DIRECT: bank runs per ring phase
constexpr bool row_runs = row_read == ROW_READ_RUNS;
constexpr bool row_direct = row_read == ROW_READ_DIRECT;
constexpr bool out_permuted = row_direct && run_P > 1;
// ---- channel block width (Refinement 4): C_t * 32, or the sub-tile shard width of an RM WIDTH / BLOCK shard (the
// channel block is the shard column, so no channel crosses cores; the stick slot's remaining lanes stay zero).
constexpr uint32_t cblk_w = get_compile_time_arg_val(52);
constexpr bool r2_cblk_major = get_compile_time_arg_val(53) != 0;  // R2 units (n, c_blk): c_blk-major (WIDTH)
// ---- R2_split (Refinement 5): one image's positions split across r2_parts cores per (n, c_blk) group. Each core runs
// R2's chunk loop over its part of the image's items (RM groups / TILE tile-rows) and finalizes a collapsed, scaled
// partial row; part 0 (the combiner) sums its own partial first, then the r2_parts - 1 partials the contributors
// unicast into its cb_partials (one semaphore increment each). r2_parts = 1 is plain R2 (byte-identical schedule).
constexpr uint32_t r2_parts = get_compile_time_arg_val(54);
constexpr uint32_t r2_sem_id = get_compile_time_arg_val(55);
constexpr bool r2_split = r2_parts > 1;
// ---- R2 bank-affine channel blocks (Refinement 5): TILE input in interleaved DRAM with Ct_total % nb == 0. Channel
// block b holds channel tiles b, b + nb, b + 2nb, ... (C_t = Ct_total / nb, n_cblk = nb): in bank b these are the
// row's pages back to back, and the next tile-row continues the run, so a chunk of tile-rows is ONE contiguous read.
// Compute is position-wise and does not care which channels a block holds; only the addressing changes.
constexpr uint32_t r2_bank_stride = get_compile_time_arg_val(56);  // nb, or 0 (channel blocks are contiguous)
constexpr bool r2_bank_affine = r2_bank_stride != 0;
// ---- R1 RM output bank-run writes (Refinement 6): the writer gathers each finished row segment (L1 -> L1) into
// cb_out_stage in output-bank order (class c = j mod nb, then j div nb) and issues one write per DRAM bank run.
constexpr bool out_runs = get_compile_time_arg_val(57) != 0;
// ---- RM input row pitch (Refinement 7): pages per (n, h) image row. W, or the padded W of a legacy pad_to_tile
// row-major tensor (its padded shape pads W and C to 32; only the first W pages of a row are logical).
constexpr uint32_t row_pitch = get_compile_time_arg_val(58);
constexpr uint32_t num_common_ct_args = 59;

constexpr uint32_t OUT_RM = 0;
constexpr uint32_t OUT_TILE_DIRECT = 1;
constexpr uint32_t OUT_TILE_STREAM = 2;
constexpr bool out_tile = out_mode != OUT_RM;

constexpr uint32_t SCALE_OVERRIDE = 0;
constexpr uint32_t SCALE_UNIFORM_W = 1;
constexpr uint32_t SCALE_SEPARABLE = 2;

// ---- CB ids (semantic names; values match the program descriptor) ----
constexpr uint32_t cb_ring_scratch = 0;
constexpr uint32_t cb_zero_src = 1;
constexpr uint32_t cb_in_tiles = 2;
constexpr uint32_t cb_in_sticks = 3;
constexpr uint32_t cb_wslabs = 4;
constexpr uint32_t cb_y_rows = 5;
constexpr uint32_t cb_h_acc = 6;
constexpr uint32_t cb_wscale = 7;
constexpr uint32_t cb_out_sticks = 8;
constexpr uint32_t cb_z = 9;             // TILE output: finalized rows (DEST width)
constexpr uint32_t cb_tile_stream = 10;  // TILE stream: 32-stick groups (DEST width), writer -> compute
constexpr uint32_t cb_out_tiles = 11;    // TILE output: output-dtype tiles, compute -> writer
constexpr uint32_t cb_groups = 12;
constexpr uint32_t cb_gacc = 13;
constexpr uint32_t cb_gtiles = 14;
constexpr uint32_t cb_shard = 15;      // sharded input: zero-copy CB on this core's resident shard
constexpr uint32_t cb_row_stage = 16;  // bank-run row reads: ring_rows staging slots (reader-private scratch)
constexpr uint32_t cb_partials = 17;   // R2_split combiner: (r2_parts - 1) * C_t partial tiles, contributor writes
constexpr uint32_t cb_out_stage = 19;  // R1 bank-run output writes: one row segment in output-bank order
constexpr uint32_t cb_psend = 18;      // R2_split contributor: its own partial row (C_t tiles), compute -> writer

constexpr uint32_t FLAT_TILE_BYTES = 2048;  // 1024 bf16 elements
constexpr uint32_t ZERO_SRC_BYTES = 2048;
constexpr uint32_t S_in = 64 * C_t;  // stick slot stride (bytes): C_t*32 bf16 channels
constexpr uint32_t STICKS_PER_GROUP = 32;
constexpr uint32_t GROUP_BYTES = STICKS_PER_GROUP * S_in;  // = C_t flat tiles
constexpr uint32_t S_y = 32 * C_t * (fp32_dest ? 4 : 2);   // stick stride in DEST-width rows (cb_z / stream)

// ---- integer helpers (signed floor / ceil division by a positive divisor) ----
inline int32_t floor_div(int32_t a, int32_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
inline int32_t ceil_div_s(int32_t a, int32_t b) { return -floor_div(-a, b); }
inline uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
inline int32_t imax(int32_t a, int32_t b) { return a > b ? a : b; }
inline int32_t imin(int32_t a, int32_t b) { return a < b ? a : b; }

// fp32 bits of 1/d (d >= 1), integer-only restoring division, round to nearest.
inline uint32_t recip_bits(uint32_t d) {
    uint32_t e = 0;
    while ((d >> (e + 1)) != 0) {
        ++e;
    }
    // d in [2^e, 2^(e+1)); 1/d = (2^(e+1)/d) * 2^-(e+1), 2^(e+1)/d in (1, 2].
    if (d == (1u << e)) {
        return (127u - e) << 23;
    }
    uint32_t rem = (1u << (e + 1)) - d;  // integer part of 2^(e+1)/d is 1
    uint32_t mant = 0;
    for (uint32_t i = 0; i < 24; ++i) {  // 23 mantissa bits + 1 rounding bit
        rem <<= 1;
        mant <<= 1;
        if (rem >= d) {
            rem -= d;
            mant |= 1u;
        }
    }
    mant = (mant + 1u) >> 1;  // round
    uint32_t exp = 127u - (e + 1u);
    if (mant >= (1u << 23)) {  // rounding overflowed into 2.0
        mant -= (1u << 23);
        exp += 1u;
    }
    return (exp << 23) | mant;
}

inline uint32_t bf16_bits_rne(uint32_t f32) { return (f32 + 0x7FFFu + ((f32 >> 16) & 1u)) >> 16; }

// ---- window geometry ----
// input rows of output ho: [first_row, last_row] (clipped to the image, inclusive)
inline uint32_t first_row(uint32_t ho) { return (uint32_t)imax((int32_t)(ho * sH) - (int32_t)pT, 0); }
inline uint32_t last_row(uint32_t ho) {
    return (uint32_t)imin((int32_t)(ho * sH) - (int32_t)pT + (int32_t)kH, (int32_t)H) - 1;
}
// outputs of [ho_a, ho_b] whose window contains input row h: [lo, hi] (empty when lo > hi)
inline int32_t lo_out(uint32_t h, uint32_t ho_a) {
    return imax((int32_t)ho_a, ceil_div_s((int32_t)h + (int32_t)pT - (int32_t)kH + 1, (int32_t)sH));
}
inline int32_t hi_out(uint32_t h, uint32_t ho_b) {
    return imin((int32_t)ho_b, floor_div((int32_t)h + (int32_t)pT, (int32_t)sH));
}

inline uint32_t axis_divisor(uint32_t i, uint32_t s, uint32_t p_lo, uint32_t p_hi, uint32_t k, uint32_t size) {
    const int32_t a0 = (int32_t)(i * s) - (int32_t)p_lo;
    const int32_t a1 = a0 + (int32_t)k;
    if constexpr (count_include_pad) {
        return (uint32_t)(imin(a1, (int32_t)(size + p_hi)) - a0);
    } else {
        return (uint32_t)(imin(a1, (int32_t)size) - imax(a0, 0));
    }
}
inline uint32_t Dh(uint32_t ho) { return axis_divisor(ho, sH, pT, pB, kH, H); }
inline uint32_t Dw(uint32_t wo) { return axis_divisor(wo, sW, pL, pR, kW, W); }

// row scalar hs(ho) as fp32 bits (op_design "Output size and divisor")
inline uint32_t row_scale_bits(uint32_t ho) {
    if constexpr (scale_mode == SCALE_OVERRIDE) {
        return recip_bits(override_d);
    } else if constexpr (scale_mode == SCALE_UNIFORM_W) {
        return recip_bits(Dh(ho) * Dw_uniform);
    } else {
        return recip_bits(Dh(ho));
    }
}

// ---- R1 units / runs ----
struct Run {
    uint32_t c_blk, wo_blk, n, ho_a, len;
};
// unit u = ((c_blk * n_woblk + wo_blk) * N + n) * Ho + ho   (ho fastest)
inline Run decode_run(uint32_t u, uint32_t end) {
    Run r;
    r.ho_a = u % Ho;
    uint32_t q = u / Ho;
    r.n = q % N;
    q /= N;
    r.wo_blk = q % n_woblk;
    r.c_blk = q / n_woblk;
    r.len = umin(umin(end - u, Ho - r.ho_a), max_run_rows);
    return r;
}

// channel tile kc of channel block c_blk (contiguous blocks, or bank-affine strided ones)
inline uint32_t ctile_of(uint32_t c_blk, uint32_t kc) {
    if constexpr (r2_bank_affine) {
        return c_blk + kc * r2_bank_stride;
    } else {
        return c_blk * C_t + kc;
    }
}
constexpr uint32_t ctile_step = r2_bank_affine ? r2_bank_stride : 1;  // channel-tile stride inside a block

// channel block geometry
inline uint32_t c0_of(uint32_t c_blk) { return c_blk * cblk_w; }
inline uint32_t cblk_elems(uint32_t c_blk) { return umin(cblk_w, C - c0_of(c_blk)); }
// W block geometry
inline uint32_t wo0_of(uint32_t wo_blk) { return wo_blk * block_wo; }
inline uint32_t wo_eff(uint32_t wo_blk) { return umin(block_wo, Wo - wo0_of(wo_blk)); }
// ROW_READ_DIRECT layout of a block of eff output sticks: K slots per bank run, n_slots ring / Y / output slots
inline uint32_t dir_K(uint32_t eff) {
    const uint32_t L_b = ((eff - 1) * sW + kW + sW - 1) / sW;
    return (L_b + run_P - 1) / run_P;
}
inline uint32_t n_slots(uint32_t eff) {
    if constexpr (out_permuted) {
        return run_P * dir_K(eff);
    } else {
        return eff;
    }
}
// ring slot of phase position q (identity unless permuted)
inline uint32_t ring_slot(uint32_t q, uint32_t K) {
    if constexpr (out_permuted) {
        return (q % run_P) * K + q / run_P;
    } else {
        return q;
    }
}
// output stick (within the block) held by ring / Y / output slot m; >= eff marks a dummy slot
inline uint32_t out_pos(uint32_t m, uint32_t eff) {
    if constexpr (out_permuted) {
        const uint32_t K = dir_K(eff);
        return m / K + (m % K) * run_P;
    } else {
        return m;
    }
}

// ---- TILE input addressing ----
// tile-row index and in-tile row of input position (n, h, w)
inline uint32_t tile_row_of(uint32_t n, uint32_t h, uint32_t w) {
    if constexpr (form_nhwc) {
        return (n * H + h) * Wtr + w / 32;
    } else {
        return ((n * H + h) * W + w) / 32;
    }
}
inline uint32_t tile_row_off(uint32_t n, uint32_t h, uint32_t w) {
    if constexpr (form_nhwc) {
        return w % 32;
    } else {
        return ((n * H + h) * W + w) % 32;
    }
}

// in-image W range [w_lo, w_hi) a row segment of a W block reads (for its valid output sticks)
struct WRange {
    int32_t w_base;  // input column of ring position 0
    uint32_t span;   // positions the valid sticks read: (eff-1)*sW + kW
    uint32_t w_lo, w_hi;
};
inline WRange w_range(uint32_t wo_blk) {
    WRange r;
    r.w_base = (int32_t)(wo0_of(wo_blk) * sW) - (int32_t)pL;
    r.span = (wo_eff(wo_blk) - 1) * sW + kW;
    r.w_lo = (uint32_t)imax(r.w_base, 0);
    r.w_hi = (uint32_t)imin(r.w_base + (int32_t)r.span, (int32_t)W);
    return r;
}

// ---- TILE output (R1) ----
constexpr uint32_t rows_per_chain = N * Ho;  // output rows of one (c_blk, wo_blk) chain
// Stream mode (block_wo == Wo): output row u covers flat sticks [f0, f0 + Wo) of its chain, f0 = (u % rpc)*Wo.
// Groups completed by row u (the chain's last row flushes its partial group). Core starts sit on group
// boundaries (host split), so the running count matches across rows.
inline uint32_t stream_new_groups(uint32_t u) {
    const uint32_t r = u % rows_per_chain;
    const uint32_t f0 = r * Wo, f1 = f0 + Wo;
    const uint32_t done = (r + 1 == rows_per_chain) ? (f1 + 31) / 32 : f1 / 32;
    return done - f0 / 32;
}
// Direct mode: first output tile-row of the row segment (n, ho, wo_blk); eff/32 tile-rows follow.
inline uint32_t direct_tile_row(uint32_t n, uint32_t ho, uint32_t wo_blk) {
    return ((n * Ho + ho) * Wo + wo0_of(wo_blk)) / 32;
}

// ---- R2 ----
inline void decode_r2(uint32_t u, uint32_t& n, uint32_t& c_blk) {
    if constexpr (r2_cblk_major) {
        c_blk = u / N;
        n = u % N;
    } else {
        n = u / n_cblk;
        c_blk = u % n_cblk;
    }
}
constexpr uint32_t HW = H * W;
constexpr uint32_t r2_num_groups = (HW + 31) / 32;
// RM input: page of image row (n, h) at w = 0
inline uint32_t rm_row_page(uint32_t n, uint32_t h) { return (n * H + h) * row_pitch; }
// RM input: page of position pos = h * W + w of image n
inline uint32_t rm_pos_page(uint32_t n, uint32_t pos) {
    if constexpr (row_pitch == W) {
        return n * HW + pos;
    } else {
        return rm_row_page(n, pos / W) + pos % W;
    }
}
// TILE input: tile-row range of image n
inline uint32_t r2_tr_first(uint32_t n) {
    if constexpr (form_nhwc) {
        return n * H * Wtr;
    } else {
        return (n * HW) / 32;
    }
}
inline uint32_t r2_tr_count(uint32_t n) {
    if constexpr (form_nhwc) {
        return H * Wtr;
    } else {
        return ((n + 1) * HW - 1) / 32 - (n * HW) / 32 + 1;
    }
}

// R2_split: item range [i0, i1) of part p among r2_parts over `count` items (even split; every part non-empty when
// count >= r2_parts, which the host guarantees)
inline void r2_part_range(uint32_t count, uint32_t p, uint32_t& i0, uint32_t& i1) {
    i0 = (p * count) / r2_parts;
    i1 = ((p + 1) * count) / r2_parts;
}

}  // namespace gap
