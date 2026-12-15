// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// One GDN decode step for one (lane, value head) work item per loop: conv + SiLU, q/k l2 norm, the decay and write
// gates, the fp32 delta-rule state update, the read-out, the gated RMSNorm.  Rounding points follow tt/gdn.py (the
// oracle): fp32 conv sum -> bf16 -> silu -> bf16; the l2 norm's bf16 chain; beta in bf16; the state in fp32 (SFPU
// multiply / fp32 accumulate); matmul operands at HiFi4.  DST holds fp32 (4 tiles per acquire).
// Runtime args: 0 items on this core.

#include <cstdint>

#define REDUCE_OP (PoolType::SUM)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/exp.h"
#include "../../kernels/source_softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "../../kernels/source_reciprocal.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "trace.h"
#if GDN_ROWS_CHUNKED == 2
#include "api/compute/triangle_solve.h"
#endif

#ifndef GDN_SILU_ROWS
#define GDN_SILU_ROWS 0
#endif
// SiLU (as silu_tile) on the SFPU iterations [skip, skip + count) of one face only: an iteration is two tile rows, and
// the conv's useful rows are the core's own lanes (2-3 rows of 32).  The SFPU address still advances 8 iterations, as
// in calculate_silu, so the face stepping of the LLK wrapper is unchanged.  Rows outside the range keep their input.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en>
inline void calculate_silu_rows(uint32_t skip, uint32_t count) {
    HoistedIf<!is_fp32_dest_acc_en> c0 = EXP_21F_C0, c1 = EXP_21F_C1, c2 = EXP_21F_C2;
    HoistedIf<is_fp32_dest_acc_en> neg_ln2_hi = EXP_FP32_NEG_LN2_HI, p0 = EXP_FP32_P0;
    constexpr float p1 = EXP_FP32_P1;
    for (uint32_t d = 0; d < skip; d++) {
        sfpi::dst_reg++;
    }
    for (uint32_t d = 0; d < count; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat result = x * _sfpu_sigmoid_prgm_<is_fp32_dest_acc_en>(x, c0, c1, c2, neg_ln2_hi, p0, p1);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
    for (uint32_t d = skip + count; d < 8; d++) {
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

using namespace ckernel;

namespace {
constexpr uint32_t cb_p = 0, cb_s = 1, cb_t = 2, cb_z = 3, cb_ab = 4, cb_dtna = 5, cb_w = 6, cb_state = 7;
constexpr uint32_t cb_mask = 8, cb_scaler = 9, cb_convsum = 10, cb_qkv = 11, cb_sq = 12, cb_stat = 13, cb_unit = 14;
constexpr uint32_t cb_qrow = 15, cb_krow = 16, cb_kcol = 17, cb_beta = 18, cb_decay = 19;
constexpr uint32_t cb_vread = 22, cb_deltab = 23, cb_snew = 24, cb_outs = 25, cb_outg = 26, cb_rs = 27;
// the same L1 as cb_state, but unpacked through the source registers (matmul operand); cb_state itself is copy-only
constexpr uint32_t cb_smm = 28, cb_gall = 29, cb_osend = 30,
                   cb_om = 31;  // gall: [decay, beta] of every lane (rows), read by the reader
// The gated norm reuses recurrence buffers of the same format and depth.
constexpr uint32_t cb_obf = cb_om, cb_nrmw = cb_sq, cb_nrm = cb_unit, cb_sig = cb_vread, cb_sqo = cb_deltab;

// Perf ablation only (QWEN4_GDN_ABLATE bitmask, results are garbage): 32 conv+silu, 64 both l2 norms, 128 gate scalars,
// 512 gated norm, 2048/4096/8192/16384 recurrence: k read, update, q read-out, all replaced by CB bookkeeping with no
// math (the reader/writer bits are in reader.cpp / writer.cpp).
#ifndef GDN_ABLATE
#define GDN_ABLATE 0
#endif
constexpr bool abl_conv = GDN_ABLATE & 32, abl_l2 = GDN_ABLATE & 64, abl_gates = GDN_ABLATE & 128,
               abl_gnorm = GDN_ABLATE & 512, abl_p2 = GDN_ABLATE & 2048, abl_p3 = GDN_ABLATE & 4096,
               abl_p4 = GDN_ABLATE & 8192, abl_rec = GDN_ABLATE & 16384;
// G-A0 TIMING STUB (QWEN4_GDN_ROWS_STUB = R, 2..8; default 1 compiles the code below exactly as before): the recurrence
// of one item (v_read matmul, delta, k^T transpose, state update, q read-out) runs R times back to back on the
// L1-resident state, every repetition from the same state tile and the same k / q / v / decay / beta (NOT chained: the
// numbers are those of one row, the time is that of R).  Only the last repetition hands its state and its o row to the
// writer; the others drop their state and read-out.  Needs one item per core and every state CB at one item of depth
// (the host refuses anything else), so that the extra push / pop cycles wrap the CB pointers exactly (the snew / outs
// and the state / smm aliases stay in step).
#ifndef GDN_ROWS_STUB
#define GDN_ROWS_STUB 1
#endif
constexpr uint32_t rows_stub = GDN_ROWS_STUB;
constexpr bool stub = rows_stub > 1;
// G-A0b (QWEN4_GDN_ROWS_FULL bits, QWEN4_GDN_ROWS_REPLAY = P; default off and compiled out): the per-row work around
// the repeated recurrence.  Needs the stub (R rows per lane, tile row lane * R + j for repetition j).  bit 1 (pr):
// every repetition has its own decay / beta / mask tile (the reader builds R of them) and hands its o row to the writer
// (which merges row lane * R + j); bit 2 (rec_on, V2): every repetition packs its k rows, u rows and decay tile into
// cb_rec for the writer (the pending record); bit 4 (snap_on, V1): every repetition hands its state to the writer (a
// snapshot slot) instead of dropping it.  replay_n: P replay passes of the V2 read side (k^T, the state update pass
// from a record) before the repetitions.  Still timing, not chained: every repetition and every replay pass reads the
// same S_0.
#ifndef GDN_ROWS_FULL
#define GDN_ROWS_FULL 0
#endif
#ifndef GDN_ROWS_REPLAY
#define GDN_ROWS_REPLAY 0
#endif
constexpr bool pr = stub && (GDN_ROWS_FULL & 1), rec_on = pr && (GDN_ROWS_FULL & 2),
               snap_on = pr && (GDN_ROWS_FULL & 4);
constexpr uint32_t replay_n = pr ? GDN_ROWS_REPLAY : 0;
constexpr uint32_t cb_rk = 35, cb_ru = 36, cb_rec = 37,
                   rec_tiles = 9;  // replay k / u row tiles (reader), record out (k 4, u 4, g 1 tiles)
// G-A0c (QWEN4_GDN_ROWS_CHUNKED_STUB = 1 or 2; default off, compiled out; the host also sets GDN_ROWS_FULL = 3,
// GDN_ROWS_REPLAY = 1): the chunked / WY form of the R rows of a lane as ONE round (see `chunked_round`) instead of R
// repetitions of the recurrence.  2 = the (I + L) solve on the SFPU (`triangle_solve_tile`, exact fp32) instead of the
// Neumann matmul products.
#ifndef GDN_ROWS_CHUNKED
#define GDN_ROWS_CHUNKED 0
#endif
// Perf ablation of the chunked stub only (QWEN4_GDN_CHUNK_ABL bitmask, garbage results, the CB protocol is kept: a
// skipped stage is a fake reserve + push): 1 conv shifts, 2 commit pass, 4 KS / QS, 8 K^T + grams, 16 gate chain, 32 E,
// 64 L / QKE, 128 R, 256 solve, 512 U, 1024 record pack, 2048 o (the writer / reader bits 4096 .. 32768 are in
// writer.cpp / reader.cpp)
#ifndef GDN_CHUNK_ABL
#define GDN_CHUNK_ABL 0
#endif
// Real variants of the chunked stub (QWEN4_GDN_CHUNK_OPT bitmask, results unchanged), see chunked_round / writer.cpp
#ifndef GDN_CHUNK_OPT
#define GDN_CHUNK_OPT 0
#endif
// G-A1 (QWEN4_GDN_CHUNK_REAL=1, see reader.cpp): the chunked round is REAL.  No conv shift matmuls (the reader gathers
// the shifted conv inputs, history included) and the replay of n records: the u rows scaled by the suffix decays
// gamma_j (cb_gam, writer-built) on the SFPU before the one matmul pass.  (ln g stays log(g + 1e-30) of the gate
// chain's decay: abs error ~1e-7 in the cumulative gates, a g < 1e-20 saturates at -69.)
#ifndef GDN_CHUNK_REAL
#define GDN_CHUNK_REAL 0
#endif
#ifndef GDN_OUTLINE
#define GDN_OUTLINE 0
#endif
#if GDN_OUTLINE >= 2
#define GDN_OL2 __attribute__((noinline, noclone))
#else
#define GDN_OL2 ALWI
#endif
GDN_OL2 void cb_wait(uint32_t cb, uint32_t n) { CircularBuffer(cb).wait_front(n); }
GDN_OL2 void cb_pop(uint32_t cb, uint32_t n) { CircularBuffer(cb).pop_front(n); }
GDN_OL2 void cb_reserve(uint32_t cb, uint32_t n) { CircularBuffer(cb).reserve_back(n); }
GDN_OL2 void cb_push(uint32_t cb, uint32_t n) { CircularBuffer(cb).push_back(n); }
ALWI void fake_push(uint32_t cb, uint32_t n) {
    cb_reserve(cb, n);
    cb_push(cb, n);
}

#ifndef GDN_CONV_BATCH
#define GDN_CONV_BATCH 0
#endif
// GDN_TAPS_PACKED (E1): cb_t holds the whole tap image (54 pages of 96 B, pushed once by the reader); the conv indexes
// it exactly as before (piece 4t + i), the pages are popped at the end of the item
#ifndef GDN_TAPS_PACKED
#define GDN_TAPS_PACKED 0
#endif
constexpr uint32_t tap_pages = GDN_TAPS_PACKED ? 54 : 4 * 12;
#ifndef GDN_CONV_ABL  // perf ablation of the batched conv only (garbage results): 1 skip the tap multiplies, 2 skip
                      // silu
#define GDN_CONV_ABL 0
#endif

// the core's lane rows as SFPU iteration ranges of the top (faces 0, 1) and bottom (faces 2, 3) face rows
uint32_t silu_top_skip = 0, silu_top_count = 8, silu_bottom_skip = 0, silu_bottom_count = 8;
ALWI void set_lane_rows(uint32_t lane_lo, uint32_t lane_hi) {
    // GDN_SILU_ROWS: 1 = an SFPU iteration is two tile rows, 2 = every iteration (sanity: same as silu_tile), 3 = four
    // rows in two iterations (column halves)
    constexpr uint32_t rows_per = GDN_SILU_ROWS == 3 ? 4 : 2, iters_per = GDN_SILU_ROWS == 3 ? 2 : 1;
    silu_top_count = silu_bottom_count = 0;
    if constexpr (GDN_SILU_ROWS == 2) {
        silu_top_count = silu_bottom_count = 8;
        return;
    }
    if (lane_lo < 16) {
        const uint32_t hi = lane_hi < 15 ? lane_hi : 15;
        silu_top_skip = (lane_lo / rows_per) * iters_per;
        silu_top_count = ((hi / rows_per) + 1) * iters_per - silu_top_skip;
    }
    if (lane_hi >= 16) {
        const uint32_t lo = lane_lo > 16 ? lane_lo - 16 : 0;
        silu_bottom_skip = (lo / rows_per) * iters_per;
        silu_bottom_count = (((lane_hi - 16) / rows_per) + 1) * iters_per - silu_bottom_skip;
    }
}
// silu_tile on the core's lane rows only when GDN_SILU_ROWS, else the stock full tile
ALWI void silu_rows_tile(uint32_t idst) {
    if constexpr (GDN_SILU_ROWS) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            [face = 0u]() mutable {
                const bool top = face < 2;
                const uint32_t count = top ? silu_top_count : silu_bottom_count;
                if (count) {
                    sfpu::calculate_silu_rows<true>(top ? silu_top_skip : silu_bottom_skip, count);
                }
                ++face;
            },
            idst,
            VectorMode::RC)));
    } else {
        silu_tile(idst);
    }
}

constexpr uint32_t head_tiles = 4;  // 128 / 32
constexpr uint32_t qkv_tiles = 12;  // q, k, v x head_tiles
constexpr uint32_t head_state_tiles = 16;
// The last GDN_STATE_SPLIT_TILES tiles of each item's state arrive on a second CB (read by the reader RISC on NoC 1);
// the first head_state_tiles - GDN_STATE_SPLIT_TILES on cb_state (read by the writer RISC on NoC 0)
#ifndef GDN_STATE_SPLIT_TILES
#define GDN_STATE_SPLIT_TILES 0
#endif
#ifndef GDN_L2_EARLY
#define GDN_L2_EARLY 0
#endif
constexpr uint32_t cb_stateb = 20, cb_smmb = 21;
constexpr uint32_t split_tiles = GDN_STATE_SPLIT_TILES, state_a_tiles = head_state_tiles - split_tiles;
// state tile t of the item: its CB (copy view / matmul view) and its index in that CB
ALWI uint32_t state_cb(uint32_t t) { return t < state_a_tiles ? cb_state : cb_stateb; }
ALWI uint32_t smm_cb(uint32_t t) { return t < state_a_tiles ? cb_smm : cb_smmb; }
ALWI uint32_t state_idx(uint32_t t) { return t < state_a_tiles ? t : t - state_a_tiles; }
ALWI void state_wait() {
    cb_wait(cb_state, state_a_tiles);
    if constexpr (split_tiles) {
        cb_wait(cb_stateb, split_tiles);
    }
}
ALWI void state_pop() {
    cb_pop(cb_state, state_a_tiles);
    if constexpr (split_tiles) {
        cb_pop(cb_stateb, split_tiles);
    }
}
// The last GDN_OUT_SPLIT_TILES tiles of the new state go out on a second CB pair (cb_snewb / cb_outsb, one allocation
// like cb_snew / cb_outs), written to DRAM by the reader RISC on NoC 1; the others on cb_snew / cb_outs (writer RISC,
// NoC 0)
#ifndef GDN_OUT_SPLIT_TILES
#define GDN_OUT_SPLIT_TILES 0
#endif
constexpr uint32_t cb_snewb = 32, cb_outsb = 33;
constexpr uint32_t out_split = GDN_OUT_SPLIT_TILES, snew_a_tiles = head_state_tiles - out_split;
ALWI uint32_t snew_cb(uint32_t t) { return t < snew_a_tiles ? cb_snew : cb_snewb; }
ALWI uint32_t snew_idx(uint32_t t) { return t < snew_a_tiles ? t : t - snew_a_tiles; }
ALWI void outs_reserve() {
    cb_reserve(cb_outs, snew_a_tiles);  // the writers have drained the previous item's state
    cb_reserve(cb_snew, snew_a_tiles);
    if constexpr (out_split) {
        cb_reserve(cb_outsb, out_split);
        cb_reserve(cb_snewb, out_split);
    }
}
ALWI void snew_push() {
    cb_push(cb_snew, snew_a_tiles);
    if constexpr (out_split) {
        cb_push(cb_snewb, out_split);
    }
}
ALWI void snew_wait() {
    cb_wait(cb_snew, snew_a_tiles);
    if constexpr (out_split) {
        cb_wait(cb_snewb, out_split);
    }
}
// the new state is read back (pop snew) and handed to the writer RISCs (push outs: same bytes)
ALWI void snew_to_outs() {
    cb_pop(cb_snew, snew_a_tiles);
    cb_push(cb_outs, snew_a_tiles);
    if constexpr (out_split) {
        cb_pop(cb_snewb, out_split);
        cb_push(cb_outsb, out_split);
    }
}
// G-A0 stub: a repetition whose state is not written out is read back and dropped (pop snew, no push outs)
ALWI void snew_drop() {
    cb_pop(cb_snew, snew_a_tiles);
    if constexpr (out_split) {
        cb_pop(cb_snewb, out_split);
    }
}
constexpr uint32_t eps_bits = 0x358637BD;       // 1e-6f: l2 norm eps and RMS_NORM_EPS
constexpr uint32_t qk_scale_bits = 0x3DB504F3;  // 128^-0.5
constexpr uint32_t one_bits = 0x3F800000, twenty_bits = 0x41A00000;

// GDN_OUTLINE=1 (QWEN4_GDN_OUTLINE): the TRISC binary shrink.  Every ALWI sequence below that repeats at many call
// sites (a loop over the head's four tiles of one op, an init + data-format reconfig pair) becomes ONE noinline copy
// with runtime circular-buffer ids, instead of one fully unrolled copy per site (the 3 TRISC binaries are ~48 KB and
// every KB costs ~0.17 us of binary load before the kernel starts).  The ops, their order and their operands are
// unchanged: bit-identical. GDN_OUTLINE=2 also outlines every circular-buffer wait / pop / reserve / push (cb_wait
// ...), ~190 sites. Off (default): the same helpers are ALWI, i.e. the old inline code.
#ifndef GDN_OUTLINE
#define GDN_OUTLINE 0
#endif
#if GDN_OUTLINE
#define GDN_OL __attribute__((noinline, noclone))
#else
#define GDN_OL ALWI
#endif
// for j < n: pack_tile(j, cb)
GDN_OL void pack_n(uint32_t cb, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        pack_tile(j, cb);
    }
}
// for j < n: copy_tile(cb, first + j, j)
GDN_OL void copy_n(uint32_t cb, uint32_t first, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        copy_tile(cb, first + j, j);
    }
}
// for j < n: a[first + j] * b[first + j] -> dst j
GDN_OL void mul_n(uint32_t a, uint32_t b, uint32_t first, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        mul_tiles(a, b, first + j, first + j, j);
    }
}
// for j < n: a[first + j] * column-broadcast b[0] -> dst j
GDN_OL void mulc_n(uint32_t a, uint32_t b, uint32_t first, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        mul_tiles_bcast_cols(a, b, first + j, 0, j);
    }
}
// for j < n: a[j] * row-broadcast b[j] -> dst j
GDN_OL void mulr_n(uint32_t a, uint32_t b, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        mul_tiles_bcast_rows(a, b, j, j, j);
    }
}
// for j < n: row sums of a[j] with scaler tile `scaler_idx` -> dst 0
GDN_OL void reduce_n(uint32_t a, uint32_t scaler, uint32_t scaler_idx, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(a, scaler, j, scaler_idx, 0);
    }
}
// SFPU binary ops (MATH only)
GDN_OL void mulb_init() { mul_binary_tile_init(); }
GDN_OL void mulb(uint32_t a, uint32_t b, uint32_t c) { mul_binary_tile(a, b, c); }
// data-format reconfig + init pairs
GDN_OL void cfg_copy(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}
GDN_OL void cfg_mul(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    mul_init(a, b);
}
GDN_OL void cfg_mulr(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    mul_bcast_rows_init(a, b);
}
GDN_OL void cfg_mulc(uint32_t a, uint32_t b) {
    reconfig_data_format(a, b);
    mul_bcast_cols_init(a, b);
}
GDN_OL void cfg_mm(uint32_t a, uint32_t b) {
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    matmul_init(a, b);
}

// conv[t] = silu(bf16(sum_i slot_i[t] * tap_i[t])) for the 12 q/k/v tiles; taps broadcast row 0.  The reader pushes
// the inputs per tile (cb_s tile-major: tile t's slots at 3t + i; cb_t: its taps at 4t + i), so tile t starts as soon
// as its own eight tiles landed.
ALWI void conv_silu(uint32_t t_begin = 0, uint32_t t_end = qkv_tiles) {
    for (uint32_t t = t_begin; t < t_end; ++t) {
        cb_wait(cb_p, t + 1);
        cb_wait(cb_s, 3 * (t + 1));
        cb_wait(cb_t, 4 * (t + 1));
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_t);
        mul_bcast_rows_init(cb_s, cb_t);
        for (uint32_t tap = 0; tap < 3; ++tap) {
            mul_tiles_bcast_rows(cb_s, cb_t, 3 * t + tap, 4 * t + tap, 0);
        }
        reconfig_data_format(cb_p, cb_t);
        mul_bcast_rows_init(cb_p, cb_t);
        mul_tiles_bcast_rows(cb_p, cb_t, t, 4 * t + 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve(cb_convsum, 1);
        pack_reconfig_data_format(cb_convsum);
        pack_tile(0, cb_convsum);
        cb_push(cb_convsum, 1);
        tile_regs_release();

        cb_wait(cb_convsum, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_convsum);
        copy_init(cb_convsum);
        copy_tile(cb_convsum, 0, 0);
        silu_tile_init();
        silu_rows_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve(cb_qkv, 1);
        pack_reconfig_data_format(cb_qkv);
        pack_tile(0, cb_qkv);
        cb_push(cb_qkv, 1);
        tile_regs_release();
        cb_pop(cb_convsum, 1);
    }
}

// The same conv in batches of 4 tiles (one DST section for the taps, one for the SiLU): the op inits, data format
// reconfigs and DST syncs are paid once per batch instead of once per tile (QWEN4_GDN_CONV_BATCH=1).  Per DST tile the
// op sequence is the one of conv_silu(): three slot taps, then the projection tap.
ALWI void conv_silu_batched(uint32_t t_begin = 0, uint32_t t_end = qkv_tiles) {
    constexpr uint32_t batch = 4;
    for (uint32_t t0 = t_begin; t0 < t_end; t0 += batch) {
        cb_wait(cb_p, t0 + batch);
        cb_wait(cb_s, 3 * (t0 + batch));
        cb_wait(cb_t, 4 * (t0 + batch));
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_t);
        mul_bcast_rows_init(cb_s, cb_t);
        for (uint32_t u = 0; u < batch; ++u) {
            for (uint32_t tap = 0; tap < 3; ++tap) {
                if constexpr (!(GDN_CONV_ABL & 1)) {
                    mul_tiles_bcast_rows(cb_s, cb_t, 3 * (t0 + u) + tap, 4 * (t0 + u) + tap, u);
                }
            }
        }
        reconfig_data_format(cb_p, cb_t);
        mul_bcast_rows_init(cb_p, cb_t);
        for (uint32_t u = 0; u < batch; ++u) {
            if constexpr (!(GDN_CONV_ABL & 1)) {
                mul_tiles_bcast_rows(cb_p, cb_t, t0 + u, 4 * (t0 + u) + 3, u);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve(cb_convsum, batch);
        pack_reconfig_data_format(cb_convsum);
        pack_n(cb_convsum, batch);
        cb_push(cb_convsum, batch);
        tile_regs_release();

        cb_wait(cb_convsum, batch);
        tile_regs_acquire();
        cfg_copy(cb_convsum);
        copy_n(cb_convsum, 0, batch);
        silu_tile_init();
        for (uint32_t u = 0; u < batch; ++u) {
            if constexpr (!(GDN_CONV_ABL & 2)) {
                silu_rows_tile(u);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve(cb_qkv, batch);
        pack_reconfig_data_format(cb_qkv);
        pack_n(cb_qkv, batch);
        cb_push(cb_qkv, batch);
        tile_regs_release();
        cb_pop(cb_convsum, batch);
    }
}

// unit = x * rsqrt(sum(x*x) + eps) in the oracle's bf16 chain; the fp32 copy of unit -> out_cb.
ALWI void l2_norm(uint32_t base, uint32_t out_cb) {
    cfg_mul(cb_qkv, cb_qkv);
    pack_reconfig_data_format(cb_sq);
    cb_reserve(cb_sq, head_tiles);
    tile_regs_acquire();
    mul_n(cb_qkv, cb_qkv, base, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_sq, head_tiles);
    tile_regs_release();
    cb_push(cb_sq, head_tiles);

    cb_wait(cb_sq, head_tiles);
    reconfig_data_format(cb_scaler, cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_stat);
    pack_reconfig_data_format(cb_stat);
    tile_regs_acquire();
    reduce_n(cb_sq, cb_scaler, 0, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve(cb_stat, 1);
    pack_tile(0, cb_stat);
    cb_push(cb_stat, 1);
    tile_regs_release();
    reduce_uninit();
    cb_pop(cb_sq, head_tiles);

    // + eps -> bf16, then rsqrt -> bf16
    for (uint32_t step = 0; step < 2; ++step) {
        cb_wait(cb_stat, 1);
        cfg_copy(cb_stat);
        if (step == 0) {
            binop_with_scalar_tile_init();
        } else {
            sqrt_tile_init();
            qwen38_recip_tile_init();
        }
        tile_regs_acquire();
        copy_tile(cb_stat, 0, 0);
        if (step == 0) {
            add_unary_tile(0, eps_bits);
        } else {
            sqrt_tile(0);
            qwen38_recip_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve(cb_stat, 1);
        pack_tile(0, cb_stat);
        cb_push(cb_stat, 1);
        tile_regs_release();
        cb_pop(cb_stat, 1);
    }

    cb_wait(cb_stat, 1);
    cfg_mulc(cb_qkv, cb_stat);
    pack_reconfig_data_format(cb_unit);
    cb_reserve(cb_unit, head_tiles);
    tile_regs_acquire();
    mulc_n(cb_qkv, cb_stat, base, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_unit, head_tiles);
    tile_regs_release();
    cb_push(cb_unit, head_tiles);
    cb_pop(cb_stat, 1);

    cb_wait(cb_unit, head_tiles);
    cfg_copy(cb_unit);
    pack_reconfig_data_format(out_cb);
    cb_reserve(out_cb, head_tiles);
    tile_regs_acquire();
    copy_n(cb_unit, 0, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(out_cb, head_tiles);
    tile_regs_release();
    cb_push(out_cb, head_tiles);
    cb_pop(cb_unit, head_tiles);
}

// decay = exp(neg_exp_A * softplus(a + dt_bias)) and beta = bf16(sigmoid(b)) of every lane at once as full tiles (the
// head's values are in column `head` of a / b); the reader copies one lane's element into the item's decay / beta
// tiles.
ALWI void gates_all() {
    cb_wait(cb_ab, 2);
    cb_wait(cb_dtna, 2);
    cb_reserve(cb_gall, 2);

    tile_regs_acquire();
    cfg_copy(cb_ab);
    copy_tile(cb_ab, 0, 0);
    cfg_copy(cb_dtna);
    copy_tile(cb_dtna, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    qwen38_softplus_tile(0, one_bits, one_bits, twenty_bits);
    copy_tile(cb_dtna, 1, 1);
    mulb_init();
    mulb(0, 1, 0);
    exp_tile_init<false>();
    exp_tile<false>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_gall);
    pack_tile(0, cb_gall);
    tile_regs_release();

    tile_regs_acquire();
    cfg_copy(cb_ab);
    copy_tile(cb_ab, 1, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve(cb_stat, 1);
    pack_reconfig_data_format(cb_stat);
    pack_tile(0, cb_stat);
    cb_push(cb_stat, 1);
    tile_regs_release();

    cb_wait(cb_stat, 1);
    tile_regs_acquire();
    cfg_copy(cb_stat);
    copy_tile(cb_stat, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_gall);
    pack_tile(0, cb_gall);
    tile_regs_release();
    cb_pop(cb_stat, 1);
    cb_push(cb_gall, 2);
    cb_pop(cb_ab, 2);
    cb_pop(cb_dtna, 2);
}

// the 4 x 4 matmuls of v_read = k S (dst j accumulates over i) and of the read-out o = q S_new
GDN_OL void mm_vread() {
    for (uint32_t j = 0; j < head_tiles; ++j) {
        for (uint32_t i = 0; i < (abl_p2 ? 1 : head_tiles); ++i) {
            matmul_tiles(cb_krow, smm_cb(i * head_tiles + j), i, state_idx(i * head_tiles + j), j);
        }
    }
}
GDN_OL void mm_readout() {
    for (uint32_t j = 0; j < head_tiles; ++j) {
        for (uint32_t i = 0; i < (abl_p4 ? 1 : head_tiles); ++i) {
            matmul_tiles(cb_qrow, snew_cb(i * head_tiles + j), i, snew_idx(i * head_tiles + j), j);
        }
    }
}

// GDN_CHUNK_OPT & 8: the chunked round reconfigures the packer once (fp32) and once for cb_osend (bf16) instead of
// before every pack: every circular buffer it packs to except cb_osend is fp32 with the same tile shape
ALWI void pk_cfg(uint32_t cb) {
    if constexpr (!(GDN_CHUNK_OPT & 8)) {
        pack_reconfig_data_format(cb);
    }
}

// GDN_CHUNK_OPT & 16: the head's four tile transposes in ONE DST section instead of four
ALWI void transpose_head(uint32_t cb_src, uint32_t cb_dst) {
    cb_reserve(cb_dst, head_tiles);
    tile_regs_acquire();
    for (uint32_t i = 0; i < head_tiles; ++i) {
        transpose_tile(cb_src, i, i);
    }
    tile_regs_commit();
    tile_regs_wait();
    pk_cfg(cb_dst);
    pack_n(cb_dst, head_tiles);
    tile_regs_release();
    cb_push(cb_dst, head_tiles);
}

// G-A0b V2 record write: this repetition's k rows (cb_krow), u rows (cb_deltab) and decay tile (cb_decay) copied into
// cb_rec for the writer, which sends the item's row of each (k_j, u_j, g_j: 1,088 B) to the record buffer.
ALWI void record_pack(uint32_t cb_ksrc = cb_krow, uint32_t cb_usrc = cb_deltab, uint32_t cb_gsrc = cb_decay) {
    cb_reserve(cb_rec, rec_tiles);
    pk_cfg(cb_rec);
    for (uint32_t part = 0; part < 3; ++part) {
        const uint32_t src = part == 0 ? cb_ksrc : part == 1 ? cb_usrc : cb_gsrc;
        const uint32_t n = part == 2 ? 1 : head_tiles;
        cb_wait(src, n);
        tile_regs_acquire();
        cfg_copy(src);
        copy_n(src, 0, n);
        tile_regs_commit();
        tile_regs_wait();
        pack_n(cb_rec, n);
        tile_regs_release();
    }
    cb_push(cb_rec, rec_tiles);
}

// G-A0b V2 read side: one pending record (k row tiles cb_rk and u row tiles cb_ru, row 0 only, built by the reader; g
// as a full tile in cb_decay) replayed onto the L1-resident state: k^T, then the state update pass of the recurrence
// (copy S, S * g, += k^T u on the matmul unit, pack), the result dropped (timing: every pass reads S_0).
ALWI void replay_pass(bool keep = false, uint32_t cb_uu = cb_ru) {
    cb_wait(cb_rk, head_tiles);
    cb_wait(cb_uu, head_tiles);
    cb_wait(cb_decay, 1);
    reconfig_data_format_srca(cb_rk);
    transpose_init(cb_rk);
    if constexpr (GDN_CHUNK_OPT & 16) {
        transpose_head(cb_rk, cb_kcol);
    } else {
        pk_cfg(cb_kcol);
        cb_reserve(cb_kcol, head_tiles);
        for (uint32_t i = 0; i < head_tiles; ++i) {
            tile_regs_acquire();
            transpose_tile(cb_rk, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_kcol);
            tile_regs_release();
        }
        cb_push(cb_kcol, head_tiles);
    }
    cb_pop(cb_rk, head_tiles);
    cb_wait(cb_kcol, head_tiles);
    outs_reserve();
    pk_cfg(cb_snew);
    for (uint32_t t0 = 0; t0 < head_state_tiles; t0 += 3) {
        const uint32_t n = head_state_tiles - t0 < 3 ? head_state_tiles - t0 : 3;
        tile_regs_acquire();
        cfg_copy(state_cb(t0));
        for (uint32_t s = 0; s < n; ++s) {
            copy_tile(state_cb(t0 + s), state_idx(t0 + s), s);
        }
        copy_tile(cb_decay, 0, 3);
        mulb_init();
        for (uint32_t s = 0; s < n; ++s) {
            mulb(s, 3, s);
        }
        cfg_mm(cb_kcol, cb_uu);
        for (uint32_t s = 0; s < n; ++s) {
            matmul_tiles(cb_kcol, cb_uu, (t0 + s) / head_tiles, (t0 + s) % head_tiles, s);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t s = 0; s < n; ++s) {
            pack_tile(s, snew_cb(t0 + s));
        }
        tile_regs_release();
    }
    snew_push();
    cb_pop(cb_kcol, head_tiles);
    cb_pop(cb_uu, head_tiles);
    cb_pop(cb_decay, 1);
    if (!keep) {
        snew_wait();
        snew_drop();
    }
}

#if GDN_CHUNK_REAL
constexpr uint32_t cb_gam = 60, cb_ru2 = 62;
// G-A1 replay of the n pending records of the previous round (n from the commit table, 0 = none: the writer left k, u
// rows and gamma zero and the decay tile 1): S_n = G S_stored + K^T (gamma u), G = g_0 .. g_(n-1), gamma_j = g_(j+1) ..
// g_(n-1).  The gamma scaling of the u rows is exact (SFPU, cb_ru / cb_gam are copy-only), the rest is replay_pass.
ALWI void replay_real() {
    cb_wait(cb_ru, head_tiles);
    cb_wait(cb_gam, 1);
    cb_reserve(cb_ru2, head_tiles);
    for (uint32_t t0 = 0; t0 < head_tiles; t0 += 2) {
        tile_regs_acquire();
        cfg_copy(cb_ru);
        copy_tile(cb_ru, t0, 0);
        copy_tile(cb_ru, t0 + 1, 1);
        cfg_copy(cb_gam);
        copy_tile(cb_gam, 0, 2);
        mulb_init();
        mulb(0, 2, 0);
        mulb(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pk_cfg(cb_ru2);
        pack_tile(0, cb_ru2);
        pack_tile(1, cb_ru2);
        tile_regs_release();
    }
    cb_push(cb_ru2, head_tiles);
    cb_pop(cb_ru, head_tiles);
    cb_pop(cb_gam, 1);
    replay_pass(true, cb_ru2);
}
#endif

#if GDN_ROWS_CHUNKED
// G-A0c CENSUS of the chunked / WY form (KA_DESIGN.md sections 2 and 3): the R rows of a lane (tile rows lane * R + j,
// the other rows of the 32-row tile are other lanes') as ONE round instead of R repetitions. Every stage is a real tile
// op on real data with the real dependencies; the masks (reader-built, cb_cm) cut every product to the lane's R x R
// block.  Stages, with their op census (MM = matmul tile, SF = SFPU / copy tile, FP = FPU bcast tile op, TR =
// transpose, PK = pack tile):
//   conv   12 x 3 shift matmuls on dummy operands (the real conv replaces the reader's tap gathers)      MM 36 PK 36
//   commit the V2 replay of ONE pending record on the state, written to snew -> outs (the round's one state write)  MM
//   16 SF 32 TR 4   PK 16 KS, QS K S_0 and Q S_0 read from snew MM 32                    PK 8 gram   K^T, G = K K^T, QK
//   = Q K^T                                                                           MM 8       TR 4          PK 6 vec
//   ln g, the head's ln g / beta columns (x one-hot), cum = M_incl ln g, cum^T, e^cum, beta e^cum         MM 3  SF 6 TR
//   1         PK 6 E      E = exp(min(cum_j - cum_i, 0)) as exp(D x M_incl), strict / inclusive masks FP 2  SF 8 PK 2
//   L, QKE L = beta_j E_ji (k_j . k_i) strict lower, QKE = QK x E                                              FP 1  SF
//   6               PK 2 solve  (I + L)^-1 = (I - L)(I + L^2)(I + L^4) (2 products for R <= 4, 4 for R > 4) or SFPU
//   forward subst.  MM 2/4 SF 4..7             PK 3..6 R, U   R = beta V - beta e^cum KS (4 tiles), U = (I + L)^-1 R MM
//   4  FP 8 SF 4          PK 8 o      o = e^cum QS + QKE U, x 128^-0.5 (4 tiles) MM 4  FP 4 SF 8          PK 4 rec k,
//   U, g records to the writer (the stub's record_pack)                                                       SF 9 PK 9
constexpr uint32_t cb_cm = 38, cb_qs = 39, cb_gq = 40, cb_ln = 41, cb_vc = 42, cb_cu = 43, cb_cut = 44, cb_ec = 45,
                   cb_bec = 46, cb_es = 47, cb_ei = 48, cb_ml = 49, cb_qke = 50, cb_n1 = 51, cb_n2 = 52, cb_n3 = 53,
                   cb_n4 = 54, cb_n5 = 55, cb_iv = 56, cb_r = 57, cb_u = 58, cb_sh = 59;
constexpr uint32_t m_strict = 0, m_incl = 1, m_sel = 2, m_eye = 3, m_ones = 4;  // tiles of cb_cm (reader-built, fp32)
constexpr bool o_tile_push = (GDN_CHUNK_OPT & 4) && !(GDN_CHUNK_ABL & 2048);  // GDN_CHUNK_OPT & 4: push o tile by tile
constexpr bool long_neumann = GDN_ROWS_STUB > 4;                                // L^4 = 0 for R <= 4

// one DST section whose result tiles 0 .. n - 1 are packed to `out`
template <typename F>
ALWI void cr_stage(uint32_t out, uint32_t n, F body) {
    cb_reserve(out, n);
    tile_regs_acquire();
    body();
    tile_regs_commit();
    tile_regs_wait();
    pk_cfg(out);
    pack_n(out, n);
    tile_regs_release();
    cb_push(out, n);
}
// cr_stage unless the ablation bit is set (then a fake reserve + push of the same tiles)
template <uint32_t bit, typename F>
ALWI void cr_stage_a(uint32_t out, uint32_t n, F body) {
    if constexpr (GDN_CHUNK_ABL & bit) {
        fake_push(out, n);
    } else {
        cr_stage(out, n, body);
    }
}
// the 4 x 4 matmuls of a row tile set `a` (k or q) against the state tiles of cb_snew
GDN_OL void mm_snew(uint32_t a) {
    for (uint32_t j = 0; j < head_tiles; ++j) {
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(a, snew_cb(i * head_tiles + j), i, snew_idx(i * head_tiles + j), j);
        }
    }
}

ALWI void chunked_round(bool last) {
    state_wait();
    cb_wait(cb_cm, 5);
    cb_wait(cb_krow, head_tiles);
    cb_wait(cb_qrow, head_tiles);
    cb_wait(cb_qkv, head_tiles);  // v
    if constexpr (GDN_CHUNK_OPT & 8) {
        pack_reconfig_data_format(cb_snew);  // fp32 from here to the o stage, see pk_cfg (any fp32 tile CB)
    }
    // conv: the 36 selection matmuls (dummy operands, results dropped); G-A1: none, the reader gathers the shifted
    // inputs
    if constexpr (!(GDN_CHUNK_ABL & 1) && !GDN_CHUNK_REAL) {
        if constexpr (GDN_CHUNK_OPT & 8) {
            cfg_mm(cb_cm, cb_cm);  // one init for the 12 stages
        }
        for (uint32_t t = 0; t < qkv_tiles; ++t) {
            cr_stage(cb_sh, 3, [&] {
                if constexpr (!(GDN_CHUNK_OPT & 8)) {
                    cfg_mm(cb_cm, cb_cm);
                }
                for (uint32_t s = 0; s < 3; ++s) {
                    matmul_tiles(cb_cm, cb_cm, m_eye, m_ones, s);
                }
            });
            cb_wait(cb_sh, 3);
            cb_pop(cb_sh, 3);
        }
    }
    // commit: the pending record replayed on S_stored -> S_0 in snew
    if constexpr (GDN_CHUNK_ABL & 2) {
        cb_wait(cb_rk, head_tiles);
        cb_pop(cb_rk, head_tiles);
        cb_wait(cb_ru, head_tiles);
        cb_pop(cb_ru, head_tiles);
        cb_wait(cb_decay, 1);
        cb_pop(cb_decay, 1);
        outs_reserve();
        snew_push();
    } else {
#if GDN_CHUNK_REAL
        replay_real();
#else
        replay_pass(true);
#endif
    }
    state_pop();
    // K S_0 and Q S_0 straight from snew, which then goes out (the one state write of the round)
    snew_wait();
    cr_stage_a<4>(cb_deltab, head_tiles, [&] {
        cfg_mm(cb_krow, cb_snew);
        mm_snew(cb_krow);
    });
    cr_stage_a<4>(cb_qs, head_tiles, [&] {
        cfg_mm(cb_qrow, cb_snew);
        mm_snew(cb_qrow);
    });
    snew_to_outs();
    // K^T, the grams G = K K^T and QK = Q K^T
    if constexpr (GDN_CHUNK_ABL & 8) {
        fake_push(cb_kcol, head_tiles);
    } else {
        reconfig_data_format_srca(cb_krow);
        transpose_init(cb_krow);
        if constexpr (GDN_CHUNK_OPT & 16) {
            transpose_head(cb_krow, cb_kcol);
        } else {
            pk_cfg(cb_kcol);
            cb_reserve(cb_kcol, head_tiles);
            for (uint32_t i = 0; i < head_tiles; ++i) {
                tile_regs_acquire();
                transpose_tile(cb_krow, i, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_kcol);
                tile_regs_release();
            }
            cb_push(cb_kcol, head_tiles);
        }
    }
    cb_wait(cb_kcol, head_tiles);
    cr_stage_a<8>(cb_gq, 2, [&] {
        cfg_mm(cb_krow, cb_kcol);
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(cb_krow, cb_kcol, i, i, 0);
        }
        cfg_mm(cb_qrow, cb_kcol);
        for (uint32_t i = 0; i < head_tiles; ++i) {
            matmul_tiles(cb_qrow, cb_kcol, i, i, 1);
        }
    });
    cb_pop(cb_kcol, head_tiles);
    // the lane's gate columns: ln g of every row, the head's ln g / beta column (x the one-hot), cum, cum^T, e^cum,
    // beta e^cum
    cb_wait(cb_gall, 2);
    cr_stage_a<16>(cb_ln, 1, [&] {
        cfg_copy(cb_gall);
        copy_tile(cb_gall, 0, 0);
        binop_with_scalar_tile_init();  // g + 1e-30: the log of a padding entry (g = 0) stays finite (the real kernel
                                        // takes the pre-exp gate)
        add_unary_tile(0, 0x0DA24260);
        log_tile_init();
        log_tile(0);
    });
    cb_wait(cb_ln, 1);
    cr_stage_a<16>(cb_vc, 2, [&] {
        cfg_mm(cb_ln, cb_cm);
        matmul_tiles(cb_ln, cb_cm, 0, m_sel, 0);
        cfg_mm(cb_gall, cb_cm);
        matmul_tiles(cb_gall, cb_cm, 1, m_sel, 1);
    });
    cb_pop(cb_ln, 1);
    cb_wait(cb_vc, 2);
    if constexpr (GDN_CHUNK_OPT & 32) {
        // cum, e^cum and beta e^cum from ONE section: the cumsum product twice (dst 0 = cum, dst 1 -> e^cum), the beta
        // column copied in, beta e^cum = dst 2
        if constexpr (GDN_CHUNK_ABL & 16) {
            fake_push(cb_cu, 1);
            fake_push(cb_ec, 1);
            fake_push(cb_bec, 1);
        } else {
            cb_reserve(cb_cu, 1);
            cb_reserve(cb_ec, 1);
            cb_reserve(cb_bec, 1);
            tile_regs_acquire();
            cfg_mm(cb_cm, cb_vc);
            matmul_tiles(cb_cm, cb_vc, m_incl, 0, 0);
            matmul_tiles(cb_cm, cb_vc, m_incl, 0, 1);
            exp_tile_init<false>();
            exp_tile<false>(1);
            cfg_copy(cb_vc);
            copy_tile(cb_vc, 1, 2);
            mulb_init();
            mulb(2, 1, 2);
            tile_regs_commit();
            tile_regs_wait();
            pk_cfg(cb_cu);
            pack_tile(0, cb_cu);
            pk_cfg(cb_ec);
            pack_tile(1, cb_ec);
            pk_cfg(cb_bec);
            pack_tile(2, cb_bec);
            tile_regs_release();
            cb_push(cb_cu, 1);
            cb_push(cb_ec, 1);
            cb_push(cb_bec, 1);
        }
        cb_wait(cb_cu, 1);
        cr_stage_a<16>(cb_cut, 1, [&] {
            reconfig_data_format_srca(cb_cu);
            transpose_init(cb_cu);
            transpose_tile(cb_cu, 0, 0);
        });
        cb_wait(cb_ec, 1);
    } else {
        cr_stage_a<16>(cb_cu, 1, [&] {
            cfg_mm(cb_cm, cb_vc);
            matmul_tiles(cb_cm, cb_vc, m_incl, 0, 0);
        });
        cb_wait(cb_cu, 1);
        cr_stage_a<16>(cb_cut, 1, [&] {
            reconfig_data_format_srca(cb_cu);
            transpose_init(cb_cu);
            transpose_tile(cb_cu, 0, 0);
        });
        cr_stage_a<16>(cb_ec, 1, [&] {
            cfg_copy(cb_cu);
            copy_tile(cb_cu, 0, 0);
            exp_tile_init<false>();
            exp_tile<false>(0);
        });
        cb_wait(cb_ec, 1);
        cr_stage_a<16>(cb_bec, 1, [&] {
            cfg_copy(cb_vc);
            copy_tile(cb_vc, 1, 0);
            cfg_copy(cb_ec);
            copy_tile(cb_ec, 0, 1);
            mulb_init();
            mulb(0, 1, 0);
        });
    }
    // E_ji = exp(cum_j - cum_i) on the lane's block: the exponent is masked to <= 0 BEFORE the exp (the masked upper
    // triangle would overflow), then the strict / inclusive masks
    cb_wait(cb_cut, 1);
    cb_reserve(cb_es, 1);
    cb_reserve(cb_ei, 1);
    if constexpr (!(GDN_CHUNK_ABL & 32)) {
        tile_regs_acquire();
        cfg_mulc(cb_cm, cb_cu);
        mul_tiles_bcast_cols(cb_cm, cb_cu, m_ones, 0, 0);
        cfg_mulr(cb_cm, cb_cut);
        mul_tiles_bcast_rows(cb_cm, cb_cut, m_ones, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        cfg_copy(cb_cm);
        copy_tile(cb_cm, m_incl, 2);
        copy_tile(cb_cm, m_strict, 3);
        mulb_init();
        mulb(0, 2, 0);
        exp_tile_init<false>();
        exp_tile<false>(0);
        mulb_init();
        mulb(0, 3, 3);
        mulb(0, 2, 2);
        tile_regs_commit();
        tile_regs_wait();
        pk_cfg(cb_es);
        pack_tile(3, cb_es);
        pk_cfg(cb_ei);
        pack_tile(2, cb_ei);
        tile_regs_release();
    }
    cb_push(cb_es, 1);
    cb_push(cb_ei, 1);
    cb_pop(cb_cut, 1);
    // L = beta_j E_ji G_ji (strictly lower), QKE = QK x E (inclusive)
    cb_wait(cb_gq, 2);
    cb_wait(cb_es, 1);
    cr_stage_a<64>(cb_ml, 1, [&] {
        cfg_mulc(cb_gq, cb_vc);
        mul_tiles_bcast_cols(cb_gq, cb_vc, 0, 1, 0);
        cfg_copy(cb_es);
        copy_tile(cb_es, 0, 1);
        mulb_init();
        mulb(0, 1, 0);
    });
    cb_wait(cb_ei, 1);
    cr_stage_a<64>(cb_qke, 1, [&] {
        cfg_copy(cb_gq);
        copy_tile(cb_gq, 1, 0);
        cfg_copy(cb_ei);
        copy_tile(cb_ei, 0, 1);
        mulb_init();
        mulb(0, 1, 0);
    });
    cb_pop(cb_gq, 2);
    cb_pop(cb_es, 1);
    cb_pop(cb_ei, 1);
    // R = beta V - (beta e^cum) KS
    cb_wait(cb_bec, 1);
    cb_wait(cb_deltab, head_tiles);
    cb_reserve(cb_r, head_tiles);
    if constexpr (GDN_CHUNK_OPT & 16) {  // two tiles per DST section: R_j in dst 0 / 2, beta e^cum KS_j in dst 1 / 3
        for (uint32_t j = 0; j < (GDN_CHUNK_ABL & 128 ? 0 : head_tiles); j += 2) {
            tile_regs_acquire();
            cfg_mulc(cb_qkv, cb_vc);
            mul_tiles_bcast_cols(cb_qkv, cb_vc, j, 1, 0);
            mul_tiles_bcast_cols(cb_qkv, cb_vc, j + 1, 1, 2);
            cfg_mulc(cb_deltab, cb_bec);
            mul_tiles_bcast_cols(cb_deltab, cb_bec, j, 0, 1);
            mul_tiles_bcast_cols(cb_deltab, cb_bec, j + 1, 0, 3);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            sub_binary_tile(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pk_cfg(cb_r);
            pack_tile(0, cb_r);
            pack_tile(2, cb_r);
            tile_regs_release();
        }
    } else {
        for (uint32_t j = 0; j < (GDN_CHUNK_ABL & 128 ? 0 : head_tiles); ++j) {
            tile_regs_acquire();
            cfg_mulc(cb_qkv, cb_vc);
            mul_tiles_bcast_cols(cb_qkv, cb_vc, j, 1, 0);
            cfg_mulc(cb_deltab, cb_bec);
            mul_tiles_bcast_cols(cb_deltab, cb_bec, j, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pk_cfg(cb_r);
            pack_tile(0, cb_r);
            tile_regs_release();
        }
    }
    cb_push(cb_r, head_tiles);
    cb_pop(cb_deltab, head_tiles);
    cb_pop(cb_bec, 1);
    // U = (I + L)^-1 R
    cb_wait(cb_ml, 1);
    cb_wait(cb_r, head_tiles);
#if GDN_ROWS_CHUNKED == 2
    {
        cb_reserve(cb_u, head_tiles);
        for (uint32_t j = 0; j < head_tiles; ++j) {
            tile_regs_acquire();
            cfg_copy(cb_r);
            copy_tile(cb_r, j, 0);
            triangle_solve_tile_init();
            triangle_solve_tile(cb_ml, 0, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_u);
            pack_tile(1, cb_u);
            tile_regs_release();
        }
        cb_push(cb_u, head_tiles);
    }
#else
    {
        uint32_t inv = long_neumann ? cb_iv : cb_n4;
        if constexpr (GDN_CHUNK_ABL & 256) {
            fake_push(inv, 1);
        } else if constexpr (GDN_CHUNK_OPT & 64) {
            // GDN_CHUNK_OPT & 64: I - L, L^2 and I + L^2 from ONE section, (I - L)(I + L^2) and I + L^4 from ONE
            // section
            cb_reserve(cb_n1, 1);
            cb_reserve(cb_n2, 1);
            cb_reserve(cb_n3, 1);
            tile_regs_acquire();
            cfg_mm(cb_ml, cb_ml);
            matmul_tiles(cb_ml, cb_ml, 0, 0, 0);  // dst 0 = L^2
            cfg_copy(cb_cm);
            copy_tile(cb_cm, m_eye, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 2);  // dst 2 = I + L^2
            cfg_copy(cb_ml);
            copy_tile(cb_ml, 0, 3);
            sub_binary_tile_init();
            sub_binary_tile(1, 3, 3);  // dst 3 = I - L
            tile_regs_commit();
            tile_regs_wait();
            pk_cfg(cb_n2);
            pack_tile(0, cb_n2);
            pk_cfg(cb_n3);
            pack_tile(2, cb_n3);
            pk_cfg(cb_n1);
            pack_tile(3, cb_n1);
            tile_regs_release();
            cb_push(cb_n2, 1);
            cb_push(cb_n3, 1);
            cb_push(cb_n1, 1);
            cb_wait(cb_n1, 1);
            cb_wait(cb_n3, 1);
            if constexpr (long_neumann) {
                cb_wait(cb_n2, 1);
                cb_reserve(cb_n4, 1);
                cb_reserve(cb_n5, 1);
                tile_regs_acquire();
                cfg_mm(cb_n1, cb_n3);
                matmul_tiles(cb_n1, cb_n3, 0, 0, 0);  // dst 0 = (I - L)(I + L^2)
                matmul_tiles(cb_n2, cb_n2, 0, 0, 1);  // dst 1 = L^4
                cfg_copy(cb_cm);
                copy_tile(cb_cm, m_eye, 2);
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);  // dst 1 = I + L^4
                tile_regs_commit();
                tile_regs_wait();
                pk_cfg(cb_n4);
                pack_tile(0, cb_n4);
                pk_cfg(cb_n5);
                pack_tile(1, cb_n5);
                tile_regs_release();
                cb_push(cb_n4, 1);
                cb_push(cb_n5, 1);
                cb_pop(cb_n1, 1);
                cb_pop(cb_n3, 1);
                cb_pop(cb_n2, 1);
                cb_wait(cb_n5, 1);
                cb_wait(cb_n4, 1);
                cr_stage(cb_iv, 1, [&] {  // (I - L)(I + L^2)(I + L^4)
                    cfg_mm(cb_n4, cb_n5);
                    matmul_tiles(cb_n4, cb_n5, 0, 0, 0);
                });
                cb_pop(cb_n4, 1);
                cb_pop(cb_n5, 1);
            } else {
                cr_stage(cb_n4, 1, [&] {  // (I - L)(I + L^2)
                    cfg_mm(cb_n1, cb_n3);
                    matmul_tiles(cb_n1, cb_n3, 0, 0, 0);
                });
                cb_pop(cb_n1, 1);
                cb_pop(cb_n3, 1);
                cb_wait(cb_n2, 1);
                cb_pop(cb_n2, 1);
            }
        } else {
            cr_stage(cb_n1, 1, [&] {  // I - L
                cfg_copy(cb_cm);
                copy_tile(cb_cm, m_eye, 0);
                cfg_copy(cb_ml);
                copy_tile(cb_ml, 0, 1);
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);
            });
            cb_reserve(cb_n2, 1);
            cb_reserve(cb_n3, 1);
            tile_regs_acquire();  // L^2 and I + L^2
            cfg_mm(cb_ml, cb_ml);
            matmul_tiles(cb_ml, cb_ml, 0, 0, 0);
            cfg_copy(cb_cm);
            copy_tile(cb_cm, m_eye, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 2);
            tile_regs_commit();
            tile_regs_wait();
            pk_cfg(cb_n2);
            pack_tile(0, cb_n2);
            pk_cfg(cb_n3);
            pack_tile(2, cb_n3);
            tile_regs_release();
            cb_push(cb_n2, 1);
            cb_push(cb_n3, 1);
            cb_wait(cb_n1, 1);
            cb_wait(cb_n3, 1);
            cr_stage(cb_n4, 1, [&] {  // (I - L)(I + L^2)
                cfg_mm(cb_n1, cb_n3);
                matmul_tiles(cb_n1, cb_n3, 0, 0, 0);
            });
            cb_pop(cb_n1, 1);
            cb_pop(cb_n3, 1);
            cb_wait(cb_n2, 1);
            if constexpr (long_neumann) {
                cr_stage(cb_n5, 1, [&] {  // I + L^4
                    cfg_mm(cb_n2, cb_n2);
                    matmul_tiles(cb_n2, cb_n2, 0, 0, 0);
                    cfg_copy(cb_cm);
                    copy_tile(cb_cm, m_eye, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                });
                cb_wait(cb_n5, 1);
                cb_wait(cb_n4, 1);
                cr_stage(cb_iv, 1, [&] {  // (I - L)(I + L^2)(I + L^4)
                    cfg_mm(cb_n4, cb_n5);
                    matmul_tiles(cb_n4, cb_n5, 0, 0, 0);
                });
                cb_pop(cb_n4, 1);
                cb_pop(cb_n5, 1);
            }
            cb_pop(cb_n2, 1);
        }
        cb_wait(inv, 1);
        cr_stage_a<512>(cb_u, head_tiles, [&] {
            cfg_mm(inv, cb_r);
            for (uint32_t j = 0; j < head_tiles; ++j) {
                matmul_tiles(inv, cb_r, 0, j, j);
            }
        });
        cb_pop(inv, 1);
    }
#endif
    cb_pop(cb_r, head_tiles);
    cb_pop(cb_ml, 1);
    // the pending records of this round: k, U, g
    cb_wait(cb_u, head_tiles);
    if constexpr (GDN_CHUNK_ABL & 1024) {
        fake_push(cb_rec, rec_tiles);
    } else {
        record_pack(cb_krow, cb_u, cb_gall);
    }
    // o = e^cum QS + QKE U, x 128^-0.5
    cb_wait(cb_qke, 1);
    cb_wait(cb_qs, head_tiles);
    cb_wait(cb_ec, 1);
    cb_reserve(cb_osend, head_tiles);
    if constexpr (GDN_CHUNK_OPT & 8) {
        pack_reconfig_data_format(cb_osend);
    }
    if constexpr (GDN_CHUNK_OPT & 16) {  // two tiles per DST section (j in dst 0 / 2, e^cum QS_j in dst 1 / 3)
        for (uint32_t j = 0; j < (GDN_CHUNK_ABL & 2048 ? 0 : head_tiles); j += 2) {
            tile_regs_acquire();
            cfg_mm(cb_qke, cb_u);
            matmul_tiles(cb_qke, cb_u, 0, j, 0);
            matmul_tiles(cb_qke, cb_u, 0, j + 1, 2);
            cfg_mulc(cb_qs, cb_ec);
            mul_tiles_bcast_cols(cb_qs, cb_ec, j, 0, 1);
            mul_tiles_bcast_cols(cb_qs, cb_ec, j + 1, 0, 3);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, qk_scale_bits);
            mul_unary_tile(2, qk_scale_bits);
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (!(GDN_CHUNK_OPT & 8)) {
                pack_reconfig_data_format(cb_osend);
            }
            pack_tile(0, cb_osend);
            pack_tile(2, cb_osend);
            tile_regs_release();
            if constexpr (o_tile_push) {
                cb_push(cb_osend, 2);
            }
        }
    } else {
        for (uint32_t j = 0; j < (GDN_CHUNK_ABL & 2048 ? 0 : head_tiles); ++j) {
            tile_regs_acquire();
            cfg_mm(cb_qke, cb_u);
            matmul_tiles(cb_qke, cb_u, 0, j, 0);
            cfg_mulc(cb_qs, cb_ec);
            mul_tiles_bcast_cols(cb_qs, cb_ec, j, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, qk_scale_bits);
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (!(GDN_CHUNK_OPT & 8)) {
                pack_reconfig_data_format(cb_osend);
            }
            pack_tile(0, cb_osend);
            tile_regs_release();
            if constexpr (o_tile_push) {
                cb_push(cb_osend, 1);  // the writer merges tile j into cb_om while the next tile is computed
            }
        }
    }
    if constexpr (!o_tile_push) {
        cb_push(cb_osend, head_tiles);
    }
    cb_pop(cb_u, head_tiles);
    cb_pop(cb_qke, 1);
    cb_pop(cb_qs, head_tiles);
    cb_pop(cb_ec, 1);
    cb_pop(cb_cu, 1);
    cb_pop(cb_vc, 2);
    cb_pop(cb_cm, 5);
    if (last) {  // the items of a core share the head's tiles and the gate tiles
        cb_pop(cb_gall, 2);
        cb_pop(cb_krow, head_tiles);
        cb_pop(cb_qrow, head_tiles);
        cb_pop(cb_qkv, head_tiles);
    }
}
#endif

// The items of one core share a head: the head's v, q and k^T tiles (cb_qkv v part, cb_qrow, cb_kcol) are built by the
// first item and kept until the last (`first` / `last`).
// With g = decay: v_read = g (k S); delta_b = ((v - v_read) * mask) * beta; S_new = g S + k^T delta_b (one pass: copy,
// SFPU multiply, matmul-accumulate, pack); o = (q S_new) * 128^-0.5.
ALWI void recurrence(bool first, bool last) {
#if GDN_ROWS_CHUNKED
    chunked_round(last);
    return;
#endif
    if constexpr (abl_rec) {  // perf ablation: the whole recurrence replaced by CB bookkeeping
        state_wait();
        cb_wait(cb_decay, 1);
        cb_wait(cb_beta, 1);
        cb_wait(cb_mask, 1);
        cb_wait(cb_krow, head_tiles);
        cb_wait(cb_qrow, head_tiles);
        cb_wait(cb_qkv, head_tiles);
        cb_reserve(cb_outs, snew_a_tiles);
        cb_push(cb_outs, snew_a_tiles);
        if constexpr (out_split) {
            cb_reserve(cb_outsb, out_split);
            cb_push(cb_outsb, out_split);
        }
        fake_push(cb_osend, head_tiles);
        state_pop();
        cb_pop(cb_decay, 1);
        cb_pop(cb_beta, 1);
        cb_pop(cb_mask, 1);
        if (last) {
            cb_pop(cb_krow, head_tiles);
            cb_pop(cb_qrow, head_tiles);
            cb_pop(cb_qkv, head_tiles);
        }
        return;
    }
    state_wait();
    if constexpr (!pr) {  // G-A0b: every repetition has its own decay / beta / mask tile
        cb_wait(cb_decay, 1);
        cb_wait(cb_beta, 1);
        cb_wait(cb_mask, 1);
    }
    cb_wait(cb_krow, head_tiles);
    cb_wait(cb_qrow, head_tiles);
    cb_wait(cb_qkv, head_tiles);  // v

#if GDN_ROWS_STUB > 1
    if constexpr (replay_n) {
        for (uint32_t p = 0; p < replay_n; ++p) {
            replay_pass();
        }
    }
    for (uint32_t rep = 0; rep < rows_stub; ++rep) {
        const bool fin = rep + 1 == rows_stub;  // the repetition whose state and o row go out
        if constexpr (pr) {
            cb_wait(cb_decay, 1);
            cb_wait(cb_beta, 1);
            cb_wait(cb_mask, 1);
        }
#else
    {
        constexpr bool fin = true;
#endif
        // the matmul view of the state tiles the reader pushed (same bytes)
        cb_reserve(cb_smm, state_a_tiles);
        cb_push(cb_smm, state_a_tiles);
        cb_wait(cb_smm, state_a_tiles);
        if constexpr (split_tiles) {
            cb_reserve(cb_smmb, split_tiles);
            cb_push(cb_smmb, split_tiles);
            cb_wait(cb_smmb, split_tiles);
        }

        cfg_mm(cb_krow, cb_smm);
        pack_reconfig_data_format(cb_vread);
        tile_regs_acquire();
        mm_vread();
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve(cb_vread, head_tiles);
        pack_n(cb_vread, head_tiles);
        cb_push(cb_vread, head_tiles);
        tile_regs_release();
        cb_pop(cb_smm, state_a_tiles);
        if constexpr (split_tiles) {
            cb_pop(cb_smmb, split_tiles);
        }

        cb_wait(cb_vread, head_tiles);
        pack_reconfig_data_format(cb_deltab);
        cb_reserve(cb_deltab, head_tiles);
        for (uint32_t j = 0; j < head_tiles; ++j) {
            tile_regs_acquire();
            cfg_copy(cb_vread);
            copy_tile(cb_vread, j, 1);
            copy_tile(cb_decay, 0, 2);
            mulb_init();
            mulb(1, 2, 1);
            cfg_copy(cb_qkv);
            copy_tile(cb_qkv, j, 0);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            cfg_copy(cb_mask);
            copy_tile(cb_mask, 0, 1);
            mulb_init();
            mulb(0, 1, 0);
            cfg_copy(cb_beta);
            copy_tile(cb_beta, 0, 1);
            mulb(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_deltab);
            tile_regs_release();
        }
        cb_push(cb_deltab, head_tiles);
        cb_pop(cb_vread, head_tiles);
        if constexpr (rec_on) {
            record_pack();
        }
        if (last && fin) {
            cb_pop(cb_qkv, head_tiles);
        }

        if (first || stub) {  // the stub rebuilds k^T every repetition: a real row has its own k
            reconfig_data_format_srca(cb_krow);
            transpose_init(cb_krow);
            pack_reconfig_data_format(cb_kcol);
            cb_reserve(cb_kcol, head_tiles);
            for (uint32_t i = 0; i < head_tiles; ++i) {
                tile_regs_acquire();
                transpose_tile(cb_krow, i, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_kcol);
                tile_regs_release();
            }
            cb_push(cb_kcol, head_tiles);
        }
        if (last && fin) {
            cb_pop(cb_krow, head_tiles);
        }

        cb_wait(cb_kcol, head_tiles);
        cb_wait(cb_deltab, head_tiles);
        outs_reserve();
        pack_reconfig_data_format(cb_snew);
        // 3 state tiles per DST section (slot 3 holds the decay): tile t = (i, j) = (t / 4, t % 4)
        for (uint32_t t0 = 0; t0 < (abl_p3 ? 3 : head_state_tiles); t0 += 3) {
            const uint32_t n = head_state_tiles - t0 < 3 ? head_state_tiles - t0 : 3;
            tile_regs_acquire();
            cfg_copy(state_cb(t0));
            for (uint32_t s = 0; s < n; ++s) {
                copy_tile(state_cb(t0 + s), state_idx(t0 + s), s);  // both state CBs have the same format
            }
            copy_tile(cb_decay, 0, 3);
            mulb_init();
            for (uint32_t s = 0; s < n; ++s) {
                mulb(s, 3, s);
            }
            cfg_mm(cb_kcol, cb_deltab);
            for (uint32_t s = 0; s < n; ++s) {
                matmul_tiles(cb_kcol, cb_deltab, (t0 + s) / head_tiles, (t0 + s) % head_tiles, s);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t s = 0; s < n; ++s) {
                pack_tile(s, snew_cb(t0 + s));
            }
            tile_regs_release();
        }
        snew_push();
        if (last || stub) {
            cb_pop(cb_kcol, head_tiles);
        }
        cb_pop(cb_deltab, head_tiles);
        if (fin) {  // the stub repetitions before the last keep the state and the scalars
            state_pop();
        }
        if (fin || pr) {  // (G-A0b: the scalars of every repetition are its own)
            cb_pop(cb_decay, 1);
            cb_pop(cb_beta, 1);
            cb_pop(cb_mask, 1);
        }

        snew_wait();
        cfg_mm(cb_qrow, cb_snew);
        pack_reconfig_data_format(cb_osend);
        tile_regs_acquire();
        mm_readout();
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < head_tiles; ++j) {
            mul_unary_tile(j, qk_scale_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        constexpr uint32_t unused_o = cb_outg;  // stub: a dropped repetition's o row goes to the gated-norm output CB
                                                // (idle until the tail) and is popped at once
        const uint32_t o_cb = (fin || pr) ? cb_osend : unused_o;
        cb_reserve(o_cb, head_tiles);
        pack_n(o_cb, head_tiles);
        cb_push(o_cb, head_tiles);
        tile_regs_release();
        if (fin || snap_on) {
            snew_to_outs();
        } else {
            snew_drop();
            if constexpr (!pr) {  // (G-A0b: the writer pops every repetition's o row)
                cb_wait(o_cb, head_tiles);
                cb_pop(o_cb, head_tiles);
            }
        }
        if (last && fin) {
            cb_pop(cb_qrow, head_tiles);
        }
    }  // the stub's repetitions (a plain block when GDN_ROWS_STUB is 1)
}

// L-C (GDN_EARLY_SIG = N > 0): the sigmoid of the first N z tiles is computed at kernel start (the reader pushes z
// before the conv groups), while the conv inputs are still in flight, into cb_sige (fp32, N pages, read exact like
// cb_sig); the tail computes only the other head_tiles - N.  The op sequence per tile is the tail's own (copy_tile,
// sigmoid_tile, pack to fp32), so the values are bit-identical.
#ifndef GDN_EARLY_SIG
#define GDN_EARLY_SIG 0
#endif
constexpr uint32_t early_sig = GDN_EARLY_SIG, cb_sige = 34;
static_assert(early_sig <= head_tiles, "GDN_EARLY_SIG counts z tiles");
ALWI void early_sigmoid() {
    cb_wait(cb_z, head_tiles);  // not popped: the tail still reads the other tiles
    cfg_copy(cb_z);
    sigmoid_tile_init<false>();
    pack_reconfig_data_format(cb_sige);
    cb_reserve(cb_sige, early_sig);
    tile_regs_acquire();
    copy_n(cb_z, 0, early_sig);
    for (uint32_t j = 0; j < early_sig; ++j) {
        sigmoid_tile<VectorMode::RC, false>(j);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_sige, early_sig);
    tile_regs_release();
    cb_push(cb_sige, early_sig);
}

// gated = bf16(bf16(w * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z)).
ALWI void gated_norm() {
    cb_wait(cb_obf, head_tiles);
    cb_wait(cb_w, head_tiles);
    cb_wait(cb_z, head_tiles);

    cfg_mul(cb_obf, cb_obf);
    pack_reconfig_data_format(cb_sqo);
    cb_reserve(cb_sqo, head_tiles);
    tile_regs_acquire();
    mul_n(cb_obf, cb_obf, 0, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_sqo, head_tiles);
    tile_regs_release();
    cb_push(cb_sqo, head_tiles);

    cb_wait(cb_sqo, head_tiles);
    reconfig_data_format(cb_scaler, cb_sqo);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sqo, cb_scaler, cb_rs);
    pack_reconfig_data_format(cb_rs);
    binop_with_scalar_tile_init();
    sqrt_tile_init();
    qwen38_recip_tile_init();
    tile_regs_acquire();
    reduce_n(cb_sqo, cb_scaler, 1, head_tiles);
    add_unary_tile(0, eps_bits);
    sqrt_tile(0);
    qwen38_recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve(cb_rs, 1);
    pack_tile(0, cb_rs);
    cb_push(cb_rs, 1);
    tile_regs_release();
    reduce_uninit();
    cb_pop(cb_sqo, head_tiles);

    cb_wait(cb_rs, 1);
    cfg_mulc(cb_obf, cb_rs);
    pack_reconfig_data_format(cb_nrm);
    cb_reserve(cb_nrm, head_tiles);
    tile_regs_acquire();
    mulc_n(cb_obf, cb_rs, 0, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_nrm, head_tiles);
    tile_regs_release();
    cb_push(cb_nrm, head_tiles);
    cb_pop(cb_rs, 1);
    cb_pop(cb_obf, head_tiles);

    cb_wait(cb_nrm, head_tiles);
    cfg_mulr(cb_nrm, cb_w);
    pack_reconfig_data_format(cb_nrmw);
    cb_reserve(cb_nrmw, head_tiles);
    tile_regs_acquire();
    mulr_n(cb_nrm, cb_w, head_tiles);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_nrmw, head_tiles);
    tile_regs_release();
    cb_push(cb_nrmw, head_tiles);
    cb_pop(cb_nrm, head_tiles);

    constexpr uint32_t late_sig = head_tiles - early_sig;  // z tiles early_sig.. are still turned into sigmoid(z) here
    if constexpr (late_sig) {
        cfg_copy(cb_z);
        sigmoid_tile_init<false>();
        pack_reconfig_data_format(cb_sig);
        cb_reserve(cb_sig, late_sig);
        tile_regs_acquire();
        copy_n(cb_z, early_sig, late_sig);
        for (uint32_t j = 0; j < late_sig; ++j) {
            sigmoid_tile<VectorMode::RC, false>(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_n(cb_sig, late_sig);
        tile_regs_release();
        cb_push(cb_sig, late_sig);
    }
    cb_pop(cb_z, head_tiles);

    cb_wait(cb_nrmw, head_tiles);
    if constexpr (late_sig) {
        cb_wait(cb_sig, late_sig);
    }
    if constexpr (early_sig) {
        cb_wait(cb_sige, early_sig);
    }
    pack_reconfig_data_format(cb_outg);
    cb_reserve(cb_outg, head_tiles);
    mulb_init();
    for (uint32_t j = 0; j < head_tiles; ++j) {
        tile_regs_acquire();
        cfg_copy(cb_nrmw);
        copy_tile(cb_nrmw, j, 0);
        const uint32_t sig_cb = j < early_sig ? cb_sige : cb_sig;  // both fp32, read exact
        cfg_copy(sig_cb);
        copy_tile(sig_cb, j < early_sig ? j : j - early_sig, 1);
        mulb(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_outg);
        tile_regs_release();
    }
    cb_push(cb_outg, head_tiles);
    cb_pop(cb_nrmw, head_tiles);
    if constexpr (late_sig) {
        cb_pop(cb_sig, late_sig);
    }
    if constexpr (early_sig) {
        cb_pop(cb_sige, early_sig);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    if constexpr (GDN_SILU_ROWS) {
        set_lane_rows(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2));
    }
    compute_kernel_hw_startup(cb_s, cb_t, cb_convsum);
    GDN_STAMP(1);
    if constexpr (early_sig) {
        early_sigmoid();
    }

    for (uint32_t item = 0; item < items; ++item) {
        const bool first = item == 0, last = item + 1 == items;
        if (first) {
            {
                cb_wait(cb_p, 1);  // the first tile's group; the conv waits for the rest tile by tile
                cb_wait(cb_s, 3);
                cb_wait(cb_t, 4);
            }
            // GDN_L2_EARLY: the conv of the q/k tiles, then their l2 norms while the reader is still fetching the v
            // tiles' inputs, then the conv of the v tiles (the reader pushes the reduce scalers before the conv groups)
            constexpr uint32_t first_part = GDN_L2_EARLY ? 2 * head_tiles : qkv_tiles;
            const auto conv = [&](uint32_t t_begin, uint32_t t_end) {
                if constexpr (abl_conv) {
                    fake_push(cb_qkv, t_end - t_begin);
                } else if constexpr (GDN_CONV_BATCH) {
                    conv_silu_batched(t_begin, t_end);
                } else {
                    conv_silu(t_begin, t_end);
                }
            };
            const auto l2 = [&]() {
                cb_wait(cb_scaler, 2);  // reader-built: tile 0 = 1.0 (sums), tile 1 = 1/128 (means)
                cb_wait(cb_qkv, 2 * head_tiles);
                if constexpr (abl_l2) {
                    fake_push(cb_qrow, head_tiles);
                    fake_push(cb_krow, head_tiles);
                } else {
                    l2_norm(0, cb_qrow);
                    l2_norm(head_tiles, cb_krow);
                }
                cb_pop(cb_qkv, 2 * head_tiles);
                GDN_STAMP(4);
            };
            conv(0, first_part);
            if constexpr (GDN_L2_EARLY) {
                l2();
                conv(first_part, qkv_tiles);
            }
            cb_pop(cb_p, qkv_tiles);
            cb_pop(cb_s, 3 * qkv_tiles);
            cb_pop(cb_t, tap_pages);
            GDN_STAMP(3);
            if constexpr (!GDN_L2_EARLY) {
                l2();
            }
            if constexpr (abl_gates) {
                cb_wait(cb_ab, 2);
                cb_wait(cb_dtna, 2);
                fake_push(cb_gall, 2);
                cb_pop(cb_ab, 2);
                cb_pop(cb_dtna, 2);
            } else {
                gates_all();
            }
            GDN_STAMP(5);
        }

        {
            recurrence(first, last);
        }
        GDN_STAMP(10 + item);
        if (last) {  // the o rows of all the core's lanes were merged into cb_om by the writer
            if constexpr (abl_gnorm) {
                cb_wait(cb_obf, head_tiles);
                cb_wait(cb_z, head_tiles);
                fake_push(cb_outg, head_tiles);
                cb_pop(cb_obf, head_tiles);
                cb_pop(cb_z, head_tiles);
            } else {
                gated_norm();
            }
            GDN_STAMP(20);
        }
    }
    GDN_DUMP("C");
}
