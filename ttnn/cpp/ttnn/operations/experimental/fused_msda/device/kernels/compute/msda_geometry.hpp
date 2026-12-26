// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sampling geometry for fused multi-scale deformable attention, on the SFPU
// (and, with the tiled geometry, FPU matmuls).
//
// Why the geometry runs here
// --------------------------
// It is per-point float work over 32 query rows: vector work. The dataflow RISC
// has no FPU, so evaluating it there costs ~140 cycles per operation in
// soft-float emulation. The SFPU evaluates the same expression across the tile.
//
// What one point computes
// -----------------------
// Per sampling point (one (level, point) pair) and a block of up to 32 queries:
//
//   px   = primary * primary_scale + secondary * secondary_scale + bias
//   x0   = floor(px)
//   dx   = px - x0
//   w_c  = corner(dx, dy) * attn                        for the four corners
//   w_c  = 0 where corner c is out of bounds            (the gathers skip it)
//
// `primary` is the normalized x (V1) or the reference point's x (V2);
// `secondary` is the raw sampling offset and exists only for V2. The
// (align_corners, locations_in_grid_space, from_offsets) variants are folded
// into the three per-level constants on the host, so this kernel is branch-free
// on them — see fused_msda_program_factory.cpp::axis_constants.
//
// Queries occupy tile rows and only column 0 carries a scalar, which is what
// `mul_tiles_bcast<COL>` consumes in the reduction. Column 0 lives in faces 0
// and 2, so the whole solve runs on those two faces only (VectorMode::C), and
// column 16 — the same SFPU lane, one face to the right — carries the second
// operand of each pair:
//
//   DST slot  in (col 0 | col 16)     out (col 0 | col 16)
//   0         primary x | secondary x  w_NW | corner word
//   1         primary y | secondary y  w_NE | y0
//   2         attn      | -            w_SW | -
//   3         -         | -            w_SE | -
//
// One copy per operand tile, one acquire window, five packs. The fractions never
// leave DST.
//
// The gathers get the corner word (msda_corner_word.hpp): the bounds tests and
// the NW corner's index within its level, built here from the floored corner and
// the level's extent. Each gather only adds the per-corner step and the level's
// base.
//
// fp32_dest_acc_en is required, not an optimization. px reaches the feature
// map's extent, and bf16's ulp at 200 is 1.0 — in a 16-bit destination
// floor(px) on the larger levels rounds to the wrong integer and the fraction
// it feeds collapses, degrading bilinear sampling to nearest-neighbour.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
// rounding_op_tile_init, and on the math thread ckernel::sfpu::_floor_body_ and
// _llk_math_eltwise_unary_sfpu_params_.
#include "api/compute/eltwise_unary/rounding.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/dataflow_buffer.h"

#include "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/msda_corner_word.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/fused_msda/device/kernels/msda_tiled_geometry.hpp"

namespace fused_msda_geometry {

// DST slots of the table above, named for what they hold on the way in and on
// the way out. Four is the entire budget a 32-bit destination allows under
// DstSync::Half (`dest_size = is_fp32_dest_acc_en ? 4 : 8` in
// api/compute/tilize.h).
constexpr uint32_t DST_X = 0;  // in: primary | secondary x; out: w_NW | corner word
constexpr uint32_t DST_Y = 1;  // in: primary | secondary y; out: w_NE | y0
constexpr uint32_t DST_ATTN = 2;
constexpr uint32_t DST_NW = DST_X;
constexpr uint32_t DST_NE = DST_Y;
constexpr uint32_t DST_SW = DST_ATTN;
constexpr uint32_t DST_SE = 3;
constexpr uint32_t DST_FP32_CAPACITY = 4;
static_assert(DST_SE < DST_FP32_CAPACITY, "geometry uses a DST slot a 32-bit destination does not have");

// The host-folded normalized -> pixel mapping for one axis of one level:
//   px = primary * primary_scale + secondary * secondary_scale + bias
// and the axis' extent (W or H), which bounds the floored corner.
// `secondary_scale` is unused when the op runs without sampling offsets. All
// four are fp32 bit patterns; must stay in step with `AxisConstants` in
// fused_msda_program_factory.cpp, which builds them.
struct AxisConstants {
    uint32_t primary_scale;
    uint32_t secondary_scale;
    uint32_t bias;
    uint32_t extent;
};

namespace sfpu {
// SFPU addressing in dst_reg units: one face is 8 rows of 32 lanes, one tile 32.
// Column 16 of a row is the same lane as column 0, one face to the right.
constexpr uint32_t FACE = 8;
constexpr uint32_t TILE = 32;
}  // namespace sfpu

// SFPI bodies, compiled for the math thread only and run through
// _llk_math_eltwise_unary_sfpu_params_ with VectorMode::C, which calls them once
// for face 0 and once for face 2 of the tile at DST slot 0. Each names the slots
// it touches itself.
#ifdef TRISC_MATH
namespace sfpu {

inline sfpi::vFloat as_vfloat(uint32_t bits) { return sfpi::vFloat(__builtin_bit_cast(float, bits)); }

// px over one face of `slot`, written over the primary operand.
template <bool FROM_OFFSETS, uint32_t SLOT>
inline void pixel(uint32_t primary_scale, uint32_t secondary_scale, uint32_t bias) {
    const sfpi::vFloat primary_k = as_vfloat(primary_scale);
    const sfpi::vFloat bias_k = as_vfloat(bias);
    [[maybe_unused]] const sfpi::vFloat secondary_k = as_vfloat(secondary_scale);
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        sfpi::vFloat px = sfpi::vFloat(sfpi::dst_reg[SLOT * TILE]) * primary_k + bias_k;
        if constexpr (FROM_OFFSETS) {
            px = sfpi::vFloat(sfpi::dst_reg[SLOT * TILE + FACE]) * secondary_k + px;
        }
        sfpi::dst_reg[SLOT * TILE] = px;
        sfpi::dst_reg++;
    }
}

// floor of the face at dst_reg offset SRC into the face at DST. One
// _floor_body_ per iteration and nothing else live: it clobbers LREG0-3 behind
// the compiler's back, which is safe only in the shape _calculate_floor_ uses
// it.
template <uint32_t SRC, uint32_t DST>
inline void floor_to() {
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        sfpi::dst_reg[DST] = ckernel::sfpu::_floor_body_(sfpi::dst_reg[SRC]);
        sfpi::dst_reg++;
    }
}

// The four attn-weighted bilinear coefficients, NW NE SW SE, into the left
// faces of slots 0..3. The template arguments are the dst_reg offsets of px,
// floor(px), py, floor(py) and attn; every input is read before the first
// output is written, so outputs may overwrite inputs. CLEAR_ATTN_RIGHT zeroes
// the right face of attn's slot, which the caller then packs as part of a tile.
template <uint32_t PX, uint32_t X0, uint32_t PY, uint32_t Y0, uint32_t ATTN, bool CLEAR_ATTN_RIGHT = false>
inline void corner_weights() {
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        const sfpi::vFloat dx = sfpi::vFloat(sfpi::dst_reg[PX]) - sfpi::dst_reg[X0];
        const sfpi::vFloat dy = sfpi::vFloat(sfpi::dst_reg[PY]) - sfpi::dst_reg[Y0];
        const sfpi::vFloat a = sfpi::dst_reg[ATTN];
        const sfpi::vFloat a_dy = a * dy;      // attn * dy
        const sfpi::vFloat a_1mdy = a - a_dy;  // attn * (1 - dy)
        const sfpi::vFloat ne = dx * a_1mdy;
        const sfpi::vFloat se = dx * a_dy;
        sfpi::dst_reg[DST_NW * TILE] = a_1mdy - ne;  // (1 - dx)(1 - dy) attn
        sfpi::dst_reg[DST_NE * TILE] = ne;           // dx (1 - dy) attn
        sfpi::dst_reg[DST_SW * TILE] = a_dy - se;    // (1 - dx) dy attn
        sfpi::dst_reg[DST_SE * TILE] = se;           // dx dy attn
        if constexpr (CLEAR_ATTN_RIGHT) {
            sfpi::dst_reg[(ATTN / TILE) * TILE + FACE] = 0.0f;
        }
        sfpi::dst_reg++;
    }
}

// The corner word (msda_corner_word.hpp) of floored corner (x, y) on a w x h
// level.
inline sfpi::vFloat corner_word(sfpi::vFloat x, sfpi::vFloat y, sfpi::vFloat w, sfpi::vFloat h) {
    namespace cw = fused_msda_corner_word;
    // SFPSWAP orders float32 by its sign-magnitude bits, so the clamps are
    // total: NaN and infinity land on an end of the range. The bounds tests
    // then compare finite integers. The SFPU compares against a constant by
    // subtracting it and testing the sign bit, which -0 has set; the tests run
    // on x + 2 and y + 2, whose differences are never -0.
    x = sfpi::max(sfpi::min(x, w), -2.0f);
    y = sfpi::max(sfpi::min(y, h), -2.0f);
    sfpi::vFloat word = (sfpi::max(y, -1.0f) + 1.0f) * w + (sfpi::max(x, -1.0f) + (1.0f + cw::BIAS));
    const sfpi::vFloat xs = x + 2.0f;
    const sfpi::vFloat ys = y + 2.0f;
    constexpr float UNIT = static_cast<float>(1u << cw::INDEX_BITS);
    v_if(xs >= 2.0f && xs < w + 2.0f) { word += UNIT * cw::FLAG_X0; }
    v_endif;
    v_if(xs >= 1.0f && xs < w + 1.0f) { word += UNIT * cw::FLAG_X1; }
    v_endif;
    v_if(ys >= 2.0f && ys < h + 2.0f) { word += UNIT * cw::FLAG_Y0; }
    v_endif;
    v_if(ys >= 1.0f && ys < h + 1.0f) { word += UNIT * cw::FLAG_Y1; }
    v_endif;
    return word;
}

// The corner word of the floored corner at X0 / Y0 into OUT, for one level.
template <uint32_t X0, uint32_t Y0, uint32_t OUT>
inline void corner_word_level(uint32_t width, uint32_t height) {
    const sfpi::vFloat w = as_vfloat(width);
    const sfpi::vFloat h = as_vfloat(height);
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        sfpi::dst_reg[OUT] = corner_word(sfpi::dst_reg[X0], sfpi::dst_reg[Y0], w, h);
        sfpi::dst_reg++;
    }
}

// As above, with each lane's extent read from DST at W / H.
template <uint32_t X0, uint32_t Y0, uint32_t W, uint32_t H, uint32_t OUT>
inline void corner_word_lanes() {
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        sfpi::dst_reg[OUT] = corner_word(sfpi::dst_reg[X0], sfpi::dst_reg[Y0], sfpi::dst_reg[W], sfpi::dst_reg[H]);
        sfpi::dst_reg++;
    }
}

// Zeroes the weight of every corner the corner word at WORD marks out of
// bounds. The gathers skip those corners and leave their input slots stale, so
// this zero is what keeps them out of the sum.
template <uint32_t WORD>
inline void mask_corner_weights() {
    namespace cw = fused_msda_corner_word;
    // Below 2^24 the word's bits are 0x4B000000 plus the integer, and the
    // exponent bits shifted down leave the low four bits to the flags.
    constexpr int32_t NW = cw::FLAG_X0 | cw::FLAG_Y0;
    constexpr int32_t NE = cw::FLAG_X1 | cw::FLAG_Y0;
    constexpr int32_t SW = cw::FLAG_X0 | cw::FLAG_Y1;
    constexpr int32_t SE = cw::FLAG_X1 | cw::FLAG_Y1;
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        const sfpi::vInt bits = sfpi::dst_reg[WORD].mode<sfpi::DataLayout::I32>();
        // A logical shift: Wormhole has no arithmetic one, and the word is positive.
        const sfpi::vInt flags = sfpi::vInt(sfpi::vUInt(bits) >> cw::INDEX_BITS) & 0xF;
        v_if((flags & NW) != NW) { sfpi::dst_reg[DST_NW * TILE] = 0.0f; }
        v_endif;
        v_if((flags & NE) != NE) { sfpi::dst_reg[DST_NE * TILE] = 0.0f; }
        v_endif;
        v_if((flags & SW) != SW) { sfpi::dst_reg[DST_SW * TILE] = 0.0f; }
        v_endif;
        v_if((flags & SE) != SE) { sfpi::dst_reg[DST_SE * TILE] = 0.0f; }
        v_endif;
        sfpi::dst_reg++;
    }
}

// Splits the float32 at slot 0 into hi, mid and lo, into slots 0, 1 and 2,
// each exact in bf16 and, for a finite x, summing to it exactly: each part
// keeps the next 8 significant bits, and each subtraction only clears leading
// bits, so it does not round. An infinite x comes out NaN, which the corner
// word clamps out of bounds all the same. Over the whole tile (VectorMode::RC).
inline void split_bf16_parts() {
    const sfpi::vInt top16(0xFFFF0000u);
#pragma GCC unroll 0
    for (uint32_t d = 0; d < FACE; ++d) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & top16);
        const sfpi::vFloat rest = x - hi;
        const sfpi::vFloat mid = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(rest) & top16);
        sfpi::dst_reg[0] = hi;
        sfpi::dst_reg[TILE] = mid;
        sfpi::dst_reg[2 * TILE] = rest - mid;
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
#endif

// Points the unpacker and datacopy at `new_cb`. For float32 geom_x/geom_y, and
// the tiled geometry's float32 reference tile, the program factory sets
// UnpackToDestFp32, so that copy bypasses SrcA and lands in
// DST with all 23 mantissa bits. `srca_cb` tracks what SrcA was last
// configured for so the reconfiguration is skipped when nothing changed; it must
// be seeded with whatever `compute_kernel_hw_startup` left SrcA on.
inline void copy_from(uint32_t new_cb, uint32_t& srca_cb) {
    reconfig_data_format_srca(srca_cb, new_cb);
    copy_init(new_cb);
    srca_cb = new_cb;
}

// Geometry for one sampling point: the corner word for the gathers, then the
// four corner scalars in the order NW, NE, SW, SE.
//
// That order is a contract with both gathers: the four scalar tiles pushed here
// are consumed against the corner slots of fused_msda_gather::gather_rows
// (row-major block [NW | NE | SW | SE]) and against the input-tile groups of
// the tile-scatter path (`dy = c >> 1; dx = c & 1` in
// fused_msda_reader_common.hpp). The orders must agree element for element or
// every sample is silently wrong.
//
// The corner tile is float32 and every other pack target bf16, so the packer is
// reconfigured around the corner pack and left on the scalar CB's format.
//
// Inlined, with the DFBs one by one rather than as a struct of references, so
// the compiler folds their ids. Mind the order: a transposition (geom_x for
// geom_y) compiles cleanly and PCC survives it on symmetric shapes.
template <bool FROM_OFFSETS>
ALWI void point(
    DataflowBufferAnyPattern& geom_x,      // reader -> compute, primary x | secondary x
    DataflowBufferAnyPattern& geom_y,      // reader -> compute, primary y | secondary y
    DataflowBufferAnyPattern& attn,        // reader -> compute
    DataflowBufferAnyPattern& corner_out,  // compute -> reader, float32, the corner word in column 16
    DataflowBufferAnyPattern& scalar_out,  // compute -> compute, consumed by the reduction
    const AxisConstants& kx,
    const AxisConstants& ky,
    uint32_t& srca_cb) {
    geom_x.wait_front(1);
    geom_y.wait_front(1);
    attn.wait_front(1);
    corner_out.reserve_back(1);
    scalar_out.reserve_back(4);

    tile_regs_acquire();

    // Every copy_tile first, then the maths. Interleaving an SFPU op between two
    // copies reconfigures the unpacker mid-window.
    copy_from(geom_x.get_id(), srca_cb);
    copy_tile(geom_x.get_id(), 0, DST_X);
    copy_from(geom_y.get_id(), srca_cb);
    copy_tile(geom_y.get_id(), 0, DST_Y);
    copy_from(attn.get_id(), srca_cb);
    copy_tile(attn.get_id(), 0, DST_ATTN);

    rounding_op_tile_init();
    // Every pass names its slots itself, so all of them start at slot 0.
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        sfpu::pixel<FROM_OFFSETS, DST_X>, 0, VectorMode::C, kx.primary_scale, kx.secondary_scale, kx.bias)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        sfpu::pixel<FROM_OFFSETS, DST_Y>, 0, VectorMode::C, ky.primary_scale, ky.secondary_scale, ky.bias)));
    constexpr uint32_t X = DST_X * sfpu::TILE;
    constexpr uint32_t Y = DST_Y * sfpu::TILE;
    constexpr uint32_t F = sfpu::FACE;
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::floor_to<X, X + F>, 0, VectorMode::C)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::floor_to<Y, Y + F>, 0, VectorMode::C)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        sfpu::corner_weights<X, X + F, Y, Y + F, DST_ATTN * sfpu::TILE>, 0, VectorMode::C)));
    // After the weights: the word overwrites the x0 they read.
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        sfpu::corner_word_level<X + F, Y + F, X + F>, 0, VectorMode::C, kx.extent, ky.extent)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::mask_corner_weights<X + F>, 0, VectorMode::C)));

    tile_regs_commit();
    tile_regs_wait();
    // The corner goes before the scalars: the reader waits on it, the
    // reduction does not need the scalars until after the gather.
    pack_reconfig_data_format(scalar_out.get_id(), corner_out.get_id());
    pack_tile<true>(DST_X, corner_out.get_id(), 0);
    corner_out.push_back(1);
    pack_reconfig_data_format(corner_out.get_id(), scalar_out.get_id());
    pack_tile<true>(DST_NW, scalar_out.get_id(), 0);
    pack_tile<true>(DST_NE, scalar_out.get_id(), 1);
    pack_tile<true>(DST_SW, scalar_out.get_id(), 2);
    pack_tile<true>(DST_SE, scalar_out.get_id(), 3);
    tile_regs_release();
    scalar_out.push_back(4);

    geom_x.pop_front(1);
    geom_y.pop_front(1);
    attn.pop_front(1);
}

// ---------------------------------------------------------------------------
// Tiled geometry (msda_tiled_geometry.hpp): one window per group of a block,
// j the lane of point J = 16 g + j of group g.
//
//   DST slot  in (cols 0..15 | 16..31)   out (cols 0..15 | 16..31)
//   0         px_j | py_j                 w_NW_j | py_j
//   1         attn_J, J < 16 | J >= 16    w_NE_j | 0
//   2         y0_j | x0_j (floored)       w_SW_j | x0_j
//   3         H_j | W_j                   w_SE_j | corner word_j
//
// Slots 0 and 3 come out of matmuls that accumulate in the fp32 destination,
// so px | py never pass through a 19-bit source register. Slot 1 is the whole
// attn tile: group 0 reads its weights from the left face, group 1 from the
// right one. It is only copied, never multiplied, so a column no point uses may
// hold any bit pattern. Slots 2 and 3 put y on the left: the weights overwrite
// the left faces, and the corner word must survive in the right face. Slot 3
// goes to the reader as the group's corner tile, and all four to the weights
// CB, from which `extract` moves one point's column at a time to column 0.
// E_j's zeros cancel every other column of a weight tile; Blackhole's FPU
// multiplies inf and NaN by zero to zero.
// ---------------------------------------------------------------------------
struct BlockPipes {
    DataflowBufferAnyPattern& rm;        // reader -> compute, row-major [offsets | attn] rows
    DataflowBufferAnyPattern& operands;  // compute scratch, the row-major page tilized
    DataflowBufferAnyPattern& ref;       // reader -> compute, the reference tile
    // The bf16 tiles the matmuls read: ref itself, or its split when float32.
    DataflowBufferAnyPattern& ref_parts;
    DataflowBufferAnyPattern& consts;   // reader -> compute once, never popped
    DataflowBufferAnyPattern& weights;  // compute -> compute, w_NW w_NE w_SW w_SE per group
    DataflowBufferAnyPattern& corner;  // compute -> reader, float32, corner word_j in column 16 + j, per group
};

// Slot names for the table above. The outputs land where `corner_weights`
// writes them, so they alias DST_NW..DST_SE.
constexpr uint32_t BLK_PXPY = DST_NW;    // out: w_NW | py
constexpr uint32_t BLK_ATTN = DST_NE;    // out: w_NE | 0
constexpr uint32_t BLK_FLOOR = DST_SW;   // out: w_SW | x0
constexpr uint32_t BLK_EXTENT = DST_SE;  // out: w_SE | corner word

// The SFPU half of one group's solve, on the slots the matmuls and the attn
// copy filled. ATTN_FACE is the face of the attn tile holding the group's
// weights; a template argument, because SFPI dst_reg offsets are immediates.
template <uint32_t ATTN_FACE>
inline void solve_group() {
    constexpr uint32_t T = sfpu::TILE;
    constexpr uint32_t F = sfpu::FACE;
    constexpr uint32_t PX = BLK_PXPY * T;
    constexpr uint32_t PY = BLK_PXPY * T + F;
    constexpr uint32_t X0 = BLK_FLOOR * T + F;
    constexpr uint32_t Y0 = BLK_FLOOR * T;
    constexpr uint32_t W = BLK_EXTENT * T + F;
    constexpr uint32_t H = BLK_EXTENT * T;
    constexpr uint32_t ATTN = BLK_ATTN * T + ATTN_FACE * F;
    rounding_op_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::floor_to<PX, X0>, 0, VectorMode::C)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::floor_to<PY, Y0>, 0, VectorMode::C)));
    // Before the weights, which overwrite H.
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::corner_word_lanes<X0, Y0, W, H, W>, 0, VectorMode::C)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::corner_weights<PX, X0, PY, Y0, ATTN, true>, 0, VectorMode::C)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::mask_corner_weights<W>, 0, VectorMode::C)));
}

template <uint32_t POINTS, bool REF_FP32>
inline void block(const BlockPipes& cb, uint32_t& srca_cb) {
    namespace tg = fused_msda_tiled_geometry;
    constexpr uint32_t GROUPS = tg::groups(POINTS);
    constexpr uint32_t RM_TILES = tg::rm_tiles(POINTS);
    constexpr uint32_t REF_PARTS = REF_FP32 ? tg::FP32_REF_PARTS : 1;
    static_assert(GROUPS <= tg::MAX_GROUPS);
    auto& rm = cb.rm;
    auto& operands = cb.operands;
    auto& ref = cb.ref;
    auto& ref_parts = cb.ref_parts;
    auto& weights = cb.weights;
    auto& corner_out = cb.corner;
    const uint32_t consts = cb.consts.get_id();

    rm.wait_front(RM_TILES);
    operands.reserve_back(RM_TILES);
    tilize_init(rm.get_id(), RM_TILES, operands.get_id());
    tilize_block(rm.get_id(), RM_TILES, operands.get_id());
    tilize_uninit(rm.get_id(), operands.get_id());
    operands.push_back(RM_TILES);
    rm.pop_front(RM_TILES);

    if constexpr (REF_FP32) {
        // The FPU's source registers hold 19 bits, too few for a float32
        // point, so the matmuls read it as bf16 parts instead.
        ref.wait_front(1);
        ref_parts.reserve_back(REF_PARTS);
        copy_from(ref.get_id(), srca_cb);
        tile_regs_acquire();
        copy_tile(ref.get_id(), 0, 0);
        rounding_op_tile_init();  // the generic SFPU init; the split rounds nothing
        MATH((_llk_math_eltwise_unary_sfpu_params_(sfpu::split_bf16_parts, 0, VectorMode::RC)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t p = 0; p < REF_PARTS; ++p) {
            pack_tile<true>(p, ref_parts.get_id(), p);
        }
        tile_regs_release();
        ref_parts.push_back(REF_PARTS);
        ref.pop_front(1);
        // copy_from left SrcA on the float32 tile; the matmuls unpack the
        // bf16 constants there.
        reconfig_data_format_srca(ref.get_id(), consts);
        srca_cb = consts;
    }

    operands.wait_front(RM_TILES);
    ref_parts.wait_front(REF_PARTS);

    for (uint32_t g = 0; g < GROUPS; ++g) {
        weights.reserve_back(tg::WEIGHTS_PER_GROUP);
        corner_out.reserve_back(1);

        tile_regs_acquire();

        // Every matmul operand is bf16 32x32, so switching CBs needs no
        // format reconfiguration (see the compute config in the program
        // factory).
        matmul_init(operands.get_id(), consts);
        matmul_tiles(operands.get_id(), consts, tg::off_tile(g), tg::const_m_off(g), BLK_PXPY);
        matmul_init(ref_parts.get_id(), consts);
        for (uint32_t p = 0; p < REF_PARTS; ++p) {
            matmul_tiles(ref_parts.get_id(), consts, p, tg::const_m_ref(g), BLK_PXPY);
        }
        // M_extent is zero outside row BIAS_COL, and the bias column is 1 in
        // the first part and 0 in the others.
        matmul_tiles(ref_parts.get_id(), consts, 0, tg::const_m_extent(g), BLK_EXTENT);
        srca_cb = consts;  // matmul unpacks in1 to SrcA

        copy_from(operands.get_id(), srca_cb);
        copy_tile(operands.get_id(), tg::attn_tile(POINTS), BLK_ATTN);

        if constexpr (GROUPS == 1) {
            solve_group<0>();
        } else if (g == 0) {
            solve_group<0>();
        } else {
            solve_group<1>();
        }

        tile_regs_commit();
        tile_regs_wait();
        // The corner tile first: the reader is waiting on it, the reduction is not.
        pack_reconfig_data_format(weights.get_id(), corner_out.get_id());
        pack_tile<true>(BLK_EXTENT, corner_out.get_id(), 0);
        corner_out.push_back(1);
        pack_reconfig_data_format(corner_out.get_id(), weights.get_id());
        pack_tile<true>(DST_NW, weights.get_id(), 0);
        pack_tile<true>(DST_NE, weights.get_id(), 1);
        pack_tile<true>(DST_SW, weights.get_id(), 2);
        pack_tile<true>(DST_SE, weights.get_id(), 3);
        tile_regs_release();
        weights.push_back(tg::WEIGHTS_PER_GROUP);
    }

    operands.pop_front(RM_TILES);
    // On bf16 reference points ref_parts is the reference tile itself.
    ref_parts.pop_front(REF_PARTS);
}

// Point J's four corner scalars, NW NE SW SE, into the scalar CB in the order
// `point` produces them: column J % LANES of its group's weight tiles, moved to
// column 0. The block's weight tiles stay at the front until its last point,
// which pops them; the next block's are pushed behind them meanwhile.
template <uint32_t POINTS>
inline void extract(const BlockPipes& cb, DataflowBufferAnyPattern& scalar_out, uint32_t point, uint32_t& srca_cb) {
    namespace tg = fused_msda_tiled_geometry;
    constexpr uint32_t WEIGHT_TILES = tg::weight_tiles(POINTS);
    const uint32_t first = tg::group_of(point) * tg::WEIGHTS_PER_GROUP;
    const uint32_t e = tg::const_e(POINTS, tg::lane_of(point));
    auto& weights = cb.weights;
    const uint32_t consts = cb.consts.get_id();
    weights.wait_front(WEIGHT_TILES);
    scalar_out.reserve_back(4);
    matmul_init(weights.get_id(), consts);
    srca_cb = consts;
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) {
        matmul_tiles(weights.get_id(), consts, first + c, e, c);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) {
        pack_tile<true>(c, scalar_out.get_id(), c);
    }
    tile_regs_release();
    scalar_out.push_back(4);
    if (point + 1 == POINTS) {
        weights.pop_front(WEIGHT_TILES);
    }
}

}  // namespace fused_msda_geometry
