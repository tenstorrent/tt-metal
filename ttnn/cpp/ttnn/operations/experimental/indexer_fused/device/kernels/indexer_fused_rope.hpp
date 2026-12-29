// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rope_hadamard: interleaved RoPE on channels 0..63 of a 128-wide row, then @ rotation, as ONE K = 6 matmul.
// cos / sin are constant within each channel pair and the pair swap T (trans_matrix) only mixes within pairs, so
// (x @ T) * sin == (x * sin) @ T and
//     rope(x) @ Rot = [x0*s, x1*s, x0*c, x1*c, x2, x3] @ [T@Rot(0,:) ; T@Rot(1,:) ; Rot]
// (x0..x3: the row's 4 channel tiles; Rot(i,:): tile-row i of the 4 x 4 tile rotation).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "indexer_fused_args.hpp"
#include "indexer_fused_matmul_block.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace indexer_fused {

namespace rope_detail {
namespace ckl = indexer_fused_ckl;

template <uint32_t cb>
constexpr auto strided_in() {
    return ckl::input(
        cb,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Block,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Strided);
}

template <uint32_t cb>
constexpr auto strided_out() {
    return ckl::output(
        cb,
        ckl::ReservePolicy::None,
        ckl::PushPolicy::None,
        ckl::DataFormatReconfig::Enabled,
        ckl::TileAddressing::Strided);
}
}  // namespace rope_detail

// cb_rot_ext <- [T @ Rot(0,:) ; T @ Rot(1,:) ; Rot] (kRopeK x kTileRowTiles tiles). Consumes cb_trans (1) and
// cb_rot (kRopeTiles).
template <uint32_t cb_trans, uint32_t cb_rot, uint32_t cb_rot_ext>
ALWI void build_rot_ext(DataflowBuffer& trans, DataflowBuffer& rot, DataflowBuffer& ext) {
    namespace ckl = indexer_fused_ckl;
    ckl::matmul_block<
        false,
        false,
        ckl::LastBlockTarget::Out,
        ckl::OutputCBLayout::SubblockMajor,
        ckl::matmul_config::InitMode::Short,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::InputPolicy::WaitAndRetainOnLastBlock>(
        trans,
        rot,
        ext,
        ext,
        // T (one tile) @ each tile of Rot's first kRopeRotTiles tile-rows: M = 1, N = kRopeRotTiles subblocks of a
        // tile-row, K = 1.
        ckl::MatmulBlockShape::of(1, kRopeRotTiles, 1, kTileRowTiles, 1, 1));
    ckl::copy<
        ckl::input(cb_rot, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block),
        ckl::output(cb_rot_ext, ckl::ReservePolicy::Upfront, ckl::PushPolicy::AtEnd)>(
        ckl::IterationShape::tiles(kRopeTiles), rot, ext);
}

// n rows x heads of rope + rotation -> cb_out (n * heads x 4 tiles, unit (row, head) major).
// Caller fronts x (head h of row i at x_base + i * x_stride + kTileRowTiles * h), cos / sin (row i at cos_base /
// sin_base + kRopeRotTiles * i) and cb_rot_ext; cb_rope_in holds n * heads * kRopeK tiles. Inputs are not popped.
template <uint32_t cb_x, uint32_t cb_cs, uint32_t cb_rope_in, uint32_t cb_rot_ext, uint32_t cb_out>
ALWI void rope_rotate_block(
    DataflowBuffer& x,
    DataflowBuffer& cs,
    DataflowBuffer& rope_in,
    DataflowBuffer& ext,
    DataflowBuffer& out,
    uint32_t n,
    uint32_t heads,
    uint32_t x_base,
    uint32_t x_stride,
    uint32_t cos_base,
    uint32_t sin_base) {
    namespace ckl = indexer_fused_ckl;
    using namespace rope_detail;
    const auto grid = ckl::IterationShape::grid(n, kRopeRotTiles);
    const uint32_t in_stride = heads * kRopeK;
    cb_reserve_back(cb_rope_in, n * in_stride);
    for (uint32_t h = 0; h < heads; ++h) {
        const uint32_t xb = x_base + (kTileRowTiles * h);
        const uint32_t ob = h * kRopeK;
        ckl::eltwise_chain(
            grid,
            ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, strided_in<cb_x>(), strided_in<cb_cs>()>{
                x, cs, ckl::StridedTileRange{xb, x_stride}, ckl::StridedTileRange{sin_base, kRopeRotTiles}},
            ckl::PackTile<strided_out<cb_rope_in>()>{rope_in, ckl::StridedTileRange{ob + kRopeSinSlot, in_stride}});
        ckl::eltwise_chain(
            grid,
            ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, strided_in<cb_x>(), strided_in<cb_cs>()>{
                x, cs, ckl::StridedTileRange{xb, x_stride}, ckl::StridedTileRange{cos_base, kRopeRotTiles}},
            ckl::PackTile<strided_out<cb_rope_in>()>{rope_in, ckl::StridedTileRange{ob + kRopeCosSlot, in_stride}});
        ckl::eltwise_chain(
            grid,
            ckl::CopyTile<strided_in<cb_x>()>{x, ckl::StridedTileRange{xb + kRopeRotTiles, x_stride}},
            ckl::PackTile<strided_out<cb_rope_in>()>{rope_in, ckl::StridedTileRange{ob + kRopePassSlot, in_stride}});
    }
    cb_push_back(cb_rope_in, n * in_stride);
    ckl::matmul_block<
        false,
        false,
        ckl::LastBlockTarget::Out,
        ckl::OutputCBLayout::SubblockMajor,
        ckl::matmul_config::InitMode::Short,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::InputPolicy::WaitAndRetainOnLastBlock>(
        rope_in, ext, out, out, ckl::MatmulBlockShape::of(n * heads, 1, 1, kTileRowTiles, kRopeK, 1));
}

}  // namespace indexer_fused
