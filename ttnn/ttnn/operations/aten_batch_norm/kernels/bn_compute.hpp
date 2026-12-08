// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm — compute block operations shared by the eval and training compute kernels.
//   affine_block — eval's affine_block: n x tiles of one block, each with its own scale / shift (fp32 bits read by
//                value from the compute-built table) and mask class, in ONE eltwise_chain call:
//                CopyTile(x) -> AffineSelect (one fused SFPU pass: x * scale + shift and the positional padding
//                select, bn_sfpu_affine.hpp) -> PackTile. The chain is CopyTile + one SFPU element + PackTile, so
//                its inits are emitted once per block; x streams one tile per step (wait / pop per tile).
//   affine_block_resident — training's normalize (channels outer): the same CopyTile -> AffineSelect -> PackTile chain
//                over a caller-waited x block (the block stays resident through the statistics), out pushed per tile,
//                one chain per block, class per tile.
//   affine_tiles_run_resident — eval_rowcol's affine over a run of x tiles of one block, the block's scale / shift
//                operand tiles resident in DEST (raw LLK, Perf 1; bn_rowcol_sfpu.hpp). The BatchNorm1d vector
//                chains are bn_vec_fused.hpp, the train_rowcol per-tile passes bn_rowcol_sfpu.hpp.

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "channel_window.hpp"
#include "bn_rowcol_sfpu.hpp"
#include "bn_sfpu_affine.hpp"

namespace bn {

namespace ckl = compute_kernel_lib;

// affine_block: x streams one tile per step, out is pushed per tile.
constexpr auto affine_x_in = ckl::input(cb_x_tiles);
constexpr auto affine_out = ckl::output(cb_out_tiles);

// Caller-managed blocks addressed as strided grids (base + row * row_stride + col).
constexpr auto grid_x_in = ckl::input(
    cb_x_tiles,
    ckl::WaitPolicy::None,
    ckl::PopPolicy::None,
    ckl::InputTileMapping::Block,
    ckl::DataFormatReconfig::Enabled,
    ckl::TileAddressing::Strided);
constexpr auto grid_out = ckl::output(
    cb_out_tiles,
    ckl::ReservePolicy::None,
    ckl::PushPolicy::None,
    ckl::DataFormatReconfig::Enabled,
    ckl::TileAddressing::Strided);

// One x tile's affine parameters inside a block: fp32 bits of its channel's scale / shift and its mask class.
struct AffineTile {
    uint32_t scale_bits;
    uint32_t shift_bits;
    uint32_t cls;
};

// Chain element: the fused affine + positional select of tile i of the chain call, parameters from tiles[i].
template <uint32_t h_valid_last, uint32_t w_valid_last, ckl::Dst Slot = ckl::Dst::D0>
struct AffineSelect : ckl::UnaryOp<AffineSelect<h_valid_last, w_valid_last, Slot>, Slot> {
    const AffineTile* tiles;
    constexpr explicit AffineSelect(const AffineTile* t) noexcept : tiles(t) {}
    static ALWI void init() { affine_select_tile_init(); }
    ALWI void exec(uint32_t i, uint32_t slot_offset) const {
        affine_select_tile<h_valid_last, w_valid_last>(
            ckl::to_u32(Slot) + slot_offset, tiles[i].scale_bits, tiles[i].shift_bits, tiles[i].cls);
    }
};

template <uint32_t h_valid_last, uint32_t w_valid_last>
ALWI void affine_block(DataflowBuffer& x_tiles, DataflowBuffer& out_tiles, uint32_t n, const AffineTile* tiles) {
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<affine_x_in, ckl::Dst::D0>{x_tiles},
        AffineSelect<h_valid_last, w_valid_last, ckl::Dst::D0>{tiles},
        ckl::PackTile<affine_out, ckl::Dst::D0>{out_tiles});
}

// ---- training, channels outer ----

// affine_block over n tiles of a caller-waited x block (tiles base .. base + n), out pushed per tile: the training
// normalize pass (the x block stays resident through the statistics; per-tile out pushes keep ragged blocks of a
// train_split_combine slice wrap-safe in the out ring).
template <uint32_t h_valid_last, uint32_t w_valid_last>
ALWI void affine_block_resident(
    DataflowBuffer& x_tiles, DataflowBuffer& out_tiles, uint32_t base, uint32_t n, const AffineTile* tiles) {
    ckl::eltwise_chain(
        ckl::IterationShape::grid(1, n),
        ckl::CopyTile<grid_x_in, ckl::Dst::D0>{x_tiles, ckl::StridedTileRange{base, n}},
        AffineSelect<h_valid_last, w_valid_last, ckl::Dst::D0>{tiles},
        ckl::PackTile<affine_out, ckl::Dst::D0>{out_tiles});
}

// D0 <- a channel's six scalars (lane 0 of vectors DERIVE_MEAN .. DERIVE_SHIFT) from D0 = S1 / n, D1 = S2 / n
// (bn_sfpu_affine.hpp channel_derive_vector).
template <bool has_weight, bool has_bias, bool has_stats>
struct ChannelDerive
    : ckl::BinaryOp<ChannelDerive<has_weight, has_bias, has_stats>, ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0> {
    const ChannelDeriveArgs* args;
    constexpr explicit ChannelDerive(const ChannelDeriveArgs* a) noexcept : args(a) {}
    static ALWI void init() { channel_derive_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        channel_derive_tile<has_weight, has_bias, has_stats>(slot_offset, args);
    }
};

// ---- BatchNorm1d layouts ----

// eval_rowcol's affine over a run of n streamed x tiles of one block (classes[0 .. n)) whose operand tiles start at
// window index `base`, RAW LLK (Perf 1, perf_experiments/rowcol_tile_passes): the operand tiles copied once into slots
// 1 / 2 of both DEST halves (the first section of each half); the packer releases without clearing DEST until the
// last section of each half; scale / shift loaded once per vector group (bnx::AffLreg). Bypasses ckl::eltwise_chain,
// which re-unpacked both fp32 operand tiles and re-initialized per x tile (measured: (32, 256, 1024) 100.5 -> 92.5 us,
// (4096, 1024) 52.8 -> 50.6 us; flat on 1-2-tile runs).
template <uint32_t layout, uint32_t h_valid_last, uint32_t w_valid_last>
ALWI void affine_tiles_run_resident(
    DataflowBuffer& x_tiles,
    DataflowBuffer& operand_scale,
    DataflowBuffer& operand_shift,
    DataflowBuffer& out_tiles,
    uint32_t n,
    uint32_t base,
    const uint32_t* classes) {
    reconfig_data_format_srca(cb_x_tiles);
    copy_init(cb_x_tiles);
    affine_select_tile_init();
    pack_reconfig_data_format(cb_out_tiles);
    pack_reconfig_l1_acc(0);
    for (uint32_t i = 0; i < n; ++i) {
        x_tiles.wait_front(1);
        out_tiles.reserve_back(1);
        tile_regs_acquire();
        if (i < 2) {  // the first section of each DEST half: load the operands
            reconfig_data_format_srca(cb_x_tiles, cb_operand_scale);
            copy_init(cb_operand_scale);
            copy_tile(cb_operand_scale, base, 1);
            copy_tile(cb_operand_shift, base, 2);
            reconfig_data_format_srca(cb_operand_scale, cb_x_tiles);
            copy_init(cb_x_tiles);
        }
        copy_tile(cb_x_tiles, 0, 0);
        MATH((bnx::dispatch_class<h_valid_last, w_valid_last, bnx::AffLreg<layout>::template Fn>(0, classes[i])));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out_tiles);
        if (i + 2 >= n) {  // the last section of each half: release with the clear
            tile_regs_release();
        } else {  // keep the operands: release without clearing DEST (Blackhole LLK)
            PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>()));
        }
        x_tiles.pop_front(1);
        out_tiles.push_back(1);
    }
}

}  // namespace bn
