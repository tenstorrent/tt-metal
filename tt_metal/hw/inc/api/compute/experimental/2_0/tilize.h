// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"
#include "api/compute/reg_api.h"
#include "api/compute/experimental/2_0/llk_operand.h"
#include "experimental/2_0/llk_formats.h"  // per-arch operand legality (llk_*_format)

#ifdef TRISC_MATH
#include "experimental/2_0/llk_math_unary_datacopy.h"
#endif

#ifdef TRISC_UNPACK
#include "experimental/2_0/llk_unpack_tilize.h"
#endif

#ifdef TRISC_PACK
#include "experimental/2_0/llk_pack_tile.h"
#endif

namespace ckernel {
namespace experimental {

// clang-format off
/**
 * Id-free tilize init. Takes an input and an output LLKOperand (data format + tile geometry as NTTPs,
 * deduced from the arguments) instead of CB ids; register formats are derived inside the LLK. Both operands
 * are required: the tilize pack init needs the input format as well as the output format/geometry. `block`
 * (template) is the tilize block width (ct_dim) the unpacker MOP is configured for.
 * Quasar: unpack TRISC programs an Unp0 buffer descriptor at in's base and the unpack-tilize strides + MOP for a
 * row-major block `block` tiles wide (tiles go to SrcA); math TRISC programs the SrcA -> Dest datacopy; pack TRISC
 * programs a one-tile pack to out (as pack_init). in's / out's bases are the DFB ring bases, so one init serves every
 * front() / back() of the rings. Re-init when another op ran in between (Quasar rule). 32x32 tiles; input Float16_b
 * (either Dest width), output as pack_init.
 *
 * | Template | InFormat/InShape   | Input buffer L1 format + geometry (deduced)  | DataFormat/TensorShape |  | True |
 * | Template | OutFormat/OutShape | Output buffer L1 format + geometry (deduced)  | DataFormat/TensorShape |  | True |
 * | Template | block              | Tilize block width (ct_dim)                   | uint32_t | > 0 | True |
 */
// clang-format on
template <std::uint32_t block, DataFormat InFormat, TensorShape InShape, DataFormat OutFormat, TensorShape OutShape>
ALWI void tilize_init(LLKOperand<InFormat, InShape> in, LLKOperand<OutFormat, OutShape> out) {
    static_assert(is_legal_tile_shape(InShape), "tilize_init: illegal input tile shape.");
    static_assert(is_legal_tile_shape(OutShape), "tilize_init: illegal output tile shape.");
    static_assert(block > 0, "tilize_init: block must be > 0");
    UNPACK((llk_unpack_tilize_init<LLKOperand<InFormat, InShape>::descriptor, DST_ACCUM_MODE>(block, in.l1_address)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          LLKOperand<InFormat, InShape>::descriptor,
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false /*is_int_en*/,
          PackMode::Tilize>()));
    PACK((llk_pack_init<
          LLKOperand<OutFormat, OutShape>::descriptor,
          LLKOperand<InFormat, InShape>::descriptor,
          DST_ACCUM_MODE,
          PackMode::Tilize>(1 /* num_tiles */, out.l1_address)));
}

// clang-format off
/**
 * Id-free tilize of one block. Owns the block loop and self-syncs DEST per tile (no kernel tile_regs). Reads
 * from in.l1_address (unpack base; the LLK offsets by tile index inside) and writes the block's tiles
 * starting at out.l1_address. Requires both an input and output operand. `block` must equal the `block` of the
 * tilize_init it pairs with (the init configures the unpacker for that width).
 *
 * Per-tile output stride is one tile's L1 size, derived at compile time from the output descriptor's format
 * and geometry -- this matches the shipping tilize factories' one-tile output CB page. input_tile_index and
 * output_tile_index (both default 0) shift the unpack source / pack destination tile index; at their
 * defaults, tile t lands in slot t and the source base is in.l1_address, byte-identical to the legacy op.
 * input_tile_index selects a row group of the block-wide rows, counted from in's first tile: it must be a multiple
 * of `block` (asserted), and the block read is row group input_tile_index / block. There is no column offset (the
 * init configures rows exactly `block` tiles wide). Same on both architectures.
 * Quasar: contiguous operands (stride 1, asserted): bind their DFBs BLOCKED or 1:1, since a multi-thread STRIDED
 * binding gives stride_tiles > 1.
 *
 * | Function | in                | Input operand (unpack base; LLK offsets by the row group)       | LLKOperand |      | True  |
 * | Template | block             | Number of column tiles in the block                             | uint32_t   | > 0  | True  |
 * | Function | out               | Output operand (block's first-tile L1 address)                  | LLKOperand |      | True  |
 * | Function | input_tile_index  | First tile of the row group to read; a multiple of block        | uint32_t   | >= 0 | False |
 * | Function | output_tile_index | Starting tile index added to the pack destination slot          | uint32_t   | >= 0 | False |
 */
// clang-format on
template <std::uint32_t block, DataFormat InFormat, TensorShape InShape, DataFormat OutFormat, TensorShape OutShape>
ALWI void tilize_block(
    LLKOperand<InFormat, InShape> in,
    LLKOperand<OutFormat, OutShape> out,
    std::uint32_t input_tile_index = 0,
    std::uint32_t output_tile_index = 0) {
    static_assert(is_legal_tile_shape(InShape), "tilize_block: illegal input tile shape.");
    static_assert(is_legal_tile_shape(OutShape), "tilize_block: illegal output tile shape.");
    LLK_ASSERT(detail::contiguous(in) && detail::contiguous(out), "tilize_block: contiguous operands only");
    LLK_ASSERT(input_tile_index % block == 0, "tilize_block: input_tile_index must be a multiple of block");
    LLK_CHECK_INIT_BASE(UNPACK, UNP0, in);
    LLK_CHECK_INIT_BASE(PACK, PACK0, out);
    // Unpack the whole block into srcA first (mirrors llk_unpack_tilize_block), then drain via math+pack.
    UNPACK((llk_unpack_tilize_block<LLKOperand<InFormat, InShape>::descriptor, DST_ACCUM_MODE>(
        detail::tile_address(in, 0), input_tile_index, block)));

    for (std::uint32_t t = 0; t < block; t++) {
        tile_regs_acquire();
        if constexpr (llk_direct_path_format<InFormat, DST_ACCUM_MODE>()) {
            // The tilize LLK unpacks a 32-bit input straight to Dest; math only takes its unpack-to-Dest side.
            MATH((llk_math_unpack_to_dest<LLKOperand<InFormat, InShape>::descriptor, DST_ACCUM_MODE>(0 /*dst index*/)));
        } else {
            MATH((llk_math_eltwise_unary_datacopy<
                  LLKOperand<InFormat, InShape>::descriptor,
                  DataCopyType::A2D,
                  DST_ACCUM_MODE>(0 /*dst index*/)));
        }
        tile_regs_commit<DST_ACCUM_MODE>();
        tile_regs_wait();
        // Per-tile output slot: tile output_tile_index + t of out (via the shared tile_address helper).
        PACK((llk_pack<
              LLKOperand<OutFormat, OutShape>::descriptor,
              DST_ACCUM_MODE,
              true /*out_of_order*/,
              PackMode::Default>(0 /*tile index*/, detail::tile_address(out, output_tile_index + t))));
        tile_regs_release<DST_ACCUM_MODE>();
    }
}

// clang-format off
/**
 * Id-free tilize uninit. Restores the SrcA/tile config so a subsequent op can reprogram the unpacker, and
 * resets the packer to Default mode.
 * Quasar: nothing to undo (every Quasar init programs the state it uses).
 *
 */
// clang-format on
template <DataFormat InFormat, TensorShape InShape, DataFormat OutFormat, TensorShape OutShape>
ALWI void tilize_uninit(LLKOperand<InFormat, InShape> /*in*/, LLKOperand<OutFormat, OutShape> /*out*/) {
    UNPACK((llk_unpack_tilize_uninit<LLKOperand<InFormat, InShape>::descriptor, DST_ACCUM_MODE>()));
    PACK((llk_pack_tilize_uninit<LLKOperand<OutFormat, OutShape>::descriptor, DST_ACCUM_MODE>()));
}

}  // namespace experimental
}  // namespace ckernel
