// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The default tile's dimensions: the device header in kernels, the host header in the program factory and planner.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "api/tile_constants.h"
#else
#include <tt-metalium/data_formats/tile_constants.hpp>
#endif
#if (defined(KERNEL_BUILD) || defined(FW_BUILD)) && !defined(COMPILE_FOR_TRISC)
#include "api/tensor/tensor_accessor.h"
#endif

// The dataflow buffers, compile-time / runtime argument names and kernel roles of the group_norm kernels. The program
// factory declares each by the lower_snake name used here; the kernels read them as args::<name>, dfb::<name> and
// tensor::<name>.
//
// Every kernel names all of its dataflow buffer ids at namespace scope, including the ones its variant never touches
// (a discarded if-constexpr branch still names them), but the host binds a buffer to a kernel only where it produces or
// consumes it. The factory therefore defines GN_DFB_<NAME> on a kernel for each buffer it binds; an unbound id is a
// placeholder that no executed code reads.
//
// Kernels in the program: the readers (NCRISC), the writers (BRISC) and the compute kernels, each group holding only
// the kernels its variant creates:
//   readers  [NoC pairing (read NOC0, write NOC1), swapped pairing (read NOC1)]
//   writers  [root, root swapped, member, member swapped]
//   compute  [root, member]
namespace groupnorm_kernel_args {

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
namespace cb {
// Placeholders sit above every real id (at most 25 buffers, ids 0..24) and below the 32 CB slots of Wormhole. The
// buffers paired in one tilize / untilize instantiation get distinct placeholders: the helpers static_assert that
// input and output differ even in code a variant never runs.
constexpr uint32_t UNBOUND = 26;
#ifdef GN_DFB_INPUT_RM
constexpr uint32_t INPUT_RM = dfb::input_rm;  // sharded RM: the input shard
#else
constexpr uint32_t INPUT_RM = UNBOUND + 1;  // sharded RM: the input shard
#endif
#ifdef GN_DFB_OUTPUT_RM
constexpr uint32_t OUTPUT_RM = dfb::output_rm;  // sharded RM: the output shard
#else
constexpr uint32_t OUTPUT_RM = UNBOUND + 4;  // sharded RM: the output shard
#endif
#ifdef GN_DFB_INPUT_TILES
constexpr uint32_t INPUT_TILES = dfb::input_tiles;  // input ring, pass-1 view (alias group A)
#else
constexpr uint32_t INPUT_TILES = UNBOUND + 2;  // input ring, pass-1 view (alias group A)
#endif
#ifdef GN_DFB_INPUT_KEEP
constexpr uint32_t INPUT_KEEP = dfb::input_keep;  // input ring, pass-2 view (alias group A)
#else
constexpr uint32_t INPUT_KEEP = UNBOUND;  // input ring, pass-2 view (alias group A)
#endif
#ifdef GN_DFB_INPUT_F32
constexpr uint32_t INPUT_F32 = dfb::input_f32;  // input ring, Float32 input's UnpackToDest view (alias group A)
#else
constexpr uint32_t INPUT_F32 = UNBOUND;  // input ring, Float32 input's UnpackToDest view (alias group A)
#endif
#ifdef GN_DFB_OUTPUT_TILES
constexpr uint32_t OUTPUT_TILES =
    dfb::output_tiles;  // interleaved: the writer's output share; sharded TILE: the output shard
#else
constexpr uint32_t OUTPUT_TILES = UNBOUND;  // interleaved: the writer's output share; sharded TILE: the output shard
#endif
#ifdef GN_DFB_NEG_ONE
constexpr uint32_t NEG_ONE = dfb::neg_one;  // constant -1 (bf16)
#else
constexpr uint32_t NEG_ONE = UNBOUND;  // constant -1 (bf16)
#endif
#ifdef GN_DFB_SUM_ACC
constexpr uint32_t SUM_ACC = dfb::sum_acc;  // alias group E
#else
constexpr uint32_t SUM_ACC = UNBOUND;  // alias group E
#endif
#ifdef GN_DFB_SUMSQ_ACC
constexpr uint32_t SUMSQ_ACC = dfb::sumsq_acc;  // alias group C
#else
constexpr uint32_t SUMSQ_ACC = UNBOUND;  // alias group C
#endif
#ifdef GN_DFB_CHAN_SCALE
constexpr uint32_t CHAN_SCALE = dfb::chan_scale;  // alias group E
#else
constexpr uint32_t CHAN_SCALE = UNBOUND;  // alias group E
#endif
#ifdef GN_DFB_CHAN_WORK
constexpr uint32_t CHAN_WORK = dfb::chan_work;  // alias group C
#else
constexpr uint32_t CHAN_WORK = UNBOUND;  // alias group C
#endif
#ifdef GN_DFB_GROUP_MAP
constexpr uint32_t GROUP_MAP = dfb::group_map;
#else
constexpr uint32_t GROUP_MAP = UNBOUND;
#endif
#ifdef GN_DFB_GAMMA_ROWS
constexpr uint32_t GAMMA_ROWS = dfb::gamma_rows;  // gamma map (+ beta map)
#else
constexpr uint32_t GAMMA_ROWS = UNBOUND;  // gamma map (+ beta map)
#endif
#ifdef GN_DFB_LOCAL_PARTIALS
constexpr uint32_t LOCAL_PARTIALS = dfb::local_partials;
#else
constexpr uint32_t LOCAL_PARTIALS = UNBOUND;
#endif
#ifdef GN_DFB_GATHERED_PARTIALS
constexpr uint32_t GATHERED_PARTIALS = dfb::gathered_partials;
#else
constexpr uint32_t GATHERED_PARTIALS = UNBOUND;
#endif
#ifdef GN_DFB_STATS_OUT
constexpr uint32_t STATS_OUT = dfb::stats_out;
#else
constexpr uint32_t STATS_OUT = UNBOUND;
#endif
#ifdef GN_DFB_GROUP_STATS
constexpr uint32_t GROUP_STATS = dfb::group_stats;
#else
constexpr uint32_t GROUP_STATS = UNBOUND;
#endif
#ifdef GN_DFB_AFFINE_STAGING
constexpr uint32_t AFFINE_STAGING = dfb::affine_staging;
#else
constexpr uint32_t AFFINE_STAGING = UNBOUND;
#endif
#ifdef GN_DFB_PILOT_ROWS
constexpr uint32_t PILOT_ROWS = dfb::pilot_rows;
#else
constexpr uint32_t PILOT_ROWS = UNBOUND;
#endif
#ifdef GN_DFB_GROUP_SHIFT
constexpr uint32_t GROUP_SHIFT = dfb::group_shift;
#else
constexpr uint32_t GROUP_SHIFT = UNBOUND;
#endif
#ifdef GN_DFB_RM_STAGE_IN
constexpr uint32_t RM_STAGE_IN = dfb::rm_stage_in;  // alias group F
#else
constexpr uint32_t RM_STAGE_IN = UNBOUND + 3;  // alias group F
#endif
#ifdef GN_DFB_RM_STAGE_OUT
constexpr uint32_t RM_STAGE_OUT = dfb::rm_stage_out;  // alias group F
#else
constexpr uint32_t RM_STAGE_OUT = UNBOUND + 5;  // alias group F
#endif
#ifdef GN_DFB_OUTPUT_B
constexpr uint32_t OUTPUT_B = dfb::output_b;  // interleaved: the reader's output share
#else
constexpr uint32_t OUTPUT_B = UNBOUND;  // interleaved: the reader's output share
#endif
#ifdef GN_DFB_OUT_SEQ_A
constexpr uint32_t OUT_SEQ_A = dfb::out_seq_a;  // -> writer
#else
constexpr uint32_t OUT_SEQ_A = UNBOUND;  // -> writer
#endif
#ifdef GN_DFB_OUT_SEQ_B
constexpr uint32_t OUT_SEQ_B = dfb::out_seq_b;  // -> reader
#else
constexpr uint32_t OUT_SEQ_B = UNBOUND;  // -> reader
#endif
}  // namespace cb
#endif

#if (defined(KERNEL_BUILD) || defined(FW_BUILD)) && !defined(COMPILE_FOR_TRISC)
// A tensor binding's accessor at the page size the kernel is given (the tensor's buffer page size, not the binding's
// aligned page size), and its base address word. An optional binding is passed as tensor::get_token_if_present's
// pointer: an absent one (a null NullTensorBindingToken pointer) builds an accessor that is never used, without
// dereferencing it.
template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
FORCE_INLINE auto tensor_accessor_of(
    tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>, uint32_t page_bytes) {
    return TensorAccessor(
        TensorAccessorArgs<CTA_OFFSET, ADDR_CRTA_OFFSET / sizeof(uint32_t) + 1>{},
        static_cast<size_t>(get_common_arg_val<uint32_t>(ADDR_CRTA_OFFSET / sizeof(uint32_t))),
        page_bytes);
}
template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
FORCE_INLINE auto tensor_accessor_of(
    const tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>* token, uint32_t page_bytes) {
    return tensor_accessor_of(*token, page_bytes);
}
FORCE_INLINE auto tensor_accessor_of(const tensor_accessor::NullTensorBindingToken*, uint32_t /*page_bytes*/) {
    return TensorAccessor<tensor_accessor::NullDSpec>(size_t{0}, uint32_t{0});
}
template <uint32_t CTA_OFFSET, uint32_t ADDR_CRTA_OFFSET>
FORCE_INLINE uint32_t tensor_base_address(tensor_accessor::TensorBindingToken<CTA_OFFSET, ADDR_CRTA_OFFSET>) {
    return get_common_arg_val<uint32_t>(ADDR_CRTA_OFFSET / sizeof(uint32_t));
}
FORCE_INLINE uint32_t tensor_base_address(const tensor_accessor::NullTensorBindingToken&) { return 0; }
#endif

// Sequence word closing a block's output share.
constexpr uint32_t OUT_SEQ_END = 0xFFFFFFFFu;

// Sharded op words (compute per-core tail): bits 0..15 = tile rows.
constexpr uint32_t OP_ROWS = 0xFFFFu;
constexpr uint32_t OP_STAGED = 1u << 16;
constexpr uint32_t OP_SEG_END = 1u << 17;
constexpr uint32_t OP_SKIP = 1u << 18;
// TILE: the segment holds its image's last, partly padded tile row (H*W % 32 != 0; compute define GN_PAD_HR).
constexpr uint32_t OP_PAD_END = 1u << 19;

// Words per entry of the variable per-core tails.
constexpr uint32_t PILOT_CORE_WORDS = 2;  // reader: virtual (x, y) of a pilot source core
constexpr uint32_t STAGED_ROW_WORDS = 3;  // reader / writer: (shard stick, position in its tile row, sticks)

// ---------------- Byte layout the kernels use and the planner sizes the CBs and staging by ----------------
// One default tile of bf16 (group map, -1, pilot rows) and of fp32 (the statistics CBs).
constexpr uint32_t BF16_BYTES = static_cast<uint32_t>(sizeof(uint16_t));
constexpr uint32_t F32_BYTES = static_cast<uint32_t>(sizeof(uint32_t));
constexpr uint32_t BF16_TILE_BYTES = tt::constants::TILE_HW * BF16_BYTES;
constexpr uint32_t F32_TILE_BYTES = tt::constants::TILE_HW * F32_BYTES;
// Group lanes of one tile row.
constexpr uint32_t MAX_GROUP_LANES = tt::constants::TILE_WIDTH;
// TILE pilot / gamma: one read of a face's row 0 (one fp32 face row; bf16: rows 0-1).
constexpr uint32_t ROW0_READ_BYTES = tt::constants::FACE_WIDTH * F32_BYTES;
// Sharded TILE pilot: one 16 B read (the L1 NoC read alignment) per group lane.
constexpr uint32_t PILOT_SLOT_BYTES = 16;
// Start and length alignment of the ROW_MAJOR affine staging reads: 64 B, the largest DRAM read alignment of the
// supported architectures (Blackhole), so one staging layout serves all of them.
constexpr uint32_t AFFINE_READ_ALIGN = 64;

// Pilot / affine staging of one TILE: row 0 of faces 0 and 1, plus bfloat8_b's exponent section.
constexpr uint32_t tile_stage_bytes(bool bfp8) { return (bfp8 ? 3 : 2) * ROW0_READ_BYTES; }

// One affine tensor's staging slot. TILE: `w` tiles of `aff_tile_stage` bytes; ROW_MAJOR: the slice's `map_period`
// channels of `aff_elem` bytes from an AFFINE_READ_ALIGN-aligned start.
constexpr uint32_t affine_stage_bytes(
    bool aff_tile, uint32_t w, uint32_t aff_tile_stage, uint32_t map_period, uint32_t aff_elem) {
    if (aff_tile) {
        return w * aff_tile_stage;
    }
    const uint32_t aligned = ((map_period * aff_elem + AFFINE_READ_ALIGN - 1) / AFFINE_READ_ALIGN) * AFFINE_READ_ALIGN;
    return aligned + AFFINE_READ_ALIGN;
}

// ---------------- Arguments ----------------
// The reader's has_gamma compile-time argument value for beta without gamma: the reader writes 1.0 into the gamma map
// instead of reading a gamma tensor. Compute gets has_gamma = 1 and runs the gamma + beta program unchanged; its
// products by 1.0 are exact, so the result is bit-identical to passing gamma = ones.
constexpr uint32_t GAMMA_ONES = 2;

}  // namespace groupnorm_kernel_args
