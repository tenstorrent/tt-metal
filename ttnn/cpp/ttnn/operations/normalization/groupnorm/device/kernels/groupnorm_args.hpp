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
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "api/dataflow/dfb_binding_token.h"
#endif
#if (defined(KERNEL_BUILD) || defined(FW_BUILD)) && !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/tensor_accessor.h"
#endif

// The dataflow buffers, compile-time / runtime argument names and kernel roles of the group_norm kernels. The program
// factory declares each by the lower_snake name used here; the kernels read them as args::<name>, dfb::<name> and
// tensor::<name>.
//
// Kernels in the program: one reader (NCRISC), one writer (BRISC) and one compute kernel, each on every used core. A
// core's role (unit root or member) and NoC pairing (reader / writer NoC) are runtime arguments: dispatch writes a
// common runtime argument once per core rectangle of each kernel group, so one kernel group keeps the bound tensors'
// addresses and eps to one or two rectangles.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
// Every kernel names all of the dataflow buffers as dfb::<name>, including the ones its variant never touches (a
// discarded if-constexpr branch still names them), but the host binds a buffer to a kernel only where it produces or
// consumes it and defines GN_DFB_<NAME> for it. An unbound name gets a placeholder token here that no executed code
// reads. Placeholders sit above every real id (at most 26 buffers, ids 0..25) and below the 32 CB slots of Wormhole;
// the buffers paired in one tilize / untilize instantiation get distinct ones, since the helpers static_assert that
// input and output differ even in code a variant never runs.
namespace dfb {
inline constexpr uint16_t GN_UNBOUND = 26;
#ifndef GN_DFB_INPUT_RM
constexpr DFBBindingToken<> input_rm{GN_UNBOUND + 1};  // sharded RM: the input shard
#endif
#ifndef GN_DFB_OUTPUT_RM
constexpr DFBBindingToken<> output_rm{GN_UNBOUND + 4};  // sharded RM: the output shard
#endif
#ifndef GN_DFB_INPUT_TILES
constexpr DFBBindingToken<> input_tiles{GN_UNBOUND + 2};  // input ring, pass-1 view (alias group A)
#endif
#ifndef GN_DFB_INPUT_KEEP
constexpr DFBBindingToken<> input_keep{GN_UNBOUND};  // input ring, pass-2 view (alias group A)
#endif
#ifndef GN_DFB_INPUT_F32
constexpr DFBBindingToken<> input_f32{GN_UNBOUND};  // input ring, Float32 input's UnpackToDest view (alias group A)
#endif
#ifndef GN_DFB_OUTPUT_TILES
constexpr DFBBindingToken<> output_tiles{
    GN_UNBOUND};  // interleaved: the writer's output share; sharded TILE: the output shard
#endif
#ifndef GN_DFB_NEG_ONE
constexpr DFBBindingToken<> neg_one{GN_UNBOUND};  // constant -1 (bf16)
#endif
#ifndef GN_DFB_SUM_ACC
constexpr DFBBindingToken<> sum_acc{GN_UNBOUND};  // alias group E
#endif
#ifndef GN_DFB_SUMSQ_ACC
constexpr DFBBindingToken<> sumsq_acc{GN_UNBOUND};  // alias group C
#endif
#ifndef GN_DFB_CHAN_SCALE
constexpr DFBBindingToken<> chan_scale{GN_UNBOUND};  // alias group E
#endif
#ifndef GN_DFB_CHAN_WORK
constexpr DFBBindingToken<> chan_work{GN_UNBOUND};  // alias group C
#endif
#ifndef GN_DFB_GROUP_MAP
constexpr DFBBindingToken<> group_map{GN_UNBOUND};
#endif
#ifndef GN_DFB_GAMMA_ROWS
constexpr DFBBindingToken<> gamma_rows{GN_UNBOUND};  // gamma map (+ beta map)
#endif
#ifndef GN_DFB_LOCAL_PARTIALS
constexpr DFBBindingToken<> local_partials{GN_UNBOUND};
#endif
#ifndef GN_DFB_GATHERED_PARTIALS
constexpr DFBBindingToken<> gathered_partials{GN_UNBOUND};
#endif
#ifndef GN_DFB_STATS_OUT
constexpr DFBBindingToken<> stats_out{GN_UNBOUND};
#endif
#ifndef GN_DFB_GROUP_STATS
constexpr DFBBindingToken<> group_stats{GN_UNBOUND};
#endif
#ifndef GN_DFB_STATS_EXPORT
constexpr DFBBindingToken<> stats_export{GN_UNBOUND};  // root, mean / rstd requested: [mean, rstd] per image
#else
static_assert(uint32_t{stats_export} < GN_UNBOUND, "a bound dataflow buffer id must sit below the placeholders");
#endif
#ifndef GN_DFB_AFFINE_STAGING
constexpr DFBBindingToken<> affine_staging{GN_UNBOUND};
#endif
#ifndef GN_DFB_PILOT_ROWS
constexpr DFBBindingToken<> pilot_rows{GN_UNBOUND};
#endif
#ifndef GN_DFB_GROUP_SHIFT
constexpr DFBBindingToken<> group_shift{GN_UNBOUND};
#endif
#ifndef GN_DFB_RM_STAGE_IN
constexpr DFBBindingToken<> rm_stage_in{GN_UNBOUND + 3};  // alias group F
#endif
#ifndef GN_DFB_RM_STAGE_OUT
constexpr DFBBindingToken<> rm_stage_out{GN_UNBOUND + 5};  // alias group F
#endif
#ifndef GN_DFB_OUTPUT_B
constexpr DFBBindingToken<> output_b{GN_UNBOUND};  // interleaved: the reader's output share
#endif
#ifndef GN_DFB_OUT_SEQ_A
constexpr DFBBindingToken<> out_seq_a{GN_UNBOUND};  // -> writer
#endif
#ifndef GN_DFB_OUT_SEQ_B
constexpr DFBBindingToken<> out_seq_b{GN_UNBOUND};  // -> reader
#endif
}  // namespace dfb
#endif

namespace groupnorm_kernel_args {

#if (defined(KERNEL_BUILD) || defined(FW_BUILD)) && !defined(COMPILE_FOR_TRISC)
// The accessor of an optional binding, passed as tensor::get_token_if_present's pointer. An absent binding (a null
// NullTensorBindingToken pointer) builds an accessor that is never used, so that overload does not dereference it.
template <typename Token>
FORCE_INLINE auto optional_tensor_accessor(const Token* token) {
    return TensorAccessor(*token);
}
FORCE_INLINE auto optional_tensor_accessor(const tensor_accessor::NullTensorBindingToken*) {
    return TensorAccessor<tensor_accessor::NullDSpec>(size_t{0}, uint32_t{0});
}

// A bound tensor's node-local L1 base (a shard's base, the same on every core of the shard grid). A DRAM binding has
// no local region: 0, which only interleaved plans see and they never read it.
template <typename Token>
FORCE_INLINE uint32_t local_base_address(Token token) {
    if constexpr (Token::args_t::is_dram) {
        return 0;
    } else {
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&LocalTensorAccessor<uint32_t>(token)[0]));
    }
}

// This core's NoC (the runtime noc argument). Interleaved plans swap the reader / writer NoCs on some cores, so their
// data-movement kernels run in dynamic NoC mode, which counts each RISC's transfers per NoC. A dedicated-NoC kernel
// owns only its compiled NoC: the firmware syncs and checks that NoC's counters alone.
FORCE_INLINE Noc runtime_noc(uint32_t noc_id) {
    if constexpr (NOC_MODE == DM_DEDICATED_NOC) {
        ASSERT(noc_id == NOC_INDEX);
    }
    return Noc(static_cast<uint8_t>(noc_id));
}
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
