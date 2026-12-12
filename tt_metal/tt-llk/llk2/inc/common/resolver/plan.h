// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What the Resolver returns: plain aggregates. The Plan describes hardware work, not the op: no field names the op.

#include <cstdint>

#include "resolver/modifiers.h"
#include "resolver/vec_function.h"
#include "tensor/tensor.h"

namespace llk
{

enum class Where : std::uint8_t
{
    None,
    SrcA,
    SrcB,
    Dest
};

// Fixed, or the tensor dim that holds a Work count at run time.
enum class CountSource : std::uint8_t
{
    Fixed,
    In0TileY,
    In0TileX,
    In1TileY,
    In1TileX
};

// The Work count a walk loop runs to.
enum class WorkCount : std::uint8_t
{
    Fixed,
    Rows,
    Cols,
    K,
    RowsTimesCols
};

enum class BinaryOp : std::uint8_t
{
    None,
    Add,
    Sub,
    Mul,
    Max // vec_binary only (the SFPU's max); the FPU's eltwise has no max
};

enum class ReduceOp : std::uint8_t
{
    None,
    Max,
    Sum
};

struct OperandRep
{
    Where where       = Where::None;
    DataFormat format = DataFormat::Invalid;
};

struct OpConfig
{
    OperandRep in0;
    OperandRep in1;
    std::uint32_t math_fidelity;
    Spec result;
};

struct Work
{
    std::uint32_t tile_rows; // 1.0's rt_dim
    std::uint32_t tile_cols; // 1.0's ct_dim
    std::uint32_t k_tiles;   // 1.0's kt_dim
    std::uint32_t face_r_dim;
    std::uint32_t num_faces;
    CountSource rows_from = CountSource::Fixed;
    CountSource cols_from = CountSource::Fixed;
    CountSource k_from    = CountSource::Fixed;
};

// One unpack stream. Steps are in tiles of this operand; llk-lib converts them to L1 bytes.
struct UnpackPlan
{
    Where to                 = Where::None;
    DataFormat reads         = DataFormat::Invalid; // the L1 format
    DataFormat writes        = DataFormat::Invalid; // the register format
    std::uint32_t face_r_dim = 16;
    std::uint32_t num_faces  = 4;
    std::uint32_t tile_bytes = 0;
    Layout layout            = Layout::Tiled;
    Broadcast broadcast      = Broadcast::None;
    bool transpose_faces     = false; // each face transposed inside itself (the unpacker's haloize mode)
    bool swap_faces          = false; // faces read in the order 0, 2, 1, 3: with transpose_faces, a 32x32 transpose
    std::uint32_t per_tile   = 0;
    std::uint32_t per_run    = 0;
    std::uint32_t per_step   = 0;
    std::uint32_t row_datums = 0; // RowMajor: datums from one L1 row to the next (the row-major tensor's width)
};

// The loop nest over the streams: steps { runs { [held once] tiles_per_run { every streamed operand } } }.
struct UnpackWalk
{
    std::uint32_t steps         = 0;
    std::uint32_t runs          = 0;
    std::uint32_t tiles_per_run = 0;
    Where held                  = Where::None;
    WorkCount steps_of          = WorkCount::Fixed;
    WorkCount runs_of           = WorkCount::Fixed;
    WorkCount tiles_of          = WorkCount::Fixed;
};

struct MathPlan
{
    std::uint32_t math_fidelity = 0;
    bool dest_fp32              = false;
    DataFormat format           = DataFormat::Invalid; // what Dest holds after the op
    bool transpose_faces        = false;
    BinaryOp binary             = BinaryOp::None;
    VecFunction vec             = VecFunction::None;
    VecForm vec_form            = VecForm::Exact;
    VecRegion vec_region        = VecRegion::All;
    bool vec_table              = false; // the function reads a table in L1 on its thread (vec_welford's reciprocals)
    std::uint32_t scale         = 0;
    ReduceOp reduce             = ReduceOp::None;
    bool by_product             = false;
    bool accumulate             = false;
    Broadcast broadcast         = Broadcast::None;
    bool straight_to_dest       = false;         // the unpacker wrote Dest; math only hands off
    Layout dest_layout          = Layout::Tiled; // how the result's rows lie in Dest (tilize: DestRowPairs / DestStrided)
    bool round_nearest_even     = false;         // vec_binary: round an SFPU result to bf16 nearest-even before a 16-bit Dest store
    bool exact_col_bcast        = false;         // copy Col: MOVB2D instead of ELWADD (16-bit Dest)
};

struct PackPlan
{
    DataFormat writes            = DataFormat::Invalid; // the L1 format
    std::uint32_t face_r_dim     = 16;
    std::uint32_t num_faces      = 4;
    std::uint32_t tile_bytes     = 0;
    Relu relu                    = Relu::None;
    std::uint32_t relu_threshold = 0;
    Toggle l1_acc                = Toggle::Off;
    bool untilize                = false;
    DataFormat in_format         = DataFormat::Invalid; // what the packer reads Dest as
    bool dest_fp32               = false;
    bool sum_tiles               = false;
    std::uint32_t dst_row_step   = 0;             // tiles from one dst tile row to the next (a window keeps its parent's)
    std::uint32_t src_tile_rows  = 64;            // Dest rows from one source tile to the next
    std::uint32_t dst_row_bytes  = 0;             // untilize: L1 bytes from one row-major dst row to the next
    std::uint32_t untilize_chunk = 0;             // untilize: 0 one pack per tile row (plain), else fast chunks of up to this many tiles
    Layout src_layout            = Layout::Tiled; // how the Dest tiles lie (tilize's DestRowPairs / DestStrided)
};

struct Plan
{
    UnpackPlan in0;
    UnpackPlan in1;
    UnpackWalk walk;
    MathPlan math;
    PackPlan pack;
    Work work;
};

} // namespace llk
