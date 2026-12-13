// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The form of an op: one modifier struct per op, passed to the Compute API as a template argument. The base holds
// the shared vocabulary and pack's modifiers; each op item adds its own struct.

#include <cstdint>

namespace llk
{

// A feature that is off, on, or decided per call at run time (accepts treats Runtime as possibly on).
enum class Toggle : std::uint8_t
{
    Off,
    On,
    Runtime
};

enum class Broadcast : std::uint8_t
{
    None,
    Row,
    Col,
    Scalar
};

// The packer's ReLU, as 1.0's ReluType: zero below 0, zero below a threshold, clamp above a threshold.
enum class Relu : std::uint8_t
{
    None         = 0,
    Zero         = 1,
    MinThreshold = 2,
    MaxThreshold = 3
};

struct pack_modifiers
{
    Relu relu                    = Relu::None;
    std::uint32_t relu_threshold = 0; // the threshold's bits in the Dest format (16 bits), for the threshold forms
    Toggle l1_acc                = Toggle::Off;
    bool untilize                = false; // Dest tiles -> row-major L1 rows (dst a row-major tensor), as pack_untilize_dest
    bool sum_tiles               = false; // add every Dest tile into the one L1 tile of dst
    // Compile-time configured state (spec A1, scope form): the calling thread still holds this call's
    // configuration (an llk::prepare_* or an earlier call of the same plan, nothing configuring the unit since).
    bool kept = false;
};

// add, sub and mul: one family, one modifier struct (compute_api/eltwise_binary.h).
struct eltwise_binary_modifiers
{
    Broadcast bcast = Broadcast::None; // how in1 spreads over in0: Row (its row 0), Col (its column 0), Scalar ([0, 0])
    bool accumulate = false;           // mul only: acc += in0 * in1 (acc keeps what an earlier op wrote there)
    // Compile-time configured state (spec A1, scope form): the calling thread still holds this call's
    // configuration (an llk::prepare_* or an earlier call of the same plan, nothing configuring the unit since).
    bool kept = false;
};

using add_modifiers = eltwise_binary_modifiers;
using sub_modifiers = eltwise_binary_modifiers;
using mul_modifiers = eltwise_binary_modifiers;

// matmul: y = acc + in0 * in1, every K step.
struct matmul_modifiers
{
    // Use each in1 tile transposed (the unpacker transposes inside each face, math swaps faces 1 and 2), as in
    // Q K^T; the tile grid and the walk do not change.
    bool transpose_in1 = false;
    // Add into acc, the FPU's MVMUL form. Not ported: false, a matmul that overwrites acc.
    bool accumulate = true;
    // LoFi (one fidelity phase) whatever the kernel's math fidelity: a numerics change, only for ops held to an
    // op-level accuracy bound (spec-delta.md B1). Default: the kernel's fidelity.
    bool low_fidelity = false;
    // Compile-time configured state (spec A1, scope form): the calling thread still holds this call's
    // configuration (an earlier call of the same plan, nothing configuring the unit since).
    bool kept = false;
};

// copy(src, acc): L1 tiles -> Dest. At most one of .transpose and .bcast.
struct copy_modifiers
{
    bool transpose  = false;           // width-height transpose of each tile (1.0's transpose_wh_tile)
    Broadcast bcast = Broadcast::None; // spread each tile's row 0 (Row), column 0 (Col) or first datum (Scalar)
                                       // over that tile (1.0's unary_bcast)
    // Plain copy of a 32-bit format with a 32-bit Dest: straight to Dest (the spec's rule, 1.0's UnpackToDestFp32),
    // or with false through SrcA as Tf32 (1.0's Default unpack mode). Transpose and bcast always go through Src.
    bool straight = true;
    // Col with a 16-bit Dest: move with MOVB2D (4 rows per op), which keeps a -0.0 or NaN column value, instead of
    // ELWADD's 0 + x (1.0's unary_bcast_init<COL, .., exact_col_bcast = true>). Refused with any other bcast and
    // with a 32-bit Dest (1.0 uses ELWADD there whatever the flag, so the exact form does not exist).
    bool exact_col = false;
    // Compile-time configured state (spec A1, scope form): the calling thread still holds this call's
    // configuration (an llk::prepare_* or an earlier call of the same plan, nothing configuring the unit since).
    bool kept = false;
};

enum class ReduceKind : std::uint8_t
{
    Max,
    Sum
};

// reduce(in, scaler, [seed,] acc): each row of in pooled (max) or summed, times the scaler, into column 0 of acc.
struct reduce_modifiers
{
    ReduceKind kind = ReduceKind::Sum;
};

// tilize(src_rows, acc): row-major L1 rows -> Dest tiles. The plan follows the formats as 1.0's kernel_lib picks
// it (Float16_b, 2..4 tiles: the fast plan; otherwise the exact one); .exact keeps the exact plan for a kernel that
// calls 1.0's tilize_block itself (the VAE layernorm, permute).
struct tilize_modifiers
{
    bool exact = false;
};

// The base's name for the plain copy (compute_api/datacopy.h): datacopy<M> is copy<{.straight = M.straight}>.
struct datacopy_modifiers
{
    // Go straight to Dest when the spec's rule allows (32-bit format, 32-bit Dest). false keeps 1.0's Default
    // path through SrcA, where a Float32 input is Tf32 in SrcA.
    bool straight = true;
};

// transpose_dest(d): each tile of a Dest tensor transposed in place. No modifiers yet (1.0's inner-face-only form,
// transpose_of_faces = false, is not ported).
struct transpose_modifiers
{
};

// untilize(src, dst): L1 tiles -> row-major L1 rows, through Dest.
struct untilize_modifiers
{
    // Allow the fast plan (2/3/4-tile chunks laid out in Dest for four-interface packs; 1.0's fast_untilize) where
    // it applies: Float16_b in and out, at least 2 tiles wide. false: always the plain plan (1.0's pack_untilize).
    bool fast = true;
    // As copy's: a 32-bit format with a 32-bit Dest goes straight to Dest (1.0's UnpackToDestFp32), or through SrcA.
    bool straight = true;
};

} // namespace llk
