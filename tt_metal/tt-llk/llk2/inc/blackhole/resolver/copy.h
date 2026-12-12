// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// copy: L1 tiles -> Dest, each tile as it is, transposed, or with one row / column / datum broadcast over it.
//   accepts  src in L1, contiguous, 32x32 tiles; a float format (UInt16 with a 16-bit Dest, plain or transposed);
//            at most one of .transpose and .bcast
//   options  straight to Dest when the format is 32-bit, Dest is 32-bit, .straight and neither .transpose nor
//            .bcast (the spec's rule): the unpacker writes Dest, math only hands off. .bcast: src -> SrcB and the FPU
//            broadcasts it (MOVB2D, or ELWADD for Col and for Scalar with a 32-bit Dest). Otherwise src -> SrcA and
//            the FPU moves it (MOVA2D, ELWADD with a 32-bit Dest). .exact_col (Col, 16-bit Dest): MOVB2D 4 rows per op.
//   work     src's tiles, all compile time; Dest gets src's tile grid
//   plan     one stream (SrcA, SrcB or Dest), tiles_per_run = every tile. .transpose: the unpacker transposes inside
//            each face and reads the faces in the order 0, 2, 1, 3, as 1.0's unpack_A does (the face swap the spec
//            puts in math is done by the unpacker's Z walk, so math is the plain move).
//
// Broadcast is per tile: Dest tile i is src tile i with its row 0 (Row), column 0 (Col) or datum 0 (Scalar)
// spread over the tile, as 1.0's unary_bcast. The spec-feedback design ([1, C] src over an [R, C] acc) needs
// multi-run unpack walks; every traced call broadcasts one tile into one tile.
//
// Not ported: a window as src; a run-time size; integer formats other than UInt16 (16-bit Dest, no bcast);
// a 32-bit transpose or broadcast at full width (1.0 does those from Dest with UnpackToDestFp32: transpose_dest,
// MOVD2B; no traced kernel uses them); partial faces.

#include "kernel_settings.h"
#include "resolver/formats.h"
#include "resolver/modifiers.h"
#include "resolver/plan.h"
#include "resolver/resolver.h"

namespace llk
{

// A plain copy of a 32-bit float format with a 32-bit Dest goes straight to Dest unless .straight is off.
constexpr bool copy_straight(const Spec& in0, const copy_modifiers& m, const KernelSettings& k)
{
    return m.straight && !m.transpose && m.bcast == Broadcast::None && is_32bit_format(in0.format) && !is_integer_format(in0.format) && k.dest_fp32;
}

// What Dest holds after the copy: the L1 format itself (straight, UInt16), else the float format of the Dest mode.
constexpr DataFormat copy_dest_format(const Spec& in0, const copy_modifiers& m, const KernelSettings& k)
{
    if (copy_straight(in0, m, k) || is_integer_format(in0.format))
    {
        return in0.format;
    }
    return dest_float_format(in0.format, k.dest_fp32);
}

namespace copy_detail
{

constexpr bool float_ok(const Spec& in0, const copy_modifiers& m, const KernelSettings& k)
{
    return !is_integer_format(in0.format) && (copy_straight(in0, m, k) || src_register_format(in0.format, k.dest_fp32) != DataFormat::Invalid);
}

constexpr bool uint16_ok(const Spec& in0, const copy_modifiers& m)
{
    return in0.format == DataFormat::UInt16 && m.bcast == Broadcast::None;
}

} // namespace copy_detail

constexpr Accepts copy_accepts(const Spec& in0, const Spec&, const copy_modifiers& m, const KernelSettings& k)
{
    Accepts a;
    a.storage   = is_l1(in0);
    a.tiles     = has_default_tiles(in0.shape);
    a.layout    = is_contiguous(in0) && in0.layout == Layout::Tiled;
    a.formats   = copy_detail::float_ok(in0, m, k) || copy_detail::uint16_ok(in0, m);
    a.modifiers = !(m.transpose && m.bcast != Broadcast::None) && (!m.exact_col || m.bcast == Broadcast::Col);
    a.dest_mode = (in0.format != DataFormat::UInt16 || !k.dest_fp32) && (!m.exact_col || !k.dest_fp32); // exact_col: 16-bit Dest
    a.runtime   = !has_runtime_size(in0);
    return a;
}

constexpr OpConfig copy_options(const Spec& in0, const Spec&, const copy_modifiers& m, const KernelSettings& k)
{
    const DataFormat reg = src_register_format(in0.format, k.dest_fp32);
    OpConfig c {};
    if (copy_straight(in0, m, k))
    {
        c.in0 = OperandRep {Where::Dest, in0.format};
    }
    else
    {
        c.in0 = OperandRep {m.bcast != Broadcast::None ? Where::SrcB : Where::SrcA, reg};
    }
    c.in1           = OperandRep {};
    c.math_fidelity = 0; // no multiply phases
    c.result        = laid_out(in0.shape.sizes, copy_dest_format(in0, m, k), Storage::Dest);
    return c;
}

constexpr Work copy_work(const Spec& in0, const Spec&, const OpConfig&)
{
    Work w {};
    w.tile_rows  = in0.shape.sizes[TileY];
    w.tile_cols  = in0.shape.sizes[TileX];
    w.k_tiles    = 1;
    w.face_r_dim = in0.shape.sizes[DatumY];
    w.num_faces  = faces_per_tile(in0.shape);
    return w;
}

constexpr Plan copy_plan(const Spec& in0, const Spec&, const copy_modifiers& m, const OpConfig& c, const Work& w)
{
    Plan p {};
    p.work                  = w;
    p.in0.to                = c.in0.where;
    p.in0.reads             = in0.format;
    p.in0.writes            = c.in0.format;
    p.in0.face_r_dim        = w.face_r_dim;
    p.in0.num_faces         = w.num_faces;
    p.in0.tile_bytes        = tile_bytes(in0);
    p.in0.broadcast         = m.bcast;
    p.in0.transpose_faces   = m.transpose;
    p.in0.swap_faces        = m.transpose;
    p.in0.per_tile          = 1;
    p.walk.steps            = 1;
    p.walk.runs             = 1;
    p.walk.tiles_per_run    = w.tile_rows * w.tile_cols;
    p.walk.tiles_of         = WorkCount::RowsTimesCols;
    p.math.dest_fp32        = kernel_settings.dest_fp32;
    p.math.format           = c.result.format;
    p.math.broadcast        = m.bcast;
    p.math.straight_to_dest = c.in0.where == Where::Dest;
    p.math.exact_col_bcast  = m.exact_col; // accepted only with Col and a 16-bit Dest
    return p;
}

inline constexpr OpApi<copy_modifiers> copy_op {&copy_accepts, &copy_options, &copy_work, &copy_plan};

} // namespace llk
