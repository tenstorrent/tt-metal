// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pieces the DiT fused distributed norms share (dit_rmsnorm_fused.cpp; the layernorm twin can take them as they are).
// Each piece is one step of 1.0's dit_{rms,layer}norm_fused_compute.cpp in LLK 2.0 calls, with 1.0's buffer protocol
// (which buffer is waited, popped, reserved and pushed, and in which order). Specs come from the kernel, at namespace
// scope (the device compilers reject reference variable templates as dependent template arguments, so a piece never
// builds a spec itself: it takes them).
//
//   peek_front_if<S>(buf, when)        peek_front when `when` (an operand only some compile-time forms read).
//   square_sum_streamed<In, Ring, Acc>(in, acc_buf, n_blocks)
//        1.0 RMS PRE: for each streamed block of In (popped after use) x * x, every tile added into one Float32 tile of
//        acc_buf (pack with L1 accumulation: the first tile of the first block overwrites). Pushes the tile.
//   row_sum<Tile, Ring, Out>(src_buf, scaler, out_buf)
//        reduce<Sum> of one tile of src_buf (popped) by the scaler into column 0, packed to one tile of out_buf.
//        Also 1.0's reduce<AVG> with the AVG scaler (the LLK has one row-sum path for both).
//   transpose_tile<Tile, Ring>(src_buf, out_buf)
//        1.0 transpose_tile of one tile of src_buf (popped) to out_buf, through SrcA (copy<{.transpose = true}>).
//   inv_rms(d, scale_bits, eps_bits)   1 / sqrt(d * scale + eps) in place on a Dest tensor (SFPU, math thread);
//   inv_rms(d, eps_bits)               1 / sqrt(d + eps) (the scale already in the reduce's scaler).
//   scale_rows<Ring, Out>(x, inv, out_buf)
//        x * inv with inv's column 0 across every column (1.0 mul_tiles_bcast_cols), packed to out_buf.
//   apply_gamma<Ring, Out>(x, gamma, out_buf)
//        x * gamma with gamma's row 0 down every row (1.0 mul_tiles_bcast_rows of a broadcast weight).
//   rope_rotate<MmIn, MmRing, Rot>(x_buf, trans, rot_buf)
//        x * trans per tile (1.0 matmul_block with rt_dim = the block, ct = kt = 1), x read without popping.
//   rope_finalize<Ring, Out>(x, x_rot, cos, sin, out_buf)
//        x * cos + x_rot * sin in one Dest pass (mul, then mul<{.accumulate}>: one rounding at pack).

#include <cstdint>

#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/transpose.h"
#include "compute_api/vec.h"

namespace llk2_dit_norm
{

inline constexpr llk::pack_modifiers sum_into_one_tile    = llk::pack_modifiers {llk::Relu::None, 0, llk::Toggle::Runtime, false, true};
inline constexpr llk::eltwise_binary_modifiers bcast_col  = llk::eltwise_binary_modifiers {llk::Broadcast::Col, false};
inline constexpr llk::eltwise_binary_modifiers bcast_row  = llk::eltwise_binary_modifiers {llk::Broadcast::Row, false};
inline constexpr llk::eltwise_binary_modifiers plain      = llk::eltwise_binary_modifiers {llk::Broadcast::None, false};
inline constexpr llk::eltwise_binary_modifiers accumulate = llk::eltwise_binary_modifiers {llk::Broadcast::None, true};
inline constexpr llk::reduce_modifiers row_sum_mods       = llk::reduce_modifiers {llk::ReduceKind::Sum};
inline constexpr llk::copy_modifiers transpose_mods       = llk::copy_modifiers {true, llk::Broadcast::None, true};

// Compile-time configured state (spec A1, scope form): the same modifiers with .kept set when Kept (the caller
// configured the op's plan with llk::prepare_* and nothing reconfigured that thread since).
template <bool Kept, class M>
constexpr M kept_if(M m)
{
    m.kept = Kept;
    return m;
}

// peek_front<S>(buf) when `when`, else only the tensor (no wait): a resident operand only some forms read.
template <const auto& S, class Buf>
inline llk::Tensor<llk::spec_object<llk::with_owner(S, llk::Thread::Unpack, llk::Exu::Unpacker)>> peek_front_if(Buf& buf, const bool when)
{
    if (when)
    {
        buf.wait_front(llk::pages_of<S>);
    }
    return llk::Tensor<llk::spec_object<llk::with_owner(S, llk::Thread::Unpack, llk::Exu::Unpacker)>>(llk::read_address(buf));
}

template <const auto& In, class Ring, const auto& Acc, bool Kept = false, class InBuf, class AccBuf>
inline void square_sum_streamed(InBuf& in, AccBuf& acc_buf, const std::uint32_t n_blocks)
{
    auto acc = llk::reserve_back<Acc>(acc_buf);
    for (std::uint32_t b = 0; b < n_blocks; ++b)
    {
        auto x  = llk::wait_front<In>(in);
        auto sq = llk::mul<kept_if<Kept>(plain)>(x, x, llk::reserve_back<Ring>());
        llk::pack<kept_if<Kept>(sum_into_one_tile)>(sq, acc, b != 0);
        llk::release(sq);
        llk::release(x);
    }
    llk::release(acc);
}

template <const auto& Tile, class Ring, const auto& Out, class SrcBuf, class Scaler, class OutBuf>
inline void row_sum(SrcBuf& src_buf, const Scaler& scaler, OutBuf& out_buf)
{
    auto s = llk::wait_front<Tile>(src_buf);
    auto r = llk::reduce<row_sum_mods>(s, scaler, llk::reserve_back<Ring>());
    llk::release(s);
    auto o = llk::reserve_back<Out>(out_buf);
    llk::pack(r, o);
    llk::release(o);
    llk::release(r);
}

template <const auto& Tile, class Ring, class SrcBuf, class OutBuf>
inline void transpose_tile(SrcBuf& src_buf, OutBuf& out_buf)
{
    auto s = llk::wait_front<Tile>(src_buf);
    auto o = llk::reserve_back<Tile>(out_buf);
    auto t = llk::copy<transpose_mods>(s, llk::reserve_back<Ring>());
    llk::pack(t, o);
    llk::release(t);
    llk::release(o);
    llk::release(s);
}

template <class D>
inline auto inv_rms(const D& d, const std::uint32_t scale_bits, const std::uint32_t eps_bits)
{
    return llk::vec_rsqrt(llk::vec_add_scalar(llk::vec_mul_scalar(d, scale_bits), eps_bits));
}

template <class D>
inline auto inv_rms(const D& d, const std::uint32_t eps_bits)
{
    return llk::vec_rsqrt(llk::vec_add_scalar(d, eps_bits));
}

template <class Ring, const auto& Out, bool MathKept = false, bool PackKept = false, class X, class Inv, class OutBuf>
inline void scale_rows(const X& x, const Inv& inv, OutBuf& out_buf)
{
    auto y = llk::mul<kept_if<MathKept>(bcast_col)>(x, inv, llk::reserve_back<Ring>());
    auto o = llk::reserve_back<Out>(out_buf);
    llk::pack<kept_if<PackKept>(llk::pack_modifiers {})>(y, o);
    llk::release(o);
    llk::release(y);
}

template <class Ring, const auto& Out, bool MathKept = false, bool PackKept = false, class X, class Gamma, class OutBuf>
inline void apply_gamma(const X& x, const Gamma& gamma, OutBuf& out_buf)
{
    auto y = llk::mul<kept_if<MathKept>(bcast_row)>(x, gamma, llk::reserve_back<Ring>());
    auto o = llk::reserve_back<Out>(out_buf);
    llk::pack<kept_if<PackKept>(llk::pack_modifiers {})>(y, o);
    llk::release(o);
    llk::release(y);
}

template <const auto& MmIn, class MmRing, const auto& Rot, class XBuf, class Trans, class RotBuf>
inline void rope_rotate(XBuf& x_buf, const Trans& trans, RotBuf& rot_buf)
{
    auto x = llk::peek_front<MmIn>(x_buf);
    auto y = llk::matmul(x, trans, llk::reserve_back<MmRing>());
    auto o = llk::reserve_back<Rot>(rot_buf);
    llk::pack(y, o);
    llk::release(o);
    llk::release(y);
}

template <class Ring, const auto& Out, class X, class XRot, class Cos, class Sin, class OutBuf>
inline void rope_finalize(const X& x, const XRot& x_rot, const Cos& cos, const Sin& sin, OutBuf& out_buf)
{
    auto xc = llk::mul<plain>(x, cos, llk::reserve_back<Ring>());
    auto y  = llk::mul<accumulate>(x_rot, sin, xc);
    auto o  = llk::reserve_back<Out>(out_buf);
    llk::pack(y, o);
    llk::release(o);
    llk::release(y);
}

} // namespace llk2_dit_norm
