// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/normalization/softmax/device/kernels/attention/compute/softmax.cpp for
// its traced variant (the text encoder's fp32 attention softmax: numeric-stable, no scale / mask, no padding, Float32
// input with a 32-bit Dest: FP32_SFPU_PRE_EXP and FP32_SFPU_POST_EXP), selected by SoftmaxDeviceOperation's
// attention-optimized factory (softmax_program_factory_attention_optimized.cpp) behind the LLK 2.0 switch. Same DFBs
// (in0, max_scaler, sum_scaler, mask_padded, out0, exps, recip_sum_exps, max), named compile-time arg (in0_t), runtime
// args (num_rows, Ht, Wt, blk, start_ht) and defines as the 1.0 kernel; the factory adds LLK2_DEST_FP32 and
// LLK2_MATH_FIDELITY. Formats come from the DFB binding tokens.
//
// Ported: the traced form only. The factory selects this kernel only when the row is a whole number of blocks and
// in0 holds exactly one row (Wt == in0_t, Wt % blk == 0, blk == 4: no fifo realignment pads), and keeps 1.0 for
// every other form, which then prints LLK2_SWITCH_MISS.
//
// Per row of Wt tiles, as 1.0 (every operand Float32 straight to Dest, the factory's UnpackToDest; the reduces are
// 1.0's Accurate fp32 SFPU path: a cross-tile fold on the SFPU, then the in-tile row reduce):
//   max  = row max of x      (x0 seeds Dest 0; binary max of x1, x2, ... in order; vec_reduce<Max>)
//   exps = exp(x - max)      (groups of 3 tiles from the start of the row, the max in Dest 3, column bcast)
//   recip = 1 / row sum of exps   (fold by vec_add in tile order, vec_reduce<Sum>, vec_recip: 1.0's precise fp32 form)
//   out  = exps * recip      (per block of 4: groups of 3 and 1, the recip in Dest 3, column bcast)
// The scalers are waited once and popped at the end (the SFPU reduces do not read them, as 1.0's Accurate path).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"
#include "compute_api/vec_binary.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if !defined(NUMERIC_STABLE) || defined(FUSED_SCALE_MASK) || defined(MASK_PADDED_DATA) || defined(CAUSAL_MASK) || !defined(FP32_SFPU_PRE_EXP) || \
    !defined(FP32_SFPU_POST_EXP)
#error "softmax 2.0: only the numeric-stable fp32 SFPU form without scale, mask or padding is ported"
#endif
#if EXP_APPROX
#error "softmax 2.0: exact exp only (EXP_APPROX = 0)"
#endif

namespace
{

constexpr std::uint32_t Wt  = get_arg(args::in0_t); // the factory selects this kernel only with Wt == in0_t
constexpr std::uint32_t blk = 4;                    // and blk == 4 (fp32 Dest), Wt % blk == 0
static_assert(Wt >= 2 && Wt % blk == 0, "softmax 2.0: a row of whole blocks of 4, at least two tiles");

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr const llk::Spec& in_row       = llk::l1_spec<32, 32 * Wt, format_of(dfb::in0)>;
constexpr const llk::Spec& exps_row     = llk::l1_spec<32, 32 * Wt, format_of(dfb::exps)>;
constexpr const llk::Spec& max_tile     = llk::l1_spec<32, 32, format_of(dfb::max)>;
constexpr const llk::Spec& recip_tile   = llk::l1_spec<32, 32, format_of(dfb::recip_sum_exps)>;
constexpr const llk::Spec& max_scaler_t = llk::l1_spec<32, 32, format_of(dfb::max_scaler)>;
constexpr const llk::Spec& sum_scaler_t = llk::l1_spec<32, 32, format_of(dfb::sum_scaler)>;
// Group specs at namespace scope (the device compilers reject a reference variable template as a dependent template
// argument): exps in groups of 3 and the row's tail, out in groups of 3 and 1.
constexpr std::uint32_t exp_tail     = Wt % 3;
constexpr const llk::Spec& exps_3    = llk::l1_spec<32, 32 * 3, format_of(dfb::exps)>;
constexpr const llk::Spec& exps_tail = llk::l1_spec<32, 32 * (exp_tail == 0 ? 1 : exp_tail), format_of(dfb::exps)>;
constexpr const llk::Spec& out_3     = llk::l1_spec<32, 32 * 3, format_of(dfb::out0)>;
constexpr const llk::Spec& out_1     = llk::l1_spec<32, 32 * 1, format_of(dfb::out0)>;

constexpr llk::DataFormat dest_format = llk::kernel_dest_format;
static_assert(dest_format == llk::DataFormat::Float32, "softmax 2.0: a 32-bit Dest (fp32_dest_acc_en)");
static_assert(
    llk::copy_dest_format(in_row, llk::copy_modifiers {}, llk::kernel_settings) == dest_format &&
        llk::copy_dest_format(exps_row, llk::copy_modifiers {}, llk::kernel_settings) == dest_format &&
        llk::copy_dest_format(max_tile, llk::copy_modifiers {}, llk::kernel_settings) == dest_format &&
        llk::copy_dest_format(recip_tile, llk::copy_modifiers {}, llk::kernel_settings) == dest_format,
    "softmax 2.0: Float32 operands straight to Dest (1.0's UnpackToDest)");

// One Dest section of 4 tiles: 3 working tiles and the broadcast operand in tile 3 (1.0's DEST_AUTO_LIMIT - 1).
constexpr std::uint32_t work = 3;
using Ring                   = llk::DestRing<llk::dst_spec<32, 32 * (work + 1), dest_format>>;

constexpr llk::vec_binary_modifiers bcast_col {.bcast = llk::Broadcast::Col};
constexpr llk::reduce_modifiers row_max {llk::ReduceKind::Max};
constexpr llk::reduce_modifiers row_sum {llk::ReduceKind::Sum};

// Fold tiles [start, start + N) of src into acc (Dest tile 0), each through Dest tiles 1..N, in tile order.
template <bool Sum, std::uint32_t N, class Src, class D, class Acc>
inline void fold(const Src& src, const std::uint32_t start, const D& d, const Acc& acc)
{
    const auto w = llk::copy(llk::cols<N>(src, start), llk::cols<N>(d, 1));
    if constexpr (Sum)
    {
#ifdef LLK2_TEST_FOLD_ORDER
        // Test-only negative control (compare cases negk_*): the group's tiles summed in reverse order, a rounding-level
        // change that only a bit-exact verdict catches. Never defined in a real build.
        if constexpr (N > 2)
        {
            llk::vec_add(acc, llk::tile(w, 2));
        }
        if constexpr (N > 1)
        {
            llk::vec_add(acc, llk::tile(w, 1));
        }
        llk::vec_add(acc, llk::tile(w, 0));
#else
        llk::vec_add(acc, llk::tile(w, 0));
        if constexpr (N > 1)
        {
            llk::vec_add(acc, llk::tile(w, 1));
        }
        if constexpr (N > 2)
        {
            llk::vec_add(acc, llk::tile(w, 2));
        }
#endif
    }
    else
    {
        llk::vec_max(acc, llk::tile(w, 0));
        if constexpr (N > 1)
        {
            llk::vec_max(acc, llk::tile(w, 1));
        }
        if constexpr (N > 2)
        {
            llk::vec_max(acc, llk::tile(w, 2));
        }
    }
}

// The row's max (Sum = false) or sum of src in Dest tile 0 of d, reduced in-tile into column 0; returns that tile.
template <bool Sum, class Src, class D>
inline auto row_reduce(const Src& src, const D& d)
{
    // x0 seeds tile 0; the first fold makes it the SFPU's (the type the following folds keep).
    const auto x0                  = llk::copy(llk::cols<1>(src, 0), llk::tile(d, 0));
    const auto w                   = llk::copy(llk::cols<1>(src, 1), llk::tile(d, 1));
    const auto acc                 = Sum ? llk::vec_add(x0, w) : llk::vec_max(x0, w);
    constexpr std::uint32_t rest   = Wt - 2;
    constexpr std::uint32_t groups = rest / work;
    constexpr std::uint32_t tail   = rest % work;
    for (std::uint32_t g = 0; g < groups; ++g)
    {
        fold<Sum, work>(src, 2 + g * work, d, acc);
    }
    if constexpr (tail != 0)
    {
        fold<Sum, tail>(src, 2 + groups * work, d, acc);
    }
    return llk::vec_reduce<Sum ? row_sum : row_max>(acc);
}

// exps[start, start + N) = exp(x - max).
template <const auto& O, std::uint32_t N, class X, class M>
inline void exp_group(const X& x, const std::uint32_t start, const M& mx, DataflowBuffer& exps)
{
    auto d       = llk::reserve_back<Ring>();
    const auto y = llk::copy(llk::cols<N>(x, start), llk::cols<N>(d, 0));
    const auto m = llk::copy(mx, llk::tile(d, work));
    const auto z = llk::vec_exp(llk::vec_sub<bcast_col>(y, m));
    auto o       = llk::reserve_back<O>(exps);
    llk::pack(z, o);
    llk::release(o);
    llk::release(d);
}

// out = exps[start, start + N) * recip.
template <const auto& O, std::uint32_t N, class E, class R>
inline void scale_group(const E& e, const std::uint32_t start, const R& r, DataflowBuffer& out0)
{
    auto d       = llk::reserve_back<Ring>();
    const auto y = llk::copy(llk::cols<N>(e, start), llk::cols<N>(d, 0));
    const auto s = llk::copy(r, llk::tile(d, work));
    const auto z = llk::vec_mul<bcast_col>(y, s);
    auto o       = llk::reserve_back<O>(out0);
    llk::pack(z, o);
    llk::release(o);
    llk::release(d);
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t NCHt = get_arg(args::num_rows);

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer max_scaler(dfb::max_scaler);
    DataflowBuffer sum_scaler(dfb::sum_scaler);
    DataflowBuffer out0(dfb::out0);
    DataflowBuffer exps(dfb::exps);
    DataflowBuffer recip_sum_exps(dfb::recip_sum_exps);
    DataflowBuffer max_buf(dfb::max);

    // From the reader, held for the whole kernel (the SFPU reduces do not read them).
    llk::peek_front<max_scaler_t>(max_scaler);
    llk::peek_front<sum_scaler_t>(sum_scaler);

    for (std::uint32_t ncht = 0; ncht < NCHt; ++ncht)
    {
        auto x = llk::wait_front<in_row>(in0);

        // max = row max of x.
        {
            auto d       = llk::reserve_back<Ring>();
            const auto r = row_reduce<false>(x, d);
            auto o       = llk::reserve_back<max_tile>(max_buf);
            llk::pack(r, o);
            llk::release(o);
            llk::release(d);
        }

        // exps = exp(x - max), in groups of 3 from the start of the row.
        {
            auto mx                        = llk::wait_front<max_tile>(max_buf);
            constexpr std::uint32_t groups = Wt / work;
            for (std::uint32_t g = 0; g < groups; ++g)
            {
                exp_group<exps_3, work>(x, g * work, mx, exps);
            }
            if constexpr (exp_tail != 0)
            {
                exp_group<exps_tail, exp_tail>(x, groups * work, mx, exps);
            }
            llk::release(x);
            llk::release(mx);
        }

        auto e = llk::wait_front<exps_row>(exps);

        // recip = 1 / row sum of exps.
        {
            auto d       = llk::reserve_back<Ring>();
            const auto s = llk::vec_recip(row_reduce<true>(e, d));
            auto o       = llk::reserve_back<recip_tile>(recip_sum_exps);
            llk::pack(s, o);
            llk::release(o);
            llk::release(d);
        }

        // out = exps * recip, per block of 4 in groups of 3 and 1.
        {
            auto r = llk::wait_front<recip_tile>(recip_sum_exps);
            for (std::uint32_t b = 0; b < Wt; b += blk)
            {
                scale_group<out_3, work>(e, b, r, out0);
                scale_group<out_1, blk - work>(e, b + work, r, out0);
            }
            llk::release(r);
        }
        llk::release(e);
    }

    llk::pop_front<max_scaler_t>(max_scaler);
    llk::pop_front<sum_scaler_t>(sum_scaler);
}
