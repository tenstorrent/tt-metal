// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-* one-Dest-operand functions (CONTRACT.md §6): copy L1 -> Dest, llk::vec_<fn><mods>(acc[, scalars]) in
// place, pack. LT_BLOCKS blocks of LT_TILES tiles (one tile row each). LT_FN (llk1_ref_sfpu_ops.h FN_*) picks the function,
// LT_MODE its variant (vec_round: 0 Floor 1 Ceil 2 Trunc 3 Nearest), LT_P0..LT_P2 its run-time scalars (FP32 / integer bit
// patterns), LT_CT_SCALAR = 1 passes LT_P0 as llk::ct<LT_P0> instead of a run-time std::uint32_t (scalar ops, vec_fill).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile, <fn>_tile_init + <fn>_tile(idst, ...) on math (LT_THREAD 0) or the
//                     *_tile_pack forms on pack after tile_regs_wait (LT_THREAD 1), pack_tile
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy, llk::vec_<fn> on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::vec_<fn>, Dest ring, llk::pack
//
// LT_REGION: 0 All (VectorMode::RC), 1 TopFaces (R), 2 LeftFaces (C). LT_THREAD: 0 Math, 1 Pack.

#include <cstdint>

#include "llk1_ref_sfpu_ops.h" // llk1_ref.h, params.h: formats, LT_TILES, LT_BLOCKS, LT_FN, LT_MODE, LT_P0..LT_P2, LT_REGION, LT_THREAD

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr bool int_format       = in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16;
constexpr DataFormat acc_format = int_format ? in_format : llk::kernel_dest_format == DataFormat::Float32 ? DataFormat::Float32 : DataFormat::Float16_b;

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, LT_TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, LT_TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, LT_TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::vec_modifiers mods {
    .region      = LT_REGION == 0   ? llk::VecRegion::All
                   : LT_REGION == 1 ? llk::VecRegion::TopFaces
                                    : llk::VecRegion::LeftFaces,
    .thread      = LT_THREAD == 0 ? llk::Thread::Math : llk::Thread::Pack,
    .input_scale = LT_FN == FN_EXP ? LT_P0 : llk::vec_fp32_one,
    .round       = LT_MODE == 0   ? llk::RoundMode::Floor
                   : LT_MODE == 1 ? llk::RoundMode::Ceil
                   : LT_MODE == 2 ? llk::RoundMode::Trunc
                                  : llk::RoundMode::Nearest};

template <class A>
inline auto vec_fn(const A& acc)
{
#if LT_CT_SCALAR
    constexpr llk::ct<LT_P0> s0 {};
#else
    const std::uint32_t s0 = LT_P0;
#endif
#if LT_FN == FN_RSQRT
    return llk::vec_rsqrt<mods>(acc);
#elif LT_FN == FN_EXP
    return llk::vec_exp<mods>(acc);
#elif LT_FN == FN_SIGMOID
    return llk::vec_sigmoid<mods>(acc);
#elif LT_FN == FN_RECIP
    return llk::vec_recip<mods>(acc);
#elif LT_FN == FN_SILU
    return llk::vec_silu<mods>(acc);
#elif LT_FN == FN_FILL
    return llk::vec_fill<mods>(acc, s0);
#elif LT_FN == FN_SOFTPLUS
    return llk::vec_softplus<mods>(acc, s0, LT_P1, LT_P2);
#elif LT_FN == FN_ROUND
#if LT_MODE == 3
    return llk::vec_round<mods>(acc, s0);
#else
    (void)s0;
    return llk::vec_round<mods>(acc);
#endif
#elif LT_FN == FN_SQUARE
    return llk::vec_square<mods>(acc);
#elif LT_FN == FN_NEGATIVE
    return llk::vec_negative<mods>(acc);
#elif LT_FN == FN_ABS
    return llk::vec_abs<mods>(acc);
#elif LT_FN == FN_MUL_SCALAR
    return llk::vec_mul<mods>(acc, s0);
#elif LT_FN == FN_ADD_SCALAR
    return llk::vec_add<mods>(acc, s0);
#elif LT_FN == FN_SUB_SCALAR
    return llk::vec_sub<mods>(acc, s0);
#elif LT_FN == FN_MAX_SCALAR
    return llk::vec_max<mods>(acc, s0);
#elif LT_FN == FN_MIN_SCALAR
    return llk::vec_min<mods>(acc, s0);
#else
#error "LT_FN has no LLK 2.0 form (FN_EXP_APPROX is an LLK1-only envelope reference)"
#endif
}
#endif

constexpr llk1_ref::SfpuThread sfpu_thread = LT_THREAD == 0 ? llk1_ref::SfpuThread::Math : llk1_ref::SfpuThread::Pack;
constexpr ckernel::VectorMode vector_mode  = LT_REGION == 0 ? ckernel::VectorMode::RC : LT_REGION == 1 ? ckernel::VectorMode::R : ckernel::VectorMode::C;

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < LT_BLOCKS; ++b)
    {
        const auto x   = llk::Tensor<src_spec>(params.buffer_A[b * LT_TILES]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * LT_TILES]);
        const auto y   = vec_fn(llk::copy(x, llk::reserve_back<AccRing>()));
        llk::pack(y, out);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
#if LLK2_TEST_IMPL == 0
    if constexpr (sfpu_thread == llk1_ref::SfpuThread::Pack)
    {
        llk1_ref::unary_pack_init<LT_FN>();
    }
#endif
    for (std::uint32_t b = 0; b < LT_BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        for (std::uint32_t t = 0; t < LT_TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * LT_TILES + t], t);
        }
        llk1_ref::copy_done();
        if constexpr (sfpu_thread == llk1_ref::SfpuThread::Math)
        {
#if LLK2_TEST_IMPL == 0
            llk1_ref::unary_init<LT_FN, LT_MODE, (LT_FN == FN_EXP ? LT_P0 : 0x3F800000u)>();
            for (std::uint32_t t = 0; t < LT_TILES; ++t)
            {
                llk1_ref::unary<LT_FN, LT_MODE>(t, vector_mode, LT_P0, LT_P1, LT_P2);
            }
#else
            vec_fn(llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
#endif
        }
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        if constexpr (sfpu_thread == llk1_ref::SfpuThread::Pack)
        {
#if LLK2_TEST_IMPL == 0
            for (std::uint32_t t = 0; t < LT_TILES; ++t)
            {
                llk1_ref::unary_pack<LT_FN>(t, vector_mode);
            }
#else
            vec_fn(llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
#endif
            llk1_ref::pack_wait_sfpu();
        }
        for (std::uint32_t t = 0; t < LT_TILES; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[b * LT_TILES + t]);
        }
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
