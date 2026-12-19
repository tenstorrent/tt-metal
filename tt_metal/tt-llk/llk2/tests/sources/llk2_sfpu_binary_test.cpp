// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-* two-Dest-operand functions (CONTRACT.md §6, D-09 form): copy A and B L1 -> Dest, llk::vec_<fn><mods>(acc,
// other) in place (acc = acc fn other), pack acc. LT_BLOCKS blocks of LT_TILES tiles; per block A goes to Dest tiles
// 0..LT_TILES-1 (acc), B to LT_TILES..2*LT_TILES-1 (other). LT_FN = BFN_* (llk1_ref_sfpu_ops.h); LT_CMP for vec_compare:
// 0 Eq 1 Ne 2 Lt 3 Gt 4 Le 5 Ge.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile x 2*LT_TILES, <fn>_tile_init + <fn>_tile(t, LT_TILES+t, t)
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copies, llk::vec_<fn> on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy x 2, llk::vec_<fn>, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu_ops.h" // llk1_ref.h, params.h: formats, LT_TILES, LT_BLOCKS, LT_FN, LT_CMP, LLK2_TEST_IMPL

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

inline constexpr auto& src_spec               = llk::l1_spec<llk::default_tile_dim, LT_TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec               = llk::l1_spec<llk::default_tile_dim, LT_TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec               = llk::dst_spec<llk::default_tile_dim, LT_TILES * llk::default_tile_dim, acc_format>;
inline constexpr std::uint32_t tile_dest_rows = 64; // one 32x32 tile in Dest rows of 16 datums
inline constexpr llk::vec_modifiers mods {
    .compare = LT_CMP == 0   ? llk::CompareOp::Eq
               : LT_CMP == 1 ? llk::CompareOp::Ne
               : LT_CMP == 2 ? llk::CompareOp::Lt
               : LT_CMP == 3 ? llk::CompareOp::Gt
               : LT_CMP == 4 ? llk::CompareOp::Le
                             : llk::CompareOp::Ge};

template <class A, class O>
inline auto vec_fn(const A& acc, const O& other)
{
#if LT_FN == BFN_ADD
    return llk::vec_add(acc, other);
#elif LT_FN == BFN_SUB
    return llk::vec_sub(acc, other);
#elif LT_FN == BFN_MUL
    return llk::vec_mul(acc, other);
#elif LT_FN == BFN_MAX
    return llk::vec_max(acc, other);
#elif LT_FN == BFN_MIN
    return llk::vec_min(acc, other);
#else
    return llk::vec_compare<mods>(acc, other);
#endif
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < LT_BLOCKS; ++b)
    {
        const auto a = llk::copy(llk::Tensor<src_spec>(params.buffer_A[b * LT_TILES]), llk::reserve_back<AccRing>());
        const auto o = llk::copy(llk::Tensor<src_spec>(params.buffer_B[b * LT_TILES]), llk::reserve_back<AccRing>());
        const auto y = vec_fn(a, o);
        llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b * LT_TILES]));
        llk::release(o);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    for (std::uint32_t b = 0; b < LT_BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        for (std::uint32_t t = 0; t < LT_TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * LT_TILES + t], t);
        }
        for (std::uint32_t t = 0; t < LT_TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_B[b * LT_TILES + t], LT_TILES + t);
        }
        llk1_ref::copy_done();
#if LLK2_TEST_IMPL == 0
        llk1_ref::binary_op_init<LT_FN, LT_CMP>();
        for (std::uint32_t t = 0; t < LT_TILES; ++t)
        {
            llk1_ref::binary_op<LT_FN, LT_CMP>(t, LT_TILES + t, t);
        }
#else
        const std::uint32_t base = llk1_ref::section_row(b);
        vec_fn(llk::Tensor<acc_spec>(base), llk::Tensor<acc_spec>(base + LT_TILES * tile_dest_rows));
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        for (std::uint32_t t = 0; t < LT_TILES; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[b * LT_TILES + t]);
        }
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
