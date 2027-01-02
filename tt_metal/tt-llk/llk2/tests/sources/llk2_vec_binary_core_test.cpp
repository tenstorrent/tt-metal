// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-VEC-BINARY-CORE through vec_add / vec_mul on float Dest tensors: copy A and B L1 -> Dest, llk::vec_<op>(acc,
// other) in place (acc = acc op other), pack acc. BLOCKS blocks of TILES tiles; per block A goes to Dest tiles
// 0..TILES-1 (acc), B to TILES..2*TILES-1 (other). BINOP: 0 add, 1 mul.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile x 2*TILES, add/mul_binary_tile_init + add/mul_binary_tile(t, TILES+t, t)
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copies, llk::vec_add / vec_mul on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy x 2, llk::vec_add / vec_mul, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu.h" // llk1_ref.h, params.h: formats, TILES, BLOCKS, BINOP, LLK2_TEST_IMPL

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
constexpr DataFormat acc_format = llk::kernel_dest_format == DataFormat::Float32 ? DataFormat::Float32 : DataFormat::Float16_b;

inline constexpr auto& src_spec               = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec               = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec               = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr std::uint32_t tile_dest_rows = 64; // one 32x32 tile in Dest rows of 16 datums

template <class A, class O>
inline auto vec_binop(const A& acc, const O& other)
{
    if constexpr (BINOP == 0)
    {
        return llk::vec_add(acc, other);
    }
    else
    {
        return llk::vec_mul(acc, other);
    }
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto a = llk::copy(llk::Tensor<src_spec>(params.buffer_A[b * TILES]), llk::reserve_back<AccRing>());
        const auto o = llk::copy(llk::Tensor<src_spec>(params.buffer_B[b * TILES]), llk::reserve_back<AccRing>());
        const auto y = vec_binop(a, o);
        llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b * TILES]));
        llk::release(o);
        llk::release(y);
    }
#else
    constexpr ckernel::BinaryOp op = BINOP == 0 ? ckernel::BinaryOp::ADD : ckernel::BinaryOp::MUL;
    llk1_ref::hw_configure(tile_out);
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_B[b * TILES + t], TILES + t);
        }
        llk1_ref::copy_done();
#if LLK2_TEST_IMPL == 0
        llk1_ref::binary_init<op>();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::binary<op>(t, TILES + t, t);
        }
#else
        const std::uint32_t base = llk1_ref::section_row(b);
        vec_binop(llk::Tensor<acc_spec>(base), llk::Tensor<acc_spec>(base + TILES * tile_dest_rows));
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[b * TILES + t]);
        }
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
