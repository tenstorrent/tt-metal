// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-MATH-MATMUL: llk::matmul<matmul_modifiers{.transpose_in1}>(in0 [RT, KT], in1 [KT, CT], acc [RT, CT]), then pack.
// One kernel body for all three threads; one output block of RT x CT tiles (<= one Dest section).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: mm_block_init + matmul_block over KT (tile_regs_*, pack_tile)
//   LLK2_TEST_IMPL 1  hybrid: llk::matmul into the LLK1 Dest section; LLK1 Dest sync and pack around it
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Tensors, llk::matmul, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_fpu.h" // params.h: formats, MATH_FIDELITY, RT, CT, KT, TRANSPOSE, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/dest.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t T       = llk::default_tile_dim;

inline constexpr auto& in0_spec = llk::l1_spec<RT * T, KT * T, in_format>;
inline constexpr auto& in1_spec = llk::l1_spec<KT * T, CT * T, in_format>;
inline constexpr auto& acc_spec = llk::dst_spec<RT * T, CT * T, llk::kernel_dest_format>;
inline constexpr auto& out_spec = llk::l1_spec<RT * T, CT * T, out_format>;
inline constexpr llk::matmul_modifiers mods {.transpose_in1 = TRANSPOSE};

// R-082: register / pack formats equal the harness's.
static_assert(llk::resolved<llk::matmul_op, in0_spec, in1_spec, mods>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT));
static_assert(llk::resolved<llk::matmul_op, in0_spec, in1_spec, mods>.plan.in1.writes == static_cast<DataFormat>(UNPACK_B_OUT));
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_a   = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t tile_b   = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing  = llk::DestRing<acc_spec>;
    const auto a   = llk::Tensor<in0_spec>(params.buffer_A[0]);
    const auto b   = llk::Tensor<in1_spec>(params.buffer_B[0]);
    const auto out = llk::Tensor<out_spec>(params.buffer_Res[0]);
    const auto y   = llk::matmul<mods>(a, b, llk::reserve_back<AccRing>());
    llk::pack(y, out);
    llk::release(y);
#else
    llk1_ref::hw_configure_sized(tile_out, tile_a, tile_b);
    llk1_ref::matmul_init<MATH_FIDELITY>(TRANSPOSE, CT, RT, KT);
    llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
    for (std::uint32_t k = 0; k < KT; ++k)
    {
        llk1_ref::matmul_step<MATH_FIDELITY>(params.buffer_A[0], params.buffer_B[0], k, tile_a, tile_b, CT, RT, KT);
    }
#else
    const auto a = llk::Tensor<in0_spec>(params.buffer_A[0]);
    const auto b = llk::Tensor<in1_spec>(params.buffer_B[0]);
    llk::matmul<mods>(a, b, llk::Tensor<acc_spec>(llk1_ref::section_row(0)));
#endif
    llk1_ref::tile_regs_commit();
    llk1_ref::tile_regs_wait();
    for (std::uint32_t t = 0; t < RT * CT; ++t)
    {
        llk1_ref::pack_tile(t, params.buffer_Res[t]);
    }
    llk1_ref::tile_regs_release();
    llk1_ref::matmul_uninit();
#endif
    (void)tile_a;
    (void)tile_b;
    (void)tile_out;
}
