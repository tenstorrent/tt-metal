// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-TRIANGLE-SOLVE: per block, copy the right-hand side B (buffer_A[b]) L1 -> Dest tile 0, solve L X = B with
// L the unit lower-triangular tile read in place from L1 (buffer_B[b]; diagonal and upper part never read), X into
// Dest tile 1, pack X to buffer_Res[b]. 32-bit Dest only. L_NEG: the tile holds -L below the diagonal (Qwen's form).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile, triangle_solve_tile_init() + triangle_solve_tile<L_FMT, L_NEG>(cb_l, 0,
//                     0, 1) expanded per thread (llk1_ref::triangle_solve: MATH solves and releases L, UNPACK waits)
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy, llk::vec_triangle_solve on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::vec_triangle_solve, Dest ring, llk::pack

#include <cstdint>

#define LLK1_REF_TRIANGLE_SOLVE 1
#include "llk1_ref_sfpu_special.h" // llk1_ref.h, params.h: formats, BLOCKS, L_NEG, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr DataFormat l1_format = static_cast<DataFormat>(UNPACK_A_IN); // RHS and L share the format (Float32 / Float16_b)
static_assert(is_fp32_dest_acc_en, "triangle solve needs a 32-bit Dest");

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);

inline constexpr auto& src_spec               = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, l1_format>;
inline constexpr auto& out_spec               = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec               = llk::dst_spec<llk::default_tile_dim, llk::default_tile_dim, DataFormat::Float32>;
inline constexpr std::uint32_t tile_dest_rows = 64; // one 32x32 tile in Dest rows of 16 datums
inline constexpr llk::vec_modifiers mods {.l_negated = L_NEG != 0};
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto l   = llk::Tensor<src_spec>(params.buffer_B[b]);
        const auto rhs = llk::copy(llk::Tensor<src_spec>(params.buffer_A[b]), llk::reserve_back<AccRing>());
        const auto x   = llk::vec_triangle_solve<mods>(l, rhs, llk::reserve_back<AccRing>());
        llk::release(rhs);
        llk::pack(x, llk::Tensor<out_spec>(params.buffer_Res[b]));
        llk::release(x);
    }
#else
    llk1_ref::hw_configure(tile_out);
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        llk1_ref::copy_tile(params.buffer_A[b], 0);
#ifdef LLK_TRISC_MATH
        _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();
#endif
#if LLK2_TEST_IMPL == 0
        llk1_ref::triangle_solve_init();
        llk1_ref::triangle_solve<l1_format, L_NEG != 0>(params.buffer_B[b], 0, 1);
#else
        const std::uint32_t base = llk1_ref::section_row(b);
        llk::vec_triangle_solve<mods>(llk::Tensor<src_spec>(params.buffer_B[b]), llk::Tensor<acc_spec>(base), llk::Tensor<acc_spec>(base + tile_dest_rows));
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        llk1_ref::pack_tile(1, params.buffer_Res[b]);
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
