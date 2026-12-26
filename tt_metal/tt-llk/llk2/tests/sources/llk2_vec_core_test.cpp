// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-VEC-CORE through vec_exp (Exact): copy L1 -> Dest, llk::vec_exp<vec_modifiers{.region, .thread}>(acc) in place,
// pack. One kernel body for all three threads. BLOCKS blocks of TILES tiles (one tile row each) go through Dest one
// block at a time.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile, exp_tile_init/exp_tile(idst, VectorMode) on math (THREAD 0) or
//                     exp_packthread_tile_init/exp_packthread_tile on pack after tile_regs_wait (THREAD 1), pack_tile
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy, llk::vec_exp on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::vec_exp, Dest ring, llk::pack
//
// REGION: 0 All (VectorMode::RC), 1 TopFaces (VectorMode::R), 2 LeftFaces (VectorMode::C). THREAD: 0 Math, 1 Pack.

#include <cstdint>

#include "llk1_ref_sfpu.h" // llk1_ref.h, params.h: formats, TILES, BLOCKS, REGION, THREAD, LLK2_TEST_IMPL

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

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::vec_modifiers mods {
    .region = REGION == 0   ? llk::VecRegion::All
              : REGION == 1 ? llk::VecRegion::TopFaces
                            : llk::VecRegion::LeftFaces,
    .thread = THREAD == 0 ? llk::Thread::Math : llk::Thread::Pack};
#endif

constexpr llk1_ref::SfpuThread sfpu_thread = THREAD == 0 ? llk1_ref::SfpuThread::Math : llk1_ref::SfpuThread::Pack;
constexpr ckernel::VectorMode vector_mode  = REGION == 0 ? ckernel::VectorMode::RC : REGION == 1 ? ckernel::VectorMode::R : ckernel::VectorMode::C;

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x   = llk::Tensor<src_spec>(params.buffer_A[b * TILES]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * TILES]);
        const auto y   = llk::vec_exp<mods>(llk::copy(x, llk::reserve_back<AccRing>()));
        llk::pack(y, out);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    if constexpr (sfpu_thread == llk1_ref::SfpuThread::Pack)
    {
#if LLK2_TEST_IMPL == 0
        llk1_ref::exp_init<llk1_ref::SfpuThread::Pack>(); // exp_packthread_tile_init, once
#endif
    }
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
        llk1_ref::copy_done();
        if constexpr (sfpu_thread == llk1_ref::SfpuThread::Math)
        {
#if LLK2_TEST_IMPL == 0
            llk1_ref::exp_init();
            for (std::uint32_t t = 0; t < TILES; ++t)
            {
                llk1_ref::exp(t, vector_mode);
            }
#else
            llk::vec_exp<mods>(llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
#endif
        }
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        if constexpr (sfpu_thread == llk1_ref::SfpuThread::Pack)
        {
#if LLK2_TEST_IMPL == 0
            for (std::uint32_t t = 0; t < TILES; ++t)
            {
                llk1_ref::exp<llk1_ref::SfpuThread::Pack>(t, vector_mode);
            }
            llk1_ref::pack_wait_sfpu();
#else
            llk::vec_exp<mods>(llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
#endif
        }
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[b * TILES + t]);
        }
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
