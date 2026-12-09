// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-RAND: fill BLOCKS blocks of TILES Dest tiles with uniform random values in [FROM, FROM + SCALE] (fp32 bit
// patterns), optionally floor them (FLOOR, Qwen sampling.cpp generate_rand_tile), pack. The PRNG is seeded once, by
// the first call (SEED != 0); every later draw continues the stream. No L1 input is read.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: rand_tile_init(SEED) (if SEED != 0), then per block tile_regs_acquire,
//                     rand_tile(t, FROM, SCALE) per tile, [rounding_op_tile_init + floor_tile(t)], pack_tile
//   LLK2_TEST_IMPL 1  hybrid: llk::vec_rand(acc, seed, FROM, SCALE) on the LLK1 Dest section (seed = SEED on the first
//                     block, 0 after: continue the stream); LLK1 floor, Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Dest ring, llk::vec_rand, llk::vec_round<{.round = RoundMode::Floor}>, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu_special.h" // llk1_ref.h, params.h: formats, TILES, BLOCKS, SEED, FROM, SCALE, FLOOR

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, llk::kernel_dest_format>;
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        auto y = llk::vec_rand(llk::reserve_back<AccRing>(), b == 0 ? SEED : 0u, FROM, SCALE);
        if constexpr (FLOOR)
        {
            const auto z = llk::vec_round<llk::vec_modifiers {.round = llk::RoundMode::Floor}>(y);
            llk::pack(z, llk::Tensor<out_spec>(params.buffer_Res[b * TILES]));
            llk::release(z);
        }
        else
        {
            llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b * TILES]));
            llk::release(y);
        }
    }
#else
    llk1_ref::hw_configure(tile_out);
#if LLK2_TEST_IMPL == 0
    if constexpr (SEED != 0)
    {
        llk1_ref::rand_init(SEED);
    }
#endif
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::rand(t, FROM, SCALE);
        }
#else
        llk::vec_rand(llk::Tensor<acc_spec>(llk1_ref::section_row(b)), b == 0 ? SEED : 0u, FROM, SCALE);
#endif
        if constexpr (FLOOR)
        {
            llk1_ref::floor_init();
            for (std::uint32_t t = 0; t < TILES; ++t)
            {
                llk1_ref::floor(t);
            }
        }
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
