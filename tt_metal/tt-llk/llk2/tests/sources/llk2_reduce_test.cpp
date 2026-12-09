// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-MATH-REDUCE: llk::reduce<reduce_modifiers{.kind, .dim = Row}>(in [32 BR, 32 C], scaler [32, 32], acc [32 BR, 32]),
// then pack. One kernel body for all three threads. BLOCKS blocks of BR tile rows (each C tiles wide) go through
// Dest one block at a time; each tile row folds into one Dest tile (column 0 meaningful).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: reduce_init + reduce_tile over the row's tiles (tile_regs_*, pack_tile with the
//                     pack reduce mask, reduce_uninit)
//   LLK2_TEST_IMPL 1  hybrid: llk::reduce into the LLK1 Dest section; LLK1 Dest sync and pack (reduce mask) around it
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Tensors, llk::reduce, Dest ring, llk::pack
//
// POOL: 0 = max (LLK1 PoolType::MAX), 1 = sum (PoolType::SUM; average = sum with a 1/N scaler).

#include <cstdint>

#include "llk1_ref_fpu.h" // params.h: formats, MATH_FIDELITY, BR, C, BLOCKS, POOL, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr ckernel::PoolType llk1_pool = POOL == 0 ? ckernel::PoolType::MAX : ckernel::PoolType::SUM;
constexpr ckernel::ReduceDim llk1_dim = ckernel::ReduceDim::REDUCE_ROW;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t T       = llk::default_tile_dim;

inline constexpr auto& in_spec     = llk::l1_spec<BR * T, C * T, in_format>;
inline constexpr auto& scaler_spec = llk::l1_spec<T, T, in_format>;
inline constexpr auto& acc_spec    = llk::dst_spec<BR * T, T, llk::kernel_dest_format>;
inline constexpr auto& out_spec    = llk::l1_spec<BR * T, T, out_format>;
inline constexpr llk::reduce_modifiers mods {.kind = POOL == 0 ? llk::ReduceKind::Max : llk::ReduceKind::Sum, .dim = llk::ReduceDim::Row};

// R-082. Data and scaler share the input format here, so LLK1's unpacker swap for a sum row reduce (scaler on
// unpacker 0) does not change which register format each operand gets.
static_assert(llk::resolved<llk::reduce_op, in_spec, scaler_spec, mods>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT));
static_assert(llk::resolved<llk::reduce_op, in_spec, scaler_spec, mods>.plan.in1.writes == static_cast<DataFormat>(UNPACK_B_OUT));
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    // A reduce's Dest-only output cannot carry LLK1's pack reduce mask: the contract leaves columns 1..31 as a fresh
    // section holds them (zero), which the golden checks.
    using AccRing     = llk::DestRing<acc_spec>;
    const auto scaler = llk::Tensor<scaler_spec>(params.buffer_B[0]);
    for (std::uint32_t blk = 0; blk < BLOCKS; ++blk)
    {
        const auto x   = llk::Tensor<in_spec>(params.buffer_A[blk * BR * C]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[blk * BR]);
        const auto y   = llk::reduce<mods>(x, scaler, llk::reserve_back<AccRing>());
        llk::pack(y, out);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    llk1_ref::reduce_init<llk1_pool, llk1_dim, MATH_FIDELITY>();
    for (std::uint32_t blk = 0; blk < BLOCKS; ++blk)
    {
        llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t r = 0; r < BR; ++r)
        {
            for (std::uint32_t c = 0; c < C; ++c)
            {
                llk1_ref::reduce_tile<llk1_pool, llk1_dim, MATH_FIDELITY>(params.buffer_A[(blk * BR + r) * C + c], params.buffer_B[0], r);
            }
        }
#else
        const auto x      = llk::Tensor<in_spec>(params.buffer_A[blk * BR * C]);
        const auto scaler = llk::Tensor<scaler_spec>(params.buffer_B[0]);
        llk::reduce<mods>(x, scaler, llk::Tensor<acc_spec>(llk1_ref::section_row(blk)));
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        for (std::uint32_t r = 0; r < BR; ++r)
        {
            llk1_ref::pack_tile(r, params.buffer_Res[blk * BR + r]);
        }
        llk1_ref::tile_regs_release();
    }
    llk1_ref::reduce_pack_mask_clear();
#endif
    (void)tile_out;
}
