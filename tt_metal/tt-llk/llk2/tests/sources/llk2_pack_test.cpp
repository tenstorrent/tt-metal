// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-PACK: llk::pack<pack_modifiers{.relu, .l1_acc, .sum_tiles}>(Dest src, L1 dst[, accumulate]). One kernel body for
// all three threads. The producer is a copy of BLOCKS blocks of TILES tiles (block b = input tiles b*TILES ..).
//
//   MODE 0  plain pack            out tiles b*TILES ..          = block b
//   MODE 1  .relu = true          out tiles b*TILES ..          = max(block b, 0)        (LLK1 pack_relu_config(ZERO_RELU))
//   MODE 2  .l1_acc = On          out tiles 0 .. TILES-1        = sum over b of block b  (block 0 packed without l1_acc)
//   MODE 3  .l1_acc = Runtime     as MODE 2, accumulate = (b > 0) at run time            (LLK1 pack_reconfig_l1_acc(b > 0))
//   MODE 4  .sum_tiles = true     out tile b                    = sum of block b's tiles (LLK1: first tile overwrites,
//                                                                 the rest pack with l1_acc into the same tile)
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy and Dest sync; the pack under test is llk::pack of the LLK1 Dest section
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_fpu.h" // params.h: formats, TILES, BLOCKS, MODE, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr bool accumulates = MODE == 2 || MODE == 3;

/// The output tile block b's tile t goes to (as the LLK1 variant packs it).
constexpr std::uint32_t out_tile(std::uint32_t b, std::uint32_t t)
{
    return accumulates ? t : MODE == 4 ? b : b * TILES + t;
}

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) ? in_format
                                  : llk::kernel_dest_format == DataFormat::Float32                                                       ? DataFormat::Float32
                                                                                   : DataFormat::Float16_b;
constexpr std::uint32_t T       = llk::default_tile_dim;

inline constexpr auto& src_spec = llk::l1_spec<T, TILES * T, in_format>;
inline constexpr auto& acc_spec = llk::dst_spec<T, TILES * T, acc_format>;
inline constexpr auto& out_spec = llk::l1_spec<T, (MODE == 4 ? 1 : TILES) * T, out_format>;

inline constexpr llk::pack_modifiers plain_mods {};
inline constexpr llk::pack_modifiers mods = MODE == 1   ? llk::pack_modifiers {.relu = true}
                                            : MODE == 2 ? llk::pack_modifiers {.l1_acc = llk::Toggle::On}
                                            : MODE == 3 ? llk::pack_modifiers {.l1_acc = llk::Toggle::Runtime}
                                            : MODE == 4 ? llk::pack_modifiers {.sum_tiles = true}
                                                        : llk::pack_modifiers {};

// R-082: the pack's Dest -> L1 conversion is the harness's.
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, mods>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, mods>.plan.pack.writes == out_format);

/// The pack under test of Dest tensor y (block b) into out.
template <class Y, class O>
inline void pack_under_test(const Y& y, const O& out, std::uint32_t b)
{
    if constexpr (MODE == 2)
    {
        if (b == 0)
        {
            llk::pack<plain_mods>(y, out);
        }
        else
        {
            llk::pack<mods>(y, out);
        }
    }
    else if constexpr (MODE == 3)
    {
        llk::pack<mods>(y, out, b > 0);
    }
    else
    {
        llk::pack<mods>(y, out);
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
        const auto x   = llk::Tensor<src_spec>(params.buffer_A[b * TILES]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[out_tile(b, 0)]);
        const auto y   = llk::copy(x, llk::reserve_back<AccRing>());
        pack_under_test(y, out, b);
        llk::release(y);
    }
#else
    if constexpr (MODE == 1)
    {
        llk1_ref::hw_configure_relu(tile_out, 1 /* ZERO_RELU */);
    }
    else
    {
        llk1_ref::hw_configure(tile_out);
    }
    llk1_ref::copy_init<false>();
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
#if LLK2_TEST_IMPL == 0
        if constexpr (accumulates)
        {
            llk1_ref::pack_l1_acc(b > 0 ? 1 : 0);
        }
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            if constexpr (MODE == 4)
            {
                llk1_ref::pack_l1_acc(t > 0 ? 1 : 0);
            }
            llk1_ref::pack_tile(t, params.buffer_Res[out_tile(b, t)]);
        }
        if constexpr (accumulates || MODE == 4)
        {
            llk1_ref::pack_l1_acc(0);
        }
#else
        const auto y   = llk::Tensor<acc_spec>(llk1_ref::section_row(b));
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[out_tile(b, 0)]);
        pack_under_test(y, out, b);
#endif
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
