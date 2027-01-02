// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-MATH-ELTWISE-BINARY: llk::add/sub/mul<eltwise_binary_modifiers{.bcast}>(in0, in1, acc), two L1 operands ->
// Dest, then pack. One kernel body for all three threads. BLOCKS blocks of TILES tiles (in0 tile row b) go through
// Dest one block at a time. in1 per block, by BCAST (ckernel::BroadcastType value):
//   NONE (0)   tile row b of an in1 of in0's shape
//   COL (1)    tile b of a one-tile-column in1 ([32*BLOCKS, 32])
//   ROW (2)    the whole one-tile-row in1 ([32, 32*TILES]), every block
//   SCALAR (3) the one tile in1, every tile
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: add/sub/mul_tiles[_bcast_*] (unpack_AB + eltwise_binary), tile_regs_*, pack_tile
//   LLK2_TEST_IMPL 1  hybrid: llk::add/sub/mul into the LLK1 Dest section; LLK1 Dest sync and pack around it
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Tensors, llk::add/sub/mul, Dest ring, llk::pack
//
// OP: 0 add, 1 sub, 2 mul. Fidelity: LoFi for add/sub (LLK1 add_tiles/sub_tiles), MATH_FIDELITY for mul.

#include <cstdint>

#include "llk1_ref_eltwise.h" // llk1_ref.h -> params.h: formats, TILES, BLOCKS, OP, BCAST, MATH_FIDELITY, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr ckernel::EltwiseBinaryType elw_op = OP == 0   ? ckernel::EltwiseBinaryType::ELWADD
                                              : OP == 1 ? ckernel::EltwiseBinaryType::ELWSUB
                                                        : ckernel::EltwiseBinaryType::ELWMUL;
constexpr ckernel::BroadcastType bcast_type = static_cast<ckernel::BroadcastType>(BCAST);
constexpr ckernel::MathFidelity fidelity    = OP == 2 ? MATH_FIDELITY : ckernel::MathFidelity::LoFi;

/// The in1 tile the n-th tile of block b reads (index into buffer_B).
constexpr std::uint32_t in1_tile(std::uint32_t b, std::uint32_t t)
{
    return bcast_type == ckernel::BroadcastType::NONE  ? b * TILES + t
           : bcast_type == ckernel::BroadcastType::ROW ? t
           : bcast_type == ckernel::BroadcastType::COL ? b
                                                       : 0;
}

/// The first in1 tile of block b (a Tensor's address for the LLK2 variants).
constexpr std::uint32_t in1_block(std::uint32_t b)
{
    return in1_tile(b, 0);
}

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = llk::kernel_dest_format; // CONTRACT.md: the eltwise result is the kernel's Dest format

constexpr llk::Broadcast llk_bcast = BCAST == 0   ? llk::Broadcast::None
                                     : BCAST == 1 ? llk::Broadcast::Col
                                     : BCAST == 2 ? llk::Broadcast::Row
                                                  : llk::Broadcast::Scalar;
constexpr std::uint32_t in1_w      = (BCAST == 0 || BCAST == 2) ? TILES * llk::default_tile_dim : llk::default_tile_dim;

inline constexpr auto& in0_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& in1_spec = llk::l1_spec<llk::default_tile_dim, in1_w, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::eltwise_binary_modifiers mods {.bcast = llk_bcast};

inline constexpr const auto& op_api = OP == 0 ? llk::add_op : OP == 1 ? llk::sub_op : llk::mul_op;

// R-082: the Resolver picks the register / pack formats the harness picked for the same test.
static_assert(llk::resolved<op_api, in0_spec, in1_spec, mods>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT));
static_assert(llk::resolved<op_api, in0_spec, in1_spec, mods>.plan.in1.writes == static_cast<DataFormat>(UNPACK_B_OUT));
static_assert(llk::resolved<op_api, in0_spec, in1_spec, mods>.config.result.format == acc_format);
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));

template <class X, class Y, class D>
inline auto apply(const X& x, const Y& y, const D& acc)
{
    if constexpr (OP == 0)
    {
        return llk::add<mods>(x, y, acc);
    }
    else if constexpr (OP == 1)
    {
        return llk::sub<mods>(x, y, acc);
    }
    else
    {
        return llk::mul<mods>(x, y, acc);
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
        const auto x   = llk::Tensor<in0_spec>(params.buffer_A[b * TILES]);
        const auto y   = llk::Tensor<in1_spec>(params.buffer_B[in1_block(b)]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * TILES]);
        const auto r   = apply(x, y, llk::reserve_back<AccRing>());
        llk::pack(r, out);
        llk::release(r);
    }
#else
    llk1_ref::hw_configure(tile_out);
    llk1_ref::binary_init<elw_op, bcast_type, fidelity>();
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::binary_tile<elw_op, bcast_type, fidelity>(params.buffer_A[b * TILES + t], params.buffer_B[in1_tile(b, t)], t);
        }
#else
        const auto x = llk::Tensor<in0_spec>(params.buffer_A[b * TILES]);
        const auto y = llk::Tensor<in1_spec>(params.buffer_B[in1_block(b)]);
        apply(x, y, llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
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
