// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-MATH-ELTWISE-BINARY-DEST-REUSE: llk::add/sub/mul(dest_t, l1_t, dest_t) (REUSE 1, LLK1 DEST_TO_SRCA:
// acc = dest op l1) or (l1_t, dest_t, dest_t) (REUSE 2, DEST_TO_SRCB: acc = l1 op dest). One kernel body for all three
// threads. Per block b (tile row b, TILES tiles): Dest is first written with in0's tiles by a copy (the Dest operand,
// "already written by this kernel"), then the op folds in1's tiles from L1 into it in place, then pack.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_init/copy_tile, then *_reuse_dest_init + binary_dest_reuse_tiles
//                     (unpack_A<NONE, acc_to_dest, reuse> + eltwise_binary<..., reuse>), tile_regs_*, pack_tile
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy seeds the Dest section; llk::add/sub/mul with that section (as a Math·Fpu
//                     tensor) as the Dest operand and acc; LLK1 Dest sync and pack around it
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy into a ring tensor, llk::add/sub/mul in place, llk::pack
//
// OP: 0 add, 1 sub, 2 mul. Fidelity: MATH_FIDELITY for mul, LoFi for add/sub (as llk_api resolves it).

#include <cstdint>

#include "llk1_ref_eltwise.h" // llk1_ref.h -> params.h: formats, TILES, BLOCKS, OP, REUSE, MATH_FIDELITY, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr ckernel::EltwiseBinaryType elw_op              = OP == 0   ? ckernel::EltwiseBinaryType::ELWADD
                                                           : OP == 1 ? ckernel::EltwiseBinaryType::ELWSUB
                                                                     : ckernel::EltwiseBinaryType::ELWMUL;
constexpr ckernel::EltwiseBinaryReuseDestType reuse_type = static_cast<ckernel::EltwiseBinaryReuseDestType>(REUSE);
static_assert(reuse_type != ckernel::EltwiseBinaryReuseDestType::NONE, "dest reuse: REUSE is 1 (DEST_TO_SRCA) or 2 (DEST_TO_SRCB)");
// llk_api's get_effective_math_fidelity: the kernel's fidelity for mul, LoFi for add/sub.
constexpr ckernel::MathFidelity fidelity = OP == 2 ? MATH_FIDELITY : ckernel::MathFidelity::LoFi;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY static_cast<std::uint32_t>(MATH_FIDELITY)
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = llk::kernel_dest_format; // the Dest operand is in the kernel's Dest format

inline constexpr auto& l1_spec_t = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec  = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec  = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::eltwise_binary_modifiers mods {};

inline constexpr const auto& op_api = OP == 0 ? llk::add_op : OP == 1 ? llk::sub_op : llk::mul_op;

// R-082 / slot order: (dest, l1) for DEST_TO_SRCA, (l1, dest) for DEST_TO_SRCB; the result is the Dest format.
static_assert(
    REUSE == 1 ? llk::resolved<op_api, acc_spec, l1_spec_t, mods>.config.result.format == acc_format
               : llk::resolved<op_api, l1_spec_t, acc_spec, mods>.config.result.format == acc_format);
static_assert(llk::resolved<llk::copy_op, l1_spec_t, acc_spec, llk::copy_modifiers {}>.config.result.format == acc_format);
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));

/// The op with the Dest operand d in the slot REUSE names; acc is d itself (written in place).
template <class D, class L>
inline auto apply(const D& d, const L& l1)
{
    if constexpr (OP == 0)
    {
        return REUSE == 1 ? llk::add<mods>(d, l1, d) : llk::add<mods>(l1, d, d);
    }
    else if constexpr (OP == 1)
    {
        return REUSE == 1 ? llk::sub<mods>(d, l1, d) : llk::sub<mods>(l1, d, d);
    }
    else
    {
        return REUSE == 1 ? llk::mul<mods>(d, l1, d) : llk::mul<mods>(l1, d, d);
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
        const auto x0  = llk::Tensor<l1_spec_t>(params.buffer_A[b * TILES]);
        const auto x1  = llk::Tensor<l1_spec_t>(params.buffer_B[b * TILES]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * TILES]);
        const auto d   = llk::copy(x0, llk::reserve_back<AccRing>());
        const auto r   = apply(d, x1);
        llk::pack(r, out);
        llk::release(r);
    }
#else
    llk1_ref::hw_configure(tile_out);
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init<false>();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
#if LLK2_TEST_IMPL == 0
        llk1_ref::reuse_init<elw_op, reuse_type, fidelity>();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::reuse_tile<elw_op, reuse_type, fidelity>(params.buffer_B[b * TILES + t], t);
        }
#else
        const auto x1 = llk::Tensor<l1_spec_t>(params.buffer_B[b * TILES]);
        apply(llk::as_owned<llk::Thread::Math, llk::Exu::Fpu>(llk::Tensor<acc_spec>(llk1_ref::section_row(b))), x1);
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
