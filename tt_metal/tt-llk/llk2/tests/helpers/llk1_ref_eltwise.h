// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 building blocks for the eltwise-group tests (OP-MATH-ELTWISE-BINARY, OP-COPY-BCAST,
// OP-MATH-ELTWISE-BINARY-DEST-REUSE, OP-UNPACK), on top of llk1_ref.h. Each block reproduces the tt-metal Compute API
// call sequence on Blackhole (tt_metal/hw/inc/api/compute/eltwise_binary.h, bcast.h) with the tt-llk lib calls the
// llk_api layer makes, Dest in half sync:
//
//   binary_init / binary_tile          add/sub/mul_tiles, add/sub/mul_tiles_bcast_{rows,cols,scalar}
//                                       (llk_unpack_AB<bcast> + llk_math_eltwise_binary<op, bcast, fp32, fid, NONE>,
//                                       clear_fp32_dst_acc = true)
//   reuse_init / reuse_tile             binary_reuse_dest_init + binary_dest_reuse_tiles (llk_unpack_A<NONE,
//                                       acc_to_dest = true, reuse> + llk_math_eltwise_binary<..., reuse>)
//   unary_bcast_init / unary_bcast_tile unary_bcast_init + unary_bcast (32-bit data: unpack to Dest + A2D with
//                                       bcast; else unpack to SrcB + B2D with bcast)

#pragma once

#include <cstdint>

#include "llk1_ref.h"

#ifdef LLK_TRISC_MATH
#include "llk_math_eltwise_binary.h"
#endif

namespace llk1_ref
{

inline constexpr bool math_is_int = formats.math == ckernel::to_underlying(DataFormat::Int32) || formats.math == ckernel::to_underlying(DataFormat::UInt32) ||
                                    formats.math == ckernel::to_underlying(DataFormat::UInt16);

// ---------------------------------------------------------------------------------------------------------------
// Eltwise binary, two L1 operands (in0 -> SrcA, in1 -> SrcB, broadcast on in1). Fidelity: LoFi for add/sub
// (add_tiles/sub_tiles hard-code it), the kernel's for mul (and every *_tiles_bcast).
// ---------------------------------------------------------------------------------------------------------------

template <EltwiseBinaryType op, BroadcastType bcast, MathFidelity fidelity>
inline void binary_init()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_AB_init_<bcast>(ckernel::DEFAULT_TENSOR_SHAPE);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_binary_init_<op, bcast, fidelity, EltwiseBinaryReuseDestType::NONE>(ckernel::DEFAULT_TENSOR_SHAPE, 0 /*acc_to_dest*/);
#endif
}

/// in0 at L1 byte address a, in1 at b; result into Dest tile dst_index.
template <EltwiseBinaryType op, BroadcastType bcast, MathFidelity fidelity>
inline void binary_tile(std::uint32_t a, std::uint32_t b, std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_AB_<bcast>(L1_ADDRESS(a), L1_ADDRESS(b));
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_binary_<op, bcast, sync, is_fp32_dest_acc_en, fidelity, EltwiseBinaryReuseDestType::NONE>(
        ckernel::DEFAULT_TENSOR_SHAPE, dst_index, true /*clear_fp32_dst_acc*/);
#endif
    (void)a;
    (void)b;
    (void)dst_index;
}

// ---------------------------------------------------------------------------------------------------------------
// Eltwise binary with one operand from Dest (binary_dest_reuse_tiles). DEST_TO_SRCA: acc = dest op l1;
// DEST_TO_SRCB: acc = l1 op dest. The Dest tile is read and overwritten in place.
// ---------------------------------------------------------------------------------------------------------------

template <EltwiseBinaryType op, EltwiseBinaryReuseDestType reuse, MathFidelity fidelity>
inline void reuse_init()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_init_<BroadcastType::NONE, true /*acc_to_dest*/, reuse, false /*unpack_to_dest*/>(
        0, 0, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_binary_init_<op, BroadcastType::NONE, fidelity, reuse>(ckernel::DEFAULT_TENSOR_SHAPE, 0 /*acc_to_dest*/);
#endif
}

template <EltwiseBinaryType op, EltwiseBinaryReuseDestType reuse, MathFidelity fidelity>
inline void reuse_tile(std::uint32_t l1, std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_<BroadcastType::NONE, true /*acc_to_dest*/, reuse, false /*unpack_to_dest*/>(L1_ADDRESS(l1), formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_binary_<op, BroadcastType::NONE, sync, is_fp32_dest_acc_en, fidelity, reuse>(
        ckernel::DEFAULT_TENSOR_SHAPE, dst_index, true /*clear_fp32_dst_acc*/);
#endif
    (void)l1;
    (void)dst_index;
}

// ---------------------------------------------------------------------------------------------------------------
// unary_bcast: one L1 tile broadcast into a Dest tile. 32-bit data (Float32/Int32/UInt32) is unpacked to Dest
// (SrcB is 19 bits wide); everything else goes through SrcB with a B2D datacopy.
// ---------------------------------------------------------------------------------------------------------------

inline constexpr bool bcast_to_dest = formats.unpack_A_dst == ckernel::to_underlying(DataFormat::Float32) ||
                                      formats.unpack_A_dst == ckernel::to_underlying(DataFormat::Int32) ||
                                      formats.unpack_A_dst == ckernel::to_underlying(DataFormat::UInt32);

template <BroadcastType bcast>
inline void unary_bcast_init()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_init_<bcast, false, EltwiseBinaryReuseDestType::NONE, bcast_to_dest>(
        0, 0, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    constexpr DataCopyType type = bcast_to_dest ? DataCopyType::A2D : DataCopyType::B2D;
    _llk_math_eltwise_unary_datacopy_init_wrapper_<type, is_fp32_dest_acc_en, bcast, math_is_int>(ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
#endif
}

template <BroadcastType bcast>
inline void unary_bcast_tile(std::uint32_t src, std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_<bcast, false, EltwiseBinaryReuseDestType::NONE, bcast_to_dest>(L1_ADDRESS(src), formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    constexpr DataCopyType type = bcast_to_dest ? DataCopyType::A2D : DataCopyType::B2D;
    _llk_math_eltwise_unary_datacopy_wrapper_<type, sync, is_fp32_dest_acc_en, bcast, bcast_to_dest>(
        dst_index, formats.math, formats.math, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
    (void)src;
    (void)dst_index;
}

template <BroadcastType bcast>
inline void unary_bcast_uninit()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_uninit_<bcast>();
#endif
}

} // namespace llk1_ref
