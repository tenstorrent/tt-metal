// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// main's matmul math init and call (llk_math_matmul.h, llk_math_matmul_api.h and the compute API's dynamic throttle at
// 89f5366c33a8), verbatim in their own namespace, meant for the row MOP calls (row_mop, matmul_block_k) to compile to
// main's code.
//
// The plain calls (no row MOP) stay on main's llk_math_matmul_api.h, the main the matmul forms were measured against;
// this copy drops the fidelity phases the cbs of a kernel with Bfp8_b or Bfp4_b formats do not use after an init that
// folds at compile time (llk_math_matmul_phases.h)
#include "llk_math_matmul_api.h"
#include "llk_math_matmul_main_rm_lib.h"
#include "llk_math_matmul_phases.h"

namespace mm_main_rm {

/*************************************************************************
 * LLK MATMUL
 *************************************************************************/

// Unified core, shared by the CB-id API below and the LLKOperand API (experimental/2_0/). Matmul math is
// FORMAT-FREE: it consumes only the in0/in1 tile shapes. The per-source prologue (resolving these from a CB
// id, or from an LLKMemDescriptor) lives in the callers. The matmul math EXECUTE (llk_math_matmul below)
// already takes no operand, so it is reused directly by the id-free API.
// ROW_MOP: see _llk_math_matmul_init_.
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void llk_math_matmul_init_impl(
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim) {
    _llk_math_matmul_init_<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(
        in0_tensor_shape, in1_tensor_shape, transpose, ct_dim, rt_dim);
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void llk_math_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1) {
    // a math init reprograms the MOP at the requested phase count, so the class recorded by an earlier init that dropped phases no longer
    // holds; an init that drops phases records its own class after this one (matmul_fe_phase_init, matmul_cb_phases)
    matmul_phase_class_set(0);
    const std::uint32_t in0_id = get_operand_id(operandA);
    const std::uint32_t in1_id = get_operand_id(operandB);

    // In0/operandA -> srcB, In1/operandB -> srcA
    SAN_HOOK(init<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(math_fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(THROTTLE_LEVEL),
        StateVal<OperationFpuMatmul::CtDim>(ct_dim),
        StateVal<OperationFpuMatmul::RtDim>(rt_dim),
        StateVal<Operand<Exu::Fpu>::Format>(unpack_dst_format[in1_id]),
        StateDiscard<std::uint32_t>(transpose),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in1_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in1_id)),
        StateDiscard<bool>(get_operand_tile_r_dim(in0_id) < FACE_R_DIM)));

    llk_math_matmul_init_impl<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(
        get_operand_tensor_shape(in0_id), get_operand_tensor_shape(in1_id), transpose, ct_dim, rt_dim);
}

template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0,
    bool ROW_MOP = false,
    std::uint32_t num_faces = 4 /*not used*/>
inline void llk_math_matmul(
    const std::uint32_t dst_index,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t k_steps = 1) {
    static_assert(num_faces == 4, "num_faces other than 4 is not supported in llk_math_matmul");

    // DPRINT("llk_math_matmul: calculated dest tiles = {}, max dest tiles = {} (dst_index={}, ct_dim={},
    // rt_dim={})\n",
    //     ckernel::math::get_dest_max_matmul_tiles(dst_index, ct_dim, rt_dim),
    //     get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>(),
    //     dst_index,
    //     ct_dim,
    //     rt_dim);

    LLK_ASSERT(
        (ckernel::math::get_dest_max_matmul_tiles(dst_index, ct_dim, rt_dim) <
         get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "llk_math_matmul: computed matmul dest tile range exceeds available dest register "
        "capacity. Uncomment the DPRINT block above and enable DPRINT support to inspect "
        "the calculated and max dest tile values.");

    SAN_HOOK(execute<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(math_fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(THROTTLE_LEVEL),
        StateVal<OperationFpuMatmul::CtDim>(ct_dim),
        StateVal<OperationFpuMatmul::RtDim>(rt_dim),
        StateDiscard<std::uint32_t>(dst_index)));

    _llk_math_matmul_<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(dst_index, ct_dim, rt_dim, k_steps);
}

template <bool row_mop = false>
ALWI void matmul_block_math_dynamic_throttle(
    std::uint32_t in0_cb_id,
    std::uint32_t in1_cb_id,
    std::uint32_t idst,
    const std::uint32_t transpose,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t k_steps = 1) {
    LLK_SAN_FUNCTION();
    MATH((matmul_phase_class_check(in0_cb_id, in1_cb_id)));
#ifndef ARCH_QUASAR
    // Dynamic throttling is only available on Blackhole architecture
    // Check firmware-controlled throttle enable flag (even = no throttle, odd = throttle)
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            MATH((
                llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE_MAX>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
            throttled_mop_status = 1;
        }
        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE_MAX>(idst, ct_dim, rt_dim, k_steps)));
    } else {
        if (throttled_mop_status != 0) {
            MATH((llk_math_matmul_init<MATH_FIDELITY, MM_THROTTLE, row_mop>(
                in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
            // the unthrottled init back: the phases the kernel's cbs do not use are dropped again
            if constexpr (matmul_kernel_phase_elidable() && MM_THROTTLE == 0) {
                MATH((matmul_cb_phases(to_underlying(MATH_FIDELITY), in0_cb_id, in1_cb_id, ct_dim, rt_dim)));
            }
            throttled_mop_status = 0;
        }
        MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE, row_mop>(idst, ct_dim, rt_dim, k_steps)));
    }
#endif
}

}  // namespace mm_main_rm
