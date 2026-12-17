// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_matmul.h"
#include "llk_math_matmul_phases.h"
#include "llk_kernel_flags.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK MATMUL
 *************************************************************************/

// A keyed HiFi2 half-sync fp32 init of one tile row or column writes the bias word of its address mods, as main's init does; every other
// keyed init drops that write (hal_lib::addr_mod::set_with_bias with WriteBias false). Blackhole's ApplyAddrMod does not read the word and every writer leaves it 0
// (ckernel_addrmod.h), so the write changes no address. The init issues its SETC16 writes and then loads the replay buffer from the same
// thread, in program order, and nothing in them depends on the bias write: the class keeps it only so that its instruction stream is main's.
template <MathFidelity math_fidelity, std::uint32_t key_ct, std::uint32_t key_rt>
constexpr bool llk_math_matmul_bias_class() {
    return key_ct != 0 && key_rt != 0 && (key_ct == 1 || key_rt == 1) && math_fidelity == MathFidelity::HiFi2 &&
           DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE;
}

// Whether the init writes the bias word of its address mods: always for an unkeyed caller (main's init), else only in the bias class.
template <MathFidelity math_fidelity, std::uint32_t key_ct, std::uint32_t key_rt>
constexpr bool llk_math_matmul_bias_write() {
    return key_ct == 0 || key_rt == 0 || llk_math_matmul_bias_class<math_fidelity, key_ct, key_rt>();
}

// Unified core, shared by the CB-id API below and the LLKOperand API (experimental/2_0/). Matmul math is
// FORMAT-FREE: it consumes only the in0/in1 tile shapes. The per-source prologue (resolving these from a CB
// id, or from an LLKMemDescriptor) lives in the callers. The matmul math EXECUTE (llk_math_matmul below)
// already takes no operand, so it is reused directly by the id-free API.
// row_mop selects one MOP per reuse row for full 32x32 tiles (see _llk_math_matmul_init_); tile_mop (default
// true: one MOP per output tile) selects the per-tile form instead of the row form of the lib, and in1_order is
// the DEST row group order of in1 32x16 tiles, both chosen by the kernel at compile time. Init and execute must
// pass the same values.
// A kernel bound by the kernel config buffer (LLK_SIZE_MODE) keeps main's per-call direction at reuse_dir 0
// (matmul_lib_reuse_dir): its inits record none and its calls run the direction their own ct_dim >= rt_dim picks, so
// its code stays main's.
template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0,
    bool row_mop = false,
    bool tile_mop = true,
    int in1_order = 0,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold = false,
    bool half_end_fold = false,
    std::uint32_t key_ct = 0,
    std::uint32_t key_rt = 0>
inline void llk_math_matmul_init_impl(
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const matmul_held_a_arg<reuse_dir> held_a = {}) {
    // an unkeyed caller (no block keys) gets main's init: tile MOP, the bias word written, and the end fold only where
    // half_end_fold holds (a HiFi2 half sync cell needs no block keys); the keyed forms keep their opt-ins
    constexpr bool bias_write = llk_math_matmul_bias_write<math_fidelity, key_ct, key_rt>();
    _llk_math_matmul_init_<
        math_fidelity,
        THROTTLE_LEVEL,
        row_mop,
        tile_mop || LLK_SIZE_MODE,
        /*in1_order=*/in1_order,
        /*tiny_16_rows=*/!(DST_SYNC_MODE == DstSync::SyncHalf && DST_ACCUM_MODE),
        /*end_fold=*/(DST_SYNC_MODE == DstSync::SyncFull && key_ct != 0 && key_rt != 0) || half_end_fold,
        matmul_lib_reuse_dir<reuse_dir, LLK_SIZE_MODE>,
        row_end_fold,
        key_ct,
        key_rt,
        bias_write,
        LLK_SIZE_MODE>(
        in0_tensor_shape,
        in1_tensor_shape,
        transpose,
        ct_dim,
        rt_dim,
        matmul_held_a_arg<matmul_lib_reuse_dir<reuse_dir, LLK_SIZE_MODE>>(held_a));
}

// Kept for the experimental/2_0 callers; remove when they move to TensorShape.
// Builds exact shapes from the tile dims (1/2/4/8/16/32 rows, 16/32 cols); the LLK derives the same tile dims
// and partial_face (in0 face_r_dim < FACE_R_DIM) back from them.
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void llk_math_matmul_init_impl(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    [[maybe_unused]] const bool partial_face,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim) {
    const ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    const ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);
    LLK_ASSERT(
        partial_face == (in0_tensor_shape.face_r_dim < FACE_R_DIM), "matmul partial_face does not match in0 tile dims");
    llk_math_matmul_init_impl<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(
        in0_tensor_shape, in1_tensor_shape, transpose, ct_dim, rt_dim);
}

// Whether a CB of the kernel holds a 32-bit format: unpack_src_format lists every CB, outputs included.
constexpr bool llk_math_matmul_kernel_has_32bit_cb() {
#if defined(UCK_CHLKC_MATH) || defined(UCK_CHLKC_UNPACK)
    for (const std::uint8_t f : unpack_src_format) {
        if (matmul_format_is_32bit(static_cast<DataFormat>(f))) {
            return true;
        }
    }
    return false;
#else
    return true;
#endif
}

// The tile_mop argument for a kernel's k steps per DEST section and output format; 0 and Invalid when unknown, which takes
// matmul_plain_row_form.
template <bool row_mop, std::uint32_t kt_per_section, DataFormat out_format>
constexpr bool llk_math_matmul_tile_mop() {
    if constexpr (kt_per_section == 0) {
        return !row_mop &&
               !matmul_plain_row_form<MATH_FIDELITY, DST_SYNC_MODE, DST_ACCUM_MODE>(llk_math_matmul_kernel_has_32bit_cb());
    } else {
        return !row_mop &&
               !matmul_math_row_form<MATH_FIDELITY, DST_SYNC_MODE, DST_ACCUM_MODE, kt_per_section, out_format>();
    }
}

// The half_end_fold argument for a kernel's math fidelity, k steps per DEST section, operand and output formats (see matmul_half_end_fold);
// kernels that pass no formats keep the end op. block_rt, block_ct and block_kt (optional keys of the caller, 0 keep today's code) name the block,
// for the cells where the fold reads slower (matmul_end_fold_off_cells).
template <
    bool row_mop,
    MathFidelity math_fidelity,
    std::uint32_t kt_per_section,
    DataFormat out_format,
    DataFormat in0 = DataFormat::Invalid,
    DataFormat in1 = DataFormat::Invalid,
    std::uint32_t block_rt = 0,
    std::uint32_t block_ct = 0,
    std::uint32_t block_kt = 0>
constexpr bool llk_math_matmul_half_end_fold() {
    if constexpr (block_rt != 0 && block_ct != 0 && block_kt != 0 && in0 != DataFormat::Invalid && in1 != DataFormat::Invalid) {
        return llk_math_matmul_tile_mop<row_mop, kt_per_section, out_format>() &&
               matmul_half_end_fold_block<math_fidelity, DST_SYNC_MODE, DST_ACCUM_MODE, kt_per_section, out_format, in0, in1, block_rt, block_ct, block_kt>();
    } else {
        return llk_math_matmul_tile_mop<row_mop, kt_per_section, out_format>() &&
               matmul_half_end_fold<math_fidelity, DST_SYNC_MODE, DST_ACCUM_MODE, kt_per_section, out_format, in0, in1>();
    }
}


template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0,
    bool row_mop = false,
    bool tile_mop = true,
    int in1_order = 0,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold = false,
    bool half_end_fold = false,
    std::uint32_t key_ct = 0,
    std::uint32_t key_rt = 0,
    bool inline_rows = false>
inline void llk_math_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const matmul_held_a_arg<reuse_dir> held_a = {}) {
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

    // the execute runs the row form only where matmul_row_mop_supported (off on ttsim)
    if constexpr (
        inline_rows && THROTTLE_LEVEL == 0 && !row_mop && !tile_mop && !LLK_SIZE_MODE && reuse_dir == 0 && matmul_row_mop_supported) {
        const std::uint32_t in0_tile_r_dim = get_operand_tensor_shape(in0_id).total_row_dim();
        const std::uint32_t in0_tile_c_dim = get_operand_tensor_shape(in0_id).total_col_dim();
        const std::uint32_t in1_tile_r_dim = get_operand_tensor_shape(in1_id).total_row_dim();
        const std::uint32_t in1_tile_c_dim = get_operand_tensor_shape(in1_id).total_col_dim();
        if ((in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM) && (in1_tile_r_dim > FACE_R_DIM) &&
            (in1_tile_c_dim > FACE_C_DIM)) {
            _llk_math_matmul_init_rows_<math_fidelity, row_end_fold, key_ct, key_rt, llk_math_matmul_bias_write<math_fidelity, key_ct, key_rt>()>(
                transpose, ct_dim, rt_dim);
            return;
        }
    }
    llk_math_matmul_init_impl<math_fidelity, THROTTLE_LEVEL, row_mop, tile_mop, in1_order, reuse_dir, row_end_fold, half_end_fold, key_ct, key_rt>(
        get_operand_tensor_shape(in0_id), get_operand_tensor_shape(in1_id), transpose, ct_dim, rt_dim, held_a);
}

// the init of a throttle switch, for matmul_block_math_dynamic_throttle only: main's switch, the full init again (also with row_mop), with
// the form levers of the kernel
template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0,
    bool row_mop = false,
    bool tile_mop = true,
    int in1_order = 0,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold = false,
    bool half_end_fold = false,
    std::uint32_t key_ct = 0,
    std::uint32_t key_rt = 0>
inline void llk_math_matmul_init_switch(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const matmul_held_a_arg<reuse_dir> held_a = {}) {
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

    llk_math_matmul_init_impl<
        math_fidelity,
        THROTTLE_LEVEL,
        row_mop,
        tile_mop,
        in1_order,
        reuse_dir,
        row_end_fold,
        half_end_fold,
        key_ct,
        key_rt>(get_operand_tensor_shape(in0_id), get_operand_tensor_shape(in1_id), transpose, ct_dim, rt_dim, held_a);
}

template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0,
    bool row_mop = false,
    std::uint32_t num_faces = 4 /*not used*/,
    bool tile_mop = true,
    std::uint32_t reuse_dir = 0,
    bool row_end_fold = false>
inline void llk_math_matmul(
    const std::uint32_t dst_index,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t held_a = matmul_held_a_init) {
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

    // the branchless DEST half base read faster on LoFi half one-tile blocks, slower at full sync and in
    // run-time direction calls, and it grows size-mode kernels
    constexpr bool half_base =
        math_fidelity == MathFidelity::LoFi && DST_SYNC_MODE == DstSync::SyncHalf && reuse_dir != 3 && !LLK_SIZE_MODE;
    _llk_math_matmul_<math_fidelity, THROTTLE_LEVEL, row_mop, tile_mop || LLK_SIZE_MODE, matmul_lib_reuse_dir<reuse_dir, LLK_SIZE_MODE>, row_end_fold, half_base>(
        dst_index, ct_dim, rt_dim, static_cast<matmul_held_a_t>(held_a));
}
