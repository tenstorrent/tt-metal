// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#if defined(ARCH_BLACKHOLE) && defined(MATMUL_PHASE_ELIDE)
#include "matmul_harness_forms.h"
constexpr ckernel::MathFidelity MATMUL_FIDELITY = ckernel::matmul_phase_fidelity<MATH_FIDELITY, MATMUL_IN0_FORMAT, MATMUL_IN1_FORMAT>();
#else
constexpr ckernel::MathFidelity MATMUL_FIDELITY = MATH_FIDELITY;
#endif

// reuse direction of the block (llk_matmul_forms.h matmul_reuse_dir): 0 unless the test's python defines MATMUL_REUSE_DIR
#ifdef MATMUL_REUSE_DIR
constexpr std::uint32_t matmul_reuse_dir_k = MATMUL_REUSE_DIR;
#else
constexpr std::uint32_t matmul_reuse_dir_k = 0;
#endif

#ifndef MATMUL_KEY_IN0
#define MATMUL_KEY_IN0 DataFormat::Invalid
#define MATMUL_KEY_IN1 DataFormat::Invalid
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_FORM_KEYS)
#include "matmul_harness_forms.h"
#if defined(MATMUL_TRUE_MAIN)
// a cell that runs main's code (an exact main row, or init before every call): the table key is 0 whatever the block
constexpr std::uint32_t matmul_kt_key = 0;
#elif defined(MATMUL_BLOCK)
// the forms table key: main's form (0) for the blocks llk_matmul_forms.h keeps on it
constexpr std::uint32_t matmul_kt_key = ckernel::matmul_form_k<
    MATH_FIDELITY, dest_sync == ckernel::DstSync::SyncHalf ? 0 : 1, MATMUL_BLOCK_ACC, MATMUL_KT_PER_SECTION, MATMUL_BLOCK_KT, MATMUL_KEY_IN0, MATMUL_KEY_IN1, MATMUL_OUT_FORMAT,
    MATMUL_BLOCK_CT, MATMUL_BLOCK_RT, MATMUL_BLOCK_THROTTLE, MATMUL_BLOCK_L1_ACC, MATMUL_BLOCK_NB, MATMUL_BLOCK_R0, MATMUL_BLOCK_C1>();
#else
constexpr std::uint32_t matmul_kt_key = MATMUL_KT_PER_SECTION;
#endif
// main's form writes the address mods exactly as main does (the bias register too); the other forms skip that write
constexpr bool matmul_bias_write = matmul_kt_key == 0;
#else
constexpr bool matmul_bias_write = false;
#endif

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim = params.in0_tile_r_dim;
    const std::uint32_t in0_tile_c_dim = params.in0_tile_c_dim;
    const std::uint32_t in1_tile_r_dim = params.in1_tile_r_dim;
    const std::uint32_t in1_tile_c_dim = params.in1_tile_c_dim;

    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    [[maybe_unused]] const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const int NUM_BLOCKS              = params.NUM_BLOCKS;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
    const Operand& buffer_A           = params.buffer_A;
    const Operand& buffer_B           = params.buffer_B;
#endif

    const ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    const ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    {
#line 58
        START_PERF_MEASURE("INIT")
#line 98
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            in1_tile_r_dim < FACE_R_DIM ? in1_tile_r_dim : FACE_R_DIM,
            in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
            num_faces_B, // in1
            num_faces_A, // in0
            TILE_SIZE_UNPACK_B,
            TILE_SIZE_UNPACK_B); // in0 tiles sit in full-size L1 slots too (a tiny in0 is r rows at the start of its slot): the unpack steps rt tiles of in0 by this size
        _llk_unpack_AB_matmul_init_<>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, in0_tensor_shape, in1_tensor_shape);
        PROFILER_SYNC();
    }
    {
#line 74
        START_PERF_MEASURE("TILE_LOOP")
#line 116
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS, matmul_reuse_dir_k);
            return;
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_unpack_AB_matmul_<>(
                            L1_ADDRESS(buffer_A[0]),
                            L1_ADDRESS(buffer_B[0]),
                            j,
                            j * CT_DIM,
                            TILE_SIZE_UNPACK_B,
                            TILE_SIZE_UNPACK_B, // in1 tiles sit in full-size L1 slots; TILE_SIZE_UNPACK_A is scaled for tiny in0
                            in0_tensor_shape,
                            in1_tensor_shape,
                            CT_DIM,
                            RT_DIM,
                            KT_DIM);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
#ifdef MATMUL_ROW_END_FOLD
constexpr bool matmul_row_end_fold_k = true;
#else
constexpr bool matmul_row_end_fold_k = false;
#endif
// Wormhole and Quasar take main's template arguments: the row MOP, in1 order, reuse direction and fold parameters are Blackhole's
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_FORM_KEYS)
// production's section end class (matmul.h matmul_fe_main_section_end), for the keyed and the row MOP cells alike
constexpr bool matmul_dd_l1_acc = false;
constexpr bool matmul_dd_main_end = ckernel::matmul_main_section_end_class(
    MATH_FIDELITY, dest_sync == ckernel::DstSync::SyncHalf, MATMUL_KEY_IN1, MATMUL_KEY_IN0, MATMUL_OUT_FORMAT, THROTTLE_LEVEL, matmul_dd_l1_acc);
#else
constexpr bool matmul_dd_main_end = false;
#endif
#ifdef ARCH_BLACKHOLE
#define MATMUL_DEST_DONE_ARGS    dest_sync, is_fp32_dest_acc_en, next_op_sets_base, matmul_dd_main_end
#define MATMUL_RM_DEST_DONE_ARGS dest_sync, is_fp32_dest_acc_en, false, matmul_dd_main_end
#else
#define MATMUL_DEST_DONE_ARGS    dest_sync, is_fp32_dest_acc_en
#define MATMUL_RM_DEST_DONE_ARGS dest_sync, is_fp32_dest_acc_en
#endif
#ifdef ARCH_BLACKHOLE
#define MATMUL_MATH_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL, matmul_row_mop, matmul_tile_mop, matmul_reuse_dir_k, matmul_row_end_fold_k
#define MATMUL_MATH_INIT_ARGS                                                                                                                     \
    MATMUL_FIDELITY, THROTTLE_LEVEL, matmul_row_mop, matmul_tile_mop, matmul_in1_order, !(dest_sync == DstSync::SyncHalf && is_fp32_dest_acc_en), \
        (dest_sync == DstSync::SyncFull && !matmul_bias_write) || matmul_half_end_fold_k, matmul_reuse_dir_k, matmul_row_end_fold_k, 0, 0, matmul_bias_write
#else
#define MATMUL_MATH_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL
#define MATMUL_MATH_INIT_ARGS MATMUL_FIDELITY, THROTTLE_LEVEL
#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_matmul.h"
#ifndef MATMUL_MAIN_ROW_MOP
#define MATMUL_MAIN_ROW_MOP 0
#endif
#if MATMUL_MAIN_ROW_MOP
#include "llk_math_matmul_main_rm_lib.h"
#endif
#ifdef MATMUL_SFPU_AFTER
// an SFPU op after the matmul block in one kernel (init once at the start, as Metal's full inits do): a negation of every tile of the block
#include "ckernel_sfpu.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

// negation on the SFPU invariants: loads through ADDR_MOD_7 (zero advance), stores step DEST through ADDR_MOD_6 (dest += 2), so a form that
// left either slot changed leaves rows unnegated or negates a row twice (the matmul data are mostly positive, so a relu would not show it)
constexpr std::uint32_t SFPMOV_MOD1_NEGATE_FLAG = 1;

inline void negate_on_sfpu_invariants(const int iterations)
{
    sfpi::l_reg[sfpi::LRegs::LReg0].in_use();
    for (int d = 0; d < iterations; d++)
    {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG0, SFPMOV_MOD1_NEGATE_FLAG);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    }
}
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_FORCE_FORM_CHAR)
constexpr bool matmul_tile_mop = !(MATMUL_FORCE_FORM_CHAR == 'r' || MATMUL_FORCE_FORM_CHAR == 'R');
#elif defined(ARCH_BLACKHOLE) && defined(MATMUL_FORM_KEYS)
constexpr bool matmul_tile_mop = !matmul_math_row_form<MATH_FIDELITY, dest_sync, is_fp32_dest_acc_en, matmul_kt_key, MATMUL_OUT_FORMAT>();
#else
constexpr bool matmul_tile_mop = false;
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_FORM_KEYS) && !defined(MATMUL_FORCE_FORM_CHAR)
constexpr bool matmul_half_end_fold_k = matmul_tile_mop && matmul_half_end_fold<MATH_FIDELITY, dest_sync, is_fp32_dest_acc_en, matmul_kt_key, MATMUL_OUT_FORMAT, MATMUL_KEY_IN0, MATMUL_KEY_IN1>();
#else
constexpr bool matmul_half_end_fold_k = false;
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_IN1_ALT)
constexpr int matmul_in1_order = 1;
#else
constexpr int matmul_in1_order = 0;
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_ROW_MOP)
constexpr bool matmul_row_mop = true;
#else
constexpr bool matmul_row_mop = false;
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim = params.in0_tile_r_dim;
    const std::uint32_t in0_tile_c_dim = params.in0_tile_c_dim;
    const std::uint32_t in1_tile_r_dim = params.in1_tile_r_dim;
    const std::uint32_t in1_tile_c_dim = params.in1_tile_c_dim;

    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const int DST_INDEX                    = params.DST_INDEX;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const int NUM_BLOCKS              = params.NUM_BLOCKS;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
#endif

    const ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    const ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    {
#line 146
        START_PERF_MEASURE("INIT")
#line 277
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
#ifdef MATMUL_SFPU_AFTER
        _llk_math_eltwise_unary_sfpu_init_once_();
#endif
#if MATMUL_MAIN_ROW_MOP
        mm_main_rm::_llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, true>(
#else
        _llk_math_matmul_init_<MATMUL_MATH_INIT_ARGS>(
#endif
            in0_tensor_shape, in1_tensor_shape, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        PROFILER_SYNC();
    }
    {
#line 153
        START_PERF_MEASURE("TILE_LOOP")
#line 294
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS, matmul_reuse_dir_k);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
#if MATMUL_MAIN_ROW_MOP
                    // main's row MOP (#65115): the block's KT_DIM K steps in one call
                    mm_main_rm::_llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, true>(DST_INDEX, CT_DIM, RT_DIM, KT_DIM);
#else
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_math_matmul_<MATMUL_MATH_ARGS>(DST_INDEX, CT_DIM, RT_DIM);
                    }
#endif
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                    LLK_ASSERT(
                        (NUM_TILES_IN_BLOCK <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                        "Matmul block exceeds destination capacity");
#if MATMUL_MAIN_ROW_MOP
                    // main's row MOP (#65115): the block's KT_DIM K steps in one call
                    mm_main_rm::_llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, true>(DST_INDEX, CT_DIM, RT_DIM, KT_DIM);
#else
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_math_matmul_<MATMUL_MATH_ARGS>(DST_INDEX, CT_DIM, RT_DIM);
                    }
#endif
#ifdef MATMUL_SFPU_AFTER
                    for (std::uint32_t sfpu_tile = 0; sfpu_tile < NUM_TILES_IN_BLOCK; sfpu_tile++)
                    {
                        _llk_math_eltwise_unary_sfpu_params_(negate_on_sfpu_invariants, DST_INDEX + sfpu_tile, VectorMode::RC, 8 /* iterations */);
                    }
#endif
#if defined(ARCH_BLACKHOLE) && defined(MATMUL_FORM_KEYS) && !defined(MATMUL_UNFUSED_POST)
                    // main's form ends its section as main does: the fused post and the skipped base write are for the cells the table gives another form
                    [[maybe_unused]] constexpr bool matmul_main_math_form =
                        ckernel::matmul_default_form<MATH_FIDELITY, dest_sync, is_fp32_dest_acc_en, matmul_kt_key, MATMUL_OUT_FORMAT>() == '.';
#else
                    [[maybe_unused]] constexpr bool matmul_main_math_form = false;
#endif
#if defined(MATMUL_KEEP_FLIP_WRITE)
                    [[maybe_unused]] constexpr bool next_op_sets_base = false;
#else
                    [[maybe_unused]] constexpr bool next_op_sets_base = !is_fp32_dest_acc_en && !matmul_main_math_form;
#endif
#if MATMUL_MAIN_ROW_MOP
                    _llk_math_dest_section_done_<MATMUL_RM_DEST_DONE_ARGS>();
#else
                    _llk_math_dest_section_done_<MATMUL_DEST_DONE_ARGS>();
#endif
                }
            }
        }
        PROFILER_SYNC();
    }

    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

// The pack is production's, as in matmul_test.cpp: with compile-time formats the compute API's pack_block through
// pack_api_shim.h over a CB of the result tiles (production's LTO), with run-time formats per tile in both arms. The
// output geometry is a run-time parameter here: python gives the shim's descriptors the same values (PACK_API_SHIM_NUM_FACES,
// PACK_API_SHIM_FACE_R_DIM). A partial-face output packs by block once the shim describes it (pack_partial_face from
// PACK_API_SHIM_PARTIAL_FACE), per tile in both arms until then.
#if defined(ARCH_BLACKHOLE) && !defined(RUNTIME_FORMATS)
#if !defined(PACK_API_SHIM_NUM_FACES) || !defined(PACK_API_SHIM_FACE_R_DIM)
#error "math_matmul_test's shim pack needs the output geometry from python (PACK_API_GEOMETRY)"
#endif
#if __has_include("llk_pack_block.h")
// the API traits of a ttnn matmul kernel (the PR's pack contexts; main has none): a matmul header, and compute_kernel_api.h's pack-thread SFPU init
#define PACK_API_SHIM_MATMUL
#define PACK_API_SHIM_SFPU
#endif
#include "pack_api_shim.h"
#define MATMUL_PACK_SHIM 1
#define MATMUL_PR_LLK    PACK_API_SHIM_PR
#else
#define MATMUL_PACK_SHIM 0
#if defined(ARCH_BLACKHOLE) && __has_include("llk_pack_block.h")
#define MATMUL_PR_LLK 1
#else
#define MATMUL_PR_LLK 0
#endif
#endif

#ifndef MATMUL_PACK_FORM
#define MATMUL_PACK_FORM 0
#endif
#if defined(ARCH_BLACKHOLE)
#include "matmul_harness_forms.h"
constexpr int matmul_pack_form_key = MATMUL_PACK_FORM;
#else
constexpr int matmul_pack_form_key = MATMUL_PACK_FORM;
#endif

// arm of the shim's pack_block: 0 the form tables (production), 'T', 'B' or 'W' one form
#ifndef MATMUL_PACK_ARM
#define MATMUL_PACK_ARM 0
#endif

#if MATMUL_PACK_SHIM
constexpr std::uint32_t matmul_pack_out = PACK_API_SHIM_OUT;
constexpr std::uint32_t matmul_pack_kt = 0;
#if defined(PACK_API_SHIM_PARTIAL_FACE) && PACK_API_SHIM_PARTIAL_FACE
// the shim sets pack_partial_face when it has the knob
constexpr bool matmul_pack_by_block = pack_partial_face[PACK_API_SHIM_OUT] != 0;
#else
constexpr bool matmul_pack_by_block = true;
#endif

// production's pack_block(dst, cb, n) with a run-time count: llk_matmul_pack's per-tile loop
template <bool is_fp32_dest_acc_en>
inline void matmul_pack_runtime_count(const std::uint32_t start_tile_index, const std::uint32_t output, const std::uint32_t ntiles)
{
#if MATMUL_PR_LLK
    const std::uint8_t output_id = get_output_id(output);
    for (std::uint32_t tile_index = start_tile_index; tile_index < start_tile_index + ntiles; tile_index++)
    {
        const std::uint32_t pack_tile_addr = get_output_tile_address<false, PackMode::Default>(output_id, 0);
        llk_pack_tile_of_output<is_fp32_dest_acc_en, PackMode::Default>(tile_index, pack_tile_addr, output_id);
    }
#else
    pack_api_shim::main_pack_block<is_fp32_dest_acc_en>(start_tile_index, output, ntiles);
#endif
}

// one DEST block of the output: pack_block<n> (constant count) or pack_block(dst, cb, n)
template <bool constant_count, std::uint32_t ntiles>
__attribute__((always_inline)) inline void matmul_pack_block(const std::uint32_t start_tile_index, const std::uint32_t num_tiles)
{
#if MATMUL_PR_LLK
    if constexpr (constant_count && matmul_pack_by_block)
    {
        pack_api_shim::pack_block<ntiles, is_fp32_dest_acc_en, matmul_pack_kt, MATMUL_PACK_ARM>(start_tile_index, matmul_pack_out);
    }
    else
#endif
    {
        matmul_pack_runtime_count<is_fp32_dest_acc_en>(start_tile_index, matmul_pack_out, num_tiles);
    }
}
#else
// run-time formats: one tile; the PR arm as llk_pack_tile_of_output (no Float32 check, llk_pack_rmw_per_tile = false)
template <bool is_fp32_dest_acc_en>
__attribute__((always_inline)) inline void matmul_pack_tile_rt(const std::uint32_t tile_index, const std::uint32_t address)
{
#if MATMUL_PR_LLK
    _llk_pack_<dest_sync, is_fp32_dest_acc_en, PackMode::Default, false, false, true>(tile_index, address);
#else
    _llk_pack_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>(tile_index, address);
#endif
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim     = params.in0_tile_r_dim;
    const bool PARTIAL_FACE_PACK           = params.PARTIAL_FACE_PACK;
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t TILE_SIZE_PACK     = params.TILE_SIZE_PACK;
    const int num_faces                    = params.num_faces;
    const int DST_INDEX                    = params.DST_INDEX;
#if defined(MATMUL_PACK_CONST)
#ifndef MATMUL_CONST_DIMS
#error MATMUL_PACK_CONST needs MATMUL_CONST_DIMS
#endif
    // ttnn's matmul kernels pass pack_block a compile-time tile count (out_subblock_num_tiles)
    [[maybe_unused]] constexpr std::uint32_t CT_DIM = MATMUL_CONST_CT;
    [[maybe_unused]] constexpr std::uint32_t RT_DIM = MATMUL_CONST_RT;
#else
    [[maybe_unused]] const std::uint32_t CT_DIM = params.CT_DIM;
    [[maybe_unused]] const std::uint32_t RT_DIM = params.RT_DIM;
#endif
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
#if defined(MATMUL_PACK_CONST)
    constexpr std::uint32_t NUM_TILES_IN_BLOCK = MATMUL_CONST_NTB;
#else
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
#endif
    const Operand& buffer_Res              = params.buffer_Res;
#endif
#if defined(MATMUL_PACK_CONST)
    [[maybe_unused]] constexpr bool matmul_const_count     = true;
    [[maybe_unused]] constexpr std::uint32_t matmul_ntiles = MATMUL_CONST_NTB;
#elif defined(SPEED_OF_LIGHT)
    [[maybe_unused]] constexpr bool matmul_const_count     = true;
    [[maybe_unused]] constexpr std::uint32_t matmul_ntiles = NUM_TILES_IN_BLOCK;
#else
    [[maybe_unused]] constexpr bool matmul_const_count     = false;
    [[maybe_unused]] constexpr std::uint32_t matmul_ntiles = 0;
#endif
    const std::uint32_t result_block_stride = NUM_TILES_IN_BLOCK;

    {
#line 242
        START_PERF_MEASURE("INIT")
#line 540
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src,
            formats.pack_dst,
            TILE_SIZE_PACK,
            in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
            TILE_C_DIM,
            num_faces,
            PARTIAL_FACE_PACK);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(
            formats.pack_dst, in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
#if MATMUL_PACK_SHIM
#if MATMUL_PR_LLK
        // as matmul_block_init marks the pack thread
        ckernel::packer::llk_pack_math_context(1);
#endif
        // the output CB, in the 16 byte words of the metal CB pointers, pages of a result tile: every run type writes buffer_Res, the
        // result tiles of the NUM_BLOCKS blocks (one block under L1 accumulation, whose blocks pack onto the same tiles)
        {
            const std::uint32_t page  = L1_ADDRESS(buffer_Res[1]) - L1_ADDRESS(buffer_Res[0]);
            const std::uint32_t pages = result_block_stride == 0 ? NUM_TILES_IN_BLOCK : NUM_TILES_IN_BLOCK * NUM_BLOCKS;
            pack_api_shim::cb_bind(matmul_pack_out, L1_ADDRESS(buffer_Res[0]) + 1, page, pages);
        }
#endif
        PROFILER_SYNC();
    }
    {
#line 257
        START_PERF_MEASURE("TILE_LOOP")
#line 570
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            return;
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
                    {
                        _llk_packer_wait_for_math_done_();
                    }
#if MATMUL_PACK_SHIM
                    matmul_pack_block<matmul_const_count, matmul_ntiles>(DST_INDEX, NUM_TILES_IN_BLOCK);
#else
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                    {
                        matmul_pack_tile_rt<is_fp32_dest_acc_en>(DST_INDEX + tile, L1_ADDRESS(buffer_Res[block * result_block_stride + tile]));
                    }
#endif
                    // Wormhole: PACK_ISOLATE releases the dest section too, as production's tile_regs_release does
                    if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE || PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
#if MATMUL_PACK_SHIM
                    // as a ttnn kernel: tile_regs_release, then cb_push_back
                    pack_api_shim::cb_push_back(matmul_pack_out, NUM_TILES_IN_BLOCK);
#endif
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
