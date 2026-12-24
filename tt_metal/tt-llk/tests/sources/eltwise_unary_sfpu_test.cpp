// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Unary SFPU kernel shared by the functional, perf and accuracy tests.
//
// On Blackhole part of this test is written in Rust: sources/rust/eltwise_unary_sfpu_test.rs, on the kernels in
// tt_llk_blackhole/rust. Where that applies (LLK_RS_SFPU_TEST below) the C++ kernels of this file are the fall-back
// for the variants the Rust test has no port for, and the end of the file picks between the two. The Rust code comes
// in as the assembly tt_llk_blackhole/rust/build.sh wrote (rust/gen/, one file per TRISC):
//
//     tt_llk_blackhole/rust/build.sh tests/sources/rust/eltwise_unary_sfpu_test.rs
//
// run before pytest whenever the Rust sources change. LLK_EXTRA_DEFINES=LLK_NO_RUST in pytest's environment builds
// the C++ test alone.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context                          = 0;
std::uint32_t pack_sync_tile_dst_ptr                   = 0;
std::uint32_t math_sync_tile_dst_index                 = 0;
static constexpr std::uint32_t MAX_TILES_DEST          = ckernel::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, ckernel::DstTileShape::Tile32x32>();
static constexpr ckernel::BroadcastType BROADCAST_TYPE = ckernel::BroadcastType::NONE;

// The Rust test covers functional builds; a throttled matmul's ADDR_MOD_6 pattern stays with the C++ kernel.
#if defined(ARCH_BLACKHOLE) && !defined(LLK_NO_RUST) && !defined(LLK_PROFILER) && !defined(SPEED_OF_LIGHT) && !(defined(MM_THROTTLE) && MM_THROTTLE > 0)
#define LLK_RS_SFPU_TEST
// The kernels below become the fall-back; run_kernel itself is at the end of the file.
#define run_kernel run_cpp_kernel
#endif

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces   = params.num_faces;

    const std::uint32_t TILE_CNT = params.TILE_CNT;

    const bool UNPACK_TRANSPOSE_FACES       = params.UNPACK_TRANSPOSE_FACES;
    const bool UNPACK_TRANSPOSE_WITHIN_FACE = params.UNPACK_TRANSPOSE_WITHIN_FACE;

    const auto& buffer_A = params.buffer_A;
#endif
    const EltwiseBinaryReuseDestType reuse_dest_type = EltwiseBinaryReuseDestType::NONE;

    {
        START_PERF_MEASURE("INIT")

        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);

        // llk_unpack_A forbids acc_to_dest together with unpack_to_dest.
        _llk_unpack_A_init_<BROADCAST_TYPE, false, reuse_dest_type, unpack_to_dest>(
            UNPACK_TRANSPOSE_FACES,
            UNPACK_TRANSPOSE_WITHIN_FACE,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            formats.unpack_A_src,
            formats.unpack_A_dst);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Only the hardware valid handshake; with unpack_to_dest the data is taken as already in Dest.
            if constexpr (!unpack_to_dest)
            {
                _perf_unpack_stream_set_valid<
                    /* src A */ true,
                    /* src B */ is_fp32_dest_acc_en,
                    PERF_RUN_TYPE>(/* iterations*/ num_faces * TILE_CNT * LOOP_FACTOR);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE) // UNPACK_ISOLATE, L1_TO_L1
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t i = 0; i < TILE_CNT; ++i)
                {
                    _llk_unpack_A_<BROADCAST_TYPE, false /* acc_to_dest (see init) */, reuse_dest_type, unpack_to_dest>(
                        L1_ADDRESS(buffer_A[i]), formats.unpack_A_src, formats.unpack_A_dst);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpu_operations.h"

// A per-face mode (RC, R, C) calls the functor once per face, so each call must walk one face's 8 rows;
// more would run into the next face or tile.
static_assert(
    (VECTOR_MODE != VectorMode::RC && VECTOR_MODE != VectorMode::R && VECTOR_MODE != VectorMode::C) || ITERATIONS <= 8,
    "a per-face VECTOR_MODE needs ITERATIONS <= 8");

// call_unary_sfpu_operation's own fill_const_value default; passed only to reach vector_mode.
constexpr float FILL_CONST_VALUE = 5.0f;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces   = params.num_faces;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
#endif
    const DataCopyType data_copy_type = DataCopyType::A2D;

    {
        START_PERF_MEASURE("INIT")

        _llk_math_eltwise_unary_datacopy_init_<data_copy_type, is_fp32_dest_acc_en>(
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces), formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);

        test_utils::call_unary_sfpu_operation_init<
            SFPU_UNARY_OPERATION,
            APPROX_MODE,
            is_fp32_dest_acc_en,
            ITERATIONS,
            FAST_MODE,
            STABLE_SORT,
            CLAMP_NEGATIVE,
            DataFormat::Invalid /* TYPECAST_IN */,
            DataFormat::Invalid /* TYPECAST_OUT */,
            FUSED_SORT>(formats.math);
#if defined(MM_THROTTLE) && MM_THROTTLE > 0
        // A throttled matmul reprograms ADDR_MOD_6 between the op's init and its body; a hostile value here
        // breaks any body that still advances Dest through it.
        ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0, .clr = 1}}.set(ADDR_MOD_6);
#endif
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE && perf_mock_mop<PERF_RUN_TYPE>()) // Wormhole: one MOP stream (perf.h)
        {
            if (unpack_to_dest && is_32bit_input(formats.math, formats.math))
            {
                _perf_math_unpack_to_dest_handshakes(LOOP_FACTOR /*loops*/, TILE_CNT /*tiles*/, MAX_TILES_DEST /*dst_count*/);
            }
            else
            {
                _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(num_faces * TILE_CNT * LOOP_FACTOR);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t i = 0; i < TILE_CNT; ++i)
                {
                    if constexpr (unpack_to_dest)
                    {
                        _llk_math_eltwise_unary_datacopy_<data_copy_type, dest_sync, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(
                            i % MAX_TILES_DEST, formats.math, formats.math);
                    }
                    else
                    {
                        _perf_math_loop_clear_valid<
                            /* src A */ true,
                            /* src B */ true>(
                            /* iterations*/ num_faces);
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += MAX_TILES_DEST)
                {
                    std::uint32_t block_tiles = std::min(TILE_CNT - block_start, MAX_TILES_DEST);

                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        if constexpr (!unpack_to_dest)
                        {
                            LLK_ASSERT(
                                (block_tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                "block_tile exceeds max dest tiles");
                            _llk_math_eltwise_unary_datacopy_<data_copy_type, dest_sync, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(
                                block_tile, formats.math, formats.math);
                        }

                        test_utils::call_unary_sfpu_operation<
                            dest_sync,
                            is_fp32_dest_acc_en,
                            SFPU_UNARY_OPERATION,
                            APPROX_MODE,
                            is_fp32_dest_acc_en,
                            ITERATIONS,
                            FAST_MODE,
                            STABLE_SORT,
                            CLAMP_NEGATIVE,
                            DataFormat::Invalid /* TYPECAST_IN */,
                            DataFormat::Invalid /* TYPECAST_OUT */,
                            FUSED_SORT>(block_tile, formats.math, FILL_CONST_VALUE, VECTOR_MODE);
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += MAX_TILES_DEST)
                {
                    std::uint32_t block_tiles = std::min(TILE_CNT - block_start, MAX_TILES_DEST);

                    _llk_math_wait_for_dest_available_<dest_sync>();

                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        LLK_ASSERT(
                            (block_tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "block_tile exceeds max dest tiles");

                        _llk_math_eltwise_unary_datacopy_<data_copy_type, dest_sync, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(
                            block_tile, formats.math, formats.math);

                        test_utils::call_unary_sfpu_operation<
                            dest_sync,
                            is_fp32_dest_acc_en,
                            SFPU_UNARY_OPERATION,
                            APPROX_MODE,
                            is_fp32_dest_acc_en,
                            ITERATIONS,
                            FAST_MODE,
                            STABLE_SORT,
                            CLAMP_NEGATIVE,
                            DataFormat::Invalid /* TYPECAST_IN */,
                            DataFormat::Invalid /* TYPECAST_OUT */,
                            FUSED_SORT>(block_tile, formats.math, FILL_CONST_VALUE, VECTOR_MODE);
                    }

                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces   = params.num_faces;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const auto& buffer_Res          = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")

        _llk_pack_hw_configure_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * num_faces);

        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += MAX_TILES_DEST)
                {
                    std::uint32_t block_tiles = std::min(TILE_CNT - block_start, MAX_TILES_DEST);

                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        LLK_ASSERT(
                            (block_tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "block_tile exceeds max dest tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(block_tile, L1_ADDRESS(buffer_Res[block_start + block_tile]));
                    }
                    // Wormhole: release the dest section as production's tile_regs_release does
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += MAX_TILES_DEST)
                {
                    std::uint32_t block_tiles = std::min(TILE_CNT - block_start, MAX_TILES_DEST);

                    _llk_packer_wait_for_math_done_();
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        LLK_ASSERT(
                            (block_tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "block_tile exceeds max dest tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(block_tile, L1_ADDRESS(buffer_Res[block_start + block_tile]));
                    }
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }

        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_PACK

#ifdef LLK_RS_SFPU_TEST
#undef run_kernel

#if !__has_include("rust/gen/eltwise_unary_sfpu_test_unpack.inc")
#error "no rust/gen/: run tt_llk_blackhole/rust/build.sh tests/sources/rust/eltwise_unary_sfpu_test.rs"
#endif

// The operations the Rust test has a port for, by its numbers (`op` in rust/eltwise_unary_sfpu_test.rs); 0: none.
constexpr std::uint32_t llk_rs_sfpu_op = SFPU_UNARY_OPERATION == SfpuType::abs           ? 1
                                         : SFPU_UNARY_OPERATION == SfpuType::negative    ? 2
                                         : SFPU_UNARY_OPERATION == SfpuType::fill        ? 3
                                         : SFPU_UNARY_OPERATION == SfpuType::square      ? 4
                                         : SFPU_UNARY_OPERATION == SfpuType::threshold   ? 5
                                         : SFPU_UNARY_OPERATION == SfpuType::relu_max    ? 6
                                         : SFPU_UNARY_OPERATION == SfpuType::relu_min    ? 7
                                         : SFPU_UNARY_OPERATION == SfpuType::hardsigmoid ? 8
                                                                                         : 0;

// The variants it covers: one of those operations, called once for a whole tile, on the whole path.
constexpr bool llk_rs_sfpu_variant =
    llk_rs_sfpu_op != 0 && ITERATIONS == 32 && VECTOR_MODE == ckernel::VectorMode::None && PERF_RUN_TYPE == PerfRunType::L1_TO_L1;

// The operations' operands as FP32 bits, the values call_unary_sfpu_operation passes (sfpu_operations.h): the two
// must move together. 5.0 is the fill value, the threshold and the relu_min bound; relu_max takes the variant's bound.
#ifdef SFPU_RELU_MAX_THRESHOLD
constexpr std::uint32_t llk_rs_sfpu_relu_max_bound = SFPU_RELU_MAX_THRESHOLD;
#else
constexpr std::uint32_t llk_rs_sfpu_relu_max_bound = 0x40A00000u; // 5.0f
#endif
constexpr std::uint32_t llk_rs_sfpu_operand0 = SFPU_UNARY_OPERATION == SfpuType::relu_max ? llk_rs_sfpu_relu_max_bound : 0x40A00000u /* 5.0f */;
constexpr std::uint32_t llk_rs_sfpu_operand1 = 0x41200000u; // 10.0f: what threshold writes

// `Config` in rust/eltwise_unary_sfpu_test.rs: the two must agree field by field.
struct LlkRsSfpuConfig
{
    std::uint32_t unpack_a_src;
    std::uint32_t unpack_b_src;
    std::uint32_t unpack_a_dst;
    std::uint32_t unpack_b_dst;
    std::uint32_t math;
    std::uint32_t pack_src;
    std::uint32_t pack_dst;
    std::uint32_t num_faces;
    std::uint32_t tile_cnt;
    std::uint32_t buffer_a;
    std::uint32_t buffer_a_tile_size;
    std::uint32_t buffer_res;
    std::uint32_t buffer_res_tile_size;
    std::uint32_t loop_factor;
    std::uint32_t is_fp32_dest_acc_en;
    std::uint32_t unpack_to_dest;
    std::uint32_t dest_sync_full;
    std::uint32_t unpack_transpose_within_face;
    std::uint32_t operation;
    std::uint32_t iterations;
    std::uint32_t operand0;
    std::uint32_t operand1;
    std::uint32_t llk_asserts;
};

extern "C"
{
    void llk_rs_sfpu_init(const LlkRsSfpuConfig* config);
    void llk_rs_sfpu_tile_loop(const LlkRsSfpuConfig* config);
}

#if defined(LLK_TRISC_UNPACK)
#include "rust/gen/eltwise_unary_sfpu_test_unpack.inc"
#elif defined(LLK_TRISC_MATH)
#include "rust/gen/eltwise_unary_sfpu_test_math.inc"
#elif defined(LLK_TRISC_PACK)
#include "rust/gen/eltwise_unary_sfpu_test_pack.inc"
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS)
    const FormatConfig& formats = params.formats;
#endif

    // The ports are the operations' float kernels, and the Rust unpack does not swap faces: integer data and a
    // transpose of faces take the C++ test. The three threads see the same arguments, so they agree.
    const bool integer_data = formats.math == ckernel::to_underlying(DataFormat::Int32) || formats.math == ckernel::to_underlying(DataFormat::UInt32) ||
                              formats.math == ckernel::to_underlying(DataFormat::UInt16) || formats.math == ckernel::to_underlying(DataFormat::Int8) ||
                              formats.math == ckernel::to_underlying(DataFormat::UInt8);
    if (!llk_rs_sfpu_variant || integer_data || params.UNPACK_TRANSPOSE_FACES)
    {
        run_cpp_kernel(params);
        return;
    }

    // Static, not on the stack: a TRISC's stack is 512 bytes, and the kernels' frames come on top of the harness's.
    static LlkRsSfpuConfig config;
    config.unpack_a_src                 = formats.unpack_A_src;
    config.unpack_b_src                 = formats.unpack_B_src;
    config.unpack_a_dst                 = formats.unpack_A_dst;
    config.unpack_b_dst                 = formats.unpack_B_dst;
    config.math                         = formats.math;
    config.pack_src                     = formats.pack_src;
    config.pack_dst                     = formats.pack_dst;
    config.num_faces                    = params.num_faces;
    config.tile_cnt                     = params.TILE_CNT;
    config.buffer_a                     = params.buffer_A[0];
    config.buffer_a_tile_size           = params.buffer_A[1] - params.buffer_A[0];
    config.buffer_res                   = params.buffer_Res[0];
    config.buffer_res_tile_size         = params.buffer_Res[1] - params.buffer_Res[0];
    config.loop_factor                  = LOOP_FACTOR;
    config.is_fp32_dest_acc_en          = is_fp32_dest_acc_en;
    config.unpack_to_dest               = unpack_to_dest;
    config.dest_sync_full               = dest_sync == ckernel::DstSync::SyncFull;
    config.unpack_transpose_within_face = params.UNPACK_TRANSPOSE_WITHIN_FACE;
    config.operation                    = llk_rs_sfpu_op;
    config.iterations                   = ITERATIONS;
    config.operand0                     = llk_rs_sfpu_operand0;
    config.operand1                     = llk_rs_sfpu_operand1;
#ifdef ENABLE_LLK_ASSERT
    config.llk_asserts = true;
#else
    config.llk_asserts = false;
#endif

    {
        START_PERF_MEASURE("INIT")
        llk_rs_sfpu_init(&config);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        llk_rs_sfpu_tile_loop(&config);
        PROFILER_SYNC();
    }
}

#endif // LLK_RS_SFPU_TEST
