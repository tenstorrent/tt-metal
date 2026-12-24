// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Unary SFPU kernel shared by the functional, perf and accuracy tests.
//
// On Blackhole part of this test is written in Rust: sources/rust/eltwise_unary_sfpu_test.rs, on the kernels in
// tt_llk_blackhole/rust. Where that applies (LLK_RS_SFPU_TEST below) the C++ kernels of this file are the fall-back
// for the operations the Rust test has no port for, and the end of the file picks between the two. The Rust code comes
// in as the assembly tt_llk_blackhole/rust/build.sh wrote (rust/gen/: one file for the unpack thread, one for the pack
// thread, and one per ported operation for the math thread):
//
//     tt_llk_blackhole/rust/build.sh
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

#if !__has_include("rust/gen/eltwise_unary_sfpu_test_ops.inc")
#error "no rust/gen/: run tt_llk_blackhole/rust/build.sh"
#endif

// `llk_rs_sfpu_ported`: whether rust/gen/ holds a math build of the Rust test for this variant's operation
// (eltwise_unary_sfpu_test_math_<SfpuType>.inc, from rust/sfpu_ops/<SfpuType>.rs).
#include "rust/gen/eltwise_unary_sfpu_test_ops.inc"

// The variants the Rust test covers: a ported operation, on the whole path.
constexpr bool llk_rs_sfpu_variant = llk_rs_sfpu_ported && PERF_RUN_TYPE == PerfRunType::L1_TO_L1;

// The operations' test parameters, each at the variant's value or at the default sfpu_operations.h gives it: the two
// must move together. (That header is the math thread's alone; the three threads fill the same configuration.)
#ifdef SFPU_SHIFT_AMOUNT
constexpr std::uint32_t llk_rs_sfpu_shift_amount = SFPU_SHIFT_AMOUNT;
#else
constexpr std::uint32_t llk_rs_sfpu_shift_amount = 3u;
#endif
#ifdef SFPU_POLYGAMMA_N_BITS
constexpr std::uint32_t llk_rs_sfpu_polygamma_n_bits     = SFPU_POLYGAMMA_N_BITS;
constexpr std::uint32_t llk_rs_sfpu_polygamma_scale_bits = SFPU_POLYGAMMA_SCALE_BITS;
#else
constexpr std::uint32_t llk_rs_sfpu_polygamma_n_bits     = 0x3f800000u; // n = 1.0f
constexpr std::uint32_t llk_rs_sfpu_polygamma_scale_bits = 0x3f800000u; // scale = 1.0f
#endif
#ifdef SFPU_RELU_MIN_INT_THRESHOLD
constexpr std::uint32_t llk_rs_sfpu_relu_min_int_threshold = SFPU_RELU_MIN_INT_THRESHOLD;
#else
constexpr std::uint32_t llk_rs_sfpu_relu_min_int_threshold = 5u;
#endif
#ifdef SFPU_RELU_MAX_THRESHOLD
constexpr std::uint32_t llk_rs_sfpu_relu_max_threshold = SFPU_RELU_MAX_THRESHOLD;
#else
constexpr std::uint32_t llk_rs_sfpu_relu_max_threshold = 0x40A00000u; // 5.0f
#endif
#ifdef SOFTPLUS_TEST_BETA
constexpr std::uint32_t llk_rs_sfpu_softplus_beta       = SOFTPLUS_TEST_BETA;
constexpr std::uint32_t llk_rs_sfpu_softplus_beta_recip = SOFTPLUS_TEST_BETA_RECIP;
#else
constexpr std::uint32_t llk_rs_sfpu_softplus_beta       = 0x3f800000u; // beta = 1.0f
constexpr std::uint32_t llk_rs_sfpu_softplus_beta_recip = 0x3f800000u; // 1/beta = 1.0f
#endif
#ifdef SOFTPLUS_TEST_THRESHOLD
constexpr std::uint32_t llk_rs_sfpu_softplus_threshold = SOFTPLUS_TEST_THRESHOLD;
#else
constexpr std::uint32_t llk_rs_sfpu_softplus_threshold = 0x41a00000u; // threshold = 20.0f
#endif
#ifdef RAND_FROM_BITS
constexpr std::uint32_t llk_rs_sfpu_rand_from_bits = RAND_FROM_BITS;
#else
constexpr std::uint32_t llk_rs_sfpu_rand_from_bits = 0x3F800000u; // 1.0f
#endif
#ifdef RAND_SCALE_BITS
constexpr std::uint32_t llk_rs_sfpu_rand_scale_bits = RAND_SCALE_BITS;
#else
constexpr std::uint32_t llk_rs_sfpu_rand_scale_bits = 0x40000000u; // 2.0f
#endif
#ifdef RAND_SEED
constexpr std::uint32_t llk_rs_sfpu_rand_seed = RAND_SEED;
#else
constexpr std::uint32_t llk_rs_sfpu_rand_seed = 0x12345678u;
#endif
#ifdef SFPU_SCAN_CHAIN
constexpr std::uint32_t llk_rs_sfpu_scan_chain = SFPU_SCAN_CHAIN;
#else
constexpr std::uint32_t llk_rs_sfpu_scan_chain = 0;
#endif
#ifdef SFPU_CUMSUM_COMPENSATED
constexpr std::uint32_t llk_rs_sfpu_cumsum_compensated = SFPU_CUMSUM_COMPENSATED;
#else
constexpr std::uint32_t llk_rs_sfpu_cumsum_compensated = 0;
#endif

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
    std::uint32_t iterations;
    std::uint32_t vector_mode;
    std::uint32_t approx_mode;
    std::uint32_t fast_mode;
    std::uint32_t stable_sort;
    std::uint32_t clamp_negative;
    std::uint32_t fused_sort;
    std::uint32_t shift_amount;
    std::uint32_t polygamma_n_bits;
    std::uint32_t polygamma_scale_bits;
    std::uint32_t relu_min_int_threshold;
    std::uint32_t relu_max_threshold;
    std::uint32_t softplus_beta;
    std::uint32_t softplus_beta_recip;
    std::uint32_t softplus_threshold;
    std::uint32_t rand_from_bits;
    std::uint32_t rand_scale_bits;
    std::uint32_t rand_seed;
    std::uint32_t scan_chain;
    std::uint32_t cumsum_compensated;
    std::uint32_t llk_asserts;
};

extern "C"
{
    void llk_rs_sfpu_init(const LlkRsSfpuConfig* config);
    void llk_rs_sfpu_tile_loop(const LlkRsSfpuConfig* config);
}

// The Rust test's code for this thread, as assembly inside a function that is never called. The compiler keeps the
// assembly of the branch the variant's constants select and drops the rest, so a variant carries its own operation's
// math build alone, and one whose operation has no port carries no Rust at all.
[[gnu::used]] static void llk_rs_sfpu_code()
{
    if (llk_rs_sfpu_variant)
    {
#if defined(LLK_TRISC_UNPACK)
#include "rust/gen/eltwise_unary_sfpu_test_unpack.inc"
#elif defined(LLK_TRISC_MATH)
#include "rust/gen/eltwise_unary_sfpu_test_math.inc"
#elif defined(LLK_TRISC_PACK)
#include "rust/gen/eltwise_unary_sfpu_test_pack.inc"
#endif
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS)
    const FormatConfig& formats = params.formats;
#endif

    if constexpr (!llk_rs_sfpu_variant)
    {
        run_cpp_kernel(params);
    }
    else
    {
        // The ports so far are the operations' float kernels, and the Rust unpack does not swap faces: integer data and
        // a transpose of faces take the C++ test. The three threads see the same arguments, so they agree.
        const bool integer_data = formats.math == ckernel::to_underlying(DataFormat::Int32) || formats.math == ckernel::to_underlying(DataFormat::UInt32) ||
                                  formats.math == ckernel::to_underlying(DataFormat::UInt16) || formats.math == ckernel::to_underlying(DataFormat::Int8) ||
                                  formats.math == ckernel::to_underlying(DataFormat::UInt8);
        if (integer_data || params.UNPACK_TRANSPOSE_FACES)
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
        config.iterations                   = ITERATIONS;
        config.vector_mode                  = ckernel::to_underlying(VECTOR_MODE);
        config.approx_mode                  = APPROX_MODE;
        config.fast_mode                    = FAST_MODE;
        config.stable_sort                  = STABLE_SORT;
        config.clamp_negative               = CLAMP_NEGATIVE;
        config.fused_sort                   = FUSED_SORT;
        config.shift_amount                 = llk_rs_sfpu_shift_amount;
        config.polygamma_n_bits             = llk_rs_sfpu_polygamma_n_bits;
        config.polygamma_scale_bits         = llk_rs_sfpu_polygamma_scale_bits;
        config.relu_min_int_threshold       = llk_rs_sfpu_relu_min_int_threshold;
        config.relu_max_threshold           = llk_rs_sfpu_relu_max_threshold;
        config.softplus_beta                = llk_rs_sfpu_softplus_beta;
        config.softplus_beta_recip          = llk_rs_sfpu_softplus_beta_recip;
        config.softplus_threshold           = llk_rs_sfpu_softplus_threshold;
        config.rand_from_bits               = llk_rs_sfpu_rand_from_bits;
        config.rand_scale_bits              = llk_rs_sfpu_rand_scale_bits;
        config.rand_seed                    = llk_rs_sfpu_rand_seed;
        config.scan_chain                   = llk_rs_sfpu_scan_chain;
        config.cumsum_compensated           = llk_rs_sfpu_cumsum_compensated;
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
}

#endif // LLK_RS_SFPU_TEST
