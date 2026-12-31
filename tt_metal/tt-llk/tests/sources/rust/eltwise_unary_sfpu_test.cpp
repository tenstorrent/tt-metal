// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The unary SFPU test written in Rust, as the harness compiles it on Blackhole in place of
// sources/eltwise_unary_sfpu_test.cpp for a variant whose operation the Rust test has (a file in sfpu_ops/:
// python_tests/helpers/rust_kernels.py). The test itself is eltwise_unary_sfpu_test.rs beside this file, on the
// kernels of tt_llk_blackhole/rust, and the harness links each TRISC's build of that crate with this file.
//
// This file is the bridge. It includes the C++ test, whose kernels are the fall-back for the builds the Rust test
// does not cover (LLK_RS_SFPU_TEST below), and picks between the two: for the Rust test it takes the variant's
// configuration from the harness's generated build.h and run-time arguments and hands it over. In a build that
// calls nothing of the Rust test's library the linker leaves it out.

// The C++ test's headers, ahead of the name change below.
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

// The Rust test covers functional builds; a throttled matmul's ADDR_MOD_6 pattern stays with the C++ kernel.
#if !defined(LLK_PROFILER) && !defined(SPEED_OF_LIGHT) && !(defined(MM_THROTTLE) && MM_THROTTLE > 0)
#define LLK_RS_SFPU_TEST
// The C++ test's kernels become the fall-back; run_kernel itself is below.
#define run_kernel run_cpp_kernel
#endif

#include "../eltwise_unary_sfpu_test.cpp"

#ifdef LLK_RS_SFPU_TEST
#undef run_kernel

// The variants the Rust test covers: the whole path.
constexpr bool llk_rs_sfpu_variant = PERF_RUN_TYPE == PerfRunType::L1_TO_L1;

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

// `Config` in eltwise_unary_sfpu_test.rs: the two must agree field by field.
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
        // The Rust unpack does not swap faces: a transpose of faces takes the C++ test. The three threads see the same
        // arguments, so they agree.
        if (params.UNPACK_TRANSPOSE_FACES)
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
