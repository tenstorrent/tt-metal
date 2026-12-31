// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The unary datacopy test written in Rust, as the harness compiles it on Blackhole in place of
// sources/eltwise_unary_datacopy_test.cpp (python_tests/helpers/rust_kernels.py): the test itself is
// eltwise_unary_datacopy_test.rs beside this file, on the kernels of tt_llk_blackhole/rust, and the harness links
// each TRISC's build of that crate with this file. This file is the bridge: it takes the variant's configuration
// from the harness's generated build.h and run-time arguments and hands it to the Rust code. The perf zones and the
// harness's stand-ins for a thread that a perf run leaves out stay here, with the harness's headers they come from.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals the harness's C++ LLK headers declare
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// `Config` in eltwise_unary_datacopy_test.rs: the two must agree field by field.
struct LlkRsDatacopyConfig
{
    std::uint32_t unpack_a_src;
    std::uint32_t unpack_b_src;
    std::uint32_t unpack_a_dst;
    std::uint32_t unpack_b_dst;
    std::uint32_t math;
    std::uint32_t pack_src;
    std::uint32_t pack_dst;
    std::uint32_t num_faces;
    std::uint32_t num_blocks;
    std::uint32_t num_tiles_in_block;
    std::uint32_t dst_index;
    std::uint32_t buffer_a;
    std::uint32_t buffer_a_tile_size;
    std::uint32_t buffer_res;
    std::uint32_t buffer_res_tile_size;
    std::uint32_t loop_factor;
    std::uint32_t block_ct_dim;
    std::uint32_t block_rt_dim;
    std::uint32_t is_fp32_dest_acc_en;
    std::uint32_t unpack_to_dest;
    std::uint32_t tilize_en;
    std::uint32_t dest_sync_full;
    std::uint32_t reinit_per_tile;
    std::uint32_t preserve_zero_flag_first;
    std::uint32_t is_int_fpu_en;
    std::uint32_t perf_run_type;
    std::uint32_t llk_asserts;
};

extern "C"
{
    void llk_rs_datacopy_init(const LlkRsDatacopyConfig* config);
    void llk_rs_datacopy_tile_loop(const LlkRsDatacopyConfig* config);
    void llk_rs_datacopy_uninit(const LlkRsDatacopyConfig* config);
}

#if defined(LLK_TRISC_UNPACK)

// MATH_ISOLATE's stand-in for the unpack thread: data-valids with nothing unpacked. Blackhole's tilize posts SrcB
// for every tile, the plain unpack only with an FP32 Dst.
extern "C" void llk_test_perf_unpack_set_valid(const std::uint32_t iterations)
{
    _perf_unpack_stream_set_valid</* src A */ true, /* src B */ tilize_en || is_fp32_dest_acc_en, PERF_RUN_TYPE>(iterations);
}

#elif defined(LLK_TRISC_MATH)

// UNPACK_ISOLATE's stand-in for the math thread: takes the Src banks without using them.
extern "C" void llk_test_perf_math_clear_valid(const std::uint32_t iterations)
{
    _perf_math_stream_clear_valid</* src A */ true, /* src B */ true, PERF_RUN_TYPE>(iterations);
}

#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const int DST_INDEX                    = params.DST_INDEX;
    const Operand& buffer_A                = params.buffer_A;
    const Operand& buffer_Res              = params.buffer_Res;
#endif

    static_assert(!(REINIT_PER_TILE && tilize_en), "per-tile init reissue covers the unpack_A copy only");
    static_assert(!(PRESERVE_ZERO_FLAG_FIRST && tilize_en), "only the copy init sets the zero flag; tilize_init does not");

    // Static, not on the stack: a TRISC's stack is 512 bytes, and the kernels' frames come on top of the harness's.
    static LlkRsDatacopyConfig config;
    config.unpack_a_src             = formats.unpack_A_src;
    config.unpack_b_src             = formats.unpack_B_src;
    config.unpack_a_dst             = formats.unpack_A_dst;
    config.unpack_b_dst             = formats.unpack_B_dst;
    config.math                     = formats.math;
    config.pack_src                 = formats.pack_src;
    config.pack_dst                 = formats.pack_dst;
    config.num_faces                = num_faces;
    config.num_blocks               = static_cast<std::uint32_t>(NUM_BLOCKS);
    config.num_tiles_in_block       = NUM_TILES_IN_BLOCK;
    config.dst_index                = static_cast<std::uint32_t>(DST_INDEX);
    config.buffer_a                 = buffer_A[0];
    config.buffer_a_tile_size       = buffer_A[1] - buffer_A[0];
    config.buffer_res               = buffer_Res[0];
    config.buffer_res_tile_size     = buffer_Res[1] - buffer_Res[0];
    config.loop_factor              = LOOP_FACTOR;
    config.block_ct_dim             = BLOCK_CT_DIM;
    config.block_rt_dim             = BLOCK_RT_DIM;
    config.is_fp32_dest_acc_en      = is_fp32_dest_acc_en;
    config.unpack_to_dest           = unpack_to_dest;
    config.tilize_en                = tilize_en;
    config.dest_sync_full           = dest_sync == ckernel::DstSync::SyncFull;
    config.reinit_per_tile          = REINIT_PER_TILE;
    config.preserve_zero_flag_first = PRESERVE_ZERO_FLAG_FIRST;
#ifdef FORMAT_INT32
    config.is_int_fpu_en = true;
#else
    config.is_int_fpu_en = false;
#endif
    config.perf_run_type = static_cast<std::uint32_t>(PERF_RUN_TYPE);
#ifdef ENABLE_LLK_ASSERT
    config.llk_asserts = true;
#else
    config.llk_asserts = false;
#endif

    {
        START_PERF_MEASURE("INIT")
        llk_rs_datacopy_init(&config);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        llk_rs_datacopy_tile_loop(&config);
        PROFILER_SYNC();
    }
    llk_rs_datacopy_uninit(&config);
}
