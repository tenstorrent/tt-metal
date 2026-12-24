// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// On Blackhole the unary datacopy test is written in Rust: the test itself is
// sources/rust/eltwise_unary_datacopy_test.rs and the kernels it runs are tt_llk_blackhole/rust. The first half of
// this file is what the harness compiles there. It takes the variant's configuration from the harness's generated
// build.h and run-time arguments, hands it to the Rust code, and pulls that code in as the assembly
// tt_llk_blackhole/rust/build.sh wrote (rust/gen/, one file per TRISC):
//
//     tt_llk_blackhole/rust/build.sh tests/sources/rust/eltwise_unary_datacopy_test.rs
//
// run before pytest whenever the Rust sources change. The perf zones and the harness's stand-ins for a thread that
// a perf run leaves out stay here, with the harness's headers they come from.
//
// The other architectures have no Rust LLK: the second half is their test, the C++ one, as it was.
// LLK_EXTRA_DEFINES=LLK_NO_RUST in pytest's environment builds it on Blackhole too.

#if defined(ARCH_BLACKHOLE) && !defined(LLK_NO_RUST)

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

#if !__has_include("rust/gen/eltwise_unary_datacopy_test_unpack.inc")
#error "no rust/gen/: run tt_llk_blackhole/rust/build.sh tests/sources/rust/eltwise_unary_datacopy_test.rs"
#endif

// Globals the harness's C++ LLK headers declare
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// `Config` in rust/eltwise_unary_datacopy_test.rs: the two must agree field by field.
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

#include "rust/gen/eltwise_unary_datacopy_test_unpack.inc"

// MATH_ISOLATE's stand-in for the unpack thread: data-valids with nothing unpacked. Blackhole's tilize posts SrcB
// for every tile, the plain unpack only with an FP32 Dst.
extern "C" void llk_test_perf_unpack_set_valid(const std::uint32_t iterations)
{
    _perf_unpack_stream_set_valid</* src A */ true, /* src B */ tilize_en || is_fp32_dest_acc_en, PERF_RUN_TYPE>(iterations);
}

#elif defined(LLK_TRISC_MATH)

#include "rust/gen/eltwise_unary_datacopy_test_math.inc"

// UNPACK_ISOLATE's stand-in for the math thread: takes the Src banks without using them.
extern "C" void llk_test_perf_math_clear_valid(const std::uint32_t iterations)
{
    _perf_math_stream_clear_valid</* src A */ true, /* src B */ true, PERF_RUN_TYPE>(iterations);
}

#elif defined(LLK_TRISC_PACK)

#include "rust/gen/eltwise_unary_datacopy_test_pack.inc"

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

#else // the C++ test

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                = params.buffer_A;
#endif
    const std::uint32_t num_tiles           = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(tilize_en, num_tiles, num_faces);

    static_assert(!(REINIT_PER_TILE && tilize_en), "per-tile init reissue covers the unpack_A copy only");
    const auto unpack_A_init = [&]()
    {
        _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */,
            0 /* within_face_16x16_transpose */,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            formats.unpack_A_src,
            formats.unpack_A_dst);
    };
    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);
        // The op init production reissues on every copy_tile_init / tilize_init, after the one-off hw_configure.
        if constexpr (!tilize_en)
        {
            unpack_A_init();
        }
        else
        {
            _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, BLOCK_CT_DIM, FACE_R_DIM, false /* narrow_tile */, num_faces);
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // MATH_ISOLATE must fake the dvalids unpack would post. Blackhole tilize
            // always posts SrcB (UNP_ZEROSRC) per tile regardless of dest acc;
            // non-tilize unpack_A posts SrcB only for FP32 dest acc. Leaving unpack
            // idle here deadlocks math.
            if constexpr (!unpack_to_dest)
            {
                _perf_unpack_stream_set_valid</* src A */ true, /* src B */ tilize_en || is_fp32_dest_acc_en, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (!tilize_en)
                {
                    for (std::uint32_t i = 0; i < num_tiles; ++i)
                    {
                        if constexpr (REINIT_PER_TILE)
                        {
                            unpack_A_init();
                        }
                        _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                            L1_ADDRESS(buffer_A[i]), formats.unpack_A_src, formats.unpack_A_dst);
                    }
                }
                else
                {
                    for (std::uint32_t i = 0; i < BLOCK_RT_DIM; i++)
                    {
                        const std::uint32_t read_offset = i * BLOCK_CT_DIM;
                        for (std::uint32_t j = 0; j < BLOCK_CT_DIM; j++)
                        {
                            _llk_unpack_tilize_wrapper_(
                                L1_ADDRESS(buffer_A[read_offset]),
                                j,
                                formats.unpack_A_src,
                                formats.unpack_A_dst,
                                0 /* block_ct_dim */,
                                FACE_R_DIM,
                                num_faces,
                                false /* narrow_tile */);
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    if constexpr (tilize_en)
    {
        _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, num_faces);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#ifdef FORMAT_INT32
const bool is_int_fpu_en = true;
#else
const bool is_int_fpu_en = false;
#endif

#include "llk_lib_math_wrappers.h"
#include "llk_lib_unpack_wrappers.h"
#include "params.h"

using namespace ckernel;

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
#endif
    const std::uint32_t num_tiles           = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(tilize_en, num_tiles, num_faces);

    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    const auto datacopy_init = [&]()
    {
        _llk_math_eltwise_unary_datacopy_init_wrapper_<
            DataCopyType::A2D,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            is_int_fpu_en,
            llk_test_pack_mode_v<false, tilize_en>>(tensor_shape, formats.math);
        if constexpr (!tilize_en)
        {
            // copy_tile_init also sets the Src zero flag from the CB's unpack dst format; tilize_init does not.
            math::_configure_copy_zero_flag_state_(formats.unpack_A_dst);
        }
    };
    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        static_assert(!(PRESERVE_ZERO_FLAG_FIRST && tilize_en), "only the copy init sets the zero flag; tilize_init does not");
        if constexpr (PRESERVE_ZERO_FLAG_FIRST)
        {
            // Leave the Src zero flag at preserve, as transpose_dest or the reduce mov phase would, so the copy init
            // must flush it: otherwise an fp8 zero reads back as 2^-15 in fp32 Dest.
            math::_configure_preserve_zero_flag_state_();
        }
        datacopy_init();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (unpack_to_dest)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                    {
                        for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                        {
                            if constexpr (REINIT_PER_TILE)
                            {
                                datacopy_init();
                            }
                            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                DST_INDEX + tile_num, formats.math, formats.math, tensor_shape);
                        }
                    }
                }
            }
            else
            {
                _perf_math_stream_clear_valid</* src A */ true, /* src B */ true, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Unpack-to-dest fills dest in unpack; math has no source consumer
            // and must not wait on unpack dvalids, so its per-tile reinit
            // variant times the reissued init alone.
            if constexpr (!unpack_to_dest || REINIT_PER_TILE)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                    {
                        for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                        {
                            LLK_ASSERT(
                                (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                "tile_num exceeds max dest tiles");
                            if constexpr (REINIT_PER_TILE)
                            {
                                datacopy_init();
                            }
                            if constexpr (!unpack_to_dest)
                            {
                                _llk_math_eltwise_unary_datacopy_wrapper_<
                                    DataCopyType::A2D,
                                    dest_sync,
                                    is_fp32_dest_acc_en,
                                    BroadcastType::NONE,
                                    unpack_to_dest>(DST_INDEX + tile_num, formats.math, formats.math, tensor_shape);
                            }
                        }
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                    for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                    {
                        LLK_ASSERT(
                            (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "tile_num exceeds max dest tiles");
                        if constexpr (REINIT_PER_TILE)
                        {
                            datacopy_init();
                        }
                        _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            DST_INDEX + tile_num, formats.math, formats.math, tensor_shape);
                    }
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "params.h"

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
    const Operand& buffer_Res              = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, llk_test_pack_mode_v<false, tilize_en>>(
            formats.pack_src, formats.pack_dst, 16 * 16 * 4 /* tile_size */, FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_init_wrapper_<llk_test_pack_mode_v<false, tilize_en>, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                {
                    for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                    {
                        LLK_ASSERT(
                            (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "tile_num exceeds max dest tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                            DST_INDEX + tile_num, L1_ADDRESS(buffer_Res[block_num * NUM_TILES_IN_BLOCK + tile_num]));
                    }
                    // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                {
                    _llk_packer_wait_for_math_done_();
                    for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                    {
                        LLK_ASSERT(
                            (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "tile_num exceeds max dest tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                            DST_INDEX + tile_num, L1_ADDRESS(buffer_Res[block_num * NUM_TILES_IN_BLOCK + tile_num]));
                    }
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif

#endif // ARCH_BLACKHOLE
