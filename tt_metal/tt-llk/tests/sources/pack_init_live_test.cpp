// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Default pack inits through the compute API's path (pack_api_shim.h) between packs of two outputs of different format
// and width (Blackhole): the address modes, strides, X counter and MOP hw_configure left live, pack_strides_width and
// pack_mop_dirty.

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
    const int num_total_tiles               = NUM_TILES_IN_BLOCK * NUM_BLOCKS;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * num_total_tiles * num_faces;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);
        _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */,
            0 /* within_face_16x16_transpose */,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            formats.unpack_A_src,
            formats.unpack_A_dst);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                _perf_unpack_stream_set_valid</* src A */ true, /* src B */ is_fp32_dest_acc_en, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int tile = 0; tile < num_total_tiles; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                        L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
                }
            }
        }
        PROFILER_SYNC();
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
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * NUM_BLOCKS * NUM_TILES_IN_BLOCK * num_faces;

    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    {
        START_PERF_MEASURE("INIT")
        _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, is_int_fpu_en, PackMode::Default>(
            tensor_shape, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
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
                    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
                    {
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                        {
                            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                DST_INDEX + tile, formats.math, formats.math, tensor_shape);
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
            if constexpr (!unpack_to_dest)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
                    {
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                        {
                            LLK_ASSERT(
                                ((DST_INDEX + tile) < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                "Block tile index exceeds maximum destination tiles");
                            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                DST_INDEX + tile, formats.math, formats.math, tensor_shape);
                        }
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                    {
                        LLK_ASSERT(
                            ((DST_INDEX + tile) < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            DST_INDEX + tile, formats.math, formats.math, tensor_shape);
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

#include "llk_pack.h"
using ckernel::PackMode;
#include "llk_pack_common.h"
#include "params.h"
// Outputs A (CB 16, the test's output format) and B (CB 17, alt_pack_dst from alt_pack_src) as the JIT's arrays describe them.
#define PACK_API_SHIM_OUT2        17
#define PACK_API_SHIM_OUT2_FORMAT ckernel::to_underlying(alt_pack_dst)
#define PACK_API_SHIM_OUT2_SRC    ckernel::to_underlying(alt_pack_src)
#include "pack_api_shim.h"
static_assert(!ckernel::packer::pack_strides_writer<1>, "an untilize header is linked: llk_pack_init_live is false and this test would not run the live path");
static_assert(unpack_to_dest || llk_pack_init_live_kernel<is_fp32_dest_acc_en, is_fp32_dest_acc_en>(), "the live init path must be taken by this kernel");
static_assert(
    init_mode != 'R' || !unpack_to_dest || pack_api_shim::pack_reconfig_table_ok<is_fp32_dest_acc_en, false>(),
    "the one-tile wait form of mode R must have a profile table: this kernel would not run it");
static_assert(PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "pack_init_live_test.cpp has no isolate run types: the pack loop waits for math");
static_assert(
    ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(pack_src_format, pack_dst_format, pack_tile_face_r_dim, pack_tile_num_faces),
    "the live MOP path must be taken by this kernel: the z and m modes would otherwise rewrite the MOP on every init");

// llk_pack_mop_live counts the default tile an absent output (an unused CB slot, hw_startup's default CB on a core without one) configures:
// four faces of FACE_R_DIM rows. A kernel whose present CBs are two faces must not keep hw_configure's MOP live; these are compile time
// checks (they run in every build of this test, hardware free). Two present CBs, two unused slots.
namespace pack_mop_live_check
{
constexpr unsigned char f16b      = static_cast<unsigned char>(DataFormat::Float16_b);
constexpr unsigned char inv       = static_cast<unsigned char>(DataFormat::Invalid);
constexpr unsigned char fmt[4]    = {f16b, inv, f16b, inv};
constexpr unsigned char rows[4]   = {16, 16, 16, 16};
constexpr unsigned char faces4[4] = {4, 4, 4, 4};
constexpr unsigned char faces2[4] = {2, 4, 2, 4}; // the unused slots keep the default tile
constexpr unsigned char faces1[4] = {1, 4, 1, 4};
static_assert(ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows, faces4), "four face CBs keep the one-tile MOP live");
static_assert(!ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows, faces2), "two face CBs next to an absent output must not");
static_assert(!ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows, faces1), "one face CBs next to an absent output must not");
// hw_configure of an absent output writes the one-tile MOP of the default tile. Present CBs of another geometry, whatever the unused
// slots hold, must not keep that MOP live: the later one-tile inits write theirs.
constexpr unsigned char rows8[4]        = {8, 16, 8, 16}; // eight row faces next to unused slots of the default tile
constexpr unsigned char rows8_all[4]    = {8, 8, 8, 8};   // the unused slots carry the present CBs' geometry
constexpr unsigned char faces2_all[4]   = {2, 2, 2, 2};
constexpr unsigned char rows_default[4] = {16, 16, 16, 16};
constexpr unsigned char faces4_slot[4]  = {4, 2, 4, 2}; // default present CBs, unused slots of another geometry: still the default tile
static_assert(!ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows8, faces4), "eight row CBs next to an absent output must not");
static_assert(!ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows8_all, faces4), "eight row CBs next to an absent output must not");
static_assert(!ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows8, faces2), "eight row, two face CBs next to an absent output must not");
static_assert(!ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows_default, faces2_all), "two face CBs next to an absent output must not");
static_assert(ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt, fmt, rows_default, faces4_slot), "default CBs keep the MOP live whatever the unused slots hold");
// With no absent output the present CBs' own geometry is what hw_configure and every init write: a shared tiny tile stays live.
constexpr unsigned char fmt_all[4] = {f16b, f16b, f16b, f16b};
static_assert(ckernel::packer::llk_pack_mop_live<is_fp32_dest_acc_en, DST_SYNC_MODE>(fmt_all, fmt_all, rows8_all, faces2_all), "no absent output: a shared geometry is live");
} // namespace pack_mop_live_check

// The compute API's default pack inits between packs of two outputs of different widths, after hw_configure kept the
// default program live: init_mode 'n' none, 'l' the one-tile init, 'c' a counted init of one tile, 's' a counted init that
// skips the address modes and strides, 'p' the one-tile init after another program's state: before hw_configure the kernel leaves the
// untilize address modes, strides and a short X counter (what a pack_rows or untilize op before it leaves), and hw_configure must
// restore the default program's, because the live inits no longer do. 'w' the one-tile init after the strides of the other output's
// width were left live (the reconfigure's own stride write is overwritten): the init alone must write the strides of its output.
// 'z' a zero-output init then the one-tile init, 'm' a two-tile init then the one-tile init (both leave pack_mop_dirty set),
// 'x' llk_pack_init_mutex_ADC's init of two tiles (the LLK call, _llk_pack_init_ with mutex_ADC) then the one-tile init: it must mark the MOP dirty too.
// 'r' and 'R' the compute API's reconfigure itself (a constant and a run-time output), with no init.
#if defined(ARCH_BLACKHOLE) && PACK_API_SHIM_PR
// one 32x32 tile of each output format, as the python side reads them (PAGE in test_pack_init_live.py)
constexpr std::uint32_t PAGE_BYTES_FLOAT32  = 4096;
constexpr std::uint32_t PAGE_BYTES_BFP8_B   = 1088;
constexpr std::uint32_t PAGE_BYTES_FLOAT16B = 2048;

static inline std::uint32_t alt_page_bytes(const std::uint32_t fmt)
{
    return fmt == static_cast<std::uint32_t>(DataFormat::Float32)
               ? PAGE_BYTES_FLOAT32
               : (fmt == static_cast<std::uint32_t>(DataFormat::Bfp8_b) ? PAGE_BYTES_BFP8_B : PAGE_BYTES_FLOAT16B);
}

inline void live_init(const std::uint32_t cb)
{
    if constexpr (init_mode == 'l' || init_mode == 'p' || init_mode == 'w')
    {
        pack_api_shim::pack_init(cb);
    }
    else if constexpr (init_mode == 'c')
    {
        pack_api_shim::pack_init(cb, 1);
    }
    else if constexpr (init_mode == 'z')
    {
        pack_api_shim::pack_init<PackMode::Default, true>(cb);
        pack_api_shim::pack_init(cb);
    }
    else if constexpr (init_mode == 'm')
    {
        pack_api_shim::pack_init(cb, 2);
        pack_api_shim::pack_init(cb);
    }
    else if constexpr (init_mode == 'x')
    {
        _llk_pack_init_<PackMode::Default, false /*zero_output*/, false /*skip_addrmod_config*/, false /*skip_packer_strides*/, true /*mutex_ADC*/>(
            pack_src_format[cb], FACE_R_DIM, TILE_C_DIM, 4 /*num_faces*/, 2 /*num_tiles*/, false /*skip_bh_tilize_workaround*/);
        pack_api_shim::pack_init(cb);
    }
    else if constexpr (init_mode == 's')
    {
        // SDPA streaming's MOP-only refresh: the strides the reconfigure wrote stay.
        pack_api_shim::pack_init<PackMode::Default, false, true, true>(cb, 1);
    }
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const int DST_INDEX                    = params.DST_INDEX;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
#if defined(ARCH_BLACKHOLE) && PACK_API_SHIM_PR
    constexpr std::uint32_t cb_a = PACK_API_SHIM_OUT, cb_b = PACK_API_SHIM_OUT2;
    const std::uint32_t fmt_a   = formats.pack_dst;
    const std::uint32_t fmt_b   = static_cast<std::uint32_t>(alt_pack_dst);
    const std::uint32_t src_b   = static_cast<std::uint32_t>(alt_pack_src);
    const std::uint32_t page_a  = alt_page_bytes(fmt_a);
    const std::uint32_t page_b  = alt_page_bytes(fmt_b);
    const std::uint32_t tiles_a = ((static_cast<std::uint32_t>(NUM_BLOCKS) + 1) / 2) * NUM_TILES_IN_BLOCK;
    const std::uint32_t base_a  = L1_ADDRESS(buffer_Res[0]);
    // output B starts at the next 1 KB after the tiles of A (the python side reads it from the same offset)
    const std::uint32_t base_b = base_a + ((tiles_a * page_a + 1023) & ~1023u) / 16;
    {
        START_PERF_MEASURE("INIT")
        if constexpr (init_mode == 'p')
        {
            // Another program's state, as the previous op of the core leaves it: untilize address modes, untilize strides (the z stride
            // differs from the default's), an X counter of four datums. The default program the packs below need is hw_configure's.
            _llk_pack_configure_addrmod_<PackMode::Untilize>();
            ckernel::packer::set_packer_strides<PackMode::Untilize>(static_cast<std::uint32_t>(formats.pack_src), TILE_C_DIM);
            TTI_SETADCXX(p_setadc::PAC, 3, 0x0);
        }
        pack_api_shim::pack_hw_configure<is_fp32_dest_acc_en>(cb_a, page_a / 16);
        pack_api_shim::pack_init(cb_a);
        if constexpr (init_mode == 'r' || init_mode == 'R')
        {
            pack_api_shim::cb_bind(cb_a, base_a, page_a / 16, tiles_a);
            pack_api_shim::cb_bind(cb_b, base_b, page_b / 16, tiles_a);
        }
        if constexpr (init_mode == 'R')
        {
            // what a one-tile pack_block leaves (llk_pack_block<1>): the run-time reconfigure of a 32 bit output under an unpack to DEST
            // takes the one-tile wait form, whose profile table is the path this mode checks
            ckernel::packer::pack_short_block = true;
        }
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        // cur follows the hardware across repetitions: an odd last block leaves output B configured for the next loop's block 0
        std::uint32_t cur = 0;
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
        {
            for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
            {
                _llk_packer_wait_for_math_done_();
                const std::uint32_t out = block & 1;
                const std::uint32_t fmt = out ? fmt_b : fmt_a;
                if (out != cur)
                {
                    if constexpr (init_mode == 'r')
                    {
                        if (out)
                        {
                            pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en, cb_b>();
                        }
                        else
                        {
                            pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en, cb_a>();
                        }
                    }
                    else if constexpr (init_mode == 'R')
                    {
                        pack_api_shim::pack_reconfig_data_format<is_fp32_dest_acc_en>(out ? cb_b : cb_a);
                    }
                    else
                    {
                        _llk_pack_reconfig_data_format_<is_fp32_dest_acc_en>(
                            out ? src_b : static_cast<std::uint32_t>(formats.pack_src), fmt, out ? page_b : page_a);
                        if constexpr (init_mode == 'w')
                        {
                            const std::uint32_t stale_src = out ? static_cast<std::uint32_t>(formats.pack_src) : src_b;
                            ckernel::packer::set_packer_strides<PackMode::Default, false, false, false, is_fp32_dest_acc_en>(stale_src, TILE_C_DIM);
                            ckernel::packer::pack_strides_width = ckernel::datum_size_in_bytes(stale_src);
                        }
                        live_init(out ? cb_b : cb_a);
                    }
                    cur = out;
                }
                const std::uint32_t page  = out ? page_b : page_a;
                const std::uint32_t first = (block >> 1) * NUM_TILES_IN_BLOCK;
                const std::uint32_t addr0 = (out ? base_b : base_a) + first * (page / 16);
                for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                {
                    _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default, false, llk_pack_rmw_per_tile<is_fp32_dest_acc_en, PackMode::Default>>(
                        DST_INDEX + tile, addr0 + tile * (page / 16));
                }
                _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
#endif
}
#endif
