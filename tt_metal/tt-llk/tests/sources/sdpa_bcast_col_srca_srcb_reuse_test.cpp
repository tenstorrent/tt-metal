// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ADVANCE TEST: covers experimental LLK sdpa_bcast_col_srca_srcb_reuse (tt-metal#47554 / tt-blaze#1971), promoted
// into tt_llk_blackhole/llk_lib/experimental/ on main by #53295. The includes below resolve through the canonical -I;
// the demo-fork shadow tree this test was first written against no longer exists.
//
// What the op does (tt-blaze#1971): the softmax scale / normalize step, as a *DEST-to-DEST* eltwise. Unlike the
// sibling srcb_reuse primitive, this variant reuses DEST for BOTH operands, so NOTHING it computes comes from an
// unpacked operand:
//   - Its MOP body is [MOVD2A, MOVD2A, ELWMUL] (the two MOVD2As are a replay buffer), so SrcA rows 0-7 are REFILLED
//     FROM DEST[dst_index] immediately before every ELWMUL, and every addrmod has .srca.incr = 0. An unpacked SrcA
//     tile is overwritten before it can be read -- feeding one makes the Elwmul(src_A, src_B_bcast) golden
//     unreachable, which is what this test used to assert against.
//   - Its ELWMUL carries CLR_NONE (vs CLR_A in the srcb-only variant) and the preamble waits on
//     STALLWAIT(WAIT_SFPU | SRCA_VLD | SRCB_VLD). Both dvalids are satisfied by the demo's
//     _llk_unpack_A_sdpa_set_srca_srcb_dummy_valid_() (sdpa.h:82) -- the SrcA+SrcB helper, NOT the SrcB-only one.
//   - The ELWMULs ACCUMULATE into DEST, and SrcA is a copy of DEST, so the op computes
//         DEST[dst] = DEST[dst] + DEST[dst] * broadcast_col(DEST[isrc])
//     i.e. an in-place scale-by-(1 + scale). This is exactly why the demo's SFPU side subtracts 1 from the scale it
//     produces (sdpa.h: "Without -1: bcast = prev * exp + prev  /  With -1: bcast = prev * exp"). Verified on p100a.
//   - The bullets above describe SDPA_OP == ELWMUL (the output correction). With SDPA_OP == ELWSUB (the softmax
//     max-subtract) the same [MOVD2A, MOVD2A, op] body runs with acc_to_dest == 0, like the production call, so it
//     OVERWRITES instead of accumulating: DEST[dst] = DEST[dst] - broadcast_col(DEST[isrc]).
//   - Both DEST indices are RAW DEST ROW offsets (TT_SETC16 of DEST_TARGET_REG_CFG_MATH_Offset), not tile indices,
//     so they are 64 apart per 32x32 dest tile.
//
// Geometry: the MOP covers two 8-row groups with dest.incr == 8, i.e. 16 CONTIGUOUS dest rows, and srcb.incr == 0 so
// both halves reuse the same 8 per-row scales. That is the demo's tile: an 8x32 logical tile packed into one 16x16
// DEST face ("Each tile is 8x32, which is the same as a full 16x16 face" -- sdpa.h:317), dest rows 0-7 holding
// logical columns 0-15 and rows 8-15 holding columns 16-31. The test therefore drives one 16x16 face per logical tile
// (num_faces == 1 on the unpack/pack side for NUM_TILES == 1, 4-face host tiles for NUM_TILES 4 and 8); the MATH mop
// still gets num_faces == 2, the only value its configure_mop LLK_ASSERT permits, which is where the "two 8-row
// chunks" come from.
//
// Modeled here:
//   1. Seed DEST[DST_ROW] with the operand tiles X (buffer_A) and DEST[SRC_ROW] with the column source P (buffer_B),
//      both via ordinary A2D datacopies. SRC_ROW != DST_ROW so the golden is a genuine two-operand function.
//   2. _llk_unpack_A_sdpa_set_srca_srcb_dummy_valid_() injects the STALL_UNPACK + SrcB and SrcA SET_DVALIDs (ZEROSRC,
//      no real data) that the math preamble's STALLWAIT(WAIT_SFPU | SRCA_VLD | SRCB_VLD) waits on.
//   3. _llk_math_sdpa_bcast_col_srca_srcb_reuse_preamble_(SRC_ROW) MOVD2Bs DEST[SRC_ROW] rows 0-7 -> SrcB rows 0-7,
//      then _llk_math_sdpa_bcast_col_srca_srcb_reuse_ runs the SRCB_BCAST_COL MOP over DEST[DST_ROW]. The execute
//      clears SrcA+SrcB (SETRWC CLR_AB) at the end — this variant has NO separate postamble.
//
// Signalling-only divergence vs the demo fork this test was first written against: the promoted execute drops
// `bool fused_signalling` (template position 8), making the output_granularity loop unconditional, and the promoted
// init gains a trailing defaulted `bool skip_addrmod=false`. Neither touches numerics; the call below is already on
// the promoted signature.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

using namespace ckernel;

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static constexpr DstSync DST_SYNC = DstSync::SyncHalf;

// NUM_TILES (SDPA_BCAST_NUM_TILES from python) is the op's num_tiles: the execute runs the MOP that many times, each
// run covering the next 16 contiguous DEST rows with the same 8 scales. X is seeded as X_TILES host tiles of num_faces
// 16x16 faces each, so its 16 * NUM_TILES rows are contiguous in DEST.
static constexpr std::uint32_t NUM_TILES = SDPA_BCAST_NUM_TILES;
static_assert(NUM_TILES % num_faces == 0, "NUM_TILES must be a whole number of host tiles");
static constexpr std::uint32_t X_TILES = NUM_TILES / num_faces;

// Each seed datacopy publishes paired SrcA and zero-SrcB valids per face; the SDPA helper then publishes SrcB before SrcA.
static constexpr std::uint32_t NUM_SEED_DATACOPIES = X_TILES + 1;

// DEST tile indices for the A2D seed datacopies (set_dst_write_addr scales these by 64 rows for Tile32x32):
//   tiles [0, X_TILES) hold the operand X that the op updates in place, tile X_TILES holds the column source P.
static constexpr std::uint32_t DST_TILE = 0;
static constexpr std::uint32_t SRC_TILE = X_TILES;

// ...and the same two locations as RAW DEST ROW offsets, which is what this primitive's preamble/execute take
// (TT_SETC16 of DEST_TARGET_REG_CFG_MATH_Offset, no tile-index scaling). SRC_ROW != DST_ROW is what makes the golden
// a real two-operand function instead of X * bcast_col(X).
static constexpr std::uint32_t DST_ROW = DST_TILE * 64;
static constexpr std::uint32_t SRC_ROW = SRC_TILE * 64;

// output_granularity gates how many tiles run between FPU_SFPU posts. Pin 1 to preserve per-tile FPU_SFPU cadence
// (matches the demo behavior). Pack drains each post so repeated perf iterations preserve the production handshake.
static constexpr std::uint32_t OUTPUT_GRANULARITY = 1;

// The face count MUST be a compile-time constant on the math thread: sdpa_bcast_col_srca_srcb_reuse_configure_addrmod
// feeds the ADDR_MOD dest.incr through a SETC16 whose immediate takes the "n" (integer-constant) asm constraint, so a
// runtime value trips "impossible constraint in 'asm'". `num_faces` below is the constexpr the python driver emits by
// passing NUM_FACES as a TEMPLATE parameter: the 16x16 faces per host tile on the unpack/pack side.
//
// The MATH mop needs a DIFFERENT count, which is why it is pinned locally instead of coming from python: 2 is the only
// value sdpa_bcast_col_srca_srcb_reuse_configure_mop's LLK_ASSERT permits, and on the MATH side it is the mop's
// inner-loop count -- the two 8-row ELWMUL chunks that together cover the tile's 16 dest rows (see the banner). It is
// a fixed property of the primitive, not a test parameter, so there is nothing for python to be the source of truth
// for.
static constexpr std::uint32_t MATH_MOP_NUM_FACES = 2;

// The Python driver selects the op (ELWSUB max-subtract or ELWMUL correction) and the MUL fidelity through params.h.
static constexpr EltwiseBinaryType SDPA_OP = ELTWISE_BINARY_OP;

#ifdef LLK_TRISC_UNPACK

// PRIMITIVE symbols under test (NOT the forked _api.h wrapper / compute_kernel_api entry).
// Resolved from the promoted experimental/ copy (landed on main via #53295); the demo-fork shadow tree this test was
// originally written against is gone.
//
// The promoted header still takes transpose_of_faces / unpack_src_format / unpack_dst_format params that the
// num_faces == 2 path we instantiate does not read, and the harness compiles with -Werror -Wunused-parameter. The
// offending params are on template bodies, so an include-only push/pop does not reach the instantiation point --
// suppress at file scope. Drop this once the promoted header is warning-clean (tracked in #53295).
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "experimental/llk_unpack_A_sdpa.h"
// Base unpack_A supplies the per-tile execute for both the DEST seed and the operand stream; llk_unpack_A_sdpa.h is
// init/mop-config + the dummy-SrcB-valid helper only.
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_B         = params.buffer_B;
#endif
    // num_faces 16x16 faces per host tile; each face is one of the op's 8x32 logical tiles (see the banner).
    // constexpr so the unpack init folds the shape the way main's brace-initialized one did; a runtime
    // make_tensor_shape_from_legacy here left the shape on the stack and cost INIT UNPACK_ISOLATE ~48 cycles.
    constexpr ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces);

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            num_faces /* unpA_num_faces */,
            num_faces /* unpB_num_faces */);

        // The op refills SrcA from DEST, so unpack only configures the two seed datacopies.
        _llk_unpack_A_init_<BroadcastType::NONE>(
            0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, tensor_shape, formats.unpack_A_src, formats.unpack_A_dst);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(NUM_SEED_DATACOPIES * num_faces);
                _perf_unpack_stream_set_valid<false, true, PERF_RUN_TYPE>(1);
                _perf_unpack_stream_set_valid<true, false, PERF_RUN_TYPE>(1);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < X_TILES; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE>(L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
                }
                _llk_unpack_A_<BroadcastType::NONE>(L1_ADDRESS(buffer_B[0]), formats.unpack_A_src, formats.unpack_A_dst);
                // The preamble waits on both valids even though neither carries an operand stream.
                _llk_unpack_A_sdpa_set_srca_srcb_dummy_valid_();
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

// PRIMITIVE symbol under test (NOT the forked _api.h wrapper / compute_kernel_api entry).
// The promoted srca_srcb addrmod helper (sdpa_bcast_col_srca_srcb_reuse_configure_addrmod) leaves its `num_faces`
// param unread on the ELWMUL paths we instantiate -- the dest.incr is a fixed 8 here, not derived from num_faces
// -- so suppress -Wunused-parameter on this thread too, at file scope for the same template-body reason as above.
// Unlike the sibling srcb_reuse header, this one needs no -Wunused-variable shim: its MOP-config locals are all read
// on the path we take. Drop this once the promoted header is warning-clean (tracked in #53295).
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "experimental/llk_math_sdpa_bcast_col_srca_srcb_reuse.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);
    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<DST_SYNC, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        t6_semaphore_init(semaphore::FPU_SFPU, 0 /* min_value */, NUM_TILES / OUTPUT_GRANULARITY /* max_value */);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(NUM_SEED_DATACOPIES * num_faces);
                _perf_math_stream_clear_valid<false, true, PERF_RUN_TYPE>(1);
                _perf_math_stream_clear_valid<true, false, PERF_RUN_TYPE>(1);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_<DST_SYNC>();
                }
                _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE>(tensor_shape, formats.math);
                for (std::uint32_t tile = 0; tile < X_TILES; ++tile)
                {
                    _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en>(
                        DST_TILE + tile, formats.math, formats.math, tensor_shape);
                }
                _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en>(SRC_TILE, formats.math, formats.math, tensor_shape);
                _llk_math_sdpa_bcast_col_srca_srcb_reuse_init_<SDPA_OP, NUM_TILES, MATH_FIDELITY>(MATH_MOP_NUM_FACES, 0 /* acc_to_dest */);
                t6_semaphore_wait_on_max<p_stall::STALL_MATH>(semaphore::FPU_SFPU);
                _llk_math_sdpa_bcast_col_srca_srcb_reuse_preamble_<DST_SYNC, is_fp32_dest_acc_en, false /* clear_dest */>(SRC_ROW);
                _llk_math_sdpa_bcast_col_srca_srcb_reuse_<
                    SDPA_OP,
                    NUM_TILES,
                    DST_SYNC,
                    is_fp32_dest_acc_en,
                    MATH_FIDELITY,
                    false /* clear_dest */,
                    false /* skip_signalling */,
                    OUTPUT_GRANULARITY>(DST_ROW);
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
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
    const std::uint32_t LOOP_FACTOR    = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT       = params.TILE_CNT;
    const std::uint32_t TILE_SIZE_PACK = params.TILE_SIZE_PACK;
    const Operand& buffer_Res          = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        // The one-face output needs explicit geometry; the wrapper defaults to a full tile.
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src, formats.pack_dst, TILE_SIZE_PACK, FACE_R_DIM, FACE_C_DIM, num_faces);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, FACE_C_DIM, num_faces);
        _llk_pack_dest_init_<DST_SYNC, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                // Preserve the production FPU_SFPU handshake (one post per tile) while pack otherwise stands in for
                // the absent consumer.
                for (std::uint32_t tile = 0; tile < NUM_TILES; ++tile)
                {
                    t6_semaphore_wait_on_zero<p_stall::STALL_PACK>(semaphore::FPU_SFPU);
                    t6_semaphore_get<p_stall::PACK>(semaphore::FPU_SFPU);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_packer_wait_for_math_done_();
                    for (std::uint32_t tile = 0; tile < NUM_TILES; ++tile)
                    {
                        t6_semaphore_get<p_stall::PACK>(semaphore::FPU_SFPU);
                    }
                }
                for (std::uint32_t i = 0; i < TILE_CNT; ++i)
                {
                    _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(i, L1_ADDRESS(buffer_Res[i]));
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
