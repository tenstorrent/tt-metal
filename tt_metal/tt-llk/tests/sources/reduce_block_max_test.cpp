// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Standalone block-based MAX-pool-along-ROW LLK test (experimental).
//
// Exercises the experimental reduce_block_max_row LLKs
// (experimental/llk_{math,unpack_AB}_reduce_custom{,_runtime}.h):
//
//   out[row] = max over the whole block width (REDUCE_BLOCK_CT_DIM tiles, 32 cols each)
//              of operand A, with the row-max landing in column [0] of the tile.
//
// The scaler B is a single face of 1.0 in F0 (the op's contract). The op does a
// pure MAX pool, so the scaler is a no-op multiplier here.
//
// This expands the Compute API (api/compute/reduce_custom.h) into its underlying
// _llk_* calls so the kernel runs inside the tt-llk harness. Compile-time
// (constexpr) switches, supplied by the Python driver, select the covered path:
//
//   * USE_RUNTIME   - the runtime (dynamic block_ct_dim) LLK family.
//   * CLOBBER_OP    - op run between init and reinit that overwrites the reduce
//                     MOP/addrmods: 0 = none, 1 = eltwise binary init (reprograms
//                     ALL addrmods + MOP, as matmul / sub_exp do in the SDPA inner
//                     loop), 2 = scramble ADDR_MOD_1/2/6 only (preserving ADDR_MOD_3
//                     + MOP, the narrow escape reinit_minimal expects), 3 = scramble
//                     ADDR_MOD_1/2/3/6 (preserving the MOP and replay buffer, the escape
//                     the addrmod-only reinit expects).
//   * REINIT_MODE   - re-arm the reduce config after the clobber, matching the SDPA
//                     inner-loop reinit paths: 0 = none, 1 = reinit_short (reprogram
//                     MOP + addrmods), 2 = reinit_minimal (ADDR_MOD_1/2/6 only),
//                     3 = reinit (all four addrmods; runtime only).
//   * RESPECT_TRIGGER   - split the block reduce into two half-width unpack MOP runs
//                     separated by a HW semaphore wait; the PACK thread plays the
//                     producer and posts the tokens. Requires an even BLOCK_CT_DIM.
//   * OVERLAP_FIRST_HALF - runtime family only: gate the first half on the early
//                     UNPACK_MATH_DONE token instead of FPU_SFPU.
//   * REDUCE_ROWS_PER_DEST - block reduces per dest section. Reduce r reads operand A
//                     tiles [r * REDUCE_BLOCK_CT_DIM, (r + 1) * REDUCE_BLOCK_CT_DIM) into
//                     DEST[r], with no dest sync between the reduces, as the SDPA and
//                     indexer_score kernels do. Pack writes DEST[0..ROWS) to result tiles 0..ROWS.
//   * dest_sync     - DEST_SYNC template: SyncHalf or SyncFull math/pack handshake.
//
// The compile-time short/minimal reinit lib fns are Blackhole-only, so the driver
// only requests those on Blackhole; the runtime reinit fns exist on both arches
// (runtime reinit_minimal is Blackhole-only).
//
// The trigger/overlap handshake here is driven by the test's own PACK thread as a
// stand-in for the SDPA packer two levels above the LLK: because operand A is
// pre-staged in L1, PACK posts the data-ready tokens up front (before it waits on
// math), which releases the split unpack. This exercises the split-MOP Z-counter
// continuity and the semaphore post/wait/get balance — it does NOT reproduce the
// SDPA case where run()#1 reduces genuinely-earlier-arriving data while the packer
// is still writing the second half (that needs a real block producer).
//
// Reference: on-silicon compute kernels
//   tests/tt_metal/tt_metal/test_kernels/misc/sdpa/reduce_block_max_row{,_runtime}/compute.cpp

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"
#include "tensor_shape.h"

using namespace ckernel;

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// RESPECT_TRIGGER / OVERLAP_FIRST_HALF are supplied by the Python driver (params.h).

// Math and pack use the reduce index as the DEST tile index, and neither the reduce LLKs
// nor _llk_pack_ bounds-check it. Keep all reduces inside one dest section.
static_assert(
    REDUCE_ROWS_PER_DEST >= 1 && REDUCE_ROWS_PER_DEST <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>(),
    "REDUCE_ROWS_PER_DEST must fit in one dest section");

#ifdef LLK_TRISC_UNPACK

#include "experimental/llk_unpack_AB_reduce_custom.h"
#include "experimental/llk_unpack_AB_reduce_custom_runtime.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const int num_faces_r_dim_A            = params.num_faces_r_dim_A;
    const Operand& buffer_A                = params.buffer_A;
    const Operand& buffer_B                = params.buffer_B;
#endif
    // 32x32 operand tile (2x2 faces) or 16x32 tiny tile (one face-row).
    TEST_TENSOR_SHAPE(tensor_shape, FACE_R_DIM, FACE_C_DIM, num_faces_r_dim_A, MAX_NUM_FACES_C_DIM);

    {
        START_PERF_MEASURE("INIT")
        // compute_kernel_hw_startup
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            tensor_shape.total_num_faces(),
            tensor_shape.total_num_faces(),
            TILE_SIZE_UNPACK_A,
            TILE_SIZE_UNPACK_B);

        if constexpr (USE_RUNTIME)
        {
            // reduce_block_max_row_init_runtime
            _llk_unpack_AB_reduce_block_max_row_init_runtime_<is_fp32_dest_acc_en>(REDUCE_BLOCK_CT_DIM, RESPECT_TRIGGER, tensor_shape);
        }
        else
        {
            // reduce_block_max_row_init
            _llk_unpack_AB_reduce_block_max_row_init_<REDUCE_BLOCK_CT_DIM, is_fp32_dest_acc_en, RESPECT_TRIGGER>(tensor_shape);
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
            // One scaler face for the whole block, then one full operand tile per UNPACR.
            if constexpr (perf_mock_mop<PERF_RUN_TYPE>()) // Wormhole: the same handshakes as one MOP stream
            {
                _perf_mock_srcb_reuse_<true>(REDUCE_BLOCK_CT_DIM, LOOP_FACTOR * REDUCE_ROWS_PER_DEST);
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR * REDUCE_ROWS_PER_DEST; ++loop)
                {
                    _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(1 /*iterations*/);
                    _perf_unpack_loop_set_valid<true /*set_a*/, false /*set_b*/>(REDUCE_BLOCK_CT_DIM /*iterations*/);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                // Block r of operand A is REDUCE_BLOCK_CT_DIM contiguous tiles; scaler B is a single tile of 1.0.
                for (std::uint32_t row = 0; row < REDUCE_ROWS_PER_DEST; ++row)
                {
                    const std::uint32_t address_a = L1_ADDRESS(buffer_A[row * REDUCE_BLOCK_CT_DIM]);
                    if constexpr (USE_RUNTIME)
                    {
                        _llk_unpack_AB_reduce_block_max_row_runtime_(address_a, L1_ADDRESS(buffer_B[0]), RESPECT_TRIGGER, OVERLAP_FIRST_HALF);
                    }
                    else
                    {
                        _llk_unpack_AB_reduce_block_max_row_<RESPECT_TRIGGER>(address_a, L1_ADDRESS(buffer_B[0]));
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    if constexpr (USE_RUNTIME)
    {
        _llk_unpack_AB_reduce_block_max_row_uninit_runtime_(RESPECT_TRIGGER, OVERLAP_FIRST_HALF);
    }
    else
    {
        _llk_unpack_AB_reduce_block_max_row_uninit_<RESPECT_TRIGGER>();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_reduce_custom.h"
#include "experimental/llk_math_reduce_runtime_custom.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"

// CLOBBER_OP selector: an op run between reduce init and reinit that overwrites the
// reduce config, so the reinit path must actually restore it (reconfig-escape guard).
//   0 = none.
//   1 = eltwise binary (ELWADD) init: reprograms ALL of ADDR_MOD_0..3 + the MOP — the
//       full escape that reinit_short (reprogram MOP + reconfigure all addrmods) restores.
//   2 = scramble ONLY ADDR_MOD_1/2, preserving ADDR_MOD_3 + the MOP — the narrow escape
//       reinit_minimal expects (it restores 1/2 and relies on 3 + MOP being intact, as
//       the real SDPA predecessors matmul / sub_exp / copy_tile_custom leave them).
//   3 = scramble ADDR_MOD_1/2/3 (every addrmod the reduce consumes), but preserve the MOP
//       and the replay buffer, which is the escape the addrmod-only reinit (mode 3) expects.
//       Unlike clobber 2 this also destroys ADDR_MOD_3.
static inline void clobber_reduce_config([[maybe_unused]] const ckernel::TensorShape& tensor_shape)
{
    // Plainly wrong (zeroed) addrmod: no counter advances at all, so a reduce that runs
    // with it writes every transposed row on top of row 0 instead of striding through the
    // faces.
    [[maybe_unused]] const ckernel::addr_mod_t zeroed = {
        .srca = {.incr = 0, .clr = 0, .cr = 0}, .srcb = {.incr = 0, .clr = 0, .cr = 0}, .dest = {.incr = 0, .clr = 0, .cr = 0}};

    if constexpr (CLOBBER_OP == 1)
    {
        // ELWADD requires LoFi (HiFi is multiply-only); fidelity is irrelevant here since
        // the op is never executed, only its init reconfigures the clobbered registers.
        _llk_math_eltwise_binary_init_<EltwiseBinaryType::ELWADD, BroadcastType::NONE, MathFidelity::LoFi, EltwiseBinaryReuseDestType::NONE>(
            tensor_shape, 0 /* acc_to_dest */);
    }
    else if constexpr (CLOBBER_OP == 2)
    {
        // Overwrite ADDR_MOD_1/2; leave ADDR_MOD_3 and the reduce MOP intact, matching
        // reinit_minimal's contract. reinit_minimal must then restore 1/2 for the reduce
        // to produce the correct row-max.
        zeroed.set(ckernel::ADDR_MOD_1);
        zeroed.set(ckernel::ADDR_MOD_2);
    }
    else if constexpr (CLOBBER_OP == 3)
    {
        // Overwrite every addrmod the reduce consumes.
        zeroed.set(ckernel::ADDR_MOD_1);
        zeroed.set(ckernel::ADDR_MOD_2);
        zeroed.set(ckernel::ADDR_MOD_3);
    }
}

// Reduce init, then the optional clobber + reinit the functional variants use to guard the reconfig-escape path.
inline void init_block_max_reduce(const ckernel::TensorShape& tensor_shape)
{
    if constexpr (USE_RUNTIME)
    {
        _llk_math_reduce_block_max_row_init_runtime_<is_fp32_dest_acc_en>(REDUCE_BLOCK_CT_DIM, tensor_shape);

        // Overwrite the reduce MOP/addrmods so the reinit below must restore them.
        clobber_reduce_config(tensor_shape);

        if constexpr (REINIT_MODE == 1)
        {
            // reduce_block_max_row_reinit_short_runtime: reprogram MOP + restore addrmods (both arches).
            _llk_math_reduce_block_max_row_reinit_short_runtime_<is_fp32_dest_acc_en>(REDUCE_BLOCK_CT_DIM, tensor_shape);
        }
#ifdef ARCH_BLACKHOLE
        else if constexpr (REINIT_MODE == 2)
        {
            // reduce_block_max_row_reinit_minimal_runtime: restore ADDR_MOD_1/2/6 only (Blackhole-only lib fn).
            _llk_math_reduce_block_max_row_reinit_minimal_runtime_();
        }
#endif
        else if constexpr (REINIT_MODE == 3)
        {
            // reduce_block_max_row_reinit_runtime: restore all four addrmods the reduce consumes
            // (ADDR_MOD_1/2/3/6) and nothing else. Paired with CLOBBER_OP 3 (addrmod-only scramble).
            _llk_math_reduce_block_max_row_reinit_runtime_();
        }
    }
    else
    {
        _llk_math_reduce_block_max_row_init_<REDUCE_BLOCK_CT_DIM, is_fp32_dest_acc_en>(tensor_shape);

        // Overwrite the reduce MOP/addrmods so the reinit below must restore them.
        clobber_reduce_config(tensor_shape);

#ifdef ARCH_BLACKHOLE
        if constexpr (REINIT_MODE == 1)
        {
            // reduce_block_max_row_reinit_short == reduce_max_row_configure_addrmod + mop_reprogram_only
            // (matches llk_math_reduce_block_max_row_reinit_with_mop). Blackhole-only lib path.
            reduce_max_row_configure_addrmod();
            _llk_math_reduce_block_max_row_mop_reprogram_only_<REDUCE_BLOCK_CT_DIM>(tensor_shape);
        }
        else if constexpr (REINIT_MODE == 2)
        {
            // reduce_block_max_row_reinit_minimal: restore ADDR_MOD_1/2/6 only (Blackhole-only lib fn).
            reduce_max_row_configure_addrmod_reinit_minimal();
        }
#endif
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const int num_faces_r_dim_A     = params.num_faces_r_dim_A;
#endif
    TEST_TENSOR_SHAPE(tensor_shape, FACE_R_DIM, FACE_C_DIM, num_faces_r_dim_A, MAX_NUM_FACES_C_DIM);
    constexpr bool sync_with_pack = PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE;

    {
        START_PERF_MEASURE("INIT")
        // compute_kernel_hw_startup
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        init_block_max_reduce(tensor_shape);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // The reduce clears SrcA after every tile and the scaler SrcB once per block.
            if constexpr (perf_mock_mop<PERF_RUN_TYPE>()) // Wormhole UNPACK_ISOLATE: the same handshakes as one MOP stream
            {
                _perf_mock_srcb_reuse_<false>(REDUCE_BLOCK_CT_DIM, LOOP_FACTOR * REDUCE_ROWS_PER_DEST);
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR * REDUCE_ROWS_PER_DEST; ++loop)
                {
                    _perf_math_loop_clear_valid<true /*clear_a*/, false /*clear_b*/>(REDUCE_BLOCK_CT_DIM /*iterations*/);
                    _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1 /*iterations*/);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (sync_with_pack)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                }
                // Back-to-back reduces into consecutive DEST tiles inside one dest section.
                for (std::uint32_t row = 0; row < REDUCE_ROWS_PER_DEST; ++row)
                {
                    if constexpr (USE_RUNTIME)
                    {
                        _llk_math_reduce_block_max_row_runtime_<is_fp32_dest_acc_en>(row /* dst_index */, tensor_shape);
                    }
                    else
                    {
                        _llk_math_reduce_block_max_row_<REDUCE_BLOCK_CT_DIM, is_fp32_dest_acc_en>(row /* dst_index */, tensor_shape);
                    }
                }
                if constexpr (sync_with_pack)
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }

    if constexpr (USE_RUNTIME)
    {
        _llk_math_reduce_block_max_row_uninit_runtime_<is_fp32_dest_acc_en>();
    }
    else
    {
        _llk_math_reduce_block_max_row_uninit_<is_fp32_dest_acc_en>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const int num_faces_r_dim_A     = params.num_faces_r_dim_A;
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    TEST_TENSOR_SHAPE(tensor_shape, FACE_R_DIM, FACE_C_DIM, num_faces_r_dim_A, MAX_NUM_FACES_C_DIM);

    const std::uint32_t tile_size = tensor_shape.total_tensor_size();
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    const bool partial_face       = tensor_shape.face_r_dim < FACE_R_DIM;
    const bool narrow_tile        = tensor_shape.num_faces_c_dim == 1;

    {
        START_PERF_MEASURE("INIT")
        // compute_kernel_hw_startup
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src, formats.pack_dst, tile_size, tensor_shape.face_r_dim, tensor_shape.total_col_dim(), num_faces, partial_face, narrow_tile);

        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(
            formats.pack_dst, tensor_shape.face_r_dim, tensor_shape.total_col_dim(), num_faces, partial_face, narrow_tile);

        // reduce_block_max_row_init: mask so only the reduced row-max column [0] is packed.
        _llk_pack_reduce_mask_config_<ReduceDim::REDUCE_ROW>(tensor_shape);

        _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>(tensor_shape.face_r_dim, narrow_tile);
        PROFILER_SYNC();
    }

    // Producer half of the trigger handshake. Operand A is pre-staged in L1, so the
    // second half is always "ready": post the data-ready tokens up front (before the
    // math-done wait below) to release the split unpack — the unpack waits on these
    // between its two half-block MOP runs and consumes them in its uninit.
    //   * FPU_SFPU        - gates run()#2 (and run()#1 on the non-overlap path).
    //   * UNPACK_MATH_DONE - the early first-half token (runtime overlap path only).
    if constexpr (RESPECT_TRIGGER)
    {
        t6_semaphore_init(ckernel::semaphore::FPU_SFPU, 0, 1);
        if constexpr (USE_RUNTIME && OVERLAP_FIRST_HALF)
        {
            t6_semaphore_init(ckernel::semaphore::UNPACK_MATH_DONE, 0, 1);
            t6_semaphore_post<>(ckernel::semaphore::UNPACK_MATH_DONE);
        }
        t6_semaphore_post<>(ckernel::semaphore::FPU_SFPU);
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else
        {
            constexpr bool sync_with_math = PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                // One output tile per block reduce: block r's row maxima live in column [0] of DEST[r].
                if constexpr (sync_with_math)
                {
                    _llk_packer_wait_for_math_done_();
                }
                for (std::uint32_t row = 0; row < REDUCE_ROWS_PER_DEST; ++row)
                {
                    _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(row /* dst_index */, L1_ADDRESS(buffer_Res[row]));
                }
                // Wormhole PACK_ISOLATE also releases every section to drain the packers.
                if constexpr (sync_with_math || PERF_PACK_SECTION_RELEASE)
                {
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }

    // reduce_block_max_row_uninit
    _llk_pack_reduce_mask_clear_();
}

#endif
