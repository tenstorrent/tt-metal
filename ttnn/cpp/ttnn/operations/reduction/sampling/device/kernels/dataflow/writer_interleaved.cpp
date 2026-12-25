// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/numeric/bfloat16.h"
#include <stdint.h>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/dataflow/dataflow_common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
/* This kernel does:
Top-p Cumulative Probability Filtering:
Iteratively accumulates probabilities, comparing them against the nucleus threshold p to determine the smallest set of
tokens satisfying cumulative probability > p condition.

Top-k Sampling:
Samples from the top-k subset by comparing cumulative sums of probabilities with a random threshold to select the
appropriate index.
*/

constexpr uint32_t FACE_WIDTH = 16;
constexpr uint32_t FACE_HEIGHT = 16;

// Widen bf16 to float32 — exact since bf16 is a subset of float32.
// Uses soft-float on the data-movement RISC-V core.
FORCE_INLINE float bf16_to_f32(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float result;
    __builtin_memcpy(&result, &bits, sizeof(float));
    return result;
}

void kernel_main() {
    constexpr auto final_indices_stick_size = get_arg(args::final_indices_stick_size);
    // The host also supplies out_stick_size; this kernel does not read it.
    constexpr auto core_id = get_arg(args::core_id);
#ifndef SAMPLING_TOP64
    constexpr auto ids_per_batch = get_arg(args::ids_per_batch);
#else /* SAMPLING_TOP64 */
    constexpr auto max_k = get_arg(args::max_k);
    constexpr uint32_t candidate_tiles = max_k / 32;
#endif /* SAMPLING_TOP64 */
    constexpr auto num_cores = get_arg(args::num_cores);
    // Local sort-index width must match the index buffer format / fp32 dest accumulation chosen by
    // the host: 32-bit (Int32) on Quasar, 16-bit (UInt16) on WH/BH.
    constexpr bool use_32bit_index = get_arg(args::use_32bit_index) == 1;
    // Number of running cores / users. The final-indices buffer holds one stick per user (no longer
    // hard-coded to 32), so this kernel waits/pops exactly `num_users` sticks.
    constexpr auto num_users = get_arg(args::num_users);
    constexpr uint32_t k_chunk_size = num_cores * sizeof(uint32_t);     // 4 bytes per uint32_t
    constexpr uint32_t p_chunk_size = num_cores * sizeof(uint16_t);     // 2 bytes per uint16_t
    constexpr uint32_t temp_chunk_size = num_cores * sizeof(uint16_t);  // 2 bytes per uint16_t
    constexpr uint32_t out_chunk_size = num_cores * sizeof(uint32_t);   // 4 bytes per uint32_t
    DataflowBuffer dfb_scaler_max(dfb::scaler_max);
    DataflowBuffer dfb_scaler_sum(dfb::scaler_sum);
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<dfb::scaler_max, ckernel::PoolType::MAX, ckernel::ReduceDim::REDUCE_ROW>(
            dfb_scaler_max);
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<dfb::scaler_sum, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(
            dfb_scaler_sum);
    // read k, p, temp

    const Noc noc;
    const Scratchpad<volatile uint32_t> k_chunk(scratch::k);
    const Scratchpad<volatile uint16_t> p_chunk(scratch::p);
    DataflowBuffer dfb_temp(dfb::temp);
    DataflowBuffer dfb_rand(dfb::rand);
    DataflowBuffer dfb_final_indices(dfb::final_indices);
    DataflowBuffer dfb_local_values(dfb::local_values);
    DataflowBuffer dfb_local_indices(dfb::local_indices);
    const Scratchpad<volatile uint32_t> index_out(scratch::out);

    const auto addrg_k = TensorAccessor(tensor::k);
    // Read the entire aligned chunk to avoid NOC alignment issues
    noc.async_read(addrg_k, k_chunk, k_chunk_size, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    // Index into the chunk to get this core's value
    uint32_t k;
    {
        const auto k_lock = k_chunk.scoped_lock(core_id, 1);
        k = k_chunk[core_id];
    }

#ifdef SAMPLING_TOP64
    // Parameters are device-resident, so validate them here. Keep the access
    // bounded even when device assertions are disabled in a production build.
    ASSERT(k >= 1 && k <= max_k);
    k = k < 1 ? 1 : (k > max_k ? max_k : k);

#endif /* SAMPLING_TOP64 */
    const auto addrg_p = TensorAccessor(tensor::p);
    // Read the entire aligned chunk to avoid NOC alignment issues
    noc.async_read(addrg_p, p_chunk, p_chunk_size, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    // Index into the chunk to get this core's value
    uint32_t p;
    {
        const auto p_lock = p_chunk.scoped_lock(core_id, 1);
        p = p_chunk[core_id];
    }

    const auto addrg_temp = TensorAccessor(tensor::temp);
    // dfb_temp.reserve_back(1);
    const uint32_t dfb_temp_ptr = dfb_temp.get_write_ptr();
    // Read the entire aligned chunk to avoid NOC alignment issues
    noc.async_read(addrg_temp, dfb_temp, temp_chunk_size, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    // dfb_temp.push_back(1);

    const CoreLocalMem<volatile uint16_t> temp_ptr(dfb_temp_ptr);
    // Index into the chunk to get this core's value
    const uint16_t temp = temp_ptr[core_id];
    const uint32_t temp_packed = (static_cast<uint32_t>(temp) << 16) + static_cast<uint32_t>(temp);
    generate_bcast_unary_scalar(dfb_temp, temp_packed);
    // generate the top-k mask
    constexpr uint32_t one = 1;
#ifndef SAMPLING_TOP64
    generate_mask<dfb::mask, one>(one, ids_per_batch / 32, k - 1);
#else /* SAMPLING_TOP64 */
    generate_mask<dfb::mask, one>(one, candidate_tiles, k - 1);
#endif /* SAMPLING_TOP64 */
    // get random number
    dfb_rand.wait_front(1);
    const CoreLocalMem<volatile uint16_t> rand_values(dfb_rand.get_read_ptr());
    // Three independent digits, each uniform on {0, ..., 255}, become one threshold
    // (d0 * 2^16 + d1 * 2^8 + d2) / 2^24. Every such multiple of 2^-24 is an exact FP32 value,
    // and 2^-24 is the FP32 ulp on [0.5, 1). The largest threshold is 1 - 2^-24, so the draw is
    // not capped at 255/256 the way a single packed BF16 uniform is.
    // Elements 0, 1 and 2 are three different draws of the tile's first row: element 0 is lane 0
    // of rand_tile's first SFPU store, element 1 is lane 0 of its second store (it lands because
    // rand() programs its dest address mode on every call), and element 2 is lane 1 of the first
    // store. A dead digit would put the threshold back on a coarser grid
    // (test_sampling_low_digit_reaches_the_tail).
    // The digits stay in float: every partial value below is an integer under 2^24, so each step is
    // exact in FP32. This core has no FPU, and int/float conversions pull extra soft-float routines
    // into the kernel, which measurably slowed decode at W=256. A draw of exactly 256 (rand_tile's
    // range is inclusive) is clamped so it cannot carry into the next digit.
    constexpr uint32_t RAND_DIGIT_0 = 0;
    constexpr uint32_t RAND_DIGIT_1 = 1;
    constexpr uint32_t RAND_DIGIT_2 = 2;
    constexpr float RAND_DIGIT_MAX = 255.0f;
    constexpr float RAND_DIGIT_BASE = 256.0f;
    constexpr float RAND_GRID_SCALE = 1.0f / 16777216.0f;  // 2^-24
    float digit_0 = bf16_to_f32(rand_values[RAND_DIGIT_0]);
    float digit_1 = bf16_to_f32(rand_values[RAND_DIGIT_1]);
    float digit_2 = bf16_to_f32(rand_values[RAND_DIGIT_2]);
    digit_0 = digit_0 > RAND_DIGIT_MAX ? RAND_DIGIT_MAX : digit_0;
    digit_1 = digit_1 > RAND_DIGIT_MAX ? RAND_DIGIT_MAX : digit_1;
    digit_2 = digit_2 > RAND_DIGIT_MAX ? RAND_DIGIT_MAX : digit_2;
    const float rand_f = ((digit_0 * RAND_DIGIT_BASE + digit_1) * RAND_DIGIT_BASE + digit_2) * RAND_GRID_SCALE;
    // wait for compute kernel
    dfb_final_indices.wait_front(num_users);
#ifndef SAMPLING_TOP64
    dfb_local_values.wait_front(1);
    dfb_local_indices.wait_front(1);
#else /* SAMPLING_TOP64 */
    dfb_local_values.wait_front(candidate_tiles);
    dfb_local_indices.wait_front(candidate_tiles);
#endif /* SAMPLING_TOP64 */
    // Read producer-written compute outputs from these buffers in SRAM.
    const CoreLocalMem<volatile uint16_t> local_values(dfb_local_values.get_read_ptr());

    using local_index_t = std::conditional_t<use_32bit_index, uint32_t, uint16_t>;
    const CoreLocalMem<volatile local_index_t> local_indices(dfb_local_indices.get_read_ptr());

    const CoreLocalMem<volatile uint32_t> final_indices(
        dfb_final_indices.get_read_ptr() + (core_id * final_indices_stick_size));

#ifndef SAMPLING_TOP64
    uint32_t start_id_local_phase_0 = core_id * FACE_WIDTH;
    // each user is on 1 core, so core_id = user_id
    // users 0-16 have their data on first 2 faces (2 * FACE_WIDTH * FACE_HEIGHT = 2*16*16 = 512 values)
    // skip the first 2 faces for users >= FACE_WIDTH users (16 users)
    if (core_id >= FACE_WIDTH) {
        start_id_local_phase_0 = 2 * FACE_WIDTH * FACE_HEIGHT + (core_id - FACE_WIDTH) * FACE_WIDTH;
    }
    uint32_t end_id_local_phase_0 = start_id_local_phase_0 + FACE_WIDTH;
    uint32_t start_id_local_phase_1 = (FACE_WIDTH * FACE_HEIGHT) + start_id_local_phase_0;
    uint32_t end_id_local_phase_1 = start_id_local_phase_1 + (k - FACE_WIDTH);
    if (k <= FACE_WIDTH) {
        end_id_local_phase_0 = start_id_local_phase_0 + k;
        start_id_local_phase_1 = end_id_local_phase_0;
        end_id_local_phase_1 = end_id_local_phase_0;
    }
#else /* SAMPLING_TOP64 */
    // Candidate ranks run across tiles, not across adjacent rows in a face.
    // Each tile contains four 16x16 faces. This also handles rows 16..31 and
    // ranks 32..63 without reading a neighboring user's probability or index.
    const auto candidate_offset = [](uint32_t rank) {
        constexpr uint32_t row_face = (core_id / FACE_HEIGHT) * 2 * FACE_WIDTH * FACE_HEIGHT;
        constexpr uint32_t row_offset = (core_id % FACE_HEIGHT) * FACE_WIDTH;
        const uint32_t col = rank % 32;
        return (rank / 32) * 1024 + row_face + row_offset + (col / FACE_WIDTH) * FACE_WIDTH * FACE_HEIGHT +
               col % FACE_WIDTH;
    };
#endif /* SAMPLING_TOP64 */

#ifndef SAMPLING_TOP64
    // Top-p filtering in float32 for precision
#else /* SAMPLING_TOP64 */
    // Top-p filtering in float32. Include the first candidate crossing p.
#endif /* SAMPLING_TOP64 */
    const float p_f = bf16_to_f32(static_cast<uint16_t>(p & 0xFFFF));
    float cum_prob_f = 0.0f;
    uint32_t kept_tokens = 0;
#ifndef SAMPLING_TOP64
    bool cutoff_found_in_phase_0 = false;
    bool cutoff_found_in_phase_1 = false;
    uint32_t top_p_cutoff = end_id_local_phase_1;  // Default to all tokens
    for (uint32_t i = start_id_local_phase_0; i < end_id_local_phase_0; ++i) {
        cum_prob_f += bf16_to_f32(local_values[i]);
#else /* SAMPLING_TOP64 */
    for (uint32_t rank = 0; rank < k; ++rank) {
        cum_prob_f += bf16_to_f32(local_values[candidate_offset(rank)]);
        ++kept_tokens;
#endif /* SAMPLING_TOP64 */
        if (cum_prob_f > p_f) {
#ifndef SAMPLING_TOP64
            top_p_cutoff = i + 1;
            cutoff_found_in_phase_0 = true;
            kept_tokens = top_p_cutoff - start_id_local_phase_0;
#endif /* ! SAMPLING_TOP64 */
            break;
        }
    }
#ifndef SAMPLING_TOP64
    if (!cutoff_found_in_phase_0) {
        kept_tokens = FACE_WIDTH;
        for (uint32_t i = start_id_local_phase_1; i < end_id_local_phase_1; ++i) {
            // cum sum of local values
            cum_prob_f += bf16_to_f32(local_values[i]);
            if (cum_prob_f > p_f) {
                top_p_cutoff = i + 1;
                kept_tokens += top_p_cutoff - start_id_local_phase_1;
                cutoff_found_in_phase_1 = true;
                break;
            }
        }
    }
    // adjust phase indices
    if (cutoff_found_in_phase_0) {
        // skip last FACE_WIDTH tokens since cutoff found in phase 0
        start_id_local_phase_1 = end_id_local_phase_0;
        end_id_local_phase_1 = end_id_local_phase_0;
        // adjust phase 0 to only keep the tokens that are in the top-p set
        end_id_local_phase_0 = start_id_local_phase_0 + kept_tokens;
    } else if (cutoff_found_in_phase_1) {
        // in case cutoff not found in phase 0, but in phase 1,
        // keep all tokens in phase 0 and part of tokens in phase 1 which is (kept_tokens - FACE_WIDTH)
        end_id_local_phase_1 = start_id_local_phase_1 + (kept_tokens - FACE_WIDTH);
    }
#endif /* ! SAMPLING_TOP64 */

#ifndef SAMPLING_TOP64
    // Stochastic sampling in float32. rand_f is the k/2^24 threshold assembled above.
#else /* SAMPLING_TOP64 */
    // Stochastic sampling in float32. Use the final retained candidate as the
    // rounding fallback if cumulative divisions land just below the threshold.
#endif /* SAMPLING_TOP64 */
    float cum_sum_f = 0.0f;
#ifndef SAMPLING_TOP64
    uint32_t sampled_index = final_indices[local_indices[start_id_local_phase_0]];
    bool index_found = false;

    for (uint32_t i = start_id_local_phase_0; i < end_id_local_phase_0; ++i) {
        cum_sum_f += bf16_to_f32(local_values[i]) / cum_prob_f;
#else /* SAMPLING_TOP64 */
    uint32_t sampled_index = final_indices[local_indices[candidate_offset(kept_tokens - 1)]];
    for (uint32_t rank = 0; rank < kept_tokens; ++rank) {
        const uint32_t offset = candidate_offset(rank);
        cum_sum_f += bf16_to_f32(local_values[offset]) / cum_prob_f;
#endif /* SAMPLING_TOP64 */
        if (cum_sum_f > rand_f) {
#ifndef SAMPLING_TOP64
            sampled_index = final_indices[local_indices[i]];
            index_found = true;
#else /* SAMPLING_TOP64 */
            sampled_index = final_indices[local_indices[offset]];
#endif /* SAMPLING_TOP64 */
            break;
        }
    }
#ifndef SAMPLING_TOP64
    if (!index_found) {
        for (uint32_t i = start_id_local_phase_1; i < end_id_local_phase_1; ++i) {
            cum_sum_f += bf16_to_f32(local_values[i]) / cum_prob_f;
            if (cum_sum_f > rand_f) {
                sampled_index = final_indices[local_indices[i]];
                break;
            }
        }
    }
#endif /* ! SAMPLING_TOP64 */
    {
        const auto out_lock = index_out.scoped_lock(core_id, 1);
        index_out[core_id] = sampled_index;
    }

    // Release consumed buffers
    dfb_rand.pop_front(1);
#ifndef SAMPLING_TOP64
    dfb_local_values.pop_front(1);
    dfb_local_indices.pop_front(1);
#else /* SAMPLING_TOP64 */
    dfb_local_values.pop_front(candidate_tiles);
    dfb_local_indices.pop_front(candidate_tiles);
#endif /* SAMPLING_TOP64 */
    dfb_final_indices.pop_front(num_users);

    const auto s_out = TensorAccessor(tensor::output);
    // Write individual core result - output buffer should handle alignment
    noc.async_write(index_out, s_out, 4, {.offset_bytes = core_id * 4}, {.page_id = 0, .offset_bytes = core_id * 4});
    noc.async_write_barrier();
}
