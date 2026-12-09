// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Segmented-mode copy (custom_ops/topk_rows): also emits the survivor's FP32 VALUES (rank order) to a values CB, and
// replays the live-bound reader's PHANTOM chunks in the classic body (phantom mode 1, ``phantom_classic_chunk``).
// Model-local copy (custom_ops/topk_rows) of the shared topk_large_indices kernel with per-row valid lengths:
// valid_length_tensor is [rows, 1] (one 4-byte page per input row), the reader derives and pushes the bounds per row.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"
#include "tk2_prof.hpp"
#include "topk_large_indices_compute_body_mode.hpp"
#include "topk_large_indices_metadata.hpp"
#include "topk_large_indices_runtime_args.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// (glm53_-prefixed copies: tt-llk a88217b6f52 ships these helpers under their original names in
// ckernel_sfpu_topk_xl.h, and a kernel may not redefine them.)
// The first fused chunk in each row runs the full TopK init. Later chunks can
// use this hot-path reinit because copy init only clobbers ADDR_MOD_0/3 and the
// MOP, while index stamping additionally changes ADDR_MOD_6 from +32 to +4.
// Fused sort/merge never consumes ADDR_MOD_0/3/4; ADDR_MOD_1/5 and the other
// TopK state remain live. Restoring +32 and the fused MOP therefore avoids the
// two redundant ADDR_MOD writes in every subsequent chunk's full init.
inline void glm53_topk_large_indices_reinit_fused_after_stamp_() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 32},
    }
        .set(ADDR_MOD_6);
    topk_mop_config<true>();
}

// The final TopK XL survivor stores FP32 value words followed by UINT32 index
// words. Mark indices paired with exact -inf values as invalid without
// disturbing the engine-specific survivor layout.
inline void glm53_topk_large_indices_mark_neginf_indices_init_() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_0);
}

template <uint32_t K>
inline void glm53_topk_large_indices_mark_neginf_indices_() {
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    constexpr uint32_t tiles_per_sequence = K == 2048 ? 2 : 1;
    constexpr uint32_t indices_offset = tiles_per_sequence * 64;
    constexpr uint32_t iterations = (K == 512 ? 1 : K == 1024 ? 2 : 4) * 16;

    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, 0xFF80);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_LOWER, 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);

    for (uint32_t i = 0; i < iterations; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPXOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::INT32, ADDR_MOD_0, indices_offset);
        TTI_SFPENCC(0, 0, 0, 0);
    }
}

}  // namespace ckernel::sfpu
#endif

namespace {

constexpr uint32_t elements_per_tile = TILE_R_DIM * TILE_C_DIM;

using ttnn::operations::experimental::topk_large_indices::program::ComputeBodyMode;

template <uint32_t K>
FORCE_INLINE void copy_chunk(CircularBuffer& input, uint32_t dst, uint32_t active_elements) {
    constexpr uint32_t tiles_per_sequence = (K + elements_per_tile - 1) / elements_per_tile;
    const uint32_t input_cb = input.get_cb_id();

    {
        TK2_ZONE("CP_WAIT");  // K3 (TK2_PROF only): the compute waits for the reader
        input.wait_front(tiles_per_sequence);
    }
    topk_xl_copy_tile_init(input_cb);
    topk_xl_copy_tile<K>(input_cb, dst, 0, active_elements);
    input.pop_front(tiles_per_sequence);
}

template <uint32_t K>
FORCE_INLINE void sort_classic_chunk(CircularBuffer& input, uint32_t dst, uint32_t active_elements, bool ascending) {
    copy_chunk<K>(input, dst, active_elements);

    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices<K, 0>(dst);
    topk_xl_init<K, true>();
    topk_xl_local_sort<K>(dst, ascending);

    topk_xl_separate_indices_row_major_reinit();
    topk_xl_separate_indices_row_major<K>(dst);
    topk_xl_separate_indices_row_major_advance_chunk_base<K>();
}

// FullInit is compile-time and this helper is force-inlined so the hot loop has
// neither a mode branch nor a repeated full TopK configuration sequence.
template <uint32_t K, bool FullInit>
FORCE_INLINE void sort_fused_chunk(
    CircularBuffer& input, uint32_t dst, uint32_t active_elements, bool ascending, uint32_t local_chunk_id) {
    copy_chunk<K>(input, dst, active_elements);

    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices_rt<K>(dst, local_chunk_id);
    if constexpr (FullInit) {
        topk_xl_init<K, true>();
    } else {
        MATH((ckernel::sfpu::glm53_topk_large_indices_reinit_fused_after_stamp_()));
    }
    topk_xl_local_sort<K>(dst, ascending);
}

// A PHANTOM chunk (the live-bound segment mode, custom_ops/sparse_bound.py, phantom mode 1): one of the trailing
// all--inf chunks of the unbounded row (columns beyond the user's bound, -inf from the scorer's mask) that the reader
// pushed no page for. The zero-element copy clears the incoming DEST slot to -inf (the LLK reads no source data), the
// stamp / local sort / split are skipped (an all--inf chunk is sorted in either direction and no -inf entry's id ever
// survives: a -inf survivor is sentinel-marked at the end of the row), then the unfused merge + rebuild the unbounded
// row runs on the survivor: their tie handling is what makes the ranked ids a function of the row's chunk count, so
// the bounded row replays exactly as many of them.
template <uint32_t K>
FORCE_INLINE void phantom_classic_chunk(CircularBuffer& input, uint32_t incoming_slot, uint32_t survivor_slot) {
    const uint32_t input_cb = input.get_cb_id();
    topk_xl_copy_tile_init(input_cb);
    topk_xl_copy_tile<K>(input_cb, incoming_slot, 0, 0);
    topk_xl_init<K, false>();
    topk_xl_merge<K, false>(survivor_slot);
    topk_xl_rebuild<K, false>(survivor_slot, false);
}

template <uint32_t K>
FORCE_INLINE void reduce_classic_row(
    CircularBuffer& input, uint32_t num_chunks, uint32_t tail_elements, uint32_t phantom_chunks) {
    constexpr uint32_t tiles_per_sequence = (K + elements_per_tile - 1) / elements_per_tile;
    constexpr uint32_t survivor_slot = 0;
    constexpr uint32_t incoming_slot = 2 * tiles_per_sequence;

    topk_xl_separate_indices_row_major_init_static<0, 0>();
    sort_classic_chunk<K>(input, survivor_slot, num_chunks == 1 ? tail_elements : K, false);

    if (num_chunks == 1 && phantom_chunks == 0) {
        topk_xl_init<K, false>();
        topk_xl_rebuild<K, false>(survivor_slot, false);
        return;
    }

    for (uint32_t chunk = 1; chunk < num_chunks; ++chunk) {
        const uint32_t active_elements = chunk + 1 == num_chunks ? tail_elements : K;
        sort_classic_chunk<K>(input, incoming_slot, active_elements, true);

        topk_xl_init<K, false>();
        topk_xl_merge<K, false>(survivor_slot);
        topk_xl_rebuild<K, false>(survivor_slot, false);
    }
    for (uint32_t p = 0; p < phantom_chunks; ++p) {
        phantom_classic_chunk<K>(input, incoming_slot, survivor_slot);
    }
}

template <uint32_t K>
FORCE_INLINE void reduce_fused_row(CircularBuffer& input, uint32_t num_chunks, uint32_t tail_elements) {
    constexpr uint32_t tiles_per_sequence = (K + elements_per_tile - 1) / elements_per_tile;
    constexpr uint32_t survivor_slot = 0;
    // A fused survivor has no separate index tiles. Its merge operand is
    // therefore adjacent at one sequence, rather than two sequences, away.
    constexpr uint32_t incoming_slot = tiles_per_sequence;

    sort_fused_chunk<K, true>(input, survivor_slot, num_chunks == 1 ? tail_elements : K, false, 0);

    if (num_chunks == 1) {
        topk_xl_rebuild<K, true>(survivor_slot, false);
    } else {
        for (uint32_t chunk = 1; chunk < num_chunks; ++chunk) {
            const uint32_t active_elements = chunk + 1 == num_chunks ? tail_elements : K;
            sort_fused_chunk<K, false>(input, incoming_slot, active_elements, true, chunk);
            topk_xl_merge<K, true>(survivor_slot);
            topk_xl_rebuild<K, true>(survivor_slot, false);
        }
    }

    // Decode the five-bit chunk stamp once, after the final fused survivor is
    // known, and leave the standard [values, indices] epilogue layout.
    topk_xl_separate_indices_row_major_global_init();
    topk_xl_separate_indices_row_major_global<K>(survivor_slot);
}

template <uint32_t K>
FORCE_INLINE void reduce_segmented_row(CircularBuffer& input, uint32_t num_chunks, uint32_t tail_elements) {
    constexpr uint32_t tiles_per_sequence = (K + elements_per_tile - 1) / elements_per_tile;
    constexpr uint32_t segment_capacity = 32;
    constexpr uint32_t accumulator_slot = 0;
    constexpr uint32_t segment_slot = 2 * tiles_per_sequence;

    const uint32_t num_segments = (num_chunks + segment_capacity - 1) / segment_capacity;
    for (uint32_t segment = 0; segment < num_segments; ++segment) {
        const uint32_t first_chunk = segment * segment_capacity;
        const uint32_t end_chunk =
            first_chunk + segment_capacity < num_chunks ? first_chunk + segment_capacity : num_chunks;
        const uint32_t last_chunk = end_chunk - 1;

        // Segment zero is already in the final accumulator slot. Later
        // segments use the second unfused sequence. Their fused input chunk
        // is adjacent to the fused survivor at base + tiles_per_sequence.
        const uint32_t base = segment == 0 ? accumulator_slot : segment_slot;
        const uint32_t chunk_slot = base + tiles_per_sequence;
        const bool mirror_final_survivor = segment != 0;

        const uint32_t first_elements = first_chunk + 1 == num_chunks ? tail_elements : K;
        if (segment == 0) {
            sort_fused_chunk<K, true>(input, base, first_elements, false, 0);
        } else {
            sort_fused_chunk<K, false>(input, base, first_elements, false, 0);
        }

        if (first_chunk == last_chunk) {
            topk_xl_rebuild<K, true>(base, mirror_final_survivor);
        } else {
            for (uint32_t chunk = first_chunk + 1; chunk <= last_chunk; ++chunk) {
                const uint32_t active_elements = chunk + 1 == num_chunks ? tail_elements : K;
                sort_fused_chunk<K, false>(input, chunk_slot, active_elements, true, chunk - first_chunk);
                topk_xl_merge<K, true>(base);
                topk_xl_rebuild<K, true>(base, mirror_final_survivor && chunk == last_chunk);
            }
        }

        // Split once per segment. The base is a multiple of 32*K, so it does
        // not overlap the decoded segment-local index bits.
        topk_xl_separate_indices_row_major_global_init();
        topk_xl_separate_indices_row_major_global_base<K>(base, segment * (segment_capacity * K));

        if (segment != 0) {
            // Operand zero is descending and each later segment was rebuilt
            // ascending, satisfying the unfused bitonic merge precondition.
            topk_xl_init<K, false>();
            topk_xl_merge<K, false>(accumulator_slot);
            topk_xl_rebuild<K, false>(accumulator_slot, false);
        }
    }
}

template <uint32_t K>
FORCE_INLINE void mark_neginf_indices(uint32_t dst) {
    MATH((ckernel::sfpu::glm53_topk_large_indices_mark_neginf_indices_init_()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::glm53_topk_large_indices_mark_neginf_indices_<K>, dst, VectorMode::RC_custom)));
}

template <uint32_t K>
FORCE_INLINE void materialize_index_rank_order(uint32_t dst, uint32_t indices_cb) {
    constexpr uint32_t tiles_per_sequence = (K + elements_per_tile - 1) / elements_per_tile;
    transpose_dest_init<true, false>(indices_cb);
    for (uint32_t tile = 0; tile < tiles_per_sequence; ++tile) {
        transpose_dest<true, false>(dst + tiles_per_sequence + tile);
    }
}

}  // namespace

void kernel_main() {
    TK2_ZONE("CP_TOTAL");
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    const uint32_t search_len = get_common_arg_val<uint32_t>(topk_common_args::compute_search_length);

    constexpr uint32_t input_cb = get_compile_time_arg_val(0);
    constexpr uint32_t indices_cb = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr auto body_mode = static_cast<ComputeBodyMode>(get_compile_time_arg_val(3));
    constexpr bool valid_length_from_metadata = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t meta_cb = get_compile_time_arg_val(5);
    constexpr bool per_row_metadata = get_compile_time_arg_val(6) != 0;  // one bounds entry per row
    constexpr uint32_t values_cb = get_compile_time_arg_val(7);     // the survivor's FP32 values, rank order (seg mode)
    constexpr uint32_t phantom_mode = get_compile_time_arg_val(8);  // 1: the mailbox's phantom chunks are replayed

    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024, or 2048");
    static_assert(
        body_mode == ComputeBodyMode::Classic || body_mode == ComputeBodyMode::FusedEndToEnd ||
            body_mode == ComputeBodyMode::FusedSegmented,
        "invalid TopK compute body mode");

    constexpr uint32_t tiles_per_sequence = (K + elements_per_tile - 1) / elements_per_tile;
    constexpr uint32_t final_survivor = 0;

    compute_kernel_hw_startup(input_cb, indices_cb);
    pack_untilize_dest_init<tiles_per_sequence, tiles_per_sequence>(indices_cb);

    uint32_t num_chunks = 0;
    uint32_t tail_elements = 0;
    uint32_t phantom_chunks = 0;
    CircularBuffer meta_cb_obj(valid_length_from_metadata ? meta_cb : input_cb);
    auto pop_bounds = [&]() {
        meta_cb_obj.wait_front(1);
        num_chunks = ckernel::read_tile_value(meta_cb, 0, topk_metadata_num_chunks_word);
        tail_elements = ckernel::read_tile_value(meta_cb, 0, topk_metadata_tail_elements_word);
        if constexpr (phantom_mode == 1) {
            phantom_chunks = ckernel::read_tile_value(meta_cb, 0, topk_metadata_phantom_chunks_word);
        }
        meta_cb_obj.pop_front(1);
    };
    if constexpr (valid_length_from_metadata && !per_row_metadata) {
        pop_bounds();
    } else if constexpr (!valid_length_from_metadata) {
        const auto bounds = calculate_topk_bounds(search_len, K);
        num_chunks = bounds.num_chunks;
        tail_elements = bounds.tail_elements;
    }

    CircularBuffer input(input_cb);
    CircularBuffer indices(indices_cb);

    for (uint32_t row = 0; row < num_rows; ++row) {
        if constexpr (valid_length_from_metadata && per_row_metadata) {
            pop_bounds();  // this row's bounds, pushed by the reader before its chunks
        }
        tile_regs_acquire();

        if constexpr (body_mode == ComputeBodyMode::FusedSegmented) {
            reduce_segmented_row<K>(input, num_chunks, tail_elements);
        } else if constexpr (body_mode == ComputeBodyMode::FusedEndToEnd) {
            reduce_fused_row<K>(input, num_chunks, tail_elements);
        } else {
            reduce_classic_row<K>(input, num_chunks, tail_elements, phantom_chunks);
        }

        mark_neginf_indices<K>(final_survivor);
        materialize_index_rank_order<K>(final_survivor, indices_cb);
        // the value tiles (dst 0..tiles_per_sequence-1) into the same rank order as the indices
        transpose_dest_init<true, false>(values_cb);
        for (uint32_t tile = 0; tile < tiles_per_sequence; ++tile) {
            transpose_dest<true, false>(final_survivor + tile);
        }

        tile_regs_commit();
        tile_regs_wait();

        CircularBuffer values(values_cb);
        values.reserve_back(1);
        pack_untilize_dest<tiles_per_sequence, tiles_per_sequence>(values_cb, 1, 0, final_survivor);
        values.push_back(1);
        indices.reserve_back(1);
        pack_untilize_dest<tiles_per_sequence, tiles_per_sequence>(
            indices_cb, 1, 0, final_survivor + tiles_per_sequence);
        indices.push_back(1);

        tile_regs_release();
    }
}
