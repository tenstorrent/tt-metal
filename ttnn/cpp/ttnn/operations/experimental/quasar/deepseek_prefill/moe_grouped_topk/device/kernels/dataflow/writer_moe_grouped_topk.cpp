// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Shared layout constants, score_tile/index_tile namespaces, generate_reduce_scalar,
// write_single_scalar, gather<>, and overwrite_index_row_with_sentinel live in the common header.
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/deepseek_prefill/moe_grouped_topk/device/kernels/dataflow/moe_gate_common_dataflow.hpp"

FORCE_INLINE void generate_index_tile(
    const uint32_t cb_expert_index_template, const uint32_t index_write_addr, uint32_t start_expert_index) {
    Noc noc;
    DataflowBuffer cb(cb_expert_index_template);
    cb.reserve_back(1);
    const CoreLocalMem<uint32_t> index_tile_mem(index_write_addr);
    for (uint32_t width_face = 0; width_face < 2; width_face++) {
        uint32_t current_index = start_expert_index + width_face * columns_per_face;
        uint32_t index_face_offset = width_face * index32_tile::face_size_bytes;

        volatile tt_l1_ptr uint32_t* index_cb_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_write_addr + index_face_offset);
        for (uint32_t i = 0; i < columns_per_face; i++) {
            index_cb_ptr[i] = current_index + i;
        }
        uint32_t dm_engine_index_write_offset = index_face_offset + index32_tile::face_line_bytes;
        for (uint32_t i = 1; i < rows_per_face; i++) {
            noc.async_read(
                index_tile_mem,
                cb,
                index32_tile::face_line_bytes,
                {.offset_bytes = index_face_offset},
                {.offset_bytes = dm_engine_index_write_offset});
            dm_engine_index_write_offset += index32_tile::face_line_bytes;
        }
    }

    noc.async_read_barrier();

    noc.async_read(
        index_tile_mem, cb, 2 * index32_tile::face_size_bytes, {}, {.offset_bytes = 2 * index32_tile::face_size_bytes});
    noc.async_read_barrier();
    cb.push_back(1);
}

// Row r holds expert (start + r) in every column, so compute copies the tile into DEST untransposed.
FORCE_INLINE void generate_index_tile_transposed(
    const uint32_t cb_expert_index_template, const uint32_t index_write_addr, uint32_t start_expert_index) {
    Noc noc;
    DataflowBuffer cb(cb_expert_index_template);
    cb.reserve_back(1);
    const CoreLocalMem<uint32_t> index_tile_mem(index_write_addr);
    for (uint32_t row_face = 0; row_face < 2; row_face++) {
        uint32_t face_offset = (2 * row_face) * index32_tile::face_size_bytes;
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(index_write_addr + face_offset);
        uint32_t v = start_expert_index + row_face * rows_per_face;
        for (uint32_t r = 0; r < rows_per_face; r++, v++) {
#pragma GCC unroll 16
            for (uint32_t c = 0; c < columns_per_face; c++) {
                p[r * columns_per_face + c] = v;
            }
        }
        noc.async_read(
            index_tile_mem,
            cb,
            index32_tile::face_size_bytes,
            {.offset_bytes = face_offset},
            {.offset_bytes = face_offset + index32_tile::face_size_bytes});
    }
    noc.async_read_barrier();
    cb.push_back(1);
}

FORCE_INLINE void generate_index_tiles_transposed(const uint32_t cb_expert_index_template, uint32_t width_tiles) {
    DataflowBuffer cb(cb_expert_index_template);
    for (uint32_t i = 0; i < width_tiles; i++) {
        generate_index_tile_transposed(cb_expert_index_template, cb.get_write_ptr(), columns_per_tile * i);
    }
}

FORCE_INLINE void generate_index_tiles(
    const uint32_t cb_expert_index_template, uint32_t width_tiles, uint32_t page_size) {
    DataflowBuffer cb(cb_expert_index_template);
    for (uint32_t i = 0; i < width_tiles; i++) {
        generate_index_tile(cb_expert_index_template, cb.get_write_ptr(), columns_per_tile * i);
    }
}

// Vertically along each tile, write index 0, ..., n_groups - 1
FORCE_INLINE void generate_group_indices_tiles(
    const uint32_t cb_group_index_template, uint32_t width_tiles, uint32_t n_groups) {
    DataflowBuffer cb(cb_group_index_template);
    cb.reserve_back(1);
    uint32_t base_write_addr = cb.get_write_ptr();
    volatile tt_l1_ptr uint32_t* write_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_write_addr);
    for (uint32_t group_index = 0; group_index < n_groups; group_index++) {
        for (uint32_t i = 0; i < columns_per_face; i++) {
            write_ptr[i] = group_index;
        }
        if (group_index > rows_per_face - 1) {
            constexpr uint32_t skip_elements = index32_tile::face_size_bytes / sizeof(uint32_t);
            write_ptr += skip_elements;
        } else {
            constexpr uint32_t skip_elements = index32_tile::face_line_bytes / sizeof(uint32_t);
            write_ptr += skip_elements;
        }
    }
    Noc noc;
    const CoreLocalMem<uint32_t> group_index_tile(base_write_addr);
    noc.async_read(
        group_index_tile, cb, index32_tile::face_size_bytes, {}, {.offset_bytes = index32_tile::face_size_bytes});
    noc.async_read(
        group_index_tile,
        cb,
        index32_tile::face_size_bytes,
        {.offset_bytes = 2 * index32_tile::face_size_bytes},
        {.offset_bytes = 3 * index32_tile::face_size_bytes});
    noc.async_read_barrier();
    cb.push_back(1);
}

FORCE_INLINE void generate_summed_experts_tiles(
    const uint32_t cb_top_experts_per_group,
    const uint32_t cb_sorted_group_scores,
    uint32_t width_tiles,
    uint32_t summed_experts_per_group,
    uint32_t tokens_per_tile) {
    // copy 0,...,summed_experts_per_group-1 rows from cb_sorted_group_scores to 0,...,summed_experts_per_group-1 tile
    // in cb_top_experts_per_group for each width_tile
    // for each group, copy the top experts_per_group rows to cb_top_experts_per_group
    // summed_experts_per_group has experts_per_group tiles, each tile is 32x32 fp32/bf16 elements, divided into 16x16
    // faces in our case, for now, width_tiles = n_groups

    // for each group, copy the top experts_per_group rows to cb_top_experts_per_group
    Noc noc;
    DataflowBuffer top_cb(cb_top_experts_per_group);
    DataflowBuffer sorted_cb(cb_sorted_group_scores);
    top_cb.reserve_back(summed_experts_per_group);
    for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
        sorted_cb.wait_front(1);
        const CoreLocalMem<uint32_t> group_sorted_tile(sorted_cb.get_read_ptr());

        if (width_tile % 2 == 0) {
            for (uint32_t i = 0; i < summed_experts_per_group; i++) {
                noc.async_read(
                    group_sorted_tile,
                    top_cb,
                    score_tile::face_line_bytes,
                    {.offset_bytes = i * score_tile::face_line_bytes},
                    {.offset_bytes = i * score_tile::tile_size_bytes + width_tile * score_tile::face_line_bytes});
                if (tokens_per_tile > rows_per_face) {
                    noc.async_read(
                        group_sorted_tile,
                        top_cb,
                        score_tile::face_line_bytes,
                        {.offset_bytes = score_tile::face_size_bytes + i * score_tile::face_line_bytes},
                        {.offset_bytes = score_tile::face_size_bytes + i * score_tile::tile_size_bytes +
                                         width_tile * score_tile::face_line_bytes});
                }
            }
        } else {
            constexpr uint32_t group_sorted_offset = score_tile::face_size_bytes * 2;
            for (uint32_t i = 0; i < summed_experts_per_group; i++) {
                noc.async_read(
                    group_sorted_tile,
                    top_cb,
                    score_tile::face_line_bytes,
                    {.offset_bytes = group_sorted_offset + (rows_per_face - 1 - i) * score_tile::face_line_bytes},
                    {.offset_bytes = i * score_tile::tile_size_bytes + width_tile * score_tile::face_line_bytes});
                if (tokens_per_tile > rows_per_face) {
                    noc.async_read(
                        group_sorted_tile,
                        top_cb,
                        score_tile::face_line_bytes,
                        {.offset_bytes = group_sorted_offset + score_tile::face_size_bytes +
                                         (rows_per_face - 1 - i) * score_tile::face_line_bytes},
                        {.offset_bytes = score_tile::face_size_bytes + i * score_tile::tile_size_bytes +
                                         width_tile * score_tile::face_line_bytes});
                }
            }
        }
        noc.async_read_barrier();
        sorted_cb.pop_front(1);
    }
    top_cb.push_back(summed_experts_per_group);
}

template <
    uint32_t cb_sorted_group_order,
    uint32_t cb_biased_scores,
    uint32_t cb_expert_index_template,
    uint32_t cb_winning_group_scores,
    uint32_t cb_winning_group_indices,
    uint32_t width_tiles,
    uint32_t topk_groups,
    uint32_t num_group_tiles>
FORCE_INLINE void generate_winning_group_tiles(uint32_t tokens_per_tile) {
    DataflowBuffer biased_cb(cb_biased_scores);
    DataflowBuffer expert_idx_cb(cb_expert_index_template);
    DataflowBuffer sorted_order_cb(cb_sorted_group_order);
    DataflowBuffer winning_scores_cb(cb_winning_group_scores);
    DataflowBuffer winning_indices_cb(cb_winning_group_indices);

    biased_cb.wait_front(width_tiles);
    expert_idx_cb.wait_front(width_tiles);
    sorted_order_cb.wait_front(num_group_tiles);

    winning_scores_cb.reserve_back(topk_groups);
    winning_indices_cb.reserve_back(topk_groups);

    Noc noc;
    const CoreLocalMem<uint32_t> scores_base(biased_cb.get_read_ptr());
    const CoreLocalMem<uint32_t> indices_base(expert_idx_cb.get_read_ptr());

    volatile tt_l1_ptr uint16_t* sorted_indices_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sorted_order_cb.get_read_ptr());

    for (uint32_t k = 0; k < topk_groups; k++) {
        uint32_t scores_dest_offset = k * score_tile::tile_size_bytes;
        uint32_t indices_dest_offset = k * index32_tile::tile_size_bytes;

        uint32_t k_indices_offset_0_15;
        uint32_t k_indices_offset_16_31;

        if (k < rows_per_face) {
            k_indices_offset_0_15 = k * rows_per_face;
            k_indices_offset_16_31 = elements_per_face + k * rows_per_face;
        } else {
            k_indices_offset_0_15 = 2 * elements_per_face + (k - rows_per_face) * rows_per_face;
            k_indices_offset_16_31 = 3 * elements_per_face + (k - rows_per_face) * rows_per_face;
        }

        uint32_t last_row = (tokens_per_tile < rows_per_face) ? tokens_per_tile : rows_per_face;

#pragma GCC unroll 16
        for (uint32_t t = 0; t < last_row; t++) {
            uint16_t winning_group_idx = sorted_indices_ptr[k_indices_offset_0_15 + t];
            uint32_t score_src_tile_offset = winning_group_idx * score_tile::tile_size_bytes;
            uint32_t index_src_tile_offset = winning_group_idx * index32_tile::tile_size_bytes;

            uint32_t score_row_fl1 = t * score_tile::face_line_bytes;
            uint32_t score_row_fl2 = score_tile::face_size_bytes + score_row_fl1;
            uint32_t index_row_fl1 = t * index32_tile::face_line_bytes;
            uint32_t index_row_fl2 = index32_tile::face_size_bytes + index_row_fl1;

            noc.async_read(
                scores_base,
                winning_scores_cb,
                score_tile::face_line_bytes,
                {.offset_bytes = score_src_tile_offset + score_row_fl1},
                {.offset_bytes = scores_dest_offset + score_row_fl1});
            noc.async_read(
                indices_base,
                winning_indices_cb,
                index32_tile::face_line_bytes,
                {.offset_bytes = index_src_tile_offset + index_row_fl1},
                {.offset_bytes = indices_dest_offset + index_row_fl1});
            noc.async_read(
                scores_base,
                winning_scores_cb,
                score_tile::face_line_bytes,
                {.offset_bytes = score_src_tile_offset + score_row_fl2},
                {.offset_bytes = scores_dest_offset + score_row_fl2});
            noc.async_read(
                indices_base,
                winning_indices_cb,
                index32_tile::face_line_bytes,
                {.offset_bytes = index_src_tile_offset + index_row_fl2},
                {.offset_bytes = indices_dest_offset + index_row_fl2});
        }

        if (tokens_per_tile > rows_per_face) {
#pragma GCC unroll 16
            for (uint32_t t = rows_per_face; t < tokens_per_tile; t++) {
                uint16_t winning_group_idx = sorted_indices_ptr[k_indices_offset_16_31 + (t - rows_per_face)];
                uint32_t score_src_tile_offset = winning_group_idx * score_tile::tile_size_bytes;
                uint32_t index_src_tile_offset = winning_group_idx * index32_tile::tile_size_bytes;

                uint32_t t_off_s = (t - rows_per_face) * score_tile::face_line_bytes;
                uint32_t score_row_fl1 = 2 * score_tile::face_size_bytes + t_off_s;
                uint32_t score_row_fl2 = 3 * score_tile::face_size_bytes + t_off_s;
                uint32_t t_off_i = (t - rows_per_face) * index32_tile::face_line_bytes;
                uint32_t index_row_fl1 = 2 * index32_tile::face_size_bytes + t_off_i;
                uint32_t index_row_fl2 = 3 * index32_tile::face_size_bytes + t_off_i;

                noc.async_read(
                    scores_base,
                    winning_scores_cb,
                    score_tile::face_line_bytes,
                    {.offset_bytes = score_src_tile_offset + score_row_fl1},
                    {.offset_bytes = scores_dest_offset + score_row_fl1});
                noc.async_read(
                    indices_base,
                    winning_indices_cb,
                    index32_tile::face_line_bytes,
                    {.offset_bytes = index_src_tile_offset + index_row_fl1},
                    {.offset_bytes = indices_dest_offset + index_row_fl1});
                noc.async_read(
                    scores_base,
                    winning_scores_cb,
                    score_tile::face_line_bytes,
                    {.offset_bytes = score_src_tile_offset + score_row_fl2},
                    {.offset_bytes = scores_dest_offset + score_row_fl2});
                noc.async_read(
                    indices_base,
                    winning_indices_cb,
                    index32_tile::face_line_bytes,
                    {.offset_bytes = index_src_tile_offset + index_row_fl2},
                    {.offset_bytes = indices_dest_offset + index_row_fl2});
            }
        }
    }

    noc.async_read_barrier();

    biased_cb.pop_front(width_tiles);
    sorted_order_cb.pop_front(num_group_tiles);

    winning_scores_cb.push_back(topk_groups);
    winning_indices_cb.push_back(topk_groups);
}

void kernel_main() {
    constexpr uint32_t cb_out_weights = dfb::out_weights;
    constexpr uint32_t cb_out_indices = dfb::out_indices;
    constexpr uint32_t scores_page_size = get_arg(args::scores_page_size);
    constexpr uint32_t weights_page_size = get_arg(args::weights_page_size);
    constexpr bool row_major_weights = get_arg(args::row_major_weights) != 0;
    constexpr uint32_t indices_page_size = get_arg(args::indices_page_size);
    constexpr uint32_t cb_expert_index_template = dfb::expert_index_template;
    constexpr uint32_t cb_group_index_template = dfb::group_index_template;
    constexpr uint32_t cb_top_experts_per_group = dfb::top_experts_per_group;
    constexpr uint32_t cb_sorted_group_scores = dfb::sorted_group_scores;
    constexpr uint32_t cb_sorted_group_order = dfb::sorted_group_order;
    constexpr uint32_t cb_winning_group_scores = dfb::winning_group_scores;
    constexpr uint32_t cb_winning_group_indices = dfb::winning_group_indices;
    constexpr uint32_t cb_sigmoid_scores = dfb::sigmoid_scores;
    constexpr uint32_t cb_biased_scores = dfb::biased_scores;
    constexpr uint32_t n_activated_expert_tiles = get_arg(args::n_activated_expert_tiles);

    constexpr uint32_t experts = get_arg(args::experts);
    constexpr uint32_t width_tiles = get_arg(args::width_tiles);
    constexpr uint32_t tile_width = get_arg(args::tile_width);
    constexpr uint32_t tile_height = get_arg(args::tile_height);
    constexpr uint32_t tokens = get_arg(args::tokens);
    constexpr uint32_t topk_groups = get_arg(args::topk_groups);
    constexpr uint32_t n_groups = get_arg(args::n_groups);
    constexpr uint32_t summed_experts_per_group = get_arg(args::summed_experts_per_group);
    constexpr uint32_t num_group_tiles = get_arg(args::num_group_tiles);
    constexpr uint32_t cb_reduce_ones_scalar = dfb::reduce_ones_scalar;
    constexpr uint32_t packed_one_scalar = get_arg(args::packed_one_scalar);
    constexpr uint32_t packed_route_scale = get_arg(args::packed_route_scale);
    constexpr uint32_t n_activated_experts = get_arg(args::n_activated_experts);

    constexpr uint32_t packed_epsilon = get_arg(args::packed_epsilon);
    constexpr uint32_t cb_epsilon_scalar = dfb::epsilon_scalar;
    constexpr uint32_t cb_route_scale_scalar = dfb::route_scale_scalar;
    constexpr uint32_t seq_len_tiles = get_arg(args::seq_len_tiles);
    constexpr uint32_t remainder_tokens_per_tile = get_arg(args::remainder_tokens_per_tile);
    constexpr uint32_t cb_gathered_sigmoid = dfb::gathered_sigmoid;
    // Test-only debug output.
#ifdef DUMP_BIASED_SCORES
    constexpr uint32_t cb_biased_dump = dfb::biased_dump;
#endif
    constexpr uint32_t biased_page_size = get_arg(args::biased_page_size);

    const uint32_t start_height_tile = get_arg(args::start_height_tile);
    const uint32_t end_height_tile = get_arg(args::end_height_tile);

    const auto weights_accessor = TensorAccessor(tensor::weights);
    const auto indices_accessor = TensorAccessor(tensor::indices);

    // Optional padding awareness: when a per-device [num_real_tokens, pad_side] row is supplied,
    // padded token rows have their output expert indices overwritten with the
    // sentinel (= experts), so downstream masked_bincount / dispatch / combine skip them.
    uint32_t num_real_tokens = 0xFFFFFFFF;  // default: no padding -> every row is real
    uint32_t pad_side = 0;
    Noc noc;
#ifdef HAS_PADDING_CONFIG
    {
        const auto padding_config_accessor = TensorAccessor(tensor::padding_config);
        Scratchpad<uint32_t> padding_config_scratch(scratch::padding_config);
        noc.async_read(
            padding_config_accessor,
            padding_config_scratch,
            padding_config_accessor.get_aligned_page_size(),
            {.page_id = 0},
            {.offset_bytes = 0});
        noc.async_read_barrier();

        volatile tt_l1_ptr uint32_t* padding_config_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpu_l1_addr(padding_config_scratch));
        num_real_tokens = padding_config_ptr[0];
        pad_side = padding_config_ptr[1];
    }
#endif

    DataflowBuffer out_indices_cb(cb_out_indices);
    DataflowBuffer out_weights_cb(cb_out_weights);
#ifdef DUMP_BIASED_SCORES
    const auto biased_accessor = TensorAccessor(tensor::biased);
    DataflowBuffer biased_dump_cb(cb_biased_dump);
#endif

    // while reader and compute kernels are applying the sigmoid, we can create the topk indices
    // I see no performance difference generating these internally inside the writer kernel
    generate_reduce_scalar(cb_reduce_ones_scalar, packed_one_scalar, n_activated_experts);
    write_single_scalar(cb_epsilon_scalar, packed_epsilon);
    write_single_scalar(cb_route_scale_scalar, packed_route_scale);
    if constexpr (n_groups != 1) {
        // Grouped path reuses these templates across all height tiles (they are never popped).
        generate_index_tiles(cb_expert_index_template, width_tiles, indices_page_size);
        generate_group_indices_tiles(cb_group_index_template, width_tiles, n_groups);
    }

    for (uint32_t height_tile = start_height_tile; height_tile < end_height_tile; height_tile++) {
        // Use remainder_tokens_per_tile only for the LAST tile of the sequence, otherwise use full tile_height
        uint32_t tokens_per_tile = ((height_tile + 1) % seq_len_tiles == 0) ? remainder_tokens_per_tile : tile_height;
        if constexpr (n_groups == 1) {
            // Single expert group: no grouping. The compute kernel's plain top-k consumes (pops) the
            // expert-index template, so it must be regenerated every iteration.
            generate_index_tiles_transposed(cb_expert_index_template, width_tiles);
        } else {
            generate_summed_experts_tiles(
                cb_top_experts_per_group,
                cb_sorted_group_scores,
                width_tiles,
                summed_experts_per_group,
                tokens_per_tile);
            generate_winning_group_tiles<
                cb_sorted_group_order,
                cb_biased_scores,  // Use biased scores for selection/routing; unbiased (sigmoid-only) scores are
                                   // gathered later for final weight computation
                cb_expert_index_template,
                cb_winning_group_scores,
                cb_winning_group_indices,
                width_tiles,
                topk_groups,
                num_group_tiles>(tokens_per_tile);
        }

        out_indices_cb.wait_front(1);

        // Gather unbiased sigmoid scores using the final expert indices
        gather<
            cb_out_indices,
            cb_sigmoid_scores,
            cb_gathered_sigmoid,
            width_tiles,
            n_activated_experts,
            n_activated_expert_tiles>(tokens_per_tile);

        // Overwrite indices for padded token rows with SENTINEL = experts (num_routed_experts).
        // Topk compute ran normally for all rows; we only patch the output indices here.
        if (num_real_tokens < tokens) {
            constexpr uint16_t sentinel = static_cast<uint16_t>(experts);
            uint32_t tile_start_row = height_tile * tile_height;
            volatile tt_l1_ptr uint16_t* idx_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_indices_cb.get_read_ptr());

            for (uint32_t row = 0; row < tokens_per_tile; row++) {
                uint32_t global_row = tile_start_row + row;
                bool is_padded = (pad_side == 0) ? (global_row >= num_real_tokens)           // right-pad
                                                 : (global_row < tokens - num_real_tokens);  // left-pad
                if (is_padded) {
                    overwrite_index_row_with_sentinel(idx_ptr, row, n_activated_experts, sentinel);
                }
            }
        }

        noc.async_write(out_indices_cb, indices_accessor, indices_page_size, {}, {.page_id = height_tile});
        out_weights_cb.wait_front(1);
        if constexpr (row_major_weights) {
            // Compute still packs a BF16 tile. Write each row's one or two face segments
            // directly to the row-major output; no extra conversion program or scratch CB.
            // A BF16 tile stores four 16x16 faces in a 2x2 grid, each with contiguous rows.
            // Select the face by (row / 16, col / 16), then the row within that face.
            // Host validation limits n_activated_experts to 32, so each output row spans at most two faces.
            constexpr uint32_t seq_len = (seq_len_tiles - 1) * tile_height + remainder_tokens_per_tile;
            const uint32_t first_row =
                (height_tile / seq_len_tiles) * seq_len + (height_tile % seq_len_tiles) * tile_height;
            for (uint32_t row = 0; row < tokens_per_tile; ++row) {
                for (uint32_t col = 0; col < n_activated_experts; col += columns_per_face) {
                    constexpr uint32_t face_bytes = rows_per_face * columns_per_face * sizeof(uint16_t);
                    const uint32_t face = (row / rows_per_face) * 2 + col / columns_per_face;
                    const uint32_t source_offset =
                        face * face_bytes + (row % rows_per_face) * columns_per_face * sizeof(uint16_t);
                    const uint32_t count =
                        n_activated_experts - col < columns_per_face ? n_activated_experts - col : columns_per_face;
                    noc.async_write(
                        out_weights_cb,
                        weights_accessor,
                        count * sizeof(uint16_t),
                        {.offset_bytes = source_offset},
                        {.page_id = first_row + row, .offset_bytes = col * sizeof(uint16_t)});
                }
            }
        } else {
            noc.async_write(out_weights_cb, weights_accessor, weights_page_size, {}, {.page_id = height_tile});
        }
        noc.async_writes_flushed();
        out_indices_cb.pop_front(1);
        out_weights_cb.pop_front(1);

        // Test-only debug output.
#ifdef DUMP_BIASED_SCORES
        biased_dump_cb.wait_front(width_tiles);
        for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
            noc.async_write(
                biased_dump_cb,
                biased_accessor,
                biased_page_size,
                {.offset_bytes = width_tile * biased_page_size},
                {.page_id = height_tile * width_tiles + width_tile});
        }
        noc.async_writes_flushed();
        biased_dump_cb.pop_front(width_tiles);
#endif
    }
    noc.async_write_barrier();
}
