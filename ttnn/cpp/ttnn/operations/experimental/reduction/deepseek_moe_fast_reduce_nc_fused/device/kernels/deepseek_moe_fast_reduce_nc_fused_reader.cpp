// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/dprint_pages.h"
#include "experimental/kernel_args.h"

// Compile-time args
constexpr uint32_t act_page_size = get_arg(args::act_page_size);
constexpr uint32_t scores_page_size = get_arg(args::scores_page_size);
constexpr uint32_t scores_tile_size = get_arg(args::scores_tile_size);  // BF16 DFB tile = 2048 bytes
constexpr uint32_t num_cores_to_be_used = get_arg(args::num_cores_to_be_used);
constexpr uint32_t input_granularity = get_arg(args::input_granularity);
constexpr uint32_t reduction_dim = get_arg(args::reduction_dim);
constexpr uint32_t reduction_dim_size = get_arg(args::reduction_dim_size);  // expert_k
constexpr uint32_t inner_num_tiles = get_arg(args::inner_num_tiles);
constexpr uint32_t reduction_num_tiles = get_arg(args::reduction_num_tiles);
constexpr uint32_t num_tokens = get_arg(args::num_tokens);
constexpr uint32_t num_tokens_x32 = get_arg(args::num_tokens_x32);                  // tokens per device == TILE_HEIGHT
constexpr uint32_t cb_scores_rm_page_size = get_arg(args::cb_scores_rm_page_size);  // RM scratch page (one token row)
constexpr uint32_t expert_indices_page_size = get_arg(args::expert_indices_page_size);
constexpr uint32_t expert_mapping_page_size = get_arg(args::expert_mapping_page_size);
constexpr uint32_t cluster_axis = get_arg(args::cluster_axis);
constexpr uint32_t expert_indices_cb_page_size = get_arg(args::expert_indices_cb_page_size);  // L1-aligned stride
constexpr uint32_t expert_mapping_cb_page_size = get_arg(args::expert_mapping_cb_page_size);  // L1-aligned stride
constexpr uint32_t expert_indices_num_pages = get_arg(args::expert_indices_num_pages);
constexpr uint32_t expert_mapping_num_pages = get_arg(args::expert_mapping_num_pages);
constexpr uint32_t mesh_cols = get_arg(args::mesh_cols);  // mesh_shape[1]; needed to decode linearized device ids
constexpr uint32_t num_shared_experts = get_arg(args::num_shared_experts);
// Host packs the BF16 scale (upper 16 bits of float32) into the low 16 bits of this CT arg.
constexpr uint16_t shared_expert_scale_bf16 = static_cast<uint16_t>(get_arg(args::shared_expert_scale_bf16) & 0xFFFF);

constexpr uint32_t num_routed_experts = reduction_dim_size - num_shared_experts;

constexpr uint32_t face2_offset = 512;  // face 2 starts 512 elements into tile
constexpr uint32_t tile_height = 32;

void kernel_main() {
    Noc noc;
    DataflowBuffer cb_in_act(dfb::act);
    DataflowBuffer cb_scores(dfb::scores);
    Scratchpad<uint8_t> scores_rm_scratch(scratch::scores_rm);
    Scratchpad<uint8_t> expert_indices_scratch(scratch::expert_indices);
    Scratchpad<uint8_t> expert_mapping_scratch(scratch::expert_mapping);

    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);
    // Mesh coordinate of the executing device (row, col). Used together with cluster_axis to
    // decide, per (token, k), whether the expert routed for that slot lives on this device's
    // cluster axis (same column when cluster_axis==0, same row when cluster_axis==1).
    const uint32_t mesh_coord_row = get_arg(args::mesh_coord_row);
    const uint32_t mesh_coord_col = get_arg(args::mesh_coord_col);

    // TensorAccessors
    auto act_accessor = TensorAccessor(tensor::input);
    // scores_accessor: each "page" = one token row (reduction_dim_size BF16 scores)
    auto scores_accessor = TensorAccessor(tensor::scores);
    auto expert_indices_accessor = TensorAccessor(tensor::expert_indices);
    auto expert_mapping_accessor = TensorAccessor(tensor::expert_mapping);

    ////////////////////////////////////////////////////////////////////////////
    // Prologue 0: Mirror the full expert_indices_tensor and expert_mapping_tensor
    // into their dedicated L1 scratchpads. Both tensors are small enough to fit entirely;
    // pulling the data up front lets downstream consumers index them without
    // re-issuing DRAM reads on the hot path. Each scratchpad holds one L1-aligned
    // page per DRAM page (host-side sizing in the program factory).
    ////////////////////////////////////////////////////////////////////////////

    uint32_t expert_indices_ptr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(expert_indices_scratch.local_mem()));
    for (uint32_t p = 0; p < expert_indices_num_pages; ++p) {
        noc.async_read(
            expert_indices_accessor,
            CoreLocalMem<uint32_t>(expert_indices_ptr + p * expert_indices_cb_page_size),
            expert_indices_page_size,
            {.page_id = p},
            {});
    }

    uint32_t expert_mapping_ptr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(expert_mapping_scratch.local_mem()));
    for (uint32_t p = 0; p < expert_mapping_num_pages; ++p) {
        noc.async_read(
            expert_mapping_accessor,
            CoreLocalMem<uint32_t>(expert_mapping_ptr + p * expert_mapping_cb_page_size),
            expert_mapping_page_size,
            {.page_id = p},
            {});
    }
    noc.async_read_barrier();

    ////////////////////////////////////////////////////////////////////////////
    // Prologue: Load all raw RM scores into the scores_rm scratchpad, then build
    // BF16 score tiles in cb_scores using BroadcastType::COL format.
    //
    // scores layout (ROW_MAJOR): [tokens, 1, seq, reduction_dim_size]
    // One page = one token row of reduction_dim_size BF16 scores (= cb_scores_rm_page_size bytes)
    //
    // Target: cb_scores holds num_row_tiles * reduction_dim_size tiles, one per (row tile r, expert e) at
    // index r * reduction_dim_size + e.  Tile (r, e): column 0 row j holds score[32 * r + j, e] (zero for the
    // padding rows past num_tokens in the last row tile).  Only column 0 is written; BroadcastType::COL reads
    // column 0 alone.  The compute kernel picks the tile by the output tile's row tile.
    //
    // BF16 32x32 tile face layout (4 faces, each 16x16):
    //   Face 0 (rows  0-15, cols  0-15): base offset 0   (uint16 index)
    //   Face 1 (rows  0-15, cols 16-31): base offset 256
    //   Face 2 (rows 16-31, cols  0-15): base offset 512
    //   Face 3 (rows 16-31, cols 16-31): base offset 768
    // Within a face, element at (row r, col c): index = r * 16 + c
    // So column-0 of row j within the tile:
    //   j < 16  → face 0 → uint16 index: j * 16
    //   j >= 16 → face 2 → uint16 index: 512 + (j-16) * 16
    ////////////////////////////////////////////////////////////////////////////
    constexpr uint32_t num_row_tiles = num_tokens_x32 / tile_height;

    // Step 1: Read all token rows from DRAM into scratch staging buffer
    uint32_t scores_rm_ptr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(scores_rm_scratch.local_mem()));
    for (uint32_t t = 0; t < num_tokens; ++t) {
        noc.async_read(
            scores_accessor,
            CoreLocalMem<uint32_t>(scores_rm_ptr + t * cb_scores_rm_page_size),
            scores_page_size,
            {.page_id = t},
            {});
    }
    noc.async_read_barrier();
    // The scratchpads are cached on Quasar DM: invalidate what the NoC wrote before the loads below read it.
    const auto scores_rm_lock = scores_rm_scratch.scoped_lock(0, scores_rm_scratch.size());
    const auto expert_indices_lock = expert_indices_scratch.scoped_lock(0, expert_indices_scratch.size());
    const auto expert_mapping_lock = expert_mapping_scratch.scoped_lock(0, expert_mapping_scratch.size());

    // Step 2: Permute and to_layout scores; rm [token][expert] in uint16 units, row stride = reduction_dim_size
    cb_scores.reserve_back(num_row_tiles * reduction_dim_size);
    uint32_t scores_write_ptr = cb_scores.get_write_ptr();

    volatile tt_l1_ptr uint16_t* scores_rm_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scores_rm_ptr);
    volatile tt_l1_ptr uint16_t* scores_tile_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scores_write_ptr);
    volatile tt_l1_ptr uint16_t* expert_indices_u16 =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(expert_indices_ptr);
    volatile tt_l1_ptr uint16_t* expert_mapping_u16 =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(expert_mapping_ptr);
    const uint32_t tile_u16_stride = scores_tile_size / sizeof(uint16_t);  // 1024 uint16 per tile

    // ---- On-axis predicate setup --------------------------------------------------------------
    // For each (token, k) the prologue checks whether the expert this slot routes to lives on
    // this device's cluster axis. If it doesn't, the score is zeroed so the compute kernel's
    // weighted sum drops the contribution; otherwise the original score is written through.
    //
    // expert_id    = expert_indices_u16[t * indices_stride + k]
    // owner_device = expert_mapping_u16[mapping_row * mapping_stride + expert_id]   (linearized)
    // owner_row    = owner_device / mesh_cols
    // owner_col    = owner_device % mesh_cols
    // cluster_axis == 0: cluster is a column → on_axis iff owner_col == mesh_coord_col
    // cluster_axis == 1: cluster is a row    → on_axis iff owner_row == mesh_coord_row
    //
    // Note on the zero literal: the score tiles hold BF16 values addressed as uint16. BF16 +0.0
    // is bit pattern 0x0000, so writing static_cast<uint16_t>(0) is bit-identical to BF16 zero.
    constexpr uint16_t bf16_zero = 0x0000;
    const uint32_t indices_page_stride_u16 = expert_indices_cb_page_size / sizeof(uint16_t);
    const uint32_t mapping_page_stride_u16 = expert_mapping_cb_page_size / sizeof(uint16_t);
    const uint32_t local_device_idx = mesh_coord_row * mesh_cols + mesh_coord_col;
    // If the mapping was supplied as a single replicated page (shape [1, experts]) every device
    // sees the same row, so just read row 0. If it was supplied per dispatch-device (shape
    // [devices, experts] from map_shared_experts) read this device's row.
    const uint32_t mapping_row = (expert_mapping_num_pages == 1) ? 0u : local_device_idx;
    volatile tt_l1_ptr uint16_t* mapping_row_base = expert_mapping_u16 + mapping_row * mapping_page_stride_u16;

    auto compute_on_axis = [&](uint32_t t, uint32_t k) -> bool {
        const uint16_t expert_id = expert_indices_u16[t * indices_page_stride_u16 + k];
        const uint32_t owner_device = mapping_row_base[expert_id];
        if constexpr (cluster_axis == 0) {
            return (owner_device % mesh_cols) == mesh_coord_col;
        } else {
            return (owner_device / mesh_cols) == mesh_coord_row;
        }
    };

    // [token][1][s=1][k] -> [row tile][k][1][j][s_padded=32]
    for (uint32_t r = 0; r < num_row_tiles; ++r) {
        for (uint32_t k = 0; k < reduction_dim_size; ++k) {
            volatile tt_l1_ptr uint16_t* expert_tile = scores_tile_u16 + (r * reduction_dim_size + k) * tile_u16_stride;
            const bool is_shared_expert = (k >= num_routed_experts);
            for (uint32_t j = 0; j < tile_height; ++j) {
                const uint32_t t = r * tile_height + j;
                // Column 0 of row j: face 0 for j < 16, face 2 for j >= 16.
                const uint32_t col0_index = (j < 16) ? j * 16 : face2_offset + (j - 16) * 16;
                if (t >= num_tokens) {
                    // Padding rows past the last token: BF16 +0.0 (bit pattern 0x0000).
                    expert_tile[col0_index] = bf16_zero;
                } else if (is_shared_expert) {
                    expert_tile[col0_index] = shared_expert_scale_bf16;
                } else {
                    // score location in RM: t * (cb_scores_rm_page_size / 2) + k
                    const uint16_t score = scores_rm_u16[t * (cb_scores_rm_page_size / 2) + k];
                    expert_tile[col0_index] = compute_on_axis(t, k) ? score : bf16_zero;
                }
            }
        }
    }

    // Step 3: Release scores to compute kernel
    cb_scores.push_back(num_row_tiles * reduction_dim_size);

    ////////////////////////////////////////////////////////////////////////////
    // Main loop: stream activation tiles into cb_in_act (same as original op)
    ////////////////////////////////////////////////////////////////////////////
    uint32_t l1_write_addr;
    uint32_t input_granularity_index = 0;

    for (uint32_t tiles_read = start_tiles_read; tiles_read < start_tiles_to_read; tiles_read += num_cores_to_be_used) {
        uint32_t read_tile_id;
        if constexpr (reduction_dim == 0) {
            read_tile_id = tiles_read;
        } else {
            read_tile_id = ((tiles_read / inner_num_tiles) * reduction_num_tiles) + (tiles_read % inner_num_tiles);
        }

        // Now reduce all tiles in the reduction dim. The first index is the
        // same as the output index. After that need to increment by the
        // size of the inner dimensions in tiles. E.g. for 130 tiles,
        // the increment is 130. If 4 tiles need to be reduced, then the
        // first core would access tiles at indices 0, 130, 260, 390, 64,
        // 64+130, 64+260, 64+390, 128, 128+130, 128+260, and 128+390.
        for (uint32_t j = 0; j < reduction_dim_size; ++j) {
            if (input_granularity_index == 0) {
                cb_in_act.reserve_back(input_granularity);
                l1_write_addr = cb_in_act.get_write_ptr();
            }
            noc.async_read(
                act_accessor, CoreLocalMem<uint32_t>(l1_write_addr), act_page_size, {.page_id = read_tile_id}, {});

            l1_write_addr += act_page_size;
            read_tile_id += inner_num_tiles;
            input_granularity_index++;

            if (input_granularity_index == input_granularity) {
                noc.async_read_barrier();
                cb_in_act.push_back(input_granularity);
                input_granularity_index = 0;
            }
        }
    }
}
