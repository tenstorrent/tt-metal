// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_lightning_select_kv_device_operation.hpp"

#include <algorithm>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

namespace {

constexpr const char* kReaderSource =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/fused_lightning_select_kv/device/kernels/dataflow/"
    "reader_fused_lightning_select_kv.cpp";
constexpr const char* kWriterSource =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/fused_lightning_select_kv/device/kernels/dataflow/"
    "writer_fused_lightning_select_kv.cpp";
constexpr const char* kComputeSource =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/fused_lightning_select_kv/device/kernels/compute/"
    "fused_lightning_select_kv.cpp";

constexpr uint32_t kNumEntriesPerDfb = 2;
constexpr uint32_t kHeadsPerQueryTile = 8;
// kv rows each data-movement kernel stages in L1 while gathering; half are read while the other half drain.
constexpr uint32_t kKvStageRows = 16;
// A row whose threshold bin holds at most max_ties keys is resolved from them in one exchange: up to
// kMaxTies, as many as fit every core's counts for every row in kTieGatherBytes on the coordinator.
constexpr uint32_t kMaxTies = 32;
constexpr uint32_t kTieGatherBytes = 64 * 1024;

DataflowBufferSpec make_dfb(const DFBSpecName& name, const Tensor& tensor, uint32_t num_entries = kNumEntriesPerDfb) {
    return DataflowBufferSpec{
        .unique_id = name,
        .entry_size = tensor.buffer()->page_size(),
        .num_entries = num_entries,
        .data_format_metadata = datatype_to_dataformat_converter(tensor.dtype()),
    };
}

}  // namespace

ttnn::device_operation::ProgramArtifacts
FusedLightningSelectKvDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    const Tensor& kv_output = output.at(0);
    const Tensor& scores_output = output.at(1);
    const auto* device = kv_output.device();
    const auto& query_shard = tensor_args.query.memory_config().shard_spec().value();
    const CoreRangeSet& all_cores = query_shard.grid;
    // B == 1: each core holds all Sq query rows (Hi heads each, row-major [Sq * Hi, D]) and their
    // [Sq, Hi] weights.
    // The shards hold those values row-major in whatever shard shape, so take the counts from the logical shapes:
    // head_weights [num_cores, 1, Sq, Hi], query [num_cores, Sq * Hi, 1, D].
    // A row split (query_row_tensor) scores one of the replicas' Sq rows, chosen on device, as a one-row select:
    // the kernels see num_queries = 1 and read the inputs' num_rows_in rows.
    const bool row_split = tensor_args.query_row_tensor.has_value();
    const uint32_t num_rows_in = tensor_args.head_weights.logical_shape()[-2];
    const uint32_t num_queries = row_split ? 1 : num_rows_in;
    const uint32_t num_heads = tensor_args.query.logical_shape()[1] / num_rows_in;
    const uint32_t d_tiles = tensor_args.query.logical_shape()[-1] / tt::constants::TILE_WIDTH;
    // The borrowed query / weights buffers cover the whole replicas.
    const uint32_t num_query_tiles = num_rows_in * num_heads * d_tiles;
    const uint32_t num_weight_tiles = num_rows_in * num_heads / tt::constants::TILE_WIDTH;
    const bool has_valid_length = tensor_args.valid_length_tensor.has_value();
    const bool has_new_kv_row = tensor_args.new_kv_row.has_value();
    const uint32_t num_new_kv_rows =
        has_new_kv_row ? static_cast<uint32_t>(tensor_args.new_kv_row_index->logical_shape().volume()) : 0;
    const bool has_num_keys = tensor_args.num_keys_tensor.has_value();
    const bool is_candidate_source = args.candidate_topk_blocks > 0;
    // A row split returns its row's candidates page, as one part over the whole key range; in candidate source
    // mode it writes the row's candidate blocks locally (no merge of blocks across devices).
    const bool is_partial = args.num_parts > 1 || row_split;
    const bool local_candidates = is_candidate_source && args.num_parts == 1;
    // A row split with a key split too (num_parts > 1: row query_row's keys over num_parts devices) returns its
    // part's candidates page with the candidate blocks, as a key split does.
    const uint32_t page_blocks = row_split && args.num_parts == 1 ? 0 : args.candidate_topk_blocks;
    const bool has_row_table = tensor_args.row_table.has_value();
    const bool has_page_table_row = tensor_args.page_table_row_tensor.has_value();
    const bool has_kv_page_table = tensor_args.kv_page_table.has_value();
    const bool has_row_mask = tensor_args.row_mask_table.has_value();
    const uint32_t page_block_size = tensor_args.key_cache.logical_shape()[-2];
    const uint32_t chunks_per_block = page_block_size / tt::constants::TILE_HEIGHT;

    const auto& paged_key_shape = tensor_args.key_cache.padded_shape();
    const uint32_t num_tiles_per_block_of_key = paged_key_shape[-1] * paged_key_shape[-2] / tt::constants::TILE_HW;

    // ---- Resource names ----
    const DFBSpecName QUERY_RM_DFB{"query_rm"};
    const DFBSpecName QUERY_TILED_DFB{"query_tiled"};
    const DFBSpecName KEY_DFB{"key"};
    const DFBSpecName WEIGHTS_DFB{"weights"};
    const DFBSpecName INDICES_DFB{"indices"};
    const DFBSpecName KV_DFB{"kv"};
    const DFBSpecName KV_WR_DFB{"kv_wr"};
    const DFBSpecName BLOCKS_DFB{"blocks"};
    const DFBSpecName SEL_DFB{"sel"};
    const DFBSpecName CUR_POS_DFB{"cur_pos"};
    const DFBSpecName CTRL_DFB{"ctrl"};
    const DFBSpecName SCORES_DFB{"scores"};
    const DFBSpecName HIST_DFB{"hist"};
    const DFBSpecName HIST_GATHER_DFB{"hist_gather"};
    const DFBSpecName SELECT_DFB{"select"};
    const DFBSpecName HIST_SCATTER_DFB{"hist_scatter"};
    const DFBSpecName HIST_SUM_DFB{"hist_sum"};
    const DFBSpecName CAND_LIST_DFB{"cand_list"};
    const DFBSpecName HELPER_DFB{"helper"};

    const SemaphoreSpecName SEM_HIST_ARRIVED{"hist_arrived"};
    const SemaphoreSpecName SEM_SLICE_ARRIVED{"slice_arrived"};
    const SemaphoreSpecName SEM_SELECT_READY{"select_ready"};
    const SemaphoreSpecName SEM_ALLOC_DONE{"alloc_done"};

    const TensorParamName QUERY{"query"};
    const TensorParamName KEY_CACHE{"key_cache"};
    const TensorParamName HEAD_WEIGHTS{"head_weights"};
    const TensorParamName KV_CACHE{"kv_cache"};
    const TensorParamName PAGE_TABLE{"page_table"};
    const TensorParamName CUR_POS{"cur_pos"};
    const TensorParamName VALID_LENGTH{"valid_length"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName SCORES{"scores"};
    const TensorParamName NEW_KV_ROW{"new_kv_row"};
    const TensorParamName NEW_KV_ROW_INDEX{"new_kv_row_index"};
    const TensorParamName NUM_KEYS{"num_keys"};
    const TensorParamName CANDIDATE_BLOCKS{"candidate_blocks"};
    const TensorParamName POOL_COUNT{"pool_count"};
    const TensorParamName PART_INDEX{"part_index"};
    const TensorParamName ROW_TABLE{"row_table"};
    const TensorParamName PAGE_TABLE_ROW{"page_table_row"};
    const TensorParamName KV_PAGE_TABLE{"kv_page_table"};
    const DFBSpecName ROW_TBL_DFB{"row_tbl"};
    const TensorParamName ROW_MASK{"row_mask"};
    const TensorParamName QUERY_ROW{"query_row"};
    const DFBSpecName ROW_MASK_DFB{"row_mask_l1"};

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    // ---- Dataflow buffers ----
    // reader -> compute: query, key, weights
    // compute -> reader: indices (top-k positions used to gather kv rows)
    // reader -> writer: physical block of each of this core's blocks
    // writer -> reader: this core's selected kv_cache rows; each kernel gathers half on its own NoC
    //
    // query and weights are borrowed from their replicated shards: every core already holds all
    // Hi query rows and the one weights row. A row-major row of 32 values is exactly one 1x32 tile,
    // so each weights entry is one 1x32 tile.
    const tt::tt_metal::Tile row_tile({1, tt::constants::TILE_WIDTH});
    const auto make_replicated_dfb =
        [&row_tile](const DFBSpecName& name, const TensorParamName& param, const Tensor& tensor, uint32_t num_tiles) {
            const tt::DataFormat format = datatype_to_dataformat_converter(tensor.dtype());
            return DataflowBufferSpec{
                .unique_id = name,
                .entry_size = row_tile.get_tile_size(format),
                .num_entries = num_tiles,
                .data_format_metadata = format,
                .tile_format_metadata = row_tile,
                .borrowed_from = param,
            };
        };
    const DataflowBufferSpec weights_dfb =
        make_replicated_dfb(WEIGHTS_DFB, HEAD_WEIGHTS, tensor_args.head_weights, num_weight_tiles);

    // The same query shard viewed as row-major 8-row strips: entry i of strip g covers rows
    // [8g, 8g + 8) and columns [32i, 32i + 32). Compute tilizes each strip into query_tiled, one
    // 8x32 tile per (8-head group, D/32 slice), heads along rows.
    const tt::tt_metal::Tile head_group_tile({kHeadsPerQueryTile, tt::constants::TILE_WIDTH});
    const tt::DataFormat query_format = datatype_to_dataformat_converter(tensor_args.query.dtype());
    const uint32_t num_query_group_tiles = num_query_tiles / kHeadsPerQueryTile;
    const DataflowBufferSpec query_rm_dfb{
        .unique_id = QUERY_RM_DFB,
        .entry_size = head_group_tile.get_tile_size(query_format),
        .num_entries = num_query_group_tiles,
        .data_format_metadata = query_format,
        .tile_format_metadata = head_group_tile,
        .borrowed_from = QUERY,
    };
    const DataflowBufferSpec query_tiled_dfb{
        .unique_id = QUERY_TILED_DFB,
        .entry_size = head_group_tile.get_tile_size(query_format),
        .num_entries = num_queries * num_heads * d_tiles / kHeadsPerQueryTile,
        .data_format_metadata = query_format,
        .tile_format_metadata = head_group_tile,
    };

    // One fp32 1x32 score tile per 32 keys and query row. Sized for the largest per-core share of the
    // page table so the writer can keep every score this core produces resident for the top-k select.
    const uint32_t cores_in_grid = all_cores.num_cores();
    const uint32_t max_num_blocks = tensor_args.page_table_tensor.logical_shape()[-1];
    // The blocks a call can score: the whole table, or the caller's max_selectable_keys bound (the kernels split the
    // blocks holding the call's num_keys over the cores, so a per-core share sized for the bound holds any smaller
    // count).
    const uint32_t capacity_blocks =
        args.max_selectable_keys > 0 ? std::min(max_num_blocks, tt::div_up(args.max_selectable_keys, page_block_size))
                                     : max_num_blocks;
    const uint32_t max_blocks_per_part = tt::div_up(capacity_blocks, args.num_parts);
    const uint32_t max_blocks_per_core = tt::div_up(max_blocks_per_part, cores_in_grid);
    const uint32_t local_key_capacity = std::max(max_blocks_per_core, 1u) * page_block_size;
    constexpr tt::DataFormat scores_format = tt::DataFormat::Float32;
    const DataflowBufferSpec scores_dfb{
        .unique_id = SCORES_DFB,
        .entry_size = row_tile.get_tile_size(scores_format),
        .num_entries = std::max(max_blocks_per_core, 1u) * chunks_per_block * num_queries,
        .data_format_metadata = scores_format,
        .tile_format_metadata = row_tile,
    };

    // Every core histograms each query row into 256 bins, [Sq][256] words. The global histogram is
    // summed in parallel: the Sq * 256 bins are split into 16-byte slices (the NoC L1 alignment), each
    // owner holds a contiguous run of slices (which may span query rows) and reads its run from every
    // core that has keys.
    constexpr uint32_t kTopkHistBins = 256;
    constexpr uint32_t kHistBinsPerSlice = 4;
    const uint32_t hist_words = num_queries * kTopkHistBins;
    const uint32_t hist_num_slices = hist_words / kHistBinsPerSlice;
    const uint32_t hist_slices_per_owner = tt::div_up(hist_num_slices, std::min(cores_in_grid, hist_num_slices));
    const uint32_t hist_num_owners = tt::div_up(hist_num_slices, hist_slices_per_owner);
    // An owner's summed bins, then the total of each of its slices (padded to 16 B).
    const uint32_t owner_chunk_words =
        (hist_slices_per_owner * kHistBinsPerSlice) + tt::round_up(hist_slices_per_owner, kHistBinsPerSlice);

    // Writer-local scratch for this core's top-k histograms.
    const DataflowBufferSpec hist_dfb{
        .unique_id = HIST_DFB,
        .entry_size = hist_words * static_cast<uint32_t>(sizeof(uint32_t)),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // Once the thresholds are known, every core sends {keys above the threshold bin, keys in it} per
    // query row (padded to 16 B, the NoC L1 alignment) to slot core_index of this buffer on the
    // coordinator (core 0). It is allocated on every core so its L1 address is the same everywhere,
    // but only core 0's copy is used.
    // Per query row {keys above, keys in the bin, then up to kMaxTies of those keys}: once at most kMaxTies
    // keys of a row are left in its threshold bin, the coordinator resolves the row from them.
    // Query row r's counts go to core r, which allocates the row.
    const uint32_t gather_row_words = kTieGatherBytes / (cores_in_grid * sizeof(uint32_t));
    const uint32_t max_ties = std::clamp(gather_row_words, 3u, kMaxTies + 2) - 2;
    TT_FATAL(num_queries <= cores_in_grid, "fused_lightning_select_kv: every query row needs a core of its own");
    const DataflowBufferSpec hist_gather_dfb{
        .unique_id = HIST_GATHER_DFB,
        .entry_size = tt::round_up(2 + max_ties, 4u) * static_cast<uint32_t>(sizeof(uint32_t)),
        .num_entries = cores_in_grid,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // Entry c of hist_scatter holds core c's copy of the bins this core owns; entry 0 then stages
    // the owner's chunk for the coordinator.
    const DataflowBufferSpec hist_scatter_dfb{
        .unique_id = HIST_SCATTER_DFB,
        .entry_size = owner_chunk_words * static_cast<uint32_t>(sizeof(uint32_t)),
        .num_entries = cores_in_grid,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // Owners write their chunks here on the coordinator.
    const DataflowBufferSpec hist_sum_dfb{
        .unique_id = HIST_SUM_DFB,
        .entry_size = hist_num_owners * owner_chunk_words * static_cast<uint32_t>(sizeof(uint32_t)),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // Coordinator -> all cores, after every radix pass: 8 global words {query rows still selecting,
    // pad...}, then per query row a header {threshold prefix, prefix bits, keys above it, keys still
    // needed from it, resolved from ties, pad, pad, pad}; after the last pass core r multicasts query row
    // r's header and allocation, per core {keys to contribute, of which equal to the threshold, output
    // offset}, each row's allocation a 16 B aligned run of its own.
    const uint32_t alloc_row_words = tt::round_up(3 * cores_in_grid, 4u);
    const uint32_t kTopkSelectWords = tt::round_up(8 + (8 * num_queries), 4u) + (num_queries * alloc_row_words);
    const DataflowBufferSpec select_dfb{
        .unique_id = SELECT_DFB,
        .entry_size = kTopkSelectWords * sizeof(uint32_t),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };

    // The page-table slice of this core's blocks, so the writer can map selected keys to kv_cache rows.
    const DataflowBufferSpec blocks_dfb{
        .unique_id = BLOCKS_DFB,
        .entry_size = tt::round_up(std::max(max_blocks_per_core, 1u) * static_cast<uint32_t>(sizeof(uint32_t)), 16u),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // This core's selected keys over all query rows, each listed once: {num_keys, pad, pad, pad}, then
    // the reader's first output page per query row, then up to sel_max_rows kv_cache row ids in local
    // key order, then the mask of query rows that selected each.
    const uint32_t sel_max_rows = std::min(local_key_capacity, num_queries * args.k);
    const uint32_t sel_rows_word = 4 + tt::round_up(num_queries, 4u);
    const DataflowBufferSpec sel_dfb{
        .unique_id = SEL_DFB,
        .entry_size = tt::round_up((sel_rows_word + 2 * sel_max_rows) * static_cast<uint32_t>(sizeof(uint32_t)), 16u),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // Writer -> reader mailbox: the reader takes half of each radix pass's owner reduction (select_helper.hpp).
    const DataflowBufferSpec helper_dfb{
        .unique_id = HELPER_DFB,
        .entry_size = 16 * static_cast<uint32_t>(sizeof(uint32_t)),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    // Writer-local: per query row, the local indices of the keys still in the running after each
    // radix pass, so later passes and the final list skip the rest.
    TT_FATAL(
        local_key_capacity <= (1u << 16),
        "fused_lightning_select_kv: {} keys per core do not fit the 16-bit candidate lists; use a larger grid",
        local_key_capacity);
    // Writer-local: per local key, the mask of query rows that selected it.
    const DFBSpecName MARKS_DFB{"marks"};
    const DataflowBufferSpec marks_dfb{
        .unique_id = MARKS_DFB,
        .entry_size = tt::round_up(local_key_capacity * static_cast<uint32_t>(sizeof(uint32_t)), 16u),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt32,
    };
    const DataflowBufferSpec cand_list_dfb{
        .unique_id = CAND_LIST_DFB,
        .entry_size = tt::round_up(num_queries * local_key_capacity * static_cast<uint32_t>(sizeof(uint16_t)), 16u),
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::UInt16,
    };

    const DataflowBufferSpec key_dfb =
        make_dfb(KEY_DFB, tensor_args.key_cache, num_tiles_per_block_of_key * 2);  // 2 for Double Buffering
    constexpr tt::DataFormat indices_format = tt::DataFormat::UInt32;
    constexpr tt::DataFormat cur_pos_format = tt::DataFormat::UInt32;

    const DataflowBufferSpec indices_dfb{
        .unique_id = INDICES_DFB,
        .entry_size = tt::tile_size(indices_format),
        .num_entries = kNumEntriesPerDfb,
        .data_format_metadata = indices_format,
    };

    const DataflowBufferSpec cur_pos_dfb{
        .unique_id = CUR_POS_DFB,
        .entry_size = tt::tile_size(cur_pos_format),
        .num_entries = 1,
        .data_format_metadata = cur_pos_format,
    };

    // Entry 0 carries the per-core block count to compute; entry 1 is the reader's page-table scratch.
    const DataflowBufferSpec ctrl_dfb{
        .unique_id = CTRL_DFB,
        .entry_size = tt::tile_size(cur_pos_format),
        .num_entries = 2,
        .data_format_metadata = cur_pos_format,
    };

    // ---- Tensor parameters ----
    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = QUERY, .spec = tensor_args.query.tensor_spec()},
        TensorParameter{.unique_id = KEY_CACHE, .spec = tensor_args.key_cache.tensor_spec()},
        TensorParameter{.unique_id = HEAD_WEIGHTS, .spec = tensor_args.head_weights.tensor_spec()},
        TensorParameter{.unique_id = KV_CACHE, .spec = tensor_args.kv_cache.tensor_spec()},
        TensorParameter{.unique_id = PAGE_TABLE, .spec = tensor_args.page_table_tensor.tensor_spec()},
        TensorParameter{.unique_id = CUR_POS, .spec = tensor_args.cur_pos_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = kv_output.tensor_spec()},
        TensorParameter{.unique_id = SCORES, .spec = scores_output.tensor_spec()},
    };

    Group<TensorBinding> reader_tensor_bindings = {
        TensorBinding{.tensor_parameter_name = KEY_CACHE, .accessor_name = "key_cache"},
        TensorBinding{.tensor_parameter_name = KV_CACHE, .accessor_name = "kv_cache"},
        TensorBinding{.tensor_parameter_name = PAGE_TABLE, .accessor_name = "page_table"},
        TensorBinding{.tensor_parameter_name = CUR_POS, .accessor_name = "cur_pos"},
        TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
    };
    if (has_valid_length) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = VALID_LENGTH, .spec = tensor_args.valid_length_tensor->tensor_spec()});
        reader_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = VALID_LENGTH, .accessor_name = "valid_length"});
    }
    if (has_num_keys) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = NUM_KEYS, .spec = tensor_args.num_keys_tensor->tensor_spec()});
        reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = NUM_KEYS, .accessor_name = "num_keys"});
    }
    if (args.num_parts > 1) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = PART_INDEX, .spec = tensor_args.part_index_tensor->tensor_spec()});
        reader_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = PART_INDEX, .accessor_name = "part_index"});
    }
    if (row_split) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = QUERY_ROW, .spec = tensor_args.query_row_tensor->tensor_spec()});
        reader_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = QUERY_ROW, .accessor_name = "query_row"});
    }

    Group<TensorBinding> writer_tensor_bindings = {
        TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
        TensorBinding{.tensor_parameter_name = KV_CACHE, .accessor_name = "kv_cache"},
        TensorBinding{.tensor_parameter_name = SCORES, .accessor_name = "scores"},
    };
    KernelSpec::CompilerOptions writer_compiler_options;
    if (has_new_kv_row) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = NEW_KV_ROW, .spec = tensor_args.new_kv_row->tensor_spec()});
        tensor_parameters.push_back(
            TensorParameter{.unique_id = NEW_KV_ROW_INDEX, .spec = tensor_args.new_kv_row_index->tensor_spec()});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = PAGE_TABLE, .accessor_name = "page_table"});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = NEW_KV_ROW, .accessor_name = "new_kv_row"});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = NEW_KV_ROW_INDEX, .accessor_name = "new_kv_row_index"});
        writer_compiler_options.defines.emplace("HAS_NEW_KV_ROW", "1");
    }
    const uint32_t kv_page_bytes = static_cast<uint32_t>(tensor_args.kv_cache.buffer()->page_size());
    // The writer's kv staging rows; with num_parts > 1 core 0 assembles the candidates page there
    // instead, which in candidate source mode can be larger than the gather's stage.
    // Several query rows gather several times the rows, so each kernel keeps more reads in flight.
    const uint32_t kv_stage_rows = num_queries > 1 ? 2 * kKvStageRows : kKvStageRows;
    uint32_t kv_wr_rows = kv_stage_rows;
    // num_parts > 1: one candidates page per query row, each starting cand_page_words words after the last.
    const uint32_t cand_page_words = tt::round_up(2 * args.k + 16 + 2 * page_blocks, 16u);
    if (local_candidates) {
        // Core 0 assembles every query row's candidate list (64 B aligned each), then the Sq pool counts,
        // in its kv_wr stage; a row split's lists follow its candidates page there.
        const uint32_t list_bytes =
            num_queries * tt::round_up(args.candidate_topk_blocks * static_cast<uint32_t>(sizeof(uint32_t)), 64u);
        const uint32_t page_bytes =
            row_split ? num_queries * cand_page_words * static_cast<uint32_t>(sizeof(uint32_t)) : 0;
        const uint32_t needed_bytes =
            page_bytes + list_bytes + tt::round_up(num_queries * static_cast<uint32_t>(sizeof(uint32_t)), 64u);
        kv_wr_rows = std::max(kv_wr_rows, tt::round_up(tt::div_up(needed_bytes, kv_page_bytes), 2u));
        tensor_parameters.push_back(TensorParameter{.unique_id = CANDIDATE_BLOCKS, .spec = output.at(2).tensor_spec()});
        tensor_parameters.push_back(TensorParameter{.unique_id = POOL_COUNT, .spec = output.at(3).tensor_spec()});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = CANDIDATE_BLOCKS, .accessor_name = "candidate_blocks"});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = POOL_COUNT, .accessor_name = "pool_count"});
    }
    if (is_candidate_source) {
        writer_compiler_options.defines.emplace("CANDIDATE_SOURCE", "1");
    }
    if (is_partial && local_candidates) {
        writer_compiler_options.defines.emplace("LOCAL_CANDIDATES", "1");
    }
    if (is_partial) {
        const uint32_t cand_bytes = num_queries * cand_page_words * static_cast<uint32_t>(sizeof(uint32_t));
        kv_wr_rows = std::max(kv_wr_rows, tt::round_up(tt::div_up(cand_bytes, kv_page_bytes), 2u));
        writer_compiler_options.defines.emplace("PARTIAL_OUTPUT", "1");
    }
    // The writer reads its keys' rows into row_tbl, one uint32 per key.
    std::vector<DataflowBufferSpec> extra_dfbs;
    std::vector<DFBBinding> extra_writer_dfb_bindings;
    if (has_row_table) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = ROW_TABLE, .spec = tensor_args.row_table->tensor_spec()});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = ROW_TABLE, .accessor_name = "row_table"});
        writer_compiler_options.defines.emplace("ROW_TABLE", "1");
        extra_dfbs.push_back(DataflowBufferSpec{
            .unique_id = ROW_TBL_DFB,
            .entry_size = tt::round_up(
                std::max(max_blocks_per_core, 1u) * page_block_size * static_cast<uint32_t>(sizeof(uint32_t)), 16u),
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::UInt32,
        });
        extra_writer_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROW_TBL_DFB, .accessor_name = "row_tbl", .endpoint_type = DFBEndpointType::PRODUCER});
        extra_writer_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROW_TBL_DFB, .accessor_name = "row_tbl", .endpoint_type = DFBEndpointType::CONSUMER});
    }
    // The writer reads its keys' row masks into row_mask_l1, from the 64 B boundary at or below them.
    uint32_t row_mask_group = 1;
    if (has_row_mask) {
        row_mask_group = max_num_blocks * page_block_size / tensor_args.row_mask_table->logical_shape()[1];
        tensor_parameters.push_back(
            TensorParameter{.unique_id = ROW_MASK, .spec = tensor_args.row_mask_table->tensor_spec()});
        writer_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = ROW_MASK, .accessor_name = "row_mask"});
        writer_compiler_options.defines.emplace("ROW_MASK", "1");
        extra_dfbs.push_back(DataflowBufferSpec{
            .unique_id = ROW_MASK_DFB,
            .entry_size = tt::round_up(
                              tt::div_up(std::max(max_blocks_per_core, 1u) * page_block_size, row_mask_group) *
                                  static_cast<uint32_t>(sizeof(uint32_t)),
                              64u) +
                          64,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::UInt32,
        });
        extra_writer_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROW_MASK_DFB, .accessor_name = "row_mask_l1", .endpoint_type = DFBEndpointType::PRODUCER});
        extra_writer_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROW_MASK_DFB, .accessor_name = "row_mask_l1", .endpoint_type = DFBEndpointType::CONSUMER});
    }

    // ---- Kernels ----
    KernelSpec::CompilerOptions reader_compiler_options;
    if (has_page_table_row) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = PAGE_TABLE_ROW, .spec = tensor_args.page_table_row_tensor->tensor_spec()});
        if (!has_row_table) {
            reader_tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = PAGE_TABLE_ROW, .accessor_name = "page_table_row"});
            reader_compiler_options.defines.emplace("PAGE_TABLE_ROW", "1");
        }
        if (has_new_kv_row) {
            writer_tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = PAGE_TABLE_ROW, .accessor_name = "page_table_row"});
            writer_compiler_options.defines.emplace("PAGE_TABLE_ROW", "1");
        }
    }
    if (has_kv_page_table) {
        tensor_parameters.push_back(
            TensorParameter{.unique_id = KV_PAGE_TABLE, .spec = tensor_args.kv_page_table->tensor_spec()});
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = KV_PAGE_TABLE, .accessor_name = "kv_page_table"});
        writer_compiler_options.defines.emplace("KV_PAGE_TABLE", "1");
    }
    if (is_partial) {
        reader_compiler_options.defines.emplace("PARTIAL_OUTPUT", "1");
    }
    KernelSpec::CompilerOptions compute_compiler_options;
    if (row_split) {
        reader_compiler_options.defines.emplace("QUERY_ROW", "1");
        compute_compiler_options.defines.emplace("QUERY_ROW", "1");
        if (args.num_parts > 1) {
            reader_compiler_options.defines.emplace("QUERY_ROW_PARTS", "1");
        }
    }
    // A row split's per-row inputs hold Sq entries (index by the row) or one (this device's own).
    const uint32_t counts_volume = static_cast<uint32_t>(
        (has_num_keys ? tensor_args.num_keys_tensor->logical_shape() : tensor_args.cur_pos_tensor.logical_shape())
            .volume());
    const uint32_t counts_indexed = row_split && counts_volume == num_rows_in ? 1 : 0;
    const uint32_t page_row_indexed =
        row_split && has_page_table_row && tensor_args.page_table_row_tensor->logical_shape().volume() == num_rows_in
            ? 1
            : 0;
    if (has_valid_length) {
        reader_compiler_options.defines.emplace("HAS_VALID_LENGTH", "1");
    }
    if (has_num_keys) {
        reader_compiler_options.defines.emplace("HAS_NUM_KEYS", "1");
    }
    if (!tensor_args.key_cache.memory_config().nd_shard_spec().has_value()) {
        reader_compiler_options.defines.emplace("KEY_CACHE_INTERLEAVED", "1");
    }

    const KernelSpec reader{
        .unique_id = READER,
        .source = kReaderSource,
        .compiler_options = std::move(reader_compiler_options),
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = QUERY_RM_DFB,
                 .accessor_name = "query_rm",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{.dfb_spec_name = KEY_DFB, .accessor_name = "key", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = WEIGHTS_DFB, .accessor_name = "weights", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = INDICES_DFB, .accessor_name = "indices", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = KV_DFB, .accessor_name = "kv", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{.dfb_spec_name = KV_DFB, .accessor_name = "kv", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = BLOCKS_DFB, .accessor_name = "blocks", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{.dfb_spec_name = SEL_DFB, .accessor_name = "sel", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = HELPER_DFB, .accessor_name = "helper", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = CUR_POS_DFB, .accessor_name = "cur_pos", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = CTRL_DFB, .accessor_name = "ctrl", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args =
            {{"k", args.k},
             {"num_queries", num_queries},
             {"num_rows_in", num_rows_in},
             {"counts_indexed", counts_indexed},
             {"page_row_indexed", page_row_indexed},
             {"num_query_group_tiles", num_query_group_tiles},
             {"num_weight_tiles", num_weight_tiles},
             {"page_block_size", page_block_size},
             {"num_tiles_per_block_of_key", num_tiles_per_block_of_key},
             {"kv_stage_rows", kv_stage_rows},
             {"sel_rows_word", sel_rows_word},
             {"sel_max_rows", sel_max_rows},
             {"num_parts", args.num_parts}},
        .runtime_arg_schema = {.runtime_arg_names = {"core_index", "num_cores"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
        // NoC (x, y) of every core, in core_index order, for its share of the owner reads.
        .advanced_options = {.num_common_runtime_varargs = 2 * cores_in_grid},
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = kWriterSource,
        .compiler_options = std::move(writer_compiler_options),
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = KV_WR_DFB, .accessor_name = "kv_wr", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = KV_WR_DFB, .accessor_name = "kv_wr", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = BLOCKS_DFB, .accessor_name = "blocks", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SEL_DFB, .accessor_name = "sel", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = HELPER_DFB, .accessor_name = "helper", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = CUR_POS_DFB,
                    .accessor_name = "cur_pos",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SCORES_DFB, .accessor_name = "scores", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = HIST_DFB, .accessor_name = "hist", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = HIST_DFB, .accessor_name = "hist", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = HIST_GATHER_DFB,
                    .accessor_name = "hist_gather",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = HIST_GATHER_DFB,
                    .accessor_name = "hist_gather",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SELECT_DFB, .accessor_name = "select", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = SELECT_DFB, .accessor_name = "select", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = HIST_SCATTER_DFB,
                    .accessor_name = "hist_scatter",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = HIST_SCATTER_DFB,
                    .accessor_name = "hist_scatter",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = HIST_SUM_DFB,
                    .accessor_name = "hist_sum",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = HIST_SUM_DFB,
                    .accessor_name = "hist_sum",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = CAND_LIST_DFB,
                    .accessor_name = "cand_list",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = CAND_LIST_DFB,
                    .accessor_name = "cand_list",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = MARKS_DFB, .accessor_name = "marks", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = MARKS_DFB, .accessor_name = "marks", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .semaphore_bindings =
            {
                SemaphoreBinding{.semaphore_spec_name = SEM_HIST_ARRIVED, .accessor_name = "hist_arrived"},
                SemaphoreBinding{.semaphore_spec_name = SEM_SELECT_READY, .accessor_name = "select_ready"},
                SemaphoreBinding{.semaphore_spec_name = SEM_SLICE_ARRIVED, .accessor_name = "slice_arrived"},
                SemaphoreBinding{.semaphore_spec_name = SEM_ALLOC_DONE, .accessor_name = "alloc_done"},
            },
        .tensor_bindings = std::move(writer_tensor_bindings),
        .compile_time_args =
            {{"k", args.k},
             {"num_queries", num_queries},
             {"page_block_size", page_block_size},
             {"local_key_capacity", local_key_capacity},
             {"num_hist_bins", kTopkHistBins},
             {"hist_bins_per_slice", kHistBinsPerSlice},
             {"hist_num_owners", hist_num_owners},
             {"hist_slices_per_owner", hist_slices_per_owner},
             {"num_select_words", kTopkSelectWords},
             {"kv_stage_rows", kv_stage_rows},
             {"sel_rows_word", sel_rows_word},
             {"sel_max_rows", sel_max_rows},
             {"output_row_offset", args.output_row_offset},
             {"output_row_stride", args.output_row_stride},
             {"num_new_kv_rows", num_new_kv_rows},
             {"candidate_topk_blocks", args.candidate_topk_blocks},
             {"candidate_block_size", args.candidate_block_size},
             {"num_parts", args.num_parts},
             {"cand_page_words", cand_page_words},
             {"page_blocks", page_blocks},
             {"max_ties", max_ties},
             {"alloc_row_words", alloc_row_words},
             {"row_mask_group", row_mask_group}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"core_index", "num_cores"},
             .common_runtime_arg_names =
                 {"coord_x",
                  "coord_y",
                  "mcast_x_start",
                  "mcast_y_start",
                  "mcast_x_end",
                  "mcast_y_end",
                  "num_mcast_dests"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
        // NoC (x, y) of every core, in core_index order.
        .advanced_options = {.num_common_runtime_varargs = 2 * cores_in_grid},
    };
    writer.dfb_bindings.insert(
        writer.dfb_bindings.end(), extra_writer_dfb_bindings.begin(), extra_writer_dfb_bindings.end());

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), args.compute_kernel_config);
    (void)packer_l1_acc;
    (void)math_fidelity;

    const KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kComputeSource,
        .compiler_options = std::move(compute_compiler_options),
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = QUERY_RM_DFB,
                 .accessor_name = "query_rm",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = QUERY_TILED_DFB,
                 .accessor_name = "query_tiled",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = QUERY_TILED_DFB,
                 .accessor_name = "query_tiled",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = KEY_DFB, .accessor_name = "key", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = WEIGHTS_DFB, .accessor_name = "weights", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = INDICES_DFB, .accessor_name = "indices", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{.dfb_spec_name = CTRL_DFB, .accessor_name = "ctrl", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = SCORES_DFB, .accessor_name = "scores", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args =
            {{"k", args.k},
             {"num_queries", num_queries},
             {"num_rows_in", num_rows_in},
             {"num_heads", num_heads},
             {"d_tiles", d_tiles},
             {"num_weight_tiles", num_weight_tiles},
             {"chunks_per_block", chunks_per_block}},
        .hw_config =
            ComputeHardwareConfig{
                // The score matmul uses custom_mm, which only supports LoFi.
                .fpu_math_fidelity = MathFidelity::LoFi,
                .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                .enable_32_bit_dest = fp32_dest_acc_en,
                .double_buffer_dest = !dst_full_sync_en,
            },
    };

    ProgramSpec spec{
        .name = "fused_lightning_select_kv",
        .kernels = {reader, writer, compute},
        .dataflow_buffers =
            {query_rm_dfb,
             query_tiled_dfb,
             key_dfb,
             weights_dfb,
             indices_dfb,
             make_dfb(KV_DFB, tensor_args.kv_cache, kv_stage_rows),
             make_dfb(KV_WR_DFB, tensor_args.kv_cache, kv_wr_rows),
             blocks_dfb,
             sel_dfb,
             helper_dfb,
             cur_pos_dfb,
             ctrl_dfb,
             scores_dfb,
             hist_dfb,
             hist_gather_dfb,
             select_dfb,
             hist_scatter_dfb,
             hist_sum_dfb,
             cand_list_dfb,
             marks_dfb},
        .semaphores =
            {SemaphoreSpec{.unique_id = SEM_HIST_ARRIVED, .target_nodes = all_cores},
             SemaphoreSpec{.unique_id = SEM_SELECT_READY, .target_nodes = all_cores},
             SemaphoreSpec{.unique_id = SEM_SLICE_ARRIVED, .target_nodes = all_cores},
             SemaphoreSpec{.unique_id = SEM_ALLOC_DONE, .target_nodes = all_cores}},
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {WorkUnitSpec{
            .name = "fused_lightning_select_kv", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}},
    };
    spec.dataflow_buffers.insert(spec.dataflow_buffers.end(), extra_dfbs.begin(), extra_dfbs.end());

    const auto cores = corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true);
    const uint32_t num_cores = cores.size();
    // Core 0 (the first core row-wise) coordinates the top-k select and multicasts the result to the
    // rest of the grid's bounding box, which must be exactly the grid so num_mcast_dests is right.
    const CoreRange mcast_bbox = all_cores.bounding_box();
    TT_FATAL(
        mcast_bbox.size() == num_cores,
        "fused_lightning_select_kv needs a rectangular core grid for the top-k multicast, got {}",
        all_cores);
    const auto coord_physical = device->worker_core_from_logical_core(cores[0]);
    const auto mcast_start_physical = device->worker_core_from_logical_core(mcast_bbox.start_coord);
    const auto mcast_end_physical = device->worker_core_from_logical_core(mcast_bbox.end_coord);
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{
        .kernel = WRITER,
        .common_runtime_arg_values = {
            {"coord_x", static_cast<uint32_t>(coord_physical.x)},
            {"coord_y", static_cast<uint32_t>(coord_physical.y)},
            {"mcast_x_start", static_cast<uint32_t>(mcast_start_physical.x)},
            {"mcast_y_start", static_cast<uint32_t>(mcast_start_physical.y)},
            {"mcast_x_end", static_cast<uint32_t>(mcast_end_physical.x)},
            {"mcast_y_end", static_cast<uint32_t>(mcast_end_physical.y)},
            {"num_mcast_dests", num_cores - 1}}};
    for (const auto& core : cores) {
        const auto physical = device->worker_core_from_logical_core(core);
        writer_run_args.advanced_options.common_runtime_varargs.push_back(physical.x);
        writer_run_args.advanced_options.common_runtime_varargs.push_back(physical.y);
        reader_run_args.advanced_options.common_runtime_varargs.push_back(physical.x);
        reader_run_args.advanced_options.common_runtime_varargs.push_back(physical.y);
    }
    for (uint32_t i = 0; i < num_cores; ++i) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, cores[i], {{"core_index", i}, {"num_cores", num_cores}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, cores[i], {{"core_index", i}, {"num_cores", num_cores}});
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {QUERY, tensor_args.query.mesh_tensor()},
        {KEY_CACHE, tensor_args.key_cache.mesh_tensor()},
        {HEAD_WEIGHTS, tensor_args.head_weights.mesh_tensor()},
        {KV_CACHE, tensor_args.kv_cache.mesh_tensor()},
        {PAGE_TABLE, tensor_args.page_table_tensor.mesh_tensor()},
        {CUR_POS, tensor_args.cur_pos_tensor.mesh_tensor()},
        {OUTPUT, kv_output.mesh_tensor()},
        {SCORES, scores_output.mesh_tensor()},
    };
    if (has_valid_length) {
        run_args.tensor_args.emplace(VALID_LENGTH, std::cref(tensor_args.valid_length_tensor->mesh_tensor()));
    }
    if (has_new_kv_row) {
        run_args.tensor_args.emplace(NEW_KV_ROW, std::cref(tensor_args.new_kv_row->mesh_tensor()));
        run_args.tensor_args.emplace(NEW_KV_ROW_INDEX, std::cref(tensor_args.new_kv_row_index->mesh_tensor()));
    }
    if (has_num_keys) {
        run_args.tensor_args.emplace(NUM_KEYS, std::cref(tensor_args.num_keys_tensor->mesh_tensor()));
    }
    if (local_candidates) {
        run_args.tensor_args.emplace(CANDIDATE_BLOCKS, std::cref(output.at(2).mesh_tensor()));
        run_args.tensor_args.emplace(POOL_COUNT, std::cref(output.at(3).mesh_tensor()));
    }
    if (args.num_parts > 1) {
        run_args.tensor_args.emplace(PART_INDEX, std::cref(tensor_args.part_index_tensor->mesh_tensor()));
    }
    if (row_split) {
        run_args.tensor_args.emplace(QUERY_ROW, std::cref(tensor_args.query_row_tensor->mesh_tensor()));
    }
    if (has_row_table) {
        run_args.tensor_args.emplace(ROW_TABLE, std::cref(tensor_args.row_table->mesh_tensor()));
    }
    if (has_page_table_row) {
        run_args.tensor_args.emplace(PAGE_TABLE_ROW, std::cref(tensor_args.page_table_row_tensor->mesh_tensor()));
    }
    if (has_kv_page_table) {
        run_args.tensor_args.emplace(KV_PAGE_TABLE, std::cref(tensor_args.kv_page_table->mesh_tensor()));
    }
    if (has_row_mask) {
        run_args.tensor_args.emplace(ROW_MASK, std::cref(tensor_args.row_mask_table->mesh_tensor()));
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv
