// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "post_combine_reduce_program_factory.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include <cstdlib>
#include <set>
#include <string>

#include <tt-metalium/mesh/sub_device.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_ring_program_factory.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

namespace {

// fuse_rs: what the combine needs to feed the fused reduce-scatter (see PostCombineReduceRsProgram).
struct FusePlan {
    std::vector<CoreCoord> cores;          // combine cores (none of them used by the reduce-scatter)
    std::vector<uint32_t> part_tokens;     // token start of each part (row slice), in production order
    uint32_t part_len_tokens = 0;          // tokens per part
    std::vector<uint32_t> part_sems;       // per part: the semaphore the reduce-scatter readers wait on for it
    std::vector<CoreCoord> receivers_noc;  // reduce-scatter reader cores (NoC coordinates)
};

constexpr const char* kFcKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels/";

uint32_t get_num_pages(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().num_pages(); }
uint32_t get_page_size(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().page_size(); }
uint32_t get_aligned_page_size(const ttnn::Tensor& tensor) {
    return (uint32_t)tensor.mesh_buffer().aligned_page_size();
}

}  // namespace

namespace {

// The stock combine program, added to desc; with plan (fuse_rs) on plan->cores, part by part. Returns the core count.
uint32_t build_combine(
    tt::tt_metal::ProgramDescriptor& desc,
    const PostCombineReduceParams& operation_attributes,
    const PostCombineReduceInputs& tensor_args,
    const ttnn::Tensor& tensor_return_value,
    const FusePlan* plan) {
    const auto& combine_output = tensor_args.combine_output;
    const auto& weights = tensor_args.weights;
    const auto& indices_opt = tensor_args.indices;
    const auto& dispatch_table_opt = tensor_args.expert_dispatch_table;
    // both-or-neither enforced in validate(); here we just pick the skip mode
    const bool use_dispatch_table_skip = indices_opt.has_value();
    auto* device = combine_output.device();

    const ttnn::Shape combine_shape = logical_combine_shape(tensor_args);
    const auto& row_index_opt = tensor_args.combine_row_index;
    const bool row_indexed = row_index_opt.has_value();

    const uint32_t expert_dim = operation_attributes.expert_dim;

    const uint32_t emb_dim = combine_shape[-1];
    const uint32_t num_experts = combine_shape[expert_dim];

    uint32_t num_tokens = 1;
    for (uint32_t i = 0; i < expert_dim; ++i) {
        num_tokens *= combine_shape[i];
    }

    constexpr uint32_t TILE_SIZE = 1024;  // 32 x 32 bfloat16 tile (element count)
    constexpr uint32_t TILE_WIDTH = 32;
    constexpr uint32_t BF16_BYTES = 2;

    // Number of tile-sized CB pages needed to hold one emb_dim row.
    // ceil(emb_dim / 1024) supports non-1024-aligned dims (e.g. GPT-OSS 2880).
    const uint32_t emb_dim_cb_tiles = (emb_dim + TILE_SIZE - 1) / TILE_SIZE;
    // Number of real 32x32 output tiles per 32-token block.
    const uint32_t emb_dim_out_tiles = emb_dim / TILE_WIDTH;
    // Raw byte count for NoC reads in the reader (handles non-aligned emb_dim).
    const uint32_t emb_dim_bytes = emb_dim * BF16_BYTES;

    TT_FATAL(
        emb_dim % TILE_WIDTH == 0,
        "Embedding dimension {} must be divisible by tile width ({}); remainder is {}",
        emb_dim,
        TILE_WIDTH,
        emb_dim % TILE_WIDTH);
    TT_FATAL(
        emb_dim_cb_tiles <= 8,
        "Embedding dimension tiles {} must fit in 8 DST registers for batching",
        emb_dim_cb_tiles);

    constexpr uint32_t TOKENS_PER_CHUNK = 32;
    TT_FATAL(num_tokens > 0, "post_combine_reduce: num_tokens must be > 0, got {}", num_tokens);
    TT_FATAL(
        num_tokens % TOKENS_PER_CHUNK == 0,
        "Number of tokens {} must be divisible by {} for hardware tilization",
        num_tokens,
        TOKENS_PER_CHUNK);

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;
    uint32_t num_cores_total = num_cores_x * num_cores_y;

    const uint32_t total_chunks = num_tokens / TOKENS_PER_CHUNK;

    // Split each token row's emb_dim into emb_slices column slices of whole CB pages, each reduced by its own
    // cores. One core per 32-token chunk leaves most of the grid idle at small token counts (8 cores at 256
    // tokens), and the op becomes latency-bound per core. Two limits, both measured on GLM-5.3 (emb 6144 = 6
    // pages, 8 experts, Blackhole, us at 640 / 512 / 256 tokens per chip):
    //   1 slice 256 / 241 / 221, 2 slices 235 / 207 / 177, 3 slices 242 / 193 / 99, 6 slices 317 / 254 / 145.
    //   - a slice keeps at least kMinSlicePages pages (4 KB row reads): 2 KB slices lose at every size, as each
    //     row's DRAM page is then read by six cores at once;
    //   - at most kMaxSlicedCores cores: past that the extra readers stop paying for themselves (3 slices on 60
    //     cores lose to 2 on 40 at 640 tokens).
    // The largest slice count within both limits is used. emb_dim of an odd page count (7168 = 7 pages:
    // DeepSeek, Kimi) and non-1024-aligned emb_dim (GPT-OSS) keep one slice, i.e. the unsliced program.
    constexpr uint32_t kMinSlicePages = 2;
    constexpr uint32_t kMaxSlicedCores = 48;
    uint32_t emb_slices = 1;
    if (emb_dim % TILE_SIZE == 0) {
        for (uint32_t s = emb_dim_cb_tiles / kMinSlicePages; s > 1; --s) {
            if (emb_dim_cb_tiles % s == 0 && total_chunks * s <= std::min(kMaxSlicedCores, num_cores_total)) {
                emb_slices = s;
                break;
            }
        }
    }
    const uint32_t slice_cb_tiles = emb_dim_cb_tiles / emb_slices;
    const uint32_t slice_bytes = emb_slices == 1 ? emb_dim_bytes : slice_cb_tiles * TILE_SIZE * BF16_BYTES;
    const uint32_t slice_out_tiles = emb_slices == 1 ? emb_dim_out_tiles : slice_cb_tiles * TILE_SIZE / TILE_WIDTH;

    // Cores per slice; each slice's cores split the chunks as before.
    if (plan != nullptr) {
        TT_FATAL(emb_slices == 1, "fuse_rs: emb_dim slicing is not supported");
        TT_FATAL(
            row_indexed && use_dispatch_table_skip, "fuse_rs: needs combine_row_index and the dispatch-table skip");
        TT_FATAL(!plan->cores.empty(), "fuse_rs: no combine cores left beside the reduce-scatter");
    }
    const uint32_t cores_per_slice = plan != nullptr ? static_cast<uint32_t>(plan->cores.size())
                                                     : std::min(total_chunks, num_cores_total / emb_slices);
    const uint32_t num_cores = cores_per_slice * emb_slices;
    const uint32_t base_chunks_per_core = total_chunks / cores_per_slice;
    const uint32_t extra_chunks = total_chunks % cores_per_slice;

    constexpr bool row_major = true;

    auto core_range_set = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size, row_major);
    if (plan != nullptr) {
        std::vector<CoreRange> ranges;
        for (const auto& c : plan->cores) {
            ranges.emplace_back(c);
        }
        core_range_set = CoreRangeSet(ranges).merge_ranges();
    }

    auto cores =
        plan != nullptr ? plan->cores : tt::tt_metal::grid_to_cores(num_cores, num_cores_x, num_cores_y, row_major);

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(combine_output.dtype());
    tt::DataFormat weight_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(weights.dtype());
    tt::DataFormat output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(tensor_return_value.dtype());

    uint32_t tile_size = tt::tile_size(input_cb_data_format);
    // Per-token weights ([..., num_experts]): one page holds a token's num_experts weights; the writer reads a
    // 32-token chunk of pages at once into c_4 instead of one DRAM read per (token, expert).
    const bool weights_per_token = weights.padded_shape().rank() + 1 == combine_shape.rank();
    const uint32_t weights_aligned_page_size = get_aligned_page_size(weights);

    // c_0: the reader fetches all of a token's expert rows under one NoC barrier and double-buffers
    // tokens, so reads overlap compute instead of paying a round trip per row. Only when two tokens'
    // rows fit in C0_BATCH_BUDGET_BYTES; wider rows (DeepSeek/Kimi 7168 x 8 experts) keep streaming one
    // expert at a time to hold the L1 footprint. Row-indexed combine batches the same way: the reader
    // zeroes all of c_0 once, so a slot it skips holds zeros or an earlier real row (finite) either way
    // (GPT-OSS 2880 x 4 experts: 48 KB, two tokens deep).
    constexpr uint32_t C0_BATCH_BUDGET_BYTES = 64 * 1024;
    const uint32_t token_rows_bytes = num_experts * slice_cb_tiles * tile_size;
    const bool batch_experts = 2 * token_rows_bytes <= C0_BATCH_BUDGET_BYTES;
    const uint32_t experts_per_batch = batch_experts ? num_experts : 1;
    uint32_t combine_cb_size = batch_experts ? 2 * token_rows_bytes : slice_cb_tiles * tile_size;
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = combine_cb_size,
        .core_ranges = core_range_set,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_0),
            .data_format = input_cb_data_format,
            .page_size = tile_size,
        }}},
    });

    // c_1: the same rule for the weights, one tile per expert. The writer reads all of a token's
    // weights under one barrier, two tokens deep, only when that fits in C1_BATCH_BUDGET_BYTES (up to
    // 8 bf16 experts per token, every model today); a wider top-k streams one weight at a time in a
    // single tile, as before, so L1 does not grow with the expert count.
    constexpr uint32_t C1_BATCH_BUDGET_BYTES = 32 * 1024;
    const uint32_t token_weights_bytes = num_experts * tile_size;
    const bool batch_weights = 2 * token_weights_bytes <= C1_BATCH_BUDGET_BYTES;
    const uint32_t weights_per_batch = batch_weights ? num_experts : 1;
    uint32_t weight_cb_size = batch_weights ? 2 * token_weights_bytes : tile_size;
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = weight_cb_size,
        .core_ranges = core_range_set,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_1),
            .data_format = weight_cb_data_format,
            .page_size = tile_size,
        }}},
    });

    // c_2 / c_3 CBs (dispatch table, indices) are only allocated when the
    // DeepSeek skip path is in use; the GPT-OSS path does not touch them.
    uint32_t dispatch_table_num_pages = 0;
    uint32_t dispatch_table_page_size_val = 0;
    uint32_t dispatch_table_aligned_page_size = 0;
    uint32_t indices_page_size_val = 0;
    uint32_t indices_aligned_page_size = 0;
    uint32_t indices_pages_per_core = 0;

    if (use_dispatch_table_skip) {
        const auto& indices = *indices_opt;
        const auto& expert_dispatch_table = *dispatch_table_opt;

        tt::DataFormat indices_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(indices.dtype());
        tt::DataFormat dispatch_table_cb_data_format =
            tt::tt_metal::datatype_to_dataformat_converter(expert_dispatch_table.dtype());

        // c_2: Dispatch table scratch — loaded once by writer, read by compute.
        dispatch_table_num_pages = get_num_pages(expert_dispatch_table);
        dispatch_table_page_size_val = get_page_size(expert_dispatch_table);
        dispatch_table_aligned_page_size = get_aligned_page_size(expert_dispatch_table);
        uint32_t dispatch_table_cb_size = dispatch_table_num_pages * dispatch_table_aligned_page_size;
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = dispatch_table_cb_size,
            .core_ranges = core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_2),
                .data_format = dispatch_table_cb_data_format,
                .page_size = dispatch_table_aligned_page_size,
            }}},
        });

        // c_3: Indices scratch — loaded one chunk at a time (reused per chunk).
        indices_page_size_val = get_page_size(indices);
        indices_aligned_page_size = get_aligned_page_size(indices);
        indices_pages_per_core = TOKENS_PER_CHUNK;
        uint32_t indices_cb_size = indices_pages_per_core * indices_aligned_page_size;
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = indices_cb_size,
            .core_ranges = core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_3),
                .data_format = indices_cb_data_format,
                .page_size = indices_aligned_page_size,
            }}},
        });
    }

    if (weights_per_token) {
        // c_4: one 32-token chunk of per-token weight pages (writer-only scratch).
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = TOKENS_PER_CHUNK * weights_aligned_page_size,
            .core_ranges = core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_4),
                .data_format = weight_cb_data_format,
                .page_size = TOKENS_PER_CHUNK * weights_aligned_page_size,
            }}},
        });
    }

    uint32_t row_index_aligned_page_size = 0;
    if (row_indexed) {
        // c_5: one 32-token chunk of combine_row_index pages (reader-only scratch).
        row_index_aligned_page_size = get_aligned_page_size(*row_index_opt);
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = TOKENS_PER_CHUNK * row_index_aligned_page_size,
            .core_ranges = core_range_set,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_5),
                .data_format = tt::DataFormat::UInt32,
                .page_size = TOKENS_PER_CHUNK * row_index_aligned_page_size,
            }}},
        });
    }

    // c_16: Output — one chunk at a time (compute produces TOKENS_PER_CHUNK tiles per iteration)
    uint32_t output_cb_size = TOKENS_PER_CHUNK * slice_cb_tiles * tile_size;
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = output_cb_size,
        .core_ranges = core_range_set,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_16),
            .data_format = output_cb_data_format,
            .page_size = tile_size,
        }}},
    });

    // c_17: Row-major scratch for tilize — one chunk at a time
    uint32_t rowmajor_cb_size = TOKENS_PER_CHUNK * slice_cb_tiles * tile_size;
    desc.cbs.push_back(tt::tt_metal::CBDescriptor{
        .total_size = rowmajor_cb_size,
        .core_ranges = core_range_set,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_17),
            .data_format = output_cb_data_format,
            .page_size = tile_size,
        }}},
    });

    auto* combine_buffer = combine_output.buffer();
    auto* weight_buffer = weights.buffer();
    auto* output_buffer = tensor_return_value.buffer();
    auto* indices_buffer = use_dispatch_table_skip ? indices_opt->buffer() : nullptr;
    auto* dispatch_table_buffer = use_dispatch_table_skip ? dispatch_table_opt->buffer() : nullptr;

    // Reader compile-time args: num_experts, emb_dim_cb_tiles, emb_dim_bytes, experts_per_batch, combine accessor.
    // Reader does not need to know about expert-skip; that logic lives in compute + writer.
    std::vector<uint32_t> reader_compile_time_args = {
        num_experts,
        slice_cb_tiles,
        slice_bytes,
        experts_per_batch,
    };
    tt::tt_metal::TensorAccessorArgs(combine_buffer).append_to(reader_compile_time_args);
    // Row-indexed combine: flag, skip row, index page size, table rows, c_0 pages, then the index accessor
    // (combine's as a placeholder).
    auto* row_index_buffer = row_indexed ? row_index_opt->buffer() : combine_buffer;
    reader_compile_time_args.push_back(static_cast<uint32_t>(row_indexed ? 1 : 0));
    reader_compile_time_args.push_back(operation_attributes.skip_row);
    reader_compile_time_args.push_back(row_index_aligned_page_size);
    reader_compile_time_args.push_back(row_indexed ? static_cast<uint32_t>(combine_output.padded_shape()[0]) : 0);
    // c_0's page count, which the reader zeroes up front: with one expert batching keeps two slots although
    // experts_per_batch is 1, so the depth cannot be inferred from experts_per_batch.
    reader_compile_time_args.push_back(row_indexed ? combine_cb_size / tile_size : 0);
    tt::tt_metal::TensorAccessorArgs(row_index_buffer).append_to(reader_compile_time_args);

    // Compute compile-time args. The skip-mode toggle is appended last so the
    // DeepSeek-only arg (dispatch_table page count) retains a stable position
    // across both modes (it is zero in the GPT-OSS path).
    std::vector<uint32_t> compute_compile_time_args = {
        num_experts,
        slice_cb_tiles,
        dispatch_table_num_pages,
        static_cast<uint32_t>(use_dispatch_table_skip ? 1 : 0),
    };

    // Writer compile-time args use a fixed layout across both paths. In the
    // GPT-OSS path the dispatch_table / indices metadata slots carry zeros and
    // the dispatch_table_accessor_args / indices_accessor_args slots reuse the
    // weight tensor's TensorAccessorArgs as an always-valid placeholder; the
    // kernel guards every use of them with `if constexpr (use_dispatch_table_skip)`.
    std::vector<uint32_t> writer_compile_time_args = {
        num_experts,
        slice_cb_tiles,
        emb_dim_out_tiles,
        dispatch_table_num_pages,
        dispatch_table_page_size_val,
        dispatch_table_aligned_page_size,
        indices_page_size_val,
        indices_aligned_page_size,
    };
    tt::tt_metal::TensorAccessorArgs(weight_buffer).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(output_buffer).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(use_dispatch_table_skip ? dispatch_table_buffer : weight_buffer)
        .append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(use_dispatch_table_skip ? indices_buffer : weight_buffer)
        .append_to(writer_compile_time_args);
    writer_compile_time_args.push_back(static_cast<uint32_t>(use_dispatch_table_skip ? 1 : 0));
    writer_compile_time_args.push_back(static_cast<uint32_t>(weights_per_token ? 1 : 0));
    writer_compile_time_args.push_back(weights_aligned_page_size);
    writer_compile_time_args.push_back(weights_per_batch);
    // Output tiles of one slice per 32-token block; emb_dim_out_tiles above stays the output's row stride.
    writer_compile_time_args.push_back(slice_out_tiles);

    // Build kernel descriptors and push them onto desc.kernels.  Stable indices
    // (0=reader, 1=compute, 2=writer) below let emplace_runtime_args identify
    // each kernel.
    tt::tt_metal::KernelDescriptor reader_kernel_desc;
    reader_kernel_desc.kernel_source =
        plan != nullptr
            ? std::string(kFcKernelDir) + "fc_combine_reader.cpp"
            : std::string(
                  "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels/"
                  "deepseek_moe_post_combine_reduce_reader.cpp");
    reader_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel_desc.core_ranges = core_range_set;
    reader_kernel_desc.compile_time_args = std::move(reader_compile_time_args);
    reader_kernel_desc.config = tt::tt_metal::ReaderConfigDescriptor{};

    tt::tt_metal::KernelDescriptor compute_kernel_desc;
    compute_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels/"
        "deepseek_moe_post_combine_reduce_compute.cpp";
    compute_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel_desc.core_ranges = core_range_set;
    compute_kernel_desc.compile_time_args = std::move(compute_compile_time_args);
    compute_kernel_desc.config = tt::tt_metal::ComputeConfigDescriptor{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .fp32_dest_acc_en = false,
        .dst_full_sync_en = false,
    };

    tt::tt_metal::KernelDescriptor writer_kernel_desc;
    writer_kernel_desc.kernel_source =
        plan != nullptr
            ? std::string(kFcKernelDir) + "fc_combine_writer.cpp"
            : std::string(
                  "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels/"
                  "deepseek_moe_post_combine_reduce_writer.cpp");
    writer_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel_desc.core_ranges = core_range_set;
    writer_kernel_desc.compile_time_args = std::move(writer_compile_time_args);
    writer_kernel_desc.config = tt::tt_metal::WriterConfigDescriptor{};

    // Each emb slice gets cores_per_slice cores, which distribute the chunks of 32 tokens: within a slice the
    // first `extra_chunks` cores get (base_chunks_per_core + 1) chunks, the remaining base_chunks_per_core.
    uint32_t token_start = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores[i];
        const uint32_t slice = i / cores_per_slice;
        const uint32_t i_in_slice = i % cores_per_slice;
        if (i_in_slice == 0) {
            token_start = 0;
        }
        uint32_t chunks_this_core = base_chunks_per_core + (i_in_slice < extra_chunks ? 1 : 0);
        // fuse_rs: part p's chunks are dealt round-robin over all cores, continuing the deal across parts (chunk j of
        // part p is global chunk g = p * part_chunks + j, on core g % n), so every core works through the parts in
        // order and the deal stays balanced when a part has fewer chunks than there are cores.
        std::vector<uint32_t> part_args;
        if (plan != nullptr) {
            const uint32_t n = num_cores;
            const uint32_t part_chunks = plan->part_len_tokens / TOKENS_PER_CHUNK;
            part_args.push_back(static_cast<uint32_t>(plan->part_tokens.size()));
            part_args.push_back(n * TOKENS_PER_CHUNK);
            chunks_this_core = 0;
            for (uint32_t p = 0; p < plan->part_tokens.size(); ++p) {
                const uint32_t j0 = (i + n - (p * part_chunks) % n) % n;
                const uint32_t cnt = j0 < part_chunks ? (part_chunks - j0 + n - 1) / n : 0;
                part_args.push_back(plan->part_tokens[p] + j0 * TOKENS_PER_CHUNK);
                part_args.push_back(cnt);
                chunks_this_core += cnt;
            }
        }

        // Reader RT args: [combine_buffer*, token_start, chunks_this_core, slice_offset_bytes(, row_index_buffer*)].
        // Push the buffer pointer first so the framework records a BufferBinding
        // for the cache-hit fast path.
        tt::tt_metal::KernelDescriptor::RTArgList reader_rt_args;
        reader_rt_args.push_back(combine_buffer);
        reader_rt_args.push_back(token_start);
        reader_rt_args.push_back(chunks_this_core);
        reader_rt_args.push_back(slice * slice_bytes);
        if (row_indexed) {
            reader_rt_args.push_back(row_index_buffer);
        }
        for (uint32_t v : part_args) {
            reader_rt_args.push_back(v);
        }
        reader_kernel_desc.emplace_runtime_args(core, reader_rt_args);

        // Compute RT args (no Buffer*).
        tt::tt_metal::KernelDescriptor::RTArgList compute_rt_args;
        compute_rt_args.push_back(token_start);
        compute_rt_args.push_back(chunks_this_core);
        compute_kernel_desc.emplace_runtime_args(core, compute_rt_args);

        // Writer runtime args: weight_addr, output_addr,
        //   (deepseek only: dispatch_table_addr, indices_addr),
        //   token_start, chunks_this_core.  All buffer addresses are pushed as
        //   Buffer* so the framework records bindings for the fast path.
        tt::tt_metal::KernelDescriptor::RTArgList writer_rt_args;
        writer_rt_args.push_back(weight_buffer);
        writer_rt_args.push_back(output_buffer);
        if (use_dispatch_table_skip) {
            writer_rt_args.push_back(dispatch_table_buffer);
            writer_rt_args.push_back(indices_buffer);
        }
        writer_rt_args.push_back(token_start);
        writer_rt_args.push_back(chunks_this_core);
        writer_rt_args.push_back(slice * slice_out_tiles);
        if (plan != nullptr) {
            for (uint32_t v : part_args) {
                writer_rt_args.push_back(v);
            }
            for (uint32_t sem : plan->part_sems) {
                writer_rt_args.push_back(sem);
            }
            writer_rt_args.push_back(static_cast<uint32_t>(plan->receivers_noc.size()));
            for (const auto& r : plan->receivers_noc) {
                writer_rt_args.push_back(static_cast<uint32_t>(r.x));
                writer_rt_args.push_back(static_cast<uint32_t>(r.y));
            }
        }
        writer_kernel_desc.emplace_runtime_args(core, writer_rt_args);

        token_start += chunks_this_core * TOKENS_PER_CHUNK;
    }

    desc.kernels.push_back(std::move(reader_kernel_desc));
    desc.kernels.push_back(std::move(compute_kernel_desc));
    desc.kernels.push_back(std::move(writer_kernel_desc));

    return num_cores;
}

}  // namespace

tt::tt_metal::ProgramDescriptor PostCombineReduceProgramFactory::create_descriptor(
    const PostCombineReduceParams& operation_attributes,
    const PostCombineReduceInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value) {
    tt::tt_metal::ProgramDescriptor desc;
    build_combine(desc, operation_attributes, tensor_args, tensor_return_value.at(0), nullptr);
    return desc;
}

tt::tt_metal::WorkloadDescriptor PostCombineReduceRsProgram::create_workload_descriptor(
    const PostCombineReduceParams& operation_attributes,
    const PostCombineReduceInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload_descriptor;
    const ttnn::Tensor& rs_input = tensor_return_value.at(0);  // the combine output
    const ttnn::Tensor& rs_interm = tensor_return_value.at(1);
    ttnn::Tensor& rs_output = tensor_return_value.at(2);
    const std::optional<uint32_t> cluster_axis = operation_attributes.rs_cluster_axis;
    const auto topology = ttnn::ccl::Topology::Ring;

    auto* mesh_device = rs_input.device();
    auto sd_id = mesh_device->get_sub_device_ids().at(0);
    auto subdevice_core_range_set = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);
    // As ttnn::reduce_scatter (ReduceScatterProgram): 3 op semaphores and 1 barrier semaphore, workload-scoped.
    for (int i = 0; i < 4; ++i) {
        workload_descriptor.semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(
            mesh_device, subdevice_core_range_set, 0, tt::tt_metal::BufferType::L1));
    }
    const std::vector<tt::tt_metal::GlobalSemaphore> op_semaphores(
        workload_descriptor.semaphores.begin(), workload_descriptor.semaphores.begin() + 3);
    const auto& barrier_semaphore = workload_descriptor.semaphores.back();
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevice_ids = {sd_id};
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevice_ids);

    const uint32_t ring_size = ::ttnn::ccl::get_topological_dimension(rs_input, cluster_axis);
    TT_FATAL(ring_size == 4, "fuse_rs: the slice order is written for a ring of 4, got {}", ring_size);
    const uint32_t S = rs_input.padded_shape()[-2];
    const auto resolved_cfg = ::ttnn::ccl::resolve_fp32_acc_compute_kernel_config(std::nullopt, rs_input.dtype());
    const std::optional<uint32_t> cps = operation_attributes.rs_chunks_per_sync
                                            ? std::optional<uint32_t>(operation_attributes.rs_chunks_per_sync)
                                            : std::nullopt;
    const auto grid = mesh_device->compute_with_storage_grid_size();

    for (const auto& coord : tensor_coords.coords()) {
        tt::tt_metal::ProgramDescriptor desc{};
        const auto fwd =
            ::ttnn::ccl::get_physical_neighbor_from_physical_coord(rs_input, coord, 1, topology, cluster_axis);
        const auto bwd =
            ::ttnn::ccl::get_physical_neighbor_from_physical_coord(rs_input, coord, -1, topology, cluster_axis);
        TT_FATAL(fwd.has_value() && bwd.has_value(), "fuse_rs: ring neighbours missing");
        const uint32_t my = ::ttnn::ccl::get_linearized_index_from_physical_coord(rs_input, coord, cluster_axis);

        std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> signaler =
            ttnn::experimental::ccl::ReduceScatterFusedOpSignaler();
        signaler->init_fused_op();
        const auto rs = ttnn::experimental::prim::build_ring_reduce_scatter_minimal_async_program_descriptor(
            desc,
            rs_input,
            rs_interm,
            /*penult_intermediate_tensor=*/std::nullopt,
            coord,
            fwd,
            bwd,
            rs_output,
            /*dim=*/2,
            operation_attributes.rs_num_links,
            ring_size,
            my,
            topology,
            op_semaphores,
            barrier_semaphore,
            /*using_persistent_buffers=*/false,
            /*sub_device_id=*/std::nullopt,
            signaler,
            cps,
            std::nullopt,
            std::nullopt,
            subdevice_core_range_set.bounding_box().start_coord,
            resolved_cfg);

        // Every core the reduce-scatter program uses (workers, fabric mux): the combine takes the others.
        std::set<CoreCoord> used;
        for (const auto& k : desc.kernels) {
            for (const auto& r : k.core_ranges.ranges()) {
                for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                    for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                        used.insert(CoreCoord(x, y));
                    }
                }
            }
        }
        for (const auto& cb : desc.cbs) {
            for (const auto& r : cb.core_ranges.ranges()) {
                for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                    for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                        used.insert(CoreCoord(x, y));
                    }
                }
            }
        }
        FusePlan plan;
        for (uint32_t y = 0; y < grid.y; ++y) {
            for (uint32_t x = 0; x < grid.x; ++x) {
                if (!used.contains(CoreCoord(x, y))) {
                    plan.cores.emplace_back(x, y);
                }
            }
        }
        // Production order = the order the ring reads its local slices: my+2 (step 0, both directions), my+1
        // (direction 1, step 1), my+3 (direction 0, step 1), my (last step). The ring reader's FC_SLICE_WAIT rank map
        // matches.
        plan.part_len_tokens = S / ring_size;
        for (uint32_t d : {2u, 1u, 3u, 0u}) {
            plan.part_tokens.push_back(((my + d) % ring_size) * plan.part_len_tokens);
        }
        // One semaphore per part: part p's reaches n_combine exactly when every combine core finished part p (a single
        // counter summed over parts does not say that: fast cores' later parts count toward an earlier part's total).
        // Part 0 uses the fused-op receiver semaphore; parts 1-3 get program semaphores on the same (reader) cores.
        TT_FATAL(rs.reader_kernel_index < desc.kernels.size(), "fuse_rs: bad reader kernel index");
        const CoreRangeSet rs_reader_cores = desc.kernels[rs.reader_kernel_index].core_ranges;
        plan.part_sems.push_back(signaler->fused_op_receiver_signal_semaphores.at(0));
        for (int p = 1; p < 4; ++p) {
            plan.part_sems.push_back(ttnn::experimental::ccl::add_semaphore_descriptor(desc, rs_reader_cores));
        }
        plan.receivers_noc = signaler->fused_op_receiver_cores_noc;

        const uint32_t n_combine = build_combine(desc, operation_attributes, tensor_args, rs_input, &plan);

        // The ring reader (ring_reduce_scatter_minimal_async_reader.cpp under FC_SLICE_WAIT) waits per slice for
        // n_combine signals (one per combine core per finished slice).
        auto& reader = desc.kernels[rs.reader_kernel_index];
        reader.defines.emplace_back("FC_SLICE_WAIT", std::to_string(n_combine));
        for (int p = 1; p < 4; ++p) {
            reader.defines.emplace_back("FC_SEM_P" + std::to_string(p), std::to_string(plan.part_sems[p]));
        }
        if (const char* wa = std::getenv("URX_FUSE_RS_WAITALL"); wa != nullptr && wa[0] == '1') {
            reader.defines.emplace_back("FC_SLICE_WAIT_ALL", "1");  // debug: every step waits for the whole combine
        }

        workload_descriptor.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(desc)});
    }
    return workload_descriptor;
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
