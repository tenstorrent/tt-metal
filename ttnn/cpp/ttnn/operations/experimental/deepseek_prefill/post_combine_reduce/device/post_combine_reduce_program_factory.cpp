// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "post_combine_reduce_program_factory.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

namespace {

uint32_t get_num_pages(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().num_pages(); }
uint32_t get_aligned_page_size(const ttnn::Tensor& tensor) {
    return (uint32_t)tensor.mesh_buffer().aligned_page_size();
}

}  // namespace

tt::tt_metal::ProgramDescriptor PostCombineReduceProgramFactory::create_descriptor(
    const PostCombineReduceParams& operation_attributes,
    const PostCombineReduceInputs& tensor_args,
    ttnn::Tensor& tensor_return_value) {
    tt::tt_metal::ProgramDescriptor desc;
    const auto grid = tensor_args.combine_output.device()->compute_with_storage_grid_size();
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler> no_signaler;
    append_post_combine_reduce_program(
        desc,
        operation_attributes,
        tensor_args,
        tensor_return_value,
        tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {grid.x - 1, grid.y - 1})),
        /*num_row_batches=*/1,
        no_signaler);
    return desc;
}

void append_post_combine_reduce_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const PostCombineReduceParams& operation_attributes,
    const PostCombineReduceInputs& tensor_args,
    const ttnn::Tensor& output,
    const tt::tt_metal::CoreRangeSet& available_cores,
    uint32_t num_row_batches,
    std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler>& row_batch_signaler) {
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

    constexpr bool row_major = true;
    const auto available = tt::tt_metal::corerange_to_cores(available_cores, std::nullopt, row_major);
    const uint32_t num_cores_total = available.size();
    TT_FATAL(num_cores_total > 0, "post_combine_reduce has no cores to run on");

    const uint32_t total_chunks = num_tokens / TOKENS_PER_CHUNK;
    TT_FATAL(
        num_row_batches > 0 && total_chunks % num_row_batches == 0,
        "{} 32-token chunks do not split into {} row batches",
        total_chunks,
        num_row_batches);
    const uint32_t batch_chunks = total_chunks / num_row_batches;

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
            if (emb_dim_cb_tiles % s == 0 && batch_chunks * s <= std::min(kMaxSlicedCores, num_cores_total)) {
                emb_slices = s;
                break;
            }
        }
    }
    const uint32_t slice_cb_tiles = emb_dim_cb_tiles / emb_slices;
    const uint32_t slice_bytes = emb_slices == 1 ? emb_dim_bytes : slice_cb_tiles * TILE_SIZE * BF16_BYTES;
    const uint32_t slice_out_tiles = emb_slices == 1 ? emb_dim_out_tiles : slice_cb_tiles * TILE_SIZE / TILE_WIDTH;

    // Cores per slice; each slice's cores split the chunks as before.
    const uint32_t cores_per_slice = std::min(batch_chunks, num_cores_total / emb_slices);
    const uint32_t num_cores = cores_per_slice * emb_slices;
    const uint32_t base_chunks_per_core = batch_chunks / cores_per_slice;
    const uint32_t extra_chunks = batch_chunks % cores_per_slice;

    const std::vector<CoreCoord> cores(available.begin(), available.begin() + num_cores);
    const auto core_range_set =
        tt::tt_metal::select_from_corerangeset(available_cores, 0, num_cores - 1, row_major).merge_ranges();

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(combine_output.dtype());
    tt::DataFormat weight_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(weights.dtype());
    tt::DataFormat output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());

    uint32_t tile_size = tt::tile_size(input_cb_data_format);
    // Per-token weights ([..., num_experts]): one page holds a token's num_experts weights; the writer reads a
    // 32-token chunk of pages at once into c_4 instead of one DRAM read per (token, expert).
    const bool weights_per_token = weights.padded_shape().rank() + 1 == combine_shape.rank();
    const uint32_t weights_aligned_page_size = get_aligned_page_size(weights);

    // c_0: the reader fetches all of a token's expert rows under one NoC barrier and double-buffers
    // tokens, so reads overlap compute instead of paying a round trip per row. Only when two tokens'
    // rows fit in C0_BATCH_BUDGET_BYTES; wider rows (DeepSeek/Kimi 7168 x 8 experts) keep streaming one
    // expert at a time to hold the L1 footprint. Row-indexed combine also streams: the reader zeroes
    // its single c_0 slot once so slots it skips stay finite.
    constexpr uint32_t C0_BATCH_BUDGET_BYTES = 64 * 1024;
    const uint32_t token_rows_bytes = num_experts * slice_cb_tiles * tile_size;
    const bool batch_experts = !row_indexed && 2 * token_rows_bytes <= C0_BATCH_BUDGET_BYTES;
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
    uint32_t dispatch_table_aligned_page_size = 0;
    uint32_t indices_aligned_page_size = 0;
    uint32_t indices_pages_per_core = 0;

    if (use_dispatch_table_skip) {
        const auto& indices = *indices_opt;
        const auto& expert_dispatch_table = *dispatch_table_opt;

        tt::DataFormat indices_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(indices.dtype());
        tt::DataFormat dispatch_table_cb_data_format =
            tt::tt_metal::datatype_to_dataformat_converter(expert_dispatch_table.dtype());

        // c_2: Dispatch table scratch — loaded once by reader, read by compute.
        dispatch_table_num_pages = get_num_pages(expert_dispatch_table);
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
    auto* output_buffer = output.buffer();
    auto* indices_buffer = use_dispatch_table_skip ? indices_opt->buffer() : nullptr;
    auto* dispatch_table_buffer = use_dispatch_table_skip ? dispatch_table_opt->buffer() : nullptr;

    // Reader compile-time args: see the reader kernel.
    const uint32_t batch_tokens = batch_chunks * TOKENS_PER_CHUNK;
    std::vector<uint32_t> reader_compile_time_args = {
        num_experts,
        slice_cb_tiles,
        slice_bytes,
        experts_per_batch,
        num_row_batches,
        batch_tokens,
    };
    tt::tt_metal::TensorAccessorArgs(combine_buffer).append_to(reader_compile_time_args);
    // Row-indexed combine: flag, skip row, index page size, then the index accessor (combine's as a placeholder).
    auto* row_index_buffer = row_indexed ? row_index_opt->buffer() : combine_buffer;
    reader_compile_time_args.push_back(static_cast<uint32_t>(row_indexed ? 1 : 0));
    reader_compile_time_args.push_back(operation_attributes.skip_row);
    reader_compile_time_args.push_back(row_index_aligned_page_size);
    reader_compile_time_args.push_back(row_indexed ? static_cast<uint32_t>(combine_output.padded_shape()[0]) : 0);
    tt::tt_metal::TensorAccessorArgs(row_index_buffer).append_to(reader_compile_time_args);
    // Dispatch-table skip: flag, table pages, two accessors.
    reader_compile_time_args.push_back(static_cast<uint32_t>(use_dispatch_table_skip ? 1 : 0));
    reader_compile_time_args.push_back(dispatch_table_num_pages);
    tt::tt_metal::TensorAccessorArgs(use_dispatch_table_skip ? dispatch_table_buffer : combine_buffer)
        .append_to(reader_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(use_dispatch_table_skip ? indices_buffer : combine_buffer)
        .append_to(reader_compile_time_args);

    // Compute compile-time args. The skip-mode toggle is appended last so the
    // DeepSeek-only arg (dispatch_table page count) retains a stable position
    // across both modes (it is zero in the GPT-OSS path).
    std::vector<uint32_t> compute_compile_time_args = {
        num_experts,
        slice_cb_tiles,
        dispatch_table_num_pages,
        static_cast<uint32_t>(use_dispatch_table_skip ? 1 : 0),
    };

    std::vector<uint32_t> writer_compile_time_args = {
        num_experts,
        slice_cb_tiles,
        emb_dim_out_tiles,
    };
    tt::tt_metal::TensorAccessorArgs(weight_buffer).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(output_buffer).append_to(writer_compile_time_args);
    writer_compile_time_args.push_back(static_cast<uint32_t>(weights_per_token ? 1 : 0));
    writer_compile_time_args.push_back(weights_aligned_page_size);
    writer_compile_time_args.push_back(weights_per_batch);
    // Output tiles of one slice per 32-token block; emb_dim_out_tiles above stays the output's row stride.
    writer_compile_time_args.push_back(slice_out_tiles);
    writer_compile_time_args.push_back(num_row_batches);
    writer_compile_time_args.push_back(batch_tokens);
    writer_compile_time_args.push_back(static_cast<uint32_t>(row_batch_signaler.has_value() ? 1 : 0));

    // Build kernel descriptors and push them onto desc.kernels.  Stable indices
    // (0=reader, 1=compute, 2=writer) below let emplace_runtime_args identify
    // each kernel.
    tt::tt_metal::KernelDescriptor reader_kernel_desc;
    reader_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels/"
        "deepseek_moe_post_combine_reduce_reader.cpp";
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
        "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/post_combine_reduce/device/kernels/"
        "deepseek_moe_post_combine_reduce_writer.cpp";
    writer_kernel_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel_desc.core_ranges = core_range_set;
    writer_kernel_desc.compile_time_args = std::move(writer_compile_time_args);
    writer_kernel_desc.config = tt::tt_metal::WriterConfigDescriptor{};

    if (row_batch_signaler.has_value()) {
        row_batch_signaler->init_fused_op(desc, device, core_range_set.bounding_box(), cores);
    }

    // Each emb slice gets cores_per_slice cores, which distribute the chunks of 32 tokens: within a slice the
    // first `extra_chunks` cores get (base_chunks_per_core + 1) chunks, the remaining base_chunks_per_core.
    // Each core repeats its chunks per batch.
    uint32_t token_start = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores[i];
        const uint32_t slice = i / cores_per_slice;
        const uint32_t i_in_slice = i % cores_per_slice;
        if (i_in_slice == 0) {
            token_start = 0;
        }
        const uint32_t chunks_this_core = base_chunks_per_core + (i_in_slice < extra_chunks ? 1 : 0);

        // Reader RT args: [combine_buffer*, token_start, chunks_this_core, slice_offset_bytes(, row_index_buffer*)
        // (, dispatch_table_buffer*, indices_buffer*)].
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
        if (use_dispatch_table_skip) {
            reader_rt_args.push_back(dispatch_table_buffer);
            reader_rt_args.push_back(indices_buffer);
        }
        reader_kernel_desc.emplace_runtime_args(core, reader_rt_args);

        // Compute RT args (no Buffer*).
        tt::tt_metal::KernelDescriptor::RTArgList compute_rt_args;
        compute_rt_args.push_back(token_start);
        compute_rt_args.push_back(chunks_this_core * num_row_batches);
        compute_kernel_desc.emplace_runtime_args(core, compute_rt_args);

        // Writer runtime args: weight_addr, output_addr, token_start, chunks_this_core.  All buffer
        //   addresses are pushed as Buffer* so the framework records bindings for the fast path.
        tt::tt_metal::KernelDescriptor::RTArgList writer_rt_args;
        writer_rt_args.push_back(weight_buffer);
        writer_rt_args.push_back(output_buffer);
        writer_rt_args.push_back(token_start);
        writer_rt_args.push_back(chunks_this_core);
        writer_rt_args.push_back(slice * slice_out_tiles);
        if (row_batch_signaler.has_value()) {
            std::vector<uint32_t> signaler_rt_args;
            row_batch_signaler->push_matmul_fused_op_rt_args(signaler_rt_args, core.y, core.x);
            writer_rt_args.append(signaler_rt_args);
        }
        writer_kernel_desc.emplace_runtime_args(core, writer_rt_args);

        token_start += chunks_this_core * TOKENS_PER_CHUNK;
    }

    desc.kernels.push_back(std::move(reader_kernel_desc));
    desc.kernels.push_back(std::move(compute_kernel_desc));
    desc.kernels.push_back(std::move(writer_kernel_desc));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
