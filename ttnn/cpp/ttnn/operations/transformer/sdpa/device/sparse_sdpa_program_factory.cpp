// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sparse_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/circular_buffer_constants.h>  // NUM_CIRCULAR_BUFFERS
#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>  // GetCommonRuntimeArgs (cache-hit in-place patch)
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>  // corerange_to_cores
#include <array>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <vector>
#include <string>

namespace ttnn::prim {

// Fixed CB id convention shared with the kernels.
// Flash/online-softmax keeps ping-pong (prev/cur) buffers for the running max, sum, and output.
enum SparseCB : uint32_t {
    cb_q_rm = 0,   // Q rows (row-major, reader -> compute tilize)
    cb_q_in,       // Q tiled [Sqt, DHt]
    cb_k_rm,       // K chunk rows (row-major)
    cb_k_in,       // K tiled [Skt,DHt], or scaled-cache latent [Skt,vDHt] in BFP8
    cb_neginf,     // all-(-inf) tile (writer-built once): bcast-added to fully-masked key tiles
    cb_mask_part,  // per-token partial-boundary mask tile (row 0: -inf for cols >= valid%32)
    cb_scale,      // reduce identity scaler (1 tile)
    cb_qk_im,      // scores [Sqt, Skt]
    cb_max_a,      // running max ping-pong [Sqt, 1]
    cb_max_b,
    cb_sum_a,  // running sum ping-pong [Sqt, 1]
    cb_sum_b,
    cb_out_a,  // running out ping-pong [Sqt, vDHt] (single-buffered for L1 accumulation)
    cb_out_b,
    cb_corr,            // exp(prev_max - cur_max) correction [Sqt, 1]
    cb_out_im,          // fixed pre-untilize copy of the final out [Sqt, vDHt]
    cb_out_rm,          // untilized row-major out (compute -> writer)
    cb_idx,             // reader-internal: one token's index row (uint32)
    cb_ctrl,            // reader -> compute: [active chunk count (=ceil(valid_keys/k_chunk)), valid_keys] per token
    cb_col_identity,    // ones-in-col0 (writer-built): finalizes the partial row-sum via matmul_reduce
    cb_recip_scratch,   // 1-tile reciprocal scratch for normalize_row_streaming
    cb_kreq,            // reader->writer K-gather handoff (dual-NoC split)
    cb_kack,            // writer->reader ack that its half of the chunk landed in cb_k_rm
    cb_k_rope_rm,       // scaled FP8 only: format-only BF16 view of one packed row slab
    cb_k_scale_bcast,   // scaled FP8 only: one FP32 per-row broadcast tile per scale block
    cb_k_latent_tile,   // scaled FP8 only: one TILE_HEIGHT-row BFP8 latent slab
    cb_k_rope_tile,     // scaled FP8 only: one K chunk's BF16 RoPE tiles
    cb_attention_sink,  // persistent first-column vector: one sink scalar per head
    cb_sink_scratch,    // writer scratch for gathering sink scalars
    cb_count
};

tt::tt_metal::ProgramDescriptor SparseSDPAOperation::SparseSDPAProgramFactory::create_descriptor(
    const SparseSDPAParams& attrs, const SparseSDPAInputs& t, Tensor& output) {
    tt::tt_metal::ProgramDescriptor desc;

    const bool use_attention_sink = t.attention_sink.has_value();
    const uint32_t H = t.q.logical_shape()[1];  // head count, from the tensor (any multiple of TILE_HEIGHT)
    const uint32_t S = t.q.logical_shape()[2];
    const uint32_t topk = t.indices.logical_shape()[3];
    const uint32_t k_dim = t.q.logical_shape()[3];  // head dim, from the tensor (e.g. 576)
    const uint32_t v_dim = attrs.v_dim;             // V width (op arg; e.g. 512)

    const uint32_t DHt = k_dim / tt::constants::TILE_WIDTH;
    const uint32_t vDHt = v_dim / tt::constants::TILE_WIDTH;
    const uint32_t k_chunk = attrs.k_chunk_size;
    const uint32_t Skt = k_chunk / tt::constants::TILE_WIDTH;  // tiles per chunk along keys
    const uint32_t Sqt = H / tt::constants::TILE_HEIGHT;       // query tile-rows (32 heads each)
    const uint32_t scale_packed = std::bit_cast<uint32_t>(attrs.scale);

    // Element sizes come from the tensors (no hardcoded byte counts); passed to the kernels as compile args.
    const uint32_t q_elem_bytes = t.q.element_size();
    const bool scaled_kv = attrs.has_scaled_kv();
    const uint32_t kv_elem_bytes = t.kv.element_size();
    const uint32_t idx_elem_bytes = t.indices.element_size();  // uint32 -> 4
    const uint32_t out_elem_bytes = output.element_size();
    const uint32_t q_row_bytes = k_dim * q_elem_bytes;
    const uint32_t k_row_bytes = k_dim * kv_elem_bytes;
    const uint32_t packed_page_bytes = scaled_kv ? t.kv.mesh_buffer().aligned_page_size() : 0;
    const uint32_t scale_blocks = ::sparse_sdpa::scale_block_count(v_dim);
    constexpr tt::DataFormat bf = tt::DataFormat::Float16_b;
    constexpr tt::DataFormat fp32 = tt::DataFormat::Float32;
    constexpr uint32_t tile_bytes = tt::tile_size(bf);  // 2048
    constexpr uint32_t fp32_tile_bytes = tt::tile_size(fp32);
    // cb_k_rm holds the row-major K in its native dtype (fp8 or bf16); compute tilizes it into cb_k_in.
    // For fp8 K, cb_k_in is bfp8_b (fp8->bfp8 is near-lossless): it halves cb_k_in's L1 footprint vs bf16
    // and both matmuls read it directly (the HW within-face transpose works on block-float). The compute
    // kernel restores the bf16 unpack srcA / pack formats after each per-chunk K tilize (see comments there).
    const tt::DataFormat native_kv_df = tt::tt_metal::datatype_to_dataformat_converter(t.kv.dtype());
    const bool kv_storage_is_fp8 = native_kv_df == tt::DataFormat::Fp8_e4m3;
    const bool plain_kv_is_fp8 = !scaled_kv && kv_storage_is_fp8;
    // When K arrives as fp8, tilize it into bfp8_b cb_k_in (fp8->bfp8 is near-lossless, PCC 0.99998) to
    // halve cb_k_in's L1 footprint and cheapen both matmuls. bf16 K keeps bf16 cb_k_in (no precision loss).
    const tt::DataFormat k_in_df = (scaled_kv || plain_kv_is_fp8) ? tt::DataFormat::Bfp8_b : bf;
    const uint32_t k_in_tile_bytes = tt::tile_size(k_in_df);
    const uint32_t k_in_width_tiles = scaled_kv ? vDHt : DHt;
    // Q is handled symmetrically: fp8 Q -> bfp8_b cb_q_in (halves cb_q_in L1, which scales with H), bf16
    // Q -> bf16 cb_q_in. Q is read row-major in its native dtype (cb_q_rm) and tilized into cb_q_in.
    const tt::DataFormat q_rm_df = tt::tt_metal::datatype_to_dataformat_converter(t.q.dtype());
    const bool q_is_fp8 = (q_rm_df == tt::DataFormat::Fp8_e4m3);
    const tt::DataFormat q_in_df = q_is_fp8 ? tt::DataFormat::Bfp8_b : bf;
    const uint32_t q_in_tile_bytes = tt::tile_size(q_in_df);
    // Output dtype matches q (compute_output_specs). The final untilize packs the bf16 accumulator
    // (cb_out_im) to this format in cb_out_rm — fp8_e4m3 is a regular float8, not block-float, so it
    // untilizes fine. cb_out_rm's tile-sized pages use the output format's tile size (fp8 -> 1024, bf16 -> 2048).
    const tt::DataFormat out_df = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    const uint32_t out_tile_bytes = tt::tile_size(out_df);

    auto* device = t.q.device();
    const auto& core_grid = attrs.worker_core_grid;
    const auto cores = corerange_to_cores(core_grid, std::nullopt, /*row_wise=*/true);
    const uint32_t num_cores = cores.size();
    const uint32_t base = S / num_cores;
    const uint32_t extra = S % num_cores;

    // ---- CBs (fixed ids = SparseCB enum; descriptor insertion order is irrelevant) ----
    const auto cb = [&](uint32_t id, uint32_t page_size, uint32_t num_pages, tt::DataFormat df) {
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = page_size * num_pages,
            .core_ranges = core_grid,
            .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(id), .data_format = df, .page_size = page_size}}},
        });
    };
    cb(cb_q_rm, q_row_bytes, H, q_rm_df);              // cb_q_rm : H row-sticks (native Q dtype: fp8 or bf16)
    cb(cb_q_in, q_in_tile_bytes, Sqt * DHt, q_in_df);  // cb_q_in : [Sqt,DHt] (bfp8 when Q is fp8)
    if (scaled_kv) {
        // One double-buffered allocation with an owning FP8 FIFO and a format-only BF16 RoPE alias. Both use
        // the physical packed-page stride. Only cb_k_rm advances FIFO state; compute derives the alias read
        // pointer from the owner before reading RoPE. This lets the reader gather slab N+1 while compute
        // reconstructs slab N without independent alias pointers drifting at the ring wrap.
        desc.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = packed_page_bytes * tt::constants::TILE_HEIGHT * ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH,
            .core_ranges = core_grid,
            .format_descriptors = {{
                tt::tt_metal::CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(cb_k_rm),
                    .data_format = native_kv_df,
                    .page_size = packed_page_bytes},
                tt::tt_metal::CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(cb_k_rope_rm),
                    .data_format = bf,
                    .page_size = packed_page_bytes},
            }},
        });
    } else {
        cb(cb_k_rm, k_row_bytes, k_chunk, native_kv_df);
    }
    cb(cb_k_in, k_in_tile_bytes, Skt * k_in_width_tiles, k_in_df);
    cb(cb_neginf, tile_bytes, 1, bf);
    cb(cb_mask_part, tile_bytes, 1, bf);
    cb(cb_scale, tile_bytes, 1, bf);
    cb(cb_qk_im, tile_bytes, Sqt * Skt, bf);
    cb(cb_max_a, tile_bytes, Sqt, bf);
    cb(cb_max_b, tile_bytes, Sqt, bf);
    cb(cb_sum_a, tile_bytes, Sqt, bf);
    cb(cb_sum_b, tile_bytes, Sqt, bf);
    cb(cb_out_a, tile_bytes, Sqt * vDHt, bf);
    cb(cb_out_b, tile_bytes, Sqt * vDHt, bf);
    cb(cb_corr, tile_bytes, Sqt, bf);
    cb(cb_out_im, tile_bytes, Sqt * vDHt, bf);
    cb(cb_out_rm, out_tile_bytes, Sqt * vDHt, out_df);
    cb(cb_idx, topk * idx_elem_bytes, 1, bf);
    cb(cb_ctrl, ::sparse_sdpa::control_message::PAGE_BYTES, ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, bf);
    cb(cb_col_identity, tile_bytes, 1, bf);
    cb(cb_recip_scratch, tile_bytes, 1, bf);
    cb(cb_kreq, ::sparse_sdpa::gather_request::PAGE_BYTES, ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, bf);
    cb(cb_kack, ::sparse_sdpa::ACK_PAGE_BYTES, ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, bf);
    if (scaled_kv) {
        cb(cb_k_scale_bcast, fp32_tile_bytes, scale_blocks * ::sparse_sdpa::CB_DOUBLE_BUFFER_DEPTH, fp32);
        cb(cb_k_latent_tile, k_in_tile_bytes, vDHt, tt::DataFormat::Bfp8_b);
        cb(cb_k_rope_tile, tile_bytes, Skt * (DHt - vDHt), bf);
    }

    if (use_attention_sink) {
        cb(cb_attention_sink, tile_bytes, Sqt, bf);
        cb(cb_sink_scratch, H * sizeof(uint16_t), 1, bf);
    }

    // ---- compile-time args ----
    // CB ids are passed to each kernel as compile-time args (the SparseCB enum is the single source).
    // Keep each block's order in sync with the kernel's reads. Layout: scalars, then CB ids, then the
    // element-size args, then the TensorAccessorArgs (which must chain last). The element sizes sit after
    // the CB ids so adding them leaves every CB-id index unchanged (only the accessor offset shifts).
    std::vector<uint32_t> reader_ct = {H, S, topk, k_chunk, k_dim};
    for (uint32_t id : {cb_q_rm, cb_k_rm, cb_mask_part, cb_idx, cb_ctrl}) {
        reader_ct.push_back(id);
    }
    reader_ct.push_back(q_elem_bytes);
    reader_ct.push_back(kv_elem_bytes);
    reader_ct.push_back(idx_elem_bytes);
    // The cache layout is compile-time so the remap is fully optimized out for natural-order KV.
    const auto block_cyclic_ct = [&attrs, &t]() {
        std::array<uint32_t, 5> args{0, 1, 1, 0, 0};
        if (!attrs.has_block_cyclic()) {
            return args;
        }
        const auto& bc = attrs.block_cyclic.value();
        const uint32_t seq_len_local = t.kv.logical_shape()[2] / bc.sp;
        args = {
            1,
            bc.chunk_local,
            bc.sp,
            seq_len_local - bc.chunk_local,
            bc.chunk_local * (bc.sp - 1),
        };
        return args;
    }();
    reader_ct.insert(reader_ct.end(), block_cyclic_ct.begin(), block_cyclic_ct.end());
    reader_ct.insert(
        reader_ct.end(),
        {static_cast<uint32_t>(scaled_kv), v_dim, cb_k_scale_bcast, packed_page_bytes, cb_kreq, cb_kack});
    TT_FATAL(
        reader_ct.size() == ::sparse_sdpa::reader_ct_arg::END,
        "sparse_sdpa reader compile-time argument layout is out of sync");
    // kv (the K cache) uses a RUNTIME tensor shape: its T dimension (the cache length) is passed as common
    // runtime args, NOT compile-time args, so changing T reuses the same program (no recompile). q/indices
    // stay compile-time — their dims define the program. The accessor's runtime metadata is the same on
    // every core, so it rides on the kernel's common (not per-core) runtime args.
    std::vector<uint32_t> reader_crt;
    tt::tt_metal::TensorAccessorArgs(t.q.buffer()).append_to(reader_ct, reader_crt);
    tt::tt_metal::TensorAccessorArgs(t.kv.buffer(), tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(reader_ct, reader_crt);
    tt::tt_metal::TensorAccessorArgs(t.indices.buffer()).append_to(reader_ct, reader_crt);
    // The writer is the lighter dataflow kernel, so it builds the three persistent compute-input tiles.
    std::vector<uint32_t> writer_ct = {H, S, vDHt, cb_out_rm, cb_scale, cb_col_identity, cb_neginf, out_elem_bytes};
    writer_ct.insert(writer_ct.end(), block_cyclic_ct.begin(), block_cyclic_ct.end());
    writer_ct.insert(
        writer_ct.end(),
        {static_cast<uint32_t>(scaled_kv), k_dim, kv_elem_bytes, cb_idx, cb_kreq, cb_kack, packed_page_bytes});
    writer_ct.insert(writer_ct.end(), {static_cast<uint32_t>(use_attention_sink), cb_attention_sink, cb_sink_scratch});
    TT_FATAL(
        writer_ct.size() == ::sparse_sdpa::writer_ct_arg::END,
        "sparse_sdpa writer compile-time argument layout is out of sync");
    std::vector<uint32_t> writer_crt;
    tt::tt_metal::TensorAccessorArgs(output.buffer()).append_to(writer_ct, writer_crt);
    tt::tt_metal::TensorAccessorArgs(t.kv.buffer(), tensor_accessor::ArgConfig::RuntimeTensorShape)
        .append_to(writer_ct, writer_crt);
    tt::tt_metal::TensorAccessorArgs(use_attention_sink ? t.attention_sink->buffer() : nullptr)
        .append_to(writer_ct, writer_crt);

    std::vector<uint32_t> compute_ct = {H,
                                        DHt,
                                        vDHt,
                                        Skt,
                                        scale_packed,
                                        cb_q_rm,
                                        cb_q_in,
                                        cb_k_rm,
                                        cb_k_in,
                                        cb_neginf,
                                        cb_mask_part,
                                        cb_scale,
                                        cb_qk_im,
                                        cb_max_a,
                                        cb_max_b,
                                        cb_sum_a,
                                        cb_sum_b,
                                        cb_out_a,
                                        cb_out_b,
                                        cb_corr,
                                        cb_out_im,
                                        cb_out_rm,
                                        cb_ctrl,
                                        cb_col_identity,
                                        cb_recip_scratch};
    compute_ct.insert(
        compute_ct.end(),
        {static_cast<uint32_t>(scaled_kv), cb_k_rope_rm, cb_k_scale_bcast, cb_k_latent_tile, cb_k_rope_tile});

    // ---- kernels ----
    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/";
    tt::tt_metal::KernelDescriptor reader_desc;
    reader_desc.kernel_source = kdir + "dataflow/sparse_sdpa_reader.cpp";
    reader_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = core_grid;
    reader_desc.compile_time_args = reader_ct;
    reader_desc.config = tt::tt_metal::ReaderConfigDescriptor{};
    if (const char* wr = std::getenv("DSV41_SDPA_WINDOW_RUN"); wr != nullptr && wr[0] == '1') {
        reader_desc.defines.emplace_back(
            "SDPA_WINDOW_RUN",
            "1");  // cores-for-prefill: strided-run read of the window chunk (see dataflow/sparse_sdpa_gather.hpp)
    }

    tt::tt_metal::KernelDescriptor writer_desc;
    writer_desc.kernel_source = kdir + "dataflow/sparse_sdpa_writer.cpp";
    writer_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = core_grid;
    writer_desc.compile_time_args = writer_ct;
    writer_desc.config = tt::tt_metal::WriterConfigDescriptor{};
    if (const char* wr = std::getenv("DSV41_SDPA_WINDOW_RUN"); wr != nullptr && wr[0] == '1') {
        writer_desc.defines.emplace_back("SDPA_WINDOW_RUN", "1");
    }

    // Order matches get_compute_kernel_config_args: (fidelity, approx_mode, fp32_dest_acc, packer_l1_acc,
    // dst_full_sync). packer_l1_acc has no ComputeConfigDescriptor field for this op (no L1 packer accum), so
    // it is unused here.
    auto [math_fidelity, math_approx, fp32_acc, packer_l1_acc, dst_full_sync] =
        get_compute_kernel_config_args(device->arch(), attrs.compute_kernel_config);
    (void)packer_l1_acc;

    // Query sub-blocking: the DST-bound primitives (matmuls, reduce, sub_exp, salad) hold `qsb` query
    // tile-rows live in DEST, so qsb must be <= dst_size (8 without fp32 acc, 4 with, half-sync). Process
    // Sqt rows in q_groups = Sqt/qsb passes. Pick the largest divisor of Sqt that fits so groups are
    // equal-height (salad's sbh is a compile-time template param). qsb==Sqt (one group) for small H.
    const uint32_t dst_size = fp32_acc ? 4u : 8u;
    uint32_t qsb = 1;
    for (uint32_t d = std::min(Sqt, dst_size); d >= 1; --d) {
        if (Sqt % d == 0) {
            qsb = d;
            break;
        }
    }
    compute_ct.push_back(static_cast<uint32_t>(math_approx));
    compute_ct.push_back(qsb);
    compute_ct.push_back(packed_page_bytes);
    compute_ct.insert(compute_ct.end(), {static_cast<uint32_t>(use_attention_sink), cb_attention_sink});
    TT_FATAL(
        compute_ct.size() == ::sparse_sdpa::compute_ct_arg::END,
        "sparse_sdpa compute compile-time argument layout is out of sync");

    tt::tt_metal::KernelDescriptor compute_desc;
    compute_desc.kernel_source = kdir + "compute/sparse_sdpa_compute.cpp";
    compute_desc.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = core_grid;
    compute_desc.compile_time_args = compute_ct;
    // fp8 inputs must unpack into a 32-bit dest (fp8 -> fp32 in DEST, then packed to bfp8 cb_*_in).
    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    if (kv_storage_is_fp8) {
        unpack_to_dest_mode[cb_k_rm] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }
    if (q_is_fp8) {
        unpack_to_dest_mode[cb_q_rm] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }
    compute_desc.config = tt::tt_metal::ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_acc,
        .dst_full_sync_en = dst_full_sync,
        .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
        .math_approx_mode = math_approx};
    auto* q_buf = t.q.buffer();
    auto* kv_buf = t.kv.buffer();
    auto* idx_buf = t.indices.buffer();
    auto* out_buf = output.buffer();
    // Indexed KV cache: the gather page ids are offset by cache_batch_idx * T to select the cache's batch
    // slot. The cache-hit override re-derives this from the current attrs/tensor T on every dispatch.
    // 0 when not indexed (single [1,1,T,K_DIM]).
    const uint32_t kv_T = t.kv.logical_shape()[2];
    const uint32_t kv_batch_page_offset = attrs.cache_batch_idx.value_or(0) * kv_T;
    reader_desc.emplace_common_runtime_args({q_buf, kv_buf, idx_buf, kv_batch_page_offset});
    writer_desc.emplace_common_runtime_args(
        {out_buf, kv_buf, kv_batch_page_offset, use_attention_sink ? t.attention_sink->buffer() : nullptr});
    TT_FATAL(
        reader_desc.common_runtime_args.size() == ::sparse_sdpa::reader_common_arg::END &&
            writer_desc.common_runtime_args.size() == ::sparse_sdpa::writer_common_arg::END,
        "sparse_sdpa common runtime argument layout is out of sync");
    reader_desc.common_runtime_args.insert(reader_desc.common_runtime_args.end(), reader_crt.begin(), reader_crt.end());
    writer_desc.common_runtime_args.insert(writer_desc.common_runtime_args.end(), writer_crt.begin(), writer_crt.end());

    // cores-for-prefill: DSV41_SDPA_BALANCE=1 (default OFF). The per-chunk time of a core depends strongly on its
    // position (single-chip profile of the 12x10 grid at 512 rows: 14.5 us per 128-key chunk in the last logical row,
    // 29 us in the first), so the uniform split (the first 32 cores get 5 rows, the others 4) leaves the op waiting for
    // the slowest cores (746 us, the fast cores idle after 290 us). Rows are handed out one at a time to the core that
    // would finish its next row first, using the measured table below.
    std::vector<uint32_t> counts(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        counts[i] = base + (i < extra ? 1u : 0u);
    }
    {
        const char* bal_env = std::getenv("DSV41_SDPA_BALANCE");
        // the table is for the full 12 x 10 worker grid from (0, 0), row-wise (core i = {i % 12, i / 12})
        const auto bb = core_grid.bounding_box();
        const bool full_12x10 = num_cores == 120 && bb.start_coord.x == 0 && bb.start_coord.y == 0 &&
                                bb.end_coord.x == 11 && bb.end_coord.y == 9;
        if (bal_env != nullptr && bal_env[0] == '1' && full_12x10) {
            static constexpr float kChunkUs[10][12] = {
                {41.9f, 41.1f, 41.9f, 42.0f, 42.2f, 42.3f, 42.6f, 42.0f, 42.2f, 42.6f, 42.8f, 42.1f},
                {42.0f, 42.4f, 42.1f, 42.3f, 42.6f, 42.3f, 42.8f, 41.9f, 42.3f, 42.1f, 42.4f, 42.4f},
                {40.0f, 33.6f, 33.6f, 40.5f, 40.3f, 40.4f, 33.7f, 33.7f, 40.5f, 40.7f, 40.5f, 40.8f},
                {36.2f, 35.9f, 30.4f, 36.0f, 30.6f, 35.9f, 36.5f, 36.1f, 36.2f, 36.3f, 36.0f, 36.5f},
                {27.9f, 28.5f, 27.8f, 28.7f, 28.1f, 28.3f, 28.0f, 28.1f, 28.3f, 28.6f, 32.0f, 31.0f},
                {25.0f, 25.2f, 24.2f, 25.3f, 25.4f, 25.4f, 25.5f, 25.7f, 25.7f, 25.9f, 26.0f, 26.0f},
                {18.9f, 19.6f, 19.5f, 19.6f, 20.3f, 20.0f, 19.8f, 19.5f, 19.5f, 20.0f, 21.0f, 20.1f},
                {17.4f, 17.5f, 17.5f, 17.9f, 17.9f, 18.3f, 18.6f, 18.3f, 19.3f, 19.2f, 18.9f, 18.3f},
                {16.3f, 16.3f, 16.4f, 16.7f, 16.9f, 17.1f, 17.2f, 16.9f, 17.4f, 18.4f, 18.2f, 18.2f},
                {15.7f, 15.7f, 15.8f, 15.9f, 16.4f, 16.5f, 17.1f, 16.2f, 16.6f, 16.7f, 17.0f, 17.1f},
            };
            // DSV41_SDPA_BALANCE_MAP="t0,t1,..." (120 per-chunk times, logical row-major) replaces the table
            // (profile-guided iteration without a rebuild)
            std::vector<float> tab(120);
            for (uint32_t i = 0; i < 120; ++i) {
                tab[i] = kChunkUs[i / 12][i % 12];
            }
            if (const char* m = std::getenv("DSV41_SDPA_BALANCE_MAP")) {
                char* p = const_cast<char*>(m);
                for (uint32_t i = 0; i < 120; ++i) {
                    tab[i] = std::strtof(p, &p);
                    if (*p == ',') {
                        ++p;
                    }
                }
            }
            std::fill(counts.begin(), counts.end(), 0u);
            for (uint32_t r = 0; r < S; ++r) {
                uint32_t best = 0;
                float best_t = 1e30f;
                for (uint32_t i = 0; i < num_cores; ++i) {
                    const float t = (counts[i] + 1) * tab[i];
                    if (t < best_t) {
                        best_t = t;
                        best = i;
                    }
                }
                ++counts[best];
            }
        }
    }
    uint32_t next_tok = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];  // row-wise over the grid: core i = {i % grid.x, i / grid.x} on the full grid
        uint32_t tok_start = next_tok;
        uint32_t tok_count = counts[i];
        next_tok += tok_count;
        reader_desc.emplace_runtime_args(core, {tok_start, tok_count});
        writer_desc.emplace_runtime_args(core, {tok_start, tok_count});
        compute_desc.emplace_runtime_args(core, {tok_start, tok_count});
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));
    return desc;
}

void SparseSDPAOperation::SparseSDPAProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const SparseSDPAParams& operation_attributes,
    const SparseSDPAInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Token assignments are fixed by the hashed q shape. Refresh only the uniform dispatch values;
    // tensor-accessor metadata follows these slots and remains unchanged under the cache key.
    const auto& t = tensor_args;
    const uint32_t offset = operation_attributes.cache_batch_idx.value_or(0) * t.kv.logical_shape()[2];
    const uint32_t kv = t.kv.mesh_buffer().address();
    auto& reader_args = tt::tt_metal::GetCommonRuntimeArgs(program, 0);
    auto& writer_args = tt::tt_metal::GetCommonRuntimeArgs(program, 1);
    reader_args[::sparse_sdpa::reader_common_arg::Q_ADDRESS] = t.q.mesh_buffer().address();
    reader_args[::sparse_sdpa::reader_common_arg::KV_ADDRESS] = kv;
    reader_args[::sparse_sdpa::reader_common_arg::INDICES_ADDRESS] = t.indices.mesh_buffer().address();
    reader_args[::sparse_sdpa::reader_common_arg::KV_BATCH_PAGE_OFFSET] = offset;
    writer_args[::sparse_sdpa::writer_common_arg::OUTPUT_ADDRESS] = tensor_return_value.mesh_buffer().address();
    writer_args[::sparse_sdpa::writer_common_arg::KV_ADDRESS] = kv;
    writer_args[::sparse_sdpa::writer_common_arg::KV_BATCH_PAGE_OFFSET] = offset;
    writer_args[::sparse_sdpa::writer_common_arg::ATTENTION_SINK_ADDRESS] =
        t.attention_sink.has_value() ? t.attention_sink->mesh_buffer().address() : 0u;
}

}  // namespace ttnn::prim
