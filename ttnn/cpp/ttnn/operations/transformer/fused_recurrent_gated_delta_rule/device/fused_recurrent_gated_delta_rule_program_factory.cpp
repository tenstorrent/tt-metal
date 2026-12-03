// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Program factory for fused_recurrent_gated_delta_rule.
// Parallelism: the call's units are balanced over its cores, a unit being one V-slice of one (b, hv) head (kernels/
// fused_recurrent_gdn_units.hpp). A core runs its units one after the other; for each it walks the T token axis
// sequentially, holding the unit's slice of the recurrent state S [K, V / NV] on-core. All math is in the compute
// kernel (the two-pass recurrence of kernels/compute/fused_recurrent_gdn_math.hpp), derived from flash-linear-attention
// `naive_recurrent_gated_delta_rule`.
//
// The circular-buffer plan (ids, tile dims, which CBs unpack straight into fp32 DEST) is the shared
// header kernels/fused_recurrent_gdn_cb.hpp; the reader builds the tiny 16x32 / 32x16 token tiles
// from the layer's own tensors (face-row gathers, GQA, bf16 widened), the writer writes the 2 KB o tiles into 4 KB
// output pages. Every runtime argument is common to the cores; a kernel takes its unit from its coordinates.

#include "fused_recurrent_gated_delta_rule_program_factory.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <vector>

#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>

#include "kernels/fused_recurrent_gdn_cb.hpp"
#include "kernels/fused_recurrent_gdn_units.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

using namespace tt::tt_metal;
using namespace tt::constants;

namespace ttnn::prim {

namespace cb = gdn_decode_cb;

tt::tt_metal::ProgramDescriptor FusedRecurrentGatedDeltaRuleProgramFactory::create_descriptor(
    const FusedRecurrentGatedDeltaRuleParams& attrs,
    const FusedRecurrentGatedDeltaRuleInputs& in,
    std::vector<Tensor>& outputs) {
    const uint32_t BH = attrs.BH;
    const uint32_t T = attrs.T;
    const uint32_t Kt = attrs.key_dim / TILE_WIDTH;
    const uint32_t Vt = attrs.val_dim / TILE_WIDTH;
    const uint32_t per_token = attrs.output_per_token_state ? 1u : 0u;
    const bool ring = in.initial_state_block_idx.has_value();
    const uint32_t use_blk_idx = ring ? 1u : 0u;
    Buffer* blk_buf = ring ? in.initial_state_block_idx->buffer() : nullptr;
    // The [BH] index vector is one ROW_MAJOR page; the aligned page size keeps the DRAM read aligned.
    const uint32_t blk_page_bytes = ring ? blk_buf->aligned_page_size() : 0u;

    // The geometry: N units balanced over C cores; a unit holds Vs of the head's Vt V tile columns.
    const uint32_t NV = attrs.num_slices;
    const uint32_t Vs = Vt / NV;
    const uint32_t kvs = Kt * Vs;  // the state tiles of one unit
    const uint32_t N = BH * NV;
    const uint32_t C = attrs.num_cores;
    // The shared q and k of the first token (kernels/fused_recurrent_gdn_cb.hpp).
    const bool share_qk = gdn_decode_units::shares_first_qk(N, C, NV);
    const uint32_t has_state = in.initial_state.has_value() ? 1u : 0u;  // else the reader builds a zero state
    const uint32_t in_bf16 = in.q.dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    const uint32_t g_bf16 = in.g.dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    const uint32_t b_bf16 = in.beta.dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    const bool any_bf16 = in_bf16 || g_bf16 || b_bf16;

    auto* device = in.q.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t grid_y = grid.y;
    TT_FATAL(
        C >= 1 && C <= N && C <= grid.x * grid_y,
        "fused_recurrent_gated_delta_rule: {} units on {} cores does not fit the {}-core grid",
        N,
        C,
        grid.x * grid_y);

    std::set<CoreRange> core_set;
    for (uint32_t c = 0; c < C; c++) {
        // Core c is at (c / grid_y, c % grid_y): the kernels recover c = x * grid_y + y from their coordinates and
        // their units from the shared map.
        const CoreCoord core{c / grid_y, c % grid_y};
        core_set.insert(CoreRange{core, core});
    }
    CoreRangeSet cores{core_set};

    ProgramDescriptor desc;
    const tt::DataFormat fmt = tt::DataFormat::Float32;
    // One fp32 tile CB: `n_tiles * nbuf` tiles of the dims the shared plan assigns to the id. The tile dims are
    // declared on the CB so matmul_tiles / pack_tile / get_tile_size read them from there.
    auto fmt_desc = [&](uint32_t idx) {
        const auto dims = cb::tile_dims[idx];
        return CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(idx),
            .data_format = fmt,
            .page_size = cb::tile_bytes(dims),
            .tile = TileDescriptor{dims[0], dims[1], /*transpose=*/false}};
    };
    auto add_cb = [&](uint32_t idx, uint32_t n_tiles, uint32_t nbuf = 1) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = n_tiles * nbuf * cb::tile_bytes(cb::tile_dims[idx]),
            .core_ranges = cores,
            .format_descriptors = {{fmt_desc(idx)}}});
    };
    // A state CB: one allocation under its two ids, `utd` (UnpackToDestFp32, all the flow control, read by copy_tile)
    // and `mm` (the read-pass matmul's format view, never pushed or popped). A ring CB holds exactly one state, so the
    // pointers of both ids address the same tiles every token. S holds state_S_nbuf states, and the compute syncs its
    // view before the read pass; see fused_recurrent_gdn_cb.hpp.
    auto add_state_cb = [&](cb::StateCb s, uint32_t n_tiles, uint32_t nbuf = 1) {
        TT_FATAL(n_tiles == kvs, "a state CB holds whole unit states ({} tiles each), got {}", kvs, n_tiles);
        desc.cbs.push_back(CBDescriptor{
            .total_size = n_tiles * nbuf * cb::tile_bytes(cb::tile_dims[s.utd]),
            .core_ranges = cores,
            .format_descriptors = {{fmt_desc(s.utd), fmt_desc(s.mm)}}});
    };

    // qk16 under a second id, the utd view the constants pass copies the rows through exactly (the norm's squares);
    // the compute syncs the view's read pointer to qk16's each token, since qk16 is double-buffered.
    auto add_cb_view = [&](uint32_t idx, uint32_t idx_view, uint32_t n_tiles, uint32_t nbuf) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = n_tiles * nbuf * cb::tile_bytes(cb::tile_dims[idx]),
            .core_ranges = cores,
            .format_descriptors = {{fmt_desc(idx), fmt_desc(idx_view)}}});
    };

    // reader -> compute (the per-token tiles hold token_cb_nbuf tokens so the reader runs a token ahead)
    add_cb_view(cb::qk16, cb::qk16_utd, Kt, cb::token_cb_nbuf);
    add_cb(cb::kT16, Kt, cb::token_cb_nbuf);
    add_cb(cb::qcol32, Kt, cb::token_cb_nbuf);
    add_cb(cb::v16, Vs, cb::token_cb_nbuf);
    add_cb(cb::gcol32, 1, cb::token_cb_nbuf);
    add_cb(cb::bcol16, 1, cb::token_cb_nbuf);
    add_state_cb(cb::state_S, kvs, cb::state_S_nbuf);
    add_cb(cb::ones32, 1);
    add_cb(cb::zero32, 1);
    // compute -> compute (c_10 r16 and c_12 ccol32 are not allocated: the fused read+vector pass keeps r in DEST
    // and c goes from DEST straight into ebc16)
    add_cb(cb::ecol32, 1);
    add_cb(cb::craw16, 1);
    add_cb(cb::ebc16, 1);
    add_cb(cb::ncol16, 1);
    add_cb(cb::u16, Vs);
    add_state_cb(cb::state_s2, kvs);
    add_state_cb(cb::state_s3, kvs);
    // compute -> writer: o fp32 (the writer rounds it to bf16 for a bf16 output), the state fp32
    add_cb(cb::out16, Vs, 2);
    if (outputs[0].dtype() == tt::tt_metal::DataType::BFLOAT16) {
        // obf16: the writer's landing for the bf16 rows of one token's o (Vs tiles x 2 face rows x 32 B).
        const uint32_t obf16_bytes = Vs * 2 * 32u;
        desc.cbs.push_back(CBDescriptor{
            .total_size = obf16_bytes,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::obf16), .data_format = fmt, .page_size = obf16_bytes}}}});
    }
    add_cb(cb::state_out, kvs, 2);
    // raw64: the reader's landing zone for the 64-byte chunks of bf16 rows, (2Kt + Vs) rows x 2 faces + g + beta,
    // reader-private (reserved once, never pushed).
    if (any_bf16) {
        const uint32_t raw_bytes = ((2 * Kt + Vs) * 2 + 2) * 64u;
        desc.cbs.push_back(CBDescriptor{
            .total_size = raw_bytes,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::raw64), .data_format = fmt, .page_size = raw_bytes}}}});
    }
    if (share_qk) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = cb::share_semaphore, .core_type = tt::CoreType::WORKER, .core_ranges = cores, .initial_value = 0});
    }
    if (ring) {
        const tt::DataFormat idx_fmt = datatype_to_dataformat_converter(in.initial_state_block_idx->dtype());
        desc.cbs.push_back(CBDescriptor{
            .total_size = blk_page_bytes,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb::blkidx),
                .data_format = idx_fmt,
                .page_size = blk_page_bytes}}}});
    }

    // A core holds one unit's buffers whatever the batch, so the batch is not bound by the grid; the unit must fit L1.
    uint64_t cb_bytes = 0;
    for (const auto& c : desc.cbs) {
        cb_bytes += c.total_size;
    }
    TT_FATAL(
        cb_bytes <= tt::tt_metal::hal::get_max_worker_l1_unreserved_size(),
        "fused_recurrent_gated_delta_rule: one unit's buffers take {} B of L1 and a core has {} B: K {} with V / "
        "num_slices {} is too large",
        cb_bytes,
        tt::tt_metal::hal::get_max_worker_l1_unreserved_size(),
        attrs.key_dim,
        attrs.val_dim / NV);

    const std::string kdir = "ttnn/cpp/ttnn/operations/transformer/fused_recurrent_gated_delta_rule/device/kernels/";
    const uint32_t norm = attrs.use_qk_l2norm_in_kernel ? 1u : 0u;
    const std::vector<uint32_t> compute_ct = {Kt, Vs, per_token, norm};
    uint32_t scale_bits = 0;
    static_assert(sizeof(float) == sizeof(uint32_t));
    std::memcpy(&scale_bits, &attrs.scale, sizeof(scale_bits));

    std::vector<uint32_t> reader_ct = {
        Kt,
        Vt,
        use_blk_idx,
        has_state,
        in_bf16,
        g_bf16,
        b_bf16,
        attrs.H,
        attrs.HV,
        attrs.HV / attrs.H,
        NV,
        share_qk ? 1u : 0u};
    TensorAccessorArgs(*in.q.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.k.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.v.buffer()).append_to(reader_ct);
    TensorAccessorArgs(*in.g.buffer()).append_to(reader_ct);  // the log decay; the kernel takes exp(g)
    TensorAccessorArgs(*in.beta.buffer()).append_to(reader_ct);
    TensorAccessorArgs(in.initial_state.has_value() ? in.initial_state->buffer() : nullptr).append_to(reader_ct);
    TensorAccessorArgs(blk_buf).append_to(reader_ct);

    const uint32_t o_bf16 = outputs[0].dtype() == tt::tt_metal::DataType::BFLOAT16 ? 1u : 0u;
    std::vector<uint32_t> writer_ct = {Kt, Vt, per_token, use_blk_idx, o_bf16, attrs.HV, NV};
    TensorAccessorArgs(*outputs[0].buffer()).append_to(writer_ct);
    TensorAccessorArgs(*outputs[1].buffer()).append_to(writer_ct);

    KernelDescriptor reader;
    reader.kernel_source = kdir + "dataflow/reader_fused_recurrent_gated_delta_rule.cpp";
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = cores;
    reader.compile_time_args = reader_ct;
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = kdir + "dataflow/writer_fused_recurrent_gated_delta_rule.cpp";
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = cores;
    writer.compile_time_args = writer_ct;
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute;
    compute.kernel_source = kdir + "compute/fused_recurrent_gated_delta_rule.cpp";
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = cores;
    compute.compile_time_args = compute_ct;
    // Honor the caller's fidelity / fp32 DEST / sync settings (the public wrapper defaults to HiFi4, fp32 acc).
    // math_approx_mode is pinned to false: the kernel computes exp(g) on the SFPU and the recurrence's bits are a
    // compatibility contract (the identity and digest tests), so the approximate exp is never used.
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), attrs.compute_kernel_config);
    (void)math_approx_mode;
    (void)packer_l1_acc;
    // Every CB that is only ever read by copy_tile into DEST unpacks straight to fp32 DEST (an exact copy; the
    // default route truncates fp32 to tf32 through SrcA).
    std::vector<UnpackToDestMode> utd(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    for (uint32_t i = 0; i < cb::num_cbs; i++) {
        if (cb::unpack_to_dest_fp32[i]) {
            utd[i] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = std::move(utd),
        .math_approx_mode = false};

    auto* q_buf = in.q.buffer();
    auto* k_buf = in.k.buffer();
    auto* v_buf = in.v.buffer();
    auto* g_buf = in.g.buffer();
    auto* beta_buf = in.beta.buffer();
    auto* s0_buf = in.initial_state.has_value() ? in.initial_state->buffer() : nullptr;
    auto* o_buf = outputs[0].buffer();
    auto* st_buf = outputs[1].buffer();

    // Common runtime arguments only (one write per kernel at launch, no per-core lists): the buffer addresses, T, the
    // ring's token-major stride BH (ring mode only), the grid stride the kernels turn their coordinates into their core
    // index with, and the unit map's N and C.
    reader.emplace_common_runtime_args(
        {T, q_buf, k_buf, v_buf, g_buf, beta_buf, s0_buf, blk_buf, blk_page_bytes, BH, grid_y, N, C});
    if (share_qk) {
        // The NoC coordinates of the cores, in core order: the slices of a head address each other with them.
        for (uint32_t c = 0; c < C; c++) {
            const CoreCoord noc_core = device->worker_core_from_logical_core(CoreCoord{c / grid_y, c % grid_y});
            reader.emplace_common_runtime_args({static_cast<uint32_t>(noc_core.x | (noc_core.y << 8))});
        }
    }
    writer.emplace_common_runtime_args({T, o_buf, st_buf, BH, grid_y, N, C});
    compute.emplace_common_runtime_args({T, scale_bits, N, C, grid_y});

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::prim
