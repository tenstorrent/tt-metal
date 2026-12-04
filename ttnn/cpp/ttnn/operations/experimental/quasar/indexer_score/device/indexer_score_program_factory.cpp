// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "indexer_score_program_factory.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-logger/tt-logger.hpp>  // log_info: per-program schedule/mcast summary
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "hostdevcommon/kernel_structs.h"  // tt::CBIndex

#include "ttnn/operations/transformer/sdpa/device/sdpa_subblock_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"  // get_linearized_index_from_physical_coord
#include "kernels/indexer_score_runtime_args.hpp"
#include "indexer_score_host_common.hpp"         // shared causal geometry / device index / persistent-cache args
#include "kernels/indexer_score_cb.hpp"          // shared host/device CB-index argument layout (CbArg)
#include "kernels/indexer_score_work_split.hpp"  // shared host/device causal work-split formula

namespace ttnn::operations::experimental::quasar::indexer_score::program {

using tt::tt_metal::CBDescriptor;
using tt::tt_metal::CBFormatDescriptor;
using tt::tt_metal::ComputeConfigDescriptor;
using tt::tt_metal::KernelDescriptor;
using tt::tt_metal::ProgramDescriptor;
using tt::tt_metal::ReaderConfigDescriptor;
using tt::tt_metal::SemaphoreDescriptor;
using tt::tt_metal::WriterConfigDescriptor;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Kernel indices in desc.kernels, pinned to create_descriptor's push_back order (reader, writer, compute).
// override_runtime_arguments addresses the cached program's common runtime args by these indices.
constexpr uint32_t kReaderKernelIndex = 0;
constexpr uint32_t kWriterKernelIndex = 1;
constexpr uint32_t kComputeKernelIndex = 2;

// This device's SP-ring index and TP-rank (along seq_shard_axes[1], the 2D SP×TP query sub-shard; 0 when not
// sub-sharded or single-device), from its mesh coordinate. Single-sourced so create_descriptor and the cache-hit
// override derive the same causal geometry.
struct CoordRanks {
    uint32_t device_index;
    uint32_t tp_index;
};
CoordRanks coord_ranks(
    const operation_attributes_t& args, const std::optional<ttnn::MeshCoordinate>& mesh_coordinate, const Tensor& q) {
    TT_FATAL(mesh_coordinate.has_value(), "indexer_score: per-coordinate program requires a mesh coordinate");
    const auto& coord = *mesh_coordinate;
    const uint32_t device_index = device_index_for(args, coord, q);
    const uint32_t tp_index = (args.tp_axis().has_value() && q.device_storage().get_coords().size() > 1)
                                  ? ttnn::ccl::get_linearized_index_from_physical_coord(q, coord, args.tp_axis())
                                  : 0u;
    return {device_index, tp_index};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

// Banded-product schedule: the work space (group_count q-row-groups x band_count k-bands) tiles onto a
// rows_used x cols_used core rectangle -- groups -> rows (q/w mcast along a row), bands -> columns (k
// mcast down a column). One cell = one QC x up-to-KC work unit. See indexer_score_work_split.hpp.
ProgramDescriptor IndexerScoreProgramFactory::create_descriptor(
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    ProgramDescriptor desc;

    const auto& q = tensors.q;
    const auto& k = tensors.k;
    const auto& w = tensors.weights;

    // Inputs and knobs are validated in IndexerScoreDeviceOperation::validate_on_program_cache_miss;
    // here we only derive tile dims and the one build-specific (subblock) constraint.
    const uint32_t Hi = q.logical_shape()[1];
    const uint32_t Sq = q.logical_shape()[2];
    const uint32_t D = q.logical_shape()[3];
    const uint32_t T = k.logical_shape()[2];

    // This device's SP-ring index and chunk_start (tiles), from the coordinate. chunk_t is a compute RUNTIME
    // arg, so the binary is identical across coords and steps. tp_index = its rank along the TP axis
    // (seq_shard_axes[1], the 2D SP×TP query sub-shard); 0 when not sub-sharded or single-device.
    const auto [device_index, tp_index] = coord_ranks(args, mesh_coordinate, q);
    const auto geom = device_causal_geometry(args, device_index, tp_index, Sq);
    const uint32_t chunk_t = geom.chunk_start_tiles;

    const uint32_t Sqt = Sq / tt::constants::TILE_HEIGHT;
    const uint32_t Tt = T / tt::constants::TILE_WIDTH;
    const uint32_t Dt = D / tt::constants::TILE_WIDTH;

    // Work-unit knobs, converted from elements to tiles / heads.
    const auto& cfg = args.program_config;
    const uint32_t QC = cfg.q_chunk_size / tt::constants::TILE_HEIGHT;
    const uint32_t KC = cfg.k_chunk_size / tt::constants::TILE_WIDTH;
    const uint32_t HB = resolve_head_group(cfg, Hi);

    // num_groups: G==1 sums all heads (DSA/GLM); G>1 sums Hi/G heads per group into G planes (M3). The
    // subblock height and cb_qk batch key off the per-plane width: HB when G==1, plane_heads when G>1.
    const uint32_t G = args.num_groups;
    const uint32_t plane_heads = Hi / G;
    const uint32_t subblock_basis = (G > 1) ? plane_heads : HB;

    // block-max-pool: 0 = off; >0 = max over each block_size-key block -> [.,.,Sq,T/block_size] (M3).
    // block_tiles k-tiles per block; a unit's KC tiles pool to blocks_per_unit block scores.
    const uint32_t block_tiles = args.block_size ? args.block_size / tt::constants::TILE_WIDTH : 0;
    const bool block_pool = block_tiles != 0;
    const uint32_t blocks_per_unit = block_pool ? (KC / block_tiles) : KC;
    const uint32_t nblocks = block_pool ? (Tt / block_tiles) : 0;  // total block columns per output row (pool only)

    // Compute knobs from the resolved config (validate guarantees fp32_dest_acc_en / dst_full_sync_en false).
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(q.device()->arch(), args.compute_kernel_config);

    // qk matmul subblock: heads are output rows, k column is 1 tile wide, so only the subblock height matters.
    const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;  // half-sync, as in sdpa_program_factory
    const uint32_t qk_subblock_h =
        ttnn::prim::detail::determine_largest_subblock_size(subblock_basis, 1, dst_size).first;
    TT_FATAL(
        subblock_basis % qk_subblock_h == 0,
        "per-plane head count {} must be divisible by qk_subblock_h={}",
        subblock_basis,
        qk_subblock_h);

    // QC/KC/HB are verbatim from the config (no auto-tune; caller owns the trade-off, oversized fails at
    // CB allocation).

    // ---- banded-product schedule -------------------------------------------------------------
    // groups -> rows (phase-stack when group_count > grid_y), bands -> columns (each owns a contiguous chunk).
    // When the group dimension leaves grid rows idle (short sequences: group_count < grid_y), replicate each
    // group across num_blocks row-blocks and split its band range across them (a band-chunk per block). Cells
    // in different blocks write disjoint output columns -- no cross-core reduce -- and each block's k-mcast
    // stays a contiguous per-column rectangle (a block's group_rows rows share that block's band-chunk).
    const uint32_t group_count = Sqt / QC;
    const uint32_t band_count = units_in_group(KC, Tt);  // ceil(Tt/KC)
    const auto grid = q.device()->compute_with_storage_grid_size();
    const uint32_t grid_x = grid.x, grid_y = grid.y;

    const uint32_t group_rows = rows_for_groups(group_count, grid_y);
    const uint32_t cols_used = cols_for_bands(band_count, grid_x);
    // Row-block replication factor (shared with the perf model so their core counts can't drift): fill the
    // idle rows (grid_y / group_rows), but never finer than one band per (block, column) cell. num_blocks==1
    // is the original single-band-row schedule -- the deployed long-sequence cases, where group_rows fills
    // grid_y.
    const uint32_t num_blocks = band_row_blocks(group_count, band_count, grid_x, grid_y);
    const uint32_t rows_used = group_rows * num_blocks;
    // Phase-stack count: groups dealt round-robin onto the group_rows rows (1 when group_rows == group_count).
    const uint32_t num_groups = group_count / group_rows;

    // Widest cell's band count: the streaming q-mcast pad target (the kernels pad each row to max_bands with
    // q-only phantom bands so the rendezvous stays uniform). Widest block has ceil(band_count/num_blocks)
    // bands; its widest column ceil(that/cols_used).
    const uint32_t bands_in_widest_block = (band_count + num_blocks - 1) / num_blocks;
    const uint32_t max_bands = (bands_in_widest_block + cols_used - 1) / cols_used;

    const CoreRange core_rect(CoreCoord{0, 0}, CoreCoord{cols_used - 1, rows_used - 1});
    const CoreRangeSet core_ranges(core_rect);

    // Physical coords of the used rectangle, indexed [row][col], for the mcast bounding boxes below.
    std::vector<std::vector<CoreCoord>> phys(rows_used, std::vector<CoreCoord>(cols_used));
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            phys[row][col] = q.device()->worker_core_from_logical_core(CoreCoord{col, row});
        }
    }

    // k-mcast shares a block's band-chunk down its group_rows rows; q/w-mcast needs >1 column along a row
    // (both HB-independent).
    const uint32_t k_mcast_on = (group_rows > 1) ? 1u : 0u;
    const uint32_t q_mcast_on = (cols_used > 1) ? 1u : 0u;

    // 3 semaphores per active direction: send (receivers ready), recv (sender relays valid in), valid
    // (constant 1). Mirrors SDPA chain_link's handshake. Explicit ids in creation order (0, 1, ...).
    auto push_sem = [&](uint32_t init) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(desc.semaphores.size());
        // core_type defaults to CoreType::WORKER in SemaphoreDescriptor.
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = core_ranges, .initial_value = init});
        return id;
    };
    const uint32_t k_send_sem = k_mcast_on ? push_sem(0) : 0;
    const uint32_t k_recv_sem = k_mcast_on ? push_sem(0) : 0;
    const uint32_t k_valid_sem = k_mcast_on ? push_sem(1) : 0;
    const uint32_t q_send_sem = q_mcast_on ? push_sem(0) : 0;
    const uint32_t q_recv_sem = q_mcast_on ? push_sem(0) : 0;
    const uint32_t q_valid_sem = q_mcast_on ? push_sem(1) : 0;

    const uint32_t bf16_tile = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t fp32_tile = tt::tile_size(tt::DataFormat::Float32);

    // q (srcB) and k (srcA) are matmul inputs; either may be bfp8_b to halve its footprint (w stays bf16).
    const bool q_is_bfp8 = q.dtype() == tt::tt_metal::DataType::BFLOAT8_B;
    const bool k_is_bfp8 = k.dtype() == tt::tt_metal::DataType::BFLOAT8_B;
    // Fused single-head fast path: one head/plane, no ReLU, bf16 q -> the matmul writes the gated score
    // straight to the accumulator (cb_qk sized to 1, cb_out_strip deepened). Composes with the multicast.
    // bfp8 q is EXCLUDED: the in-place gate-fold (scale_q_by_w_inplace) re-packs gated q to bfp8 and the
    // matmul then misreads it (PCC ~0, garbage magnitudes) -- bf16 q has no shared-exponent section so it is
    // unaffected. bfp8 q therefore stays on the non-fused path (gate applied on the fp32 matmul output).
    const bool fuse_single = (plane_heads == 1) && !args.apply_relu && !q_is_bfp8;
    // Fused + mcast: K is one block -> wait whole chunk. Fused + no mcast: stream K in column sub-chunks.
    const bool fused_stream_k = fuse_single && (k_mcast_on == 0) && (q_mcast_on == 0);
    const tt::DataFormat q_fmt = q_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const tt::DataFormat k_fmt = k_is_bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    const uint32_t q_tile = tt::tile_size(q_fmt);
    const uint32_t k_tile = tt::tile_size(k_fmt);

    // Continuous CB indices: each make_cb claims the next free index and records it under its CbArg slot.
    // The whole array is forwarded to the kernels (CbArg = shared slot order), so indices can't drift.
    std::array<uint32_t, num_cb_args> cb_id{};
    uint32_t next_cb_index = tt::CBIndex::c_0;
    auto make_cb = [&](uint32_t slot, uint32_t ntiles, tt::DataFormat fmt, uint32_t tile_bytes) {
        const uint32_t idx = next_cb_index++;
        cb_id[slot] = idx;
        desc.cbs.push_back(CBDescriptor{
            .total_size = ntiles * tile_bytes,
            .core_ranges = core_ranges,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(idx), .data_format = fmt, .page_size = tile_bytes}}}});
    };

    const bool stream_heads = HB < Hi;

    // One-line schedule/mcast summary (per cache miss) for profiling.
    log_debug(
        tt::LogOp,
        "indexer_score schedule: G={} U={} grid={}x{} group_rows={} num_blocks={} rows_used={} cols_used={} "
        "num_groups={} max_bands={} stream_heads={} k_mcast={} q_mcast={}",
        group_count,
        band_count,
        grid_x,
        grid_y,
        group_rows,
        num_blocks,
        rows_used,
        cols_used,
        num_groups,
        max_bands,
        stream_heads ? 1 : 0,
        k_mcast_on,
        q_mcast_on);

    // Allocate each CB by its CbArg slot; make_cb assigns the next continuous index.
    make_cb(cb_q_arg, (stream_heads ? 2 : 1) * HB * QC * Dt, q_fmt, q_tile);
    make_cb(cb_k_arg, 2 * KC * Dt, k_fmt, k_tile);
    make_cb(cb_w_arg, Hi * QC, tt::DataFormat::Float16_b, bf16_tile);
    make_cb(cb_mask_arg, args.key_compression_ratio + 1, tt::DataFormat::Float16_b, bf16_tile);
    const tt::DataFormat acc_fmt = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t acc_tile = fp32_dest_acc_en ? fp32_tile : bf16_tile;
    // cb_qk buffers a batch of relu(q.kT) tiles so compute runs the batch's matmuls then mul+accumulates,
    // hoisting the matmul<->eltwise reinit out of the per-head loop (shared with the fused factory).
    const auto [qk_batch_heads, qk_col_batch] = dsa_qk_batching(subblock_basis, QC, KC, stream_heads);
    // G>1 reuses the full-strip path (the fallback is not wired for groups); only fires if plane_heads
    // exceeds the batch cap (QC>1 with plane_heads>32).
    TT_FATAL(
        G == 1 || qk_col_batch > 1,
        "num_groups {}>1 requires the full-strip path (got qk_col_batch=1; plane_heads {} likely > batch cap)",
        G,
        plane_heads);
    // cb_qk stages the matmul output for the gate-mul phase; the fused path writes straight to the
    // accumulator, so cb_qk is unused there (1 tile, L1 spent on a deeper cb_out_strip).
    make_cb(cb_qk_arg, fuse_single ? 1u : (qk_col_batch * qk_batch_heads), acc_fmt, acc_tile);
    // cb_out_strip holds the pooled/untilized output, normally double-buffered. The fused block-pool path
    // deepens it to the whole unit's blocks so the pool and writer decouple (no 2-row-ring mutual stall).
    const uint32_t out_strip_tiles =
        (fuse_single && block_pool) ? (QC * blocks_per_unit) : 2 * (block_pool ? blocks_per_unit : KC);
    make_cb(cb_out_strip_arg, out_strip_tiles, tt::DataFormat::Float16_b, bf16_tile);
    // Block-max-pool scratch CBs (only when pooling): cb_scaler = one 1.0 reduce-MAX tile; cb_pool_scratch
    // = the writer's one-tile row-assembly buffer.
    if (block_pool) {
        make_cb(cb_scaler_arg, 1, tt::DataFormat::Float16_b, bf16_tile);
        make_cb(cb_pool_scratch_arg, 1, tt::DataFormat::Float16_b, bf16_tile);
    }
    // cb_acc_strip accumulates a whole unit's QC*KC strip, then untilizes under ONE pack_untilize bracket.
    // max(2*KC, .) keeps the QC<=2 double buffer and a whole multiple of QC*KC so a push never wraps mid-unit.
    make_cb(cb_acc_strip_arg, std::max(2u * KC, QC * KC), acc_fmt, acc_tile);

    // Common dimensions (including compressed-key ratio), then CB indices. chunk_t stays a runtime arg.
    std::vector<uint32_t> common_ct = {Hi, Sqt, Tt, Dt, QC, KC, HB, G, block_tiles, args.key_compression_ratio};
    common_ct.insert(common_ct.end(), cb_id.begin(), cb_id.end());

    // MSA synthesizes the constant gate in-kernel (no weights tensor / no fill op): the reader fills cb_w
    // with `gate_scale` instead of reading DRAM, and the weights accessor below is the unused q placeholder.
    // Pack the scale into a bf16 pair (two values per word) for the reader's word-wise fill.
    const uint16_t gate_scale_bf16 = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, args.gate_scale) >> 16);
    const uint32_t gate_scale_bits = (static_cast<uint32_t>(gate_scale_bf16) << 16) | gate_scale_bf16;

    std::vector<uint32_t> reader_ct = common_ct;
    reader_ct.push_back(0u);  // fused_ring off
    tt::tt_metal::TensorAccessorArgs(*q.buffer()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(*k.buffer()).append_to(reader_ct);
    tt::tt_metal::TensorAccessorArgs(*w.buffer()).append_to(reader_ct);  // q placeholder when synthesize_gate
    // Keep the reader CT layout identical to the fused factory. This accessor is unused when fused_ring is off.
    tt::tt_metal::TensorAccessorArgs(*k.buffer()).append_to(reader_ct);
    // multicast: on/off per direction (q_mcast_on covers q and w) then the 6 semaphore ids.
    reader_ct.push_back(k_mcast_on);
    reader_ct.push_back(q_mcast_on);
    reader_ct.push_back(k_send_sem);
    reader_ct.push_back(k_recv_sem);
    reader_ct.push_back(k_valid_sem);
    reader_ct.push_back(q_send_sem);
    reader_ct.push_back(q_recv_sem);
    reader_ct.push_back(q_valid_sem);
    // Fused single-head: reader reads q+w FIRST (the matmul gate needs them), then streams k (when no mcast).
    reader_ct.push_back(fuse_single ? 1u : 0u);
    reader_ct.push_back(fused_stream_k ? 1u : 0u);        // fused: stream k (no mcast) vs whole mcast block
    reader_ct.push_back(args.synthesize_gate ? 1u : 0u);  // fill cb_w with gate_scale in L1 vs read DRAM
    reader_ct.push_back(gate_scale_bits);                 // bf16 pair, the in-kernel gate fill value
    // invP KEY remap: keyed on key_stripes()/key_stripe_chunk(), NOT block_cyclic->{sp, chunk_local} -- under KV
    // dedup the keys are striped finer than the queries, and the causal geometry above stays on the query pair.
    const auto block_cyclic_ct = [&args, Tt]() {
        std::array<uint32_t, 5> ct{0, 1, 1, 0, 0};
        if (!args.has_block_cyclic()) {
            return ct;
        }
        const uint32_t sp = args.key_stripes();
        const uint32_t chunk_local = args.key_stripe_chunk() / tt::constants::TILE_WIDTH;
        ct = {
            1,
            chunk_local,
            sp,
            (Tt / sp) - chunk_local,
            chunk_local * (sp - 1),
        };
        return ct;
    }();
    reader_ct.insert(reader_ct.end(), block_cyclic_ct.begin(), block_cyclic_ct.end());
    // Keep the shared reader's full-mesh rank-mapping CT tail canonical for the classic path.
    reader_ct.insert(reader_ct.end(), {0u, 0u, 0u, 0u});
    reader_ct.push_back(0u);  // partial all-gather readiness off (non-fused path)
    reader_ct.push_back(1u);  // unused physical SP size
    // Chunk-start metadata is fused-ring only (validate rejects it here), but the SAME reader binary
    // serves both factories, so the block must exist on this path too -- an absent compile arg is a hard
    // build error in the kernel, not a default. Fixed width: flag, rt base, two CBs, Sq, rotation-exact
    // flag, then a placeholder accessor. Pushed AFTER partial readiness AND after #55617's physical SP
    // size, matching the reader's meta_ct_base.
    reader_ct.push_back(0u);
    // 6 zeros: rt base, two CBs, Sq, rotation-exact flag, key-stripe split. The split is only read on the
    // metadata path (rejected here), so 0 is inert -- but the WIDTH must match the reader.
    reader_ct.insert(reader_ct.end(), 6, 0u);
    tt::tt_metal::TensorAccessorArgs(*q.buffer()).append_to(reader_ct);
    // Cache-slot metadata, same discipline minus the presence flag: rt base, pages-per-slot, mailbox CB,
    // cache extent, then a placeholder accessor.
    reader_ct.insert(reader_ct.end(), 4, 0u);
    tt::tt_metal::TensorAccessorArgs(*q.buffer()).append_to(reader_ct);
    // Real-token end: rt base + placeholder accessor, no presence flag (metadata mode is one flag).
    // This path rejects metadata mode, so 0 is inert -- but the WIDTH must match the reader.
    reader_ct.push_back(0u);
    tt::tt_metal::TensorAccessorArgs(*q.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct = common_ct;
    writer_ct.push_back(0u);                             // fused_ring off
    const uint32_t out_elem_bytes = out.element_size();  // bf16 today
    // row-major page = one output row: T scores, or nblocks block-scores when pooling.
    const uint32_t out_row_elems = block_pool ? nblocks : T;
    writer_ct.push_back(out_row_elems * out_elem_bytes);
    writer_ct.push_back(0u);  // shard-major mapping off
    writer_ct.push_back(1u);  // unused block-cyclic run width
    writer_ct.push_back(1u);  // unused logical key stripe count
    writer_ct.push_back(1u);  // unused physical SP size
    tt::tt_metal::TensorAccessorArgs(*out.buffer()).append_to(writer_ct);
    writer_ct.push_back(0u);
    writer_ct.push_back(0u);

    std::vector<uint32_t> compute_ct = common_ct;
    compute_ct.push_back(qk_subblock_h);
    compute_ct.push_back(qk_batch_heads);             // head tiles per matmul/mul phase chunk
    compute_ct.push_back(qk_col_batch);               // k-columns batched per mode switch in the full-strip path
    compute_ct.push_back(args.apply_relu ? 1u : 0u);  // 1 = relu(q.kT) (DSA/GLM), 0 = raw q.kT (M3)
    // Fused single-head fast path: plane_heads==1, no ReLU, bf16 q (the gate is applied to q in place, so
    // bfp8 q falls back). GLM/DSv32 and bfp8-q MSA fall back, byte-identical.
    compute_ct.push_back(fuse_single ? 1u : 0u);
    compute_ct.push_back(fused_stream_k ? 1u : 0u);  // fused: incremental k wait (stream) vs whole-chunk
    compute_ct.push_back(0u);                        // fused_ring off
    compute_ct.push_back(0u);                        // shard-major block-cyclic mapping off
    compute_ct.push_back(1u);                        // unused block-cyclic run width
    compute_ct.push_back(1u);                        // unused logical key stripe count
    compute_ct.push_back(1u);                        // unused physical SP size
    compute_ct.push_back(0u);                        // trace-safe metadata off
    compute_ct.push_back(0u);                        // metadata CB unused

    const std::string kdir = "ttnn/cpp/ttnn/operations/experimental/quasar/indexer_score/device/kernels/";
    KernelDescriptor reader_kernel{};
    reader_kernel.kernel_source = kdir + "reader_indexer_score_metal2.cpp";
    reader_kernel.core_ranges = core_ranges;
    reader_kernel.compile_time_args = reader_ct;
    reader_kernel.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_kernel{};
    writer_kernel.kernel_source = kdir + "writer_indexer_score_metal2.cpp";
    writer_kernel.core_ranges = core_ranges;
    writer_kernel.compile_time_args = writer_ct;
    writer_kernel.config = WriterConfigDescriptor{};

    KernelDescriptor compute_kernel{};
    compute_kernel.kernel_source = kdir + "compute_indexer_score_metal2.cpp";
    compute_kernel.core_ranges = core_ranges;
    compute_kernel.compile_time_args = compute_ct;
    compute_kernel.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .math_approx_mode = math_approx_mode};

    const KernelDescriptor::NamedCompileTimeArgs schedule_args{
        {"schedule_blocks", num_blocks},
        {"schedule_group_rows", group_rows},
        {"schedule_groups", num_groups},
        {"schedule_max_bands", max_bands},
        {"schedule_ring_size", 1u},
        {"schedule_units", band_count},
        {"schedule_cols", cols_used},
        {"schedule_rotate", 0u}};
    reader_kernel.named_compile_time_args = schedule_args;
    writer_kernel.named_compile_time_args = schedule_args;
    compute_kernel.named_compile_time_args = schedule_args;

    // One core identity per kernel; geometry and multicast axes are shared.
    // Indexed-cache k page offset + valid kv_len, baked at miss and re-applied each dispatch (both hash-excluded).
    const auto [k_batch_page_offset, kv_len_tiles] = persistent_cache_args(args, k);
    // Reader common block: indexer_common::reader slot order, then the multicast axes. Fused-only slots stay
    // zero on the single-chip/unfused path; the fused-only tensor slots (k_local, chunk/slot/valid-end metadata,
    // all rejected by validate here) are absent, so they take a null Buffer* (emits 0, no binding).
    static_assert(
        indexer_common::reader::Q == 0 && indexer_common::reader::K == 1 && indexer_common::reader::W == 2 &&
            indexer_common::reader::KLocal == 3 && indexer_common::reader::BatchOffset == 4 &&
            indexer_common::reader::KvLength == 5 && indexer_common::reader::LocalBatchOffset == 6 &&
            indexer_common::reader::ChunkMetadata == 7 && indexer_common::reader::DeviceIndex == 8 &&
            indexer_common::reader::TpIndex == 9 && indexer_common::reader::SlotMetadata == 10 &&
            indexer_common::reader::NumLayers == 11 && indexer_common::reader::LayerIndex == 12 &&
            indexer_common::reader::ValidEnd == 13 && indexer_common::reader::Count == 14,
        "indexer_score reader common-arg layout drifted");
    tt::tt_metal::Buffer* const absent = nullptr;
    KernelDescriptor::RTArgList reader_common;
    reader_common.push_back(q.buffer());
    reader_common.push_back(k.buffer());
    reader_common.push_back(w.buffer());  // q placeholder when synthesize_gate
    reader_common.push_back(absent);      // KLocal
    reader_common.push_back(k_batch_page_offset);
    reader_common.push_back(kv_len_tiles);
    reader_common.push_back(0u);      // LocalBatchOffset
    reader_common.push_back(absent);  // ChunkMetadata
    reader_common.push_back(0u);      // DeviceIndex
    reader_common.push_back(0u);      // TpIndex
    reader_common.push_back(absent);  // SlotMetadata
    reader_common.push_back(0u);      // NumLayers
    reader_common.push_back(0u);      // LayerIndex
    reader_common.push_back(absent);  // ValidEnd
    append_multicast_axes(reader_common, phys);
    reader_kernel.emplace_common_runtime_args(reader_common);
    static_assert(
        indexer_common::compute::KvLength == 0 && indexer_common::compute::ChunkStart == 1 &&
        indexer_common::compute::StraddleQ == 2 && indexer_common::compute::StraddleJump == 3);
    compute_kernel.emplace_common_runtime_args({kv_len_tiles, chunk_t, geom.straddle_q_tile, geom.straddle_jump_tiles});
    static_assert(
        indexer_common::writer::Output == 0 && indexer_common::writer::KvLength == 1 &&
        indexer_common::writer::ChunkStart == 2 && indexer_common::writer::StraddleQ == 3 &&
        indexer_common::writer::StraddleJump == 4);
    KernelDescriptor::RTArgList writer_common;
    writer_common.push_back(out.buffer());
    writer_common.push_back(kv_len_tiles);
    writer_common.push_back(chunk_t);
    writer_common.push_back(geom.straddle_q_tile);
    writer_common.push_back(geom.straddle_jump_tiles);
    writer_kernel.emplace_common_runtime_args(writer_common);
    for (uint32_t row = 0; row < rows_used; ++row) {
        for (uint32_t col = 0; col < cols_used; ++col) {
            const CoreCoord core{col, row};
            KernelDescriptor::RTArgList runtime;
            runtime.push_back(row * cols_used + col);
            reader_kernel.emplace_runtime_args(core, runtime);
            compute_kernel.emplace_runtime_args(core, runtime);
            writer_kernel.emplace_runtime_args(core, runtime);
        }
    }

    // Push order pins kReaderKernelIndex / kWriterKernelIndex / kComputeKernelIndex (reader, writer, compute).
    desc.kernels.push_back(std::move(reader_kernel));
    desc.kernels.push_back(std::move(writer_kernel));
    desc.kernels.push_back(std::move(compute_kernel));
    return desc;
}

void IndexerScoreProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& args,
    const tensor_args_t& tensors,
    tensor_return_value_t& out,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    // Re-apply all hash-excluded runtime values on a hit: buffer addresses, cache_batch_idx / kv_len, and
    // chunk_start (per-coordinate, from this program's coordinate). Everything else (multicast axes, fused-only
    // zero slots, per-core identities, CBs, semaphores) derives from hashed inputs, so a hit guarantees it.
    const uint32_t Sq = tensors.q.logical_shape()[2];
    const auto [k_batch_page_offset, kv_len_tiles] = persistent_cache_args(args, tensors.k);
    const auto [device_index, tp_index] = coord_ranks(args, mesh_coordinate, tensors.q);
    const auto geom = device_causal_geometry(args, device_index, tp_index, Sq);

    auto& reader_args = tt::tt_metal::GetCommonRuntimeArgs(program, kReaderKernelIndex);
    auto& writer_args = tt::tt_metal::GetCommonRuntimeArgs(program, kWriterKernelIndex);
    auto& compute_args = tt::tt_metal::GetCommonRuntimeArgs(program, kComputeKernelIndex);

    reader_args[indexer_common::reader::Q] = tensors.q.mesh_buffer().address();
    reader_args[indexer_common::reader::K] = tensors.k.mesh_buffer().address();
    reader_args[indexer_common::reader::W] = tensors.weights.mesh_buffer().address();
    reader_args[indexer_common::reader::BatchOffset] = k_batch_page_offset;
    reader_args[indexer_common::reader::KvLength] = kv_len_tiles;

    compute_args[indexer_common::compute::KvLength] = kv_len_tiles;
    compute_args[indexer_common::compute::ChunkStart] = geom.chunk_start_tiles;
    compute_args[indexer_common::compute::StraddleQ] = geom.straddle_q_tile;
    compute_args[indexer_common::compute::StraddleJump] = geom.straddle_jump_tiles;

    writer_args[indexer_common::writer::Output] = out.mesh_buffer().address();
    writer_args[indexer_common::writer::KvLength] = kv_len_tiles;
    writer_args[indexer_common::writer::ChunkStart] = geom.chunk_start_tiles;
    writer_args[indexer_common::writer::StraddleQ] = geom.straddle_q_tile;
    writer_args[indexer_common::writer::StraddleJump] = geom.straddle_jump_tiles;
}

}  // namespace ttnn::operations::experimental::quasar::indexer_score::program
