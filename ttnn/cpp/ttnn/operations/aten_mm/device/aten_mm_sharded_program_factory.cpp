// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_mm_sharded_program_factory.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_mm {

using namespace tt::tt_metal;
namespace mc = ttnn::kernel_lib::host;

namespace {

constexpr const char* kShardedKernelDir = "ttnn/cpp/ttnn/operations/aten_mm/device/kernels/";

// CB ids of the sharded mode (its own kernels: aten_mm_sharded_reader.cpp / aten_mm_sharded_compute.cpp).
constexpr uint32_t CB_A = 0;      // A's shard (in place)
constexpr uint32_t CB_B = 1;      // B chunks (+ their bias tiles): a two-slot ring, every core at the same address
constexpr uint32_t CB_STAGE = 2;  // a sender's chunk, read from DRAM ahead of its multicast round
constexpr uint32_t CB_RES = 3;    // the residual's shard (in place)
constexpr uint32_t CB_OUT = 4;    // the output's shard (in place)

constexpr uint32_t kBRingSlots = 2;
constexpr uint32_t kChunkMinBytes = 24 * 1024;
constexpr uint32_t kChunkMaxBytes = 128 * 1024;
constexpr uint32_t kMaxBSenders = 4;  // B multicast channels (fixed senders), chunk c on channel c % senders

// Common runtime args of the reader (the addresses a cache hit rewrites).
constexpr uint32_t RD_B_ADDR = 0;
constexpr uint32_t RD_BIAS_ADDR = 1;

CBDescriptor sharded_cb(
    uint32_t index, DataType dtype, uint32_t tile_bytes, uint32_t pages, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = pages * tile_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{
        .buffer_index = static_cast<uint8_t>(index),
        .data_format = datatype_to_dataformat_converter(dtype),
        .page_size = tile_bytes,
    });
    return cb;
}

uint32_t folded_rows(const Tensor& t) {
    const auto& shape = t.padded_shape();
    uint32_t rows = 1;
    for (size_t i = 0; i + 1 < shape.rank(); ++i) {
        rows *= shape[i];
    }
    return rows;
}

}  // namespace

bool is_l1_height_sharded(const MemoryConfig& mc) {
    return mc.buffer_type() == BufferType::L1 && mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
           mc.shard_spec().has_value();
}

ShardedChunking sharded_chunking(uint32_t kt, uint32_t nt, bool has_bias, bool full_sync, uint32_t tile_bytes) {
    ShardedChunking c;
    c.w_max = full_sync ? 8 : 4;
    const uint32_t per_col = kt + (has_bias ? 1u : 0u);  // tiles a chunk column carries
    // About a quarter of B (+ the bias row) per chunk, within [kChunkMinBytes, kChunkMaxBytes]: the widest divisor of
    // Nt that fits (at least one column). Measured (ResNet-50 conv3 at batch 16, 98 cores): 2 chunks for s1's 48 KB
    // (17.1 us, one chunk 18.2), 4 for s2's 160 KB (15.8, two 17.7), 8 for s3's 576 KB (32.8, sixteen 42.4).
    const uint32_t total = nt * per_col * tile_bytes;
    const uint32_t target = std::clamp(total / 4, kChunkMinBytes, kChunkMaxBytes);
    c.nc = 1;
    for (uint32_t d = nt; d >= 1; --d) {
        if (nt % d == 0 && d * per_col * tile_bytes <= target) {
            c.nc = d;
            break;
        }
    }
    c.num_chunks = nt / c.nc;
    c.chunk_tiles = c.nc * per_col;
    return c;
}

ProgramDescriptor AtenMmShardedProgramFactory::create_descriptor(
    const AtenMmParams& attrs, const AtenMmInputs& t, Tensor& output) {
    const Tensor& a = t.a;
    const ShardSpec& spec = *a.memory_config().shard_spec();
    const bool row_major = spec.orientation == ShardOrientation::ROW_MAJOR;
    const CoreRangeSet& grid = spec.grid;
    const std::vector<CoreCoord> cores = corerange_to_cores(grid, std::nullopt, row_major);
    const uint32_t tile = tt::constants::TILE_HEIGHT;
    const uint32_t mt = spec.shape[0] / tile;
    const uint32_t kt = a.padded_shape()[-1] / tile;
    const uint32_t nt = output.padded_shape()[-1] / tile;
    const bool has_bias = t.bias.has_value();
    const bool has_residual = t.residual.has_value();
    const DataType dtype = a.dtype();
    const uint32_t tile_bytes = tt::tt_metal::tile_size(dtype);
    const ShardedChunking ch = sharded_chunking(kt, nt, has_bias, attrs.dst_full_sync_en, tile_bytes);
    TT_FATAL(
        folded_rows(a) == cores.size() * spec.shape[0], "aten_mm: the sharded plan expects an even split of A's rows");

    ProgramDescriptor desc;
    // CBs: the tensor-backed ones first, in the order override_runtime_arguments re-binds them (A, residual, output).
    {
        CBDescriptor cb = sharded_cb(CB_A, dtype, tile_bytes, mt * kt, grid);
        cb.buffer = a.buffer();
        desc.cbs.push_back(std::move(cb));
    }
    if (has_residual) {
        CBDescriptor cb = sharded_cb(CB_RES, dtype, tile_bytes, mt * nt, grid);
        cb.buffer = t.residual->buffer();
        desc.cbs.push_back(std::move(cb));
    }
    {
        CBDescriptor cb = sharded_cb(CB_OUT, dtype, tile_bytes, mt * nt, grid);
        cb.buffer = output.buffer();
        desc.cbs.push_back(std::move(cb));
    }
    // B's two-slot ring and the senders' staging slot. (A resident B, every chunk its own slot with no readiness acks,
    // measured no faster: 41 against 42 us on s3 at 64 KB chunks, slower on s1 / s2.)
    desc.cbs.push_back(sharded_cb(CB_B, dtype, tile_bytes, kBRingSlots * ch.chunk_tiles, grid));
    desc.cbs.push_back(sharded_cb(CB_STAGE, dtype, tile_bytes, ch.chunk_tiles, grid));

    // Named compile-time args, shared by both kernels.
    std::vector<std::pair<std::string, uint32_t>> named;
    auto add = [&named](const char* name, uint32_t value) { named.emplace_back(name, value); };
    add("mt", mt);
    add("kt", kt);
    add("nt", nt);
    add("nc", ch.nc);
    add("num_chunks", ch.num_chunks);
    add("w_max", ch.w_max);
    add("chunk_tiles", ch.chunk_tiles);
    const uint32_t num_senders = std::min({kMaxBSenders, ch.num_chunks, static_cast<uint32_t>(cores.size())});
    add("num_senders", num_senders);
    add("tile_bytes", tile_bytes);
    add("transpose_b", attrs.transpose_b ? 1u : 0u);
    add("has_bias", has_bias ? 1u : 0u);
    add("has_residual", has_residual ? 1u : 0u);
    add("relu", attrs.activation == AtenMmActivation::RELU ? 1u : 0u);
    add("cb_a", CB_A);
    add("cb_b", CB_B);
    add("cb_stage", CB_STAGE);
    add("cb_res", CB_RES);
    add("cb_out", CB_OUT);

    KernelDescriptor reader;
    reader.kernel_source = std::string(kShardedKernelDir) + "aten_mm_sharded_reader.cpp";
    reader.core_ranges = grid;
    TensorAccessorArgs(t.b.buffer()).append_to(reader.compile_time_args);
    TensorAccessorArgs(has_bias ? t.bias->buffer() : nullptr).append_to(reader.compile_time_args);
    reader.named_compile_time_args = named;
    reader.config = ReaderConfigDescriptor{};
    reader.common_runtime_args = {t.b.buffer()->address(), has_bias ? t.bias->buffer()->address() : 0u};
    for (const CoreCoord& core : cores) {
        reader.runtime_args.emplace_back(core, std::vector<uint32_t>{});
    }

    KernelDescriptor compute;
    compute.kernel_source = std::string(kShardedKernelDir) + "aten_mm_sharded_compute.cpp";
    compute.core_ranges = grid;
    compute.named_compile_time_args = named;
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = attrs.dst_full_sync_en,
        .math_approx_mode = attrs.math_approx_mode,
    };

    // B's multicast: num_senders channels over the whole grid, chunk c on channel c % num_senders, each with a fixed
    // sender spread over the grid (a shard grid need not be a rectangle, which a rotating sender needs). A sender reads
    // its next chunk from DRAM right after multicasting one, so it has num_senders - 1 rounds for the read. With one
    // core the send is a local copy. (Measured slower: concurrent multicasts, all of a sender's chunks sent at once
    // (s3 87 us) or one sender per half / seventh of the grid (s3 41 / 46 us against 33).)
    const std::array kernels{std::ref(reader)};
    uint32_t next_sem = 0;
    for (uint32_t s = 0; s < num_senders; ++s) {
        const mc::Mcast b_mcast(
            *a.device(),
            mc::McastConfig{.handshake = true},
            grid,
            static_cast<uint32_t>(cores.size()),
            mc::McastFixedSenderConfig{.sender_index = s * static_cast<uint32_t>(cores.size()) / num_senders},
            row_major ? mc::McastCoreOrder::RowMajor : mc::McastCoreOrder::ColumnMajor);
        b_mcast.attach(desc, s == 0 ? std::string("b_mcast") : "b_mcast_s" + std::to_string(s), kernels, next_sem);
        next_sem = b_mcast.next_semaphore_id();
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void AtenMmShardedProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenMmParams& /*attrs*/,
    const AtenMmInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    auto& common = GetCommonRuntimeArgs(program, 0);
    common[RD_B_ADDR] = t.b.buffer()->address();
    common[RD_BIAS_ADDR] = t.bias.has_value() ? t.bias->buffer()->address() : 0u;
    // The tensor-backed CBs, in create_descriptor's order: A, the residual (if any), the output.
    ProgramDescriptor cb_addr_only;
    cb_addr_only.cbs.push_back(CBDescriptor{.buffer = t.a.buffer()});
    if (t.residual.has_value()) {
        cb_addr_only.cbs.push_back(CBDescriptor{.buffer = t.residual->buffer()});
    }
    cb_addr_only.cbs.push_back(CBDescriptor{.buffer = output.buffer()});
    apply_descriptor_runtime_args(program, cb_addr_only);  // override-rebuild-ok: cb-addr-only
}

}  // namespace ttnn::operations::aten_mm
