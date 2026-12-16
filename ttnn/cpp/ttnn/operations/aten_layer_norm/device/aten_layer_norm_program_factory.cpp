// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_layer_norm_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/circular_buffer_constants.h>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/math.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "aten_layer_norm_planner.hpp"
#include "kernels/aten_layer_norm_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_layer_norm {

using namespace tt::tt_metal;
namespace lnargs = ::aten_layer_norm;

namespace {

constexpr const char* kAffineMcastPrefix = "affine_mcast";
// Knobs of gen_layer_norm the exact path only ever runs at one value.
constexpr uint32_t kCenterExact = 2;  // centre mode of a float32 x (the SFPU subtract of the expanded mean)
constexpr uint32_t kDestTilesFp32HalfSync = 4;

std::string kernel_path(const char* name) { return std::string(kKernelDir) + name; }

CBDescriptor make_cb(uint32_t index, DataType dtype, uint32_t pages, const CoreRangeSet& cores) {
    const uint32_t page_size = tt::tt_metal::tile_size(dtype);
    return CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index),
            .data_format = datatype_to_dataformat_converter(dtype),
            .page_size = page_size,
        }},
    };
}

// eps as Python packs it: float(eps) rounded once to fp32.
uint32_t epsilon_bits(double eps) { return std::bit_cast<uint32_t>(static_cast<float>(eps)); }

Buffer* optional_buffer(const std::optional<Tensor>& t) { return t.has_value() ? t->buffer() : nullptr; }

// DEST window of the pass that packs the output (Python _output_window_tiles), on a ring-aligned build.
uint32_t output_window_tiles_for(const detail::Plan& plan, uint32_t width_tiles, bool has_bias) {
    const uint32_t slots = (has_bias && plan.exact_input) ? 2 : 1;
    const uint32_t window = std::min<uint32_t>(detail::kPassWindowTiles, kDestTilesFp32HalfSync / slots);
    const uint32_t ring = plan.output_depth * plan.write_batch_tiles;
    return (width_tiles % window == 0 && ring % window == 0) ? window : 1;
}

const detail::Plan& plan_of(const AtenLayerNormParams& attrs, const AtenLayerNormInputs& tensor_args) {
    return detail::solve_plan(detail::plan_inputs(
        tensor_args.input, tensor_args.weight, tensor_args.bias, attrs.stats, attrs.normalized_dims));
}

uint32_t take_semaphore(ProgramDescriptor& desc, const CoreCoord& core, const CoreRangeSet& cores) {
    const auto id = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
    TT_FATAL(id.has_value(), "aten_layer_norm: no free semaphore id on core {}", core);
    desc.semaphores.push_back(SemaphoreDescriptor{.id = *id, .core_ranges = cores, .initial_value = 0});
    return *id;
}

}  // namespace

ProgramDescriptor AtenLayerNormProgramFactory::create_descriptor(
    const AtenLayerNormParams& attrs,
    const AtenLayerNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs) {
    namespace cb = lnargs::cb;
    TT_FATAL(
        cb::LAST < hal::get_num_dataflow_buffers(),
        "aten_layer_norm: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::LAST,
        hal::get_num_dataflow_buffers());

    const Tensor& input = tensor_args.input;
    const auto& weight = tensor_args.weight;
    const auto& bias = tensor_args.bias;
    const Tensor& output = *outputs.at(output_index::OUT);
    const std::optional<Tensor>& mean = outputs.at(output_index::MEAN);
    const std::optional<Tensor>& rstd = outputs.at(output_index::RSTD);
    const detail::Plan& plan = plan_of(attrs, tensor_args);
    TT_FATAL(plan.num_cores > 0 && !plan.cores.empty(), "aten_layer_norm: a program needs at least one core");
    TT_FATAL(plan.exact_statistics, "aten_layer_norm: only the exact-statistics plan is built");

    auto* device = input.device();
    const bool has_weight = weight.has_value();
    const bool has_bias = bias.has_value();
    const DataType dtype = input.dtype();
    const DataType affine_dtype = has_weight ? weight->dtype() : (has_bias ? bias->dtype() : dtype);
    const bool split_rows = plan.exact_split > 1;
    const bool whole_tiles = plan.norm_dims >= 2;
    const CoreRangeSet& cores = plan.all_cores;
    const CoreCoord first_core = plan.cores.front().core;

    ProgramDescriptor desc;

    // ---- cb::INPUT_TILES: block_height tile-rows of block_width_tiles; a core of narrower rows may need its own ----
    // The reader lands a tile-row as one contiguous run of pages from the write pointer and compute reads it by
    // index from the read pointer, a row at a time; the reader's pointer wraps only when a push lands exactly on the
    // ring's end (compute's wraps on >=). A core whose rows do not tile its ring must therefore never reach the end.
    // The exact width split's last member holds split_last_tiles < block_width_tiles tiles of each row when the
    // width does not divide evenly: once its tile-rows outgrow the ring of block_height * block_width_tiles pages (a
    // core of more tile-rows than one block, e.g. 5120 wide split 54 / 54 / 52 over thousands of rows), a row
    // straddles the end, the reader writes on past the CB (into the CBs above it, then past L1) while compute reads
    // from the wrapped pointer: garbage outputs and device hangs. Such a core gets a ring of block_height of its own
    // rows; every other core (one tile-row per core, or rows that tile the ring) keeps the shared ring as it was.
    const auto input_ring_pages = [&](uint32_t width_tiles) {
        return detail::kInputDepthBlocks * plan.block_height * width_tiles;
    };
    const uint32_t shared_ring_pages = input_ring_pages(plan.block_width_tiles);
    const auto streams_past_shared_ring = [&](uint32_t width_tiles) {
        return shared_ring_pages % width_tiles != 0 && plan.max_core_tile_rows * width_tiles > shared_ring_pages;
    };
    std::map<uint32_t, std::vector<CoreCoord>> own_ring_cores;  // a narrower row width (tiles) -> its cores
    std::vector<CoreCoord> shared_ring_cores;
    for (const detail::KernelVariant& v : plan.variants) {
        TT_FATAL(
            v.width_tiles >= 1 && v.width_tiles <= plan.block_width_tiles && plan.block_height >= 1,
            "aten_layer_norm: a core row of {} tiles in a plan of {} x {} tile blocks",
            v.width_tiles,
            plan.block_height,
            plan.block_width_tiles);
        std::vector<CoreCoord>& ring_cores =
            streams_past_shared_ring(v.width_tiles) ? own_ring_cores[v.width_tiles] : shared_ring_cores;
        for (const uint32_t i : v.core_indices) {
            ring_cores.push_back(plan.cores[i].core);
        }
    }
    const bool one_input_ring = own_ring_cores.empty();

    // ---- circular buffers (the Python's order) ----
    if (one_input_ring) {
        desc.cbs.push_back(make_cb(cb::INPUT_TILES, dtype, shared_ring_pages, cores));
    }
    desc.cbs.push_back(make_cb(cb::REDUCE_MASK, dtype, 1, cores));
    if (split_rows) {
        desc.cbs.push_back(make_cb(cb::PARTIAL, DataType::FLOAT32, detail::kExactSplitPartialPages, cores));
        desc.cbs.push_back(
            make_cb(cb::GATHER, DataType::FLOAT32, detail::kExactSplitDepth * tt::div_up(plan.exact_split, 2), cores));
    }
    desc.cbs.push_back(make_cb(cb::OUTPUT_TILES, output.dtype(), plan.output_depth * plan.write_batch_tiles, cores));
    desc.cbs.push_back(make_cb(cb::ROW_MEAN, DataType::FLOAT32, detail::kExactStatsPages, cores));
    if ((has_weight || has_bias) && !whole_tiles) {
        desc.cbs.push_back(make_cb(
            cb::AFFINE_PACKED,
            affine_dtype,
            tt::div_up(plan.block_width_tiles, detail::kExactAffineTilesPerPacked),
            cores));
    }
    if (plan.emit_statistics) {
        desc.cbs.push_back(make_cb(cb::STATISTICS_OUT, DataType::FLOAT32, plan.statistics_out_pages, cores));
    }
    if (has_weight) {
        desc.cbs.push_back(make_cb(cb::WEIGHT, weight->dtype(), plan.block_width_tiles, cores));
    }
    if (has_bias) {
        desc.cbs.push_back(make_cb(cb::BIAS, bias->dtype(), plan.block_width_tiles, cores));
    }
    if (!one_input_ring) {
        // Rings of different sizes on disjoint cores, behind every CB above: those keep their one address on all the
        // split's cores (the writer's exchange writes into the peers' cb_gather at its own cb_gather address), and the
        // rings start at the same address everywhere, whatever order the allocator meets them in.
        const auto ranges_of = [](const std::vector<CoreCoord>& ring_cores) {
            return CoreRangeSet(ttsl::Span<const CoreCoord>(ring_cores)).merge_ranges();
        };
        if (!shared_ring_cores.empty()) {
            desc.cbs.push_back(make_cb(cb::INPUT_TILES, dtype, shared_ring_pages, ranges_of(shared_ring_cores)));
        }
        for (const auto& [width_tiles, ring_cores] : own_ring_cores) {
            desc.cbs.push_back(make_cb(cb::INPUT_TILES, dtype, input_ring_pages(width_tiles), ranges_of(ring_cores)));
        }
    }

    // ---- semaphores: read waves, then the split's exchange counter, then the affine multicast ----
    const bool read_waves = plan.read_waves > 1;
    const uint32_t wave_semaphore = read_waves ? take_semaphore(desc, first_core, cores) : 0u;
    const uint32_t split_semaphore = split_rows ? take_semaphore(desc, first_core, cores) : 0u;

    // ---- per-core arguments (by core index of the work split) ----
    const auto& work = plan.cores;
    const auto reader_core_args = [&](uint32_t i) {
        const detail::CoreWork& w = work[i];
        const uint32_t width_tiles = plan.variants.at(w.variant).width_tiles;
        std::vector<uint32_t> a(read_waves ? lnargs::reader_rt::WAVE_COUNT : lnargs::reader_rt::BASE_COUNT, 0u);
        a[lnargs::reader_rt::FIRST_TILE_ROW] = w.first_tile_row;
        a[lnargs::reader_rt::TILE_ROWS] = w.tile_rows;
        a[lnargs::reader_rt::AFFINE_ROTATION] = plan.affine_broadcast ? 0u : i % width_tiles;
        a[lnargs::reader_rt::FIRST_WIDTH_TILE] = w.first_width_tile;
        if (read_waves) {
            const auto n = static_cast<uint32_t>(work.size());
            const bool waits = i % plan.read_waves != 0;
            const bool signals = (i + 1) % plan.read_waves != 0 && i + 1 < n;
            const CoreCoord successor = device->worker_core_from_logical_core(signals ? work[i + 1].core : w.core);
            a[lnargs::reader_rt::WAVE_WAITS] = waits ? 1u : 0u;
            a[lnargs::reader_rt::WAVE_SIGNALS] = signals ? 1u : 0u;
            a[lnargs::reader_rt::WAVE_NEXT_X] = successor.x;
            a[lnargs::reader_rt::WAVE_NEXT_Y] = successor.y;
        }
        return a;
    };
    const auto writer_core_args = [&](uint32_t i) {
        const detail::CoreWork& w = work[i];
        const uint32_t width_tiles = plan.variants.at(w.variant).width_tiles;
        std::vector<uint32_t> a(lnargs::writer_rt::PEERS, 0u);
        a[lnargs::writer_rt::FIRST_TILE_ROW] = w.first_tile_row;
        a[lnargs::writer_rt::TILE_ROWS] = w.tile_rows;
        a[lnargs::writer_rt::AFFINE_ROTATION] = plan.affine_broadcast ? 0u : i % width_tiles;
        a[lnargs::writer_rt::FIRST_WIDTH_TILE] = w.first_width_tile;
        a[lnargs::writer_rt::MEMBER] = w.member;
        if (split_rows) {
            for (uint32_t m = 0; m < plan.exact_split; ++m) {
                const CoreCoord peer =
                    device->worker_core_from_logical_core(work.at((w.group * plan.exact_split) + m).core);
                a.push_back(peer.x);
                a.push_back(peer.y);
            }
        }
        return a;
    };
    const auto compute_core_args = [&](uint32_t i) {
        const detail::CoreWork& w = work[i];
        std::vector<uint32_t> a(lnargs::compute_rt::COUNT, 0u);
        a[lnargs::compute_rt::TILE_ROWS] = w.tile_rows;
        a[lnargs::compute_rt::FIRST_TILE_ROW] = w.first_tile_row;
        a[lnargs::compute_rt::IS_INJECTOR] = i == detail::kAffineInjectorIndex ? 1u : 0u;
        return a;
    };

    // ---- compile-time arguments per variant ----
    const auto reader_ct_args = [&](const detail::KernelVariant& v) {
        std::vector<uint32_t> a(lnargs::reader_ct::COUNT, 0u);
        a[lnargs::reader_ct::BLOCK_HEIGHT] = plan.block_height;
        a[lnargs::reader_ct::BLOCK_WIDTH_TILES] = v.width_tiles;
        a[lnargs::reader_ct::READ_BATCH_TILES] = plan.read_batch_tiles;
        a[lnargs::reader_ct::HAS_WEIGHT] = (has_weight && !plan.affine_broadcast) ? 1u : 0u;
        a[lnargs::reader_ct::HAS_BIAS] = (has_bias && !plan.affine_broadcast) ? 1u : 0u;
        a[lnargs::reader_ct::INPUT_ROW_STRIDE] = v.width_tiles;
        a[lnargs::reader_ct::IMAGE_HEIGHT] = plan.height;
        a[lnargs::reader_ct::TENSOR_WIDTH_TILES] = plan.tensor_width_tiles;
        a[lnargs::reader_ct::READ_TRID_DEPTH] = 1;
        a[lnargs::reader_ct::INPUT_PUSH_TILES] = detail::input_push_tiles_for(plan, v.width_tiles);
        a[lnargs::reader_ct::READ_WAVES] = read_waves ? 1u : 0u;
        a[lnargs::reader_ct::READ_WAVE_SEM_ID] = wave_semaphore;
        a[lnargs::reader_ct::AFFINE_WHOLE_TILES] = whole_tiles ? 1u : 0u;
        TensorAccessorArgs(input.buffer()).append_to(a);
        TensorAccessorArgs(optional_buffer(weight)).append_to(a);
        TensorAccessorArgs(optional_buffer(bias)).append_to(a);
        TensorAccessorArgs(static_cast<const Buffer*>(nullptr)).append_to(a);  // residual: never present
        return a;
    };
    const auto writer_ct_args = [&](const detail::KernelVariant& v) {
        std::vector<uint32_t> a(lnargs::writer_ct::COUNT, 0u);
        a[lnargs::writer_ct::BLOCK_WIDTH_TILES] = v.width_tiles;
        a[lnargs::writer_ct::WRITE_BATCH_TILES] = plan.write_batch_tiles;
        a[lnargs::writer_ct::HAS_WEIGHT] = (has_weight && plan.affine_broadcast) ? 1u : 0u;
        a[lnargs::writer_ct::HAS_BIAS] = (has_bias && plan.affine_broadcast) ? 1u : 0u;
        a[lnargs::writer_ct::IMAGE_HEIGHT] = plan.height;
        a[lnargs::writer_ct::EMIT_STATISTICS] = v.emits_statistics ? 1u : 0u;
        a[lnargs::writer_ct::AFFINE_WHOLE_TILES] = whole_tiles ? 1u : 0u;
        a[lnargs::writer_ct::SPLIT_GROUP] = plan.exact_split;
        a[lnargs::writer_ct::SPLIT_DEPTH] = detail::kExactSplitDepth;
        a[lnargs::writer_ct::SPLIT_SEMAPHORE_ID] = split_semaphore;
        a[lnargs::writer_ct::TENSOR_WIDTH_TILES] = plan.tensor_width_tiles;
        a[lnargs::writer_ct::PACKED_AFFINE_BROADCAST] = plan.packed_affine_broadcast ? 1u : 0u;
        TensorAccessorArgs(output.buffer()).append_to(a);
        TensorAccessorArgs(optional_buffer(weight)).append_to(a);
        TensorAccessorArgs(optional_buffer(bias)).append_to(a);
        TensorAccessorArgs(plan.emit_statistics ? optional_buffer(mean) : nullptr).append_to(a);
        return a;
    };
    const auto compute_ct_args = [&](const detail::KernelVariant& v) {
        const bool ring_aligned = v.width_tiles == plan.block_width_tiles;
        std::vector<uint32_t> a(lnargs::compute_ct::COUNT, 0u);
        a[lnargs::compute_ct::BLOCK_HEIGHT] = plan.block_height;
        a[lnargs::compute_ct::BLOCK_WIDTH_TILES] = v.width_tiles;
        a[lnargs::compute_ct::HAS_WEIGHT] = has_weight ? 1u : 0u;
        a[lnargs::compute_ct::HAS_BIAS] = has_bias ? 1u : 0u;
        a[lnargs::compute_ct::PARTIAL_WIDTH] = v.partial_width;
        a[lnargs::compute_ct::LOGICAL_WIDTH] = v.elements;
        a[lnargs::compute_ct::EXACT_INPUT] = plan.exact_input ? 1u : 0u;
        a[lnargs::compute_ct::INPUT_ROW_STRIDE] = v.width_tiles;
        a[lnargs::compute_ct::GROUP_SIZE] = 1;
        a[lnargs::compute_ct::AFFINE_ROUND_TRIP] = has_bias ? 1u : 0u;
        a[lnargs::compute_ct::STAT_COLUMN_SCOPE] = 1;
        a[lnargs::compute_ct::CHAIN_BLOCK_TILES] = 1;
        a[lnargs::compute_ct::MEAN_STREAMED] = detail::input_push_tiles_for(plan, v.width_tiles) != 0 ? 1u : 0u;
        a[lnargs::compute_ct::MEAN_ACCUMULATE_TILES] = detail::kMeanAccumulateTiles;
        a[lnargs::compute_ct::PACKED_GATHER] =
            (plan.block_height > 1 && plan.block_height <= tt::constants::TILE_HEIGHT) ? 1u : 0u;
        a[lnargs::compute_ct::SHARE_LO_DIRECT] = 1;
        a[lnargs::compute_ct::CENTER_MODE] = plan.exact_input ? kCenterExact : 0u;
        a[lnargs::compute_ct::CENTER_WINDOW_TILES] = ring_aligned ? detail::kCenterWindowTiles : 1u;
        a[lnargs::compute_ct::STAT_WINDOW_TILES] = 1;
        a[lnargs::compute_ct::PASS_WINDOW_TILES] = ring_aligned ? detail::kPassWindowTiles : 1u;
        a[lnargs::compute_ct::OUTPUT_WINDOW_TILES] =
            ring_aligned ? output_window_tiles_for(plan, v.width_tiles, has_bias) : 1u;
        a[lnargs::compute_ct::STAT_VIEWS] = 1;
        a[lnargs::compute_ct::BLOCK_UNPACK] = 1;
        a[lnargs::compute_ct::TRUNCATED_INTAKES] = plan.truncated_intakes;
        a[lnargs::compute_ct::EXACT_STATISTICS] = 1;
        a[lnargs::compute_ct::EXACT_NORMALIZE_WINDOW] = plan.exact_normalize_window;
        a[lnargs::compute_ct::EMIT_STATISTICS] = v.emits_statistics ? 1u : 0u;
        a[lnargs::compute_ct::IMAGE_HEIGHT] = plan.height;
        a[lnargs::compute_ct::GROUP_WIDTH_TILES] = plan.group_width_tiles;
        if (split_rows) {
            const uint32_t body = plan.block_width_tiles * tt::constants::TILE_WIDTH;
            a[lnargs::compute_ct::EXACT_SPLIT] = plan.exact_split;
            a[lnargs::compute_ct::SPLIT_COUNT] = plan.width;
            a[lnargs::compute_ct::SPLIT_BODY_COUNT] = body;
            a[lnargs::compute_ct::SPLIT_LAST_COUNT] = plan.width - ((plan.exact_split - 1) * body);
        } else {
            a[lnargs::compute_ct::EXACT_SPLIT] = 1;
        }
        a[lnargs::compute_ct::PACKED_AFFINE_BROADCAST] = plan.packed_affine_broadcast ? 1u : 0u;
        return a;
    };

    // Unpack-to-DEST tags of the compute kernel (unpack_to_dest_cbs + the exact path's affine CBs).
    ComputeConfigDescriptor::UnpackToDestModes unpack_modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    std::vector<uint32_t> tagged = {cb::ROW_MEAN, cb::PARTIAL_EXACT};
    if (plan.exact_input) {
        tagged.insert(
            tagged.end(),
            {cb::INPUT_TILES,
             cb::ROW_TAIL,
             cb::ROW_SUM,
             cb::INPUT_STICKS,
             cb::INPUT_STREAM,
             cb::RESIDUAL_STREAM,
             cb::WEIGHT,
             cb::BIAS,
             cb::AFFINE_PACKED});
    }
    if (split_rows) {
        tagged.push_back(cb::GATHER);
    }
    for (const uint32_t index : tagged) {
        unpack_modes[index] = UnpackToDestMode::UnpackToDestFp32;
    }

    // ---- kernels, in Plan::kernels order (kernel index i of the cached Program is Plan::kernels[i]) ----
    desc.kernels.reserve(plan.kernels.size());
    std::vector<std::vector<size_t>> writers_by_variant(plan.variants.size());
    for (const detail::KernelSlot& slot : plan.kernels) {
        const detail::KernelVariant& v = plan.variants.at(slot.variant);
        KernelDescriptor k;
        k.core_ranges = slot.ranges;
        switch (slot.role) {
            case detail::KernelRole::READER: {
                k.kernel_source = kernel_path("gen_layer_norm_reader.cpp");
                k.compile_time_args = reader_ct_args(v);
                for (const uint32_t i : slot.core_indices) {
                    k.runtime_args.emplace_back(work[i].core, reader_core_args(i));
                }
                k.emplace_common_runtime_args(
                    {input.buffer(), optional_buffer(weight), optional_buffer(bias), static_cast<Buffer*>(nullptr)});
                TT_FATAL(
                    k.common_runtime_args.size() == lnargs::reader_common::COUNT,
                    "aten_layer_norm: reader common args out of sync with aten_layer_norm_args.hpp");
                if (slot.noc_swap) {
                    k.config =
                        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
                } else {
                    k.config = ReaderConfigDescriptor{};
                }
                break;
            }
            case detail::KernelRole::WRITER: {
                k.kernel_source = kernel_path("gen_layer_norm_writer.cpp");
                k.compile_time_args = writer_ct_args(v);
                for (const uint32_t i : slot.core_indices) {
                    k.runtime_args.emplace_back(work[i].core, writer_core_args(i));
                }
                k.emplace_common_runtime_args(
                    {output.buffer(),
                     optional_buffer(weight),
                     optional_buffer(bias),
                     optional_buffer(mean),
                     optional_buffer(rstd)});
                TT_FATAL(
                    k.common_runtime_args.size() == lnargs::writer_common::COUNT,
                    "aten_layer_norm: writer common args out of sync with aten_layer_norm_args.hpp");
                if (slot.noc_swap) {
                    k.config =
                        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
                } else {
                    k.config = WriterConfigDescriptor{};
                }
                writers_by_variant.at(slot.variant).push_back(desc.kernels.size());
                break;
            }
            case detail::KernelRole::COMPUTE: {
                k.kernel_source = kernel_path("gen_layer_norm_compute.cpp");
                k.compile_time_args = compute_ct_args(v);
                for (const uint32_t i : slot.core_indices) {
                    k.runtime_args.emplace_back(work[i].core, compute_core_args(i));
                }
                k.common_runtime_args = {epsilon_bits(attrs.eps)};
                TT_FATAL(
                    k.common_runtime_args.size() == lnargs::compute_common::COUNT,
                    "aten_layer_norm: compute common args out of sync with aten_layer_norm_args.hpp");
                ComputeConfigDescriptor config;
                config.math_fidelity = MathFidelity::HiFi4;
                config.fp32_dest_acc_en = kFp32DestAccEn;
                config.dst_full_sync_en = kDstFullSyncEn;
                config.math_approx_mode = kMathApproxMode;
                config.unpack_to_dest_mode = unpack_modes;
                k.config = config;
                break;
            }
        }
        desc.kernels.push_back(std::move(k));
    }

    // ---- the affine broadcast (writers of each variant), or an absent channel ----
    for (const auto& writer_indices : writers_by_variant) {
        if (writer_indices.empty()) {
            continue;
        }
        if (plan.affine_broadcast) {
            std::vector<std::reference_wrapper<KernelDescriptor>> writers;
            writers.reserve(writer_indices.size());
            for (const size_t index : writer_indices) {
                writers.emplace_back(desc.kernels[index]);
            }
            const auto first_id = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
            TT_FATAL(first_id.has_value(), "aten_layer_norm: no free semaphore id for the affine broadcast");
            const ttnn::kernel_lib::host::Mcast mcast(
                *device,
                ttnn::kernel_lib::host::McastConfig{
                    .noc = NOC::NOC_1, .handshake = false, .data_ready = dataflow_kernel_lib::DataReadySignal::Counter},
                cores,
                cores.num_cores(),
                ttnn::kernel_lib::host::McastExplicitFixedSenderConfig{
                    .senders_per_group = {work.at(detail::kAffineInjectorIndex).core}});
            mcast.attach(desc, kAffineMcastPrefix, writers, *first_id);
        } else {
            for (const size_t index : writer_indices) {
                ttnn::kernel_lib::host::attach_absent_mcast(desc.kernels[index], kAffineMcastPrefix);
            }
        }
    }
    return desc;
}

AtenLayerNormMeshWorkloadFactory::cached_mesh_workload_t AtenLayerNormMeshWorkloadFactory::create_mesh_workload(
    const AtenLayerNormParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const AtenLayerNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs) {
    // One program per range of the tensors' coordinates, as the descriptor adapter built them (create_descriptor
    // takes no coordinate). Kernel index i of each program is Plan::kernels[i], so the plan names each kernel's role.
    const detail::Plan& plan = plan_of(attrs, tensor_args);
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    for (const auto& range : tensor_coords.ranges()) {
        Program program{AtenLayerNormProgramFactory::create_descriptor(attrs, tensor_args, outputs)};
        shared_variables_t sv;
        for (KernelHandle kernel = 0; kernel < plan.kernels.size(); ++kernel) {
            RuntimeArgsData& common = GetCommonRuntimeArgs(program, kernel);
            switch (plan.kernels[kernel].role) {
                case detail::KernelRole::COMPUTE:
                    TT_FATAL(
                        common.size() == lnargs::compute_common::COUNT,
                        "aten_layer_norm: compute common args out of sync with aten_layer_norm_args.hpp");
                    sv.compute_common.emplace_back(common);
                    break;
                case detail::KernelRole::READER:
                    TT_FATAL(
                        common.size() == lnargs::reader_common::COUNT,
                        "aten_layer_norm: reader common args out of sync with aten_layer_norm_args.hpp");
                    sv.reader_common.emplace_back(common);
                    break;
                case detail::KernelRole::WRITER:
                    TT_FATAL(
                        common.size() == lnargs::writer_common::COUNT,
                        "aten_layer_norm: writer common args out of sync with aten_layer_norm_args.hpp");
                    sv.writer_common.emplace_back(common);
                    break;
            }
        }
        workload.add_program(range, std::move(program));
        shared_variables.emplace(range, std::move(sv));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void AtenLayerNormMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const AtenLayerNormParams& attrs,
    const AtenLayerNormInputs& tensor_args,
    std::vector<std::optional<Tensor>>& outputs) {
    // The key pins every per-core argument (work split, wave chain, peers) and every compile-time arg; a hit
    // rewrites only the common args: the tensor addresses and epsilon, which the key leaves out. The call's values
    // are read once and go to every kernel of every program, unless the last completed hit wrote exactly these.
    const auto address = [](const std::optional<Tensor>& t) -> uint32_t {
        return t.has_value() ? t->buffer()->address() : 0u;
    };
    const CommonArgValues values{
        .input_addr = tensor_args.input.buffer()->address(),
        .weight_addr = address(tensor_args.weight),
        .bias_addr = address(tensor_args.bias),
        .output_addr = address(outputs.at(output_index::OUT)),
        .mean_addr = address(outputs.at(output_index::MEAN)),
        .rstd_addr = address(outputs.at(output_index::RSTD)),
        .epsilon_bits = epsilon_bits(attrs.eps),
    };
    TT_FATAL(!cached_workload.shared_variables.empty(), "aten_layer_norm: the cached workload holds no program");
    std::optional<CommonArgValues>& applied = cached_workload.shared_variables.begin()->second.applied;
    if (applied == values) {
        return;
    }
    applied.reset();  // before the first write: a throw part-way through leaves no stale match
    for (auto& entry : cached_workload.shared_variables) {
        shared_variables_t& sv = entry.second;
        for (RuntimeArgsData& args : sv.compute_common) {
            args[lnargs::compute_common::EPSILON_BITS] = values.epsilon_bits;
        }
        for (RuntimeArgsData& args : sv.reader_common) {
            args[lnargs::reader_common::INPUT_ADDR] = values.input_addr;
            args[lnargs::reader_common::WEIGHT_ADDR] = values.weight_addr;
            args[lnargs::reader_common::BIAS_ADDR] = values.bias_addr;
        }
        for (RuntimeArgsData& args : sv.writer_common) {
            args[lnargs::writer_common::OUTPUT_ADDR] = values.output_addr;
            args[lnargs::writer_common::WEIGHT_ADDR] = values.weight_addr;
            args[lnargs::writer_common::BIAS_ADDR] = values.bias_addr;
            args[lnargs::writer_common::MEAN_ADDR] = values.mean_addr;
            args[lnargs::writer_common::RSTD_ADDR] = values.rstd_addr;
        }
    }
    applied = values;  // after the last write: only a completed update is recorded
}

}  // namespace ttnn::operations::aten_layer_norm
