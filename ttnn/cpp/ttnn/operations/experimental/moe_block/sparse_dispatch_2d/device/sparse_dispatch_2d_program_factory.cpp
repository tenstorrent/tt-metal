// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d_program_factory.hpp"
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <internal/fabric.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include <tt_stl/assert.hpp>

#include "kernels/sparse_dispatch_2d_layout.hpp"
#include "kernels/sparse_dispatch_2d_names.hpp"
#include "sparse_dispatch_2d_plan.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

namespace sparse_dispatch_2d_detail {

using tt::tt_metal::KernelDescriptor;
namespace lay = sparse_dispatch_2d_layout;
namespace relay = lay::relay;
namespace wire = lay::codec;

constexpr const char* KERNEL_DIR = "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/";

// The mesh constants the kernels' common header reads (sparse_dispatch_2d_common.hpp), as named compile-time args.
KernelDescriptor::NamedCompileTimeArgs mesh_named_args(const MeshTopology& topo, uint32_t S, const SpanTables& span) {
    namespace names = sparse_dispatch_2d_names;
    return {
        {names::kMeshRows, topo.R},
        {names::kMeshColumns, topo.C},
        {names::kRowsPerChip, S},
        {names::kXHops, axis_hops(topo.C, topo.wrap_x, span.xring)},
        {names::kYHops, axis_hops(topo.R, topo.wrap_y, span.yring)},
        {names::kRouteWords, route_words(topo.num_chips())},
        {names::kWrapX, span.wrap_x ? 1u : 0u},
        {names::kWrapY, span.wrap_y ? 1u : 0u},
    };
}

// A CB of `size` bytes; its page is the whole CB unless `page_size` says otherwise.
tt::tt_metal::CBDescriptor cb(
    uint8_t index, uint32_t size, tt::DataFormat fmt, const CoreRangeSet& cores, uint32_t page_size = 0) {
    return tt::tt_metal::CBDescriptor{
        .total_size = size,
        .core_ranges = cores,
        .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
            .buffer_index = index, .data_format = fmt, .page_size = page_size != 0 ? page_size : size}},
    };
}

// The buffers the runtime args address, by source (common/args_table.hpp; nullptr: absent). The arena's is last.
constexpr size_t kArenaSource = 3;
std::array<tt::tt_metal::Buffer*, 4> sources_of(const SparseDispatch2dInputs& t) {
    return {t.xbuf.buffer(), t.route.buffer(), t.sems.buffer(), t.arena ? t.arena->buffer() : nullptr};
}

// The sources' addresses (0: absent).
std::array<uint32_t, 4> addresses_of(const std::array<tt::tt_metal::Buffer*, 4>& sources) {
    std::array<uint32_t, 4> out{};
    for (size_t i = 0; i < sources.size(); ++i) {
        out[i] = sources[i] != nullptr ? static_cast<uint32_t>(sources[i]->address()) : 0u;
    }
    return out;
}

// Measured Blackhole crossover points in rows per chip. Flush continuations
// earlier than turns so the next port can forward while the turn streams fill.
constexpr uint32_t kMediumRows = 160, kLongRows = 320;
struct ManifestBatch {
    uint32_t capacity;
    uint32_t straight;
};
constexpr ManifestBatch kDefaultBatch{kManifestBatch, kManifestBatch};
constexpr ManifestBatch kEarlyBatch{8, 8}, kMediumBatch{32, 16}, kLongBatch{96, 64};

struct Batches {
    uint32_t group;
    ManifestBatch manifest;
};

// Only the two-link 8x4 torus uses the wide-row tuning. Keep the block's group cap
// and the default stage size when the arena or payload cannot support larger batches.
Batches select_batches(
    const SparseDispatch2dParams& args,
    uint32_t rows,
    wire::PacketPlan encoded,
    uint32_t raw_packets,
    size_t payload,
    DataType dtype) {
    if (args.group < kGroups.back() || payload < kLongBatch.capacity * lay::kEntryBytes) {
        return {args.group, kDefaultBatch};
    }
    const auto& plan = args.ports->plan;
    const auto& topo = plan.topo;
    const bool wide = dtype == DataType::BFLOAT16 && topo.R == 8 && topo.C == 4 && topo.wrap_x && topo.wrap_y &&
                      plan.num_links == 2 && encoded.pieces * encoded.half_tiles > wire::kMaxHalfTiles && args.pack == 1;
    if (!wide) {
        return {args.group, rows >= kLongRows ? kLongBatch : rows >= kMediumRows ? kMediumBatch : kDefaultBatch};
    }
    // Keep split packets moving even on long streams. The larger group feeds both packets.
    if (raw_packets > 1) {
        return {args.group, rows < kMediumRows ? kDefaultBatch : kMediumBatch};
    }
    // The shortest two-piece rows switch batches at 160 rows/chip. Wider rows switch at 320.
    const auto threshold = encoded.pieces * encoded.half_tiles == 2 * wire::kMinHalfTiles ? kMediumRows : kLongRows;
    return {4, rows < threshold ? kEarlyBatch : kMediumBatch};
}

constexpr CoreCoord worker_origin{relay::kOriginX, relay::kOriginY};
constexpr CoreCoord worker_core(uint32_t i) { return {relay::kOriginX + relay::x(i), relay::kOriginY + relay::y(i)}; }

// Ports address remote L1 by arithmetic from one virtual origin. Validate the
// placement once per program before any port can use those addresses.
const char* worker_grid_issue(const Tensor& arena, const CoreRangeSet& workers, const CoreRangeSet& ports) {
    if (!arena.memory_config().shard_spec()->grid.contains(workers)) {
        return "arena does not cover worker grid";
    }
    if (ports.intersects(workers)) {
        return "port overlaps worker grid";
    }
    auto* mesh = arena.device();
    const auto origin = mesh->worker_core_from_logical_core(worker_origin);
    for (uint32_t i = 0; i < relay::kWorkers; ++i) {
        const auto v = mesh->worker_core_from_logical_core(worker_core(i));
        if (v.x != origin.x + relay::virtual_x_offset(relay::x(i)) || v.y != origin.y + relay::y(i)) {
            return "unexpected virtual worker coordinates";
        }
    }
    return nullptr;
}

// All chip descriptors have the same kernel order. Capture the data-movement
// indices when adding kernels so that optional workers get the right address fixups.
struct DispatchWorkload {
    ChipPrograms chips;
    size_t reader, sender;
    std::optional<size_t> land;
};

DispatchWorkload build_workload(const SparseDispatch2dParams& args, const SparseDispatch2dInputs& t) {
    using tt::tt_metal::Buffer;

    auto* mesh = t.xbuf.device();
    const auto& plan = args.ports->plan;
    const auto& port_cores = args.ports->cores;
    const auto& topo = plan.topo;
    const uint32_t N = topo.num_chips();
    const uint32_t RW = route_words(N);
    const uint32_t S = static_cast<uint32_t>(t.route.logical_shape()[-1]) / RW;
    Buffer* out_buf = t.xbuf.buffer();
    Buffer* plan_buf = t.route.buffer();
    Buffer* sems_buf = t.sems.buffer();
    const uint32_t row_bytes = out_buf->aligned_page_size();
    const uint32_t plan_bytes = plan_buf->aligned_page_size();
    const auto ml = manifest_layout(topo.R, topo.C, topo.wrap_x, topo.wrap_y, S);
    const uint32_t ring_offs = lay::pack_ring_offsets(ml.ring1_offset, ml.ring2_offset);
    const auto virt = [&](const CoreCoord& c) { return mesh->worker_core_from_logical_core(c); };
    // Port kernels run idle on cells used only by another chip. Exclude the entire union from staging.
    const auto port_cells = port_cell_ranges(port_cores);
    const CoreRangeSet port_set(port_cells);
    Buffer* arena_buf = t.arena ? t.arena->buffer() : nullptr;
    const CoreRangeSet workers(
        CoreRange(worker_origin, {relay::kOriginX + relay::kWidth - 1, relay::kOriginY + relay::kHeight - 1}));
    const auto payload = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    const uint32_t raw_packets = row_pieces(row_bytes, payload);
    const bool blackhole_arena = arena_buf && mesh->arch() == tt::ARCH::BLACKHOLE;
    const auto encoded = wire::packet_plan(row_bytes, payload);
    const uint32_t space = arena_buf ? arena_buf->aligned_size_per_bank() : 0;
    auto batch = blackhole_arena ? select_batches(args, S, encoded, raw_packets, payload, t.xbuf.dtype())
                                 : Batches{args.group, kDefaultBatch};
    const auto size_for = [&](const Batches& b) {
        return cb_sizes(ml.total_entries, row_bytes, plan_bytes, b.group, b.manifest.capacity);
    };
    auto sizes = size_for(batch);
    if (arena_buf && sizes.arena_bytes() > space) {
        batch.manifest = kDefaultBatch;
        sizes = size_for(batch);
    }
    const auto geometry = wire::plan(N, S, encoded, space > sizes.args ? space - sizes.args : 0);

    // The same sender can carry raw rows when the encoding or placement does not fit.
    const auto raw_reason = [&]() -> const char* {
        if (!args.expert_bfp8) {
            return "exact BF16 required";
        }
        if (!arena_buf) {
            return "no arena";
        }
        if (!blackhole_arena) {
            return "requires Blackhole";
        }
        if (args.pack != 1) {
            return "multiple rows per packet";
        }
        if (t.xbuf.dtype() != DataType::BFLOAT16) {
            return "requires BF16";
        }
        if (!encoded.pieces) {
            return wire::packet_plan(row_bytes, ~0u).pieces ? "fabric payload too small" : "unsupported row width";
        }
        if (!geometry.waves) {
            return S <= relay::kWorkers ? "too few rows for a wave and prefix" : "insufficient worker scratch";
        }
        return worker_grid_issue(*t.arena, workers, port_set);
    }();
    const bool codec = raw_reason == nullptr;
    TT_FATAL(codec && geometry.waves * relay::kWorkers >= S,
             "Packed dispatch requires complete coverage: {} rows, {} waves, {} bytes of L1, {}",
             S, geometry.waves, space, codec ? "worker limit" : raw_reason);
    log_debug(
        tt::LogOp,
        "sparse_dispatch_2d: {} ({}), rows/chip={}, row={} B, payload={} B, arena/core={} B, waves={}",
        codec ? "codec" : "raw",
        codec ? "expert BFP8" : raw_reason,
        S,
        row_bytes,
        payload,
        space,
        codec ? geometry.waves : 0);
    const auto counter_cores = codec ? port_set.merge(workers) : CoreRangeSet{};
    const auto arena_off = sizes.arena_offsets();
    if (arena_buf != nullptr) {
        TT_FATAL(
            space >= sizes.arena_bytes(),
            "sparse_dispatch_2d: the arena holds {} B a core, the dispatch's CBs need {} B",
            space,
            sizes.arena_bytes());
    }
    // a CB at its arena offset (with an arena) or static (without)
    const auto place = [&](tt::tt_metal::CBDescriptor c, uint32_t which) {
        if (arena_buf != nullptr) {
            c.buffer = arena_buf;
            c.address_offset = arena_off[which];
        }
        return c;
    };
    // Both ports use the same span tables. The positional tensor accessors follow the tables.
    const auto span = span_subs(topo.R, topo.C, topo.wrap_x, topo.wrap_y);
    KernelDescriptor::CompileTimeArgs out_ct;
    out_ct.insert(out_ct.end(), span.xring.begin(), span.xring.end());
    out_ct.insert(out_ct.end(), span.yring.begin(), span.yring.end());
    namespace names = sparse_dispatch_2d_names;
    auto mesh_args = mesh_named_args(topo, S, span);
    const auto origin = codec ? virt(worker_origin) : CoreCoord{0, 0};
    mesh_args.insert(
        mesh_args.end(),
        {
            {names::kWaves, codec ? geometry.waves : 0},
            {names::kRowBytes, row_bytes},
            {names::kPayloadBytes, static_cast<uint32_t>(payload)},
            {names::kWorkerX, static_cast<uint32_t>(origin.x)},
            {names::kWorkerY, static_cast<uint32_t>(origin.y)},
        });
    const tt::DataFormat row_fmt = tt::tt_metal::datatype_to_dataformat_converter(t.xbuf.dtype());

    // Semaphore IDs are the indices into this list, reserved before fabric setup.
    constexpr std::array counter_names{names::kRelaySem, names::kRelayReadSem, names::kWaveSem, names::kWaveReadSem};
    for (uint32_t id = 0; id < counter_names.size(); ++id) {
        mesh_args.emplace_back(counter_names[id], id);
    }
    auto port_args = mesh_args;
    auto worker_args = std::move(mesh_args);
    if (codec) {
        worker_args.insert(
            worker_args.end(),
            {{names::kIncomingCb, CB_INCOMING},
             {names::kInputCb, CB_INPUT},
             {names::kEncodedCb, CB_ENCODED}});
    }
    port_args.insert(
        port_args.end(),
        {{names::kManifestCb, CB_MANIFEST},
         {names::kRowsCb, CB_ROWS},
         {names::kMetaCb, CB_META},
         {names::kGroup, batch.group}});
    auto reader_named = port_args;
    reader_named.insert(reader_named.end(), {{names::kPlanCb, CB_PLAN}, {names::kPlanBytes, plan_bytes}});
    auto sender_named = std::move(port_args);
    sender_named.insert(
        sender_named.end(),
        {{names::kStageCb, CB_STAGE},
         {names::kManifestBatch, batch.manifest.capacity},
         {names::kStraightBatch, batch.manifest.straight},
         {names::kRowsPerPacket, args.pack},
         {names::kRawPackets, raw_packets}});
    tt::tt_metal::TensorAccessorArgs(out_buf).append_to(out_ct);
    auto reader_ct = out_ct;
    tt::tt_metal::TensorAccessorArgs(plan_buf).append_to(reader_ct);

    const auto node = [&](ChipCoord ch) { return mesh->get_fabric_node_id(mesh_coord(ch, plan.topo)); };

    DispatchWorkload result{};
    result.chips.reserve(plan.chips.size());
    for (const auto& [chip, ports] : plan.chips) {
        struct Port {
            Dir dir;
            uint32_t li;
            tt::tt_metal::CoreCoord core;
        };
        std::vector<Port> mine;
        for (Dir d : kDirs) {
            const auto& p = ports[static_cast<size_t>(d)];
            if (!p) {
                continue;
            }
            for (uint32_t li = 0; li < p->links.size(); ++li) {
                const auto core = port_cores.at(PortKey{.chip = chip, .dir = d, .link_index = li});
                mine.push_back(Port{d, li, core});
            }
        }
        TT_FATAL(!mine.empty(), "sparse_dispatch_2d: chip ({}, {}) has no port", chip.r, chip.c);

        tt::tt_metal::ProgramDescriptor desc;
        // (the manifest first: at the CB base, the same address on every port core of every chip - remote senders
        // write into it at their own manifest's address)
        // (with an arena: the arena's first CbSizes::arena_bytes() a port core, the manifest at its base)
        desc.cbs.push_back(place(cb(CB_MANIFEST, sizes.manifest, tt::DataFormat::UInt32, port_set), 0));
        desc.cbs.push_back(place(cb(CB_ROWS, sizes.rows, row_fmt, port_set, row_bytes), 1));
        desc.cbs.push_back(place(cb(CB_META, sizes.meta, tt::DataFormat::UInt32, port_set, META_PAGE), 2));
        desc.cbs.push_back(place(cb(CB_PLAN, sizes.plan, tt::DataFormat::UInt32, port_set), 3));
        desc.cbs.push_back(place(cb(CB_STAGE, sizes.stage, tt::DataFormat::UInt32, port_set), 4));
        // (the port kernels' blocks of values, read from the DRAM args table at the kernels' start)
        desc.cbs.push_back(place(cb(CB_ARGS, sizes.args, tt::DataFormat::UInt32, port_set), 5));

        if (codec) {
            // Reset the counters and their readback slots on each trace replay.
            for (uint32_t id = 0; id < counter_names.size(); ++id) {
                desc.semaphores.push_back(
                    tt::tt_metal::SemaphoreDescriptor{.id = id, .core_ranges = counter_cores, .initial_value = 0});
            }
            // Give workers the same arena base as the ports. Encoded pages and
            // incoming slots stay live until all port readers have finished.
            uint32_t offset = 0;
            const auto add = [&](uint8_t id, uint32_t len, uint32_t page, tt::DataFormat format) {
                auto b = cb(id, len, format, workers, page);
                b.buffer = arena_buf;
                b.address_offset = offset;
                offset += len;
                desc.cbs.push_back(std::move(b));
            };
            add(CB_INCOMING, geometry.incoming_bytes(), wire::kBfpTile, tt::DataFormat::Bfp8_b);
            add(CB_ENCODED, geometry.encoded_bytes(), wire::kBfpTile, tt::DataFormat::Bfp8_b);
            add(CB_INPUT, geometry.input_bytes(), wire::kTileBytes, tt::DataFormat::Float16_b);
            TT_FATAL(offset == geometry.scratch_bytes(), "Inconsistent dispatch worker scratch size");
            add(CB_ARGS, sizes.args, sizes.args, tt::DataFormat::UInt32);
        }
        KernelDescriptor reader;
        reader.kernel_source = std::string(KERNEL_DIR) + "dataflow/sparse_dispatch_2d_port_reader.cpp";
        reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
        reader.core_ranges = port_set;
        reader.compile_time_args = reader_ct;
        reader.named_compile_time_args = reader_named;
        // (the sender on NOC1, the NoC the port cores are placed nearest their Ethernet core on; the reader on NOC0)
        reader.config = tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_1, .noc = tt::tt_metal::NOC::NOC_0};

        KernelDescriptor sender;
        sender.kernel_source = std::string(KERNEL_DIR) + "dataflow/sparse_dispatch_2d_port_writer.cpp";
        sender.source_type = KernelDescriptor::SourceType::FILE_PATH;
        sender.core_ranges = port_set;
        sender.compile_time_args = out_ct;
        sender.named_compile_time_args = sender_named;
        // the fabric's kernel defines (FABRIC_2D on a 2D fabric): the writer sends through the public mesh API
        // (tt_metal/fabric/hw/inc/mesh/api.h), which needs them
        for (const auto& d : tt::tt_metal::internal::get_fabric_kernel_defines(tt::tt_fabric::FabricApiType::Mesh)) {
            sender.defines.push_back(d);
        }
        sender.config = tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::NOC_1};

        const auto src_node = node(chip);
        for (const auto& [d, li, core] : mine) {
            const auto& port = *ports[static_cast<size_t>(d)];
            const auto w = wiring(plan, chip, d);

            // the reader's args, in lay::reader_arg order: out, plan, words, then the values from kRingOffsets on
            static_assert(
                lay::reader_arg::kWords == 2 && lay::reader_arg::kRingOffsets == 3 &&
                lay::reader_arg::kLink == lay::reader_arg::kCount - 1 &&
                lay::reader_arg::kLink - lay::reader_arg::kRingOffsets == 5);
            KernelDescriptor::RTArgList rd;
            rd.push_back(out_buf);
            rd.push_back(plan_buf);
            rd.push_back(sems_buf);
            rd.append({ring_offs, w.ring_mask, chip.r, chip.c, static_cast<uint32_t>(d), li});
            reader.emplace_runtime_args(core, rd);

            const ChipCoord peer = port.peer;
            const auto ready = virt(port_cores.at(PortKey{.chip = peer, .dir = opposite(d), .link_index = li}));
            const auto pn = node(peer);
            // the sender's args after out and words, in lay::sender_arg order from kReadyX
            std::vector<uint32_t> tail = {
                static_cast<uint32_t>(ready.x),
                static_cast<uint32_t>(ready.y),
                static_cast<uint32_t>(*pn.mesh_id),
                static_cast<uint32_t>(pn.chip_id),
                ring_offs};
            for (const auto& s : w.streams) {
                if (s.on) {
                    const auto v = virt(port_cores.at(PortKey{.chip = peer, .dir = s.target, .link_index = li}));
                    // (lay::sender_arg kStreamOn, kStreamX, kStreamY, kStreamRing)
                    tail.insert(tail.end(), {s.on, static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y), s.ring});
                } else {
                    tail.insert(tail.end(), {0u, 0u, 0u, 0u});
                }
            }
            tail.insert(tail.end(), {peer.r, peer.c, static_cast<uint32_t>(d)});
            // (out, sems, then the tail: where the kernel reads the fabric connection's args)
            TT_FATAL(
                lay::sender_arg::kReadyX + tail.size() == lay::sender_arg::kFabric,
                "sparse_dispatch_2d: the sender's fabric args start at {}, the kernel reads them at {}",
                lay::sender_arg::kReadyX + tail.size(),
                lay::sender_arg::kFabric);
            std::vector<uint32_t> fabric;
            tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                *mesh, src_node, pn, port.links[li], desc, core, fabric);
            tail.insert(tail.end(), fabric.begin(), fabric.end());

            KernelDescriptor::RTArgList sd;
            sd.push_back(out_buf);
            sd.push_back(sems_buf);
            sd.append(tail);
            sender.emplace_runtime_args(core, sd);
        }
        // (another chip's port core only: idle - sparse_dispatch::IDLE_PORT)
        for (const auto& cell : port_cells) {
            const auto& core = cell.start_coord;
            if (std::ranges::find(mine, core, &Port::core) != mine.end()) {
                continue;
            }
            // (the reader's args from kRingOffsets on: zeros but the direction; the sender's from kReadyX on: the mark)
            std::vector<uint32_t> idle_reader(lay::reader_arg::kCount - lay::reader_arg::kRingOffsets, 0u);
            idle_reader[lay::reader_arg::kDir - lay::reader_arg::kRingOffsets] = lay::kIdlePort;
            KernelDescriptor::RTArgList rd;
            rd.push_back(out_buf);
            rd.push_back(plan_buf);
            rd.push_back(sems_buf);
            rd.append(idle_reader);
            reader.emplace_runtime_args(core, rd);
            KernelDescriptor::RTArgList sd;
            sd.push_back(out_buf);
            sd.push_back(sems_buf);
            sd.append({lay::kIdlePort});
            sender.emplace_runtime_args(core, sd);
        }
        result.reader = desc.kernels.size();
        desc.kernels.push_back(std::move(reader));
        result.sender = desc.kernels.size();
        desc.kernels.push_back(std::move(sender));
        if (codec) {
            KernelDescriptor land;
            land.kernel_source = std::string(KERNEL_DIR) + "dataflow/sparse_dispatch_2d_land.cpp";
            land.source_type = KernelDescriptor::SourceType::FILE_PATH;
            land.core_ranges = workers;
            land.compile_time_args = out_ct;
            land.named_compile_time_args = worker_args;
            land.config = tt::tt_metal::DataMovementConfigDescriptor{
                .processor = tt::tt_metal::DataMovementProcessor::RISCV_1,
                .noc = tt::tt_metal::NOC::NOC_0,
                .noc_mode = tt::tt_metal::NOC_MODE::DM_DYNAMIC_NOC};
            for (uint32_t i = 0; i < relay::kWorkers; i++) {
                KernelDescriptor::RTArgList a;
                // lay::land_arg order: output buffer, worker index, home chip and incoming link count.
                a.push_back(out_buf);
                a.append({i, static_cast<uint32_t>(chip.r * topo.C + chip.c), static_cast<uint32_t>(mine.size())});
                land.emplace_runtime_args(worker_core(i), a);
            }
            result.land = desc.kernels.size();
            desc.kernels.push_back(std::move(land));
            KernelDescriptor compute;
            compute.kernel_source = std::string(KERNEL_DIR) + "compute/sparse_dispatch_2d_codec.cpp";
            compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
            compute.core_ranges = workers;
            compute.named_compile_time_args = worker_args;
            compute.config = tt::tt_metal::ComputeConfigDescriptor{};
            desc.kernels.push_back(std::move(compute));
        }
        result.chips.emplace_back(mesh_coord(chip, topo), std::move(desc));
    }
    return result;
}

}  // namespace sparse_dispatch_2d_detail

SparseDispatch2dProgramFactory::cached_mesh_workload_t SparseDispatch2dProgramFactory::create_mesh_workload(
    const SparseDispatch2dParams& args,
    const ttnn::MeshCoordinateRangeSet& /*tensor_coords*/,
    const SparseDispatch2dInputs& t,
    Tensor& /*output*/) {
    using namespace sparse_dispatch_2d_detail;
    const auto sources = sources_of(t);
    auto& mesh = *t.xbuf.device();
    auto [chips, reader, sender, land] = build_workload(args, t);
    // Move per-chip arguments into DRAM so the mesh shares one program.
    std::vector<ArgsTableKernel> kernels;
    const auto bind_args = [&](size_t index, uint32_t offset) -> ArgsTableKernel& {
        auto& kernel = kernels.emplace_back(
            ArgsTableKernel{.kernel = index, .l1_offset = offset, .bytes = ARGS_KERNEL_BYTES, .block_cb = CB_ARGS});
        fixups_from_buffer_bindings(chips, kernel, sources);
        return kernel;
    };
    bind_args(reader, ARGS_READER_OFF);
    auto& sender_args = bind_args(sender, ARGS_SENDER_OFF);
    // the sender's fabric connection args stay runtime args too (kept: from index 0), opened with build_from_args;
    // their eth channel differs by chip - a per-device runtime arg of the one program
    for (size_t c = 0; c < chips.size(); ++c) {
        for (const auto& [core, a] : chips[c].second.kernels[sender].runtime_args) {
            if (a.size() >= lay::sender_arg::kFabric + lay::kFabricArgs) {
                sender_args.kept[c][{core.x, core.y}] = {lay::sender_arg::kFabric, lay::kFabricArgs};
            }
        }
    }
    // The landing kernel has its own args CB. The compute kernel takes no runtime args.
    if (land) {
        bind_args(*land, 0);
    }
    std::string why;
    const auto table = runtime_args_to_dram(mesh, chips, kernels, addresses_of(sources), 0, why);
    TT_FATAL(table.tables != nullptr, "sparse_dispatch_2d: the port kernels' args to DRAM: {}", why);
    tt::tt_metal::WorkloadDescriptor w;
    w.programs.reserve(chips.size());
    for (auto& [coord, desc] : chips) {
        w.programs.push_back({ttnn::MeshCoordinateRange(coord, coord), std::move(desc)});
    }
    std::string merge_why;
    const auto one = merge_chip_workload(mesh, std::move(w), "sparse_dispatch_2d", &merge_why);
    TT_FATAL(
        one.workload.programs.size() == 1,
        "sparse_dispatch_2d: the chips' programs still differ with their args in DRAM: {}",
        merge_why);
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    const auto& [range, desc] = one.workload.programs.front();
    tt::tt_metal::Program program(mesh, desc);
    shared_variables_t sv{
        .addresses = {
            .tables = table.tables,
            .table_kernels = table_kernels(table, kernels, 0, std::nullopt, 0),
            .args = {},
            .arena_cbs = arena_backed_cbs(program, desc, sources[kArenaSource])}};
    add_chip_program(workload, one, 0, std::move(program));
    shared.emplace(range, std::move(sv));
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void SparseDispatch2dProgramFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const SparseDispatch2dParams& /*args*/,
    const SparseDispatch2dInputs& t,
    Tensor& /*output*/) {
    ZoneScopedN("sparse_dispatch_2d: override (hit)");
    using namespace sparse_dispatch_2d_detail;
    const auto sources = sources_of(t);
    const auto addresses = addresses_of(sources);
    for (auto& [range, sv] : cached.shared_variables) {
        auto& program = cached.workload.get_programs().at(range);
        write_program_addresses(program, sv.addresses, addresses, sources[kArenaSource]);
    }
}

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
