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
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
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

namespace names = sparse_dispatch_2d_names;
using tt::DataFormat;
using tt::tt_metal::ProgramDescriptor;

// Keep the source order identical when binding a new program and patching a cached one.
auto sources_of(const SparseDispatch2dInputs& t) {
    return std::array{t.xbuf.buffer(), t.route.buffer(), t.sems.buffer(), t.packed.buffer(), t.arena.buffer()};
}

template <size_t N>
std::array<uint32_t, N> addresses_of(const std::array<tt::tt_metal::Buffer*, N>& sources) {
    std::array<uint32_t, N> out{};
    for (size_t i = 0; i < N; ++i) {
        out[i] = static_cast<uint32_t>(sources[i]->address());
    }
    return out;
}

// Measured Blackhole crossover points in rows per chip. Flush straight streams
// earlier than turns so the next port can forward while the turn streams fill.
struct Batches {
    uint32_t group;
    uint32_t capacity = kManifestBatch;
    uint32_t straight = kManifestBatch;
    uint32_t stage_bytes() const { return lay::kStreamCount * capacity * lay::kEntryBytes; }
};

Batches select_batches(const SparseDispatch2dParams& args, uint32_t rows, wire::PacketPlan packet, size_t payload) {
    constexpr uint32_t medium_rows = 160, long_rows = 320;
    const auto group = args.group;
    const Batches medium{.group = group, .capacity = 32, .straight = 16};
    const Batches large{.group = group, .capacity = 96, .straight = 64};
    if (group < kGroups.back() || payload < large.capacity * lay::kEntryBytes) {
        return {group};
    }
    // Two-link 8x4 torus measurements favor smaller batches for wide rows.
    const auto& plan = args.ports->plan;
    const auto& topo = plan.topo;
    const auto halves = packet.pieces * packet.half_tiles;
    const bool wide = halves > wire::kMaxHalfTiles;
    if (wide && topo.R == 8 && topo.C == 4 && topo.wrap_x && topo.wrap_y && plan.num_links == 2) {
        if (packet.pieces > 1) {
            return rows < medium_rows ? Batches{group} : medium;
        }
        constexpr Batches early{.group = 4, .capacity = 8, .straight = 8};
        const auto threshold = halves == 2 * wire::kMinHalfTiles ? medium_rows : long_rows;
        return rows < threshold ? early : Batches{early.group, medium.capacity, medium.straight};
    }
    if (rows >= long_rows) {
        return large;
    }
    return rows >= medium_rows ? medium : Batches{group};
}

constexpr CoreCoord worker_origin{relay::kOriginX, relay::kOriginY};
constexpr CoreCoord worker_core(uint32_t i) { return {relay::kOriginX + relay::x(i), relay::kOriginY + relay::y(i)}; }

// Ports address remote L1 by arithmetic from one virtual origin. Validate the
// placement once per program before any port can use those addresses.
void validate_worker_grid(const Tensor& arena, const CoreRangeSet& workers, const CoreRangeSet& ports) {
    TT_FATAL(
        arena.memory_config().shard_spec()->grid.contains(workers), "Packed dispatch arena does not cover workers");
    TT_FATAL(!ports.intersects(workers), "Packed dispatch port overlaps worker grid");
    auto* mesh = arena.device();
    const auto origin = mesh->worker_core_from_logical_core(worker_origin);
    for (uint32_t i = 0; i < relay::kWorkers; ++i) {
        const auto v = mesh->worker_core_from_logical_core(worker_core(i));
        TT_FATAL(
            v.x == origin.x + relay::virtual_x_offset(relay::x(i)) && v.y == origin.y + relay::y(i),
            "Packed dispatch worker {} has unexpected virtual coordinates ({}, {})",
            i,
            v.x,
            v.y);
    }
}

// All chip descriptors have the same kernel order. Capture the data-movement
// indices as kernels are added so each one gets the right address fixups.
struct DispatchWorkload {
    ChipPrograms chips;
    size_t reader, sender, land;
};

DispatchWorkload build_workload(const SparseDispatch2dParams& args, const SparseDispatch2dInputs& t) {
    auto* mesh = t.xbuf.device();
    const auto& plan = args.ports->plan;
    const auto& port_cores = args.ports->cores;
    const auto& topo = plan.topo;
    const uint32_t N = topo.num_chips();
    const uint32_t S = t.xbuf.logical_shape()[-2];
    const auto [input_buf, plan_buf, sems_buf, out_buf, arena_buf] = sources_of(t);
    const uint32_t row_bytes = input_buf->aligned_page_size();
    const uint32_t packed_bytes = out_buf->aligned_page_size();
    const uint32_t plan_bytes = plan_buf->aligned_page_size();
    const auto rows = wire::rows_per_pass(N, S);
    const auto ml = manifest_layout(topo.R, topo.C, topo.wrap_x, topo.wrap_y, rows);
    const uint32_t ring_offs = lay::pack_ring_offsets(ml.ring1_offset, ml.ring2_offset);
    const auto virt = [&](const CoreCoord& c) { return mesh->worker_core_from_logical_core(c); };
    // Port kernels run idle on cells used only by another chip. Exclude the entire union from staging.
    const auto port_cells = port_cell_ranges(port_cores);
    const CoreRangeSet port_set(port_cells);
    const CoreRangeSet workers(
        CoreRange(worker_origin, {relay::kOriginX + relay::kWidth - 1, relay::kOriginY + relay::kHeight - 1}));
    const auto payload = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    TT_FATAL(mesh->arch() == tt::ARCH::BLACKHOLE, "Packed dispatch requires Blackhole");
    const auto encoded = wire::packet_plan(row_bytes, payload);
    const uint32_t space = arena_buf->aligned_size_per_bank();
    auto batch = select_batches(args, rows, encoded, payload);
    const auto geometry = wire::plan(N, rows, encoded);

    validate_worker_grid(t.arena, workers, port_set);
    TT_FATAL(
        geometry.waves <= wire::kMaxWaves && geometry.pages() <= wire::kMaxPages,
        "Packed dispatch needs {} waves and {} landing pages per worker, limits are {} and {}",
        geometry.waves,
        geometry.pages(),
        wire::kMaxWaves,
        wire::kMaxPages);
    // All chips share the same program layout. Only the wiring and runtime arguments vary.
    ProgramDescriptor common;
    const auto alignment = tt::tt_metal::experimental::get_device_properties(*mesh).dram_alignment();
    uint32_t offset = 0;
    const auto add_cb = [&](const CoreRangeSet& cores,
                            uint8_t id,
                            uint32_t bytes,
                            uint32_t page = 0,
                            DataFormat format = DataFormat::UInt32) {
        common.cbs.push_back(tt::tt_metal::CBDescriptor{
            .total_size = bytes,
            .core_ranges = cores,
            .format_descriptors = {tt::tt_metal::CBFormatDescriptor{
                .buffer_index = id, .data_format = format, .page_size = page ? page : bytes}},
            .buffer = arena_buf,
            .address_offset = offset});
        offset += tt::round_up(bytes, alignment);
    };

    // The manifest stays at the base. Flash F1 has room for four narrow groups,
    // allowing the reader to overlap two transactions with the sender. Retain
    // the normal double buffer when the caller supplies a smaller arena.
    add_cb(port_set, CB_MANIFEST, ml.total_entries * lay::kEntryBytes);
    const bool flash = N == 16 && topo.R == 4 && topo.C == 4 && topo.wrap_x && !topo.wrap_y && plan.num_links == 2 &&
                       S == 160 && encoded.half_tiles == 3 && encoded.pieces == 1 && batch.group == kGroups.back() &&
                       payload == 7232;
    uint32_t buffered_groups = 2;
    if (flash) {
        const Batches early{.group = batch.group};
        const auto required = offset + tt::round_up(4 * batch.group * packed_bytes, alignment) +
                              tt::round_up(4 * batch.group * lay::kEntryBytes, alignment) +
                              tt::round_up(plan_bytes, alignment) + tt::round_up(early.stage_bytes(), alignment) +
                              tt::round_up(ARGS_BYTES, alignment);
        if (required <= space) {
            buffered_groups = 4;
            batch = early;
        }
    }
    const auto buffered_rows = buffered_groups * batch.group;
    add_cb(port_set, CB_ROWS, buffered_rows * packed_bytes, packed_bytes);
    add_cb(port_set, CB_META, buffered_rows * lay::kEntryBytes, lay::kEntryBytes);
    add_cb(port_set, CB_PLAN, plan_bytes);
    if (offset + tt::round_up(batch.stage_bytes(), alignment) + ARGS_BYTES > space) {
        batch = {batch.group};
    }
    add_cb(port_set, CB_STAGE, batch.stage_bytes());
    add_cb(port_set, CB_ARGS, ARGS_BYTES);
    TT_FATAL(offset <= space, "Packed dispatch needs {} B per port, arena has {} B", offset, space);

    // Worker cores have a separate arena. Ports address incoming and encoded pages in this order.
    offset = 0;
    add_cb(workers, CB_INCOMING, geometry.incoming_bytes(), wire::kBfpTile, DataFormat::Bfp8_b);
    add_cb(workers, CB_ENCODED, geometry.encoded_bytes(), wire::kBfpTile, DataFormat::Bfp8_b);
    add_cb(workers, CB_INPUT, geometry.input_bytes(), wire::kTileBytes, DataFormat::Float16_b);
    add_cb(workers, CB_ARGS, ARGS_BYTES);
    TT_FATAL(offset <= space, "Packed dispatch needs {} B per worker, arena has {} B", offset, space);

    // Both ports use the same span tables. The positional tensor accessors follow the tables.
    const auto span = span_subs(topo.R, topo.C, topo.wrap_x, topo.wrap_y);
    KernelDescriptor::CompileTimeArgs span_ct;
    span_ct.insert(span_ct.end(), span.xring.begin(), span.xring.end());
    span_ct.insert(span_ct.end(), span.yring.begin(), span.yring.end());
    const auto origin = virt(worker_origin);
    KernelDescriptor::NamedCompileTimeArgs shared_args{
        {names::kMeshRows, topo.R},
        {names::kMeshColumns, topo.C},
        {names::kRowsPerChip, S},
        {names::kRowBytes, row_bytes},
        {names::kPayloadBytes, static_cast<uint32_t>(payload)},
        {names::kWorkerX, static_cast<uint32_t>(origin.x)},
        {names::kWorkerY, static_cast<uint32_t>(origin.y)}};

    // Reserve counter IDs before fabric setup. Reset them on each trace replay.
    const auto counter_cores = port_set.merge(workers);
    for (const auto* name : {names::kRelaySem, names::kRelayReadSem, names::kWaveSem, names::kWaveReadSem}) {
        const auto id = static_cast<uint32_t>(common.semaphores.size());
        shared_args.emplace_back(name, id);
        common.semaphores.push_back(
            tt::tt_metal::SemaphoreDescriptor{.id = id, .core_ranges = counter_cores, .initial_value = 0});
    }
    shared_args.insert(
        shared_args.end(),
        {{names::kXHops, axis_hops(topo.C, topo.wrap_x, span.xring)},
         {names::kYHops, axis_hops(topo.R, topo.wrap_y, span.yring)},
         {names::kRouteWords, route_words(N)},
         {names::kWrapX, span.wrap_x},
         {names::kWrapY, span.wrap_y}});
    auto port_args = shared_args;
    port_args.insert(
        port_args.end(),
        {{names::kManifestCb, CB_MANIFEST},
         {names::kRowsCb, CB_ROWS},
         {names::kMetaCb, CB_META},
         {names::kGroup, batch.group}});
    auto reader_args = port_args;
    reader_args.emplace_back(names::kBufferedGroups, buffered_groups);
    reader_args.insert(reader_args.end(), {{names::kPlanCb, CB_PLAN}, {names::kPlanBytes, plan_bytes}});
    port_args.insert(
        port_args.end(),
        {{names::kStageCb, CB_STAGE},
         {names::kManifestBatch, batch.capacity},
         {names::kStraightBatch, batch.straight}});
    shared_args.insert(
        shared_args.end(),
        {{names::kIncomingCb, CB_INCOMING}, {names::kInputCb, CB_INPUT}, {names::kEncodedCb, CB_ENCODED}});
    auto land_ct = span_ct;
    tt::tt_metal::TensorAccessorArgs(input_buf).append_to(land_ct);
    tt::tt_metal::TensorAccessorArgs(out_buf).append_to(land_ct);
    auto reader_ct = span_ct;
    tt::tt_metal::TensorAccessorArgs(plan_buf).append_to(reader_ct);

    const auto add_kernel = [&](const char* path,
                                const CoreRangeSet& cores,
                                KernelDescriptor::CompileTimeArgs ct,
                                KernelDescriptor::NamedCompileTimeArgs named,
                                KernelDescriptor::ConfigDescriptor config) {
        auto& kernel = common.kernels.emplace_back();
        kernel.kernel_source = std::string(KERNEL_DIR) + path;
        kernel.core_ranges = cores;
        kernel.compile_time_args = std::move(ct);
        kernel.named_compile_time_args = std::move(named);
        kernel.config = std::move(config);
        return common.kernels.size() - 1;
    };
    using tt::tt_metal::DataMovementConfigDescriptor;
    using tt::tt_metal::DataMovementProcessor;
    using tt::tt_metal::NOC;
    DispatchWorkload result{};
    result.reader = add_kernel(
        "dataflow/sparse_dispatch_2d_port_reader.cpp",
        port_set,
        std::move(reader_ct),
        std::move(reader_args),
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0});
    result.sender = add_kernel(
        "dataflow/sparse_dispatch_2d_port_writer.cpp",
        port_set,
        std::move(span_ct),
        std::move(port_args),
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1});
    for (const auto& d : tt::tt_metal::internal::get_fabric_kernel_defines(tt::tt_fabric::FabricApiType::Mesh)) {
        common.kernels[result.sender].defines.push_back(d);
    }
    result.land = add_kernel(
        "dataflow/sparse_dispatch_2d_land.cpp",
        workers,
        std::move(land_ct),
        shared_args,
        DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = NOC::NOC_0,
            .noc_mode = tt::tt_metal::NOC_MODE::DM_DYNAMIC_NOC});
    add_kernel(
        "compute/sparse_dispatch_2d_codec.cpp",
        workers,
        {},
        std::move(shared_args),
        tt::tt_metal::ComputeConfigDescriptor{});

    const auto node = [&](ChipCoord ch) { return mesh->get_fabric_node_id(mesh_coord(ch, plan.topo)); };

    result.chips.reserve(plan.chips.size());
    for (const auto& [chip, ports] : plan.chips) {
        auto desc = common;
        auto& reader = desc.kernels[result.reader];
        auto& sender = desc.kernels[result.sender];
        const auto src_node = node(chip);
        const auto set_reader = [&](CoreCoord core, uint32_t dir, uint32_t link = 0, uint32_t mask = 0) {
            reader.emplace_runtime_args(core, {plan_buf, sems_buf, ring_offs, mask, chip.r, chip.c, dir, link});
        };
        // The port map is ordered by chip, direction and link.
        auto it = port_cores.lower_bound({chip, kDirs.front()});
        for (; it != port_cores.end() && it->first.chip == chip; ++it) {
            const auto& [key, core] = *it;
            const auto d = key.dir;
            const auto li = key.link_index;
            const auto& port = *ports[static_cast<size_t>(d)];
            const auto w = wiring(plan, chip, d);
            set_reader(core, static_cast<uint32_t>(d), li, w.ring_mask);

            const ChipCoord peer = port.peer;
            const auto ready = virt(port_cores.at(PortKey{.chip = peer, .dir = opposite(d), .link_index = li}));
            const auto pn = node(peer);
            // the sender's args after words, in lay::sender_arg order from kReadyX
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
                    tail.insert(tail.end(), lay::sender_arg::kStreamWords, 0u);
                }
            }
            tail.insert(tail.end(), {peer.r, peer.c, static_cast<uint32_t>(d)});
            // (sems, then the tail: where the kernel reads the fabric connection's args)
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
            sd.push_back(sems_buf);
            sd.append(tail);
            sender.emplace_runtime_args(core, sd);
        }
        const auto active_ports = static_cast<uint32_t>(reader.runtime_args.size());
        TT_FATAL(active_ports != 0, "Packed dispatch chip ({}, {}) has no port", chip.r, chip.c);
        // A cell used only on other chips must return before accessing the fabric.
        for (const auto& cell : port_cells) {
            const auto& core = cell.start_coord;
            if (std::ranges::none_of(reader.runtime_args, [&](const auto& entry) { return entry.first == core; })) {
                set_reader(core, lay::kIdlePort);
                sender.emplace_runtime_args(core, {sems_buf, lay::kIdlePort});
            }
        }
        auto& land = desc.kernels[result.land];
        for (uint32_t i = 0; i < relay::kWorkers; ++i) {
            land.emplace_runtime_args(worker_core(i), {input_buf, out_buf, i, topo.index(chip), active_ports});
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
    bind_args(land, 0);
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
            .arena_cbs = arena_backed_cbs(program, desc, t.arena.buffer())}};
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
        write_program_addresses(program, sv.addresses, addresses, t.arena.buffer());
    }
}

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
