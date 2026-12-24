// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "engram_lookup.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <numeric>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek_prefill {
namespace {
using namespace tt::tt_metal;
using Words = std::vector<uint32_t>;
using Cores = std::vector<CoreCoord>;
using Args = KernelDescriptor::RTArgList;
constexpr uint32_t rows = 8, cols = 4, chips = rows * cols;
constexpr uint32_t tokens = 160, heads = 8, slots = 3 * heads, layers = 2;
constexpr uint32_t row_bytes = 272, page_rows = 64, page_bytes = row_bytes * page_rows;
constexpr uint32_t stride = 320, packet_rows = 13, packet = packet_rows * stride;
constexpr uint32_t prefix = 96, prefix_rows = 104, response_rows = 169;
constexpr uint32_t groups = layers * 2, request_bytes = 704, plan_offset = 8192;
// Four request lists (layer x slot parity), two independently rounded response
// waves per list and a final page for completions, including empty lists.
constexpr uint32_t region = groups + groups * (response_rows / packet_rows) + 1;
constexpr auto kernel_dir =
    "ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/engram_lookup/device/kernels/dataflow/";

void check(const Tensor& t, MeshDevice* mesh, DataType type, const Shape& shape, Layout layout = Layout::ROW_MAJOR) {
    TT_FATAL(
        t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.device() == mesh,
        "Engram buffers must be allocated on the same mesh");
    TT_FATAL(
        t.dtype() == type && t.layout() == layout && t.memory_config() == ttnn::DRAM_MEMORY_CONFIG &&
            t.logical_shape() == shape && t.padded_shape() == shape,
        "Expected unpadded {} {} {} in interleaved DRAM, got {} {} {}",
        shape,
        type,
        layout,
        t.logical_shape(),
        t.dtype(),
        t.layout());
}

CBDescriptor scratch(uint8_t id, const CoreRangeSet& cores, uint32_t bytes, uint32_t depth = 1) {
    return CBDescriptor{
        .total_size = bytes * depth,
        .core_ranges = cores,
        .format_descriptors = {
            {CBFormatDescriptor{.buffer_index = id, .data_format = tt::DataFormat::UInt8, .page_size = bytes}}}};
}

struct Upload {
    struct operation_attributes_t {
        uint32_t offset;
    };
    struct tensor_args_t {
        Tensor source, table;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;
    struct Factory {
        using tensor_return_value_t = Tensor;
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& a, const tensor_args_t& t, Tensor&, const std::optional<MeshCoordinate>&) {
            ProgramDescriptor p;
            KernelDescriptor k;
            k.kernel_source = std::string(kernel_dir) + "upload.cpp";
            k.core_ranges = CoreRangeSet(CoreRange({0, 0}, {7, 1}));
            k.config = DataMovementConfigDescriptor{};
            k.defines = {{"ROW_PAGE", std::to_string(page_bytes) + "u"}};
            TensorAccessorArgs(t.source.mesh_tensor()).append_to(k.compile_time_args);
            TensorAccessorArgs(t.table.mesh_tensor()).append_to(k.compile_time_args);
            const uint32_t n = t.source.logical_shape()[-2];
            for (uint32_t i = 0; i < 16; ++i) {
                Args args;
                args.push_back(t.source.mesh_tensor());
                args.push_back(t.table.mesh_tensor());
                args.append({n * i / 16, n * (i + 1) / 16, a.offset});
                k.emplace_runtime_args({i % 8, i / 8}, args);
            }
            p.cbs.push_back(scratch(0, k.core_ranges, page_bytes + 64));
            p.kernels.push_back(std::move(k));
            return p;
        }
    };
    using program_factory_t = std::variant<Factory>;
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}
    static TensorSpec compute_output_specs(const operation_attributes_t&, const tensor_args_t& t) {
        return t.table.tensor_spec();
    }
    static Tensor create_output_tensors(const operation_attributes_t&, const tensor_args_t& t) { return t.table; }
};

struct Config {
    uint32_t vocab_size, pad_id;
    Words primes;
    std::vector<uint64_t> multipliers;
};
struct Buffers {
    Tensor ids, tail, map, table0, table1, out0, out1;
};

// Owners intersect at most two consecutive slots, and a slot spans at most
// three owners. Thus slot parity and owner modulo three uniquely name lists.
struct Plan {
    std::array<Words, slots> slot_args;
    std::array<uint32_t, chips> routes{};
    std::array<std::bitset<slots>, chips> needed{};
    explicit Plan(const Config& c, const Buffers& t) {
        for (uint32_t q = 0; q < chips; ++q) {
            routes[q] = q;
        }
        for (uint32_t l = 0; l < layers; ++l) {
            const auto first = c.primes.begin() + l * slots;
            auto total = std::accumulate(first, first + slots, uint64_t{0});
            TT_FATAL(total > 0 && total <= UINT32_MAX, "Invalid Engram table length {}", total);
            const uint32_t nc = (total + chips - 1) / chips;
            check(
                l ? t.table1 : t.table0,
                t.ids.device(),
                DataType::INT32,
                Shape({1, 1, (nc + 63) / page_rows, page_bytes / 4}));
            std::array<uint32_t, chips> counts{};
            uint32_t start = 0;
            for (uint32_t s = 0; s < slots; ++s) {
                const uint32_t p = first[s];
                TT_FATAL(p && (start + p - 1) / nc - start / nc < 3, "Invalid Engram slot {} size {}", s, p);
                for (uint32_t q = start / nc; q <= (start + p - 1) / nc; ++q) {
                    TT_FATAL(counts[q] < 2, "Engram owner {} overlaps more than two slots", q);
                    routes[q] |= s << (8 + l * 12 + 5 * counts[q]++);
                    needed[q].set(s);
                }
                auto& words = slot_args[s];
                for (uint32_t i = 0; i < 4; ++i) {
                    const auto m = c.multipliers[4 * l + i];
                    words.push_back(m);
                    words.push_back(m >> 32);
                }
                const auto reciprocal = UINT64_MAX / p;
                words.insert(words.end(), {nc, s, p, uint32_t(reciprocal), uint32_t(reciprocal >> 32), start});
                start += p;
            }
            for (uint32_t q = 0; q < chips; ++q) {
                TT_FATAL(counts[q], "Empty Engram owner {}", q);
                routes[q] |= counts[q] << (6 + l * 12);
            }
        }
    }
};

struct Sender {
    uint32_t neighbor, lane;
    Words peers;
    std::bitset<slots> needed;
};

// Preserve order of first use and alternate the two links. Opposite-row
// ties split by column parity. Send the farthest vertical replies first.
std::vector<Sender> group_peers(uint32_t q, const Plan& plan) {
    std::vector<Sender> result;
    std::array<uint32_t, chips> count{};
    const uint32_t r = q / cols, c = q % cols;
    auto delta = [&](uint32_t d) { return std::pair{(d / cols + rows - r) % rows, (d % cols + cols - c) % cols}; };
    const auto south = ((r + 1) % rows) * cols + c;
    for (uint32_t d = 0; d < chips; ++d) {
        const auto [dy, dx] = delta(d);
        uint32_t hop = q;
        if (dy) {
            const bool forward = 2 * dy < rows || (2 * dy == rows && (c + d % cols) % 2);
            hop = forward ? south : ((r + rows - 1) % rows) * cols + c;
        } else if (dx) {
            hop = r * cols + (c + (2 * dx <= cols ? 1 : cols - 1)) % cols;
        }
        const auto lane = (count[hop]++ % 2) ^ (dy ? r % 2 : 0u);
        auto it = std::find_if(
            result.begin(), result.end(), [&](const Sender& s) { return s.neighbor == hop && s.lane == lane; });
        if (it == result.end()) {
            result.push_back({hop, lane, {}, {}});
            it = result.end() - 1;
        }
        it->peers.push_back(d);
        it->needed |= plan.needed[d];
    }
    for (auto& s : result) {
        std::sort(s.peers.begin(), s.peers.end(), [&](uint32_t a, uint32_t b) {
            return s.neighbor == south ? delta(a) > delta(b) : delta(a) < delta(b);
        });
    }
    return result;
}

KernelDescriptor kernel(
    const std::string& name,
    const Cores& cores,
    Words ct,
    std::initializer_list<const Tensor*> accessors = {},
    uint32_t lane = 0) {
    KernelDescriptor k;
    k.kernel_source = kernel_dir + name + ".cpp";
    k.core_ranges = CoreRangeSet(cores);
    k.compile_time_args = std::move(ct);
    for (const auto* t : accessors) {
        TensorAccessorArgs(t->mesh_tensor()).append_to(k.compile_time_args);
    }
    k.config =
        lane ? DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default}
             : DataMovementConfigDescriptor{};
    for (const auto& [key, value] : std::initializer_list<std::pair<const char*, uint32_t>>{
             {"ROW_BYTES", row_bytes},
             {"ROWS_PER_PAGE", page_rows},
             {"ROW_PAGE", page_bytes},
             {"STAGE_BYTES", stride},
             {"TMAP_PAGE", 16},
             {"PREFIX_TOKENS", prefix},
             {"PREFIX_ROWS", prefix_rows},
             {"RESPONSE_ROWS", response_rows},
             {"REQUEST_BYTES", request_bytes},
             {"PLAN_OFFSET", plan_offset},
             {"TOKEN_COUNT", tokens},
             {"LANE", lane}}) {
        k.defines.emplace_back(key, std::to_string(value) + "u");
    }
    return k;
}

MeshCoordinate coord(uint32_t q) { return MeshCoordinate(q / cols, q % cols); }

struct Exchange {
    const Config& config;
    const Buffers& t;
    const Plan& plan;
    MeshDevice& mesh;
    const Tensor& inbox;
    uint32_t rows_sem, req_sem, early_sem;
    Words nodes;

    uint32_t xy(CoreCoord core) const {
        const auto v = mesh.worker_core_from_logical_core(core);
        return (v.x << 16) | v.y;
    }

    ProgramDescriptor program(uint32_t q) const {
        const auto senders = group_peers(q, plan);
        const CoreCoord hub{0, 0};
        Cores planners, packers, ports, workers{hub};
        Words plan_xy, pack_xy, port_xy;
        auto add = [&](Cores& pool, Words& addresses, CoreCoord core) {
            pool.push_back(core);
            addresses.push_back(xy(core));
            workers.push_back(core);
        };
        for (uint32_t i = 0; i < slots; ++i) {
            add(planners, plan_xy, {i % 8, 1 + i / 8});
        }
        for (uint32_t i = 0; i < slots * layers; ++i) {
            add(packers, pack_xy, {i % 10, 5 + i / 10});
        }
        uint32_t max_peers = 0;
        for (uint32_t i = 0; i < senders.size(); ++i) {
            add(ports, port_xy, {1 + i, 0});
            max_peers = std::max(max_peers, uint32_t(senders[i].peers.size()));
        }
        ProgramDescriptor p;
        const auto workers_set = CoreRangeSet(workers);
        for (uint32_t i = 0; i < 2; ++i) {
            p.semaphores.push_back(SemaphoreDescriptor{.id = i, .core_ranges = workers_set});
        }
        // CB0 has one L1 address across workers. CB1 is private. CB2 holds two pairs
        // of groups so the reader can fill one pair while the sender drains the other.
        p.cbs = {
            scratch(0, workers_set, plan_offset + layers * tokens * 4),
            scratch(1, CoreRangeSet(planners), 2 * 12288),
            scratch(1, CoreRangeSet(packers), 2 * (32 * stride + 8 * 1088 + 128) + 64),
            scratch(1, CoreRangeSet(ports), groups * request_bytes + 64),
            scratch(2, CoreRangeSet(ports), prefix * stride + 128, 4),
            scratch(3, CoreRangeSet(ports), max_peers * groups * request_bytes + 64)};
        auto coordinator = kernel("coordinator", {hub}, {chips});
        Args signals;
        signals.append({rows_sem, 0, slots});
        signals.append(plan_xy);
        signals.push_back(layers * slots);
        signals.append(pack_xy);
        signals.append({req_sem, uint32_t(ports.size())});
        signals.append(port_xy);
        signals.push_back(early_sem);
        coordinator.emplace_runtime_args(hub, signals);
        p.kernels.push_back(std::move(coordinator));

        for (uint32_t lane = 0; lane < 2; ++lane) {
            auto hash = kernel(
                "plan", planners, {tokens, heads, config.vocab_size, config.pad_id}, {&t.ids, &t.map, &t.tail}, lane);
            for (uint32_t i = 0; i < slots; ++i) {
                Words notify;
                for (uint32_t j = 0; j < senders.size(); ++j) {
                    if (senders[j].needed[i]) {
                        notify.push_back(port_xy[j]);
                    }
                }
                Args args;
                args.push_back(t.ids.mesh_tensor());
                args.push_back(t.map.mesh_tensor());
                args.push_back(t.tail.mesh_tensor());
                args.append({0, 1, uint32_t(notify.size())});
                args.append(notify);
                args.append(plan.slot_args[i]);
                hash.emplace_runtime_args(planners[i], args);
            }
            p.kernels.push_back(std::move(hash));
            auto pack = kernel(
                "pack",
                packers,
                {tokens, slots, layers, packet, groups, region, chips},
                {&inbox, &t.out0, &t.out1, &t.tail},
                lane);
            for (uint32_t i = 0; i < packers.size(); ++i) {
                Args args;
                args.push_back(t.tail.mesh_tensor());
                args.push_back(inbox.buffer());
                args.push_back(t.out0.mesh_tensor());
                args.push_back(t.out1.mesh_tensor());
                args.append({0, tokens / 32 * i, tokens / 32 * (i + 1)});
                args.append(plan_xy);
                pack.emplace_runtime_args(packers[i], args);
            }
            p.kernels.push_back(std::move(pack));
        }
        auto read = kernel("read", ports, {packet, region}, {&t.table0, &t.table1, &inbox}, 1);
        for (uint32_t i = 0; i < senders.size(); ++i) {
            const auto& s = senders[i];
            Args args;
            args.push_back(t.table0.mesh_tensor());
            args.push_back(t.table1.mesh_tensor());
            args.push_back(inbox.buffer());
            args.push_back(s.peers.size());
            args.append(s.peers);
            read.emplace_runtime_args(ports[i], args);
        }
        p.kernels.push_back(std::move(read));
        for (uint32_t i = 0; i < senders.size(); ++i) {
            const auto& s = senders[i];
            const bool remote = s.neighbor != q;
            auto send = kernel("send", {ports[i]}, {remote, packet_rows, packet, groups, region}, {&inbox});
            Args args;
            args.push_back(inbox.buffer());
            args.append({q, xy(hub), rows_sem, 1, slots, req_sem, early_sem, uint32_t(s.needed.count())});
            args.append(plan_xy);
            args.push_back(chips);
            args.append(nodes);
            args.push_back(s.peers.size());
            for (auto peer : s.peers) {
                args.push_back(plan.routes[peer]);
            }
            if (remote) {
                const auto src = mesh.get_fabric_node_id(coord(q));
                const auto dst = mesh.get_fabric_node_id(coord(s.neighbor));
                const auto links = tt::tt_fabric::get_forwarding_link_indices(mesh, src, dst);
                TT_FATAL(links.size() >= 2, "Engram requires two links from chip {} to {}", q, s.neighbor);
                Words connection;
                tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
                    mesh, src, dst, links[s.lane], p, ports[i], connection, tt::CoreType::WORKER);
                args.append(connection);
            }
            send.emplace_runtime_args(ports[i], args);
            p.kernels.push_back(std::move(send));
        }
        return p;
    }
};

struct Lookup {
    using operation_attributes_t = Config;
    using tensor_args_t = Buffers;
    using tensor_return_value_t = std::vector<Tensor>;
    using spec_return_value_t = std::vector<TensorSpec>;
    struct Factory {
        using tensor_return_value_t = std::vector<Tensor>;
        static WorkloadDescriptor create_workload_descriptor(
            const Config& c, const Buffers& t, tensor_return_value_t&, const MeshCoordinateRangeSet& tensor_coords) {
            const Plan plan(c, t);
            auto* mesh = t.ids.device();
            // Both exchange waves count responses from every chip. SC1 uses a single-host Galaxy.
            const auto coords = tensor_coords.coords();
            TT_FATAL(
                coords.size() == chips &&
                    std::all_of(coords.begin(), coords.end(), [&](const auto& c) { return mesh->is_local(c); }),
                "Engram requires all 32 coordinates of a single-host Galaxy");
            WorkloadDescriptor w;
            const TensorSpec spec(
                Shape({1, 1, chips * region, packet / 4}),
                TensorLayout(DataType::INT32, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG));
            auto inbox = std::make_shared<Tensor>(create_device_tensor(spec, mesh));
            w.buffers.push_back({inbox, inbox->buffer()});
            const CoreRangeSet hub(CoreRange({0, 0}, {0, 0}));
            for (uint32_t i = 0; i < 3; ++i) {
                w.semaphores.push_back(
                    ttnn::global_semaphore::create_global_semaphore(mesh, hub, 0, BufferType::L1_SMALL));
            }
            tt::tt_metal::distributed::Synchronize(*mesh, std::nullopt, {});
            Exchange exchange{
                c,
                t,
                plan,
                *mesh,
                *inbox,
                w.semaphores[0].address(),
                w.semaphores[1].address(),
                w.semaphores[2].address(),
                {}};
            for (uint32_t q = 0; q < chips; ++q) {
                const auto node = mesh->get_fabric_node_id(coord(q));
                exchange.nodes.push_back((*node.mesh_id << 16) | uint32_t(node.chip_id));
            }
            for (uint32_t q = 0; q < chips; ++q) {
                w.programs.push_back({MeshCoordinateRange(coord(q), coord(q)), exchange.program(q)});
            }
            return w;
        }
    };
    using program_factory_t = std::variant<Factory>;
    static void validate_on_program_cache_miss(const Config&, const Buffers& t) {
        auto* mesh = t.ids.device();
        auto shape = mesh->shape();
        TT_FATAL(shape.dims() == 2 && shape[0] == rows && shape[1] == cols, "Engram requires an 8x4 mesh");
        TT_FATAL(
            tt::tt_fabric::GetFabricConfig(*mesh) == tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY,
            "Engram requires XY torus fabric");
        TT_FATAL(
            tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() >= packet, "Engram requires {}-byte packets", packet);
    }
    static spec_return_value_t compute_output_specs(const Config&, const Buffers& t) {
        return {t.out0.tensor_spec(), t.out1.tensor_spec()};
    }
    static tensor_return_value_t create_output_tensors(const Config&, const Buffers& t) { return {t.out0, t.out1}; }
};
}  // namespace

Tensor upload_engram_table(const Tensor& source, const Tensor& table, uint32_t page_offset) {
    auto pages = [&](const Tensor& t) {
        TT_FATAL(t.logical_shape().rank() == 4 && t.logical_shape()[-2], "Expected rank-four nonempty table");
        const uint32_t count = t.logical_shape()[-2];
        check(t, source.device(), DataType::INT32, Shape({1, 1, count, page_bytes / 4}));
        return count;
    };
    const auto n = pages(source), capacity = pages(table);
    TT_FATAL(page_offset <= capacity && n <= capacity - page_offset, "Engram upload exceeds table capacity");
    TT_FATAL(source.buffer() != table.buffer(), "Engram upload buffers must be distinct");
    return ttnn::device_operation::launch<Upload>(
        Upload::operation_attributes_t{page_offset}, Upload::tensor_args_t{source, table});
}

std::vector<Tensor> engram_lookup(
    const Tensor& ids,
    const Tensor& tail,
    const Tensor& map,
    const Tensor& table0,
    const Tensor& table1,
    const Tensor& out0,
    const Tensor& out1,
    uint32_t vocab_size,
    uint32_t pad_id,
    const Words& primes,
    const std::vector<uint64_t>& multipliers) {
    TT_FATAL(
        vocab_size && primes.size() == layers * slots && multipliers.size() == layers * 4,
        "Invalid Engram hash parameters");
    auto* mesh = ids.device();
    check(ids, mesh, DataType::UINT32, Shape({1, tokens}));
    check(tail, mesh, DataType::UINT32, Shape({1, 16}));
    check(map, mesh, DataType::INT32, Shape({1, 1, (vocab_size - 1) / 16 + 1, 16}));
    for (const auto* table : {&table0, &table1}) {
        TT_FATAL(
            table->storage_type() == StorageType::DEVICE && table->is_allocated() && table->device() == mesh,
            "Engram tables must be allocated on the same mesh");
    }
    for (const auto* out : {&out0, &out1}) {
        check(*out, mesh, DataType::BFLOAT8_B, Shape({1, 1, tokens, slots * 256}), Layout::TILE);
        // Tile equality compares the tile and face shapes only. Packing also fixes their orientation.
        const auto& tile = out->tensor_spec().tile();
        TT_FATAL(
            tile == Tile{} && !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
            "Engram outputs require standard non-transposed 32x32 tiles");
    }
    TT_FATAL(out0.buffer() != out1.buffer(), "Engram outputs must be distinct");
    return ttnn::device_operation::launch<Lookup>(
        Config{vocab_size, pad_id, primes, multipliers}, Buffers{ids, tail, map, table0, table1, out0, out1});
}

}  // namespace ttnn::operations::experimental::deepseek_prefill
