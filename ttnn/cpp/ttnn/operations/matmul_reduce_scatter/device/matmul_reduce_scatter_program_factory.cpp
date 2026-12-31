// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_program_factory.hpp"

#include <algorithm>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/ranges.h>
#include <tt_stl/indestructible.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "kernels/matmul_reduce_scatter_args.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include "ttnn/per_device_program_merge.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

using namespace tt::tt_metal;
namespace mrs_args = ::matmul_reduce_scatter;
namespace mc = ttnn::kernel_lib::host;
using tt::tt_metal::distributed::MeshDevice;

namespace {

constexpr const char* kMrsKernelDir = "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/";

// strip path knobs (strip_descriptor.py)
constexpr uint32_t kStripColUnit = 1;      // output tile columns per round per matmul core
constexpr uint32_t kStripWDepth = 3;       // W rounds buffered per matmul core
constexpr uint32_t kStripDepth = 2;        // strips in flight per port CB
constexpr uint32_t kStripFlagWords = 128;  // progress-flag words per spare-column core
// Port fabric sends and final-core stores on NoC 0 (strip_descriptor.py WRITER_NOC, measured)
constexpr NOC kStripWriterNoc = NOC::NOC_0;

std::string mrs_kernel(const char* name) { return std::string(kMrsKernelDir) + name; }

uint32_t mrs_tile_bytes(DataType dtype) { return static_cast<uint32_t>(tt::tt_metal::tile_size(dtype)); }

uint32_t bf16_tile_bytes() { return tt::tile_size(tt::DataFormat::Float16_b); }
uint32_t fp32_tile_bytes() { return tt::tile_size(tt::DataFormat::Float32); }

CBDescriptor mrs_cb(uint32_t index, uint32_t pages, uint32_t page_size, tt::DataFormat fmt, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(index), .data_format = fmt, .page_size = page_size}},
    };
}

CoreRangeSet mrs_rect(uint32_t x0, uint32_t y0, uint32_t w, uint32_t h) {
    return CoreRangeSet(CoreRange(CoreCoord(x0, y0), CoreCoord(x0 + w - 1, y0 + h - 1)));
}

CoreRangeSet mrs_cells(const std::vector<CoreCoord>& cells) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cells.size());
    for (const auto& c : cells) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges).merge_ranges();
}

// A semaphore id free on every core of `cores` (the descriptor's semaphores are pushed before the next ask).
uint32_t mrs_free_sem(const ProgramDescriptor& desc, const CoreRangeSet& cores) {
    uint32_t id = 0;
    for (const auto& r : cores.ranges()) {
        for (const auto& core : r) {
            const auto free = desc.find_available_semaphore_id(core, tt::CoreType::WORKER);
            TT_FATAL(free.has_value(), "matmul_reduce_scatter: no free semaphore on core {}", core);
            id = std::max(id, *free);
        }
    }
    return id;
}

std::pair<uint32_t, uint32_t> mrs_group_pos(
    const std::vector<std::vector<std::pair<uint32_t, uint32_t>>>& groups, uint32_t row, uint32_t col, size_t& gi) {
    for (gi = 0; gi < groups.size(); ++gi) {
        for (uint32_t p = 0; p < groups[gi].size(); ++p) {
            if (groups[gi][p] == std::pair{row, col}) {
                return {static_cast<uint32_t>(gi), p};
            }
        }
    }
    TT_THROW("matmul_reduce_scatter: mesh coordinate ({}, {}) is in no group", row, col);
}

// ------------------------------------------------------------------------------------------------- piece helpers

bool mrs_is_stream_sender(const planner::MatmulCore& c, const planner::Half& half, const planner::Plan& plan) {
    const uint32_t dx = c.x - half.x0;
    const uint32_t dy = c.y - half.y0;
    const uint32_t pos = plan.stream_rows ? dx : dy;
    const uint32_t grp = plan.stream_rows ? dy : dx;
    const uint32_t n = plan.stream_rows ? half.w : half.h;
    for (uint32_t s = 0; s < plan.ms; ++s) {
        const uint32_t idx = (s * n) / plan.ms;
        if (pos == (plan.stagger ? (idx + grp) % n : idx)) {
            return true;
        }
    }
    return false;
}

namespace cw = mrs_args::core_word;

// The words of core_word every matmul-core kernel has.
uint32_t mrs_core_word(const planner::MatmulCore& c) {
    TT_FATAL(
        c.i_r <= cw::FIELD_MASK && c.i_c <= cw::FIELD_MASK,
        "matmul_reduce_scatter: core ({}, {}) in a packed argument",
        c.i_r,
        c.i_c);
    return c.i_r | (c.i_c << cw::I_C_SHIFT);
}

struct MrsModeGroup {
    std::vector<const planner::MatmulCore*> cores;
    bool dynamic = false;
};

// fill_split_sd1 fs 2: the half's cores in two NoC-mode groups (stream senders dedicated, the rest dynamic);
// otherwise one group, the whole half, in split_rd's mode
std::vector<MrsModeGroup> mrs_mode_groups(const planner::Plan& plan, uint32_t h) {
    const uint32_t fs_mode = plan.sd == -1 ? plan.fs : 0;
    const bool split_rd = plan.sd == -2 || fs_mode == 1 || fs_mode == 2;
    const auto& half = plan.halves[h];
    std::vector<MrsModeGroup> out;
    if (fs_mode == 2) {
        MrsModeGroup ss{{}, false};
        MrsModeGroup rest{{}, true};
        for (const auto& c : plan.cores[h]) {
            (mrs_is_stream_sender(c, half, plan) ? ss : rest).cores.push_back(&c);
        }
        if (!ss.cores.empty()) {
            out.push_back(std::move(ss));
        }
        if (!rest.cores.empty()) {
            out.push_back(std::move(rest));
        }
    } else {
        MrsModeGroup all{{}, split_rd};
        for (const auto& c : plan.cores[h]) {
            all.cores.push_back(&c);
        }
        out.push_back(std::move(all));
    }
    return out;
}

std::vector<uint32_t> mrs_live(const planner::Plan& plan) {
    std::vector<uint32_t> live;
    for (uint32_t h = 0; h < 2; ++h) {
        if (!plan.halves[h].empty()) {
            live.push_back(h);
        }
    }
    return live;
}

std::vector<std::pair<uint32_t, const planner::MatmulCore*>> mrs_port_list(
    const planner::Plan& plan, const std::vector<uint32_t>& hs, uint32_t link) {
    std::vector<std::pair<uint32_t, const planner::MatmulCore*>> out;
    for (const uint32_t h : hs) {
        for (const auto& c : plan.cores[h]) {
            if (c.link == link) {
                out.emplace_back(h, &c);
            }
        }
    }
    return out;
}

// The owner is stored relative to the chip at group position pos (of G), so on a ring it is the same on every chip.
std::vector<uint32_t> mrs_table(
    const std::vector<planner::Piece>& pieces, const planner::Half& half, uint32_t pos, uint32_t G) {
    std::vector<uint32_t> words;
    words.reserve((pieces.size() * mrs_args::piece_word::WORDS_PER_PIECE) + half.rows.size() + half.cols.size());
    for (const auto& pc : pieces) {
        TT_FATAL(pc.rot < 32, "matmul_reduce_scatter: piece rotation: 5 bits");
        const uint32_t w0 =
            ((pc.o + G - pos) % G) | (pc.cm << 8) | (pc.cn << 16) | (pc.act << 24) | (pc.fill << 26) | (pc.rot << 27);
        auto w1 = static_cast<uint32_t>(pc.arrs.size());
        for (uint32_t i = 0; i < pc.arrs.size(); ++i) {
            w1 |= pc.arrs[i].d << (2 + i);
            w1 |= pc.arrs[i].thr << (8 + (12 * i));
        }
        words.push_back(w0);
        words.push_back(w1);
    }
    for (const auto& [off, sz] : half.rows) {
        words.push_back(off | (sz << 16));
    }
    for (const auto& [off, sz] : half.cols) {
        words.push_back(off | (sz << 16));
    }
    return words;
}

// Units port (d, *) of the chip at group position p sends: piece indices and halves.
std::pair<std::vector<uint32_t>, std::vector<uint32_t>> mrs_units_of(
    const planner::Plan& plan, std::optional<uint32_t> p, uint32_t d) {
    if (!p.has_value()) {
        return {};
    }
    std::vector<uint32_t> hs;
    for (const uint32_t h : (plan.ring ? std::vector<uint32_t>{d} : std::vector<uint32_t>{0, 1})) {
        if (!plan.halves[h].empty()) {
            hs.push_back(h);
        }
    }
    if (hs.empty()) {
        return {};
    }
    std::vector<uint32_t> units;
    const auto& pieces = plan.chips[*p][hs[0]];
    for (uint32_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].act == d) {
            units.push_back(i);
        }
    }
    return {units, hs};
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- per-mesh state

const PieceMeshResources& piece_mesh_resources(MeshDevice& mesh, const planner::Plan& plan) {
    // A list: the references handed out stay valid when an entry is added. Few entries (port and rect layouts).
    struct Entry {
        int mesh_id;
        std::vector<uint64_t> key;
        PieceMeshResources resources;
    };
    static ttsl::Indestructible<std::list<Entry>> cache;
    const int mesh_id = mesh.id();
    auto& entries = cache.get();
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->mesh_id == mesh_id && it->key == plan.resource_key) {
            if (it->resources.mailbox.is_allocated()) {
                return it->resources;
            }
            // a caller deallocated the cached mailbox: rebuild (the Python's check)
            entries.erase(it);
            break;
        }
    }
    std::vector<CoreCoord> port_cells;
    for (const auto& per_d : plan.ports) {
        for (const auto& pc : per_d) {
            port_cells.push_back(pc.cell);
        }
    }
    std::sort(port_cells.begin(), port_cells.end());
    const CoreRangeSet port_crs = mrs_cells(port_cells);
    const auto n_ports = static_cast<uint32_t>(port_cells.size());
    constexpr uint32_t kMailboxWords = 4;
    const TensorSpec mailbox_spec(
        ttnn::Shape({n_ports * mrs_args::MAX_PORT_CORES, kMailboxWords}),
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                ShardSpec(port_crs, {mrs_args::MAX_PORT_CORES, kMailboxWords}, ShardOrientation::ROW_MAJOR))));
    Tensor mailbox = Tensor::from_vector(
        std::vector<uint32_t>(static_cast<size_t>(n_ports) * mrs_args::MAX_PORT_CORES * kMailboxWords, 0u),
        mailbox_spec,
        &mesh);
    auto ready = ttnn::global_semaphore::create_global_semaphore(&mesh, port_crs, 0);
    const CoreRangeSet rect_crs = mrs_rect(plan.rect[0], plan.rect[1], plan.rect[2], plan.rect[3]);
    std::array<GlobalSemaphore, 2> arrived{
        ttnn::global_semaphore::create_global_semaphore(&mesh, rect_crs, 0),
        ttnn::global_semaphore::create_global_semaphore(&mesh, rect_crs, 0)};
    // every chip's counters and mailboxes are zero before any chip's first call can increment a neighbour's
    tt::tt_metal::distributed::Synchronize(&mesh, std::nullopt);
    entries.push_back(Entry{
        .mesh_id = mesh_id,
        .key = plan.resource_key,
        .resources = PieceMeshResources{
            .mailbox = std::move(mailbox), .ready = std::move(ready), .arrived = std::move(arrived)}});
    return entries.back().resources;
}

const StripMeshResources& strip_mesh_resources(MeshDevice& mesh, const planner::StripPlan& plan) {
    static ttsl::Indestructible<std::map<std::vector<uint64_t>, StripMeshResources>> cache;
    const std::vector<uint64_t> key{
        static_cast<uint64_t>(mesh.id()), mesh.shape()[0], mesh.shape()[1], plan.spare_x, plan.gy, plan.num_links};
    auto& map = cache.get();
    auto it = map.find(key);
    if (it != map.end()) {
        return it->second;
    }
    const CoreRangeSet spare_crs = mrs_rect(plan.spare_x, 0, 1, plan.gy);
    const TensorSpec flag_spec(
        ttnn::Shape({plan.gy, kStripFlagWords}),
        TensorLayout(
            DataType::UINT32,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                ShardSpec(spare_crs, {1, kStripFlagWords}, ShardOrientation::ROW_MAJOR))));
    Tensor flags = Tensor::from_vector(
        std::vector<uint32_t>(static_cast<size_t>(plan.gy) * kStripFlagWords, 0u), flag_spec, &mesh);
    std::array<GlobalSemaphore, 2> sems{
        ttnn::global_semaphore::create_global_semaphore(&mesh, spare_crs, 0),
        ttnn::global_semaphore::create_global_semaphore(&mesh, spare_crs, 0)};
    auto [pos, inserted] = map.emplace(key, StripMeshResources{.flags = std::move(flags), .sems = std::move(sems)});
    return pos->second;
}

std::optional<TensorSpec> landing_spec_of(const planner::Plan& plan) {
    if (!plan.land_dram) {
        return std::nullopt;
    }
    uint32_t n_cores = 0;
    for (const auto& cl : plan.cores) {
        n_cores += static_cast<uint32_t>(cl.size());
    }
    return TensorSpec(
        ttnn::Shape({n_cores * plan.n_land_slots, plan.P * tt::constants::TILE_HW}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
}

std::optional<TensorSpec> landing_spec_of(const planner::StripPlan& plan) {
    if (plan.land_l1) {
        return std::nullopt;
    }
    const uint32_t n_pages = 2 * plan.num_links * plan.land_pages_per_port;
    return TensorSpec(
        ttnn::Shape({1, 1, n_pages, plan.packet_tiles * tt::constants::TILE_HW}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
}

std::shared_ptr<const planner::Plan> plan_of(
    const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t) {
    MeshDevice* mesh = t.input_tensor.device();
    const auto& a = t.input_tensor.padded_shape();
    const auto& w = t.weight.padded_shape();
    planner::PlanInputs in;
    in.mesh_rows = mesh->shape()[0];
    in.mesh_cols = mesh->shape()[1];
    in.cluster_axis = attrs.cluster_axis;
    in.Mt = a[-2] / tt::constants::TILE_HEIGHT;
    in.Kt = a[-1] / tt::constants::TILE_WIDTH;
    in.Nt = w[-1] / tt::constants::TILE_WIDTH;
    in.a_dtype = t.input_tensor.dtype();
    in.w_dtype = t.weight.dtype();
    in.scatter_dim = attrs.scatter_dim;
    in.ring = attrs.ring;
    in.num_links = attrs.num_links;
    in.fidelity = attrs.math_fidelity;
    in.half_ok = attrs.half_ok;
    const CoreCoord grid = mesh->compute_with_storage_grid_size();
    in.grid_x = grid.x;
    in.grid_y = grid.y;
    in.l1_bank_bytes =
        static_cast<uint32_t>(mesh->allocator()->get_statistics(BufferType::L1).total_allocatable_size_bytes);
    // the outputs' shapes, as the entry allocates them: every L1-interleaved one takes its pages out of the budget
    const auto& mc_hi = attrs.split_memory_config.has_value() ? *attrs.split_memory_config : attrs.output_memory_config;
    const bool lo_l1 = attrs.output_memory_config.buffer_type() == BufferType::L1;
    const bool hi_l1 = attrs.split_width.has_value() && mc_hi.buffer_type() == BufferType::L1;
    std::vector<ttnn::Shape> l1_shapes;
    if (lo_l1 || hi_l1) {
        const uint32_t G = attrs.cluster_axis == 0 ? in.mesh_rows : in.mesh_cols;
        const auto& logical = t.input_tensor.logical_shape();
        std::vector<uint32_t> out_dims(logical.cbegin(), logical.cend());
        out_dims.back() = t.weight.logical_shape()[-1];
        out_dims[out_dims.size() + attrs.scatter_dim] /= G;
        const uint32_t width = out_dims.back();
        if (lo_l1) {
            out_dims.back() = attrs.split_width.value_or(width);
            l1_shapes.emplace_back(out_dims);
        }
        if (hi_l1) {
            out_dims.back() = width - *attrs.split_width;
            l1_shapes.emplace_back(out_dims);
        }
    }
    in.l1_out_bytes =
        l1_shapes.empty()
            ? 0
            : planner::l1_out_share(static_cast<uint32_t>(mesh->allocator()->get_num_banks(BufferType::L1)), l1_shapes);
    in.max_payload_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    in.overrides = attrs.overrides;
    return planner::plan_for(in);
}

std::shared_ptr<const planner::StripPlan> strip_plan_of(
    const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t) {
    MeshDevice* mesh = t.input_tensor.device();
    const auto& a = t.input_tensor.padded_shape();
    planner::StripInputs in;
    in.mesh_rows = mesh->shape()[0];
    in.mesh_cols = mesh->shape()[1];
    in.cluster_axis = attrs.cluster_axis;
    in.num_links = attrs.num_links;
    in.M = a[-2];
    in.K = a[-1];
    in.N = t.weight.padded_shape()[-1];
    const CoreCoord grid = mesh->compute_with_storage_grid_size();
    in.grid_x = grid.x;
    in.grid_y = grid.y;
    in.max_payload_bytes = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    return planner::strip_plan_for(*mesh, in);
}

PieceKernelIndex piece_kernel_index(const planner::Plan& plan) {
    PieceKernelIndex idx;
    uint32_t k = 0;
    for (const uint32_t h : mrs_live(plan)) {
        for (size_t g = 0; g < mrs_mode_groups(plan, h).size(); ++g) {
            idx.readers[h].push_back(k++);
            idx.writers[h].push_back(k++);
        }
        idx.compute[h] = k++;
    }
    bool noc0 = false;
    bool noc1 = false;
    for (const auto& per_d : plan.ports) {
        for (const auto& pc : per_d) {
            (pc.noc == NOC::NOC_0 ? noc0 : noc1) = true;
        }
    }
    if (noc0) {
        idx.port_senders.push_back(k++);
    }
    if (noc1) {
        idx.port_senders.push_back(k++);
    }
    return idx;
}

namespace {

// Builds every coordinate's program from `create` and, per range, asks merge_per_device_program_descriptors whether
// they run as one program (per-device runtime args for the words that differ by chip); one program per coordinate
// when it returns nullopt. `add` records the program's shared variables and adds it to the workload.
template <typename CreateFn, typename AddFn>
void mrs_build_merged_workload(
    MeshDevice& mesh,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const ttnn::ProgramMergeOptions& options,
    tt::tt_metal::distributed::MeshWorkload& workload,
    const CreateFn& create,
    const AddFn& add) {
    for (const auto& range : tensor_coords.ranges()) {
        std::vector<ProgramDescriptor> descriptors;
        descriptors.reserve(range.shape().mesh_size());
        for (const auto& coord : range) {
            descriptors.push_back(create(coord));
        }
        auto merged = descriptors.size() > 1 && tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(mesh, range)
                          ? ttnn::merge_per_device_program_descriptors(descriptors, options)
                          : std::nullopt;
        if (merged.has_value()) {
            add(range, Program{mesh, merged->descriptor});
            ttnn::apply_per_device_runtime_args(workload, range, merged->per_device_runtime_args);
            continue;
        }
        size_t i = 0;
        for (const auto& coord : range) {
            add(ttnn::MeshCoordinateRange(coord), Program{mesh, descriptors[i++]});
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- piece path

ProgramDescriptor PieceProgramFactory::create_descriptor(
    const MatmulReduceScatterParams& attrs,
    const MatmulReduceScatterInputs& t,
    MatmulReduceScatterOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    namespace cb = mrs_args::cb;
    TT_FATAL(
        cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "matmul_reduce_scatter: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::MAX_ID,
        hal::get_num_dataflow_buffers());
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "matmul_reduce_scatter: one program per mesh coordinate");
    const auto plan_ptr = plan_of(attrs, t);
    const planner::Plan& plan = *plan_ptr;
    MeshDevice& mesh = *t.input_tensor.device();
    const PieceMeshResources& res = piece_mesh_resources(mesh, plan);

    const int32_t sd = plan.sd;
    const uint32_t L = plan.L;
    const uint32_t G = plan.G;
    const uint32_t CM = plan.CM;
    const uint32_t CN = plan.CN;
    const uint32_t P = plan.P;
    const uint32_t kb = plan.kb;
    const uint32_t nkb = plan.nkb;
    const uint32_t Kt = plan.Kt;
    const uint32_t nkb_res = plan.res_kt / kb;
    const uint32_t chunks_shared = plan.res_regions;
    const Tensor& shared_t = sd == -1 ? t.input_tensor : t.weight;
    const Tensor& stream_t = sd == -1 ? t.weight : t.input_tensor;
    const uint32_t shared_tb = mrs_tile_bytes(shared_t.dtype());
    const uint32_t stream_tb = mrs_tile_bytes(stream_t.dtype());
    const uint32_t shared_win = sd == -1 ? CM * kb : kb * CN;
    const uint32_t stream_win = sd == -1 ? kb * CN : CM * kb;
    const uint32_t bf16_tb = bf16_tile_bytes();
    const uint32_t fp32_tb = fp32_tile_bytes();
    const auto live = mrs_live(plan);

    const auto& coord = *mesh_dispatch_coordinate;
    size_t gi = 0;
    const auto [group_index, pos] = mrs_group_pos(plan.groups, coord[0], coord[1], gi);
    const auto& grp = plan.groups[group_index];
    const auto& sched = plan.chips[pos];

    auto virt = [&](const CoreCoord& logical) { return mesh.worker_core_from_logical_core(logical); };
    auto node = [&](const std::pair<uint32_t, uint32_t>& rc) {
        return mesh.get_fabric_node_id(ttnn::MeshCoordinate(rc.first, rc.second));
    };

    std::array<CoreRangeSet, 2> half_crs;
    std::vector<CoreRange> used_ranges;
    for (const uint32_t h : live) {
        const auto& hf = plan.halves[h];
        half_crs[h] = mrs_rect(hf.x0, hf.y0, hf.w, hf.h);
        used_ranges.insert(used_ranges.end(), half_crs[h].ranges().begin(), half_crs[h].ranges().end());
    }
    // the multicast receivers keep the Python's range list (half 0's rectangle, then half 1's)
    const CoreRangeSet used_list(used_ranges);
    const CoreRangeSet used_crs = used_list.merge_ranges();
    std::vector<CoreCoord> port_cells;
    for (const auto& per_d : plan.ports) {
        for (const auto& pc : per_d) {
            port_cells.push_back(pc.cell);
        }
    }
    const CoreRangeSet port_crs = mrs_cells(port_cells);
    const CoreRangeSet used_port_crs = used_crs.merge(port_crs).merge_ranges();

    TT_FATAL(
        t.landing.has_value() == plan.land_dram,
        "matmul_reduce_scatter: the DRAM landing pages must be given exactly when the plan lands in DRAM");
    Buffer* scratch_buf = t.landing.has_value() ? t.landing->buffer() : nullptr;
    Buffer* mailbox_buf = res.mailbox.buffer();
    // per-mesh global semaphores: stable for the life of the mesh state, never patched on a hit
    const auto ready_addr = static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res.ready));
    const std::array<uint32_t, 2> arrived_addr{
        static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res.arrived[0])),
        static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res.arrived[1]))};
    const uint32_t out_cols = plan.blk_cols;
    Tensor& out = outputs.at(0);
    Tensor& out_hi = attrs.split_width.has_value() ? outputs.at(1) : outputs.at(0);
    const uint32_t split_cols =
        attrs.split_width.has_value() ? *attrs.split_width / tt::constants::TILE_WIDTH : out_cols;
    TT_FATAL(split_cols > 0 && split_cols <= out_cols, "split at tile column {} of {}", split_cols, out_cols);
    const uint32_t fs_n = sd == -1 ? plan.fs_n : 1;
    const uint32_t fs_d = sd == -1 ? plan.fs_d : 2;
    TT_FATAL(fs_n <= fs_d && fs_d >= 1, "fs_r {}/{}", fs_n, fs_d);

    ProgramDescriptor desc;
    // ---- semaphores (before any multicast / fabric attachment allocates its own): fin acks per direction
    uint32_t sem_ack0 = 0;
    for (uint32_t d = 0; d < mrs_args::sem::FIN_ACK_COUNT; ++d) {
        const uint32_t id = mrs_free_sem(desc, used_crs);
        if (d == 0) {
            sem_ack0 = id;
        }
        TT_FATAL(id == sem_ack0 + d, "matmul_reduce_scatter: fin-ack semaphores must be consecutive");
        desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = used_crs, .initial_value = 0});
    }

    // ---- circular buffers
    const tt::DataFormat shared_fmt = cb_dataformat_for(shared_t.dtype());
    const tt::DataFormat stream_fmt = cb_dataformat_for(stream_t.dtype());
    if (plan.res_kt > 0) {
        desc.cbs.push_back(
            mrs_cb(cb::SHARED_RES, chunks_shared * nkb_res * shared_win, shared_tb, shared_fmt, used_crs));
    }
    if (plan.res_kt < Kt) {
        desc.cbs.push_back(mrs_cb(cb::SHARED_STR, plan.d_shared * shared_win, shared_tb, shared_fmt, used_crs));
    }
    desc.cbs.push_back(mrs_cb(cb::STREAM, plan.d_stream * stream_win, stream_tb, stream_fmt, used_crs));
    desc.cbs.push_back(mrs_cb(cb::PARTIAL, plan.partial_slots() * P, fp32_tb, tt::DataFormat::Float32, used_crs));
    if (plan.dr_spill != 0) {
        desc.cbs.push_back(mrs_cb(cb::SPILL, P, fp32_tb, tt::DataFormat::Float32, used_crs));
    }
    if (plan.land_dram) {
        desc.cbs.push_back(mrs_cb(cb::LAND, plan.d_land * P, bf16_tb, tt::DataFormat::Float16_b, used_crs));
    } else {
        desc.cbs.push_back(mrs_cb(cb::LAND, plan.n_land_slots * P, bf16_tb, tt::DataFormat::Float16_b, used_port_crs));
    }
    desc.cbs.push_back(mrs_cb(cb::FINISHED, plan.d_fin * P, bf16_tb, tt::DataFormat::Float16_b, used_port_crs));
    uint32_t cb_bytes = 0;
    for (const auto& c : desc.cbs) {
        cb_bytes += c.total_size;
    }
    const uint32_t n_entries = planner::push_entries(cb_bytes, P, plan.push_depth);

    // ---- matmul-core kernels
    std::array<std::vector<KernelDescriptor>, 2> readers;
    std::array<std::vector<KernelDescriptor>, 2> writers;
    std::array<std::optional<KernelDescriptor>, 2> computes;
    ComputeConfigDescriptor compute_config{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = !plan.half_sync,
        .math_approx_mode = attrs.math_approx_mode,
    };
    if (plan.dr_spill != 0) {
        // dest_resident_k: the DEST save / restore reloads cb_spill losslessly (fp32 straight to DEST)
        compute_config.unpack_to_dest_mode.assign(hal::get_num_dataflow_buffers(), UnpackToDestMode::Default);
        compute_config.unpack_to_dest_mode[cb::SPILL] = UnpackToDestMode::UnpackToDestFp32;
    }
    for (const uint32_t h : live) {
        const auto& half = plan.halves[h];
        const auto& pieces = sched[h];
        const auto G = static_cast<uint32_t>(plan.chips.size());
        std::vector<uint32_t> table = mrs_table(pieces, half, pos, G);
        // The same table on every chip (a ring) is compiled into the kernels: common args are sent again on every call,
        // once per rectangle of a kernel group's cores, and a diagonal of stream senders makes many rectangles.
        // Rotations follow the owner's absolute position, so they may differ per chip: then the table holds none and
        // MRS_ROT has one word per piece, 5 bits for each chip, which the kernels look up with the chip's position.
        KernelDescriptor::Defines table_defines;
        constexpr uint32_t rot_shift = 27, rot_bits = 5, rot_chips = 32 / rot_bits;
        constexpr uint32_t no_rot = (1u << rot_shift) - 1;
        const size_t NP = pieces.size();
        std::vector<std::vector<uint32_t>> tables;
        tables.reserve(G);
        for (uint32_t p = 0; p < G; ++p) {
            tables.push_back(mrs_table(plan.chips[p][h], half, p, G));
        }
        bool compiled = true, same_rot = true;
        for (const auto& other : tables) {
            compiled = compiled && other.size() == table.size();
            for (size_t i = 0; compiled && i < table.size(); ++i) {
                const bool piece_word0 = i < 2 * NP && i % 2 == 0;
                compiled = piece_word0 ? (other[i] & no_rot) == (table[i] & no_rot) : other[i] == table[i];
                same_rot = same_rot && other[i] == table[i];
            }
        }
        compiled = compiled && (same_rot || G <= rot_chips);
        std::vector<uint32_t> reader_table = table;
        if (compiled) {
            std::vector<uint32_t> rots;
            if (!same_rot) {
                for (size_t i = 0; i < NP; ++i) {
                    uint32_t word = 0;
                    for (uint32_t p = 0; p < G; ++p) {
                        word |= (tables[p][2 * i] >> rot_shift) << (rot_bits * p);
                    }
                    rots.push_back(word);
                    table[2 * i] &= no_rot;
                }
                table_defines.emplace_back("MRS_ROT", fmt::format("{}", fmt::join(rots, ",")));
            }
            for (uint32_t p = 0; p < G; ++p) {  // what the kernels of chip p read back is that chip's table
                for (size_t i = 0; i < table.size(); ++i) {
                    uint32_t word = table[i];
                    if (!rots.empty() && i < 2 * NP && i % 2 == 0) {
                        word |= ((rots[i / 2] >> (rot_bits * p)) & 0x1F) << rot_shift;
                    }
                    TT_FATAL(
                        word == tables[p][i], "matmul_reduce_scatter: compiled piece table, chip {} word {}", p, i);
                }
            }
            table_defines.emplace_back("MRS_TABLE", fmt::format("{}", fmt::join(table, ",")));
            reader_table.clear();  // the reader has the chip's position in reader_common::CHIP
            table.clear();
            if (!same_rot) {
                table.push_back(static_cast<uint32_t>(pos));  // the writer's and compute's TABLE slot
            }
        }
        // Compile-time args hold only what every chip shares: a value that follows the chip's position (the arrivals of
        // a line's end and middle chips differ) belongs in the piece table, or the chips cannot run one merged program
        // and the host dispatches one program per chip on every call.
        const KernelDescriptor::NamedCompileTimeArgs common_geo{
            {"sd_m2", sd == -2 ? 1u : 0u},
            {"CM", CM},
            {"CN", CN},
            {"P", P},
            {"kb", kb},
            {"nkb", nkb},
            {"nkb_res", nkb_res},
            {"Kt", Kt},
            {"Nt", plan.Nt},
            {"blk_rows", plan.blk_rows},
            {"blk_cols", plan.blk_cols},
            {"NP", static_cast<uint32_t>(pieces.size())},
            {"chunks_m", plan.chunks_m},
            {"chunks_n", plan.chunks_n},
            {"n_row", half.n_row},
            {"n_col", half.n_col},
            {"L", L},
            {"fold", plan.fold},
        };
        auto named = [&](KernelDescriptor::NamedCompileTimeArgs extra) {
            KernelDescriptor::NamedCompileTimeArgs all = common_geo;
            all.insert(all.end(), extra.begin(), extra.end());
            return all;
        };
        const auto groups = mrs_mode_groups(plan, h);
        for (const auto& mg : groups) {
            CoreRangeSet grp_crs = half_crs[h];
            if (groups.size() > 1) {
                std::vector<CoreCoord> cells;
                cells.reserve(mg.cores.size());
                for (const auto* c : mg.cores) {
                    cells.emplace_back(c->x, c->y);
                }
                grp_crs = mrs_cells(cells);
            }
            const NOC_MODE noc_mode = mg.dynamic ? NOC_MODE::DM_DYNAMIC_NOC : NOC_MODE::DM_DEDICATED_NOC;
            // reader: streamed operand + landing
            KernelDescriptor reader;
            reader.kernel_source = mrs_kernel("matmul_reduce_scatter_reader.cpp");
            reader.core_ranges = grp_crs;
            TensorAccessorArgs(*stream_t.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(scratch_buf).append_to(reader.compile_time_args);
            reader.named_compile_time_args = named({
                {"cb_stream", cb::STREAM},
                {"cb_land", cb::LAND},
                {"t_stream", stream_tb},
                {"land_dram", plan.land_dram ? 1u : 0u},
                {"d_stream", plan.d_stream},
                {"feed_ahead", plan.feed_ahead},
                {"st_ahead", plan.st_ahead},
                {"n_land_slots", plan.n_land_slots},
                {"dyn_noc", mg.dynamic ? 1u : 0u},
                {"tile_bytes", bf16_tb},
                {"narrow", plan.narrow},
                {"merge", plan.merge},
                {"chips", G},
            });
            reader.defines = table_defines;
            if (plan.ms > 1) {
                reader.defines.emplace_back("MRS_MS", std::to_string(plan.ms));
            }
            for (const auto* c : mg.cores) {
                std::vector<uint32_t> args(mrs_args::reader_rt::COUNT, 0u);
                TT_FATAL(c->k <= cw::FIELD_MASK, "matmul_reduce_scatter: core index {} in a packed argument", c->k);
                args[mrs_args::reader_rt::CORE] = mrs_core_word(*c) | (c->k << cw::K_GLOBAL_SHIFT);
                reader.runtime_args.emplace_back(CoreCoord(c->x, c->y), std::move(args));
            }
            {
                KernelDescriptor::RTArgList common;
                common.push_back(stream_t.buffer());  // reader_common::STREAM_ADDR
                common.push_back(scratch_buf);        // reader_common::SCRATCH_ADDR
                common.push_back(arrived_addr[0]);    // reader_common::LANDED0
                common.push_back(arrived_addr[1]);    // reader_common::LANDED1
                common.push_back(static_cast<uint32_t>(pos));  // reader_common::CHIP
                common.append(reader_table);                   // reader_common::TABLE
                reader.emplace_common_runtime_args(common);
            }
            reader.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = noc_mode};

            // writer: shared operand + hand-off / store
            KernelDescriptor writer;
            writer.kernel_source = mrs_kernel("matmul_reduce_scatter_writer.cpp");
            writer.core_ranges = grp_crs;
            writer.defines = table_defines;
            TensorAccessorArgs(*shared_t.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*out_hi.buffer()).append_to(writer.compile_time_args);
            writer.named_compile_time_args = named({
                {"cb_shared_res", cb::SHARED_RES},
                {"cb_shared_str", cb::SHARED_STR},
                {"cb_finished", cb::FINISHED},
                {"t_shared", shared_tb},
                {"d_fin", plan.d_fin},
                {"out_cols", out_cols},
                {"split_cols", split_cols},
                {"sem_ack0", sem_ack0},
                {"push_r", n_entries},
                {"push_async", plan.push_async},
                {"chunks_shared", chunks_shared},
                {"d_shared", plan.d_shared},
                {"feed_ahead", plan.feed_ahead},
                {"res_spread", plan.res_spread ? 1u : 0u},
                {"sh_ahead", plan.sh_ahead},
                {"rd_split", mg.dynamic ? 1u : 0u},
                {"fs_n", fs_n},
                {"fs_d", fs_d},
                {"tile_bytes", bf16_tb},
                {"compact", plan.compact},
                {"ff", plan.ff},
                {"ff_ahead", plan.ff_ahead},
                {"merge", plan.merge},
            });
            // port (d, l) of this half's cores: its xy, the cores it serves and its staging ring
            std::vector<uint32_t> port_words(
                2 * mrs_args::writer_common::PORT_LINKS * mrs_args::writer_common::WORDS_PER_PORT, 0u);
            TT_FATAL(L <= mrs_args::writer_common::PORT_LINKS, "matmul_reduce_scatter: {} links", L);
            for (uint32_t d = 0; d < 2; ++d) {
                const std::vector<uint32_t> hs = plan.ring ? std::vector<uint32_t>{d} : live;
                for (uint32_t l = 0; l < L; ++l) {
                    const CoreCoord pv = virt(plan.ports[d][l].cell);
                    const auto n_c = static_cast<uint32_t>(mrs_port_list(plan, hs, l).size());
                    const uint32_t base =
                        mrs_args::writer_common::WORDS_PER_PORT * ((mrs_args::writer_common::PORT_LINKS * d) + l);
                    port_words[base] = static_cast<uint32_t>(pv.x | (pv.y << 16));
                    port_words[base + 1] = (n_c << 8) | (n_entries << 16);
                }
            }
            for (const auto* c : mg.cores) {
                std::vector<uint32_t> args(mrs_args::writer_rt::COUNT, 0u);
                TT_FATAL(
                    c->i_r <= cw::W_FIELD_MASK && c->i_c <= cw::W_FIELD_MASK,
                    "matmul_reduce_scatter: core ({}, {}) in a packed argument",
                    c->i_r,
                    c->i_c);
                // other_ok: this core's writer may issue on NoC 0 (never on a stream sender, never dedicated)
                const uint32_t other_ok = (!mg.dynamic || mrs_is_stream_sender(*c, half, plan)) ? 0u : 1u;
                uint32_t word = c->i_r | (c->i_c << cw::W_I_C_SHIFT) | (c->link << cw::W_LINK_SHIFT) |
                                (other_ok << cw::W_OTHER_OK_SHIFT);
                for (uint32_t d = 0; d < 2; ++d) {
                    const std::vector<uint32_t> hs = plan.ring ? std::vector<uint32_t>{d} : live;
                    const auto lst = mrs_port_list(plan, hs, c->link);
                    uint32_t k = 0;
                    for (uint32_t i = 0; i < lst.size(); ++i) {
                        if (lst[i].first == h && lst[i].second == c) {
                            k = i;
                            break;
                        }
                    }
                    TT_FATAL(k < mrs_args::MAX_PORT_CORES, "matmul_reduce_scatter: port list index {}", k);
                    word |= k << (cw::W_INDEX_SHIFT + (8 * d));
                }
                args[mrs_args::writer_rt::CORE] = word;
                writer.runtime_args.emplace_back(CoreCoord(c->x, c->y), std::move(args));
            }
            {
                KernelDescriptor::RTArgList common;
                common.push_back(shared_t.buffer());  // writer_common::SHARED_ADDR
                common.push_back(out.buffer());       // writer_common::OUT_ADDR
                common.push_back(mailbox_buf);        // writer_common::MAILBOX_ADDR
                common.push_back(out_hi.buffer());    // writer_common::OUT_HI_ADDR
                common.append(port_words);            // writer_common::PORT0
                common.append(table);                 // writer_common::TABLE
                writer.emplace_common_runtime_args(common);
            }
            writer.config = DataMovementConfigDescriptor{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = noc_mode};
            TT_FATAL(
                reader.common_runtime_args.size() == mrs_args::reader_common::COUNT_FIXED + reader_table.size() &&
                    writer.common_runtime_args.size() == mrs_args::writer_common::COUNT_FIXED + table.size(),
                "matmul_reduce_scatter: common argument layout out of sync with matmul_reduce_scatter_args.hpp");
            readers[h].push_back(std::move(reader));
            writers[h].push_back(std::move(writer));
        }
        KernelDescriptor compute;
        compute.kernel_source = mrs_kernel("matmul_reduce_scatter_compute.cpp");
        compute.core_ranges = half_crs[h];
        compute.defines = table_defines;
        compute.named_compile_time_args = named({
            {"cb_shared_res", cb::SHARED_RES},
            {"cb_shared_str", cb::SHARED_STR},
            {"cb_stream", cb::STREAM},
            {"cb_partial", cb::PARTIAL},
            {"cb_land", cb::LAND},
            {"cb_finished", cb::FINISHED},
            {"sb_h", plan.sb_h},
            {"sb_w", plan.sb_w},
            {"rem_h", plan.rem_h},
            {"rem_w", plan.rem_w},
            {"finish_lag", plan.finish_lag},
            {"res_spread", plan.res_spread ? 1u : 0u},
            {"row_mop", plan.row_mop ? 1u : 0u},
            {"dest_res", plan.dest_res},
            {"cb_spill", cb::SPILL},
            {"dr_spill", plan.dr_spill},
            {"vw", plan.vw},
            {"narrow", plan.narrow},
            {"ff", plan.ff},
            {"merge", plan.merge},
        });
        for (const auto& c : plan.cores[h]) {
            std::vector<uint32_t> args(mrs_args::compute_rt::COUNT, 0u);
            args[mrs_args::compute_rt::CORE] = mrs_core_word(c);
            compute.runtime_args.emplace_back(CoreCoord(c.x, c.y), std::move(args));
        }
        compute.common_runtime_args = table;  // compute_common::TABLE
        compute.config = compute_config;
        computes[h] = std::move(compute);
    }

    // ---- multicast channels: streamed operand along each line of a half (reader, NoC 0); shared operand along the
    // other axis (writer, NoC 1), spanning both halves when their slices match
    const auto st_order = plan.stream_rows ? mc::McastCoreOrder::RowMajor : mc::McastCoreOrder::ColumnMajor;
    const auto sh_order = plan.stream_rows ? mc::McastCoreOrder::ColumnMajor : mc::McastCoreOrder::RowMajor;
    auto st_len = [&](uint32_t h) { return plan.stream_rows ? plan.halves[h].w : plan.halves[h].h; };
    auto sh_len = [&](uint32_t h) { return plan.stream_rows ? plan.halves[h].h : plan.halves[h].w; };
    auto sh_sender = [&](uint32_t n_line) {
        return mc::McastFixedSenderConfig{
            .sender_index = plan.sh_last ? n_line - 1 : 0,
            .placement = plan.sh_stagger ? mc::McastSenderPlacement::Staggered : mc::McastSenderPlacement::Uniform};
    };
    auto refs = [](std::vector<KernelDescriptor>& ks) {
        std::vector<std::reference_wrapper<KernelDescriptor>> r;
        r.reserve(ks.size());
        for (auto& k : ks) {
            r.emplace_back(k);
        }
        return r;
    };
    uint32_t sem_id = mrs_free_sem(desc, used_crs);
    if (plan.ms == 1) {
        for (const uint32_t h : live) {
            const mc::Mcast m(
                mesh,
                mc::McastConfig{.noc = NOC::NOC_0, .handshake = true},
                half_crs[h],
                st_len(h),
                plan.stagger
                    ? mc::McastFixedSenderConfig{.sender_index = 0, .placement = mc::McastSenderPlacement::Staggered}
                    : mc::McastFixedSenderConfig{},
                st_order);
            const auto r = refs(readers[h]);
            m.attach(desc, "stream", r, sem_id);
            sem_id = m.next_semaphore_id();
        }
    } else {
        // stream_multi_sender: the halves' cores are disjoint, so both halves reuse the same semaphore ids
        uint32_t sem_end = sem_id;
        for (const uint32_t h : live) {
            uint32_t sid = sem_id;
            for (uint32_t s = 0; s < plan.ms; ++s) {
                const mc::Mcast m(
                    mesh,
                    mc::McastConfig{.noc = NOC::NOC_0, .handshake = true},
                    half_crs[h],
                    st_len(h),
                    mc::McastFixedSenderConfig{
                        .sender_index = (s * st_len(h)) / plan.ms,
                        .placement =
                            plan.stagger ? mc::McastSenderPlacement::Staggered : mc::McastSenderPlacement::Uniform},
                    st_order);
                const auto r = refs(readers[h]);
                m.attach(desc, s == 0 ? std::string("stream") : "stream" + std::to_string(s), r, sid);
                sid = m.next_semaphore_id();
            }
            sem_end = std::max(sem_end, sid);
        }
        sem_id = sem_end;
    }
    if (plan.span_shared) {
        uint32_t n_line = 0;
        std::vector<std::reference_wrapper<KernelDescriptor>> r;
        for (const uint32_t h : live) {
            n_line += sh_len(h);
            for (auto& k : writers[h]) {
                r.emplace_back(k);
            }
        }
        const mc::Mcast m(
            mesh,
            mc::McastConfig{.noc = NOC::NOC_1, .handshake = true},
            used_list,
            n_line,
            sh_sender(n_line),
            sh_order);
        m.attach(desc, "shared", r, sem_id);
        sem_id = m.next_semaphore_id();
    } else {
        for (const uint32_t h : live) {
            const mc::Mcast m(
                mesh,
                mc::McastConfig{.noc = NOC::NOC_1, .handshake = true},
                half_crs[h],
                sh_len(h),
                sh_sender(sh_len(h)),
                sh_order);
            const auto r = refs(writers[h]);
            m.attach(desc, "shared", r, sem_id);
            sem_id = m.next_semaphore_id();
        }
    }

    // ---- ports
    const auto me = node(grp[pos]);
    std::array<std::optional<uint32_t>, 2> nbr;
    for (uint32_t d = 0; d < 2; ++d) {
        int32_t q = static_cast<int32_t>(pos) + (d == 0 ? 1 : -1);
        if (plan.ring) {
            q = (q + static_cast<int32_t>(G)) % static_cast<int32_t>(G);
        }
        if (q >= 0 && q < static_cast<int32_t>(G)) {
            nbr[d] = static_cast<uint32_t>(q);
        }
    }
    std::array<uint32_t, 2> half_words{};
    for (const uint32_t hh : live) {
        half_words[hh] =
            plan.halves[hh].n_row | (plan.halves[hh].n_col << 8) | (static_cast<uint32_t>(plan.cores[hh].size()) << 16);
    }
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> port_args;
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t l = 0; l < L; ++l) {
            const CoreCoord pcell = plan.ports[d][l].cell;
            auto [units, hs] = mrs_units_of(plan, pos, d);
            const auto clist = units.empty() ? decltype(mrs_port_list(plan, hs, l)){} : mrs_port_list(plan, hs, l);
            TT_FATAL(
                clist.size() <= mrs_args::MAX_PORT_CORES,
                "port ({}, {}) serves {} cores > {}",
                d,
                l,
                clist.size(),
                mrs_args::MAX_PORT_CORES);
            if (clist.empty()) {
                units.clear();
            }
            std::vector<uint32_t> unit_words;
            std::vector<uint32_t> slot_words;
            if (!units.empty()) {
                const auto& dsched = plan.chips[*nbr[d]];
                for (uint32_t k = 0; k < units.size(); ++k) {
                    const uint32_t p_idx = units[k];
                    std::array<uint32_t, 2> slot{};
                    std::array<uint32_t, 2> nrnc{};
                    uint32_t mask = 0;
                    for (const uint32_t hh : hs) {
                        std::vector<std::pair<const planner::Piece*, uint32_t>> arr;
                        for (const auto& apc : dsched[hh]) {
                            for (const auto& a : apc.arrs) {
                                if (a.d == d) {
                                    arr.emplace_back(&apc, a.slot);
                                }
                            }
                        }
                        TT_FATAL(arr.size() == units.size(), "send / arrival counts differ");
                        slot[hh] = arr[k].second;
                        const auto& pc = sched[hh][p_idx];
                        const auto* apc = arr[k].first;
                        TT_FATAL(
                            apc->o == pc.o && apc->cm == pc.cm && apc->cn == pc.cn && apc->rot == pc.rot,
                            "send / arrival pieces differ");
                        TT_FATAL(plan.halves[hh].rows[pc.cm].second < 256, "piece rows: 8 bits");
                        nrnc[hh] = plan.halves[hh].rows[pc.cm].second | (pc.rot << 8) |
                                   (plan.halves[hh].cols[pc.cn].second << 16);
                        mask |= 1u << hh;
                    }
                    unit_words.push_back(p_idx | (mask << 16));
                    unit_words.push_back(nrnc[0]);
                    unit_words.push_back(nrnc[1]);
                    slot_words.push_back(slot[0] | (slot[1] << 16));
                }
            }
            const auto peer = nbr[d];
            const auto [peer_units, peer_hs] = mrs_units_of(plan, peer, 1 - d);
            const bool send_ready = peer.has_value() && !peer_units.empty() && !mrs_port_list(plan, peer_hs, l).empty();
            const CoreCoord rv = virt(plan.ports[1 - d][l].cell);
            std::vector<uint32_t> args(mrs_args::port_rt::CORES, 0u);
            args[mrs_args::port_rt::SEND_READY] = send_ready ? 1u : 0u;
            args[mrs_args::port_rt::READY_X] = static_cast<uint32_t>(rv.x);
            args[mrs_args::port_rt::READY_Y] = static_cast<uint32_t>(rv.y);
            std::optional<tt::tt_fabric::FabricNodeId> pn;
            if (peer.has_value()) {
                pn = node(grp[*peer]);
                args[mrs_args::port_rt::DST_MESH_ID] = *pn->mesh_id;
                args[mrs_args::port_rt::DST_CHIP_ID] = pn->chip_id;
            }
            args[mrs_args::port_rt::N_CORES] = static_cast<uint32_t>(clist.size());
            args[mrs_args::port_rt::N_UNITS] = static_cast<uint32_t>(units.size());
            args[mrs_args::port_rt::HALF_WORD0] = half_words[0];
            args[mrs_args::port_rt::HALF_WORD1] = half_words[1];
            args[mrs_args::port_rt::CORE_CTR] = arrived_addr[d];
            for (const auto& [hh, c] : clist) {
                const CoreCoord vc = virt(CoreCoord(c->x, c->y));
                args.push_back(
                    static_cast<uint32_t>(vc.x | (vc.y << 8)) | (hh << 16) | (c->i_r << 17) | (c->i_c << 22));
                args.push_back(c->k);
            }
            args.insert(args.end(), unit_words.begin(), unit_words.end());
            args.insert(args.end(), slot_words.begin(), slot_words.end());
            args.push_back(d | (n_entries << 8));
            if (pn.has_value() && (!units.empty() || send_ready)) {
                const auto links = tt::tt_fabric::get_forwarding_link_indices(mesh, me, *pn);
                TT_FATAL(l < links.size(), "matmul_reduce_scatter: link {} of {} usable", l, links.size());
                tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
                    mesh, me, *pn, links[l], desc, pcell, args, tt::CoreType::WORKER);
            }
            port_args[{static_cast<uint32_t>(pcell.x), static_cast<uint32_t>(pcell.y)}] = std::move(args);
        }
    }
    // one port-sender kernel per NoC (NOC_0 first, as the Python's sorted NoC names)
    std::vector<KernelDescriptor> port_kernels;
    for (const NOC noc : {NOC::NOC_0, NOC::NOC_1}) {
        std::vector<CoreCoord> cells;
        for (const auto& per_d : plan.ports) {
            for (const auto& pc : per_d) {
                if (pc.noc == noc) {
                    cells.push_back(pc.cell);
                }
            }
        }
        if (cells.empty()) {
            continue;
        }
        std::sort(cells.begin(), cells.end());
        // ports may share a cell; one runtime-arg entry per core, as the Python's g_rt[x][y] assignment
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        KernelDescriptor ps;
        ps.kernel_source = mrs_kernel("matmul_reduce_scatter_port_sender.cpp");
        ps.core_ranges = mrs_cells(cells);
        TensorAccessorArgs(scratch_buf).append_to(ps.compile_time_args);
        ps.named_compile_time_args = {
            {"cb_finished", cb::FINISHED},
            {"d_fin", plan.d_fin},
            {"mailbox_stride", mrs_args::MAILBOX_STRIDE},
            {"sem_ack0", sem_ack0},
            {"push_r", n_entries},
            {"cb_land", cb::LAND},
            {"P", P},
            {"CN", CN},
            {"pkt_tiles", plan.pkt_tiles},
            {"group", plan.port_batch},
            {"tile_bytes", bf16_tb},
            {"land_dram", plan.land_dram ? 1u : 0u},
            {"n_land_slots", plan.n_land_slots},
            {"max_cores", mrs_args::MAX_PORT_CORES},
            {"any_order", plan.push_order},
            {"pack", plan.pack_bits},
            {"pk_tiles", plan.pk_tiles},
            {"pk_look", plan.pk_look},
            {"pk_seminc", 1u},
            {"compact", plan.compact},
            {"fold", plan.fold},
        };
        for (const auto& cell : cells) {
            ps.runtime_args.emplace_back(
                cell, port_args.at({static_cast<uint32_t>(cell.x), static_cast<uint32_t>(cell.y)}));
        }
        {
            KernelDescriptor::RTArgList common;
            common.push_back(scratch_buf);  // port_common::SCRATCH_ADDR
            common.push_back(ready_addr);   // port_common::READY_ADDR (per-mesh global semaphore)
            common.push_back(mailbox_buf);  // port_common::MAILBOX_ADDR
            ps.emplace_common_runtime_args(common);
        }
        TT_FATAL(ps.common_runtime_args.size() == mrs_args::port_common::COUNT, "port common args out of sync");
        ps.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = noc};
        port_kernels.push_back(std::move(ps));
    }

    // kernel order: per live half, its (reader, writer) per NoC-mode group, then its compute; the port senders last
    // (piece_kernel_index)
    for (const uint32_t h : live) {
        for (size_t g = 0; g < readers[h].size(); ++g) {
            desc.kernels.push_back(std::move(readers[h][g]));
            desc.kernels.push_back(std::move(writers[h][g]));
        }
        desc.kernels.push_back(std::move(*computes[h]));
    }
    for (auto& k : port_kernels) {
        desc.kernels.push_back(std::move(k));
    }
    return desc;
}

PieceMeshWorkloadFactory::cached_mesh_workload_t PieceMeshWorkloadFactory::create_mesh_workload(
    const MatmulReduceScatterParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MatmulReduceScatterInputs& t,
    MatmulReduceScatterOutputs& outputs) {
    const auto plan = plan_of(attrs, t);
    // kernel indices depend on the plan only, so they are the same in every chip's program and in a merged one
    const PieceKernelIndex idx = piece_kernel_index(*plan);
    MeshDevice& mesh = *t.input_tensor.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    auto add = [&](const ttnn::MeshCoordinateRange& range, Program program) {
        shared_variables_t sv;
        sv.stream_is_weight = plan->sd == -1;
        for (uint32_t h = 0; h < 2; ++h) {
            for (const uint32_t k : idx.readers[h]) {
                sv.readers.emplace_back(GetCommonRuntimeArgs(program, k));
            }
            for (const uint32_t k : idx.writers[h]) {
                sv.writers.emplace_back(GetCommonRuntimeArgs(program, k));
            }
        }
        if (plan->land_dram) {
            for (const uint32_t k : idx.port_senders) {
                sv.port_senders.emplace_back(GetCommonRuntimeArgs(program, k));
            }
        }
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(sv));
    };
    // The chips' programs differ in runtime-arg values: the piece tables (common args after the fixed address slots,
    // which hold the same address on every chip) and the port senders' per-core lists, whose lengths follow each
    // chip's core and unit counts (the kernel reads only what N_CORES / N_UNITS describe, so zero padding is safe).
    // Every kernel runs on the same cores on every chip (the plan's rectangles and port cells), so none needs to idle.
    ttnn::ProgramMergeOptions options;
    options.pad_runtime_args = true;
    mrs_build_merged_workload(
        mesh,
        tensor_coords,
        options,
        workload,
        [&](const ttnn::MeshCoordinate& coord) {
            return PieceProgramFactory::create_descriptor(attrs, t, outputs, coord);
        },
        add);
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void PieceMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const MatmulReduceScatterParams& attrs,
    const MatmulReduceScatterInputs& t,
    MatmulReduceScatterOutputs& outputs) {
    // The key pins every per-core arg, the piece tables and the per-mesh addresses (mailbox, semaphores);
    // a hit writes the tensor addresses only (with a DRAM landing, this call's pages too), computed once for every
    // program.
    const bool stream_is_weight = cached.shared_variables.begin()->second.stream_is_weight;
    const Tensor& shared_t = stream_is_weight ? t.input_tensor : t.weight;
    const Tensor& stream_t = stream_is_weight ? t.weight : t.input_tensor;
    const auto stream_addr = static_cast<uint32_t>(stream_t.buffer()->address());
    const auto shared_addr = static_cast<uint32_t>(shared_t.buffer()->address());
    const auto out_addr = static_cast<uint32_t>(outputs.at(0).buffer()->address());
    const auto out_hi_addr =
        static_cast<uint32_t>((attrs.split_width.has_value() ? outputs.at(1) : outputs.at(0)).buffer()->address());
    for (const auto& [range, sv] : cached.shared_variables) {
        for (const auto& reader : sv.readers) {
            reader.get()[mrs_args::reader_common::STREAM_ADDR] = stream_addr;
        }
        for (const auto& writer : sv.writers) {
            auto& args = writer.get();
            args[mrs_args::writer_common::SHARED_ADDR] = shared_addr;
            args[mrs_args::writer_common::OUT_ADDR] = out_addr;
            args[mrs_args::writer_common::OUT_HI_ADDR] = out_hi_addr;
        }
        if (t.landing.has_value()) {
            const auto landing_addr = static_cast<uint32_t>(t.landing->buffer()->address());
            for (const auto& reader : sv.readers) {
                reader.get()[mrs_args::reader_common::SCRATCH_ADDR] = landing_addr;
            }
            for (const auto& port : sv.port_senders) {
                port.get()[mrs_args::port_common::SCRATCH_ADDR] = landing_addr;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------- strip path

ProgramDescriptor StripProgramFactory::create_descriptor(
    const MatmulReduceScatterParams& attrs,
    const MatmulReduceScatterInputs& t,
    MatmulReduceScatterOutputs& outputs,
    const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate) {
    namespace scb = mrs_args::strip_cb;
    TT_FATAL(
        scb::MAX_ID < hal::get_num_dataflow_buffers(),
        "matmul_reduce_scatter: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        scb::MAX_ID,
        hal::get_num_dataflow_buffers());
    TT_FATAL(mesh_dispatch_coordinate.has_value(), "matmul_reduce_scatter: one program per mesh coordinate");
    const auto plan_ptr = strip_plan_of(attrs, t);
    TT_FATAL(plan_ptr != nullptr, "matmul_reduce_scatter: no strip plan");
    const planner::StripPlan& p = *plan_ptr;
    MeshDevice& mesh = *t.input_tensor.device();
    const StripMeshResources& res = strip_mesh_resources(mesh, p);
    const Tensor& output = outputs.at(0);

    const uint32_t G = p.G;
    const uint32_t Ht = p.Ht;
    const uint32_t Bt = p.Bt;
    const uint32_t Nt = p.Nt;
    const uint32_t Kt = p.Kt;
    const uint32_t KB = p.KB;
    const uint32_t mm_rows = p.mm_rows;
    const uint32_t mm_cols = p.mm_cols;
    const uint32_t m_band = p.m_band;
    const uint32_t strip = p.strip_tiles;
    const uint32_t pkt = p.packet_tiles;
    const uint32_t pps = p.packets_per_strip;
    const uint32_t num_links = p.num_links;
    const uint32_t bf16_tb = bf16_tile_bytes();
    const uint32_t w_tb = mrs_tile_bytes(t.weight.dtype());
    const uint32_t land_page_bytes = pkt * bf16_tb;
    const uint32_t unit_tiles = m_band * kStripColUnit;
    const uint32_t out_row_tiles = Nt / G;
    const uint32_t sps = Ht / num_links;  // strips per step per link
    const auto arrival_addr = static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res.sems[0]));
    const auto ready_addr = static_cast<uint32_t>(ttnn::global_semaphore::get_global_semaphore_address(res.sems[1]));
    Buffer* flag_buf = res.flags.buffer();
    TT_FATAL(
        t.landing.has_value() == !p.land_l1,
        "matmul_reduce_scatter: the DRAM landing pages must be given exactly when the plan lands in DRAM");
    Buffer* land_buf = t.landing.has_value() ? t.landing->buffer() : nullptr;

    const auto& coord = *mesh_dispatch_coordinate;
    const uint32_t mesh_cols = mesh.shape()[1];
    auto coord_index = [&](const std::pair<uint32_t, uint32_t>& rc) { return (rc.first * mesh_cols) + rc.second; };
    size_t gi = 0;
    const auto [group_index, s] = mrs_group_pos(p.groups, coord[0], coord[1], gi);
    const auto& grp = p.groups[group_index];
    const uint32_t me_idx = coord_index(grp[s]);
    const auto& ports = p.ports[me_idx];
    const auto& finals = p.finals[me_idx];
    auto virt = [&](const CoreCoord& logical) { return mesh.worker_core_from_logical_core(logical); };
    auto node = [&](const std::pair<uint32_t, uint32_t>& rc) {
        return mesh.get_fabric_node_id(ttnn::MeshCoordinate(rc.first, rc.second));
    };

    const CoreRangeSet mm_crs = mrs_rect(p.mm_logical_x.front(), 0, mm_cols, mm_rows);
    std::vector<CoreCoord> port_cores;
    std::vector<CoreCoord> final_cores;
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t l = 0; l < num_links; ++l) {
            port_cores.push_back(ports[d][l]);
            final_cores.push_back(finals[d][l]);
        }
    }
    const CoreRangeSet port_crs = mrs_cells(port_cores);
    const CoreRangeSet final_crs = mrs_cells(final_cores);
    const CoreRangeSet strip_crs = port_crs.merge(final_crs).merge_ranges();
    const CoreCoord dram = mesh.dram_grid_size();
    const auto num_banks = static_cast<uint32_t>(dram.x * dram.y);

    ProgramDescriptor desc;
    // ---- circular buffers. PARTIAL_OUT comes first on the matmul cores and LANDED_STRIP first on the ports and final
    // cores: circular buffers start at one L1 address on every core and chip, which is how the ports find the matmul
    // cores' partial units and the upstream chip finds the landing slots. Keep both first.
    desc.cbs.push_back(mrs_cb(scb::PARTIAL_OUT, p.max_rounds * unit_tiles, bf16_tb, tt::DataFormat::Float16_b, mm_crs));
    // L1 landing: every strip of a call has its own slot (the fabric writes it where the reader pushes it)
    desc.cbs.push_back(mrs_cb(
        scb::LANDED_STRIP,
        p.land_l1 ? p.land_tiles : kStripDepth * strip,
        bf16_tb,
        tt::DataFormat::Float16_b,
        strip_crs));
    desc.cbs.push_back(mrs_cb(scb::ACT_BAND, m_band * Kt, bf16_tb, tt::DataFormat::Float16_b, mm_crs));
    desc.cbs.push_back(mrs_cb(
        scb::WEIGHT_BLOCK, kStripWDepth * Kt * kStripColUnit, w_tb, cb_dataformat_for(t.weight.dtype()), mm_crs));
    if (KB < Kt) {
        desc.cbs.push_back(mrs_cb(scb::MM_INTERM, unit_tiles, fp32_tile_bytes(), tt::DataFormat::Float32, mm_crs));
    }
    for (const uint32_t idx : {scb::OWN_STRIP, scb::PASS_STRIP, scb::SUM_STRIP}) {
        desc.cbs.push_back(mrs_cb(idx, kStripDepth * strip, bf16_tb, tt::DataFormat::Float16_b, strip_crs));
    }

    const KernelDescriptor::Defines port_define =
        p.land_l1 ? KernelDescriptor::Defines{{"MRS_PORT", "1"}, {"MRS_L1_LAND", "1"}}
                  : KernelDescriptor::Defines{{"MRS_PORT", "1"}};
    KernelDescriptor::Defines final_define = port_define;
    final_define.emplace_back("MRS_FINAL", "1");
    const bool w_split = mm_rows >= 2 && Kt >= 2;
    const uint32_t w_half = w_split ? Kt / 2 : Kt;

    // ---- matmul cores
    std::vector<uint32_t> targets;
    for (const auto* group : {&ports, &finals}) {
        for (uint32_t d = 0; d < 2; ++d) {
            for (uint32_t l = 0; l < num_links; ++l) {
                const CoreCoord v = virt((*group)[d][l]);
                targets.push_back(static_cast<uint32_t>(v.x));
                targets.push_back(static_cast<uint32_t>(v.y));
            }
        }
    }
    KernelDescriptor mm_reader;
    mm_reader.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_reader.cpp");
    mm_reader.core_ranges = mm_crs;
    mm_reader.compile_time_args.assign(mrs_args::strip_mm_reader_ct::COUNT, 0u);
    {
        namespace ct = mrs_args::strip_mm_reader_ct;
        auto& v = mm_reader.compile_time_args;
        v[ct::CB_ACT_BAND] = scb::ACT_BAND;
        v[ct::CB_PARTIAL_OUT] = scb::PARTIAL_OUT;
        v[ct::M_BAND] = m_band;
        v[ct::KT] = Kt;
        v[ct::KB] = KB;
        v[ct::FINAL_FIRST_IDX] = (G - 1) * 2 * Ht;
        v[ct::UNIT_TILES] = unit_tiles;
        v[ct::MM_COLS] = mm_cols;
        v[ct::HT] = Ht;
        v[ct::NUM_LINKS] = num_links;
        v[ct::NUM_BANKS] = num_banks;
    }
    TensorAccessorArgs(*t.input_tensor.buffer()).append_to(mm_reader.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(t.input_tensor.buffer());  // strip_mm_reader_common::A_ADDR
        common.push_back(flag_buf);                 // strip_mm_reader_common::FLAG_ADDR
        common.append(targets);                     // strip_mm_reader_common::TARGETS
        mm_reader.emplace_common_runtime_args(common);
    }
    mm_reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_0, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    KernelDescriptor mm_writer;
    mm_writer.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_writer.cpp");
    mm_writer.core_ranges = mm_crs;
    mm_writer.compile_time_args.assign(mrs_args::strip_mm_writer_ct::COUNT, 0u);
    {
        namespace ct = mrs_args::strip_mm_writer_ct;
        auto& v = mm_writer.compile_time_args;
        v[ct::CB_WEIGHT_BLOCK] = scb::WEIGHT_BLOCK;
        v[ct::KT] = Kt;
        v[ct::KB] = KB;
        v[ct::NT] = Nt;
        v[ct::HT] = Ht;
        v[ct::BT] = Bt;
        v[ct::G] = G;
        v[ct::MM_COLS] = mm_cols;
        v[ct::NUM_BANKS] = num_banks;
        v[ct::W_HALF] = w_half;
        v[ct::W_DEPTH] = kStripWDepth;
        v[ct::CB_ACT_BAND] = scb::ACT_BAND;
        v[ct::BAND_TILES] = m_band * Kt;
    }
    TensorAccessorArgs(*t.weight.buffer()).append_to(mm_writer.compile_time_args);
    if (w_split) {
        mm_writer.defines.emplace_back("MRS_W_SPLIT", "1");
    }
    mm_writer.emplace_common_runtime_args({t.weight.buffer(), s});  // W_ADDR, S
    mm_writer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    KernelDescriptor mm_compute;
    mm_compute.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_compute.cpp");
    mm_compute.core_ranges = mm_crs;
    mm_compute.compile_time_args.assign(mrs_args::strip_mm_compute_ct::COUNT, 0u);
    {
        namespace ct = mrs_args::strip_mm_compute_ct;
        auto& v = mm_compute.compile_time_args;
        v[ct::CB_ACT_BAND] = scb::ACT_BAND;
        v[ct::CB_WEIGHT_BLOCK] = scb::WEIGHT_BLOCK;
        v[ct::CB_PARTIAL_OUT] = scb::PARTIAL_OUT;
        v[ct::CB_MM_INTERM] = scb::MM_INTERM;
        v[ct::M_BAND] = m_band;
        v[ct::COL_UNIT] = kStripColUnit;
        v[ct::KB] = KB;
        v[ct::KT] = Kt;
    }
    mm_compute.config = ComputeConfigDescriptor{
        .math_fidelity = attrs.math_fidelity, .fp32_dest_acc_en = true, .math_approx_mode = false};

    for (uint32_t i = 0; i < mm_rows; ++i) {
        for (uint32_t j = 0; j < mm_cols; ++j) {
            const CoreCoord core(p.mm_logical_x[j], i);
            const uint32_t rounds = j < Nt ? (Nt - j + mm_cols - 1) / mm_cols : 0;
            const uint32_t band_row0 = i * m_band;
            TT_FATAL(
                band_row0 < (1U << 16) && rounds < (1U << 16),
                "matmul_reduce_scatter: band row {} or {} rounds in a packed argument",
                band_row0,
                rounds);
            std::vector<uint32_t> rd(mrs_args::strip_mm_reader_rt::COUNT, 0u);
            rd[mrs_args::strip_mm_reader_rt::BAND] = band_row0 | (rounds << 16);
            rd[mrs_args::strip_mm_reader_rt::COL] = j | (((i * mm_cols) + j) << 16);
            mm_reader.runtime_args.emplace_back(core, std::move(rd));
            std::vector<uint32_t> wr(mrs_args::strip_mm_writer_rt::COUNT, 0u);
            wr[mrs_args::strip_mm_writer_rt::COL] = j | (rounds << 16);
            mm_writer.runtime_args.emplace_back(core, std::move(wr));
            std::vector<uint32_t> cp(mrs_args::strip_compute_rt::COUNT, 0u);
            cp[mrs_args::strip_compute_rt::COUNT_ARG] = rounds;
            mm_compute.runtime_args.emplace_back(core, std::move(cp));
        }
    }

    // A: one multicast group per grid row (staggered fixed sender, flag signal, no handshake)
    const mc::Mcast act_mc(
        mesh,
        mc::McastConfig{
            .noc = NOC::NOC_0, .handshake = false, .data_ready = dataflow_kernel_lib::DataReadySignal::Flag},
        mm_crs,
        mm_cols,
        mc::McastFixedSenderConfig{.sender_index = 0, .placement = mc::McastSenderPlacement::Staggered},
        mc::McastCoreOrder::RowMajor);
    {
        const std::array r{std::ref(mm_reader)};
        act_mc.attach(desc, "act", r, mrs_free_sem(desc, mm_crs));
    }
    // W: one multicast group per grid column, with a handshake (slots are reused)
    const mc::Mcast wgt_mc(
        mesh,
        mc::McastConfig{.noc = NOC::NOC_1, .handshake = true},
        mm_crs,
        mm_rows,
        mc::McastFixedSenderConfig{.sender_index = 0, .placement = mc::McastSenderPlacement::Staggered},
        mc::McastCoreOrder::ColumnMajor);
    {
        const std::array r{std::ref(mm_writer)};
        wgt_mc.attach(desc, "wgt", r, act_mc.next_semaphore_id());
    }
    if (w_split) {
        const mc::Mcast wgt2_mc(
            mesh,
            mc::McastConfig{.noc = NOC::NOC_1, .handshake = false},
            mm_crs,
            mm_rows,
            mc::McastFixedSenderConfig{.sender_index = mm_rows / 2, .placement = mc::McastSenderPlacement::Staggered},
            mc::McastCoreOrder::ColumnMajor);
        const std::array r{std::ref(mm_writer)};
        wgt2_mc.attach(desc, "wgt2", r, wgt_mc.next_semaphore_id());
    }

    // ---- port and final cores
    const std::array<uint32_t, 2> down{(s + 1) % G, (s + G - 1) % G};
    std::vector<uint32_t> mm_vx;
    std::vector<uint32_t> mm_vy;
    mm_vx.reserve(p.mm_logical_x.size());
    mm_vy.reserve(mm_rows);
    for (const uint32_t x : p.mm_logical_x) {
        mm_vx.push_back(static_cast<uint32_t>(virt(CoreCoord(x, 0)).x));
    }
    for (uint32_t q = 0; q < mm_rows; ++q) {
        mm_vy.push_back(static_cast<uint32_t>(virt(CoreCoord(p.mm_logical_x.front(), q)).y));
    }
    KernelDescriptor port_reader;
    port_reader.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_reader.cpp");
    port_reader.core_ranges = strip_crs;
    port_reader.compile_time_args.assign(mrs_args::strip_port_reader_ct::COUNT, 0u);
    {
        namespace ct = mrs_args::strip_port_reader_ct;
        auto& v = port_reader.compile_time_args;
        v[ct::CB_OWN_STRIP] = scb::OWN_STRIP;
        v[ct::CB_LANDED_STRIP] = scb::LANDED_STRIP;
        v[ct::CB_PASS_STRIP] = scb::PASS_STRIP;
        v[ct::STRIP_TILES] = strip;
        v[ct::UNIT_TILES] = unit_tiles;
        v[ct::MM_ROWS] = mm_rows;
        v[ct::MM_COLS] = mm_cols;
        v[ct::HT] = Ht;
        v[ct::G] = G;
        v[ct::PACKETS_PER_STRIP] = pps;
        v[ct::PACKET_TILES] = pkt;
        v[ct::INC_EVERY] = p.inc_every;
        v[ct::LAND_PAGE_BYTES] = land_page_bytes;
        v[ct::NUM_LINKS] = num_links;
        v[ct::NUM_FLAGS] = mm_rows * mm_cols;
    }
    if (land_buf != nullptr) {
        TensorAccessorArgs(land_buf).append_to(port_reader.compile_time_args);
    }
    {
        KernelDescriptor::RTArgList common;
        common.push_back(flag_buf);      // FLAG_ADDR
        common.push_back(arrival_addr);  // ARRIVAL_ADDR (per-mesh global semaphore)
        if (land_buf != nullptr) {       // LANDING_ADDR
            common.push_back(land_buf);
        } else {
            common.push_back(0u);
        }
        port_reader.emplace_common_runtime_args(common);
    }
    port_reader.defines = port_define;
    port_reader.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    const ComputeConfigDescriptor port_compute_cfg{.fp32_dest_acc_en = true};
    auto strip_compute = [&](const CoreRangeSet& cores, const KernelDescriptor::Defines& defines) {
        KernelDescriptor k;
        k.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_compute.cpp");
        k.core_ranges = cores;
        k.compile_time_args.assign(mrs_args::strip_port_compute_ct::COUNT, 0u);
        k.compile_time_args[mrs_args::strip_port_compute_ct::CB_OWN_STRIP] = scb::OWN_STRIP;
        k.compile_time_args[mrs_args::strip_port_compute_ct::CB_LANDED_STRIP] = scb::LANDED_STRIP;
        k.compile_time_args[mrs_args::strip_port_compute_ct::CB_SUM_STRIP] = scb::SUM_STRIP;
        k.compile_time_args[mrs_args::strip_port_compute_ct::STRIP_TILES] = strip;
        k.defines = defines;
        k.config = port_compute_cfg;
        return k;
    };
    KernelDescriptor port_compute = strip_compute(port_crs, port_define);
    KernelDescriptor final_compute = strip_compute(final_crs, final_define);

    KernelDescriptor final_writer;
    final_writer.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_writer.cpp");
    final_writer.core_ranges = final_crs;
    final_writer.compile_time_args.assign(mrs_args::strip_final_writer_ct::COUNT, 0u);
    {
        namespace ct = mrs_args::strip_final_writer_ct;
        auto& v = final_writer.compile_time_args;
        v[ct::CB_SUM_STRIP] = scb::SUM_STRIP;
        v[ct::STRIP_TILES] = strip;
        v[ct::HT] = Ht;
        v[ct::INC_EVERY] = p.inc_every;
        v[ct::OUT_ROW_TILES] = out_row_tiles;
        v[ct::NUM_FLAGS] = mm_rows * mm_cols;
        v[ct::NUM_LINKS] = num_links;
    }
    TensorAccessorArgs(*output.buffer()).append_to(final_writer.compile_time_args);
    {
        KernelDescriptor::RTArgList common;
        common.push_back(output.buffer());  // OUT_ADDR
        common.push_back(arrival_addr);     // ARRIVAL_ADDR
        common.push_back(flag_buf);         // FLAG_ADDR
        final_writer.emplace_common_runtime_args(common);
    }
    final_writer.defines = final_define;
    final_writer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = kStripWriterNoc, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    KernelDescriptor port_writer;
    port_writer.kernel_source = mrs_kernel("strip/matmul_reduce_scatter_writer.cpp");
    port_writer.core_ranges = port_crs;
    port_writer.compile_time_args.assign(mrs_args::strip_port_writer_ct::COUNT, 0u);
    {
        namespace ct = mrs_args::strip_port_writer_ct;
        auto& v = port_writer.compile_time_args;
        v[ct::CB_PASS_STRIP] = scb::PASS_STRIP;
        v[ct::CB_SUM_STRIP] = scb::SUM_STRIP;
        v[ct::STRIP_TILES] = strip;
        v[ct::HT] = Ht;
        v[ct::G] = G;
        v[ct::PACKETS_PER_STRIP] = pps;
        v[ct::PACKET_TILES] = pkt;
        v[ct::INC_EVERY] = p.inc_every;
        v[ct::LAND_PAGE_BYTES] = land_page_bytes;
        v[ct::NUM_FLAGS] = mm_rows * mm_cols;
        v[ct::NUM_LINKS] = num_links;
    }
    KernelDescriptor::RTArgList land_common;  // LANDING_ADDR
    if (land_buf != nullptr) {
        TensorAccessorArgs(land_buf).append_to(port_writer.compile_time_args);
        land_common.push_back(land_buf);
    } else {
        land_common.push_back(0u);
    }
    port_writer.emplace_common_runtime_args(land_common);
    port_writer.defines = port_define;
    port_writer.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0, .noc = kStripWriterNoc, .noc_mode = NOC_MODE::DM_DYNAMIC_NOC};

    const auto me = node(grp[s]);
    for (uint32_t d = 0; d < 2; ++d) {
        for (uint32_t l = 0; l < num_links; ++l) {
            const CoreCoord core = ports[d][l];
            const CoreCoord fcore = finals[d][l];
            const uint32_t land_base = ((d * num_links) + l) * p.land_pages_per_port;
            auto reader_args = [&](uint32_t t_first, uint32_t t_end, uint32_t stream_base) {
                std::vector<uint32_t> a(mrs_args::strip_port_reader_rt::MM_XY, 0u);
                a[mrs_args::strip_port_reader_rt::LAND_BASE] = land_base;
                a[mrs_args::strip_port_reader_rt::D] = d;
                a[mrs_args::strip_port_reader_rt::L] = l;
                a[mrs_args::strip_port_reader_rt::T_FIRST] = t_first;
                a[mrs_args::strip_port_reader_rt::T_END] = t_end;
                a[mrs_args::strip_port_reader_rt::STREAM_BASE] = stream_base;
                a.insert(a.end(), mm_vx.begin(), mm_vx.end());
                a.insert(a.end(), mm_vy.begin(), mm_vy.end());
                return a;
            };
            port_reader.runtime_args.emplace_back(core, reader_args(0, G - 1, 0));
            port_reader.runtime_args.emplace_back(fcore, reader_args(G - 1, G, (G - 2) * sps));
            port_compute.runtime_args.emplace_back(core, std::vector<uint32_t>{(G - 2) * sps});
            final_compute.runtime_args.emplace_back(fcore, std::vector<uint32_t>{sps});
            std::vector<uint32_t> fw(mrs_args::strip_final_writer_rt::COUNT, 0u);
            fw[mrs_args::strip_final_writer_rt::OUT_ROW0] = 0;
            fw[mrs_args::strip_final_writer_rt::OUT_COL0] = d == 0 ? 0 : Bt - 1;
            fw[mrs_args::strip_final_writer_rt::COL_REVERSED] = d;
            fw[mrs_args::strip_final_writer_rt::L] = l;
            final_writer.runtime_args.emplace_back(fcore, std::move(fw));

            const auto& peer = grp[down[d]];
            const uint32_t peer_idx = coord_index(peer);
            const CoreCoord dv = virt(p.ports[peer_idx][d][l]);      // reads what I write: its arrival counter
            const CoreCoord rv = virt(p.ports[peer_idx][1 - d][l]);  // writes into this chip: my ready goes to it
            const CoreCoord fv = virt(p.finals[peer_idx][d][l]);     // adds and stores the peer's own block
            const auto pn = node(peer);
            KernelDescriptor::RTArgList pw;
            pw.push_back(arrival_addr);  // ARRIVAL_ADDR
            pw.push_back(ready_addr);    // READY_ADDR
            pw.push_back(flag_buf);      // FLAG_ADDR
            pw.push_back(land_base);
            pw.push_back(static_cast<uint32_t>(dv.x));
            pw.push_back(static_cast<uint32_t>(dv.y));
            pw.push_back(static_cast<uint32_t>(rv.x));
            pw.push_back(static_cast<uint32_t>(rv.y));
            pw.push_back(static_cast<uint32_t>(fv.x));
            pw.push_back(static_cast<uint32_t>(fv.y));
            pw.push_back(static_cast<uint32_t>(*pn.mesh_id));
            pw.push_back(static_cast<uint32_t>(pn.chip_id));
            std::vector<uint32_t> fabric_args;
            tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
                mesh, me, pn, p.links[me_idx][d][l], desc, core, fabric_args, tt::CoreType::WORKER);
            pw.append(fabric_args);  // strip_port_writer_rt::FABRIC
            port_writer.emplace_runtime_args(core, pw);
        }
    }

    // fixed kernel order (strip_kernel)
    desc.kernels.push_back(std::move(mm_reader));
    desc.kernels.push_back(std::move(mm_writer));
    desc.kernels.push_back(std::move(mm_compute));
    desc.kernels.push_back(std::move(port_reader));
    desc.kernels.push_back(std::move(port_compute));
    desc.kernels.push_back(std::move(final_compute));
    desc.kernels.push_back(std::move(port_writer));
    desc.kernels.push_back(std::move(final_writer));
    TT_FATAL(desc.kernels.size() == mrs_args::strip_kernel::COUNT, "strip kernel order out of sync");
    return desc;
}

StripMeshWorkloadFactory::cached_mesh_workload_t StripMeshWorkloadFactory::create_mesh_workload(
    const MatmulReduceScatterParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const MatmulReduceScatterInputs& t,
    MatmulReduceScatterOutputs& outputs) {
    namespace sk = mrs_args::strip_kernel;
    MeshDevice& mesh = *t.input_tensor.device();
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    auto add = [&](const ttnn::MeshCoordinateRange& range, Program program) {
        const shared_variables_t sv{
            .mm_reader = GetCommonRuntimeArgs(program, sk::MM_READER),
            .mm_writer = GetCommonRuntimeArgs(program, sk::MM_WRITER),
            .final_writer = GetCommonRuntimeArgs(program, sk::FINAL_WRITER),
            .port_reader = GetCommonRuntimeArgs(program, sk::PORT_READER),
            .port_writer = GetCommonRuntimeArgs(program, sk::PORT_WRITER),
        };
        workload.add_program(range, std::move(program));
        shared.emplace(range, sv);
    };
    // Each chip places its port and final cores by its own links, so the port kernels and the strip CBs can run on
    // other cores per chip; none of them can idle, so such programs stay one per chip (the merge returns nullopt).
    const ttnn::ProgramMergeOptions options;
    mrs_build_merged_workload(
        mesh,
        tensor_coords,
        options,
        workload,
        [&](const ttnn::MeshCoordinate& coord) {
            return StripProgramFactory::create_descriptor(attrs, t, outputs, coord);
        },
        add);
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void StripMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached,
    const MatmulReduceScatterParams& /*attrs*/,
    const MatmulReduceScatterInputs& t,
    MatmulReduceScatterOutputs& outputs) {
    // The key pins every per-core arg and the per-mesh addresses (flags, semaphores); a hit writes A, W and
    // the output, and with a DRAM landing this call's pages, computed once for every program.
    const auto a_addr = static_cast<uint32_t>(t.input_tensor.buffer()->address());
    const auto w_addr = static_cast<uint32_t>(t.weight.buffer()->address());
    const auto out_addr = static_cast<uint32_t>(outputs.at(0).buffer()->address());
    for (const auto& [range, sv] : cached.shared_variables) {
        sv.mm_reader.get()[mrs_args::strip_mm_reader_common::A_ADDR] = a_addr;
        sv.mm_writer.get()[mrs_args::strip_mm_writer_common::W_ADDR] = w_addr;
        sv.final_writer.get()[mrs_args::strip_final_writer_common::OUT_ADDR] = out_addr;
        if (t.landing.has_value()) {
            const auto landing_addr = static_cast<uint32_t>(t.landing->buffer()->address());
            sv.port_reader.get()[mrs_args::strip_port_reader_common::LANDING_ADDR] = landing_addr;
            sv.port_writer.get()[mrs_args::strip_port_writer_common::LANDING_ADDR] = landing_addr;
        }
    }
}

}  // namespace ttnn::operations::matmul_reduce_scatter
