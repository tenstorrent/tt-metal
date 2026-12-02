// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The gather engine of deepseek_v41_flash_d_p (GE.1): the engine program (a home core and one port core a fabric
// direction and link, on the gather sub-device's cores) and the signal program (one core of the compute side). Every
// per-call value is a runtime-arg slot the override rewrites (the chunk_program pattern: one program a geometry).

#include "gather_engine_program_factory.hpp"

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

namespace ttnn::operations::bringup::gather_engine {

using namespace tt::tt_metal;

namespace {

constexpr const char* kKernelDir = "ttnn/ttnn/bringup/gather_engine_ttnn/device/kernels/";

using Arg = std::variant<uint32_t, Buffer*>;

std::string kernel_path(const char* name) { return std::string(kKernelDir) + name; }

CoreRangeSet cells(const std::vector<CoreCoord>& cores) {
    std::vector<CoreRange> ranges;
    ranges.reserve(cores.size());
    for (const auto& c : cores) {
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges);
}

CBDescriptor byte_cb(uint32_t bytes, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = bytes,
        .core_ranges = cores,
        .format_descriptors = {CBFormatDescriptor{
            .buffer_index = 0, .data_format = tt::DataFormat::UInt8, .page_size = bytes}},
    };
}

KernelDescriptor dm_kernel(const char* name, const CoreRangeSet& crs, std::vector<uint32_t> ct) {
    KernelDescriptor k;
    k.kernel_source = kernel_path(name);
    k.core_ranges = crs;
    k.compile_time_args = std::move(ct);
    k.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default};
    return k;
}

struct Args {
    uint32_t kernel;
    CoreCoord core;
    const std::vector<Tensor>& io;
    const std::vector<uint32_t>& values;
    std::vector<SlotRef>& slots;
    std::vector<Arg> a;

    void u(uint32_t v) { a.emplace_back(v); }
    void us(const std::vector<uint32_t>& vs) {
        for (uint32_t v : vs) {
            a.emplace_back(v);
        }
    }
    void io_addr(uint32_t i) {
        slots.push_back(SlotRef{.kernel = kernel, .core = core, .index = static_cast<uint32_t>(a.size()), .src = i});
        a.emplace_back(io.at(i).buffer());
    }
    void value(uint32_t j) {
        slots.push_back(
            SlotRef{.kernel = kernel, .core = core, .index = static_cast<uint32_t>(a.size()), .src = kValue + j});
        a.emplace_back(values.at(j));
    }
    void fabric(
        tt::tt_metal::distributed::MeshDevice& mesh,
        const tt::tt_metal::distributed::MeshCoordinate& src,
        const tt::tt_metal::distributed::MeshCoordinate& peer,
        uint32_t link,
        ProgramDescriptor& prog) {
        std::vector<uint32_t> f;
        tt::tt_fabric::append_fabric_connection_rt_args<ProgramDescriptor>(
            mesh,
            mesh.get_fabric_node_id(src),
            mesh.get_fabric_node_id(peer),
            link,
            prog,
            core,
            f,
            tt::CoreType::WORKER);
        us(f);
    }
    void emit(KernelDescriptor& k) { k.emplace_runtime_args(core, a); }
};

void common_values(
    KernelDescriptor& k, uint32_t kernel, const std::vector<uint32_t>& values, std::vector<SlotRef>& slots) {
    k.common_runtime_args.reserve(values.size());
    for (uint32_t i = 0; i < values.size(); ++i) {
        slots.push_back(SlotRef{.kernel = kernel, .core = {}, .index = i, .src = kValue + i, .common = true});
        k.common_runtime_args.push_back(values[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------- engine
ProgramDescriptor engine(
    const EnginePlan& p,
    const std::vector<Tensor>& io,
    const std::vector<uint32_t>& values,
    uint32_t q,
    std::vector<SlotRef>& slots) {
    auto& mesh = *io.at(0).device();
    const auto& k = p.consts;
    const uint32_t n = k.at(0), B = k.at(5), TW = k.at(7), payload = k.at(8), nslot = k.at(9);
    const uint32_t r = q / p.cols, c = q % p.cols;
    const CoreCoord hc{k.at(10), k.at(11)};
    const uint32_t ncores = k.at(12);
    std::vector<CoreCoord> port_cores;
    for (uint32_t i = 0; i < ncores; ++i) {
        port_cores.push_back(CoreCoord{k.at(13 + (2 * i)), k.at(14 + (2 * i))});
    }
    const auto& g = p.groups.at(q);
    const uint32_t nports = static_cast<uint32_t>(g.size() / 4);
    TT_FATAL(nports <= ncores, "gather_engine: {} ports, {} port cores", nports, ncores);
    TT_FATAL(p.sems.size() == 2 + nslot, "gather_engine: sems [ctl, cur, slot x {}]", nslot);
    std::vector<CoreCoord> pcs(port_cores.begin(), port_cores.begin() + nports);
    std::vector<CoreCoord> allc{hc};
    allc.insert(allc.end(), pcs.begin(), pcs.end());
    const CoreRangeSet all_crs = cells(allc);
    ProgramDescriptor prog;
    // (desc page, 2 B payload slots, GZ.1's walk scratch: 3 x 32 words, alignment)
    prog.cbs.push_back(byte_cb((2 * B * payload) + (TW * 4) + 512 + 64, all_crs));
    std::vector<uint32_t> ct(k.begin(), k.begin() + 10);
    TensorAccessorArgs(*io.at(0).buffer()).append_to(ct);
    const CoreCoord hv = mesh.worker_core_from_logical_core(hc);
    std::vector<uint32_t> ids(n);
    for (uint32_t d = 0; d < n; ++d) {
        ids[d] = static_cast<uint32_t>(
            mesh.get_fabric_node_id(tt::tt_metal::distributed::MeshCoordinate(d / p.cols, d % p.cols)).chip_id);
    }
    std::vector<uint32_t> slot_addrs(p.sems.begin() + 2, p.sems.end());
    // home: [table, me, ctl, cur, slot addr x NSLOT, ci = 0 (GZ.1: its progress page)]
    KernelDescriptor kh = dm_kernel("engine_home.cpp", cells({hc}), ct);
    {
        Args a{.kernel = 0, .core = hc, .io = io, .values = values, .slots = slots, .a = {}};
        a.io_addr(0);
        a.us({q, p.sems.at(0), p.sems.at(1)});
        a.us(slot_addrs);
        a.u(0);
        a.emit(kh);
    }
    common_values(kh, 0, values, slots);
    prog.kernels.push_back(std::move(kh));
    if (nports > 0) {
        // ports: [table, me, ctl, cur, slot addr x NSLOT, peer chip, mesh id, link, hx, hy, ci, chip id x N, conn..]
        KernelDescriptor kp = dm_kernel("engine_port.cpp", cells(pcs), ct);
        for (uint32_t i = 0; i < nports; ++i) {
            const uint32_t pr = g[4 * i], pc = g[(4 * i) + 1], link_id = g[(4 * i) + 2], li = g[(4 * i) + 3];
            const auto pn = mesh.get_fabric_node_id(tt::tt_metal::distributed::MeshCoordinate(pr, pc));
            Args a{.kernel = 1, .core = pcs[i], .io = io, .values = values, .slots = slots, .a = {}};
            a.io_addr(0);
            a.us({q, p.sems.at(0), p.sems.at(1)});
            a.us(slot_addrs);
            a.us({static_cast<uint32_t>(pn.chip_id), static_cast<uint32_t>(*pn.mesh_id), li});
            a.us({static_cast<uint32_t>(hv.x), static_cast<uint32_t>(hv.y)});
            a.u(1 + i);  // (GZ.1: its progress page)
            a.us(ids);
            a.fabric(
                mesh,
                tt::tt_metal::distributed::MeshCoordinate(r, c),
                tt::tt_metal::distributed::MeshCoordinate(pr, pc),
                link_id,
                prog);
            a.emit(kp);
        }
        common_values(kp, 1, values, slots);
        prog.kernels.push_back(std::move(kp));
    }
    return prog;
}

// ---------------------------------------------------------------------------------------------------------- signal
ProgramDescriptor signal(
    const EnginePlan& p,
    const std::vector<Tensor>& io,
    const std::vector<uint32_t>& values,
    std::vector<SlotRef>& slots) {
    auto& mesh = *io.at(0).device();
    const auto& k = p.consts;
    const CoreCoord sc{k.at(0), k.at(1)};
    const uint32_t n = k.at(2);
    ProgramDescriptor prog;
    KernelDescriptor kd = dm_kernel("engine_signal.cpp", cells({sc}), {});
    Args a{.kernel = 0, .core = sc, .io = io, .values = values, .slots = slots, .a = {}};
    a.value(0);
    a.us({p.sems.at(0), n});
    for (uint32_t i = 0; i < n; ++i) {
        const CoreCoord v = mesh.worker_core_from_logical_core(CoreCoord{k.at(3 + (2 * i)), k.at(4 + (2 * i))});
        a.us({static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y)});
    }
    a.emit(kd);
    prog.kernels.push_back(std::move(kd));
    return prog;
}

// ---------------------------------------------------------------------------------------------------------- select
// IX.2: the selective history fetch of one KV source (select_common.hpp): W worker cores build this chip's request
// bitmaps from its top-k rows, merge them per owner and remap the top-k ids to the compact rows; the ports exchange
// the requests and send each requester its selected records packed into full payloads; the home core leads the
// phases, copies the chip's own selected rows and waits for every arrival.
ProgramDescriptor select(
    const EnginePlan& p,
    const std::vector<Tensor>& io,
    const std::vector<uint32_t>& values,
    uint32_t q,
    std::vector<SlotRef>& slots) {
    auto& mesh = *io.at(0).device();
    const auto& k = p.consts;
    const uint32_t n = k.at(0), W = k.at(6), RB = k.at(7), QR = k.at(8), KW = k.at(9), SL = k.at(10);
    const uint32_t r = q / p.cols, c = q % p.cols;
    const CoreCoord hc{k.at(11), k.at(12)};
    const uint32_t ncores = k.at(13);
    std::vector<CoreCoord> port_cores;
    for (uint32_t i = 0; i < ncores; ++i) {
        port_cores.push_back(CoreCoord{k.at(14 + (2 * i)), k.at(15 + (2 * i))});
    }
    std::vector<CoreCoord> workers;
    const uint32_t w0 = 14 + (2 * ncores);
    for (uint32_t i = 0; i < W; ++i) {
        workers.push_back(CoreCoord{k.at(w0 + (2 * i)), k.at(w0 + 1 + (2 * i))});
    }
    const auto& g = p.groups.at(q);
    const uint32_t nports = static_cast<uint32_t>(g.size() / 4);
    TT_FATAL(nports <= ncores, "gather_engine select: {} ports, {} port cores", nports, ncores);
    TT_FATAL(p.sems.size() == 5, "gather_engine select: sems [requests, data, barrier, expected, go]");
    std::vector<CoreCoord> pcs(port_cores.begin(), port_cores.begin() + nports);
    const uint32_t page = io.at(1).buffer()->page_size();
    const uint32_t rows_w = (QR + W - 1) / W;
    ProgramDescriptor prog;
    std::vector<uint32_t> ct(k.begin(), k.begin() + 11);
    TensorAccessorArgs(*io.at(0).buffer()).append_to(ct);
    const CoreCoord hv = mesh.worker_core_from_logical_core(hc);
    std::vector<uint32_t> ids(n);
    for (uint32_t d = 0; d < n; ++d) {
        ids[d] = static_cast<uint32_t>(
            mesh.get_fabric_node_id(tt::tt_metal::distributed::MeshCoordinate(d / p.cols, d % p.cols)).chip_id);
    }
    std::vector<uint32_t> wxy, pxy;
    for (const auto& wc : workers) {
        const CoreCoord v = mesh.worker_core_from_logical_core(wc);
        wxy.push_back(static_cast<uint32_t>(v.x));
        wxy.push_back(static_cast<uint32_t>(v.y));
    }
    for (const auto& pc : pcs) {
        const CoreCoord v = mesh.worker_core_from_logical_core(pc);
        pxy.push_back(static_cast<uint32_t>(v.x));
        pxy.push_back(static_cast<uint32_t>(v.y));
    }
    const uint32_t sem_req = p.sems.at(0), sem_data = p.sems.at(1), sem_bar = p.sems.at(2), sem_exp = p.sems.at(3),
                   sem_go = p.sems.at(4);
    // home: [pos, out, scr, me, page, req, data, barrier, expected, go, W, ports, (x, y) x W, (x, y) x ports]
    {
        const CoreRangeSet hcrs = cells({hc});
        prog.cbs.push_back(byte_cb(RB + (SL * page) + 128, hcrs));
        KernelDescriptor kh = dm_kernel("select_home.cpp", hcrs, ct);
        Args a{.kernel = 0, .core = hc, .io = io, .values = values, .slots = slots, .a = {}};
        a.io_addr(0);
        a.io_addr(1);
        a.io_addr(2);
        a.us({q, page, sem_req, sem_data, sem_bar, sem_exp, sem_go, W, nports});
        a.us(wxy);
        a.us(pxy);
        a.emit(kh);
        common_values(kh, 0, values, slots);
        prog.kernels.push_back(std::move(kh));
    }
    // workers: [pos, out, scr, me, w, hx, hy, barrier, expected, go, (x, y) x W]
    {
        const CoreRangeSet wcrs = cells(workers);
        prog.cbs.push_back(byte_cb((3 * n * RB) + (rows_w * KW * 4) + (W * RB) + 128, wcrs));
        KernelDescriptor kw = dm_kernel("select_worker.cpp", wcrs, ct);
        for (uint32_t i = 0; i < W; ++i) {
            Args a{.kernel = 1, .core = workers[i], .io = io, .values = values, .slots = slots, .a = {}};
            a.io_addr(0);
            a.io_addr(1);
            a.io_addr(2);
            a.us({q, i, static_cast<uint32_t>(hv.x), static_cast<uint32_t>(hv.y), sem_bar, sem_exp, sem_go});
            a.us(wxy);
            a.emit(kw);
        }
        common_values(kw, 1, values, slots);
        prog.kernels.push_back(std::move(kw));
    }
    if (nports > 0) {
        // ports: [pos, out, scr, me, page, hx, hy, requests, data, go, peer chip, mesh id, link, chip id x N, conn..]
        const CoreRangeSet pcrs = cells(pcs);
        prog.cbs.push_back(byte_cb((2 * SL * page) + (33 * RB) + 128, pcrs));
        KernelDescriptor kp = dm_kernel("select_port.cpp", pcrs, ct);
        for (uint32_t i = 0; i < nports; ++i) {
            const uint32_t pr = g[4 * i], pc = g[(4 * i) + 1], link_id = g[(4 * i) + 2], li = g[(4 * i) + 3];
            const auto pn = mesh.get_fabric_node_id(tt::tt_metal::distributed::MeshCoordinate(pr, pc));
            Args a{.kernel = 2, .core = pcs[i], .io = io, .values = values, .slots = slots, .a = {}};
            a.io_addr(0);
            a.io_addr(1);
            a.io_addr(2);
            a.us({q, page, static_cast<uint32_t>(hv.x), static_cast<uint32_t>(hv.y), sem_req, sem_data, sem_go});
            a.us({static_cast<uint32_t>(pn.chip_id), static_cast<uint32_t>(*pn.mesh_id), li});
            a.us(ids);
            a.fabric(
                mesh,
                tt::tt_metal::distributed::MeshCoordinate(r, c),
                tt::tt_metal::distributed::MeshCoordinate(pr, pc),
                link_id,
                prog);
            a.emit(kp);
        }
        common_values(kp, 2, values, slots);
        prog.kernels.push_back(std::move(kp));
    }
    return prog;
}

}  // namespace

ProgramDescriptor GatherEngineProgramFactory::create_descriptor(
    const GatherEngineParams& attrs,
    const GatherEngineInputs& tensor_args,
    const ttnn::MeshCoordinate& coord,
    std::vector<SlotRef>& slots) {
    const EnginePlan& p = *attrs.plan;
    const uint32_t q = (coord[0] * p.cols) + (coord.dims() > 1 ? coord[1] : 0);
    switch (p.kind) {
        case EngineKind::ENGINE: return engine(p, tensor_args.io, attrs.values, q, slots);
        case EngineKind::SIGNAL: return signal(p, tensor_args.io, attrs.values, slots);
        case EngineKind::SELECT: return select(p, tensor_args.io, attrs.values, q, slots);
    }
    TT_THROW("gather_engine: unknown kind {}", static_cast<uint32_t>(p.kind));
}

GatherEngineMeshWorkloadFactory::cached_mesh_workload_t GatherEngineMeshWorkloadFactory::create_mesh_workload(
    const GatherEngineParams& attrs,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const GatherEngineInputs& tensor_args,
    Tensor& /*output*/) {
    const EnginePlan& p = *attrs.plan;
    std::vector<ttnn::MeshCoordinateRange> ranges;
    const uint32_t R = p.rows, C = p.cols;
    TT_FATAL(tensor_coords.coords().size() == R * C, "gather_engine: io on every chip of the {}x{} mesh", R, C);
    if (p.kind == EngineKind::SIGNAL) {
        ranges.emplace_back(ttnn::MeshCoordinate(0, 0), ttnn::MeshCoordinate(R - 1, C - 1));
    } else {
        for (const auto& coord : tensor_coords.coords()) {
            ranges.emplace_back(coord);
        }
    }
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared;
    for (const auto& range : ranges) {
        std::vector<SlotRef> slots;
        Program program{GatherEngineProgramFactory::create_descriptor(attrs, tensor_args, range.start_coord(), slots)};
        shared_variables_t sv;
        sv.patches.reserve(slots.size());
        for (const auto& s : slots) {
            auto* args =
                s.common ? &GetCommonRuntimeArgs(program, s.kernel) : &GetRuntimeArgs(program, s.kernel, s.core);
            sv.patches.push_back(Patch{.args = args, .index = s.index, .src = s.src});
        }
        workload.add_program(range, std::move(program));
        shared.emplace(range, std::move(sv));
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared)};
}

void GatherEngineMeshWorkloadFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const GatherEngineParams& attrs,
    const GatherEngineInputs& tensor_args,
    Tensor& /*output*/) {
    const auto& io = tensor_args.io;
    std::vector<uint32_t> addr(io.size());
    for (size_t i = 0; i < io.size(); ++i) {
        addr[i] = io[i].buffer()->address();
    }
    const auto& values = attrs.values;
    for (auto& [range, sv] : cached_workload.shared_variables) {
        for (const Patch& p : sv.patches) {
            (*p.args)[p.index] = p.src >= kValue ? values[p.src - kValue] : addr[p.src];
        }
    }
}

}  // namespace ttnn::operations::bringup::gather_engine
