// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// automatmul PIPE device operation, program and host entry (pipe_device_operation.hpp; DESIGN.md 2.74).
//
// The program is first written as a ProgramDescriptor (the form the DRAM audit, guard::dram, reads: kernels, NoCs,
// compile-time and runtime args, defines, CBs), checked like every native program, and then lowered one to one into a
// Metal 2.0 ProgramSpec: CB i -> DFB i (the ids are the declaration order, so the kernels' CB-index args hold; each
// kernel static_asserts it), compile-time args -> compile-time varargs, runtime args -> runtime varargs (positional
// in both, as the classic API reads them), plus what only Metal 2.0 has: the pipe parameters, the relay DFB over the
// pipes' rings, the pipe binding of pipe_in1.cpp, the output DFB borrowed from the output tensor.

#include "pipe_device_operation.hpp"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "../../automatmul.hpp"
#include "../amm_debug.hpp"
#include "../amm_dram_audit.hpp"
#include "../amm_hw.hpp"
#include "../amm_unary.hpp"
#include "../model/call_path.hpp"
#include "../model/noc.hpp"
#include "../amm_lock_scheme.hpp"
#include "../arg_tables.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttnn::experimental::prim::automatmul::pipe {

using namespace tt::tt_metal;
namespace metal_exp = tt::tt_metal::experimental;
namespace anoc = ttnn::experimental::prim::automatmul::noc;

namespace {

[[noreturn]] void refuse(const std::string& m) { throw std::invalid_argument("automatmul: prefetcher_pipes: " + m); }

void combine(uint64_t& h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }

Fidelity fid_of(const std::string& f) {
    if (f == "LoFi") {
        return Fidelity::LoFi;
    }
    if (f == "HiFi2") {
        return Fidelity::HiFi2;
    }
    if (f == "HiFi4") {
        return Fidelity::HiFi4;
    }
    refuse("math_fidelity must be LoFi, HiFi2 or HiFi4, got " + f);
}

MathFidelity fidelity(Fidelity f) {
    switch (f) {
        case Fidelity::LoFi: return MathFidelity::LoFi;
        case Fidelity::HiFi2: return MathFidelity::HiFi2;
        case Fidelity::HiFi4: return MathFidelity::HiFi4;
    }
    return MathFidelity::LoFi;
}

bool is_tile32(const Tensor& t) {
    const auto tile = t.tensor_spec().tile();
    return t.layout() == Layout::TILE && tile.get_height() == 32 && tile.get_width() == 32;
}

CBFormatDescriptor cbfmt(uint32_t index, tt::DataFormat f, uint32_t page) {
    CBFormatDescriptor d;
    d.buffer_index = static_cast<uint8_t>(index);
    d.data_format = f;
    d.page_size = page;
    return d;
}

// CB / DFB indices (declaration order) and names
inline constexpr uint32_t kIn0 = 0, kIn1 = 1, kOut = 2, kPart = 3, kBias = 4;
const char* const kDfbName[6] = {"in0", "in1", "out", "part", "bias", "tl"};
inline constexpr uint32_t kKin0 = 0, kKin1 = 1, kKcomp = 2;  // kernel order
const char* const kKName[3] = {"in0", "in1", "compute"};

CoreRangeSet cores_of(const std::vector<CoreCoord>& v) {
    std::vector<CoreRange> rr;
    rr.reserve(v.size());
    for (const auto& c : v) {
        rr.emplace_back(c, c);
    }
    // GCB5 (DESIGN.md 2.74 "Dispatch"): merged into rectangles: each range is a kernel group (a launch command and a
    // config destination per launch); one range per core cost R of them (ring32: 32, ff1_r64_stream: 64)
    return CoreRangeSet(rr).merge_ranges();
}

// the relay's tiles: the pipes' ring cut to whole entries (the pipe skips the trailing gap at the wrap)
// GCB4: the untilize staging DFB's id = its declaration position (declared last: a Metal 2.0 DFB id is the declaration
// order, and part / bias are declared only when used)
uint32_t tl_id(const PipeParams& a) {
    const bool part = a.plan.spill != 0 || a.shape.bias;
    return part ? (a.shape.bias ? 5u : 4u) : 3u;
}

// GCB4 transpose_a: the raw (as-stored) activation DFB, declared last
uint32_t raw_id(const PipeParams& a) { return tl_id(a) + (a.shape.untilize ? 1u : 0u); }

// GCB10 availability order: pipe_in1's one-word choice of order for compute (a 1-entry DFB), declared after the others
uint32_t ord_id(const PipeParams& a) { return raw_id(a) + (a.shape.in0_tr ? 1u : 0u); }
constexpr uint32_t kOrdBytes = 16;  // one L1-aligned word slot
// GCB10 PIPE_OWN: this core's activation shard in place (a DFB borrowed from the activation tensor), declared last
uint32_t own_id(const PipeParams& a) { return ord_id(a) + (a.plan.in1_avo ? 1u : 0u); }

uint32_t relay_tiles(const PipeParams& a) {
    const uint32_t entry = a.shape.KB * a.shape.W * a.shape.w_tb;
    const uint32_t ring = a.prefetcher_pipes.front()->ring_size();
    return (ring - ring % entry) / a.shape.w_tb;
}

// GCB6 (DESIGN.md 2.88): the activation kernel's NoC (NoC1; PIPE_SWAP=1 puts it on NoC0)
bool in0_noc1() { return debug::get("PIPE_SWAP") != std::optional<std::string>("1"); }

// GCB6 MCAST: the workers' rectangle in NoC coordinates for a multicast on NoC1 (noc1) or NoC0, the sender's corner
// first: a NoC0 tree leaves the min corner towards +x / +y, a NoC1 tree the max corner towards -x / -y, so from that
// corner it reaches every worker without wrapping the torus (tt-metal's in0 senders pass NoC1 rectangles swapped the
// same way); the sender is the worker at that corner; hops = to the far corner
struct McGeom {
    uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0, sender = 0, hops = 0;
};
McGeom mcast_geom(const std::vector<CoreCoord>& workers, ttnn::MeshDevice* dev, bool noc1) {
    McGeom m;
    CoreCoord lo = workers.front(), hi = workers.front();
    for (const auto& c : workers) {
        lo = CoreCoord(std::min(lo.x, c.x), std::min(lo.y, c.y));
        hi = CoreCoord(std::max(hi.x, c.x), std::max(hi.y, c.y));
    }
    const CoreCoord snd = noc1 ? hi : lo;
    for (uint32_t i = 0; i < workers.size(); ++i) {
        if (workers[i] == snd) {
            m.sender = i;
        }
    }
    const auto a = dev->worker_core_from_logical_core(noc1 ? hi : lo);
    const auto b = dev->worker_core_from_logical_core(noc1 ? lo : hi);
    m.x0 = uint32_t(a.x), m.y0 = uint32_t(a.y), m.x1 = uint32_t(b.x), m.y1 = uint32_t(b.y);
    m.hops = uint32_t((a.x > b.x ? a.x - b.x : b.x - a.x) + (a.y > b.y ? a.y - b.y : b.y - a.y));
    return m;
}

// the activation kernel's runtime args of worker i (the activation's address is the call's). GCB5 (DESIGN.md 2.74
// "Dispatch"): the NoC x / y list every worker reads is the same on all of them: common runtime args (in0_crt, one
// multicast per launch) instead of R copies in every worker's own args (AMM_IN0_COMMON in gcb_in0.cpp / pipe_in0.cpp)
std::vector<uint32_t> in0_rt(const PipeParams& a, ttnn::MeshDevice* /*dev*/, uint32_t i, uint32_t a_addr) {
    const auto& s = a.shape;
    if (s.form == PipeForm::Gather) {  // gcb_in0.cpp: address, ring index
        return {a_addr, i};
    }
    std::vector<uint32_t> v = {1u, i, a_addr};  // pipe_in0.cpp
    if (s.in0 != In0Src::Shards) {
        v.push_back(0u);  // the first page of row 0
    }
    return v;
}

// the activation kernel's common runtime args: NoC x / y of the ring cores (gather), the shard owners (MODE 0) or the
// workers (MODE 1), in this kernel's NoC coordinates
std::vector<uint32_t> in0_crt(const PipeParams& a, ttnn::MeshDevice* dev) {
    const auto& s = a.shape;
    std::vector<uint32_t> v;
    const auto& cores = (s.form == PipeForm::Mcast && s.in0 == In0Src::Shards) ? a.owners : a.workers;
    for (const auto& c : cores) {
        const auto n = dev->worker_core_from_logical_core(c);
        v.push_back(uint32_t(n.x));
        v.push_back(uint32_t(n.y));
    }
    if (a.plan.in0_direct == 2 || a.plan.in0_gmc) {  // GCB6 MCAST / GMC: the rectangle (sender's corner first), sender
        const auto m = mcast_geom(a.workers, dev, in0_noc1());
        v.insert(v.end(), {m.x0, m.y0, m.x1, m.y1, m.sender});
    }
    return v;
}

std::vector<uint32_t> in1_rt(const PipeParams& a, uint32_t i, uint32_t o_addr, uint32_t b_addr) {
    const auto& s = a.shape;
    const uint32_t col0 = i * s.W;
    const uint32_t wreal = s.Nt > col0 ? std::min(s.W, s.Nt - col0) : 0u;
    return {1u, col0, wreal, s.out_sharded ? 0u : o_addr, a.page0, s.bias ? b_addr : 0u};
}

uint32_t nsem(const PipeParams& a) {
    if (a.shape.form == PipeForm::Gather) {
        return (a.plan.in0_gmc || a.plan.in0_ring) ? 1u : 0u;  // GCB6 GMC: the landed count; GCB8: the ring's count
    }
    return (a.shape.form == PipeForm::Mcast && a.shape.in0 == In0Src::Interleaved && !a.shape.in0_stream)
               ? (a.shape.R + 31) / 32
               : 0u;
}

// GCB6 (DESIGN.md 2.88): the busiest link of the gather_in0 direct gather (reader i reads shard (i + j) % R, or j with
// PIPE_GKORD, from its owner: R (R - 1) replies of shard_b), bytes on the column model's routes (noc::Die, harvest-free:
// the 12-17 decision) for the gather kernel's NoC; 0 when a ring core lies outside the model's columns
double gather_link_bytes(const std::vector<CoreCoord>& ring, double shard_b, int noc_id) {
    const anoc::Die die;
    std::map<anoc::Link, double> load;
    for (const auto& c : ring) {
        if (int(c.x) >= die.gx || int(c.y) >= die.gy) {
            return 0.0;
        }
    }
    for (size_t i = 0; i < ring.size(); ++i) {
        for (size_t k = 0; k < ring.size(); ++k) {
            if (k == i) {
                continue;
            }
            const auto src = die.phys(int(ring[k].x), int(ring[k].y)), dst = die.phys(int(ring[i].x), int(ring[i].y));
            for (const auto& l : anoc::route(noc_id, src, dst)) {
                load[l] += shard_b;
            }
        }
    }
    double mx = 0;
    for (const auto& [l, b] : load) {
        mx = std::max(mx, b);
    }
    return mx;
}

// The program as a descriptor (the audit's form; the spec is lowered from it). Buffers are not attached (the output
// DFB is borrowed from the tensor parameter in the spec).
ProgramDescriptor build_descriptor(
    const PipeParams& attrs, ttnn::MeshDevice* dev, uint32_t a_addr, uint32_t o_addr, uint32_t b_addr) {
    const auto& s = attrs.shape;
    const auto& p = attrs.plan;
    const CoreRangeSet wk = cores_of(attrs.workers);
    ProgramDescriptor pd;
    const auto a_fmt = hw::dt_format(s.epi.idt);
    const auto o_fmt = hw::dt_format(s.epi.odt);
    // in0: the activation, resident (NB blocks of [MR][KB])
    {
        CBDescriptor d;
        d.total_size = ((s.in0_stream || s.in0_tr) ? 2u : s.NB) * s.MR * s.KB * s.a_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(kIn0, a_fmt, s.a_tb));
        pd.cbs.push_back(std::move(d));
    }
    // in1: the relay over the pipes' rings
    {
        CBDescriptor d;
        d.total_size = relay_tiles(attrs) * s.w_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(kIn1, s.w_fmt, s.w_tb));
        pd.cbs.push_back(std::move(d));
    }
    // out: this core's [MR][W] block (sharded: the output shard itself)
    {
        CBDescriptor d;
        d.total_size = s.MR * s.W * s.o_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(kOut, o_fmt, s.o_tb));
        pd.cbs.push_back(std::move(d));
    }
    const bool d32 = hw::dst_fp32(s.dst32, s.epi.fp32_out());
    if (p.spill || s.bias) {  // (the bias path packs the fp32 result into the partials first, as BANDS)
        CBDescriptor d;
        const uint32_t ptb = hw::part_tile_bytes(32, d32);
        d.total_size = s.MR * s.W * ptb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(kPart, d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b, ptb));
        pd.cbs.push_back(std::move(d));
    }
    if (s.bias) {  // this core's bias tiles (W)
        CBDescriptor d;
        d.total_size = s.W * s.b_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(kBias, s.b_fmt, s.b_tb));
        pd.cbs.push_back(std::move(d));
    }
    if (s.untilize) {  // GCB4: the tilized result the untilize pass reads (out then holds the row-major rows)
        CBDescriptor d;
        d.total_size = s.MR * s.W * s.o_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(tl_id(attrs), o_fmt, s.o_tb));
        pd.cbs.push_back(std::move(d));
    }
    if (s.in0_tr) {  // GCB4: the activation's blocks as stored (resident, or a two-block ring when streamed)
        CBDescriptor d;
        d.total_size = (s.in0_stream ? 2u : s.NB) * s.MR * s.KB * s.a_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(raw_id(attrs), a_fmt, s.a_tb));
        pd.cbs.push_back(std::move(d));
    }
    if (p.in1_avo) {  // GCB10: the order word (pipe_in1 -> compute)
        CBDescriptor d;
        d.total_size = kOrdBytes;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(ord_id(attrs), tt::DataFormat::UInt32, kOrdBytes));
        pd.cbs.push_back(std::move(d));
    }
    if (p.in0_own) {  // GCB10 PIPE_OWN: the activation's own shard ([MR][KB] tiles, the tensor's L1 on this core)
        CBDescriptor d;
        d.total_size = s.MR * s.KB * s.a_tb;
        d.core_ranges = wk;
        d.format_descriptors.push_back(cbfmt(own_id(attrs), a_fmt, s.a_tb));
        pd.cbs.push_back(std::move(d));
    }
    // race / A-B hooks: PIPE_SWAP=1 puts the activation reads on NoC0 and the pipe consumer on NoC1 (each RISC on its
    // own NoC); PIPE_PLANT=1 plants the race the relay handshake prevents (compute.cpp AMM_PIPE_PLANT: each block handed
    // back before the unpacker reads it)
    const bool swap = debug::get("PIPE_SWAP") == std::optional<std::string>("1");
    const bool plant = debug::get("PIPE_PLANT") == std::optional<std::string>("1");
    if (swap && s.dram_sender) {
        // GCB4 (Galaxy 292361: race tp_stream with PIPE_SWAP hung at its first call): a DRAM-sender pipe's credits go
        // back from a NoC0 consumer only (tt-metal's in1 pipe reader is on preferred_noc_for_dram_read, NoC0, always)
        refuse("PIPE_SWAP: a DRAM-sender pipe's consumer stays on NoC0 (its credits never go back over NoC1)");
    }

    KernelDescriptor k0;  // the activation: RISCV_1, NoC1
    k0.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k0.core_ranges = wk;
    if (s.form == PipeForm::Gather) {
        k0.kernel_source = attrs.kernel_dir + "/gcb_in0.cpp";
        k0.compile_time_args = {kIn0, s.R, s.MR * s.KB * s.a_tb, s.MR * s.KB, p.in0_own ? own_id(attrs) : 0u};
        if (s.ring_order || p.in1_rko) {  // (GCB8 RKO: the ring-order shards over a K-order weight)
            k0.defines.emplace_back("AMM_IN0_ROT", "1");
        }
        if (p.in1_avo) {  // GCB10: K-order slots, each shard pushed as it lands (ring order)
            k0.defines.emplace_back("AMM_IN0_AVO", "1");
        }
        if (p.in0_own) {  // GCB10 PIPE_OWN: the own shard is not copied (compute reads it in place)
            k0.defines.emplace_back("AMM_IN0_OWN", "1");
        }
        if (p.in0_ring) {  // GCB8: the neighbour ring (either order)
            k0.defines.emplace_back("AMM_IN0_NRING", "1");
            if (debug::get("PIPE_RPLANT") == std::optional<std::string>("1")) {
                k0.defines.emplace_back("AMM_IN0_RPLANT", "1");  // GCB8 race hook: forward before landing (must fail)
            }
        } else if (!s.ring_order && p.in0_gmc) {
            k0.defines.emplace_back("AMM_IN0_GMC", "1");  // GCB6: the sender's multicast of the shards (K order)
            if (debug::get("PIPE_MCPLANT") == std::optional<std::string>("1")) {
                k0.defines.emplace_back("AMM_IN0_MCPLANT", "8000");  // GCB6 race hook (the check must fail)
            }
        } else if (!s.ring_order && !p.in1_avo && debug::get("PIPE_GKORD") == std::optional<std::string>("1")) {
            k0.defines.emplace_back("AMM_IN0_KORD", "1");  // GCB6 A/B hook: the K-order gather reads shard 0 first
        }
        if (p.in0_pace) {  // GCB7: the paced gather (ring order direct, or GMC's sender), behind pipe_in1's landings
            k0.defines.emplace_back("AMM_IN0_PACE", std::to_string(p.in0_pace));
        }
    } else {
        k0.kernel_source = attrs.kernel_dir + "/pipe_in0.cpp";
        k0.compile_time_args = {s.in0_tr ? raw_id(attrs) : kIn0,
                                s.MR,
                                s.KB,
                                s.NB,
                                s.a_tb,
                                uint32_t(s.in0),
                                s.R,
                                0u,
                                uint32_t(s.in0_dram),
                                s.in0 == In0Src::Shards ? s.in0_sw : s.NB * s.KB,
                                std::max(1u, s.in0_shards),
                                uint32_t(s.in0_stream),
                                uint32_t(s.in0_tr),
                                p.in0_direct};
    }
    for (uint32_t i = 0; i < s.R; ++i) {
        k0.runtime_args.emplace_back(attrs.workers[i], in0_rt(attrs, dev, i, a_addr));
    }
    k0.common_runtime_args = in0_crt(attrs, dev);
    k0.defines.emplace_back("AMM_IN0_COMMON", "1");
    if (const auto w = debug::get("PIPE_IN0W"); w.has_value()) {  // GCB5 A/B hook: the activation reads in flight
        k0.defines.emplace_back("IN0_WIN", *w);
    } else if (p.in0_direct && p.in0_win) {  // DIRECT's priced reads in flight
        k0.defines.emplace_back("IN0_WIN", std::to_string(p.in0_win));
    }
    if (p.in0_direct == 2 && p.in0_mcg > 1) {  // GCB6 MCAST: blocks per multicast after block 0
        k0.defines.emplace_back("IN0_MC_G", std::to_string(p.in0_mcg));
    }
    if (debug::get("PIPE_B0FIRST") == std::optional<std::string>("1")) {  // GCB5 A/B hook: DIRECT's block 0 alone first
        k0.defines.emplace_back("AMM_IN0_B0FIRST", "1");
    }
    if (p.in0_direct == 2 && debug::get("PIPE_MCPLANT") == std::optional<std::string>("1")) {
        // GCB6 race hook: the landed counts multicast before the blocks (the race check must fail)
        k0.defines.emplace_back("AMM_IN0_MCPLANT", "8000");
    }
    k0.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1,
                                             .noc = swap ? NOC::NOC_0 : NOC::NOC_1};

    KernelDescriptor k1;  // the pipe consumer (+ the interleaved output's writer): RISCV_0, NoC0
    k1.kernel_source = attrs.kernel_dir + "/pipe_in1.cpp";
    k1.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k1.core_ranges = wk;
    k1.compile_time_args = {s.NB,       s.KB * s.W, p.win,    s.MR * s.W,           kIn1,      kOut, uint32_t(s.out_dram),
                            s.Nt,       s.o_tb,     s.W,      s.bias ? kBias : 0u, uint32_t(s.bias_dram), s.b_tb,
                            s.o_row_b,  s.m_rows};
    if (s.bias) {
        k1.defines.emplace_back("AMM_PIPE_BIAS", "1");
    }
    if (debug::get("PIPE_ZACK") == std::optional<std::string>("1")) {  // GCB6 probe hook: landing / ack timestamps
        k1.defines.emplace_back("AMM_PIPE_ZACK", "1");
    }
    if (s.form == PipeForm::Gather && p.in0_pace) {  // GCB7: the landed count for the paced gather
        k1.defines.emplace_back("AMM_IN0_PACE", std::to_string(p.in0_pace));
        if (debug::get("PIPE_PACEPOST") == std::optional<std::string>("1")) {  // GCB8 A/B hook: the count after the ack
            k1.defines.emplace_back("AMM_PACE_POST", "1");
        }
    }
    if (p.in1_rko) {  // GCB8: the layer published in arrival order, then the ring's rest and this core's wrap
        k1.defines.emplace_back("AMM_PIPE_RKO", std::to_string(s.ring_blocks - s.NB));
    }
    if (p.in1_avo) {  // GCB10: availability order (the ring's entries past the layer; the A/B hook's forced order)
        k1.defines.emplace_back("AMM_PIPE_AVO", std::to_string(s.ring_blocks - s.NB));
        if (p.avo_mode != 0) {
            k1.defines.emplace_back("AMM_AVO_MODE", std::to_string(p.avo_mode));
        }
        // GCB10 race hooks PIPE_AVOPLANT=w (every core in ring order, each block published before its landing) / a (the
        // activation's waits at K-order positions): the race check must fail with either
        if (const auto pl = debug::get("PIPE_AVOPLANT"); pl.has_value()) {
            if (*pl == "w") {
                if (p.avo_mode != 1) {
                    refuse("PIPE_AVOPLANT=w needs PIPE_AVO=ring");
                }
                k1.defines.emplace_back("AMM_AVO_WPLANT", "1");
            } else if (*pl != "a") {
                refuse("PIPE_AVOPLANT is w or a");
            }
        }
    }
    if (s.form == PipeForm::Gather && !s.ring_order && !p.in1_rko && !p.in1_avo) {
        // GCB9 A/B hooks PIPE_HOLD=h / PIPE_HOLDR=h (timing only): the layer's last ack held h cycles per ring position
        if (const auto hd = debug::get("PIPE_HOLD"); hd.has_value()) {
            k1.defines.emplace_back("AMM_PIPE_HOLD", *hd);
        } else if (const auto hr = debug::get("PIPE_HOLDR"); hr.has_value()) {
            k1.defines.emplace_back("AMM_PIPE_HOLD", *hr);
            k1.defines.emplace_back("AMM_PIPE_HOLD_REV", std::to_string(s.R));
        }
    }
    if (!s.out_sharded) {
        k1.defines.emplace_back("AMM_PIPE_OUT_IL", "1");
        if (s.untilize) {
            k1.defines.emplace_back("AMM_OUT_RM", "1");  // GCB4: row-major pages (one per row)
        }
        if (s.out_dram) {
            k1.defines.emplace_back("AMM_OUT_POSTED", "1");  // (the audit's record: its DRAM writes are posted + fenced)
        }
    }
    for (uint32_t i = 0; i < s.R; ++i) {
        k1.runtime_args.emplace_back(attrs.workers[i], in1_rt(attrs, i, o_addr, b_addr));
    }
    k1.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0,
                                             .noc = swap ? NOC::NOC_1 : NOC::NOC_0};

    KernelDescriptor ck;  // compute.cpp: activation resident (A_RES), weight the relay (W_RES 0), arrival order
    ck.kernel_source = attrs.kernel_dir + "/compute.cpp";
    ck.source_type = KernelDescriptor::SourceType::FILE_PATH;
    ck.core_ranges = wk;
    const uint32_t cb_recv = p.spill ? kPart : kOut;  // (ks_role 0: never used; an id the program has)
    ck.compile_time_args = {kIn0, kIn1, s.untilize ? tl_id(attrs) : kOut, kPart, s.MR, s.W, s.KB, s.NB, p.sbh, p.sbw, p.spill, 1u,
                            (s.in0_stream || s.in0_tr) ? 0u : 1u, 0u,
                            // GCB8 A/B hook PIPE_SKIPMM=1: no matmul (timing only: the consumer without its compute)
                            debug::get("PIPE_SKIPMM") == std::optional<std::string>("1") ? 1u : 0u, s.W, p.sbh, p.sbw,
                            cb_recv};
    for (uint32_t i = 0; i < s.R; ++i) {
        ck.runtime_args.emplace_back(attrs.workers[i],
                                     std::vector<uint32_t>{1u, 0u, 0u, 0u, (s.ring_order || p.in1_rko || p.in1_avo) ? i : 0u});
    }
    // (GCB8 A/B hook PIPE_FASTMM=0: matmul_block instead of the row loop, as tt-metal's compute)
    ck.defines = debug::get("PIPE_FASTMM") == std::optional<std::string>("0") ? hw::Defines{} : hw::fast_mm_defines(32);
    ck.defines.emplace_back("AMM_PIPE", "1");
    if (debug::get("PIPE_NOBLKZ") == std::optional<std::string>("1")) {  // GCB6 profiling hook: no per-block zones
        ck.defines.emplace_back("AMM_NO_BLKZONE", "1");
    }
    if (s.bias) {
        ck.defines.emplace_back("AMM_BIAS", std::to_string(kBias));
    }
    if (s.in0_tr) {
        ck.defines.emplace_back("AMM_IN0_TR", std::to_string(raw_id(attrs)));
        if (s.in0_stream) {
            ck.defines.emplace_back("AMM_IN0_TR_RING", "1");
        }
    }
    if (s.untilize) {
        uint32_t ub = 1;
        for (uint32_t d = 1; d <= 4; ++d) {
            if (s.W % d == 0) {
                ub = d;
            }
        }
        ck.defines.emplace_back("AMM_UNTILIZE", std::to_string(kOut));
        ck.defines.emplace_back("AMM_UNT_B", std::to_string(ub));
    }
    if (p.in1_rko) {
        ck.defines.emplace_back("AMM_RKO", std::to_string(s.ring_blocks - s.NB));
    }
    if (p.in1_avo) {
        ck.defines.emplace_back("AMM_AVO", std::to_string(s.ring_blocks - s.NB));
        if (debug::get("PIPE_AVOPLANT") == std::optional<std::string>("a")) {
            ck.defines.emplace_back("AMM_AVO_APLANT", "1");
        }
    }
    if (p.in0_own) {  // GCB10 PIPE_OWN: the own K block from the activation tensor in place
        ck.defines.emplace_back("AMM_AVO_OWN", "1");
    }
    if (s.KV < s.NB * s.KB) {
        ck.defines.emplace_back("AMM_KV", std::to_string(s.KV));
        if (s.ring_order || p.in1_rko) {
            ck.defines.emplace_back("AMM_KROT", "1");
        }
    }
    if (plant) {
        if (p.spill) {
            refuse("PIPE_PLANT needs an unspilled output block (MR x W <= 8)");
        }
        ck.defines.emplace_back("AMM_PIPE_PLANT", "1");
    }
    if (hw::is_unary_key(s.epi.act)) {
        // GCB4 (DESIGN.md 2.74 "Native epilogue"): any other ttnn unary op (tt-metal runs it as a separate
        // ttnn.unary_chain after its matmul): tt-metal's own SFPU defines, applied on the math thread to the final Dst
        // tiles before they are packed (compute.cpp AMM_MATH_ACT, as minimal_matmul's fused activation)
        hw::Defines ud;
        try {
            ud = hw::unary_act_defines(*s.epi.act, s.epi.odt);
        } catch (const std::invalid_argument& e) {
            refuse(e.what());
        }
        ck.defines.insert(ck.defines.end(), ud.begin(), ud.end());
    } else {
        const auto ad = hw::act_defines(s.epi.act, hw::act_half(s.epi.act, s.MR * 32, 32));
        ck.defines.insert(ck.defines.end(), ad.begin(), ad.end());
    }
    ComputeConfigDescriptor cc;
    cc.math_fidelity = fidelity(s.fid);
    cc.fp32_dest_acc_en = d32;
    cc.dst_full_sync_en = true;
    cc.math_approx_mode = false;
    cc.unpack_to_dest_mode.assign(64, UnpackToDestMode::Default);
    if (p.spill && s.epi.fp32_out()) {
        cc.unpack_to_dest_mode[kPart] = UnpackToDestMode::UnpackToDestFp32;
    }
    ck.config = cc;

    pd.kernels.push_back(std::move(k0));
    pd.kernels.push_back(std::move(k1));
    pd.kernels.push_back(std::move(ck));
    if (attrs.fabric) {  // FAB (DESIGN.md 2.41 item 4): AMM_RD1 on every NoC1 kernel
        guard::dram::apply_fabric_bit(pd);
    }
    return pd;
}

std::vector<std::pair<std::string, std::string>> defines_of(const KernelDescriptor& k) {
    std::vector<std::pair<std::string, std::string>> v;
    for (const auto& [n, val] : k.defines) {
        v.emplace_back(n, val);
    }
    return v;
}

ProgramRunArgs run_args_of(const PipeParams& attrs, const ProgramDescriptor& pd, const Tensor& a, const Tensor& output,
                           bool pipes) {
    ProgramRunArgs ra;
    for (uint32_t ki = 0; ki < 3; ++ki) {
        KernelRunArgs kr{.kernel = KernelSpecName{kKName[ki]}};
        for (const auto& [core, args] : pd.kernels[ki].runtime_args) {
            kr.advanced_options.runtime_varargs[core] = std::vector<uint32_t>(args.begin(), args.end());
        }
        if (!pd.kernels[ki].common_runtime_args.empty()) {
            kr.advanced_options.common_runtime_varargs =
                std::vector<uint32_t>(pd.kernels[ki].common_runtime_args.begin(), pd.kernels[ki].common_runtime_args.end());
        }
        ra.kernel_run_args.push_back(std::move(kr));
    }
    if (attrs.shape.out_sharded) {
        ra.tensor_args.emplace(TensorParamName{"output"}, std::cref(output.mesh_tensor()));
    }
    if (attrs.plan.in0_own) {
        ra.tensor_args.emplace(TensorParamName{"a"}, std::cref(a.mesh_tensor()));
    }
    if (pipes) {
        for (size_t p = 0; p < attrs.prefetcher_pipes.size(); ++p) {
            ra.advanced_options.prefetcher_pipe_args.emplace(
                metal_exp::PrefetcherPipeParamName{fmt::format("in1_pipe_{}", p)},
                metal_exp::PrefetcherPipeArgument{*attrs.prefetcher_pipes[p]});
        }
    }
    return ra;
}

// the descriptor lowered into the Metal 2.0 spec (see the file comment)
ProgramSpec lower(const PipeParams& attrs, const ProgramDescriptor& pd, const Tensor& a, const Tensor& output) {
    const auto& s = attrs.shape;
    const CoreRangeSet wk = cores_of(attrs.workers);
    ProgramSpec spec;
    spec.name = "automatmul_pipe";
    Group<metal_exp::PrefetcherPipeParamName> names;
    const uint32_t entry = s.KB * s.W * s.w_tb;
    for (size_t p = 0; p < attrs.prefetcher_pipes.size(); ++p) {
        const metal_exp::PrefetcherPipeParamName n{fmt::format("in1_pipe_{}", p)};
        names.push_back(n);
        spec.advanced_options.prefetcher_pipe_parameters.push_back(metal_exp::PrefetcherPipeParameter{
            .unique_id = n,
            .receivers = attrs.prefetcher_pipes[p]->receiver_cores(),
            .ring_size = attrs.prefetcher_pipes[p]->ring_size(),
            .entry_size = entry,
        });
    }
    if (s.out_sharded) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    }
    if (attrs.plan.in0_own) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = TensorParamName{"a"}, .spec = a.tensor_spec()});
    }
    for (const auto& c : pd.cbs) {
        const auto& f = c.format_descriptors.front();
        const uint32_t id = f.buffer_index;
        DataflowBufferSpec d{
            .unique_id = DFBSpecName{(attrs.plan.in0_own && id == own_id(attrs))  ? "own"
                                     : (attrs.plan.in1_avo && id == ord_id(attrs)) ? "ord"
                                     : (s.untilize && id == tl_id(attrs))        ? "tl"
                                     : (s.in0_tr && id == raw_id(attrs))         ? "in0r"
                                                                                 : kDfbName[id]},
            .entry_size = f.page_size,
            .num_entries = c.total_size / f.page_size,
            .data_format_metadata = f.data_format,
            .tile_format_metadata = Tile({32, 32}),
        };
        if (id == kIn1) {
            d.advanced_options.prefetcher_pipe_relays = names;
        }
        if (id == kOut && s.out_sharded) {
            d.borrowed_from = TensorParamName{"output"};
        }
        if (attrs.plan.in0_own && id == own_id(attrs)) {
            d.borrowed_from = TensorParamName{"a"};
        }
        spec.dataflow_buffers.push_back(std::move(d));
    }
    for (uint32_t g = 0; g < nsem(attrs); ++g) {
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{fmt::format("in0_ready{}", g)},
                                                .target_nodes = wk});
    }
    const bool pace = s.form == PipeForm::Gather && attrs.plan.in0_pace != 0;  // GCB7: pipe_in1 -> gcb_in0, per core
    if (pace) {
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{"pace"}, .target_nodes = wk});
    }
    const bool spill = attrs.plan.spill != 0 || s.bias;
    for (uint32_t ki = 0; ki < 3; ++ki) {
        const auto& k = pd.kernels[ki];
        KernelSpec ks;
        ks.unique_id = KernelSpecName{kKName[ki]};
        ks.source = std::filesystem::path(k.kernel_source);
        for (const auto& [n, v] : defines_of(k)) {
            ks.compiler_options.defines.emplace(n, v);
        }
        ks.advanced_options.compile_time_varargs = std::vector<uint32_t>(k.compile_time_args.begin(), k.compile_time_args.end());
        ks.advanced_options.num_runtime_varargs = static_cast<uint32_t>(k.runtime_args.front().second.size());
        ks.advanced_options.num_common_runtime_varargs = static_cast<uint32_t>(k.common_runtime_args.size());
        if (const auto* dm = std::get_if<DataMovementConfigDescriptor>(&k.config)) {
            ks.hw_config = DataMovementHardwareConfig{
                .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{.processor = dm->processor, .noc = dm->noc}};
        }
        if (ki == kKin0) {
            ks.dfb_bindings = {DFBBinding{.dfb_spec_name = DFBSpecName{s.in0_tr ? "in0r" : "in0"}, .accessor_name = "in0",
                                          .endpoint_type = DFBEndpointType::PRODUCER}};
            if (attrs.plan.in0_own) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"own"}, .accessor_name = "own",
                                                     .endpoint_type = DFBEndpointType::PRODUCER});
            }
            for (uint32_t g = 0; g < nsem(attrs); ++g) {
                ks.semaphore_bindings.push_back(SemaphoreBinding{
                    .semaphore_spec_name = SemaphoreSpecName{fmt::format("in0_ready{}", g)},
                    .accessor_name = fmt::format("in0_ready{}", g)});
            }
            if (pace) {
                ks.semaphore_bindings.push_back(
                    SemaphoreBinding{.semaphore_spec_name = SemaphoreSpecName{"pace"}, .accessor_name = "pace"});
            }
        } else if (ki == kKin1) {
            ks.dfb_bindings = {DFBBinding{.dfb_spec_name = DFBSpecName{"in1"}, .accessor_name = "in1",
                                          .endpoint_type = DFBEndpointType::PRODUCER},
                               DFBBinding{.dfb_spec_name = DFBSpecName{"out"}, .accessor_name = "out",
                                          .endpoint_type = DFBEndpointType::CONSUMER}};
            ks.advanced_options.prefetcher_pipe_bindings = {{.pipe_parameter_names = names, .accessor_name = "in1"}};
            if (pace) {
                ks.semaphore_bindings.push_back(
                    SemaphoreBinding{.semaphore_spec_name = SemaphoreSpecName{"pace"}, .accessor_name = "pace"});
            }
            if (s.bias) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"bias"}, .accessor_name = "bias",
                                                     .endpoint_type = DFBEndpointType::PRODUCER});
            }
            if (attrs.plan.in1_avo) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"ord"}, .accessor_name = "ord",
                                                     .endpoint_type = DFBEndpointType::PRODUCER});
            }
        } else {
            const auto& cc = std::get<ComputeConfigDescriptor>(k.config);
            ComputeHardwareConfig hwc;
            hwc.fpu_math_fidelity = cc.math_fidelity;
            hwc.sfpu_precision_mode = Precision::Precise;  // math_approx_mode = False
            hwc.enable_32_bit_dest = cc.fp32_dest_acc_en;
            hwc.double_buffer_dest = !cc.dst_full_sync_en;
            // Metal 2.0 wants an unpack mode for every Float32 buffer compute reads with a 32-bit Dst
            if (cc.fp32_dest_acc_en) {
                for (const auto& c : pd.cbs) {
                    const auto& f = c.format_descriptors.front();
                    if (f.data_format == tt::DataFormat::Float32) {
                        const bool to_dest = cc.unpack_to_dest_mode[f.buffer_index] == UnpackToDestMode::UnpackToDestFp32;
                        hwc.unpack_modes.emplace(DFBSpecName{kDfbName[f.buffer_index]},
                                                 to_dest ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
                    }
                }
            }
            ks.hw_config = hwc;
            ks.compiler_options.opt_level = KernelBuildOptLevel::O3;  // (the legacy ComputeConfig's default)
            ks.dfb_bindings = {DFBBinding{.dfb_spec_name = DFBSpecName{"in0"}, .accessor_name = "in0",
                                          .endpoint_type = DFBEndpointType::CONSUMER},
                               DFBBinding{.dfb_spec_name = DFBSpecName{"in1"}, .accessor_name = "in1",
                                          .endpoint_type = DFBEndpointType::CONSUMER},
                               DFBBinding{.dfb_spec_name = DFBSpecName{"out"}, .accessor_name = "out",
                                          .endpoint_type = DFBEndpointType::PRODUCER}};
            if (s.bias) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"bias"}, .accessor_name = "bias",
                                                     .endpoint_type = DFBEndpointType::CONSUMER});
            }
            if (attrs.plan.in1_avo) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"ord"}, .accessor_name = "ord",
                                                     .endpoint_type = DFBEndpointType::CONSUMER});
            }
            if (attrs.plan.in0_own) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"own"}, .accessor_name = "own",
                                                     .endpoint_type = DFBEndpointType::CONSUMER});
            }
            if (s.in0_tr) {  // GCB4 transpose_a: compute reads the raw blocks and produces / consumes the in0 ring
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"in0r"}, .accessor_name = "in0r",
                                                     .endpoint_type = DFBEndpointType::CONSUMER});
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"in0"}, .accessor_name = "in0",
                                                     .endpoint_type = DFBEndpointType::PRODUCER});
            }
            if (s.untilize) {  // GCB4: compute produces and consumes the tilized staging DFB (the untilize pass)
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"tl"}, .accessor_name = "tl",
                                                     .endpoint_type = DFBEndpointType::PRODUCER});
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"tl"}, .accessor_name = "tl",
                                                     .endpoint_type = DFBEndpointType::CONSUMER});
            }
            if (spill) {
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"part"}, .accessor_name = "part",
                                                     .endpoint_type = DFBEndpointType::PRODUCER});
                ks.dfb_bindings.push_back(DFBBinding{.dfb_spec_name = DFBSpecName{"part"}, .accessor_name = "part",
                                                     .endpoint_type = DFBEndpointType::CONSUMER});
            }
        }
        spec.kernels.push_back(std::move(ks));
    }
    spec.work_units.push_back(WorkUnitSpec{
        .name = "workers",
        .kernels = {KernelSpecName{kKName[0]}, KernelSpecName{kKName[1]}, KernelSpecName{kKName[2]}},
        .target_nodes = wk});
    return spec;
}

// GCB11 A/B hook PIPE_TTPROG (DESIGN.md 2.95 round 6; measurement only, never picked): gather_in0 + stream_in1 (ring
// order) built as tt-metal's own Metal 2.0 program (matmul_multicore_reuse_mcast_1d_program_factory.cpp
// create_program_gather_in0_artifacts): its three kernels, DFBs (in0 borrowed from the activation, in2, the in1 relay,
// out borrowed from the output, intermed0), semaphore, named args, RISC / NoC pinning, inside this op. =1: every
// kernel tt-metal's; else a '+'-joined set of in0 / in1 / cmp: those kernels ours in tt-metal's program (gcb_in0.cpp's
// neighbour ring with the own shard in place, pipe_in1.cpp, compute.cpp with the own block in place; in0 / cmp under
// AMM_TTL, tt-metal's buffer layout) (the bisection of GCB10-2).
std::string ttprog_mode() {
    const auto m = debug::get("PIPE_TTPROG");
    return m.has_value() ? *m : std::string{};
}
bool ttprog_ours(const char* k) {
    const std::string m = "+" + ttprog_mode() + "+";
    return m.find(std::string("+") + k + "+") != std::string::npos;
}

void ttprog_check(const PipeParams& attrs) {
    const auto& s = attrs.shape;
    const auto m = ttprog_mode();
    std::string rest = m == "1" ? std::string{} : m;
    for (const char* k : {"in0", "in1", "cmp"}) {
        const auto pos = rest.find(k);
        if (pos != std::string::npos) {
            rest.erase(pos, 3);
        }
    }
    rest.erase(std::remove(rest.begin(), rest.end(), '+'), rest.end());
    if (m.empty() || !rest.empty()) {
        refuse("PIPE_TTPROG is 1 or a '+'-joined set of in0, in1, cmp");
    }
    if (s.form != PipeForm::Gather || !s.ring_order || !s.out_sharded || s.bias || s.untilize || s.in0_tr ||
        attrs.plan.spill != 0 || s.R < 2) {
        refuse("PIPE_TTPROG: gather_in0 + stream_in1 with a sharded, unspilled output only");
    }
}

ProgramSpec lower_tt(const PipeParams& attrs, const Tensor& a, const Tensor& output) {
    const auto& s = attrs.shape;
    const auto& p = attrs.plan;
    const bool own_in1 = ttprog_ours("in1");
    const CoreRangeSet wk = cores_of(attrs.workers);
    const auto a_fmt = hw::dt_format(s.epi.idt);
    const auto o_fmt = hw::dt_format(s.epi.odt);
    const bool d32 = hw::dst_fp32(s.dst32, s.epi.fp32_out());
    const uint32_t ptb = hw::part_tile_bytes(32, d32);
    const uint32_t osh = p.sbh, osw = p.sbw;
    ProgramSpec spec;
    spec.name = "automatmul_pipe_ttprog";
    Group<metal_exp::PrefetcherPipeParamName> names;
    const uint32_t entry = s.KB * s.W * s.w_tb;
    for (size_t q = 0; q < attrs.prefetcher_pipes.size(); ++q) {
        const metal_exp::PrefetcherPipeParamName n{fmt::format("in1_pipe_{}", q)};
        names.push_back(n);
        spec.advanced_options.prefetcher_pipe_parameters.push_back(metal_exp::PrefetcherPipeParameter{
            .unique_id = n,
            .receivers = attrs.prefetcher_pipes[q]->receiver_cores(),
            .ring_size = attrs.prefetcher_pipes[q]->ring_size(),
            .entry_size = entry,
        });
    }
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = TensorParamName{"a"}, .spec = a.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = TensorParamName{"output"}, .spec = output.tensor_spec()});
    // DFBs in tt-metal's order (ids 0 in0, 1 in2, 2 in1, 3 out, 4 intermed0)
    spec.dataflow_buffers.push_back(DataflowBufferSpec{.unique_id = DFBSpecName{"in0"}, .entry_size = s.a_tb,
                                                       .num_entries = s.MR * s.KB, .data_format_metadata = a_fmt,
                                                       .tile_format_metadata = Tile({32, 32}),
                                                       .borrowed_from = TensorParamName{"a"}});
    spec.dataflow_buffers.push_back(DataflowBufferSpec{.unique_id = DFBSpecName{"in2"}, .entry_size = s.a_tb,
                                                       .num_entries = (s.R - 1) * s.MR * s.KB,
                                                       .data_format_metadata = a_fmt,
                                                       .tile_format_metadata = Tile({32, 32})});
    {
        DataflowBufferSpec d{.unique_id = DFBSpecName{"in1"}, .entry_size = s.w_tb, .num_entries = relay_tiles(attrs),
                             .data_format_metadata = s.w_fmt, .tile_format_metadata = Tile({32, 32})};
        d.advanced_options.prefetcher_pipe_relays = names;
        spec.dataflow_buffers.push_back(std::move(d));
    }
    spec.dataflow_buffers.push_back(DataflowBufferSpec{.unique_id = DFBSpecName{"out"}, .entry_size = s.o_tb,
                                                       .num_entries = s.MR * s.W, .data_format_metadata = o_fmt,
                                                       .tile_format_metadata = Tile({32, 32}),
                                                       .borrowed_from = TensorParamName{"output"}});
    if (!ttprog_ours("cmp")) {  // (compute.cpp keeps the unspilled block in Dst: no partials buffer)
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName{"intermed0"}, .entry_size = ptb, .num_entries = s.MR * s.W,
            .data_format_metadata = d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b,
            .tile_format_metadata = Tile({32, 32})});
    }
    spec.semaphores.push_back(SemaphoreSpec{.unique_id = SemaphoreSpecName{"in0_ring_signal"}, .target_nodes = wk});
    // in0 ring: RISCV_1 on NoC1 (preferred_noc_for_dram_write), as tt-metal (or gcb_in0.cpp with PIPE_TTPROG in0)
    {
        KernelSpec ks;
        ks.unique_id = KernelSpecName{kKName[0]};
        ks.semaphore_bindings = {SemaphoreBinding{.semaphore_spec_name = SemaphoreSpecName{"in0_ring_signal"},
                                                  .accessor_name = "in0_ring_signal"}};
        if (ttprog_ours("in0")) {
            ks.source = std::filesystem::path(attrs.kernel_dir + "/gcb_in0.cpp");
            ks.dfb_bindings = {DFBBinding{.dfb_spec_name = DFBSpecName{"in2"}, .accessor_name = "in0",
                                          .endpoint_type = DFBEndpointType::PRODUCER},
                               DFBBinding{.dfb_spec_name = DFBSpecName{"in0"}, .accessor_name = "own",
                                          .endpoint_type = DFBEndpointType::PRODUCER}};
            ks.advanced_options.compile_time_varargs = {1u, s.R, s.MR * s.KB * s.a_tb, s.MR * s.KB, 0u};
            ks.advanced_options.num_runtime_varargs = 2;
            ks.advanced_options.num_common_runtime_varargs = 2 * s.R + ((p.in0_direct == 2 || p.in0_gmc) ? 5u : 0u);
            for (const auto& [n, v] : std::vector<std::pair<std::string, std::string>>{
                     {"AMM_IN0_ROT", "1"}, {"AMM_IN0_NRING", "1"}, {"AMM_IN0_OWN", "1"}, {"AMM_IN0_COMMON", "1"},
                     {"AMM_TTL", "1"}}) {
                ks.compiler_options.defines.emplace(n, v);
            }
        } else {
            ks.source = "ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/"
                        "reader_bmm_tile_layout_in0_ring_all_gather_metal2.cpp";
            ks.dfb_bindings = {DFBBinding{.dfb_spec_name = DFBSpecName{"in0"}, .accessor_name = "in0",
                                          .endpoint_type = DFBEndpointType::PRODUCER},
                               DFBBinding{.dfb_spec_name = DFBSpecName{"in2"}, .accessor_name = "in2",
                                          .endpoint_type = DFBEndpointType::PRODUCER}};
            ks.compile_time_args = {{"shard_width_in_tiles", s.KB}, {"shard_height_in_tiles", s.MR},
                                    {"ring_size", s.R}, {"k_tiles", s.KV}};
            ks.runtime_arg_schema = {
                .runtime_arg_names = {"is_worker_core", "ring_idx", "next_core_noc_x", "next_core_noc_y"}};
        }
        ks.hw_config = DataMovementHardwareConfig{.config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                                                      .processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1}};
        spec.kernels.push_back(std::move(ks));
    }
    // in1 reader: RISCV_0 on NoC0 (tt-metal's, or pipe_in1.cpp with PIPE_TTPROG=in1)
    {
        KernelSpec ks;
        ks.unique_id = KernelSpecName{kKName[1]};
        ks.dfb_bindings = {DFBBinding{.dfb_spec_name = DFBSpecName{"in1"}, .accessor_name = "in1",
                                      .endpoint_type = DFBEndpointType::PRODUCER},
                           DFBBinding{.dfb_spec_name = DFBSpecName{"out"}, .accessor_name = "out",
                                      .endpoint_type = DFBEndpointType::CONSUMER}};
        if (own_in1) {
            ks.source = std::filesystem::path(attrs.kernel_dir + "/pipe_in1.cpp");
            ks.advanced_options.compile_time_varargs = {s.NB, s.KB * s.W, p.win, s.MR * s.W, 2u, 3u, 0u, s.Nt, s.o_tb,
                                                        s.W, 0u, 0u, s.b_tb, s.o_row_b, s.m_rows};
            ks.advanced_options.num_runtime_varargs = 6;
        } else {
            ks.source = "ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/"
                        "reader_bmm_tile_layout_in1_prefetcher_pipe_metal2.cpp";
            ks.compile_time_args = {{"in1_block_num_tiles", s.KB * s.W}, {"num_blocks", s.R},
                                    {"out_block_num_tiles", s.MR * s.W}, {"in1_in_ring_order", 1u},
                                    {"rest_of_ring_blocks", 0u}};
            ks.runtime_arg_schema = {.runtime_arg_names = {"is_worker_core", "ring_idx"}};
        }
        ks.hw_config = DataMovementHardwareConfig{.config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                                                      .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}};
        ks.advanced_options.prefetcher_pipe_bindings = {{.pipe_parameter_names = names, .accessor_name = "in1"}};
        spec.kernels.push_back(std::move(ks));
    }
    // compute: tt-metal's gathered matmul (matmul_block over subblocks, O3, PACKER_L1_ACC / FP32_DEST_ACC_EN as tt-metal
    // with the models' packer_l1_acc and a 32-bit Dst)
    {
        KernelSpec ks;
        ks.unique_id = KernelSpecName{kKName[2]};
        ks.source = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/"
                    "bmm_large_block_zm_fused_bias_activation_gathered_metal2.cpp";
        const bool own_cmp = ttprog_ours("cmp");
        if (own_cmp) {  // compute.cpp: the head's defines (the row loop unless PIPE_FASTMM=0) + the own block in place
            ks.source = std::filesystem::path(attrs.kernel_dir + "/compute.cpp");
            const auto fd = debug::get("PIPE_FASTMM") == std::optional<std::string>("0") ? hw::Defines{}
                                                                                         : hw::fast_mm_defines(32);
            for (const auto& [n, v] : fd) {
                ks.compiler_options.defines.emplace(n, v);
            }
            for (const auto& [n, v] : hw::act_defines(s.epi.act, hw::act_half(s.epi.act, s.MR * 32, 32))) {
                ks.compiler_options.defines.emplace(n, v);
            }
            ks.compiler_options.defines.emplace("AMM_PIPE", "1");
            ks.compiler_options.defines.emplace("AMM_AVO_OWN", "1");
            ks.compiler_options.defines.emplace("AMM_TTL", "1");
            ks.advanced_options.compile_time_varargs = {1u, 2u, 3u, 4u, s.MR, s.W, s.KB, s.NB, osh, osw, 0u, 1u, 1u, 0u,
                                                        0u, s.W, osh, osw, 3u};
            ks.advanced_options.num_runtime_varargs = 5;
        }
        if (!own_cmp) {
        ks.compiler_options.defines.emplace("PACKER_L1_ACC", "1");
        if (d32) {
            ks.compiler_options.defines.emplace("FP32_DEST_ACC_EN", "1");
        }
        ks.compiler_options.opt_level = KernelBuildOptLevel::O3;
        ks.compile_time_args = {{"in0_block_w", s.KB},
                                {"in0_num_subblocks", s.MR / osh},
                                {"in0_block_num_tiles", s.MR * s.KB},
                                {"in0_subblock_num_tiles", osh * s.KB},
                                {"in1_num_subblocks", s.W / osw},
                                {"in1_block_num_tiles", s.KB * s.W},
                                {"in1_block_w", s.W},
                                {"num_blocks", s.R},
                                {"k_tiles", s.KV},
                                {"in1_in_ring_order", 1u},
                                {"rest_of_ring_blocks", 0u},
                                {"out_subblock_h", osh},
                                {"out_subblock_w", osw},
                                {"out_subblock_num_tiles", osh * osw},
                                {"out_block_num_tiles", s.MR * s.W},
                                {"untilize_out", 0u}};
        ks.runtime_arg_schema = {.runtime_arg_names = {"is_worker_core", "ring_idx"}};
        }
        ComputeHardwareConfig hwc;
        hwc.fpu_math_fidelity = fidelity(s.fid);
        hwc.sfpu_precision_mode = Precision::Precise;
        hwc.enable_32_bit_dest = d32;
        hwc.double_buffer_dest = false;
        if (d32 && !own_cmp) {
            hwc.unpack_modes.emplace(DFBSpecName{"intermed0"}, UnpackMode::UnpackToDest);
        }
        ks.hw_config = hwc;
        if (own_cmp) {
            ks.dfb_bindings = {
                DFBBinding{.dfb_spec_name = DFBSpecName{"in2"}, .accessor_name = "in0",
                           .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{.dfb_spec_name = DFBSpecName{"in1"}, .accessor_name = "in1",
                           .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{.dfb_spec_name = DFBSpecName{"out"}, .accessor_name = "out",
                           .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = DFBSpecName{"in0"}, .accessor_name = "own",
                           .endpoint_type = DFBEndpointType::CONSUMER}};
            spec.kernels.push_back(std::move(ks));
        } else {
        ks.dfb_bindings = {
            DFBBinding{.dfb_spec_name = DFBSpecName{"in0"}, .accessor_name = "in0", .endpoint_type = DFBEndpointType::CONSUMER},
            DFBBinding{.dfb_spec_name = DFBSpecName{"in2"}, .accessor_name = "in2", .endpoint_type = DFBEndpointType::CONSUMER},
            DFBBinding{.dfb_spec_name = DFBSpecName{"in1"}, .accessor_name = "in1", .endpoint_type = DFBEndpointType::CONSUMER},
            DFBBinding{.dfb_spec_name = DFBSpecName{"out"}, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER},
            DFBBinding{.dfb_spec_name = DFBSpecName{"intermed0"}, .accessor_name = "intermed0",
                       .endpoint_type = DFBEndpointType::PRODUCER},
            DFBBinding{.dfb_spec_name = DFBSpecName{"intermed0"}, .accessor_name = "intermed0",
                       .endpoint_type = DFBEndpointType::CONSUMER}};
        spec.kernels.push_back(std::move(ks));
        }
    }
    spec.work_units.push_back(WorkUnitSpec{
        .name = "ring",
        .kernels = {KernelSpecName{kKName[0]}, KernelSpecName{kKName[1]}, KernelSpecName{kKName[2]}},
        .target_nodes = wk});
    return spec;
}

ProgramRunArgs run_args_tt(const PipeParams& attrs, ttnn::MeshDevice* dev, const Tensor& a, const Tensor& output,
                           bool pipes) {
    const auto& s = attrs.shape;
    const bool own_in1 = ttprog_ours("in1"), own_in0 = ttprog_ours("in0"), own_cmp = ttprog_ours("cmp");
    KernelRunArgs k0{.kernel = KernelSpecName{kKName[0]}};
    KernelRunArgs k1{.kernel = KernelSpecName{kKName[1]}};
    KernelRunArgs kc{.kernel = KernelSpecName{kKName[2]}};
    for (uint32_t i = 0; i < s.R; ++i) {
        const auto& core = attrs.workers[i];
        const auto nx = dev->worker_core_from_logical_core(attrs.workers[(i + s.R - 1) % s.R]);
        if (own_in0) {
            k0.advanced_options.runtime_varargs[core] = std::vector<uint32_t>{static_cast<uint32_t>(a.mesh_buffer().address()), i};
        } else {
            AddRuntimeArgsForNode(k0.runtime_arg_values, core,
                                  {{"is_worker_core", 1u}, {"ring_idx", i}, {"next_core_noc_x", uint32_t(nx.x)},
                                   {"next_core_noc_y", uint32_t(nx.y)}});
        }
        if (own_in1) {
            const auto v = in1_rt(attrs, i, 0u, 0u);
            k1.advanced_options.runtime_varargs[core] = std::vector<uint32_t>(v.begin(), v.end());
        } else {
            AddRuntimeArgsForNode(k1.runtime_arg_values, core, {{"is_worker_core", 1u}, {"ring_idx", i}});
        }
        if (own_cmp) {
            kc.advanced_options.runtime_varargs[core] = std::vector<uint32_t>{1u, 0u, 0u, 0u, i};
        } else {
            AddRuntimeArgsForNode(kc.runtime_arg_values, core, {{"is_worker_core", 1u}, {"ring_idx", i}});
        }
    }
    if (own_in0) {
        const auto v = in0_crt(attrs, dev);
        k0.advanced_options.common_runtime_varargs = std::vector<uint32_t>(v.begin(), v.end());
    }
    ProgramRunArgs ra;
    ra.kernel_run_args.push_back(std::move(k0));
    ra.kernel_run_args.push_back(std::move(k1));
    ra.kernel_run_args.push_back(std::move(kc));
    ra.tensor_args.emplace(TensorParamName{"a"}, std::cref(a.mesh_tensor()));
    ra.tensor_args.emplace(TensorParamName{"output"}, std::cref(output.mesh_tensor()));
    if (pipes) {
        for (size_t q = 0; q < attrs.prefetcher_pipes.size(); ++q) {
            ra.advanced_options.prefetcher_pipe_args.emplace(
                metal_exp::PrefetcherPipeParamName{fmt::format("in1_pipe_{}", q)},
                metal_exp::PrefetcherPipeArgument{*attrs.prefetcher_pipes[q]});
        }
    }
    return ra;
}

uint32_t a_address(const Tensor& a) { return static_cast<uint32_t>(a.mesh_buffer().address()); }
uint32_t o_address(const Tensor& o) { return static_cast<uint32_t>(o.mesh_buffer().address()); }
uint32_t b_address(const std::optional<Tensor>& b) {
    return b.has_value() ? static_cast<uint32_t>(b->mesh_buffer().address()) : 0u;
}

// tt-metal's DRAM-sender delivery check (matmul_multicore_reuse_mcast_1d_program_factory.cpp
// validate_prefetcher_pipes_deliver_each_worker_its_shard): worker i computes output block i, so the pipes must deliver
// it the weight shard of block i under the weight's shard distribution
void check_dram_sender_delivery(const ttnn::PrefetcherPipeList& pipes, const Tensor& w,
                                const std::vector<CoreCoord>& workers) {
    const Buffer* wb = w.buffer();
    const auto& bds = wb->buffer_distribution_spec();
    if (!bds.has_value()) {
        refuse("DRAM-sender pipes need a DRAM-sharded weight (a buffer distribution spec), as tt-metal's matmul");
    }
    const auto strategy = bds->shard_distribution_strategy();
    if (strategy != ShardDistributionStrategy::ROUND_ROBIN_1D && strategy != ShardDistributionStrategy::CONTIGUOUS_1D) {
        refuse("DRAM-sender pipes need a ROUND_ROBIN_1D or CONTIGUOUS_1D weight, as tt-metal's matmul");
    }
    std::map<std::pair<uint32_t, uint32_t>, CoreCoord> recv_of;
    for (const auto& d : metal_exp::GetTensorPrefetcherReceiverShards(ttnn::prefetcher_pipe_refs(pipes))) {
        recv_of.emplace(std::pair{d.bank, d.bank_local_shard}, d.receiver);
    }
    const auto& banks = bds->cores();
    const bool krow = wb->has_shard_spec() && bds->num_shards() < workers.size();
    const bool contiguous = krow || strategy == ShardDistributionStrategy::CONTIGUOUS_1D;
    const size_t per_bank = (krow ? workers.size() : bds->num_shards()) / std::max<size_t>(1, bds->num_cores_with_data());
    for (size_t i = 0; i < workers.size(); ++i) {
        const size_t bi = contiguous ? i / per_bank : i % banks.size();
        const auto local = static_cast<uint32_t>(contiguous ? i % per_bank : i / banks.size());
        const auto bank = static_cast<uint32_t>(banks[bi].x);
        const auto it = recv_of.find({bank, local});
        if (it == recv_of.end() || it->second != workers[i]) {
            refuse("worker " + workers[i].str() + " computes output block " + std::to_string(i) +
                   ", whose weight shard (bank " + std::to_string(bank) + ", bank-local shard " + std::to_string(local) +
                   ") the pipes deliver to " + (it == recv_of.end() ? std::string("no receiver") : it->second.str()) +
                   " (tt-metal refuses this pairing too)");
        }
    }
}

}  // namespace

void PipeDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& t) {
    TT_FATAL(!attrs.prefetcher_pipes.empty(), "automatmul PIPE: no pipes");
    TT_FATAL(t.a.is_allocated() && t.output.is_allocated(), "automatmul PIPE: unallocated io tensor");
    TT_FATAL(t.a.device() == t.output.device(), "automatmul PIPE: io on different devices");
}

ttnn::device_operation::ProgramArtifacts PipeProgramFactory::create_program_artifacts(
    const PipeParams& attrs, const PipeInputs& t, Tensor& output) {
    argtab::refuse_in_capture(t.a.device(), "a new program");  // USE (DESIGN §2.40)
    auto pd = build_descriptor(attrs, t.a.device(), a_address(t.a), o_address(output), b_address(t.bias));
    // KRN (DESIGN.md 2.41): the launch check of every built program (its DRAM traffic: the interleaved activation's
    // reads on NoC1, AMM_RD1-split under the fabric bit; the interleaved output's posted + fenced writes on NoC0)
    guard::dram::check_program_all_tables(pd, "prefetcher_pipes program", attrs.fabric);
    ttnn::device_operation::ProgramArtifacts art;
    if (!ttprog_mode().empty()) {  // GCB11 A/B hook PIPE_TTPROG: tt-metal's program in this op
        ttprog_check(attrs);
        art.spec = lower_tt(attrs, t.a, output);
        art.run_params = run_args_tt(attrs, t.a.device(), t.a, output, true);
        return art;
    }
    art.spec = lower(attrs, pd, t.a, output);
    art.run_params = run_args_of(attrs, pd, t.a, output, true);
    return art;
}

ProgramRunArgs PipeProgramFactory::override_runtime_arguments(
    const PipeParams& attrs, const PipeInputs& t, Tensor& output, const std::optional<ttnn::MeshCoordinate>&) {
    // only the activation's and the output's addresses and the output binding move (the rest is in the key)
    if (!ttprog_mode().empty()) {  // GCB11 PIPE_TTPROG
        return run_args_tt(attrs, t.a.device(), t.a, output, false);
    }
    const auto pd = build_descriptor(attrs, t.a.device(), a_address(t.a), o_address(output), b_address(t.bias));
    return run_args_of(attrs, pd, t.a, output, false);
}

Tensor pipe_matmul(
    const Tensor& a,
    const Tensor& w,
    const ttnn::PrefetcherPipeList& pipes,
    const PipeCall& call,
    const std::optional<std::string>& activation,
    const std::optional<DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& bias,
    const std::string& fidelity_name,
    bool dst_fp32,
    bool act_exact,
    const std::string& kernel_dir,
    std::optional<SubDeviceId> sub_device_id,
    PipeInfo* info) {
    namespace amm = ttnn::experimental::automatmul;
    auto* dev = a.device();
    if (dev == nullptr || w.device() != dev) {
        refuse("the activation and the weight must be on the same device");
    }
    if (pipes.empty()) {
        refuse("no pipes");
    }
    for (const auto& p : pipes) {
        if (p == nullptr) {
            refuse("a null pipe");
        }
        if (p->sender_core_type() != pipes.front()->sender_core_type() ||
            p->ring_size() != pipes.front()->ring_size()) {
            refuse("every pipe must have the same sender kind and ring size (as tt-metal's matmul)");
        }
    }
    if (!is_tile32(a) || !is_tile32(w)) {
        refuse("the activation and the weight must be in 32x32 tiles (tt-metal's 1D program over pipes)");
    }
    const auto& as = a.logical_shape();
    const auto& ws = w.logical_shape();
    if (ws.rank() < 2 || as.rank() < 2) {
        refuse("rank < 2");
    }
    for (int i = 0; i + 2 < int(ws.rank()); ++i) {
        if (ws[i] != 1) {
            refuse("a batched weight (the pipes deliver one [K, N] weight per call)");
        }
    }
    if (call.transpose_a && call.gather) {
        refuse("gather_in0 with transpose_a (the ring's activation shards are [M, K / R])");
    }
    if (call.transpose_a && as.volume() != uint64_t(as[-1]) * as[-2]) {
        refuse("transpose_a with a batched activation over pipes");
    }
    const uint32_t K = call.transpose_a ? as[-2] : as[-1], N = ws[-1];
    if (ws[-2] != K) {
        refuse("the activation's K " + std::to_string(K) + " != the weight's " + std::to_string(ws[-2]));
    }
    const uint32_t Kt = (call.transpose_a ? a.padded_shape()[-2] : a.padded_shape()[-1]) / 32;
    const uint32_t Nt = w.padded_shape()[-1] / 32;
    const uint32_t Mpad = call.transpose_a ? a.padded_shape()[-1] : a.padded_shape().volume() / a.padded_shape()[-1];
    PipeParams attrs;
    PipeShape& s = attrs.shape;
    s.form = call.gather ? PipeForm::Gather : PipeForm::Mcast;
    s.dram_sender = pipes.front()->sender_core_type() == metal_exp::SenderCoreType::Dram;
    s.W = call.per_core_N;
    if (s.W == 0) {
        refuse("per_core_N is 0");
    }
    const auto& amc = a.memory_config();
    const auto omc = output_tensor.has_value() ? output_tensor->memory_config() : memory_config.value_or(MemoryConfig{});
    std::vector<CoreCoord> workers;
    if (call.gather) {
        // the activation: tt-metal's gather_in0 ring input: L1 WIDTH_SHARDED, shard i on ring core i (row-major)
        if (amc.buffer_type() != BufferType::L1 || amc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
            !a.shard_spec().has_value()) {
            refuse("gather_in0 needs an L1 WIDTH_SHARDED activation (tt-metal's ring input)");
        }
        const auto& ash = *a.shard_spec();
        if (ash.orientation != ShardOrientation::ROW_MAJOR) {
            refuse("gather_in0: the activation's shards must be ROW_MAJOR (ring order = the shard grid's row-major order)");
        }
        if (ash.shape[0] != Mpad) {
            refuse("gather_in0: the activation's shard height " + std::to_string(ash.shape[0]) + " must be its whole M " +
                   std::to_string(Mpad));
        }
        workers = corerange_to_cores(ash.grid, std::nullopt, true);
        s.R = workers.size();
        s.KB = ash.shape[1] / 32;
        s.NB = s.R;
        s.MR = Mpad / 32;
        s.KV = (K + 31) / 32;
        if (s.KB * s.R < s.KV) {
            refuse("the ring's K (" + std::to_string(s.KB * s.R) + " tiles) is below the weight's K");
        }
        s.ring_order = call.stream_in1;
        if (s.R * s.W < Nt) {
            refuse("per_core_N (" + std::to_string(s.W) + ") x the " + std::to_string(s.R) +
                   "-core ring does not cover the weight's " + std::to_string(Nt) + " column tiles (as tt-metal)");
        }
        // the output: L1 WIDTH_SHARDED on the ring, shard i on ring core i, [M, per_core_N]
        if (omc.buffer_type() != BufferType::L1 || omc.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED ||
            !omc.shard_spec().has_value()) {
            refuse("gather_in0 needs an L1 WIDTH_SHARDED output on the ring (as tt-metal)");
        }
        const auto& osh = *omc.shard_spec();
        if (corerange_to_cores(osh.grid, std::nullopt, osh.orientation == ShardOrientation::ROW_MAJOR) != workers ||
            osh.shape[0] != ash.shape[0] || osh.shape[1] != s.W * 32) {
            refuse("gather_in0: the output must be width-sharded over the activation's ring, in its order, with shards "
                   "[M, per_core_N x 32] (as tt-metal)");
        }
        s.out_sharded = true;
    } else {
        // mcast_in0: worker i = the i-th core of the config's grid (row-major from the sub-device's or (0, 0)'s start)
        CoreCoord start{0, 0};
        if (sub_device_id.has_value()) {
            start = dev->worker_cores(HalProgrammableCoreType::TENSIX, *sub_device_id).bounding_box().start_coord;
        }
        const uint32_t nw = (Nt + s.W - 1) / s.W;
        if (nw > call.grid_x * call.grid_y) {
            refuse("the weight's " + std::to_string(Nt) + " column tiles need " + std::to_string(nw) +
                   " workers of per_core_N, more than the config's grid");
        }
        for (uint32_t i = 0; i < nw; ++i) {
            workers.emplace_back(start.x + i % call.grid_x, start.y + i / call.grid_x);
        }
        s.R = nw;
        s.MR = Mpad / 32;
        if (call.per_core_M < s.MR) {
            refuse("mcast_in0 computes all of M on every worker: per_core_M (" + std::to_string(call.per_core_M) +
                   ") must cover M's " + std::to_string(s.MR) + " tiles (as tt-metal)");
        }
        s.KB = call.in0_block_w;
        if (s.KB == 0 || Kt % s.KB != 0) {
            refuse("in0_block_w (" + std::to_string(s.KB) + ") must divide K's " + std::to_string(Kt) +
                   " tiles: one pipe entry is one K block (as tt-metal)");
        }
        s.NB = Kt / s.KB;
        s.KV = Kt;
        if (call.transpose_a && amc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
            refuse("transpose_a over pipes reads an interleaved activation");
        }
        s.in0_tr = call.transpose_a;
        if (amc.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
            s.in0 = In0Src::Interleaved;
            s.in0_dram = amc.buffer_type() == BufferType::DRAM;
        } else if (amc.buffer_type() == BufferType::L1 && amc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
                   a.shard_spec().has_value() && a.shard_spec()->orientation == ShardOrientation::ROW_MAJOR &&
                   a.shard_spec()->shape[0] == Mpad) {
            s.in0 = In0Src::Shards;
            attrs.owners = corerange_to_cores(a.shard_spec()->grid, std::nullopt, true);
            s.in0_shards = attrs.owners.size();
            s.in0_sw = a.shard_spec()->shape[1] / 32;
        } else {
            refuse("mcast_in0 over pipes takes an interleaved or an L1 WIDTH_SHARDED (ROW_MAJOR, whole-M shards) "
                   "activation");
        }
        s.Nt = Nt;
        if (omc.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
            s.out_sharded = false;
            s.out_dram = omc.buffer_type() == BufferType::DRAM;
        } else if (omc.buffer_type() == BufferType::L1 && omc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
                   omc.shard_spec().has_value() &&
                   corerange_to_cores(omc.shard_spec()->grid, std::nullopt,
                                      omc.shard_spec()->orientation == ShardOrientation::ROW_MAJOR) == workers &&
                   omc.shard_spec()->shape[0] == Mpad && omc.shard_spec()->shape[1] == s.W * 32) {
            s.out_sharded = true;
        } else {
            refuse("mcast_in0 over pipes writes an interleaved output or an L1 WIDTH_SHARDED one with shard i on worker "
                   "i ([M, per_core_N x 32])");
        }
    }
    // the pipes' receivers must be exactly the workers (tt-metal's make_in1_prefetcher_pipe_relay)
    {
        const CoreRangeSet recv = metal_exp::GetPrefetcherPipeReceiverCores(ttnn::prefetcher_pipe_refs(pipes));
        const CoreRangeSet wk = cores_of(workers);
        s.n_rects = uint32_t(std::max<size_t>(1, wk.ranges().size()));
        if (s.n_rects == 1 && workers.size() >= 2) {  // GCB6: the activation multicast's reach (MCAST / GMC)
            s.mc_hops = std::max(1u, mcast_geom(workers, dev, in0_noc1()).hops);
        }
        if (call.gather) {  // GCB6: the direct gather's busiest link
            s.g_link_b = gather_link_bytes(workers, double(s.MR) * s.KB * s.a_tb, in0_noc1() ? 1 : 0);
        }
        if (recv.num_cores() != wk.num_cores() || !recv.contains(wk)) {
            refuse("the pipes' receivers " + recv.str() + " must be exactly the " + std::to_string(workers.size()) +
                   " workers " + wk.str() + " (as tt-metal: " +
                   (call.gather ? "the activation's ring" : "the config grid's first cores, row-major") + ")");
        }
    }
    if (sub_device_id.has_value()) {
        const auto wc = dev->worker_cores(HalProgrammableCoreType::TENSIX, *sub_device_id);
        for (const auto& c : workers) {
            if (!wc.contains(c)) {
                refuse("worker " + c.str() + " is outside sub_device_id's worker cores");
            }
        }
    }
    if (s.dram_sender) {
        check_dram_sender_delivery(pipes, w, workers);
    }
    if (bias.has_value()) {  // tt-metal fuses a bias in mcast_in0 over pipes (its gather_in0 refuses one)
        const auto& b = *bias;
        if (call.gather) {
            refuse("gather_in0 takes no bias (tt-metal's gather_in0 refuses one too)");
        }
        if (b.device() != dev || !is_tile32(b) || b.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED ||
            b.padded_shape()[-1] / 32 < Nt || b.padded_shape().volume() / b.padded_shape()[-1] != 32) {
            refuse("the bias must be an interleaved [1, N] row (one row of 32x32 tiles) on the activation's device");
        }
        s.bias = true;
        s.bias_dram = b.memory_config().buffer_type() == BufferType::DRAM;
        const auto bdt = amm::dt_of(b.dtype());
        s.b_fmt = hw::dt_format(bdt);
        s.b_tb = hw::dt_tile_bytes(bdt, 32);
    }
    s.epi.idt = amm::dt_of(a.dtype());
    s.epi.odt = dtype.has_value() ? amm::dt_of(*dtype) : amm::dt_of(a.dtype());
    if (output_tensor.has_value()) {
        s.epi.odt = amm::dt_of(output_tensor->dtype());
    }
    const auto wdt = amm::dt_of(w.dtype());
    s.w_fmt = hw::dt_format(wdt);
    s.a_tb = hw::dt_tile_bytes(s.epi.idt, 32);
    s.w_tb = hw::dt_tile_bytes(wdt, 32);
    s.o_tb = hw::dt_tile_bytes(s.epi.odt, 32);
    const uint32_t entry = s.KB * s.W * s.w_tb;
    s.ring_blocks = pipes.front()->ring_size() / entry;
    {  // GCB5 (DESIGN.md 2.74 "Window"): the receivers one sender's bank feeds per block: a worker sender core's
       // pipes' receivers (writer_pipe_metal2: one bank per sender core); a DRAM sender's lane is its bank, which
       // streams every receiver whose shards it holds (the tensor prefetcher: one sender endpoint per bank)
        std::map<uint64_t, uint32_t> per;
        if (s.dram_sender) {
            for (const auto& d : metal_exp::GetTensorPrefetcherReceiverShards(ttnn::prefetcher_pipe_refs(pipes))) {
                ++per[d.bank];
            }
        } else {
            for (const auto& p : pipes) {
                per[(uint64_t(p->sender_core().x) << 32) | p->sender_core().y] +=
                    uint32_t(p->receiver_cores().num_cores());
            }
        }
        for (const auto& [k, n] : per) {
            s.rpb = std::max(s.rpb, n);
        }
    }
    if (s.dram_sender) {  // GCB7 (DESIGN.md 2.95): the DRISC sender cores per bank (a pipe per DRISC; its sender's
                          // DRAM-logical x is the bank) and the receivers of the busiest one
        std::map<uint32_t, uint32_t> spb;
        for (const auto& p : pipes) {
            ++spb[uint32_t(p->sender_core().x)];
            s.dram_nps = std::max(s.dram_nps, uint32_t(p->receiver_cores().num_cores()));
        }
        for (const auto& [b, n] : spb) {
            s.dram_spb = std::max(s.dram_spb, n);
        }
    }
    if (!s.dram_sender) {  // GCB6 (GCB5-1): the senders' writes per block on the column model's NoC0 routes
        const anoc::Die die;
        std::map<anoc::Link, double> load;
        bool inside = true;
        for (const auto& p : pipes) {
            const CoreCoord sc = p->sender_core();
            for (const auto& rc : corerange_to_cores(p->receiver_cores(), std::nullopt, true)) {
                if (int(sc.x) >= die.gx || int(sc.y) >= die.gy || int(rc.x) >= die.gx || int(rc.y) >= die.gy) {
                    inside = false;
                    continue;
                }
                for (const auto& l : anoc::route(0, die.phys(int(sc.x), int(sc.y)), die.phys(int(rc.x), int(rc.y)))) {
                    load[l] += double(entry);
                }
            }
        }
        for (const auto& [l, b] : load) {
            s.snd_link_b = inside ? std::max(s.snd_link_b, b) : 0.0;
        }
    }
    if (call.gather && !call.stream_in1 && s.ring_blocks < s.R) {
        refuse("gather_in0 with stream_in1=False delivers the whole layer in K order: the pipe ring must hold " +
               std::to_string(s.R) + " K blocks of " + std::to_string(entry) + " B, it holds " +
               std::to_string(s.ring_blocks) + " (as tt-metal)");
    }
    if (call.untilize_out) {  // GCB4: tt-metal's untilize_out (validate_matmul_untilize_out: bf16 / fp32 only)
        if (s.epi.odt != Dt::BF16 && s.epi.odt != Dt::FP32) {
            refuse("untilize_out needs a bfloat16 or float32 output (as tt-metal)");
        }
        if (hw::is_pair(hw::act_key(activation))) {
            refuse("untilize_out with SwiGLU");
        }
        s.untilize = true;
    }
    s.fid = fid_of(fidelity_name);
    s.dst32 = dst_fp32;
    {
        // GCB4: the L1 the program's CBs take on a worker (the relay aliases the pipes' rings; a sharded output is the
        // output tensor), against what the caller's L1 tensors leave (cost::cb_room_from_allocator). mcast_in0 whose
        // resident M x K does not fit streams it (in0_stream); gather_in0's ring needs every shard resident (as
        // tt-metal's, whose ring holds the shards in L1 too)
        const bool d32 = hw::dst_fp32(s.dst32, s.epi.fp32_out());
        const uint64_t blk = uint64_t(s.MR) * s.KB * s.a_tb;
        const uint64_t outb = uint64_t(s.MR) * s.W * s.o_tb;
        uint64_t rest = (s.out_sharded ? 0 : outb) + (s.untilize ? outb : 0) + (s.in0_tr ? 2 * blk : 0) +
                        (s.MR * s.W > 8 || s.bias || s.in0_tr ? uint64_t(s.MR) * s.W * hw::part_tile_bytes(32, d32) : 0) +
                        (s.bias ? uint64_t(s.W) * s.b_tb : 0);
        const uint64_t room = cost::cb_room_from_allocator(dev);
        if (blk * s.NB + rest > room) {
            if (s.form == PipeForm::Gather) {
                refuse("gather_in0: the ring's " + std::to_string(s.NB) + " activation shards (" +
                       std::to_string(blk * s.NB) + " B) and the program's other buffers do not fit the " +
                       std::to_string(room) + " B of L1 the device leaves");
            }
            if (blk * 2 + rest > room) {
                refuse("mcast_in0: two activation blocks (" + std::to_string(2 * blk) + " B) and the program's other "
                       "buffers do not fit the " + std::to_string(room) + " B of L1 the device leaves");
            }
            s.in0_stream = true;
        }
        if (debug::get("PIPE_STREAM") == std::optional<std::string>("1") && s.form == PipeForm::Mcast) {
            s.in0_stream = true;  // test hook: the streamed activation at any size
        }
    }
    const auto key = hw::act_key(activation);
    if (hw::is_pair(key)) {
        refuse("SwiGLU needs automatmul's paired weight; the pipes deliver tt-metal's");
    }
    // a generic unary op (KEY:UNARY:..., the package's form of an activation tt-metal does not fuse) keeps its key
    s.epi.act = hw::is_unary_key(key) ? key : hw::act_variant(key, s.epi.odt, act_exact);
    if (const auto m = debug::get("PIPE_PACE"); m.has_value()) {  // GCB7 A/B hook: the paced gather (0 never, N forced)
        s.force_pace = std::stoi(*m);
        if (s.force_pace < 0 || s.force_pace > 64) {
            refuse("PIPE_PACE is 0 (never) or the blocks the gather reads ahead (1 .. 64)");
        }
    }
    if (const auto m = debug::get("PIPE_RING"); m.has_value()) {  // GCB8 A/B hook: the neighbour ring (0 never, 1 forced)
        if (*m != "0" && *m != "1") {
            refuse("PIPE_RING is 0 (never) or 1 (the neighbour ring forced)");
        }
        s.force_ring = *m == "1" ? 1 : 0;  // (gather_in0 on two or more ring cores only; the other forms ignore it)
    }
    if (const auto m = debug::get("PIPE_RKO"); m.has_value()) {  // GCB8 A/B hook: K order computed in ring order
        if (*m != "0" && *m != "1") {
            refuse("PIPE_RKO is 0 or 1 (K-order arrival computed in ring order over the neighbour ring)");
        }
        s.force_rko = *m == "1" ? 1 : 0;  // (gather_in0 K order over a ring that holds the layer, SPILL 0; else ignored)
    }
    if (const auto m = debug::get("PIPE_AVO"); m.has_value()) {  // GCB10 A/B hook: availability order
        s.force_avo = *m == "0" ? 0 : *m == "1" ? 1 : *m == "ring" ? 2 : *m == "k" ? 3 : -2;
        if (s.force_avo == -2) {
            refuse("PIPE_AVO is 0 (never), 1 (where it applies), ring or k (every core in that order)");
        }
    }
    if (const auto m = debug::get("PIPE_AVOG"); m.has_value()) {  // GCB10 A/B hook: availability order's gather
        if (*m != "0" && *m != "1") {
            refuse("PIPE_AVOG is 0 (the direct reads) or 1 (the neighbour ring)");
        }
        s.force_avog = *m == "1" ? 1 : 0;
    }
    if (const auto m = debug::get("PIPE_OWN"); m.has_value()) {  // GCB10 A/B hook: the own shard in place
        if (*m != "0" && *m != "1") {
            refuse("PIPE_OWN is 0 (the gather copies the own shard) or 1 (compute reads it in place)");
        }
        s.force_own = *m == "1" ? 1 : 0;
    }
    if (const auto m = debug::get("PIPE_GMC"); m.has_value()) {  // GCB6 A/B hook: gather_in0 K order's multicast
        s.force_gmc = *m == "1" ? 1 : 0;
    }
    if (const auto m = debug::get("PIPE_IN0MODE"); m.has_value()) {  // GCB6 A/B hook: the activation path forced
        s.force_in0 = *m == "peer" ? 0 : *m == "direct" ? 1 : *m == "mcast" ? 2 : -1;
        if (s.force_in0 < 0) {
            refuse("PIPE_IN0MODE is peer, direct or mcast");
        }
    }
    attrs.plan = plan_pipe(s);
    if (const auto w = debug::get("PIPE_WIN"); w.has_value()) {  // GCB6 A/B hook: pipe_in1's window forced (1, 2, or
        // all: the whole layer held and acked once compute is done, tt-metal's K-order gather consumer; a ring that holds
        // the layer only)
        if (*w == "all") {
            if (s.ring_blocks < s.NB) {
                refuse("PIPE_WIN=all needs a pipe ring that holds the whole layer");
            }
            attrs.plan.win = s.NB;
        } else {
            attrs.plan.win = *w == "1" ? 1u : 2u;
        }
    }
    attrs.workers = workers;
    attrs.prefetcher_pipes = pipes;
    attrs.kernel_dir = kernel_dir;
    attrs.fabric = amm::fabric_enabled(dev);
    if (info != nullptr) {
        info->shape = s;
        info->plan = attrs.plan;
    }
    // the output
    Tensor out;
    ttnn::Shape oshape = as;
    if (s.in0_tr) {  // [K, M] -> [M, N]
        oshape[oshape.rank() - 2] = as[-1];
    }
    oshape[oshape.rank() - 1] = N;
    const TensorSpec ospec(
        oshape,
        TensorLayout(amm::data_type_of(s.epi.odt),
                     s.untilize ? PageConfig(Layout::ROW_MAJOR) : PageConfig(Layout::TILE, Tile({32, 32})), omc));
    if (output_tensor.has_value()) {
        if (output_tensor->tensor_spec() != ospec) {
            refuse("output_tensor's spec differs from the call's output spec");
        }
        out = *output_tensor;
    } else {
        out = ttnn::create_device_tensor(ospec, dev);
    }
    if (s.untilize && !s.out_sharded) {  // the row-major pages: one per row of every lead batch
        s.o_row_b = uint32_t(out.buffer()->aligned_page_size());
        const uint64_t rows = out.padded_shape().volume() / out.padded_shape()[-1];
        const uint64_t lead = rows / std::max<uint32_t>(1u, oshape[-2]);
        if (lead > 1 && oshape[-2] % 32 != 0) {
            refuse("untilize_out with a batched interleaved output needs M % 32 == 0 (the padded tile rows interleave "
                   "the batches' rows)");
        }
        s.m_rows = uint32_t(rows);
        if (attrs.page0 != 0) {
            refuse("untilize_out with an output page offset");
        }
        attrs.plan = plan_pipe(s);  // (the row count prices the row writes)
        if (info != nullptr) {
            info->shape = s;
            info->plan = attrs.plan;
        }
    }
    uint64_t h = 0x91FEULL;
    for (uint64_t v : {uint64_t(s.form), uint64_t(s.R), uint64_t(s.MR), uint64_t(s.KB), uint64_t(s.NB), uint64_t(s.KV),
                       uint64_t(s.W), uint64_t(s.a_tb), uint64_t(s.w_tb), uint64_t(s.o_tb), uint64_t(s.w_fmt),
                       uint64_t(s.ring_blocks), uint64_t(s.ring_order), uint64_t(s.dram_sender), uint64_t(s.in0),
                       uint64_t(s.in0_dram), uint64_t(s.in0_shards), uint64_t(s.in0_sw), uint64_t(s.out_sharded),
                       uint64_t(s.out_dram), uint64_t(s.Nt), uint64_t(s.fid), uint64_t(s.dst32), uint64_t(s.epi.odt),
                       uint64_t(s.epi.idt), uint64_t(s.bias), uint64_t(s.bias_dram), uint64_t(s.b_tb),
                       uint64_t(s.b_fmt), uint64_t(attrs.plan.spill), uint64_t(attrs.plan.sbh),
                       uint64_t(attrs.plan.sbw), uint64_t(attrs.plan.win), uint64_t(attrs.fabric),
                       uint64_t(s.untilize), uint64_t(s.o_row_b), uint64_t(s.m_rows), uint64_t(s.in0_stream),
                       uint64_t(s.in0_tr), uint64_t(s.rpb), uint64_t(attrs.plan.in0_direct), uint64_t(s.n_rects), uint64_t(attrs.plan.in0_win),
                       uint64_t(attrs.plan.in0_mcg), uint64_t(s.mc_hops),
                       uint64_t(attrs.plan.in0_gmc), uint64_t(s.snd_link_b), uint64_t(s.dram_spb), uint64_t(s.dram_nps), uint64_t(attrs.plan.in0_pace),
                       uint64_t(attrs.plan.in0_ring), uint64_t(attrs.plan.in1_rko), uint64_t(attrs.plan.in1_avo),
                       uint64_t(attrs.plan.avo_mode), uint64_t(attrs.plan.in0_own)}) {
        combine(h, v);
    }
    for (const auto& c : workers) {
        combine(h, (uint64_t(c.x) << 32) | c.y);
    }
    for (const auto& c : attrs.owners) {
        combine(h, ((uint64_t(c.x) << 32) | c.y) ^ 0x5A5AULL);
    }
    for (const auto& p : pipes) {  // what the program bakes in from a pipe (the adapter rebinds the pipe itself)
        combine(h, uint64_t(p->sender_core_type()));
        combine(h, (uint64_t(p->sender_core().x) << 32) | p->sender_core().y);
        combine(h, std::hash<std::string>{}(p->receiver_cores().str()));
        combine(h, p->config_address());
        combine(h, p->buffer_address());
        combine(h, p->initial_entry_size());
        combine(h, p->ring_size());
        combine(h, p->num_credit_lanes());
    }
    if (s.epi.act.has_value()) {
        combine(h, std::hash<std::string>{}(s.epi.act->op));
        combine(h, s.epi.act->p0);
        combine(h, s.epi.act->p1);
        combine(h, s.epi.act->p2);
    }
    combine(h, std::hash<std::string>{}(kernel_dir));
    if (const std::string dk = debug::key(); !dk.empty()) {  // the race hooks change the built program
        combine(h, std::hash<std::string>{}(dk));
    }
    combine(h, ttsl::hash::hash_objects_with_default_seed(a.logical_shape(), a.dtype(), a.memory_config(),
                                                         out.memory_config(), out.dtype()));
    attrs.hash = h;
    return ttnn::device_operation::launch<PipeDeviceOperation>(attrs, PipeInputs{a, out, bias});
}

}  // namespace ttnn::experimental::prim::automatmul::pipe
