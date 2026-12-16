// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mlp_program.hpp"

#include <algorithm>
#include <map>
#include <array>
#include <set>

#include <tt_stl/assert.hpp>

#include "../amm_hw.hpp"
#include "../bands/bands_program.hpp"

namespace ttnn::experimental::prim::automatmul::mlp {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t SEM_B = 8;  // phase B's semaphore ids: phase A's + 8
constexpr uint32_t SEM_H = 7;  // the hidden barrier (phase A's unused K-split partial semaphore)
constexpr uint32_t NS_MAX = 8;
const std::map<uint32_t, uint32_t>& cb_b() {  // phase B's CB ids
    static const std::map<uint32_t, uint32_t> m{{0, 2}, {1, 3}, {16, 17}, {24, 26}, {25, 27}};
    return m;
}

std::vector<uint32_t> remap_ct(uint32_t kind, std::vector<uint32_t> ct) {
    const auto& B = cb_b();
    if (kind == 0) {  // wstream
        ct[0] = B.at(ct[0]);
        ct[3] += SEM_B;
        ct[4] += SEM_B;
    } else if (kind == 1) {  // astream_out
        const size_t n = ct.size();
        ct[0] = B.at(ct[0]);
        ct[1] = B.at(ct[1]);
        ct[5] += SEM_B;
        ct[6] += SEM_B;
        ct[n - 3] = B.at(ct[n - 3]);
        ct[n - 2] = B.at(ct[n - 2]);
        ct[n - 1] += SEM_B;
    } else {  // compute
        for (size_t i : {0, 1, 2, 3, 18}) {
            ct[i] = B.at(ct[i]);
        }
    }
    return ct;
}

std::vector<Core> cores_of(const CoreRangeSet& crs, bool row_wise) {  // ttnn.corerange_to_cores
    std::vector<Core> out;
    for (const auto& r : crs.ranges()) {
        if (row_wise) {
            for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                    out.emplace_back(x, y);
                }
            }
        } else {
            for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
                    out.emplace_back(x, y);
                }
            }
        }
    }
    return out;
}

std::map<Core, std::vector<uint32_t>> args_of(const KernelDescriptor& k) {
    std::map<Core, std::vector<uint32_t>> m;
    for (const auto& [c, v] : k.runtime_args) {
        m[{static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y)}] = v;
    }
    return m;
}

}  // namespace

MlpProgram build_fused_mlp_program(
    const WeightLayout& gu,
    const WeightLayout& dn,
    const CallIo& io_a,
    const CallIo& io_b,
    const AutomatmulMlpProgramConfig& cfg) {
    Epilogue epi_a;
    epi_a.act = hw::act_variant(hw::act_key(std::string("swiglu")), Dt::BF16);
    const Epilogue epi_b;
    CallIo ia = io_a, ib = io_b;
    ia.cb_room = cfg.room_a;
    ib.cb_room = cfg.room_b;
    const auto pa = bands::build_bands_program(gu, epi_a, ia, cfg.phase_a);
    const auto pb = bands::build_bands_program(dn, epi_b, ib, cfg.phase_b);
    TT_FATAL(cfg.phase_a.swap == cfg.phase_b.swap, "fused MLP: both phases must put the activation on the same NoC");
    const auto& ka = pa.program.kernels;
    const auto& kb = pb.program.kernels;
    std::set<Core> uni;
    for (const auto* ks : {&ka, &kb}) {
        for (const auto& k : *ks) {
            for (const auto& c : cores_of(k.core_ranges, false)) {
                uni.insert(c);
            }
        }
    }
    const std::vector<Core> uni_v = hw::bbox_cores(std::vector<Core>(uni.begin(), uni.end()));
    const CoreRangeSet crs = hw::rects_crs(uni_v);
    // every phase-B activation sender (all groups), in corerange_to_cores order
    std::vector<uint32_t> b_senders;
    {
        const auto bargs = args_of(kb[1]);
        for (const auto& c : cores_of(kb[1].core_ranges, false)) {
            auto it = bargs.find(c);
            if (it == bargs.end() || it->second.empty() || it->second[0] == 0) {
                continue;
            }
            const auto& r = it->second;
            for (uint32_t i = 0; i < r[7]; ++i) {
                const uint32_t v = r[9 + i];
                if (std::find(b_senders.begin(), b_senders.end(), v) == b_senders.end()) {
                    b_senders.push_back(v);
                }
            }
        }
    }
    TT_FATAL(!b_senders.empty() && b_senders.size() <= NS_MAX, "fused MLP: {} phase-B senders", b_senders.size());
    static const std::map<std::string, std::string> a_defs{
        {"AMM_SWIGLU", "AMMA_SWIGLU"}, {"AMM_ACT_HALF", "AMMA_ACT_HALF"}, {"AMM_ACT_ROWS", "AMMA_ACT_ROWS"},
        {"AMM_ACT_FAST", "AMMA_ACT_FAST"}, {"AMM_OUT_PAIR", "AMMA_OUT_PAIR"}};
    static const std::array<std::pair<const char*, const char*>, 3> srcs{
        {{"wstream.cpp", "mlp_wstream.cpp"}, {"astream_out.cpp", "mlp_astream.cpp"}, {"compute.cpp", "mlp_compute.cpp"}}};
    MlpProgram out;
    out.cores = uni_v;
    std::array<uint32_t, 3> n_a{};  // phase A's per-core arg count per kernel (phase B's args follow)
    auto& pd = out.program;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto& A = ka[i];
        const auto& B = kb[i];
        std::vector<uint32_t> ct(A.compile_time_args.begin(), A.compile_time_args.end());
        const uint32_t ct_a = ct.size();
        const auto ctB = remap_ct(i, std::vector<uint32_t>(B.compile_time_args.begin(), B.compile_time_args.end()));
        ct.insert(ct.end(), ctB.begin(), ctB.end());
        const auto argsA = args_of(A), argsB = args_of(B);
        const auto ca = cores_of(A.core_ranges, false), cb = cores_of(B.core_ranges, false);
        const std::set<Core> setA(ca.begin(), ca.end()), setB(cb.begin(), cb.end());
        const uint32_t nA = argsA.at(*setA.begin()).size(), nB = argsB.at(*setB.begin()).size();
        n_a[i] = nA;
        KernelDescriptor k;
        for (const auto& c : uni_v) {
            std::vector<uint32_t> r = setA.contains(c) ? argsA.at(c) : std::vector<uint32_t>(nA, 0);
            const std::vector<uint32_t> rb = setB.contains(c) ? argsB.at(c) : std::vector<uint32_t>(nB, 0);
            r.insert(r.end(), rb.begin(), rb.end());
            if (i == 1) {
                r.push_back(b_senders.size());
                r.insert(r.end(), b_senders.begin(), b_senders.end());
                r.resize(r.size() + NS_MAX - b_senders.size(), 0);
            }
            k.runtime_args.emplace_back(CoreCoord{c.first, c.second}, r);
        }
        std::string fast_a;
        for (const auto& [n, v] : A.defines) {
            auto it = a_defs.find(n);
            k.defines.emplace_back(it != a_defs.end() ? it->second : n, v);
            if (n == "AMM_FAST_MM") {
                fast_a = v;
            }
        }
        // BSM3: phase B's AMM_OUT_WVC (a DRAM output on NoC1, program5's out_wvc_defines) becomes AMMB_OUT_WVC:
        // mlp_astream.cpp defines AMM_OUT_WVC around phase B's astream_out only (phase A writes the L1 hidden)
        std::vector<std::pair<std::string, std::string>> dB(B.defines.begin(), B.defines.end());
        if (i == 1) {
            const auto it = std::find_if(dB.begin(), dB.end(), [](const auto& d) { return d.first == "AMM_OUT_WVC"; });
            if (it != dB.end()) {
                dB.erase(std::remove_if(dB.begin(), dB.end(), [](const auto& d) { return d.first == "AMM_OUT_WVC"; }),
                         dB.end());
                k.defines.emplace_back("AMMB_OUT_WVC", "1");
            }
        }
        // KRN: phase B's AMM_OUT_POSTED (a DRAM output written posted with its fence) likewise becomes AMMB_OUT_POSTED
        if (i == 1) {
            const auto it = std::find_if(dB.begin(), dB.end(), [](const auto& d) { return d.first == "AMM_OUT_POSTED"; });
            if (it != dB.end()) {
                dB.erase(std::remove_if(dB.begin(), dB.end(), [](const auto& d) { return d.first == "AMM_OUT_POSTED"; }),
                         dB.end());
                k.defines.emplace_back("AMMB_OUT_POSTED", "1");
            }
            // KRN fence-early (DESIGN.md 2.41): phase B's AMM_FENCE_EARLY likewise becomes AMMB_FENCE_EARLY
            if (std::find_if(dB.begin(), dB.end(), [](const auto& d) { return d.first == "AMM_FENCE_EARLY"; }) !=
                dB.end()) {
                dB.erase(std::remove_if(dB.begin(), dB.end(), [](const auto& d) { return d.first == "AMM_FENCE_EARLY"; }),
                         dB.end());
                k.defines.emplace_back("AMMB_FENCE_EARLY", "1");
            }
        }
        for (const auto& [n, v] : k.defines) {
            TT_FATAL(n != "AMM_OUT_WVC", "fused MLP: phase A's defines reach both phases: AMM_OUT_WVC must be phase B's");
            TT_FATAL(n != "AMM_OUT_POSTED", "fused MLP: phase A's output is the L1 hidden: no AMM_OUT_POSTED");
            TT_FATAL(n != "AMM_FENCE_EARLY", "fused MLP: phase A's output is the L1 hidden: no AMM_FENCE_EARLY");
        }
        for (const auto& [n, v] : dB) {
            TT_FATAL(n == "AMM_FAST_MM", "fused MLP: phase B define {} unsupported", n);
            TT_FATAL(v == fast_a, "fused MLP: both phases must share AMM_FAST_MM");
        }
        if (dB.empty()) {
            TT_FATAL(fast_a.empty(), "fused MLP: both phases must share AMM_FAST_MM");
        }
        k.defines.emplace_back("AMM_CT_B", std::to_string(ct_a));
        k.defines.emplace_back("AMM_RT_B", std::to_string(nA));
        if (i == 1) {
            k.defines.emplace_back("AMM_RT_X", std::to_string(nA + nB));
            k.defines.emplace_back("AMM_MLP_SEMH", std::to_string(SEM_H));
            k.defines.emplace_back("AMM_MLP_NW", std::to_string(pa.members));
        }
        std::string src = A.kernel_source;
        const auto pos = src.rfind(srcs[i].first);
        src.replace(pos, std::string(srcs[i].first).size(), srcs[i].second);
        k.kernel_source = src;
        k.source_type = KernelDescriptor::SourceType::FILE_PATH;
        k.core_ranges = crs;
        k.compile_time_args = ct;
        k.config = A.config;
        if (auto* cc = std::get_if<ComputeConfigDescriptor>(&k.config)) {
            for (const auto& [s, d] : cb_b()) {
                if (!cc->unpack_to_dest_mode.empty()) {
                    cc->unpack_to_dest_mode[d] = cc->unpack_to_dest_mode[s];
                }
            }
        }
        pd.kernels.push_back(std::move(k));
    }
    for (const auto& s : pa.io_slots) {  // [a, w, out] of phase A -> x, W_gu, hidden
        static constexpr std::array<uint32_t, 3> to{0, 1, 3};
        out.io_slots.push_back(bands::IoSlot{s.kernel, s.core, s.index, to.at(s.io), s.offset});
    }
    for (const auto& s : pb.io_slots) {  // [a, w, out] of phase B -> hidden, W_down, y
        static constexpr std::array<uint32_t, 3> to{3, 2, 4};
        out.io_slots.push_back(bands::IoSlot{s.kernel, s.core, n_a.at(s.kernel) + s.index, to.at(s.io), s.offset});
    }
    for (auto c : pa.program.cbs) {
        c.core_ranges = crs;
        pd.cbs.push_back(c);
    }
    for (auto c : pb.program.cbs) {
        for (auto& f : c.format_descriptors) {
            f.buffer_index = cb_b().at(f.buffer_index);
        }
        c.core_ranges = crs;
        pd.cbs.push_back(c);
    }
    for (uint32_t i = 0; i < 2 * SEM_B; ++i) {
        SemaphoreDescriptor s;
        s.id = i;
        s.core_ranges = crs;
        s.initial_value = 0;
        pd.semaphores.push_back(s);
    }
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::mlp
