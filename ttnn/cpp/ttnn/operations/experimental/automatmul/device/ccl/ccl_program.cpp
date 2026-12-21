// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _ccl.py's program builders (see ccl_program.hpp). The 2D matmul part of each fused program is
// mm2d::build_mm2d_program (with the collectives' Mm2dExtra), edited here kernel by kernel as _ccl edits program_2d's
// descriptors; parity (b) compares every per-die descriptor (parity/run_ccl_parity.sh).

#include "ccl_program.hpp"

#include <algorithm>
#include <stdexcept>

#include <tt_stl/assert.hpp>

#include "../amm_hw.hpp"
#include "../amm_debug.hpp"
#include "../mm2d/mm2d_program.hpp"

namespace ttnn::experimental::prim::automatmul::ccl {

bool ccl_acked() { return debug::get_or("CCL_ACKED", "0") == "1"; }

using namespace tt::tt_metal;

namespace {

int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// the descriptor's own containers (SmallVector on newer trees)
using Kernels = decltype(ProgramDescriptor::kernels);
using CBs = decltype(ProgramDescriptor::cbs);
using Sems = decltype(ProgramDescriptor::semaphores);

std::string base(const std::string& p) {
    const auto i = p.find_last_of('/');
    return i == std::string::npos ? p : p.substr(i + 1);
}

std::vector<uint32_t>& rt_at(KernelDescriptor& k, uint32_t x, uint32_t y) {
    for (auto& [c, a] : k.runtime_args) {
        if (c.x == x && c.y == y) {
            return a;
        }
    }
    TT_THROW("automatmul CCL: no runtime args at ({}, {}) for {}", x, y, k.kernel_source);
}

std::vector<Core> cores_of(const KernelDescriptor& k) {  // _ccl._cores_of: range by range, rows then columns
    std::vector<Core> out;
    for (const auto& r : k.core_ranges.ranges()) {
        for (auto y = r.start_coord.y; y <= r.end_coord.y; ++y) {
            for (auto x = r.start_coord.x; x <= r.end_coord.x; ++x) {
                out.emplace_back(uint32_t(x), uint32_t(y));
            }
        }
    }
    return out;
}

CoreRangeSet one_each(const std::vector<Core>& cores) {
    std::vector<CoreRange> rs;
    for (const auto& c : cores) {
        rs.emplace_back(CoreCoord{c.first, c.second}, CoreCoord{c.first, c.second});
    }
    return CoreRangeSet(rs);
}

CoreRangeSet rect(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    return CoreRangeSet(CoreRange(CoreCoord{x0, y0}, CoreCoord{x1, y1}));
}

CBDescriptor cb_bf16(uint32_t total, const CoreRangeSet& cores, uint8_t index, uint32_t page) {
    CBDescriptor d;
    d.total_size = total;
    d.core_ranges = cores;
    CBFormatDescriptor f;
    f.buffer_index = index;
    f.data_format = tt::DataFormat::Float16_b;
    f.page_size = page;
    d.format_descriptors.push_back(f);
    return d;
}

SemaphoreDescriptor sem(uint32_t id, const CoreRangeSet& cores) {
    SemaphoreDescriptor s;
    s.id = id;
    s.core_ranges = cores;
    s.initial_value = 0;
    return s;
}

std::string join_xy(const std::vector<std::pair<uint32_t, uint32_t>>& v) {
    std::string s;
    for (const auto& [x, y] : v) {
        s += (s.empty() ? "" : ",") + std::to_string(x) + "," + std::to_string(y);
    }
    return s;
}

std::string join(const std::vector<uint32_t>& v) {
    std::string s;
    for (auto x : v) {
        s += (s.empty() ? "" : ",") + std::to_string(x);
    }
    return s;
}

// _ccl._kd: one worker kernel on one core (reader config = NCRISC, writer = BRISC; swap flips xag_rd / xag_wr)
KernelDescriptor kd(
    const std::string& src, const Core& core, const std::vector<uint32_t>& ct, const std::vector<uint32_t>& rt,
    bool writer, bool swap) {
    const auto b = base(src);
    const auto sw = debug::get("CCL_SWAP");  // debug hook: the gather workers' RISCs swapped (a timing perturbation)
    if ((sw ? *sw == "1" : swap) && (b == "xag_rd.cpp" || b == "xag_wr.cpp")) {
        writer = !writer;
    }
    KernelDescriptor k;
    k.kernel_source = src;
    k.source_type = KernelDescriptor::SourceType::FILE_PATH;
    k.core_ranges = one_each({core});
    k.compile_time_args = ct;
    if (b == "xag_wr.cpp" && !ccl_acked()) {
        // KRN (DESIGN.md 2.41, the collectives fix): the local copy into G (DRAM) posted, fenced at the kernel end
        k.defines.emplace_back("AMM_OUT_POSTED", "1");
    }
    k.runtime_args.emplace_back(CoreCoord{core.first, core.second}, rt);
    if (writer) {
        k.config = WriterConfigDescriptor{};
    } else {
        k.config = ReaderConfigDescriptor{};
    }
    return k;
}

struct Other {
    Kernels ks;
    CBs cbs;
    Sems sems;
};

// GCL: the general gather's defines of worker (rank r, direction d) (xag_common.h XAG_GEN); mc: the multicast gather
// (XAG_MC) with the per-rank arrival counters cnt
KernelDescriptor::Defines gen_defines(const RingGeo& g, uint32_t r, uint32_t d, bool mc = false,
                                      const std::vector<uint32_t>& cnt = {}) {
    const auto ws = worker_seg(g, r, d);
    auto lst = [](const std::vector<uint32_t>& v) { return v.empty() ? std::string("0") : join(v); };
    if (!mc) {
        return {{"XAG_GEN", "1"},
                {"XAG_NG", std::to_string(g.n)},
                {"XAG_NSS", std::to_string(ws.nss)},
                {"XAG_NSR", std::to_string(ws.nsr)},
                {"XAG_HALF", ws.half ? "1" : "0"},
                {"XAG_DST", lst(ws.dst)},
                {"XAG_SRC", lst(ws.src)},
                {"XAG_LCDIR", worker_seg(g, r, 0).nss > 0 ? "0" : "1"}};
    }
    const auto m = mc_worker(g, r, d);
    return {{"XAG_GEN", "1"},
            {"XAG_MC", "1"},
            {"XAG_NG", std::to_string(g.n)},
            {"XAG_NSS", m.ra > 0 || m.rb > 0 ? "1" : "0"},
            {"XAG_NSR", std::to_string(m.src.size())},
            {"XAG_HALF", "0"},
            {"XAG_DST", "0"},
            {"XAG_SRC", "0"},
            {"XAG_LCDIR", mc_worker(g, r, 0).ra > 0 ? "0" : "1"},
            {"XAG_RANK", std::to_string(r)},
            {"XAG_RA", std::to_string(m.ra)},
            {"XAG_RB", std::to_string(m.rb)},
            {"XAG_RR", std::to_string(m.rr)},
            {"XAG_SRCR", lst(m.src)},
            {"XAG_CNT", join(cnt)},
            {"XAG_FARHALF", m.farhalf ? "1" : "0"}};
}

// _ccl.die_programs: per die, `other` plus the 2L ring workers with the die's fabric connections
std::vector<ProgramDescriptor> die_programs(
    const Spec& s, const CclEnv& env, uint32_t xa, uint32_t ga, const std::function<Other(uint32_t)>& other) {
    TT_FATAL(s.L <= env.ring.L, "automatmul CCL: {} links requested, the ring has {}", s.L, env.ring.L);
    const auto [arr, rdy] = env.sems(s.cores);
    const std::vector<uint32_t> cnt = s.mc ? env.sems_n(s.cores, env.ring.n) : std::vector<uint32_t>{};
    const auto crs = one_each(s.cores);
    // xag_common.h SLOT (GCL3: POFF 128 for TPP 4; GCL9: a 2D fabric's header)
    const bool f2d = env.ring.f2d;
    TT_FATAL(!f2d || (!(s.mode & 4096) && !(s.mode & 4) && env.node2d && env.ring.hdr_b > 0),
             "automatmul CCL: under a 2D fabric only the all-gather runs automatmul's fabric kernels (GCL9)");
    const uint32_t poff = gather_poff(s.tpp, f2d ? env.ring.hdr_b : 0);
    const uint32_t slot = poff + s.tpp * s.tb;
    // GCL11 (DESIGN.md 2.90): the multicast gather on a line paced to its farthest source (xag_wr.cpp XAG_PACE, in
    // packets); 0 = unpaced (the GCL7 / GCL9 programs, token-identical)
    const uint32_t pace = gather_pace(s.mc && !env.ring.ring, f2d, s.ch);
    CBs wcbs{cb_bf16(s.nslot * slot, crs, uint8_t(s.ring_cb), slot)};
    Sems wsems;
    for (uint32_t i = 0; i < 3; ++i) {
        wsems.push_back(sem(s.sem_base + i, crs));
    }
    std::vector<std::pair<uint32_t, uint32_t>> vxy;
    for (const auto& c : s.cores) {
        vxy.push_back(env.xy(c));
    }
    std::vector<uint32_t> gate_flat;
    for (const auto& [x, y] : s.gate_cores) {
        gate_flat.push_back(x);
        gate_flat.push_back(y);
    }
    const std::string kdir = env.kernel_dir;
    std::vector<ProgramDescriptor> out;
    const RingGeo& g = env.ring;
    for (uint32_t r = 0; r < g.n; ++r) {
        const Other o = other(r);
        std::vector<KernelDescriptor> rd;
        std::vector<std::vector<uint32_t>> wr_args;
        std::vector<uint32_t> f2d_dir;  // GCL9: per worker (d, link)
        for (uint32_t d = 0; d < 2; ++d) {
            for (uint32_t link = 0; link < s.L; ++link) {
                const uint32_t i = d * s.L + link;
                const auto opp = vxy[(1 - d) * s.L + link];
                // GCL9 (DESIGN.md 2.89): under a 2D fabric the neighbour's fabric node (runtime args, the same binary on
                // every group) and its direction (a define: the same for every group of the axis)
                std::array<uint32_t, 3> nd{0, 0, 0};
                if (f2d) {
                    if (const auto od = nbr(g, r, d)) {
                        nd = env.node2d(r, *od);
                    }
                }
                std::vector<uint32_t> ra{xa, ga, arr, s.rd_delay, r < s.rd_skew.size() ? s.rd_skew[r] : 0u};
                if (f2d) {
                    ra.push_back(nd[0]);
                    ra.push_back(nd[1]);
                }
                // GCL13 debug hook CCL_XNOC (s.xnoc >= 0): direction xnoc's workers send on NoC0, the other's on NoC1
                const bool swd = s.xnoc >= 0 ? int(d) == s.xnoc : s.swap;
                rd.push_back(kd(kdir + "/xag_rd.cpp", s.cores[i], s.ct_args(link, d), ra, false, swd));
                if (s.fsplit > 0) {  // GCL13 debug hook CCL_FSPLIT (xag_common.h XAG_FSPLIT)
                    rd.back().defines.emplace_back("XAG_FSPLIT", std::to_string(s.fsplit));
                }
                if (f2d) {
                    rd.back().defines.emplace_back("XAG_F2D", "1");
                    rd.back().defines.emplace_back("XAG_F2D_DIR", std::to_string(nd[2]));
                    rd.back().defines.emplace_back("XAG_POFF", std::to_string(poff));
                }
                if (s.gen) {
                    const auto gd = gen_defines(g, r, d, s.mc, cnt);
                    rd.back().defines.insert(rd.back().defines.end(), gd.begin(), gd.end());
                }
                if (s.nat) {  // GCL2: natural G (xag_common.h XAG_NAT): the die's rank picks each segment's slice
                    rd.back().defines.emplace_back("XAG_NAT", "1");
                    if (!s.mc) {  // (the multicast defines carry XAG_RANK)
                        rd.back().defines.emplace_back("XAG_RANK", std::to_string(r));
                    }
                }
                if (s.tpp != 2) {  // GCL3: 4-tile packets (xag_common.h XAG_TPP)
                    rd.back().defines.emplace_back("XAG_TPP", std::to_string(s.tpp));
                }
                if (gather_row4(s.tpp, s.kbw)) {  // GCL3: a packet's 4 tiles are consecutive pages (xag_rd.cpp)
                    rd.back().defines.emplace_back("XAG_ROW4", "1");
                }
                // GCL13 (DESIGN.md 2.109): the fused gather's 2-tile reader in its row form on QB2's ring (xag_rd.cpp)
                if ((s.mode & 2) && !(s.mode & (4 | 4096)) && gather_row2(&g, s.tpp, s.mc)) {
                    rd.back().defines.emplace_back("XAG_ROW2", "1");
                }
                if (s.pk == 4) {  // GCL11 (DESIGN.md 2.100): G in 4-tile super-pages
                    rd.back().defines.emplace_back("XAG_PK4", "1");
                } else if (s.pk == 2) {  // GCL12 (DESIGN.md 2.100): G in 2-tile pages
                    rd.back().defines.emplace_back("XAG_PK2", "1");
                }
                std::vector<uint32_t> a{xa, ga, arr, s.delay, rdy, opp.first, opp.second};
                a.insert(a.end(), gate_flat.begin(), gate_flat.end());
                if (f2d) {  // GCL9: xag_wr.cpp reads them ahead of the fabric connection
                    a.push_back(nd[0]);
                    a.push_back(nd[1]);
                }
                wr_args.push_back(a);
                f2d_dir.push_back(nd[2]);
            }
        }
        auto wr = [&](const std::vector<std::vector<uint32_t>>& extra) {
            std::vector<KernelDescriptor> v;
            for (uint32_t d = 0; d < 2; ++d) {
                for (uint32_t link = 0; link < s.L; ++link) {
                    const uint32_t i = d * s.L + link;
                    auto a = wr_args[i];
                    a.insert(a.end(), extra[i].begin(), extra[i].end());
                    v.push_back(kd(kdir + "/xag_wr.cpp", s.cores[i], s.ct_args(link, d), a, true,
                                   s.xnoc >= 0 ? int(d) == s.xnoc : s.swap));  // (GCL13: CCL_XNOC)
                    if (s.fsplit > 0) {
                        v.back().defines.emplace_back("XAG_FSPLIT", std::to_string(s.fsplit));
                    }
                    if (s.gen) {
                        const auto gd = gen_defines(g, r, d, s.mc, cnt);
                        v.back().defines.insert(v.back().defines.end(), gd.begin(), gd.end());
                    }
                    if (s.nat) {
                        v.back().defines.emplace_back("XAG_NAT", "1");
                        if (!s.mc) {
                            v.back().defines.emplace_back("XAG_RANK", std::to_string(r));
                        }
                    }
                    if (s.tpp != 2) {
                        v.back().defines.emplace_back("XAG_TPP", std::to_string(s.tpp));
                    }
                    if (f2d) {  // GCL9 (DESIGN.md 2.89)
                        v.back().defines.emplace_back("XAG_F2D", "1");
                        v.back().defines.emplace_back("XAG_F2D_DIR", std::to_string(f2d_dir[i]));
                        v.back().defines.emplace_back("XAG_POFF", std::to_string(poff));
                    }
                    if (pace > 0) {  // GCL11 (DESIGN.md 2.90)
                        v.back().defines.emplace_back("XAG_PACE", std::to_string(pace));
                    }
                    if (s.pk == 4) {  // GCL11 (DESIGN.md 2.100)
                        v.back().defines.emplace_back("XAG_PK4", "1");
                    } else if (s.pk == 2) {  // GCL12 (DESIGN.md 2.100)
                        v.back().defines.emplace_back("XAG_PK2", "1");
                    }
                }
            }
            return v;
        };
        ProgramDescriptor seed;
        seed.kernels = o.ks;
        seed.kernels.insert(seed.kernels.end(), rd.begin(), rd.end());
        const auto w0 = wr(std::vector<std::vector<uint32_t>>(2 * s.L));
        seed.kernels.insert(seed.kernels.end(), w0.begin(), w0.end());
        seed.semaphores = o.sems;
        seed.semaphores.insert(seed.semaphores.end(), wsems.begin(), wsems.end());
        seed.cbs = o.cbs;
        seed.cbs.insert(seed.cbs.end(), wcbs.begin(), wcbs.end());
        std::vector<std::vector<uint32_t>> conn;
        for (uint32_t d = 0; d < 2; ++d) {
            const auto od = nbr(g, r, d);
            for (uint32_t link = 0; link < s.L; ++link) {
                if (!od || (s.mc && mc_worker(g, r, d).ra == 0 && mc_worker(g, r, d).rb == 0)) {
                    // GCL: a line's end (the worker only receives: XAG_NSS 0, no connection)
                    conn.emplace_back();
                    continue;
                }
                conn.push_back(env.fabric(r, *od, env.link_index(r, *od, link), seed, s.cores[d * s.L + link]));
            }
        }
        ProgramDescriptor pd;
        pd.kernels = o.ks;
        pd.kernels.insert(pd.kernels.end(), rd.begin(), rd.end());
        const auto w1 = wr(conn);
        pd.kernels.insert(pd.kernels.end(), w1.begin(), w1.end());
        pd.semaphores = seed.semaphores;
        pd.cbs = seed.cbs;
        out.push_back(std::move(pd));
    }
    return out;
}

// _ccl.worker_slots: (rd kernels, then wr) x cores: arg 0 = source (x_io), arg 1 = destination (g_io)
std::vector<IoSlot> worker_slots(uint32_t nk, const Spec& s, std::optional<uint32_t> x_io, std::optional<uint32_t> g_io) {
    std::vector<IoSlot> out;
    for (uint32_t kind = 0; kind < 2; ++kind) {
        for (uint32_t i = 0; i < s.cores.size(); ++i) {
            const uint32_t ki = nk + kind * s.cores.size() + i;
            if (x_io) {
                out.push_back(IoSlot{ki, s.cores[i], 0, *x_io, 0});
            }
            if (g_io) {
                out.push_back(IoSlot{ki, s.cores[i], 1, *g_io, 0});
            }
        }
    }
    return out;
}

// _ccl._program_2d: automatmul's 2D program of a plan chunk (amm in0 sender, bf16 output)
struct Prog2D {
    mm2d::Mm2dProgram p;
    std::vector<IoSlot> slots;  // _slots_2d(info, a_io, o_io)
};
Prog2D program_2d(
    const WeightLayout& w, const Epilogue& epi, const CclEnv& env, uint32_t a_addr, uint32_t w_addr, uint32_t out_addr,
    const cost2d::Chunk& ch, std::optional<uint32_t> budget, std::optional<uint32_t> nt0, const mm2d::Mm2dExtra& extra,
    std::optional<uint32_t> a_io, std::optional<uint32_t> o_io, uint32_t bias_addr = 0, bool out_l1 = false,
    bool out_sharded = false, const AgIo* tern = nullptr) {
    Automatmul2DChunk k;
    const auto& c = ch.cfg;
    k.Mt = ch.Mt;
    k.Nt = ch.Nt;
    k.mt0 = ch.mt0;
    k.nt0 = nt0.value_or(ch.nt0);
    k.ibw = c.ibw;
    k.sub_h = c.sh;
    k.sub_w = c.sw;
    k.rem = c.rem;
    k.pcm = c.pcm;
    k.pcn = c.pcn;
    k.l1acc = c.l1acc;
    k.read_ahead = c.read_ahead;
    k.cb_budget = budget.value_or(c.budget);
    k.in0_amm = true;
    // GCL6 (DESIGN.md 2.80): the plan's orientation (only FusedAG's plans are transposed: Plan2DArgs::tr); transposed,
    // the in0 senders are row 0 (block (x, y) on core (y, x)), the in1 senders column 0, on swapped NoCs (mm2d)
    k.tr = c.tr;
    k.nob = 1;
    k.nobw = 1;
    CallIo io;
    io.M = ch.Mt * 32;
    io.in_tile_h = 32;
    io.a_addr = a_addr;
    io.w_addr = w_addr;
    io.out_addr = out_addr;
    io.a_accessor_ct = env.a_accessor_ct;
    io.out_accessor_ct = env.out_accessor_ct;
    io.kernel_dir = env.kernel_dir;
    // GCL2: a fused bias (Epilogue::bias; baked: the call is keyed by its address) and an L1 interleaved output
    io.bias_addr = bias_addr;
    io.bias_accessor_ct = env.bias_accessor_ct;
    io.out_l1 = out_l1;
    io.out_sharded = out_sharded;  // GCL4 (C3)
    if (tern != nullptr && epi.tern) {  // GCL5 (C9): the fused addcmul's operands (io kIoTern / + 1, patched per call)
        io.ta_io = kIoTern;
        io.ta_addr = tern->tern_a;
        io.tb_addr = tern->tern_b;
        io.ta_accessor_ct = tern->tern_a_ct;
        io.tb_accessor_ct = tern->tern_b_ct;
    }
    mm2d::Mm2dExtra ex = extra;
    // KRN (DESIGN.md 2.41, the collectives fix): the DRAM output written posted, each writer fencing its own; under
    // XRS_SIG the writer fences each phase before its signal (mm2d_in1_sender_writer.cpp, xrs_in1_receiver_writer.cpp),
    // the fence reads landing in FENCE_CB (128 B on every core: the out CB may hold the next phase's tiles by then)
    ex.posted = !ccl_acked();
    ex.collective = true;  // no R2D6 in1 VC map in a collective (built posted: extra.posted no longer excludes it)
    Prog2D out{mm2d::build_mm2d_program(w, epi, io, env.w_accessor_ct, k, ex), {}};
    {
        auto& pd = out.p.program;
        bool any = false;
        for (auto& kd_ : pd.kernels) {
            const auto b = base(kd_.kernel_source);
            const bool wr = b == "mm2d_in1_sender_writer.cpp" || b == "mm2d_in1_receiver_writer.cpp" ||
                            b == "tt_mm2d_in1_receiver_writer.cpp";
            if (b == "mm2d_in0_sender.cpp") {
                kd_.defines.emplace_back("AMM_RD1", "1");  // its DRAM tiles <= 1 KiB per command on NoC1 (amm_rd1.h)
            }
            // GCL6: a transposed plan's in1 sender reads the weight on NoC1 (mm2d n_in1s): split under the fabric bit as
            // every NoC1 DRAM read of a collective (AGENT_RULES response-VC lock; cost2d In1Pre prices it so under
            // plan_2d's FabricScope); untransposed it reads on NoC0 and stays as it was
            if (c.tr && b == "mm2d_in1_sender_writer.cpp") {
                kd_.defines.emplace_back("AMM_RD1", "1");
            }
            if (wr && std::any_of(kd_.defines.begin(), kd_.defines.end(),
                                  [](const auto& d) { return d.first == "AMM_OUT_POSTED"; })) {
                kd_.defines.emplace_back("AMM_FENCE_CB", std::to_string(FENCE_CB));
                any = true;
            }
        }
        if (any) {  // on the out CB's cores (index 4: every core of the program)
            const auto oc = std::find_if(pd.cbs.begin(), pd.cbs.end(), [](const CBDescriptor& c) {
                return !c.format_descriptors.empty() && c.format_descriptors[0].buffer_index == 4;
            });
            TT_FATAL(oc != pd.cbs.end(), "automatmul CCL: the 2D program has no output CB");
            const CoreRangeSet cores = oc->core_ranges;
            pd.cbs.push_back(cb_bf16(128, cores, FENCE_CB, 128));
        }
    }
    for (const auto& s : out.p.io_slots) {
        if (s.io == 0 && a_io) {
            out.slots.push_back(IoSlot{s.kernel, s.core, s.index, *a_io, s.offset});
        } else if (s.io == 2 && o_io) {
            out.slots.push_back(IoSlot{s.kernel, s.core, s.index, *o_io, s.offset});
        } else if (epi.tern && (s.io == kIoTern || s.io == kIoTern + 1)) {  // GCL5 (C9)
            out.slots.push_back(s);
        } else if (s.io >= kIoChunk1 && s.io < kIoAfterChunks && o_io) {  // GCL4 (C8): the output chunks' slots, as they are
            out.slots.push_back(IoSlot{s.kernel, s.core, s.index, s.io, s.offset});
        }
    }
    return out;
}

void add_defines(KernelDescriptor& k, const KernelDescriptor::Defines& d) { k.defines.insert(k.defines.end(), d.begin(), d.end()); }

uint64_t w_extent(const WeightLayout& w) { return uint64_t(w.Kt) * w.Nt * w.tb; }

}  // namespace

// ------------------------------------------------------------------------------------------------ Spec
Spec::Spec(
    uint32_t Mt_, uint32_t Ktl_, uint32_t L_, uint32_t depth_, uint32_t nslot_, uint32_t mode_,
    std::vector<Core> cores_, std::vector<std::pair<uint32_t, uint32_t>> gate_cores_,
    std::optional<std::array<uint32_t, 3>> gate_sems_, uint32_t sem_base_, uint32_t kbw_, uint32_t ilv_,
    std::vector<uint32_t> chunks_, uint32_t ch_) :
    Mt(Mt_), Ktl(Ktl_), L(L_), depth(depth_), nslot(nslot_), mode(mode_), cores(std::move(cores_)),
    gate_cores(std::move(gate_cores_)), per_worker(!gate_sems_.has_value()),
    gate_sems(gate_sems_.value_or(std::array<uint32_t, 3>{0, 0, 0})), sem_base(sem_base_), ch(ch_),
    kbw(kbw_ ? kbw_ : Ktl_), ilv(ilv_), chunks(chunks_.empty() ? std::vector<uint32_t>{Mt_} : std::move(chunks_)) {
    if (cores.empty()) {
        cores = default_cores(L);
    }
    const uint32_t K = Ktl;
    strides = [K](uint32_t) { return std::array<uint32_t, 4>{K, 0, 4 * K, 0}; };
    segk = (ilv != 2 || uint64_t(chunks[0]) * kbw / (2 * L) >= SEGK_MIN_PKTS) ? 0 : 1;
    if (depth > 15 || depth > nslot) {
        throw std::invalid_argument("automatmul CCL: depth <= 15 (one trid per packet in flight) and <= nslot");
    }
    bool sorted = std::is_sorted(chunks.begin(), chunks.end());
    if (chunks.back() != Mt || chunks.size() > 4 || !sorted) {
        throw std::invalid_argument("automatmul CCL: chunk row ends (<= 4, ascending, ending at Mt)");
    }
    if (!(mode & 4)) {
        bool bad = Ktl % 2 || Ktl % kbw || (uint64_t(chunks[0]) * kbw) % 2;
        uint32_t prev = 0;
        for (auto e : chunks) {
            bad = bad || (ilv == 2 && (uint64_t(e - prev) * kbw) % 2);
            prev = e;
        }
        if (bad) {
            throw std::invalid_argument("automatmul CCL: Ktl even, kbw | Ktl, chunk rows x kbw even");
        }
    }
}

void Spec::set_tb(uint32_t tb_, std::optional<uint32_t> tpp_) {
    tb = tb_;
    // GCL3 debug hook CCL_DEPTH=n (A / B only, not priced): the gather readers' packets in flight (<= 15: one trid
    // each), the ring nslot = max(12, n + 4)
    if (const auto dh = debug::get("CCL_DEPTH"); dh && !(mode & (4 | 4096))) {
        depth = std::clamp<uint32_t>(uint32_t(std::stoul(*dh)), 1, 15);
        nslot = std::max<uint32_t>(12, depth + 4);
    }
    tpp = (mode & (4 | 4096)) ? 2 : tpp_.value_or(gather_tpp(tb, Ktl, kbw, chunks, mc));
    segk = (ilv != 2 || uint64_t(chunks[0]) * kbw / (tpp * L) >= SEGK_MIN_PKTS) ? 0 : 1;
    // GCL3 debug hook CCL_SEGK=0|1 (A / B only, not priced): forwarding per K block (0) or per chunk (1), ILV 2
    if (const auto sh = debug::get("CCL_SEGK"); sh && ilv == 2 && !(mode & (4 | 4096))) {
        segk = *sh == "1" ? 1 : 0;
    }
    // GCL11 debug hook CCL_CH=n (A / B only, not priced): the multicast gather's packets per arrival increment (each
    // increment a flushed atomic at every router of the range; 4-tile packets: its own packet behind the data)
    if (const auto hh = debug::get("CCL_CH"); hh && mc && !(mode & (4 | 4096))) {
        ch = std::clamp<uint32_t>(uint32_t(std::stoul(*hh)), 1, 64);
    }
}

void Spec::set_group(const RingGeo& g) {
    n = g.n;
    gen = ccl::gen_of(g, mc);  // GCL13 (DESIGN.md 2.109): the 4-die ring's multicast gather is the general one
    if (gen && (ilv != 2 || (mode & (4 | 4096)))) {
        throw std::invalid_argument("automatmul CCL: the general gather (Galaxy groups) runs the full interleave only");
    }
    const uint32_t K = Ktl, nn = n;
    strides = [K, nn](uint32_t) { return std::array<uint32_t, 4>{K, 0, nn * K, 0}; };
}

std::vector<uint32_t> Spec::ct_args(uint32_t link, uint32_t d) const {
    uint32_t ga = 0, gb = 0;
    if (per_worker) {
        ga = GATE_BASE + d * L + link;
        gb = GATE_BASE + 2 * L + d * L + link;
    } else {
        ga = d == 0 ? gate_sems[0] : gate_sems[1];
        gb = gate_sems[2];
    }
    std::vector<uint32_t> a{Mt,        Ktl,          L,     link,   d,
                            nslot,     depth,        mode,  tb,     sem_base,
                            sem_base + 1, uint32_t(gate_cores.size()), ga, gb,
                            ((mode & 256) && d == 1) ? 0u : probe_pkts,
                            ring_cb,   ch,           kbw,   ilv,    uint32_t(chunks.size())};
    for (uint32_t i = 0; i < 4; ++i) {
        a.push_back(i < chunks.size() ? chunks[i] : Mt);
    }
    const auto st = strides(d);
    a.insert(a.end(), st.begin(), st.end());
    a.push_back(segk);
    a.insert(a.end(), {nph_rs, php, nwr, rs_off});
    return a;
}

uint32_t gather_poff(uint32_t tpp, uint32_t hdr2d) {
    if (hdr2d == 0) {
        return tpp <= 2 ? 64 : 128;
    }
    return (hdr2d + 4 * (2 * tpp + 1) + 63) / 64 * 64;
}

uint32_t gather_pace(bool mc_line, bool f2d, uint32_t ch) {
    if (!mc_line) {
        return 0;
    }
    uint32_t pace = f2d ? std::max<uint32_t>(GAG_PACE, 2 * ch) : 0;
    if (const auto h = debug::get("CCL_PACE")) {
        pace = uint32_t(std::stoul(*h));
    }
    TT_FATAL(pace == 0 || pace >= 2 * ch, "automatmul CCL: CCL_PACE {} must be 0 or at least two increment strides ({})",
             pace, 2 * ch);
    return pace;
}

std::vector<Core> default_cores(uint32_t L, uint32_t y, uint32_t x0) {
    std::vector<Core> out;
    for (uint32_t i = 0; i < 2 * L; ++i) {
        out.emplace_back(x0 + 3 * i, y - i);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ plans
namespace {
std::pair<uint32_t, uint32_t> used_of(const std::vector<cost2d::Chunk>& chunks) {
    uint32_t gx = 0, gy = 0;
    for (const auto& c : chunks) {
        gx = std::max(gx, c.cfg.grid_x);
        gy = std::max(gy, c.cfg.grid_y);
    }
    return {gx, gy};
}

// M chunks only, contiguous, full N each (FusedRS1 / FusedRSD)
void check_m_chunks(const std::vector<cost2d::Chunk>& chunks, uint32_t Nbt, uint32_t S, const char* who) {
    uint32_t at = 0;
    for (const auto& c : chunks) {
        if (c.mt0 != at || c.nt0 != 0 || c.Nt != Nbt) {
            throw std::invalid_argument(std::string(who) + " needs M chunks over the full N");
        }
        at += c.Mt;
    }
    if (at != S / 32 || chunks.size() > 4) {
        throw std::invalid_argument(std::string(who) + ": the plan's chunks do not cover Mt in <= 4 programs");
    }
}
}  // namespace

AgPlan plan_fused_ag(
    const WeightLayout& w, const cost::CostEpi& epi, uint32_t kbw, uint32_t S, const RingGeo& ring,
    const cost::Geometry& geo, bool out_l1, uint32_t ilv, const AgPrice* priced) {
    // GCL3 (DESIGN.md 2.55): the plan price_ag prices the fused path with (the matmul-cheapest 2D plan or the one-chunk
    // plan, the cheaper fused price); its split part is not needed here
    const auto pr = priced != nullptr ? *priced : price_ag(
        w, epi, w.Kt / ring.n, kbw, ilv, S, [](uint32_t) -> cost::PlanC { throw std::runtime_error("fused plan only"); },
        &ring, &geo, out_l1);
    const auto& p = pr.plan;
    if (!p) {
        throw std::invalid_argument("automatmul all_gather_matmul: no 2D plan on (11, 9) with ibw | kbw");
    }
    AgPlan out;
    out.t_amm = p->t;
    out.chunks = p->chunks;
    // X9 (X8-3): the gather workers placed by choose_workers with the gather's loops (distinct rows + NoC0 senders
    // where the plan leaves a free column)
    // GCL3: the loops at the plan's packet size and x's tile bytes (the price's placement)
    // GCL14 (DESIGN.md 2.109): the mixed sender NoCs as price_ag offers them (store-and-forward, full interleave)
    LoopCosts lcw = fused_ag_loops(pr.tpp, hw::dt_tile_bytes(epi.idt, 32), &ring);  // (GCL6: price_ag's)
    lcw.xnoc = lcw.xnoc && !pr.mc && ilv == 2;
    const auto pl = choose_workers(ring, geo, used_of(p->chunks), ring.L, lcw);
    out.cores = pl.cores;
    out.noc = pl.noc;
    out.fsplit = pl.fsplit;
    out.t_pkt = pl.t_pair;
    out.place_table = pl.table;
    const uint32_t Mt = S / 32;
    std::vector<uint32_t> ends;
    uint32_t at = 0;
    bool ok = true;
    for (const auto& c : p->chunks) {
        if (c.mt0 != at) {
            ok = false;
            break;
        }
        at = c.mt0 + c.Mt;
        ends.push_back(at);
    }
    out.row_chunks = (ok && !ends.empty() && at == Mt && ends.size() <= 4) ? ends : std::vector<uint32_t>{Mt};
    out.tpp = pr.tpp;  // GCL3: the gather's packet size for these row chunks (price_ag's)
    out.mc = pr.mc;    // GCL7: the gather kind price_ag picked
    out.segk = pr.segk;  // GCL12 (DESIGN.md 2.100): the forwarding granularity price_ag picked
    out.kbw = pr.kbw ? pr.kbw : kbw;  // GCL13 (DESIGN.md 2.109): the gather K block width price_ag priced
    return out;
}

RsPlan plan_fused_rs(const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring) {
    if (gen(ring)) {  // the 4-program set (FusedRS1's fallback) is X2's 4-die schedule
        throw std::invalid_argument("automatmul matmul_reduce_scatter: the fused paths run on QB2's 4-die ring (GCL: split here)");
    }
    Plan2DArgs a;
    a.ibws = divisors(w.Kt);
    a.ocb = 4096;
    a.min_blocks = 3;
    a.rem = false;
    a.Nt = Nb / 32;
    const auto p = plan_2d(w, ccl_epi(std::nullopt), S, a);
    if (!p) {
        throw std::invalid_argument("automatmul FusedRS: no 2D plan on (11, 9) with >= 3 K blocks");
    }
    RsPlan out;
    out.t_step = p->t;
    out.chunks = p->chunks;
    out.cores = {free_cores(used_of(p->chunks), {ring.fx, ring.fy}, 2 * ring.L)};
    return out;
}

RsPlan plan_fused_rs1(const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring, const cost::Geometry& geo) {
    if ((Nb / 32 / 2) % 2) {
        throw std::invalid_argument("automatmul FusedRS1: the RS workers move tile pairs: Nb / 32 / 2 must be even");
    }
    if (gen(ring) && !rs_gen_ok(ring)) {
        throw std::invalid_argument("automatmul matmul_reduce_scatter: the fused paths run on QB2's 4-die ring (GCL: split here)");
    }
    const uint32_t Nbt = Nb / 32;
    Plan2DArgs a;
    a.grid = mm_grid(&ring);
    a.ibws = divisors(w.Kt);
    a.ocb = 4096;
    a.min_blocks = RS1_MIN_BLOCKS;
    a.rem = false;
    a.Nt = Nbt;
    const auto p = plan_2d(w, ccl_epi(std::nullopt), S, a);
    if (!p) {
        throw std::invalid_argument("automatmul FusedRS1: no 2D plan on (11, 9) with >= 4 K blocks");
    }
    check_m_chunks(p->chunks, Nbt, S, "FusedRS1");
    RsPlan out;
    out.t_step = p->t;
    out.chunks = p->chunks;
    for (const auto& c : p->chunks) {
        // X8: placement and sender NoC per chunk priced with FusedRS1's own loops (distinct rows + NoC0 senders where
        // the plan leaves a free column)
        const auto pl = choose_workers(ring, geo, {c.cfg.grid_x, c.cfg.grid_y}, ring.L, LoopCosts::rs1());
        out.cores.push_back(pl.cores);
        out.noc.push_back(pl.noc);
        out.t_pkt.push_back(pl.t_pair);
        out.place_table.push_back(pl.table);
    }
    return out;
}

RsPlan plan_fused_rsd(const WeightLayout& w, uint32_t Nb, uint32_t S, const RingGeo& ring, const cost::Geometry& geo) {
    if (gen(ring) && !rs_gen_ok(ring)) {
        throw std::invalid_argument("automatmul matmul_reduce_scatter: the fused paths run on QB2's 4-die ring (GCL: split here)");
    }
    const uint32_t Nbt = Nb / 32;
    if (2 * ring.L != 4) {
        throw std::invalid_argument("automatmul FusedRSD signals 4 workers (2 links each way)");
    }
    if (Nbt % 8) {
        throw std::invalid_argument("automatmul FusedRSD: bank pairs need Nb / 32 % 8 == 0");
    }
    Plan2DArgs a;
    a.grid = mm_grid(&ring);
    a.ibws = divisors(w.Kt);
    a.Nt = Nbt;
    a.m_mult = rsd_mult(Nbt);
    const auto p = plan_2d(w, ccl_epi(std::nullopt), S, a);
    if (!p) {
        throw std::invalid_argument("automatmul FusedRSD: no 2D plan on (11, 9) with chunk rows a multiple of the bank pairs");
    }
    for (const auto& c : p->chunks) {
        if ((uint64_t(c.Mt) * Nbt) % 16) {
            throw std::invalid_argument("automatmul FusedRSD: bank pairs need Mt Nb / 32 % 16 == 0 per chunk");
        }
    }
    check_m_chunks(p->chunks, Nbt, S, "FusedRSD");
    RsPlan out;
    out.t_step = p->t;
    out.chunks = p->chunks;
    for (const auto& c : p->chunks) {
        // HANG2 (DESIGN.md 2.108): the free row with NoC0 senders allowed again (X8 excluded it for the X8-4 / X9-4 stall:
        // the pre-KRN response-VC lock, gone with posted writes + fence and NoC1 reads <= 1 KiB)
        const auto pl = choose_workers(ring, geo, {c.cfg.grid_x, c.cfg.grid_y}, ring.L, LoopCosts{});
        out.cores.push_back(pl.cores);
        out.noc.push_back(pl.noc);
        out.t_pkt.push_back(pl.t_pair);
        out.place_table.push_back(pl.table);
    }
    // X9 (X4-1 (b)): the placement whose whole call price_rsd prices cheapest
    const auto want = price_rsd(w, Nb, S, &ring, geo).picks;
    for (size_t i = 0; i < out.cores.size() && i < want.size(); ++i) {
        for (const auto& e : out.place_table[i]) {
            if (want[i].first && e.place == *want[i].first && e.noc == want[i].second) {
                out.cores[i] = e.cores;
                out.noc[i] = e.noc;
                out.t_pkt[i] = e.t_pair;
                break;
            }
        }
    }
    // finisher cores (XRD_FIN default on): the free cores the workers do not use
    const bool use_fin = debug::get_or("XRD_FIN", "1") == "1";
    for (size_t i = 0; i < p->chunks.size(); ++i) {
        const auto& c = p->chunks[i];
        const uint32_t gx = c.cfg.grid_x, gy = c.cfg.grid_y;
        std::vector<Core> fr;
        for (const auto& q : free_cores({gx, gy}, {ring.fx, ring.fy}, ring.fx * ring.fy - gx * gy)) {
            if (std::find(out.cores[i].begin(), out.cores[i].end(), q) == out.cores[i].end()) {
                fr.push_back(q);
            }
        }
        if (use_fin && fr.size() >= 2 * ring.L) {
            fr.resize(2 * ring.L);
            out.fins.emplace_back(fr);
        } else {
            out.fins.emplace_back(std::nullopt);
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ FusedAG
uint32_t gather_pk(const AgPlan& plan, const RingGeo& g, const AgIo& io, uint32_t Ktl, uint32_t kbw) {
    if (!(io.g_internal && io.nat && plan.mc && g.f2d && !g.ring && plan.tpp == 4) ||
        debug::get_or("CCL_PK4", "1") == "0") {
        return 0;
    }
    if (gather_row4(plan.tpp, kbw) && Ktl % 4 == 0) {
        return 4;  // GCL11 (DESIGN.md 2.100): one write per packet
    }
    return (kbw % 2 == 0 && Ktl % 2 == 0) ? 2 : 0;  // GCL12 (DESIGN.md 2.100): two page-aligned pairs per packet
}

std::vector<CclLaunch> build_fused_ag(
    const WeightLayout& w, const Epilogue& epi, uint32_t Ktl, uint32_t kbw, uint32_t ilv, uint32_t S,
    const AgPlan& plan, const CclEnv& env, const AgIo& io) {
    const uint32_t L = env.ring.L;
    std::vector<CclLaunch> out;
    TT_FATAL(!io.nat || ilv == 2, "automatmul CCL: the natural G layout runs the full interleave");
    // GCL2 (DESIGN.md 2.52): a natural-K weight (read in place): the in0 sender maps this die's ring K order onto the
    // natural G (XAG_NAT, XAG_ORD), the in1 senders read the natural weight rows of each ring-order K block (AMM_KMAP)
    auto nat_defines = [&](KernelDescriptor& in0, Kernels& ks, uint32_t r) {
        const auto ord = ring_order(env.ring, r);
        add_defines(in0, {{"XAG_NAT", "1"}, {"XAG_ORD", join(std::vector<uint32_t>(ord.begin() + 1, ord.end()))}});
        if (std::none_of(in0.defines.begin(), in0.defines.end(), [](const auto& d) { return d.first == "XAG_NG"; })) {
            add_defines(in0, {{"XAG_NG", std::to_string(env.ring.n)}});
        }
        bool any = false;
        for (auto& k : ks) {
            if (base(k.kernel_source) == "mm2d_in1_sender_writer.cpp") {
                add_defines(k, {{"AMM_KMAP", "1"},
                                {"AMM_KMAP_ORD", join(ord)},
                                {"AMM_KMAP_KTL", std::to_string(Ktl)},
                                {"AMM_KMAP_KBW", std::to_string(kbw)}});
                any = true;
            }
        }
        TT_FATAL(any, "automatmul CCL: the fused program has no in1 sender for the natural weight's K map");
    };
    for (size_t i = 0; i < plan.chunks.size(); ++i) {
        const auto& c = plan.chunks[i];
        auto pp = program_2d(w, epi, env, io.g, io.w, io.out, c, std::nullopt, std::nullopt, {}, std::nullopt, 2,
                             io.bias, io.out_l1, io.out_sharded, &io);
        auto& prog = pp.p.program;
        auto ks = prog.kernels;
        auto& k0 = ks[0];  // the in0 sender (program_2d's first kernel)
        k0.kernel_source = env.kernel_dir + "/xfu_in0_sender.cpp";
        add_defines(k0, {{"XAG", "1"},
                         {"XAG_KTL", std::to_string(Ktl)},
                         {"XAG_L", std::to_string(i == 0 ? L : 0)},
                         {"XAG_SEM_BASE", std::to_string(GATE_BASE)},
                         {"XAG_ILV", std::to_string(ilv)},
                         {"XAG_KBW", std::to_string(kbw)}});
        const uint32_t pk = gather_pk(plan, env.ring, io, Ktl, kbw);
        if (pk == 4) {  // GCL11 (DESIGN.md 2.100): every chunk's in0 sender reads the packed G
            add_defines(k0, {{"XAG_PK4", "1"}});
        } else if (pk == 2) {  // GCL12 (DESIGN.md 2.100): G in 2-tile pages
            add_defines(k0, {{"XAG_PK2", "1"}});
        }
        // the in0 senders, one per M block: column 0 (core (0, y)), or row 0 of a transposed plan (core (y, 0); GCL6,
        // DESIGN.md 2.80). Each is a gate core of the gather (its gate semaphores; the workers' increments by NoC xy)
        const uint32_t nby = pp.p.nby;
        const bool tr = c.cfg.tr;
        auto snd = [&](uint32_t y) { return tr ? Core{y, 0} : Core{0, y}; };
        auto slots = pp.slots;
        for (uint32_t y = 0; y < nby; ++y) {
            const Core s0 = snd(y);
            rt_at(k0, s0.first, s0.second)[7] = io.x;
            slots.push_back(IoSlot{0, s0, 7, 0, 0});
        }
        const auto crs = tr ? rect(0, 0, nby - 1, 0) : rect(0, 0, 0, nby - 1);
        auto sems_ = prog.semaphores;
        for (uint32_t g = 0; g < 4 * L; ++g) {
            sems_.push_back(sem(GATE_BASE + g, crs));
        }
        CclLaunch ln;
        if (i == 0) {
            std::vector<std::pair<uint32_t, uint32_t>> vxy;
            for (uint32_t y = 0; y < nby; ++y) {
                vxy.push_back(env.xy(snd(y)));
            }
            Spec spec(S / 32, Ktl, L, 8, 12, 2, plan.cores, vxy, std::nullopt, WORKER_SEM_BASE, kbw, ilv,
                      plan.row_chunks);
            // GCL7 (DESIGN.md 2.83): the multicast gather where price_ag picked it (natural G: XAG_NAT + XAG_MC); GCL13
            // (DESIGN.md 2.109): set before set_group (the 4-die ring's multicast gather runs the general kernels)
            spec.mc = plan.mc;
            spec.set_group(env.ring);
            spec.nat = io.nat;  // GCL2: natural G (GCL7: either gather)
            spec.pk = pk;  // GCL11 (DESIGN.md 2.100), GCL12 (DESIGN.md 2.100)
            spec.set_tb(io.tb, plan.tpp);  // GCL2: the activation's pages; GCL3: the plan's (priced) packet size
            // GCL12 (DESIGN.md 2.100): the forwarding granularity price_ag chose (a 2D torus ring), unless forced by
            // the debug hook CCL_SEGK (set_tb)
            if (plan.segk >= 0 && spec.ilv == 2 && !debug::get("CCL_SEGK")) {
                spec.segk = uint32_t(plan.segk);
            }
            // GCL11 (DESIGN.md 2.90): on a 2D fabric's line the multicast gather increments every GAG_CH_2D packets
            // (each increment is a flushed atomic forwarded by every router of the range; a 4-tile packet's is its own
            // packet at the 2D forwarding floor); debug hook CCL_CH overrides
            if (spec.mc && env.ring.f2d && !env.ring.ring && !debug::get("CCL_CH")) {
                spec.ch = GAG_CH_2D;
            }
            spec.swap = plan.noc == 0;  // X9: sender on NoC0 = xag_wr on NCRISC, xag_rd on BRISC
            // GCL13 debug hooks CCL_RDLY / CCL_SDLY = n (A / B only, not priced): the slack probes, n RISC cycles added
            // per packet to the reader / the sender (xag_rd.cpp runtime arg 3, xag_wr.cpp runtime arg 3)
            if (const auto h = debug::get("CCL_RDLY")) {
                spec.rd_delay = uint32_t(std::stoul(*h));
            }
            if (const auto h = debug::get("CCL_SDLY")) {
                spec.delay = uint32_t(std::stoul(*h));
            }
            // GCL13 debug hooks (A / B probes on the 4-die ring's store-and-forward gather, not priced): CCL_XNOC=d the
            // workers of direction d send on NoC0 (reader NoC1), the other direction's on NoC1 (reader NoC0); CCL_FSPLIT=n
            // the forward chain forwards n / 256 of the far slice (xag_common.h XAG_FSPLIT)
            if (!spec.gen && !spec.mc && !(spec.mode & (4 | 4096))) {
                // GCL14 (DESIGN.md 2.109): the priced mixed placement (choose_workers noc 2 + d): direction d's workers
                // send on NoC0, the other direction's on NoC1; the forward chain forwards fsplit / 256 of the far slice
                if (place_mixed(plan.noc)) {
                    spec.xnoc = plan.noc - 2;
                    spec.fsplit = plan.fsplit;
                }
                if (const auto h = debug::get("CCL_XNOC")) {
                    spec.xnoc = std::stoi(*h) ? 1 : 0;
                }
                if (const auto h = debug::get("CCL_FSPLIT")) {
                    spec.fsplit = std::clamp<uint32_t>(uint32_t(std::stoul(*h)), 1, 255);
                }
            }
            const Other o{ks, prog.cbs, sems_};
            const RingGeo& g = env.ring;
            const uint32_t segk = spec.segk;
            ln.dies = die_programs(spec, env, io.x, io.g, [&](uint32_t r) {
                if (!spec.gen) {
                    if (!io.nat) {
                        return o;
                    }
                    Other od = o;
                    nat_defines(od.ks[0], od.ks, r);
                    return od;
                }
                // GCL: the in0 senders' gate table of rank r (xfu_in0_sender.cpp XAG_GEN)
                Other od = o;
                std::vector<uint32_t> bt;
                for (const auto& b : block_table(g, r)) {
                    bt.push_back((b.dirs << 8) | b.seg);
                }
                add_defines(od.ks[0], {{"XAG_GEN", "1"},
                                       {"XAG_NG", std::to_string(g.n)},
                                       {"XAG_BT", join(bt)},
                                       {"XAG_NSR0", std::to_string(worker_seg(g, r, 0).nsr)},
                                       {"XAG_NSR1", std::to_string(worker_seg(g, r, 1).nsr)},
                                       {"XAG_SEGK1", std::to_string(segk)}});
                if (spec.mc && !io.nat) {  // G in absolute slice order: this die's K order as slice ranks
                    const auto ord = ring_order(g, r);
                    add_defines(od.ks[0], {{"XAG_MC", "1"},
                                           {"XAG_ORD", join(std::vector<uint32_t>(ord.begin() + 1, ord.end()))}});
                }
                if (io.nat) {
                    nat_defines(od.ks[0], od.ks, r);
                }
                return od;
            });
            const auto ws = worker_slots(ks.size(), spec, 0, std::nullopt);
            slots.insert(slots.end(), ws.begin(), ws.end());
        } else {
            ProgramDescriptor pd;
            pd.kernels = ks;
            pd.semaphores = sems_;
            pd.cbs = prog.cbs;
            ln.dies.assign(env.ring.n, pd);
            if (io.nat) {  // GCL2: later chunks read the natural G and the natural weight too
                for (uint32_t r = 0; r < env.ring.n; ++r) {
                    nat_defines(ln.dies[r].kernels[0], ln.dies[r].kernels, r);
                }
            } else if (plan.mc) {  // GCL: later chunks read the multicast gather's absolute G too
                for (uint32_t r = 0; r < env.ring.n; ++r) {
                    const auto ord = ring_order(env.ring, r);
                    add_defines(ln.dies[r].kernels[0],
                                {{"XAG_MC", "1"},
                                 {"XAG_NG", std::to_string(env.ring.n)},
                                 {"XAG_ORD", join(std::vector<uint32_t>(ord.begin() + 1, ord.end()))}});
                }
            }
        }
        ln.slots = slots;
        ln.weights = {{1, uint32_t(w_extent(w))}};
        out.push_back(std::move(ln));
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ FusedRS
std::vector<CclLaunch> build_fused_rs(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RsPlan& plan, const CclEnv& env, const RsIo& io) {
    const uint32_t Nbt = Nb / 32, L = env.ring.L;
    Epilogue epi;
    epi.act = hw::act_variant(std::nullopt, Dt::BF16);
    epi.odt = Dt::BF16;
    struct Part {
        Kernels ks;
        CBs cbs;
        Sems sems;
        std::vector<Core> mm;
        std::vector<IoSlot> slots;
    };
    auto step = [&](uint32_t k, const cost2d::Chunk& c, uint32_t dst, uint32_t gate_n, std::optional<uint32_t> o_io,
                    uint32_t r) {
        const uint32_t pcm = c.cfg.pcm, pcn = c.cfg.pcn, Mt = c.Mt, Nt = c.Nt;
        const uint32_t budget = c.cfg.budget - (k > 1 ? pcm * pcn * 2048 : 0);
        mm2d::Mm2dExtra ex;
        ex.out_nt0 = c.nt0;
        ex.out_Nt_full = Nbt;
        ex.w_runs = step_runs(r, k, Nbt, c.nt0, Nt);
        auto pp = program_2d(w, epi, env, io.x, io.w, dst, c, budget, 0, ex, 0, o_io);
        Part part;
        part.ks = pp.p.program.kernels;
        const uint32_t nbx = pp.p.nbx, nby = pp.p.nby;
        for (uint32_t y = 0; y < nby; ++y) {
            for (uint32_t x = 0; x < nbx; ++x) {
                part.mm.emplace_back(x, y);
            }
        }
        part.slots = pp.slots;
        part.cbs = pp.p.program.cbs;
        part.sems = pp.p.program.semaphores;
        if (k == 1) {
            return part;
        }
        const KernelDescriptor::Defines xrs{{"XRS", "1"},
                                            {"XRS_SEM", std::to_string(RS_GATE)},
                                            {"XRS_GATE_N", std::to_string(gate_n)},
                                            {"XRS_PCM", std::to_string(pcm)},
                                            {"XRS_PCN", std::to_string(pcn)},
                                            {"XRS_SH", std::to_string(c.cfg.sh)},
                                            {"XRS_SW", std::to_string(c.cfg.sw)},
                                            {"XRS_RNT", std::to_string(Nbt)},
                                            {"XRS_CB", std::to_string(RS_CB)}};
        auto blk = [&](uint32_t x_, uint32_t y_) {
            return std::vector<uint32_t>{io.R, c.mt0 + y_ * pcm, c.nt0 + x_ * pcn,
                                         uint32_t(std::min<int64_t>(pcm, int64_t(Mt) - int64_t(y_) * pcm)),
                                         uint32_t(std::min<int64_t>(pcn, int64_t(Nt) - int64_t(x_) * pcn))};
        };
        for (auto& kd_ : part.ks) {
            const auto src = base(kd_.kernel_source);
            if (src == "mm2d_in0_sender.cpp") {
                kd_.kernel_source = env.kernel_dir + "/xfu_in0_sender.cpp";
                add_defines(kd_, xrs);
                for (const auto& [x_, y_] : cores_of(kd_)) {
                    auto& a = rt_at(kd_, x_, y_);
                    std::vector<uint32_t> v(a.begin(), a.begin() + std::min<size_t>(8, a.size()));
                    v.resize(8, 0);
                    const auto b = blk(x_, y_);
                    v.insert(v.end(), b.begin(), b.end());
                    a = v;
                }
            } else if (src == "tt_mm2d_in0_receiver.cpp") {
                kd_.kernel_source = env.kernel_dir + "/xrs_in0_receiver.cpp";
                add_defines(kd_, xrs);
                for (const auto& [x_, y_] : cores_of(kd_)) {
                    auto& a = rt_at(kd_, x_, y_);
                    std::vector<uint32_t> v(a.begin(), a.begin() + std::min<size_t>(2, a.size()));
                    const auto b = blk(x_, y_);
                    v.insert(v.end(), b.begin(), b.end());
                    a = v;
                }
            } else if (src == "mm2d_compute.cpp") {
                add_defines(kd_, {{"AMM_RESID", "1"}});
                kd_.named_compile_time_args.emplace_back("cb_resid", RS_CB);
            }
        }
        const auto allc = rect(0, 0, nbx - 1, nby - 1);
        part.cbs.push_back(cb_bf16(pcm * pcn * 2048, allc, RS_CB, 2048));
        part.sems.push_back(sem(RS_GATE, allc));
        return part;
    };
    std::vector<CclLaunch> out;
    for (uint32_t k = 1; k <= 4; ++k) {
        const uint32_t dst = k == 4 ? io.out : io.P[(k - 1) % 2];
        for (size_t i = 0; i < plan.chunks.size(); ++i) {
            const auto& c = plan.chunks[i];
            std::vector<Part> parts;
            for (uint32_t r = 0; r < N; ++r) {
                parts.push_back(step(k, c, dst, i == 0 ? 2 * L : 0, k == 4 ? std::optional<uint32_t>(2) : std::nullopt, r));
            }
            CclLaunch ln;
            ln.slots = parts[0].slots;
            if (k > 1 && i == 0) {
                std::vector<std::pair<uint32_t, uint32_t>> vxy;
                for (const auto& q : parts[0].mm) {
                    vxy.push_back(env.xy(q));
                }
                const uint32_t src = io.P[(k - 2) % 2];
                Spec spec(S / 32, Nbt / 2, L, 8, 12, 2 | 4096, plan.cores[0], vxy,
                          std::array<uint32_t, 3>{RS_GATE, RS_GATE, RS_GATE}, WORKER_SEM_BASE);
                const uint32_t hw_ = Nbt / 2, nbt = Nbt;
                spec.strides = [hw_, nbt](uint32_t d) { return std::array<uint32_t, 4>{nbt, d * hw_, nbt, d * hw_}; };
                ln.dies = die_programs(spec, env, src, io.R, [&](uint32_t r) {
                    return Other{parts[r].ks, parts[r].cbs, parts[r].sems};
                });
            } else {
                for (uint32_t r = 0; r < N; ++r) {
                    ProgramDescriptor pd;
                    pd.kernels = parts[r].ks;
                    pd.semaphores = parts[r].sems;
                    pd.cbs = parts[r].cbs;
                    ln.dies.push_back(std::move(pd));
                }
            }
            ln.weights = {{1, uint32_t(w_extent(w))}};
            out.push_back(std::move(ln));
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ FusedRS1 / FusedRSD
namespace {
struct Die2D {
    Kernels ks;
    ProgramDescriptor prog;
    std::vector<IoSlot> slots;
    uint32_t nbx = 0, nby = 0;
    std::vector<std::map<uint32_t, std::vector<uint32_t>>> segs;  // per phase: in1 sender column -> segment list
};

// die r's matmul part of chunk c: the 4 phase programs' in1 segments, the first phase's program
Die2D die_2d(
    const WeightLayout& w, const CclEnv& env, uint32_t r, const RsIo& io, uint32_t Nbt, const cost2d::Chunk& c,
    std::optional<uint32_t> budget, bool rsd) {
    Epilogue epi;
    epi.act = hw::act_variant(std::nullopt, Dt::BF16);
    epi.odt = Dt::BF16;
    Die2D out;
    const uint32_t n = env.ring.n;  // GCL: one phase per die of the ring
    for (uint32_t k = 1; k <= n; ++k) {
        mm2d::Mm2dExtra ex;
        ex.out_nt0 = 0;
        ex.out_Nt_full = Nbt;
        ex.w_runs = rsd ? rsd_runs(r, k, Nbt, n) : step_runs(r, k, Nbt, 0, std::nullopt, n);
        auto pp = program_2d(w, epi, env, io.x, io.w, io.P[0], c, budget, 0, ex, 0, std::nullopt);
        std::map<uint32_t, std::vector<uint32_t>> row;
        for (auto& kd_ : pp.p.program.kernels) {
            if (base(kd_.kernel_source) == "mm2d_in1_sender_writer.cpp") {
                for (const auto& [x_, y_] : cores_of(kd_)) {
                    const auto& a = rt_at(kd_, x_, y_);
                    const uint32_t n = a[21];
                    row[x_] = std::vector<uint32_t>(a.begin() + 21, a.begin() + 22 + 4 * n);
                }
                break;
            }
        }
        out.segs.push_back(row);
        if (k == 1) {
            out.prog = pp.p.program;
            out.ks = pp.p.program.kernels;
            out.slots = pp.slots;
            out.nbx = pp.p.nbx;
            out.nby = pp.p.nby;
        }
    }
    return out;
}

uint32_t max_seg(const std::vector<Die2D>& dies) {
    uint32_t m = 0;
    for (const auto& d : dies) {
        for (const auto& row : d.segs) {
            for (const auto& [x, sg] : row) {
                m = std::max<uint32_t>(m, sg.size() / 4);
            }
        }
    }
    return m;
}

// the stash decision (XRS_STASH) and its defines: the activation held in L1 across the phases
std::optional<uint32_t> stash_bytes(const Die2D& d0, const cost2d::Chunk& c, const WeightLayout& w, uint32_t extra) {
    const uint32_t nbx0 = d0.nbx;
    const uint32_t nblk = w.Kt / c.cfg.ibw;
    const uint64_t stash = uint64_t(cdiv(nblk, nbx0)) * c.cfg.pcm * c.cfg.ibw * 2048;
    uint64_t cb_use = extra;
    for (const auto& cb : d0.prog.cbs) {
        cb_use += cb.total_size;
    }
    if (cb_use + stash <= ccl_cb_budget()) {
        return uint32_t(stash);
    }
    return std::nullopt;
}

std::vector<uint32_t> seg_table(const Die2D& d, uint32_t x, uint32_t maxseg) {
    std::vector<uint32_t> tbl;
    for (uint32_t ph = 0; ph < d.segs.size(); ++ph) {
        const auto& sg = d.segs[ph].at(x);
        tbl.insert(tbl.end(), sg.begin(), sg.end());
        tbl.resize(tbl.size() + (1 + 4 * maxseg - sg.size()), 0);
    }
    return tbl;
}

void set_in1_maxseg(KernelDescriptor& k, uint32_t maxseg, const KernelDescriptor::Defines& more, uint32_t nph) {
    KernelDescriptor::Defines d;
    for (const auto& e : k.defines) {
        if (e.first != "IN1_MAXSEG") {
            d.push_back(e);
        }
    }
    d.emplace_back("IN1_MAXSEG", std::to_string(maxseg));
    d.emplace_back("XRS_NPH", std::to_string(nph));
    d.insert(d.end(), more.begin(), more.end());
    k.defines = d;
}
}  // namespace

std::vector<CclLaunch> build_fused_rs1(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RsPlan& plan, const CclEnv& env, const RsIo& io,
    std::vector<bool>* stash_out) {
    (void)S;
    const uint32_t Nbt = Nb / 32, L = env.ring.L;
    const uint32_t n = env.ring.n;  // GCL: phases / stages = the ring's dies (QB2: 4)
    const std::string nph = std::to_string(n);
    std::vector<CclLaunch> out;
    for (size_t ci = 0; ci < plan.chunks.size(); ++ci) {
        const auto& c = plan.chunks[ci];
        const auto& cores = plan.cores[ci];
        const uint32_t pcm = c.cfg.pcm, pcn = c.cfg.pcn, Mt = c.Mt, Nt = c.Nt, mt0 = c.mt0;
        std::vector<std::pair<uint32_t, uint32_t>> wxy;
        for (const auto& q : cores) {
            wxy.push_back(env.xy(q));
        }
        std::vector<Die2D> dies;
        for (uint32_t r = 0; r < n; ++r) {
            dies.push_back(die_2d(w, env, r, io, Nbt, c, c.cfg.budget - pcm * pcn * 2048, false));
        }
        const uint32_t maxseg = max_seg(dies);
        const uint32_t php = Mt * Nbt;
        KernelDescriptor::Defines xrs{{"XRS", "1"},
                                      {"XRS_SEM", std::to_string(RS_GATE)},
                                      {"XRS_GATE_N", std::to_string(2 * L)},
                                      {"XRS_GATE_PW", "1"},
                                      {"XRS_PCM", std::to_string(pcm)},
                                      {"XRS_PCN", std::to_string(pcn)},
                                      {"XRS_SH", std::to_string(c.cfg.sh)},
                                      {"XRS_SW", std::to_string(c.cfg.sw)},
                                      {"XRS_RNT", std::to_string(Nbt)},
                                      {"XRS_CB", std::to_string(RS_CB)},
                                      {"XRS_NPH", nph},
                                      {"XRS_PH0", "1"},
                                      {"XRS_RPH", std::to_string(php)}};
        const KernelDescriptor::Defines sig{
            {"XRS_SIG", "1"}, {"XRS_WSEM", std::to_string(WORKER_SEM_BASE + 2)}, {"XRS_WXY", join_xy(wxy)}};
        const uint32_t ra = io.R, oa = io.out;
        const auto stash = stash_bytes(dies[0], c, w, pcm * pcn * 2048);
        if (stash_out) {
            stash_out->push_back(stash.has_value());
        }
        if (stash) {
            std::vector<uint32_t> xs;
            for (uint32_t x_ = 0; x_ < dies[0].nbx; ++x_) {
                xs.push_back(env.xy({x_, 0}).first);
            }
            xrs.insert(xrs.end(), {{"XRS_STASH", "1"},
                                   {"XRS_NBX", std::to_string(dies[0].nbx)},
                                   {"XRS_XS", join(xs)},
                                   {"XRS_STCB", std::to_string(STASH_CB)}});
        }
        struct Part {
            Other o;
            std::vector<IoSlot> slots;
            uint32_t nbx, nby;
        };
        std::vector<Part> parts;
        for (uint32_t r = 0; r < n; ++r) {
            auto& d = dies[r];
            auto slots = d.slots;
            auto blk = [&](uint32_t x_, uint32_t y_) {
                return std::vector<uint32_t>{ra, mt0 + y_ * pcm, x_ * pcn,
                                             uint32_t(std::min<int64_t>(pcm, int64_t(Mt) - int64_t(y_) * pcm)),
                                             uint32_t(std::min<int64_t>(pcn, int64_t(Nt) - int64_t(x_) * pcn))};
            };
            auto ks = d.ks;
            for (uint32_t ki = 0; ki < ks.size(); ++ki) {
                auto& kd_ = ks[ki];
                const auto src = base(kd_.kernel_source);
                if (src == "mm2d_in0_sender.cpp") {
                    kd_.kernel_source = env.kernel_dir + "/xfu_in0_sender.cpp";
                    add_defines(kd_, xrs);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        std::vector<uint32_t> v(a.begin(), a.begin() + std::min<size_t>(8, a.size()));
                        v.resize(8, 0);
                        const auto b = blk(x_, y_);
                        v.insert(v.end(), b.begin(), b.end());
                        v.push_back(env.xy({x_, y_}).second);
                        a = v;
                    }
                } else if (src == "tt_mm2d_in0_receiver.cpp") {
                    kd_.kernel_source = env.kernel_dir + "/xrs_in0_receiver.cpp";
                    add_defines(kd_, xrs);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        std::vector<uint32_t> v(a.begin(), a.begin() + std::min<size_t>(2, a.size()));
                        const auto b = blk(x_, y_);
                        v.insert(v.end(), b.begin(), b.end());
                        v.push_back(x_);
                        a = v;
                    }
                } else if (src == "mm2d_compute.cpp") {
                    add_defines(kd_, {{"AMM_RESID", "1"}, {"XRS_NPH", nph}, {"XRS_PH0", "1"}});
                    kd_.named_compile_time_args.emplace_back("cb_resid", RS_CB);
                } else if (src == "mm2d_in1_sender_writer.cpp") {
                    kd_.compile_time_args[15] = n;  // batch = phases
                    set_in1_maxseg(kd_, maxseg, sig, n);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        std::vector<uint32_t> v(a.begin(), a.begin() + 21);
                        const auto tbl = seg_table(d, x_, maxseg);
                        v.insert(v.end(), tbl.begin(), tbl.end());
                        slots.push_back(IoSlot{ki, {x_, y_}, uint32_t(v.size()), 2, 0});
                        v.push_back(oa);
                        a = v;
                    }
                } else if (src == "tt_mm2d_in1_receiver_writer.cpp" || src == "mm2d_in1_receiver_writer.cpp") {
                    kd_.kernel_source = env.kernel_dir + "/xrs_in1_receiver_writer.cpp";
                    kd_.compile_time_args[6] = n;
                    add_defines(kd_, {{"XRS_NPH", nph}});
                    add_defines(kd_, sig);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        slots.push_back(IoSlot{ki, {x_, y_}, uint32_t(a.size()), 2, 0});
                        a.push_back(oa);
                    }
                }
            }
            const auto allc = rect(0, 0, d.nbx - 1, d.nby - 1);
            auto cbs = d.prog.cbs;
            cbs.push_back(cb_bf16(pcm * pcn * 2048, allc, RS_CB, 2048));
            if (stash) {
                cbs.push_back(cb_bf16(*stash, allc, STASH_CB, 2048));
            }
            auto sems_ = d.prog.semaphores;
            for (uint32_t g = 0; g < 2 * L; ++g) {
                sems_.push_back(sem(RS_GATE + g, allc));
            }
            parts.push_back(Part{Other{ks, cbs, sems_}, slots, d.nbx, d.nby});
        }
        const uint32_t nbx = parts[0].nbx, nby = parts[0].nby;
        std::vector<std::pair<uint32_t, uint32_t>> vxy;
        for (uint32_t y_ = 0; y_ < nby; ++y_) {
            for (uint32_t x_ = 0; x_ < nbx; ++x_) {
                vxy.push_back(env.xy({x_, y_}));
            }
        }
        Spec spec(Mt, Nbt / 2, L, 8, 12, 2 | 4096, cores, vxy, std::nullopt, WORKER_SEM_BASE);
        spec.swap = plan.noc[ci] == 0;  // X8: sender on NoC0 = xag_wr on NCRISC, xag_rd on BRISC
        const uint32_t hw_ = Nbt / 2, nbt = Nbt;
        spec.strides = [hw_, nbt](uint32_t d) { return std::array<uint32_t, 4>{nbt, d * hw_, nbt, d * hw_}; };
        spec.nph_rs = n - 1;
        spec.php = php;
        spec.nwr = nbx * nby;
        spec.rs_off = mt0 * Nbt;
        CclLaunch ln;
        ln.dies = die_programs(spec, env, io.P[0], io.R, [&](uint32_t r) { return parts[r].o; });
        ln.slots = parts[0].slots;
        ln.weights = {{1, uint32_t(w_extent(w))}};
        out.push_back(std::move(ln));
    }
    return out;
}

std::vector<CclLaunch> build_fused_rsd(
    const WeightLayout& w, uint32_t Nb, uint32_t S, const RsPlan& plan, const CclEnv& env, const RsIo& io,
    std::vector<bool>* stash_out) {
    (void)S;
    const uint32_t Nbt = Nb / 32, L = env.ring.L;
    const uint32_t n = env.ring.n;  // GCL: phases / stages = the ring's dies (QB2: 4)
    const std::string nph = std::to_string(n);
    std::vector<CclLaunch> out;
    for (size_t ci = 0; ci < plan.chunks.size(); ++ci) {
        const auto& c = plan.chunks[ci];
        const auto& cores = plan.cores[ci];
        const auto& fins = plan.fins[ci];
        const uint32_t pcm = c.cfg.pcm, Mt = c.Mt, mt0 = c.mt0;
        std::vector<Core> allw = cores;
        if (fins) {
            allw.insert(allw.end(), fins->begin(), fins->end());
        }
        std::vector<std::pair<uint32_t, uint32_t>> wxy;
        for (const auto& q : allw) {
            wxy.push_back(env.xy(q));
        }
        std::vector<Die2D> dies;
        for (uint32_t r = 0; r < n; ++r) {
            dies.push_back(die_2d(w, env, r, io, Nbt, c, std::nullopt, true));
        }
        const uint32_t maxseg = max_seg(dies);
        const KernelDescriptor::Defines sig{{"XRS_SIG", "1"},
                                            {"XRS_WSEM", std::to_string(WORKER_SEM_BASE + 2)},
                                            {"XRS_ALLSTACK", "1"},
                                            {"XRS_WXY", join_xy(wxy)}};
        KernelDescriptor::Defines xrs{{"XRS_NPH", nph}};
        const auto stash = stash_bytes(dies[0], c, w, 0);
        if (stash_out) {
            stash_out->push_back(stash.has_value());
        }
        if (stash) {
            std::vector<uint32_t> xs;
            for (uint32_t x_ = 0; x_ < dies[0].nbx; ++x_) {
                xs.push_back(env.xy({x_, 0}).first);
            }
            xrs.insert(xrs.end(), {{"XRS_STASH", "1"},
                                   {"XRS_NBX", std::to_string(dies[0].nbx)},
                                   {"XRS_XS", join(xs)},
                                   {"XRS_STCB", std::to_string(STASH_CB)}});
        }
        const uint32_t pa = io.P[0];
        struct Part {
            Other o;
            std::vector<IoSlot> slots;
            uint32_t nbx, nby;
        };
        std::vector<Part> parts;
        for (uint32_t r = 0; r < n; ++r) {
            auto& d = dies[r];
            auto ks = d.ks;
            for (auto& kd_ : ks) {
                const auto src = base(kd_.kernel_source);
                if (src == "mm2d_in0_sender.cpp") {
                    kd_.kernel_source = env.kernel_dir + "/xfu_in0_sender.cpp";
                    add_defines(kd_, xrs);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        std::vector<uint32_t> v(a.begin(), a.begin() + std::min<size_t>(8, a.size()));
                        v.resize(8 + 5, 0);
                        v.push_back(env.xy({x_, y_}).second);
                        a = v;
                    }
                } else if (src == "tt_mm2d_in0_receiver.cpp") {
                    kd_.kernel_source = env.kernel_dir + "/xrs_in0_receiver.cpp";
                    add_defines(kd_, xrs);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        std::vector<uint32_t> v(a.begin(), a.begin() + std::min<size_t>(2, a.size()));
                        v.resize(v.size() + 5, 0);
                        v.push_back(x_);
                        a = v;
                    }
                } else if (src == "mm2d_compute.cpp") {
                    add_defines(kd_, {{"XRS_NPH", nph}});
                } else if (src == "mm2d_in1_sender_writer.cpp") {
                    kd_.compile_time_args[15] = n;
                    set_in1_maxseg(kd_, maxseg, sig, n);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        auto& a = rt_at(kd_, x_, y_);
                        std::vector<uint32_t> v(a.begin(), a.begin() + 21);
                        const auto tbl = seg_table(d, x_, maxseg);
                        v.insert(v.end(), tbl.begin(), tbl.end());
                        v.push_back(pa);
                        a = v;
                    }
                } else if (src == "tt_mm2d_in1_receiver_writer.cpp" || src == "mm2d_in1_receiver_writer.cpp") {
                    kd_.kernel_source = env.kernel_dir + "/xrs_in1_receiver_writer.cpp";
                    kd_.compile_time_args[6] = n;
                    add_defines(kd_, {{"XRS_NPH", nph}});
                    add_defines(kd_, sig);
                    for (const auto& [x_, y_] : cores_of(kd_)) {
                        rt_at(kd_, x_, y_).push_back(pa);
                    }
                }
            }
            auto cbs = d.prog.cbs;
            if (stash) {
                cbs.push_back(cb_bf16(*stash, rect(0, 0, d.nbx - 1, d.nby - 1), STASH_CB, 2048));
            }
            parts.push_back(Part{Other{ks, cbs, d.prog.semaphores}, d.slots, d.nbx, d.nby});
        }
        const uint32_t nbx = parts[0].nbx, nby = parts[0].nby;
        const uint32_t nwr = nbx * nby;
        // the workers (_workers): reader, adder, sender per (dir, link); with finishers their reader, adder, writer
        const auto crs = one_each(allw);
        const auto [cbp, cbr, cbo] = XRD_CBS;
        CBs wcbs{cb_bf16(XRD_NSP * 4096, crs, cbp, 2048), cb_bf16(XRD_NSP * 4096, crs, cbr, 2048),
                 cb_bf16(XRD_NSO * 4096, crs, cbo, 2048)};
        Sems wsems{sem(WORKER_SEM_BASE + 2, crs), sem(WORKER_SEM_BASE + 3, crs)};
        const auto [arr, rdy] = env.sems(cores);
        const uint32_t arr_f = 0;
        std::vector<std::pair<uint32_t, uint32_t>> vxy, fxy;
        for (const auto& q : cores) {
            vxy.push_back(env.xy(q));
        }
        if (fins) {
            for (const auto& q : *fins) {
                fxy.push_back(env.xy(q));
            }
        } else {
            fxy.assign(cores.size(), {0, 0});
        }
        ComputeConfigDescriptor cc;
        cc.fp32_dest_acc_en = false;  // every hop's sum is packed to bf16; a bf16 Dst holds 8 tiles
        const bool snd0 = plan.noc[ci] == 0;
        const uint32_t split = fins ? 1 : 0;
        auto ct = [&](uint32_t link, uint32_t d, bool fin) {
            std::vector<uint32_t> a{Mt,  Nbt / 2, L,   link,         d,      Nbt,    Mt * Nbt,          mt0 * Nbt,
                                    nwr, 8,       XRD_DEPTH, WORKER_SEM_BASE + 2, cbp, cbr, cbo, 2048, XRD_NSP, XRD_NSO, n};
            const std::array<uint32_t, 4> rng = fin ? std::array<uint32_t, 4>{n - 1, n, 1, 1}
                                                    : (split ? std::array<uint32_t, 4>{0, n - 1, 0, 1}
                                                             : std::array<uint32_t, 4>{0, n, 1, 1});
            a.insert(a.end(), rng.begin(), rng.end());
            a.push_back(split);
            return a;
        };
        auto one = [&](const Core& core, const std::vector<uint32_t>& args, std::optional<std::vector<uint32_t>> rt,
                       const std::string& kind) {
            KernelDescriptor k;
            const std::string src = kind == "rd" || kind == "frd" ? "xrd_rd.cpp"
                                    : kind == "add"               ? "xrd_add.cpp"
                                    : kind == "wr"                ? "xrd_wr.cpp"
                                                                  : "xrd_fin.cpp";
            k.kernel_source = env.kernel_dir + "/" + src;
            k.source_type = KernelDescriptor::SourceType::FILE_PATH;
            k.core_ranges = one_each({core});
            k.compile_time_args = args;
            if ((kind == "wr" || kind == "fin") && !ccl_acked()) {
                // KRN (DESIGN.md 2.41, the collectives fix): the output pairs posted, fenced at the kernel end
                k.defines.emplace_back("AMM_OUT_POSTED", "1");
            }
            if (kind == "rd" || kind == "frd") {
                // HANG2 (DESIGN.md 2.108, X9-4 A / B only): XRD_RDVC=v issues the readers' requests on static VC v
                // (2: the fabric routers' write class)
                if (const auto h = debug::get("XRD_RDVC")) {
                    k.defines.emplace_back("XRD_RD_VC", *h);
                }
            }
            if (rt) {
                k.runtime_args.emplace_back(CoreCoord{core.first, core.second}, *rt);
            }
            if (kind == "add") {
                k.config = cc;
            } else if (kind == "rd") {
                k.config = snd0 ? KernelDescriptor::ConfigDescriptor{WriterConfigDescriptor{}}
                                : KernelDescriptor::ConfigDescriptor{ReaderConfigDescriptor{}};
            } else if (kind == "wr") {
                k.config = snd0 ? KernelDescriptor::ConfigDescriptor{ReaderConfigDescriptor{}}
                                : KernelDescriptor::ConfigDescriptor{WriterConfigDescriptor{}};
            } else if (kind == "frd") {
                k.config = ReaderConfigDescriptor{};
            } else {
                k.config = WriterConfigDescriptor{};
            }
            return k;
        };
        const uint32_t P = io.P[0], R = io.R, oa = io.out;
        auto wk = [&](const std::vector<std::vector<uint32_t>>& conn) {
            std::vector<KernelDescriptor> ks;
            for (uint32_t d = 0; d < 2; ++d) {
                for (uint32_t l = 0; l < L; ++l) {
                    ks.push_back(one(cores[d * L + l], ct(l, d, false), std::vector<uint32_t>{P, R, arr}, "rd"));
                }
            }
            for (uint32_t d = 0; d < 2; ++d) {
                for (uint32_t l = 0; l < L; ++l) {
                    ks.push_back(one(cores[d * L + l], ct(l, d, false), std::nullopt, "add"));
                }
            }
            for (uint32_t d = 0; d < 2; ++d) {
                for (uint32_t l = 0; l < L; ++l) {
                    const uint32_t i = d * L + l;
                    const auto opp = vxy[(1 - d) * L + l];
                    std::vector<uint32_t> a{R, oa, arr, rdy, opp.first, opp.second, fxy[i].first, fxy[i].second, arr_f};
                    a.insert(a.end(), conn[i].begin(), conn[i].end());
                    ks.push_back(one(cores[i], ct(l, d, false), a, "wr"));
                }
            }
            if (fins) {
                const auto& fs = *fins;
                for (uint32_t d = 0; d < 2; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        const uint32_t i = d * L + l;
                        ks.push_back(one(fs[i], ct(l, d, true),
                                         std::vector<uint32_t>{P, R, arr, vxy[i].first, vxy[i].second}, "frd"));
                    }
                }
                for (uint32_t d = 0; d < 2; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        ks.push_back(one(fs[d * L + l], ct(l, d, true), std::nullopt, "add"));
                    }
                }
                for (uint32_t d = 0; d < 2; ++d) {
                    for (uint32_t l = 0; l < L; ++l) {
                        ks.push_back(one(fs[d * L + l], ct(l, d, true), std::vector<uint32_t>{0, oa}, "fin"));
                    }
                }
            }
            return ks;
        };
        CclLaunch ln;
        for (uint32_t r = 0; r < n; ++r) {
            const auto& o = parts[r].o;
            ProgramDescriptor seed;
            seed.kernels = o.ks;
            const auto k0 = wk(std::vector<std::vector<uint32_t>>(2 * L));
            seed.kernels.insert(seed.kernels.end(), k0.begin(), k0.end());
            seed.semaphores = o.sems;
            seed.semaphores.insert(seed.semaphores.end(), wsems.begin(), wsems.end());
            seed.cbs = o.cbs;
            seed.cbs.insert(seed.cbs.end(), wcbs.begin(), wcbs.end());
            std::vector<std::vector<uint32_t>> conn;
            for (uint32_t d = 0; d < 2; ++d) {
                const uint32_t od = *nbr(env.ring, r, d);  // a ring (the fused RS paths refuse a line)
                for (uint32_t link = 0; link < L; ++link) {
                    conn.push_back(env.fabric(r, od, env.link_index(r, od, link), seed, cores[d * L + link]));
                }
            }
            ProgramDescriptor pd;
            pd.kernels = o.ks;
            const auto k1 = wk(conn);
            pd.kernels.insert(pd.kernels.end(), k1.begin(), k1.end());
            pd.semaphores = seed.semaphores;
            pd.cbs = seed.cbs;
            ln.dies.push_back(std::move(pd));
        }
        ln.slots = parts[0].slots;
        const uint32_t nk = parts[0].o.ks.size();
        // the output address (arg 1): io 2, on the finishers' writers (and the senders')
        if (fins) {
            for (uint32_t i = 0; i < fins->size(); ++i) {
                ln.slots.push_back(IoSlot{nk + 6 * 2 * L - 2 * L + i, (*fins)[i], 1, 2, 0});
            }
        }
        for (uint32_t i = 0; i < cores.size(); ++i) {
            ln.slots.push_back(IoSlot{nk + 4 * L + i, cores[i], 1, 2, 0});
        }
        (void)pcm;
        ln.weights = {{1, uint32_t(w_extent(w))}};
        out.push_back(std::move(ln));
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ AllGather
CclLaunch build_all_gather(
    uint32_t S, uint32_t K, uint32_t kbw, uint32_t ilv, uint32_t L, const CclEnv& env, uint32_t x_addr,
    uint32_t g_addr, uint32_t tb, bool nat) {
    Spec s(S / 32, K / 32, L, 8, 12, 1, {}, {}, std::array<uint32_t, 3>{0, 0, 0}, 0, kbw, kbw ? ilv : 0);
    s.swap = true;  // X7: senders on NoC0
    s.set_group(env.ring);
    s.nat = nat;  // GCL2: natural G (the split's matmul reads it with the natural weight)
    s.set_tb(tb);  // GCL2: the activation's pages; GCL3: 4-tile packets where 4 tiles fit the 4352 B payload
    CclLaunch ln;
    ln.dies = die_programs(s, env, x_addr, g_addr, [](uint32_t) { return Other{}; });
    ln.slots = worker_slots(0, s, 0, 1);
    return ln;
}

}  // namespace ttnn::experimental::prim::automatmul::ccl
