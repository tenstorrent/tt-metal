// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Broadcast rules K5 / K6 / K7 (port of _guards.py's broadcast-tree section, GRD 2026-12-02; DESIGN.md §1.2 K6).
// Header-only so the planner filter (plan_bands / planner) and the launch check (program factory, collectives) need no
// new translation unit in any build list.
//
// The ISA rule (tt-isa-documentation BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE): a path-reserving broadcast
// can lose a flit and hang the NoC when its reservation is refused at a router two or more hops past the initiating
// tile's router because another broadcast holds the virtual channel the reservation needs there. A VC is held per link
// (router -> router, router -> NIU); the number is dateline x class x buddy, every broadcast is class 0b10, so two
// broadcasts meet only on a link both trees use with equal buddy bits (static VC: tt-metal's kernels use
// NOC_MULTICAST_WRITE_VC = 4, buddy 0; dispatch 5, buddy 1). The dateline bit never clears a pair.
//   K6: broadcasts of different sequencing chains on one NoC sharing a link, equal VC, >= 2 hops past a reserving
//       initiator: refused (BANDS candidates dropped before pricing; every built program checked before launch).
//   K5: the same pair with no path reservation on either side: any shared link.
//   K7: a broadcast needs a destination other than its initiator (NOC_CMD_BRCST_SRC_INCLUDE) and its destination count
//       must equal the rectangle's receivers less itself.
// Trees: the ISA's broadcast route with X major (tt-isa-documentation Diagrams/Src/NoC.lua plot_broadcast_path): X to
// the start column unless the sender's column is inside the rectangle, then Y from the sender's row (NoC0 +y, NoC1 -y,
// torus) filling each wanted row along X from that column until every wanted column is covered.
// Hook K6=0 (debug table) turns the filter and the check off (A/B of a refused plan only).

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <cctype>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "amm_debug.hpp"
#include "automatmul_weight_layout.hpp"
#include "model/cost_bands.hpp"

namespace ttnn::experimental::prim::automatmul::guard {

inline constexpr int TGX = 17, TGY = 12;  // Blackhole NoC torus
inline constexpr int VC_MC = 4;          // NOC_MULTICAST_WRITE_VC: class 0b10, buddy 0, static
inline constexpr int NRES = 2 * 3 * TGX * TGY;

using XY = std::pair<int, int>;

struct Mcast {
    int noc = 0;
    XY src{0, 0};
    std::array<int, 4> rect{0, 0, 0, 0};  // physical x0, y0, x1, y1 (normalized: x0 <= x1, y0 <= y1)
    int vc = VC_MC;
    bool pr = true;
    std::string chain;
    std::optional<uint32_t> ndst;
    std::string what;
    int epoch = 0;
};

struct Violation {
    std::string rule, text;
};

// One broadcast's links: res id -> hops (router links: the downstream router's hop count from the initiator's router;
// deliveries: their router's). Res id: ((noc * 3 + kind) * TGX + x) * TGY + y, kind 0 the x link out of router (x, y),
// 1 its y link, 2 its delivery to the NIU.
struct Tree {
    std::vector<int> keys;
    std::vector<int16_t> hop = std::vector<int16_t>(NRES, -1);
    int ndst = 0;
};

inline int res_id(int noc, int kind, int x, int y) { return ((noc * 3 + kind) * TGX + x) * TGY + y; }
inline int gmod(int a, int m) {
    const int r = a % m;
    return r < 0 ? r + m : r;
}

inline Tree bcast_tree(int noc, XY src, const std::array<int, 4>& rect, const std::set<XY>& rx) {
    Tree t;
    auto put = [&t](int id, int d) {
        if (t.hop[id] < 0) {
            t.keys.push_back(id);
        }
        t.hop[id] = int16_t(d);
    };
    const auto [x0, y0, x1, y1] = rect;
    const int s = noc == 0 ? 1 : -1;
    const int sx = noc == 0 ? x0 : x1;
    const int nwx = x1 - x0 + 1, nwy = y1 - y0 + 1;
    int x = src.first, y = src.second, d = 0;
    if (!(x0 <= x && x <= x1)) {  // stage 1: along X to the start column
        while (x != sx) {
            const int nx = gmod(x + s, TGX);
            put(res_id(noc, 0, x, y), ++d);
            x = nx;
        }
    }
    int left = nwy;
    while (true) {  // stage 2: along Y, each wanted row filled along X
        if (y0 <= y && y <= y1) {
            int xx = x, dd = d, cnt = nwx;
            while (true) {
                if (x0 <= xx && xx <= x1) {
                    if (rx.contains(XY{xx, y}) && XY{xx, y} != src) {
                        put(res_id(noc, 2, xx, y), dd);
                        ++t.ndst;
                    }
                    if (--cnt == 0) {
                        break;
                    }
                }
                const int nx = gmod(xx + s, TGX);
                put(res_id(noc, 0, xx, y), ++dd);
                xx = nx;
            }
            if (--left == 0) {
                break;
            }
        }
        const int ny = gmod(y + s, TGY);
        put(res_id(noc, 1, x, y), ++d);
        y = ny;
    }
    return t;
}

inline std::string describe(const Mcast& m) {
    std::ostringstream o;
    o << (m.what.empty() ? "mc" : m.what) << "[noc" << m.noc << " (" << m.src.first << ", " << m.src.second << ")->("
      << m.rect[0] << ", " << m.rect[1] << ", " << m.rect[2] << ", " << m.rect[3] << ") chain=" << m.chain << "]";
    return o.str();
}

inline std::string res_name(int id) {
    const int y = id % TGY, x = (id / TGY) % TGX, nk = id / (TGY * TGX);
    static const char* kinds[] = {"x link", "y link", "delivery"};
    std::ostringstream o;
    o << "noc" << nk / 3 << " " << kinds[nk % 3] << " at (" << x << ", " << y << ")";
    return o.str();
}

// K5 / K6 / K7 over one epoch's broadcasts (first: stop at the first violation; chains: also list the K6-chain pairs)
inline std::vector<Violation> mcast_violations(
    const std::vector<Mcast>& mcs, const std::set<XY>& rx, bool first = true, bool chains = false) {
    std::vector<Violation> out;
    std::vector<Tree> trees;
    trees.reserve(mcs.size());
    for (const auto& m : mcs) {
        trees.push_back(bcast_tree(m.noc, m.src, m.rect, rx));
        const int nd = trees.back().ndst;
        if (nd == 0) {
            out.push_back({"K7", describe(m) + ": no destination other than the initiator (NOC_CMD_BRCST_SRC_INCLUDE rule)"});
        } else if (m.ndst && int(*m.ndst) != nd) {
            out.push_back({"K7", describe(m) + ": destination count " + std::to_string(*m.ndst) + " != " +
                                     std::to_string(nd) + " receivers in the rectangle"});
        }
        if (!out.empty() && first) {
            return out;
        }
    }
    for (size_t i = 0; i < mcs.size(); ++i) {
        for (size_t j = i + 1; j < mcs.size(); ++j) {
            const auto &a = mcs[i], &b = mcs[j];
            if (a.noc != b.noc || a.vc != b.vc) {
                continue;
            }
            const bool same = a.chain == b.chain;
            if (same && !chains) {
                continue;
            }
            const Tree& ta = trees[i];
            const Tree& tb = trees[j];
            const Tree& small = ta.keys.size() <= tb.keys.size() ? ta : tb;
            const Tree& large = &small == &ta ? tb : ta;
            for (const int k : small.keys) {
                if (large.hop[k] < 0) {
                    continue;
                }
                const int ha = ta.hop[k], hb = tb.hop[k];
                const Mcast* r = nullptr;
                const Mcast* h = nullptr;
                int hops = 0;
                if (a.pr && ha >= 2) {
                    r = &a, h = &b, hops = ha;
                } else if (b.pr && hb >= 2) {
                    r = &b, h = &a, hops = hb;
                } else if (!a.pr && !b.pr) {
                    out.push_back({"K5", describe(a) + " and " + describe(b) + " share " + res_name(k) +
                                             " without path reservation"});
                    break;
                }
                if (r) {
                    out.push_back({same ? "K6-chain" : "K6", describe(*r) + " reserves " + res_name(k) + " " +
                                                                 std::to_string(hops) + " hops out while " +
                                                                 describe(*h) + " can hold its VC"});
                    break;
                }
            }
            if (!out.empty() && first && out.back().rule != "K6-chain") {
                return out;
            }
        }
    }
    return out;
}

inline bool enabled() { return debug::get("K6") != std::optional<std::string>("0"); }

inline std::set<XY> receivers(const cost::Geometry& g) {
    std::set<XY> rx;
    for (const auto& [c, p] : g.phys) {
        rx.insert(p);
    }
    return rx;
}

// translated (NoC0) rectangle -> physical, normalized (a corner that is no worker keeps its translated coordinate)
inline std::array<int, 4> rect_phys(const cost::Geometry& g, std::array<int, 4> r) {
    auto ph = [&g](int x, int y) -> XY {
        const auto it = g.inv.find(XY{x, y});
        return it == g.inv.end() ? XY{x, y} : g.phys.at(it->second);
    };
    const XY a = ph(std::min(r[0], r[2]), std::min(r[1], r[3]));
    const XY b = ph(std::max(r[0], r[2]), std::max(r[1], r[3]));
    return {std::min(a.first, b.first), std::min(a.second, b.second), std::max(a.first, b.first),
            std::max(a.second, b.second)};
}

inline XY phys_of(const cost::Geometry& g, const Core& c) {
    const auto it = g.phys.find(c);
    return it == g.phys.end() ? XY{int(c.first) + 1, int(c.second) + 2} : it->second;
}

// ------------------------------------------------------------------------------- BANDS candidates (planner filter)
// The activation broadcasts of a built candidate: one chain per activation group, every sender into every rectangle
// of its group with a destination other than itself (mc_rect_args).
inline std::vector<Mcast> bands_mcasts(const cost::Geometry& g, const cost::Plan& pl) {
    std::vector<Mcast> out;
    for (size_t gi = 0; gi < pl.agroups.size(); ++gi) {
        const auto& gr = pl.agroups[gi];
        for (const auto& s : gr.senders) {
            for (const auto& r : gr.rects) {
                const bool in = std::find(r.cores.begin(), r.cores.end(), s) != r.cores.end();
                if (r.cores.size() - (in ? 1 : 0) == 0) {
                    continue;
                }
                Mcast m;
                m.noc = pl.noc_a;
                m.src = phys_of(g, s);
                m.rect = rect_phys(g, {int(r.noc0[0]), int(r.noc0[1]), int(r.noc0[2]), int(r.noc0[3])});
                m.chain = "bands/" + std::to_string(gi);
                m.what = "band" + std::to_string(gr.band) + " sender (" + std::to_string(s.first) + ", " +
                         std::to_string(s.second) + ")";
                out.push_back(std::move(m));
            }
        }
    }
    return out;
}

// false: the candidate is dropped before pricing (DESIGN.md §1.2 K6). HRV2: on the column model and on every probed
// die's columns (cost::guard_geometries: hang safety is per die)
inline bool bands_ok(const WeightLayout& w, const cost::Plan& pl) {
    if (!enabled()) {
        return true;
    }
    for (const auto& g : *cost::guard_geometries(w)) {
        if (!mcast_violations(bands_mcasts(g, pl), receivers(g)).empty()) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------- built programs (launch)
// Every broadcasting kernel and where its runtime args hold the rectangle (NoC coordinates; NoC1 order normalized).
// A kernel whose source (or a local include) calls a broadcast API and is not listed is refused. Fabric kernels send
// NocUnicast* headers only (the receiving router's local writes are unicast); a NocMulticast header is refused too.
inline std::string strip_comments(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n') {
                ++i;
            }
            if (i < s.size()) {
                o += '\n';
            }
        } else if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) {
                if (s[i] == '\n') {
                    o += '\n';
                }
                ++i;
            }
            ++i;
        } else {
            o += s[i];
        }
    }
    return o;
}

// a call of a broadcast API: one of the names (a prefix match where the name ends in \w*), then blanks, then ( < or {
// (the Python check's regex _MC_CALL; plain scanning: no std::regex, whose recursive matcher can overflow the stack)
inline bool calls_broadcast(const std::string& t) {
    static const std::vector<std::pair<std::string, bool>> names{
        {"noc_async_write_multicast", true}, {"noc_semaphore_set_multicast", true}, {"async_write_multicast", false},
        {"set_multicast", false}, {"to_noc_multicast", true}, {"NocMulticast", true}};
    auto word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    for (const auto& [name, prefix] : names) {
        for (size_t p = t.find(name); p != std::string::npos; p = t.find(name, p + 1)) {
            if (p > 0 && word(t[p - 1])) {
                continue;  // \b
            }
            size_t q = p + name.size();
            if (prefix) {
                while (q < t.size() && word(t[q])) {
                    ++q;
                }
            } else if (q < t.size() && word(t[q])) {
                continue;
            }
            while (q < t.size() && std::isspace(static_cast<unsigned char>(t[q]))) {
                ++q;
            }
            if (q < t.size() && (t[q] == '(' || t[q] == '<' || t[q] == '{')) {
                return true;
            }
        }
    }
    return false;
}

inline bool file_broadcasts(const std::string& path, std::set<std::string>& seen) {
    if (!seen.insert(path).second) {
        return false;
    }
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = strip_comments(ss.str());
    if (calls_broadcast(text)) {
        return true;
    }
    const auto dir = std::filesystem::path(path).parent_path();
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {  // local includes: #include "x"
        size_t i = line.find_first_not_of(" 	");
        if (i == std::string::npos || line[i] != '#') {
            continue;
        }
        i = line.find_first_not_of(" 	", i + 1);
        if (i == std::string::npos || line.compare(i, 7, "include") != 0) {
            continue;
        }
        const size_t a = line.find('"', i + 7), b = a == std::string::npos ? a : line.find('"', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const auto p = dir / line.substr(a + 1, b - a - 1);
        if (std::filesystem::is_regular_file(p) && file_broadcasts(p.string(), seen)) {
            return true;
        }
    }
    return false;
}

inline bool broadcasts(const std::string& path) {
    static std::mutex mu;
    static std::map<std::string, bool> cache;
    std::lock_guard<std::mutex> lk(mu);
    if (auto it = cache.find(path); it != cache.end()) {
        return it->second;
    }
    std::set<std::string> seen;
    return cache[path] = file_broadcasts(path, seen);
}

// the kernel's NoC (data-movement kernels), nullopt for compute
inline std::optional<int> dm_noc(const tt::tt_metal::KernelDescriptor& kd) {
    using namespace tt::tt_metal;
    if (std::holds_alternative<ReaderConfigDescriptor>(kd.config)) {
        return 0;
    }
    if (std::holds_alternative<WriterConfigDescriptor>(kd.config)) {
        return 1;
    }
    if (const auto* dm = std::get_if<DataMovementConfigDescriptor>(&kd.config)) {
        return int(dm->noc) & 1;
    }
    return std::nullopt;
}

inline std::vector<Mcast> program_mcasts(const tt::tt_metal::ProgramDescriptor& pd, const cost::Geometry& g) {
    static const std::map<std::string, uint32_t> in0{
        {"mm2d_in0_sender.cpp", 18}, {"in0s_wr.cpp", 18}, {"xfu_in0_sender.cpp", 18}, {"tt_mm2d_in0_sender.cpp", 18},
        {"in0s_tt_wr.cpp", 18}, {"mm2d_in1_sender_writer.cpp", 13}, {"in0d_mc.cpp", 18}};  // (FAB: in0d_mc)
    static const std::set<std::string> skippable{"mm2d_in0_sender.cpp", "in0s_wr.cpp", "mm2d_in1_sender_writer.cpp"};
    std::vector<Mcast> out;
    for (size_t ki = 0; ki < pd.kernels.size(); ++ki) {
        const auto& kd = pd.kernels[ki];
        const auto noc = dm_noc(kd);
        if (!noc || kd.source_type != tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH) {
            continue;
        }
        const std::string& path = kd.kernel_source;
        const std::string base = std::filesystem::path(path).filename().string();
        if (!broadcasts(path)) {
            continue;
        }
        std::map<std::string, std::string> defs(kd.defines.begin(), kd.defines.end());
        std::vector<std::pair<uint32_t, int>> phases;  // (runtime-arg offset, epoch) of an astream kernel
        if (base == "astream_out.cpp" || base == "l1s_astream.cpp") {
            phases = {{0, 0}};
        } else if (base == "mlp_astream.cpp") {
            const auto it = defs.find("AMM_RT_B");
            phases = {{0, 0}, {it == defs.end() ? 0u : uint32_t(std::stoul(it->second)), 1}};
        } else if (!in0.contains(base) && base != "wdist.cpp") {
            throw std::runtime_error(
                "automatmul program: kernel " + base +
                " broadcasts but the K5 / K6 launch check cannot read its rectangles (guard::program_mcasts; DESIGN.md "
                "§1.2 K6)");
        }
        if (skippable.contains(base) && defs.contains("SKIP_MCAST")) {
            continue;
        }
        auto rect = [&g](const std::vector<uint32_t>& a, size_t i) {
            return rect_phys(g, {int(a[i]), int(a[i + 1]), int(a[i + 2]), int(a[i + 3])});
        };
        for (const auto& [cc, a] : kd.runtime_args) {
            if (a.empty()) {
                continue;
            }
            const Core core{uint32_t(cc.x), uint32_t(cc.y)};
            const XY src = phys_of(g, core);
            const std::string at = base + "@(" + std::to_string(cc.x) + ", " + std::to_string(cc.y) + ")";
            if (!phases.empty()) {
                for (const auto& [off, ep] : phases) {
                    if (a.size() < off + 24 || a[off] == 0 || a[off + 8] >= a[off + 7]) {
                        continue;
                    }
                    const uint32_t S = a[off + 7];
                    std::string chain = "a/" + std::to_string(ki) + "/" + std::to_string(ep);
                    for (uint32_t i = 0; i < S && off + 9 + i < a.size(); ++i) {
                        chain += "/" + std::to_string(a[off + 9 + i]);
                    }
                    for (uint32_t r = 0; r < a[off + 23]; ++r) {
                        const size_t i = off + 13 + 5 * r;
                        Mcast m;
                        m.noc = *noc, m.src = src, m.rect = rect(a, i), m.chain = chain, m.ndst = a[i + 4];
                        m.what = at, m.epoch = ep;
                        out.push_back(std::move(m));
                    }
                }
            } else if (base == "wdist.cpp") {
                if (a.size() > 6 && a[0] && a[6]) {
                    Mcast m;
                    m.noc = *noc, m.src = src, m.rect = rect(a, 2), m.ndst = a[6], m.what = at;
                    m.chain = "w/" + std::to_string(ki) + "/" + std::to_string(cc.x) + "," + std::to_string(cc.y);
                    out.push_back(std::move(m));
                }
            } else if (a.size() > 5) {
                if (defs.contains("AMM_SP_ROLE") && a.size() > 9 && a[9] != 0) {
                    continue;  // SPM10 (DESIGN 2.93): a sparse multicast receiver in the in0 kernel (rt 9): no multicast
                }
                const uint32_t ci = in0.at(base);
                Mcast m;
                m.noc = *noc, m.src = src, m.rect = rect(a, 2), m.what = at;
                m.chain = base + "/" + std::to_string(ki) + "/" + std::to_string(cc.x) + "," + std::to_string(cc.y);
                if (kd.compile_time_args.size() > ci) {
                    m.ndst = kd.compile_time_args[ci];
                }
                out.push_back(std::move(m));
            }
        }
    }
    return out;
}

// K18 (HANG1, 2026-12-17, DESIGN.md §1.2 K18): the in0 credit handshake must balance. Each in0 multicast sender (one per
// core of an in0 sender kernel that multicasts) waits every block for ndests receiver credits (compile-time arg 17 of
// every in0 sender: tt_mm2d_in0_sender / in0s_tt_wr / mm2d_in0_sender / in0s_wr / xfu_in0_sender / in0d_mc); each
// in0 receiver core (tt_mm2d_in0_receiver / in0r_wr / in0r_il / xrs_in0_receiver) sends its credit to the sender named
// by its runtime args 0 / 1. So the receivers, grouped by the sender they name, must form one group per sender core
// whose sizes are the senders' ndests (as multisets: no coordinate map needed). 290810's forced 1D rows plan on a
// sub-device put 8 of 32 slices on cores other slices held: ndests 31, 23 receiver cores, a hang at the first block;
// K7 passed (the rectangle's count was right). Independent of hook K6 (a balance, not a routing rule).
inline std::optional<Violation> handshake_violation(const tt::tt_metal::ProgramDescriptor& pd) {
    static const std::set<std::string> snd{"tt_mm2d_in0_sender.cpp", "in0s_tt_wr.cpp", "mm2d_in0_sender.cpp",
                                           "in0s_wr.cpp",            "xfu_in0_sender.cpp", "in0d_mc.cpp"};
    // (SPM4: amm_sp_in0r.cpp, sparse_matmul's multicast receivers: runtime args 0 / 1 = their group's sender, as the
    // others; without it every sparse multicast program failed this check: 292594)
    // (GCL5: amm_in0_rcv.cpp, the 2D receivers with the fused addcmul's reads: runtime args 0 / 1 = the sender)
    // (NAT28 ILS: in0r_ils.cpp, the grid-row-0 receivers with their in1 columns: runtime args 0 / 1 = the sender)
    static const std::set<std::string> rcv{"tt_mm2d_in0_receiver.cpp", "in0r_wr.cpp", "in0r_il.cpp",
                                           "xrs_in0_receiver.cpp", "amm_sp_in0r.cpp", "amm_in0_rcv.cpp",
                                           "in0r_ils.cpp"};
    std::multiset<uint32_t> want;
    std::map<std::pair<uint32_t, uint32_t>, std::set<std::pair<uint32_t, uint32_t>>> groups;
    bool any_rcv = false;
    for (const auto& kd : pd.kernels) {
        if (kd.source_type != tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH) {
            continue;
        }
        const std::string base = std::filesystem::path(kd.kernel_source).filename().string();
        if (snd.contains(base)) {
            const bool skip = std::any_of(kd.defines.begin(), kd.defines.end(),
                                          [](const auto& d) { return d.first == "SKIP_MCAST"; });
            if (skip || kd.compile_time_args.size() <= 17 || kd.compile_time_args[17] == 0) {
                continue;
            }
            // SPM10 (DESIGN 2.93): AMM_SP_ROLE: the sparse multicast's receivers run this kernel too (rt 9 = 1), naming
            // their sender by rt 2 / 3
            const bool role = std::any_of(kd.defines.begin(), kd.defines.end(),
                                          [](const auto& d) { return d.first == "AMM_SP_ROLE"; });
            std::set<std::pair<uint32_t, uint32_t>> cores;
            for (const auto& [cc, a] : kd.runtime_args) {
                if (role && a.size() > 9 && a[9] != 0) {
                    any_rcv = true;
                    groups[{a[2], a[3]}].insert({uint32_t(cc.x), uint32_t(cc.y)});
                } else if (!a.empty()) {
                    cores.insert({uint32_t(cc.x), uint32_t(cc.y)});
                }
            }
            for (size_t i = 0; i < cores.size(); ++i) {
                want.insert(kd.compile_time_args[17]);
            }
        } else if (rcv.contains(base)) {
            any_rcv = true;
            for (const auto& [cc, a] : kd.runtime_args) {
                if (a.size() >= 2) {
                    groups[{a[0], a[1]}].insert({uint32_t(cc.x), uint32_t(cc.y)});
                }
            }
        }
    }
    if (want.empty() && !any_rcv) {
        return std::nullopt;
    }
    std::multiset<uint32_t> have;
    size_t ncores = 0;
    std::set<std::pair<uint32_t, uint32_t>> all;
    for (const auto& [s, cs] : groups) {
        have.insert(uint32_t(cs.size()));
        ncores += cs.size();
        all.insert(cs.begin(), cs.end());
    }
    if (have == want && all.size() == ncores) {
        return std::nullopt;
    }
    auto list = [](const std::multiset<uint32_t>& m) {
        std::string s;
        for (uint32_t v : m) {
            s += (s.empty() ? "" : ",") + std::to_string(v);
        }
        return "[" + s + "]";
    };
    return Violation{"K18", "in0 senders wait for " + list(want) + " credits, receivers per sender " + list(have) +
                               (all.size() == ncores ? "" : " (a core receives from two senders)")};
}
inline void check_handshake(const tt::tt_metal::ProgramDescriptor& pd, const std::string& what = "program") {
    if (const auto v = handshake_violation(pd)) {
        throw std::runtime_error("automatmul " + what + ": " + v->rule + " violation: " + v->text + " (DESIGN.md §1.2 K18)");
    }
}

// K5 / K6 / K7 on a built program (per-core runtime args, before the arg-table conversion); throws on a violation.
// K18 (the in0 credit balance) runs first, whatever hook K6 says
inline void check_program(
    const tt::tt_metal::ProgramDescriptor& pd, const cost::Geometry& g, const std::string& what = "program");
// HRV2: a built program checked on every geometry of cost::guard_geometries(w) (the column model's and each probed die's)
inline void check_program(
    const tt::tt_metal::ProgramDescriptor& pd, const WeightLayout& w, const std::string& what = "program") {
    if (!enabled()) {
        check_handshake(pd, what);
        return;
    }
    for (const auto& g : *cost::guard_geometries(w)) {
        check_program(pd, g, what);
    }
}
inline void check_program(const tt::tt_metal::ProgramDescriptor& pd, const cost::Geometry& g, const std::string& what) {
    check_handshake(pd, what);
    if (!enabled()) {
        return;
    }
    const auto mcs = program_mcasts(pd, g);
    if (mcs.empty()) {
        return;
    }
    std::map<int, std::vector<Mcast>> by_ep;
    for (const auto& m : mcs) {
        by_ep[m.epoch].push_back(m);
    }
    const auto rx = receivers(g);
    for (const auto& [ep, ms] : by_ep) {
        const auto v = mcast_violations(ms, rx);
        if (!v.empty()) {
            throw std::runtime_error("automatmul " + what + ": " + v[0].rule + " violation: " + v[0].text +
                                     " (DESIGN.md §1.2 " + v[0].rule + ")");
        }
    }
}

}  // namespace ttnn::experimental::prim::automatmul::guard
