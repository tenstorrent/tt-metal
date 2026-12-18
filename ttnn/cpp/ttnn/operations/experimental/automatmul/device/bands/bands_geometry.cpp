// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of the BANDS geometry in _bands.py. Every function keeps the Python's iteration order and tie-breaks, so the
// programs built from it are identical (cpp-op/parity).

#include "bands_geometry.hpp"

#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <tuple>

#include <tt_stl/assert.hpp>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"

namespace ttnn::experimental::prim::automatmul::bands {

namespace {

int pmod(int a, int m) { return ((a % m) + m) % m; }

uint32_t tile_h_for(uint32_t M) { return M <= 8 ? 8 : (M <= 16 ? 16 : 32); }

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// TINY: debug hook TINY_SPILL ("native" default | "16" | "refuse"), read once per debug::set generation, per thread
enum class TinySpill { Native, Promote, Refuse };
TinySpill tiny_spill_mode() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local TinySpill m = TinySpill::Native;
    if (const uint64_t g = debug::generation(); g != gen) {
        const auto v = debug::get_or("TINY_SPILL", "");
        m = v == "16" ? TinySpill::Promote : (v == "refuse" ? TinySpill::Refuse : TinySpill::Native);
        gen = g;
    }
    return m;
}

// TINY2: tiny tiles in P > 1 bands (TINY2 experiment hook TINY_P=1; default: one band, as before)
bool tiny_multi_band() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = false;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("TINY_P", "") == "1";
        gen = g;
    }
    return on;
}

}  // namespace

std::optional<std::vector<Strip>> strip_set(const WeightLayout& w, uint32_t cs) {
    const auto G = w.live();
    if (cs == 1) {
        return G;
    }
    std::vector<Strip> out;
    const uint32_t u = w.pairs ? 2 : 1;
    for (const auto& s : G) {
        uint32_t a = 0;
        for (uint32_t i = 0; i < cs; ++i) {
            const uint32_t ww = u * (s.w / u / cs + (i < (s.w / u) % cs ? 1 : 0));
            if (ww) {
                out.push_back(Strip{s.bank, s.j, ww, s.c0 + a, s.off_tiles + a, s.row_stride ? s.row_stride : s.w * w.tb});
            }
            a += ww;
        }
    }
    std::set<uint32_t> widths;
    for (const auto& s : out) {
        widths.insert(s.w);
    }
    if (widths.size() > 2) {
        return std::nullopt;
    }
    return out;
}

bool compact_allowed(const WeightLayout& w) {
    uint32_t west = 0;
    for (uint32_t x = 0; x < w.gx; ++x) {
        if (w.co.at({x, 0})[0] < 9) {
            ++west;
        }
    }
    return w.live().size() <= COMPACT_COLS * w.gy && west >= COMPACT_COLS;
}

std::pair<uint32_t, std::pair<int, int>> rd_cost(const WeightLayout& w, uint32_t bank, const Core& core) {
    const auto& c = w.co.at(core);
    const auto [ex, ey] = EP_NOC0[bank];
    const int d = pmod(static_cast<int>(c[0]) - ex, NOC_GX) + pmod(static_cast<int>(c[1]) - ey, NOC_GY);
    return {static_cast<uint32_t>(d), {ex, ey}};
}

namespace {
std::optional<Layout> layout_calc(const WeightLayout& w, uint32_t P, uint32_t cs, bool compact);
struct KeyHash {
    size_t operator()(const std::vector<int64_t>& v) const noexcept {
        uint64_t h = 0xCBF29CE484222325ull;
        for (int64_t x : v) {
            h = (h ^ uint64_t(x)) * 0x100000001B3ull;
            h ^= h >> 29;
        }
        return size_t(h);
    }
};
}  // namespace

// PSF (DESIGN.md 2.36): memoised per thread on everything it reads of the weight (grid, tile bytes, pairs, the
// strips, the cores' NoC coordinates, the readers) and its arguments: the same layout
std::shared_ptr<const std::optional<Layout>> layout_ptr(const WeightLayout& w, uint32_t P, uint32_t cs, bool compact) {
    std::vector<int64_t> key{P, cs, int64_t(compact), w.gx, w.gy, w.tb, int64_t(w.pairs)};
    key.reserve(16 + 6 * w.strips.size() + 6 * w.co.size() + 4 * w.readers.size());
    key.push_back(int64_t(w.strips.size()));
    for (const auto& st : w.strips) {
        key.insert(key.end(), {st.bank, st.j, st.w, st.c0, st.off_tiles, st.row_stride});
    }
    key.push_back(int64_t(w.co.size()));
    for (const auto& [c, v] : w.co) {
        key.insert(key.end(), {c.first, c.second, v[0], v[1], v[2], v[3]});
    }
    key.push_back(int64_t(w.readers.size()));
    for (const auto& r : w.readers) {
        key.insert(key.end(), {r[0], r[1], r[2], r[3]});
    }
    thread_local std::unordered_map<std::vector<int64_t>, std::shared_ptr<const std::optional<Layout>>, KeyHash> memo;
    if (auto it = memo.find(key); it != memo.end()) {
        return it->second;
    }
    if (memo.size() >= 1024) {
        memo.clear();
    }
    return memo.emplace(std::move(key), std::make_shared<const std::optional<Layout>>(layout_calc(w, P, cs, compact)))
        .first->second;
}

std::optional<Layout> layout(const WeightLayout& w, uint32_t P, uint32_t cs, bool compact) {
    return *layout_ptr(w, P, cs, compact);
}

namespace {
std::optional<Layout> layout_calc(const WeightLayout& w, uint32_t P, uint32_t cs, bool compact) {
    compact = compact && P == 1 && cs == 1 && compact_allowed(w);
    const auto Gopt = strip_set(w, cs);
    const uint32_t gy = w.gy, gx = w.gx;
    const uint32_t h = gy / P;
    if (!Gopt.has_value() || h * gx < Gopt->size() || h == 0) {
        return std::nullopt;
    }
    const auto& G = *Gopt;
    std::optional<Layout> best;
    if (P == 1 && cs == 1) {
        std::map<std::pair<uint32_t, uint32_t>, Core> rd;
        for (const auto& r : w.readers) {
            rd[{r[2], r[3]}] = Core{r[0], r[1]};
        }
        if (compact) {
            std::set<uint32_t> west_set;
            for (uint32_t x = 0; x < gx; ++x) {
                if (w.co.at({x, 0})[0] < 9) {
                    west_set.insert(x);
                }
            }
            std::vector<uint32_t> west(west_set.begin(), west_set.end());
            std::vector<uint32_t> cols(west.end() - COMPACT_COLS, west.end());
            std::vector<Core> cores_c;
            for (uint32_t y = 0; y < gy; ++y) {
                for (auto x : cols) {
                    cores_c.emplace_back(x, y);
                }
            }
            auto byb = G;
            std::stable_sort(byb.begin(), byb.end(), [](const Strip& a, const Strip& b) {
                return std::tie(a.bank, a.j) < std::tie(b.bank, b.j);
            });
            rd.clear();
            for (size_t i = 0; i < byb.size() && i < cores_c.size(); ++i) {
                rd[{byb[i].bank, byb[i].j}] = cores_c[i];
            }
        }
        auto order = G;
        std::stable_sort(order.begin(), order.end(), [](const Strip& a, const Strip& b) {
            return std::tie(a.j, a.bank) < std::tie(b.j, b.bank);
        });
        Layout lay;
        uint64_t total = 0;
        for (const auto& st : order) {
            const Core c = rd.at({st.bank, st.j});
            const auto [d, ep] = rd_cost(w, st.bank, c);
            lay.groups.push_back(Group{st, {c}, 0, ep, c});
            total += d;
        }
        std::vector<uint32_t> rows(gy);
        for (uint32_t y = 0; y < gy; ++y) {
            rows[y] = y;
        }
        lay.bands = {rows};
        lay.h = gy;
        lay.cost = total;
        best = std::move(lay);
    } else {
        uint64_t best_total = 0;
        for (uint32_t o = 0; o + P * h <= gy; ++o) {
            std::vector<uint32_t> starts(P);
            for (uint32_t i = 0; i < P; ++i) {
                starts[i] = o + i * h;
            }
            std::set<std::pair<uint32_t, uint32_t>> free;  // (x, ly)
            for (uint32_t x = 0; x < gx; ++x) {
                for (uint32_t ly = 0; ly < h; ++ly) {
                    free.insert({x, ly});
                }
            }
            auto order = G;
            std::stable_sort(order.begin(), order.end(), [](const Strip& a, const Strip& b) {
                return std::tie(a.j, a.bank) < std::tie(b.j, b.bank);
            });
            Layout lay;
            uint64_t total = 0;
            for (const auto& st : order) {
                bool have = false;
                std::tuple<uint32_t, uint32_t, uint32_t> ckey{};
                std::pair<uint32_t, uint32_t> cslot{};
                std::vector<Core> ccores;
                uint32_t ci = 0;
                std::pair<int, int> cep{};
                for (const auto& [x, ly] : free) {
                    std::vector<Core> cores;
                    for (auto s0 : starts) {
                        cores.emplace_back(x, s0 + ly);
                    }
                    for (uint32_t i = 0; i < cores.size(); ++i) {
                        const auto [d, ep] = rd_cost(w, st.bank, cores[i]);
                        const std::tuple<uint32_t, uint32_t, uint32_t> key{d, ly, x};
                        if (!have || key < ckey) {
                            have = true;
                            ckey = key;
                            cslot = {x, ly};
                            ccores = cores;
                            ci = i;
                            cep = ep;
                        }
                    }
                }
                TT_FATAL(have, "automatmul: no free slot for a strip");
                free.erase(cslot);
                total += std::get<0>(ckey);
                lay.groups.push_back(Group{st, ccores, ci, cep, Core{cslot.first, cslot.second}});
            }
            if (!best.has_value() || total < best_total) {
                for (auto s0 : starts) {
                    std::vector<uint32_t> rows;
                    for (uint32_t y = s0; y < s0 + h; ++y) {
                        rows.push_back(y);
                    }
                    lay.bands.push_back(rows);
                }
                lay.h = h;
                lay.cost = total;
                best_total = total;
                best = std::move(lay);
            }
        }
    }
    Layout& lay = *best;
    // inverse map NoC0 (x, y) -> logical
    std::map<std::pair<uint32_t, uint32_t>, Core> inv0;
    for (const auto& [c, v] : w.co) {
        inv0[{v[0], v[1]}] = c;
    }
    for (uint32_t bi = 0; bi < lay.bands.size(); ++bi) {
        const auto& rows = lay.bands[bi];
        std::set<Core> members;
        for (const auto& g : lay.groups) {
            members.insert(g.cores[bi]);
        }
        BandRects br;
        br.members = members;
        for (uint32_t side = 0; side < 2; ++side) {
            std::vector<Core> part;
            for (auto y : rows) {
                for (uint32_t x = 0; x < gx; ++x) {
                    if ((w.co.at({x, y})[0] >= 9) == (side == 1)) {
                        part.emplace_back(x, y);
                    }
                }
            }
            std::vector<Core> mine;
            for (const auto& c : part) {
                if (members.contains(c)) {
                    mine.push_back(c);
                }
            }
            if (part.empty() || mine.empty()) {
                continue;
            }
            uint32_t x0 = UINT32_MAX, y0 = UINT32_MAX, x1 = 0, y1 = 0;
            for (const auto& c : mine) {
                const auto& v = w.co.at(c);
                x0 = std::min(x0, v[0]);
                y0 = std::min(y0, v[1]);
                x1 = std::max(x1, v[0]);
                y1 = std::max(y1, v[1]);
            }
            Rect r;
            r.noc0 = {x0, y0, x1, y1};
            for (uint32_t x = x0; x <= x1; ++x) {
                for (uint32_t y = y0; y <= y1; ++y) {
                    auto it = inv0.find({x, y});
                    TT_FATAL(it != inv0.end(), "automatmul: band rectangle has non-workers (band {}, side {})", bi, side);
                    r.cores.push_back(it->second);
                }
            }
            br.rects.push_back(std::move(r));
        }
        TT_FATAL(!br.rects.empty(), "automatmul: band {} has no rectangle", bi);
        bool have = false;
        for (const auto& c : br.rects[0].cores) {
            if (members.contains(c) &&
                (!have || std::make_pair(c.second, c.first) < std::make_pair(br.sender.second, br.sender.first))) {
                br.sender = c;
                have = true;
            }
        }
        lay.rects.push_back(std::move(br));
    }
    return best;
}
}  // namespace

uint32_t cb_budget5(std::optional<uint32_t> l1b_kb, std::optional<uint32_t> cb_room) {
    const uint32_t b = l1b_kb.has_value() ? std::min(L1_BUDGET5, *l1b_kb * 1024) : L1_BUDGET5;
    return cb_room.has_value() ? std::min(b, *cb_room) : b;
}

std::optional<Shape5> shape5(
    const WeightLayout& w,
    const Epilogue& epi,
    uint32_t M,
    uint32_t P,
    std::optional<uint32_t> th,
    uint32_t cs,
    uint32_t ks,
    std::optional<uint32_t> l1b_kb,
    std::optional<uint32_t> cb_room) {
    if (ks > 1 && (P != 1 || w.Kt % ks)) {
        return std::nullopt;
    }
    if (!layout_ptr(w, ks > 1 ? ks : P, cs, false)->has_value()) {
        return std::nullopt;
    }
    const uint32_t budget = cb_budget5(l1b_kb, cb_room);
    std::optional<uint32_t> d_small;
    if (budget > L1_BUDGET5_SMALL) {
        auto s0 = shape5(w, epi, M, P, th, cs, ks, L1_BUDGET5_SMALL / 1024, cb_room);
        if (s0.has_value()) {
            d_small = s0->D;
        }
    }
    const auto G = *strip_set(w, cs);
    uint32_t t;
    if (!th.has_value()) {
        t = P == 1 ? tile_h_for(M) : 32;
    } else if (P > 1 && *th != 32 && !tiny_multi_band()) {
        return std::nullopt;
    } else {
        t = *th;
    }
    uint32_t wmax = 0;
    for (const auto& s : G) {
        wmax = std::max(wmax, s.w);
    }
    // TINY (DESIGN.md 2.71): a given tile height is the input's own (the activation reader reads its pages, the CBs
    // and the output carry its tile shape), so it is never changed here. The 16-row promotion of a spilling 8-row
    // shape is kept only for the offline call without a tile height (tile_h_for's choice): applied to an 8x32-tile
    // input it built a 16-row program over 8-row pages (PCC 0.03-0.13, NAT5's diag3, QB2 291068). Debug hook
    // TINY_SPILL=16 restores the old promotion (the reproduction), TINY_SPILL=refuse refuses the spilling tiny shapes.
    if (th.has_value() && t < 16 && (ks > 1 || ceil_div(M, t) * wmax > 8)) {
        const auto mode = tiny_spill_mode();
        if (mode == TinySpill::Refuse) {
            return std::nullopt;
        }
        if (mode == TinySpill::Promote && t == 8) {
            t = 16;
        }
    } else if (!th.has_value() && t == 8 && (ks > 1 || ceil_div(M, t) * wmax > 8)) {
        t = 16;
    }
    const uint32_t Mt = ceil_div(M, t);
    if (P > Mt) {
        return std::nullopt;
    }
    const uint32_t m_r = ceil_div(Mt, P);
    uint32_t act_tb = hw::dt_tile_bytes(epi.idt, t);  // the activation's dtype (NAT)
    if (act_tb % 64) {  // NAT-4: a block-float tile below 32 rows (544 / 272 B): CB slots at the 64 B-aligned page, as
        act_tb = (act_tb + 63) / 64 * 64;  // tt-metal's aligned tile size (DRAM reads land 64 B-aligned)
    }
    const uint32_t Kt = w.Kt / ks;
    uint32_t kb = 0;
    for (auto d : hw::divisors(Kt)) {
        if (d * wmax * w.tb <= 16384 && d * m_r * act_tb <= 32768) {
            kb = std::max(kb, d);
        }
    }
    if (kb == 0) {
        kb = 1;
    }
    const uint32_t NB = Kt / kb;
    const bool spill = m_r * wmax > 8 || ks > 1;
    const uint32_t out_b = static_cast<uint32_t>(m_r * wmax * t * 64 * hw::out_scale(epi.act, epi.odt));
    // (NAT: a fused bias packs the Dst result into the fp32 partials first, then adds the bias row from them)
    const uint32_t part_b = (spill || epi.bias) ? m_r * wmax * t * 32 * 4 : t * 32 * 4;
    // (NAT: + the fused bias's CB, one row of wmax bias tiles)
    const uint32_t fixed = out_b + part_b + (ks - 1) * m_r * wmax * t * 32 * 4 +
                           (epi.bias ? wmax * hw::dt_tile_bytes(epi.bdt, 32) : 0);
    std::vector<uint32_t> depths{NB};
    for (uint32_t d : {8u, 6u, 4u, 3u}) {
        if (d < NB) {
            depths.push_back(d);
        }
    }
    bool have = false;
    std::tuple<bool, uint32_t, uint32_t> bkey{};
    uint32_t bD = 0, bDa = 0, bneed = 0;
    for (auto D : depths) {
        for (auto Da : depths) {
            const uint32_t need = fixed + std::min(D, NB) * kb * wmax * w.tb + std::min(Da, NB) * kb * m_r * act_tb;
            const bool wres_ok = false;  // AMM_BANDS_L1_WRES experiment off
            if (need <= budget && (!d_small.has_value() || std::min(D, NB) == *d_small || Da >= NB || wres_ok)) {
                const std::tuple<bool, uint32_t, uint32_t> key{D >= NB && Da >= NB, D, Da};
                if (!have || key > bkey) {
                    have = true;
                    bkey = key;
                    bD = D;
                    bDa = Da;
                    bneed = need;
                }
            }
        }
    }
    if (!have) {
        return std::nullopt;
    }
    uint32_t KCB = 1;
    if (spill) {
        for (auto c : hw::divisors(NB)) {
            if (c * kb <= 32 && (bD >= NB || (c + 1 <= bD && bD % c == 0)) &&
                (bDa >= NB || (c + 1 <= bDa && bDa % c == 0))) {
                KCB = std::max(KCB, c);
            }
        }
    }
    Shape5 s;
    s.th = t;
    s.Mt = Mt;
    s.m_r = m_r;
    s.act_tb = act_tb;
    s.kb = kb;
    s.NB = NB;
    s.D = std::min(bD, NB);
    s.Da = std::min(bDa, NB);
    s.spill = spill;
    s.KCB = KCB;
    s.l1 = bneed;
    s.w_res = bD >= NB;
    s.a_res = bDa >= NB;
    s.wmax = wmax;
    s.ks = ks;
    s.Kt = Kt;
    return s;
}

std::optional<std::pair<std::map<uint32_t, uint32_t>, uint32_t>> width_rings(
    const std::vector<uint32_t>& widths,
    uint32_t D,
    uint32_t NB,
    uint32_t kb,
    bool spill,
    uint32_t KCB0,
    std::optional<uint32_t> Da) {
    const uint32_t wmax = *std::max_element(widths.begin(), widths.end());
    if (D >= NB) {
        std::map<uint32_t, uint32_t> dw;
        for (auto w : widths) {
            dw[w] = NB;
        }
        return std::make_pair(dw, KCB0);
    }
    std::vector<uint32_t> kcbs;
    if (spill) {
        for (auto c : hw::divisors(NB)) {
            if (c * kb <= 32) {
                kcbs.push_back(c);
            }
        }
        std::sort(kcbs.rbegin(), kcbs.rend());
    } else {
        kcbs = {1};
    }
    auto ok = [&](uint32_t d, uint32_t kcb) {
        return d < NB && d <= 15 && d >= (spill ? kcb + 1 : 2) && d % kcb == 0;
    };
    auto skip = [&](uint32_t kcb) { return Da.has_value() && *Da < NB && ((*Da % kcb) || kcb + 1 > *Da); };
    for (auto kcb : kcbs) {
        if (skip(kcb)) {
            continue;
        }
        for (uint32_t L = D * wmax; L >= 1; --L) {
            bool all_div = true;
            for (auto w : widths) {
                if (L % w) {
                    all_div = false;
                    break;
                }
            }
            if (!all_div) {
                continue;
            }
            std::map<uint32_t, uint32_t> dw;
            bool all_ok = true;
            for (auto w : widths) {
                dw[w] = L / w;
                all_ok = all_ok && ok(L / w, kcb);
            }
            if (all_ok) {
                return std::make_pair(dw, kcb);
            }
        }
    }
    for (auto kcb : kcbs) {
        if (skip(kcb)) {
            continue;
        }
        if (ok(D, kcb)) {
            std::map<uint32_t, uint32_t> dw;
            for (auto w : widths) {
                dw[w] = D;
            }
            return std::make_pair(dw, kcb);
        }
    }
    return std::nullopt;
}

uint32_t ring_slot(const std::vector<uint32_t>& widths, const std::map<uint32_t, uint32_t>& Dw, uint32_t kb, uint32_t NB) {
    const uint32_t wmax = *std::max_element(widths.begin(), widths.end());
    std::set<uint32_t> sizes;
    for (auto w : widths) {
        sizes.insert(Dw.at(w) * w);
    }
    if (Dw.at(wmax) >= NB || sizes.size() == 1) {
        return 0;
    }
    return kb * wmax;
}

uint32_t chunk_blocks(uint32_t nb, uint32_t ring, uint32_t blk_bytes, uint32_t cap) {
    if (ring >= nb) {
        return std::max<uint32_t>(1, std::min(nb, cap / blk_bytes));
    }
    uint32_t best = 0;
    for (uint32_t g = 1; g <= ring / 2; ++g) {
        if (ring % g == 0 && g * blk_bytes <= cap) {
            best = std::max(best, g);
        }
    }
    return best ? best : 1;
}

uint32_t act_senders(uint32_t P, uint32_t th, bool resident, bool l1_par, uint32_t nchunk, uint32_t nmembers) {
    const uint32_t s_max = l1_par ? S_MAX : (P <= 2 ? (th < 32 ? 2 : 1) : S_MAX);
    return std::min({s_max, nchunk, nmembers, resident ? S_MAX : RING_SENDERS});
}

uint32_t mc_route_hops(const std::array<uint32_t, 2>& src, const std::array<uint32_t, 4>& r, bool noc1) {
    if (noc1) {
        return pmod(static_cast<int>(src[0]) - static_cast<int>(r[2]), NOC_GX) +
               pmod(static_cast<int>(src[1]) - static_cast<int>(r[3]), NOC_GY);
    }
    return pmod(static_cast<int>(r[0]) - static_cast<int>(src[0]), NOC_GX) +
           pmod(static_cast<int>(r[1]) - static_cast<int>(src[1]), NOC_GY);
}

std::pair<std::vector<uint32_t>, uint32_t> mc_rect_args(const std::vector<Rect>& rects, const Core& sender, bool noc1) {
    std::vector<uint32_t> out;
    uint32_t n = 0;
    for (const auto& r : rects) {
        const bool in = std::find(r.cores.begin(), r.cores.end(), sender) != r.cores.end();
        const uint32_t nd = r.cores.size() - (in ? 1 : 0);
        if (nd == 0) {
            continue;
        }
        const auto& [x0, y0, x1, y1] = r.noc0;
        if (noc1) {
            out.insert(out.end(), {x1, y1, x0, y0});
        } else {
            out.insert(out.end(), {x0, y0, x1, y1});
        }
        out.push_back(nd);
        ++n;
    }
    return {out, n};
}

std::vector<Core> start_corner_order(
    const WeightLayout& w, const std::vector<Core>& order, const std::vector<Rect>& rects, bool noc1) {
    // AMM_ACT_CORNER=start (the default)
    std::vector<std::tuple<uint32_t, uint32_t, Core>> keyed;
    for (uint32_t i = 0; i < order.size(); ++i) {
        const auto& v = w.co.at(order[i]);
        uint32_t cost = 0;
        for (const auto& r : rects) {
            cost += mc_route_hops({v[0], v[1]}, r.noc0, noc1);
        }
        keyed.emplace_back(cost, i, order[i]);
    }
    std::stable_sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) < std::tie(std::get<0>(b), std::get<1>(b));
    });
    std::vector<Core> out;
    for (const auto& k : keyed) {
        out.push_back(std::get<2>(k));
    }
    return out;
}

std::vector<std::tuple<uint32_t, Core, std::vector<Core>>> wstream_readers(const Group& g, uint32_t ks) {
    std::vector<std::tuple<uint32_t, Core, std::vector<Core>>> out;
    if (ks > 1) {
        for (uint32_t bi = 0; bi < g.cores.size(); ++bi) {
            out.emplace_back(bi, g.cores[bi], std::vector<Core>{});
        }
        return out;
    }
    std::vector<Core> partners;
    for (uint32_t i = 0; i < g.cores.size(); ++i) {
        if (i != g.reader) {
            partners.push_back(g.cores[i]);
        }
    }
    out.emplace_back(g.reader, g.cores[g.reader], partners);
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::bands
