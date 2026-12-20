// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _mode1d.core_layout / layout (the slice placement) / program_1d (CLK G33 version: DRAM outputs written by
// the in0 RISC on NoC1 through amm_out_r1.h). Strip weights only (tt-metal's interleaved weight read is not ported).

#include "mode1d_program.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <tuple>

#include <tt_stl/assert.hpp>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "../bands/bands_geometry.hpp"
#include "../model/cost1d.hpp"

namespace ttnn::experimental::prim::automatmul::mode1d {

using namespace tt::tt_metal;

namespace {

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
// DBK (round 17): in0r_il.cpp's AMM_IL_ORDER (cost1d's il_order prices the same choice)
uint32_t il_order(uint32_t nslot0) {
    if (nslot0 < 2) {
        return 0;
    }
    if (debug::get_or("1D_ILEVT", "") == "1") {
        return 3;
    }
    if (debug::get_or("1D_ILPOLL", "") == "1") {
        return 2;
    }
    return debug::get_or("1D_ILCRED", "") == "1" ? 1 : 0;
}

constexpr uint32_t SEM_IN0_S = 0, SEM_IN0_R = 1, SEM_IN1_S = 2, SEM_IN1_R = 3;
constexpr std::array<int, 14> PHYS_TENSIX_COLS{1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};

std::vector<int> translated_cols(uint32_t gx) {
    std::vector<int> c;
    for (int x = 1; x <= 7; ++x) {
        c.push_back(x);
    }
    for (int x = 10; x < 10 + std::max<int>(0, gx - 7); ++x) {
        c.push_back(x);
    }
    c.resize(std::min<size_t>(c.size(), gx));
    return c;
}

MathFidelity fidelity(Fidelity f) {
    switch (f) {
        case Fidelity::LoFi: return MathFidelity::LoFi;
        case Fidelity::HiFi2: return MathFidelity::HiFi2;
        case Fidelity::HiFi4: return MathFidelity::HiFi4;
    }
    return MathFidelity::LoFi;
}

tt::DataFormat weight_format(WeightDtype d) {
    switch (d) {
        case WeightDtype::BF16: return tt::DataFormat::Float16_b;
        case WeightDtype::BF8: return tt::DataFormat::Bfp8_b;
        case WeightDtype::BF4: return tt::DataFormat::Bfp4_b;
        case WeightDtype::FP32: return tt::DataFormat::Float32;  // NAT-4
    }
    return tt::DataFormat::Invalid;
}

// (NAT7: tile_h: the CB's tiles are tile_h x 32, tt-metal's tiny tiles, as mm2d_program.cpp's cb; NAT8: tile_w: 32 x
// tile_w tiles, a 32x16-tile weight's in1 / output / partials CBs)
CBDescriptor cb(uint32_t total, const CoreRangeSet& cores, uint8_t index, tt::DataFormat fmt, uint32_t page,
                std::optional<uint32_t> tile_h = std::nullopt, std::optional<uint32_t> tile_w = std::nullopt) {
    CBDescriptor d;
    d.total_size = total;
    d.core_ranges = cores;
    CBFormatDescriptor f;
    f.buffer_index = index;
    f.data_format = fmt;
    f.page_size = page;
    if (tile_h.has_value() || tile_w.has_value()) {
        f.tile = TileDescriptor(tile_h.value_or(32), tile_w.value_or(32), false);
    }
    d.format_descriptors.push_back(f);
    return d;
}

}  // namespace

std::vector<int> phys_columns(int east_anchor, uint32_t gx) {
    std::set<int> missing;
    bool known = false;
    if (east_anchor == 6) {
        missing = {7, 14, 16};
        known = true;
    } else if (east_anchor == 7) {
        missing = {14, 15, 16};
        known = true;
    }
    if (known) {
        std::vector<int> good;
        for (int c : PHYS_TENSIX_COLS) {
            if (!missing.contains(c)) {
                good.push_back(c);
            }
        }
        if (good.size() == gx) {
            return good;
        }
    }
    if (0 <= east_anchor && east_anchor <= 7) {
        std::vector<int> west, east;
        for (int c : PHYS_TENSIX_COLS) {
            if (c < 9 && static_cast<int>(west.size()) < east_anchor) {
                west.push_back(c);
            }
        }
        for (int c : PHYS_TENSIX_COLS) {
            if (c > 9 && east.size() < std::max<size_t>(0, gx - west.size())) {
                east.push_back(c);
            }
        }
        if (west.size() + east.size() == gx) {
            west.insert(west.end(), east.begin(), east.end());
            return west;
        }
    }
    return translated_cols(gx);  // the standard translated map's own columns
}

std::optional<Placement> place_slices(const WeightLayout& w, const Automatmul1DProgramConfig& cfg) {
    const uint32_t Nt = w.Nt, pcn = cfg.pcn, gxg = cfg.geo_gx, gyg = cfg.geo_gy;
    const std::vector<int> px =
        cfg.phys_x.size() >= gxg ? std::vector<int>(cfg.phys_x.begin(), cfg.phys_x.begin() + gxg)
                                 : phys_columns(cfg.east_anchor, gxg);
    // HANG1-1 (DESIGN.md §2.68): die row y + 2 + oy for a sub-device view's row y (the near placement's hops); debug
    // hook 1D_SDOY=0 the earlier y + 2 (cost1d layout_impl, the same rule)
    const int oyr = debug::get_or("1D_SDOY", "1") != "0" ? int(w.oy) : 0;
    auto phys = [&](const Core& c) { return std::pair<int, int>{px[c.first], static_cast<int>(c.second) + 2 + oyr}; };
    const uint32_t n = cdiv(Nt, pcn);
    if (n > gxg * gyg) {
        return std::nullopt;
    }
    // weight segments (c0, width, bank) in column order
    std::vector<Strip> segs;
    for (const auto& s : w.strips) {
        if (s.w) {
            segs.push_back(s);
        }
    }
    std::stable_sort(segs.begin(), segs.end(), [](const Strip& a, const Strip& b) { return a.c0 < b.c0; });
    std::vector<uint32_t> major(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t n0 = i * pcn, n1 = std::min(Nt, (i + 1) * pcn);
        bool have = false;
        std::pair<uint32_t, int> best{};  // (width, -bank)
        for (const auto& s : segs) {
            const uint32_t lo = std::max(n0, s.c0), hi = std::min(n1, s.c0 + s.w);
            if (lo < hi) {
                const std::pair<uint32_t, int> k{hi - lo, -static_cast<int>(s.bank)};
                if (!have || k > best) {
                    best = k;
                    have = true;
                }
            }
        }
        major[i] = static_cast<uint32_t>(-best.second);
    }
    Placement out;
    if (cfg.place == Placement1D::Rows) {
        // HANG1 (DESIGN.md §4 FIT2-5, exabox 290810): each bank's die row taken in the view's rows (a sub-device view's
        // local row y is die row y + oy), clamped into the view, with one cursor per (row, side): two banks whose rows
        // clamp to the same view row share that row's cores instead of both taking its first ones. The earlier code
        // clamped the die row (no oy) and started every bank at its row's first core: on [2,2]-[9,7] banks 0 / 2 (west)
        // and 4 / 6 (east) all landed in view row 5, 8 of the 32 slices sat on a core another slice held (runtime args
        // overwritten, banks 0 / 4 never read) and the in0 sender waited for 31 receiver credits from 23 cores: a
        // deterministic hang. On a full die (gy 10, oy 0) each bank's row is its own on its side: unchanged.
        out.holder.assign(n, Core{UINT32_MAX, UINT32_MAX});
        std::map<std::pair<uint32_t, bool>, size_t> used;  // (view row, west) -> cores taken
        for (uint32_t b = 0; b < 8; ++b) {
            const auto [ex, ey] = bands::EP_NOC0[b];
            const uint32_t row = uint32_t(std::clamp<int>(ey - 2 - int(w.oy), 0, int(gyg) - 1));
            std::vector<Core> cores;
            for (uint32_t x = 0; x < gxg; ++x) {
                if ((phys({x, row}).first < 9) == (ex == 0)) {
                    cores.emplace_back(x, row);
                }
            }
            std::stable_sort(cores.begin(), cores.end(),
                             [&](const Core& a, const Core& c) { return -phys(a).first < -phys(c).first; });
            std::vector<uint32_t> mine;
            for (uint32_t i = 0; i < n; ++i) {
                if (major[i] == b) {
                    mine.push_back(i);
                }
            }
            size_t& k0 = used[{row, ex == 0}];
            if (k0 + mine.size() > cores.size()) {
                return std::nullopt;
            }
            for (size_t k = 0; k < mine.size(); ++k) {
                out.holder[mine[k]] = cores[k0 + k];
            }
            k0 += mine.size();
        }
        uint32_t mx = 0, my = 0;
        for (const auto& c : out.holder) {
            mx = std::max(mx, c.first);
            my = std::max(my, c.second);
        }
        out.bx = mx + 1;
        out.by = my + 1;
        out.sender = *std::max_element(out.holder.begin(), out.holder.end(), [](const Core& a, const Core& c) {
            return std::make_pair(a.second, a.first) < std::make_pair(c.second, c.first);
        });
        return out;
    }
    // core_layout: the bounding box of n cores, row-major
    const uint32_t gx = std::min(n, gxg), gy = cdiv(n, gx);
    std::vector<Core> box;
    for (uint32_t y = 0; y < gy; ++y) {
        for (uint32_t x = 0; x < gx; ++x) {
            box.emplace_back(x, y);
        }
    }
    std::vector<Core> work;
    if (cfg.corner) {
        work.assign(box.end() - n, box.end());
        out.sender = work.back();
    } else {
        work.assign(box.begin(), box.begin() + n);
        out.sender = work.front();
    }
    out.bx = gx;
    out.by = gy;
    if (cfg.place == Placement1D::Near) {
        auto hops0 = [](std::pair<int, int> s, std::pair<int, int> d) {
            return ((d.first - s.first) % 17 + 17) % 17 + ((d.second - s.second) % 12 + 12) % 12;
        };
        std::vector<std::tuple<int, uint32_t, uint32_t>> pairs;
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < work.size(); ++k) {
                pairs.emplace_back(hops0(bands::EP_NOC0[major[i]], phys(work[k])), i, k);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        out.holder.assign(n, Core{UINT32_MAX, UINT32_MAX});
        std::vector<bool> placed(n, false), taken(work.size(), false);
        for (const auto& [cst, i, k] : pairs) {
            if (!placed[i] && !taken[k]) {
                out.holder[i] = work[k];
                placed[i] = true;
                taken[k] = true;
            }
        }
    } else {
        out.holder = work;
    }
    return out;
}

Mode1DProgram build_1d_program(
    const WeightLayout& w,
    const Epilogue& epi,
    const CallIo& io,
    const std::vector<uint32_t>& w_accessor_ct,
    const Automatmul1DProgramConfig& cfg) {
    // PK (DESIGN.md 2.103): cfg.Mt counts the tensor's th-row tiles (Mtp); with cfg.pk the CBs and the compute hold
    // ceil(Mtp / pk) 32-row tiles (Mt)
    const uint32_t pk = cfg.pk, Mtp = cfg.Mt;
    const uint32_t Mt = pk ? (Mtp + pk - 1) / pk : Mtp, Kt = w.Kt, Nt = w.Nt, NF = w.Nt;
    const uint32_t pcn = cfg.pcn, ibw = cfg.ibw, sh = cfg.sub_h, sw = cfg.sub_w;
    const uint32_t nslot0 = cfg.nslot0, nslot1 = cfg.nslot1;
    TT_FATAL(!io.in_sharded && !io.out_sharded, "automatmul 1D: interleaved io only (its readers / writers walk banks)");
    TT_FATAL(Kt % ibw == 0 && Mt % sh == 0 && pcn % sw == 0, "automatmul 1D: inconsistent blocking");
    // TINY10 (NAT7's 1D, DESIGN.md 2.97): tt-metal's tiny tiles (th 8 / 16 rows): Mt counts th-row tiles; the
    // activation, output and partials CBs hold th x 32 tiles; the tt in0 sender reads th-row pages through its
    // TensorAccessor; matmul_block on whole subblocks (no mm_fast.h row loop); whole 64 B pages (bf16 / fp32); no
    // SwiGLU, transpose_a, bias, row-major output (Planner::tiny1d_ok)
    const uint32_t th = io.in_tile_h;
    TT_FATAL(th == 32 || ((th == 16 || th == 8) && cfg.in0_amm == (pk != 0) && !cfg.ded && !hw::is_pair(epi.act) &&
                          !epi.tra && !w.tr_tiles() && !epi.bias && !epi.rm),
             "automatmul 1D: {}-row tiles need the tt in0 sender (PK: the amm sender), no SwiGLU / transpose / bias / "
             "row-major output", th);
    // PK: the amm in0 sender stacks pk th-row pages of a K column into one 32-row tile (mm2d_in0_sender.cpp
    // AMM_IN0_PK), the compute runs the mm_fast.h row MOP on 32-row tiles (subblocks at least as wide as tall), the
    // NoC1 writer splits each 32-row output tile back into th-row pages (amm_out_r1.h AMM_OW_PK): a DRAM output
    TT_FATAL(pk == 0 || (th < 32 && pk == 32 / th && w.tw == 32 && sw >= sh && !io.out_l1 && !epi.ktf),
             "automatmul 1D: PK {} needs {}-row tiles, 32x32 weight tiles, sw >= sh, a DRAM output, no column offset",
             pk, th);
    const std::optional<uint32_t> tdesc = (th == 32 || pk) ? std::nullopt : std::optional<uint32_t>(th);
    const uint32_t thc = pk ? 32 : th;  // the CBs' tile rows
    // NAT8 (DESIGN §2.73): a 32x16-tile weight (w.tw 16): in1 CB pages of 32x16 tiles (DRAM-aligned, w.tb), output and
    // partials CBs in [32, 16] tiles; matmul_block (no mm_fast.h row loop); read tile by tile, no bias
    const uint32_t tw = w.tw;
    const std::optional<uint32_t> tile_w = tw == 32 ? std::nullopt : std::optional<uint32_t>(tw);
    TT_FATAL(tw == 32 || (tw == 16 && th == 32 && w.il && cfg.w_interleaved && !hw::is_pair(epi.act) && !w.tr_tiles()),
             "automatmul 1D: a 32x16-tile weight is read tile by tile with 32-row activation tiles, without SwiGLU or "
             "transposed tiles");
    const uint32_t otb = hw::out_tile_bytes(thc, epi.odt, tw);
    TT_FATAL(th == 32 || (hw::out_tile_bytes(th, epi.odt, tw) % 64 == 0 && hw::dt_tile_bytes(epi.idt, th) % 64 == 0),
             "automatmul 1D: {}-row tiles must be whole 64 B pages", th);
    const bool pair = hw::is_pair(epi.act);
    const uint32_t q = pair ? 2 : 1;
    TT_FATAL(q == 1 || (pcn % 2 == 0 && sw % 2 == 0 && Nt % 2 == 0), "automatmul 1D: SwiGLU needs even blocks");
    // NAT: a fused bias, as 2D's (mm2d_program): tt-metal's FUSE_BIAS read in the in1 kernel (SKIP_MCAST: each slice
    // core reads its own pcn bias tiles after the K loop, the last slice's beyond N skipped; permuted columns
    // (AMM_OUT_PERM_WB) through the same permutation), mm2d_compute's bias pass
    const bool bias = epi.bias;
    constexpr uint32_t CB_BIAS = 3, CB_BTMP = 8;
    TT_FATAL(!bias || !pair, "automatmul 1D: a fused bias needs no SwiGLU");
    const uint32_t NFo = NF / q, swo = sw / q, pcno = pcn / q;
    const uint32_t n = cdiv(Nt, pcn);
    const uint32_t nb = Kt / ibw;
    const bool l1acc_en = nb > 2;
    const auto plc = place_slices(w, cfg);
    TT_FATAL(plc.has_value(), "automatmul 1D: the slices do not fit the placement");
    const auto& holder = plc->holder;
    // HANG1 (DESIGN.md §4 FIT2-5): one slice per core, every slice core inside the view: a core holding two slices keeps
    // only the last one's runtime args and the in0 sender waits for credits from cores that do not exist (290810)
    TT_FATAL(std::set<Core>(holder.begin(), holder.end()).size() == n &&
                 std::all_of(holder.begin(), holder.end(), [&](const Core& c) { return c.first < w.gx && c.second < w.gy; }),
             "automatmul 1D: the placement puts two slices on one core or a slice outside the grid");
    const Core snd = plc->sender;
    const uint32_t gx = plc->bx, gy = plc->by;
    // FAB (DESIGN.md 2.41 item 4): the dedicated in0 sender: one core one row below the box's SE corner (outside the
    // box, not a slice); every slice core, the SE corner's too, is a receiver. Its RISCV_0 reads the activation whole on
    // NoC0 (in0d_rd.cpp), its RISCV_1 multicasts it into the box (in0d_mc.cpp): no NoC1 DRAM read on it
    const bool ded = cfg.ded;
    TT_FATAL(!ded || (cfg.in0_amm && !io.in_l1 && snd == Core(gx - 1, gy - 1) && gy < w.gy && cfg.place != Placement1D::Rows),
             "automatmul 1D: the dedicated in0 sender needs the amm sender, a DRAM activation, the SE corner and a free row");
    const Core dsnd{gx - 1, gy};
    std::vector<Core> work = holder;
    std::stable_sort(work.begin(), work.end(), [](const Core& a, const Core& b) {
        return std::make_pair(a.second, a.first) < std::make_pair(b.second, b.first);
    });
    TT_FATAL(n >= 2 && gx <= w.gx && gy <= w.gy, "automatmul 1D: n={} box {}x{}", n, gx, gy);
    auto noc0 = [&](const Core& c) {
        const auto& v = w.co.at(c);
        return std::array<uint32_t, 2>{v[0], v[1]};
    };
    std::vector<Core> box_cores;
    for (uint32_t y = 0; y < gy; ++y) {
        for (uint32_t x = 0; x < gx; ++x) {
            box_cores.emplace_back(x, y);
        }
    }
    if (ded) {  // FAB: the CBs and semaphores on the dedicated sender too (the same L1 layout as the box's cores)
        box_cores.push_back(dsnd);
    }
    const CoreRangeSet box = hw::rects_crs(box_cores);
    const CoreRangeSet work_crs = hw::rects_crs(work);
    std::vector<Core> recv;
    for (const auto& c : work) {
        if (ded || c != snd) {
            recv.push_back(c);
        }
    }
    const uint32_t last_bw = Nt - (n - 1) * pcn;
    const uint32_t last_nz_sb_w = cdiv(last_bw, sw);
    const uint32_t last_sb_w = last_bw % sw ? last_bw % sw : sw;
    const uint32_t skip_sub_addr = otb * (sw - last_sb_w) / q;
    const uint32_t skip_w = (sw * sh) * (pcn / sw - last_nz_sb_w) / q;

    // (FAB ded: n receivers, every box core a destination: the sender is outside the box)
    // (PK: ct 5, the sender's block rows, counts th-row pages; ct 6 the CB's 32-row tiles)
    std::vector<uint32_t> in0_s_ct{1, Kt, ibw, Mt * Kt, ibw, Mtp, Mt * ibw, 0, 0, 0, 0, 0, nb, 1, 1, SEM_IN0_S, SEM_IN0_R,
                                   ded ? n : n - 1, ded ? gx * gy : gx * gy - 1, Mt * Kt, 1, 1, 0, 0, 0, 1, 0, 0};
    // NAT-4 transpose_a: the activation is [K, M]: tile (m, k) at page k Mt + m (the tt sender's strides swap; compute
    // transposes each tile, AMM_IN0_TR)
    const bool tra = epi.tra;
    TT_FATAL(!tra || !cfg.in0_amm, "automatmul 1D: transpose_a needs the tt in0 sender");
    if (tra) {
        in0_s_ct[0] = Mt;
        in0_s_ct[1] = 1;
        in0_s_ct[2] = ibw * Mt;
        in0_s_ct[3] = Mt;
    }
    // NAT5 in0_column_offset: a is [.., M, ktf tiles]: tile (m, k) is page m ktf + koff + k (every in0 sender's /
    // reader's row stride, compile arg 1: tt_mm2d_in0_sender, mm2d_in0_sender, in0d_rd; the tt sender's next row block /
    // batch stride; start tile koff)
    const uint32_t koff = epi.ktf ? epi.koff : 0;
    TT_FATAL(!epi.ktf || (!tra && koff + Kt <= epi.ktf), "automatmul 1D: in0_column_offset outside the input");
    if (epi.ktf) {
        in0_s_ct[1] = epi.ktf;
        in0_s_ct[3] = Mt * epi.ktf;
        in0_s_ct[19] = Mt * epi.ktf;
    }
    const std::vector<uint32_t> in0_r_ct{ibw * Mt, nb, 1, 1, SEM_IN0_S, SEM_IN0_R, 1, 0};
    std::vector<uint32_t> in1_ct{1,      NF,      ibw * NF, pcn,      pcn,       ibw, pcn * ibw, nb,       1,  1,
                                 SEM_IN1_S, SEM_IN1_R, 0,  0,        Kt * NF,   1,   1,         0,        0,  1,
                                 NFo,    swo,     sh * NFo, pcno,     Mt * NFo,  swo, sh,        swo * sh, Mt * NFo,
                                 0,      0,       0,        0};
    in1_ct.insert(in1_ct.end(), w_accessor_ct.begin(), w_accessor_ct.end());
    in1_ct.insert(in1_ct.end(), {0, 0});
    in1_ct.insert(in1_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
    if (bias) {  // FUSE_BIAS: the bias tile stride along N (compile-time arg 29), then its accessor after the output's
        in1_ct[29] = 1;
        in1_ct.insert(in1_ct.end(), io.bias_accessor_ct.begin(), io.bias_accessor_ct.end());
    }
    const std::vector<uint32_t> comp_ct{ibw, Mt / sh, Mt * ibw, sh * ibw, pcn / sw, pcn * ibw, pcn, nb, 1,
                                        1,   sh,      sw,       sh * sw,  1,        Mt * pcn,  0,   0,  0};

    const uint32_t waddr = io.w_addr;
    std::vector<Strip> by_c0 = w.strips;
    std::stable_sort(by_c0.begin(), by_c0.end(), [](const Strip& a, const Strip& b) { return a.c0 < b.c0; });
    std::vector<std::vector<uint32_t>> segs;
    uint32_t maxseg = 0;
    const bool il = cfg.w_interleaved;  // tt-metal's interleaved read: the tensor accessor, natural output order
    TT_FATAL(!il || ((w.out_perm || w.il) && cfg.nslot1 <= 2), "automatmul 1D: interleaved reads need an in-place "
             "interleaved weight and nslot1 <= 2");
    TT_FATAL(il || !w.il, "automatmul 1D: this weight is read tile by tile (w_interleaved)");
    if (w.trb) {  // NAT: [N, K] storage: tile (k, n) is page n Kt + k (tt-metal's transpose_b index swap)
        in1_ct[0] = Kt;        // stride along N
        in1_ct[1] = 1;         // stride along K
        in1_ct[2] = ibw;       // next K block
    }
    for (uint32_t i = 0; i < n && !il; ++i) {
        const uint32_t n0 = i * pcn, n1 = std::min(Nt, (i + 1) * pcn);
        std::vector<uint32_t> seg{0};
        uint32_t tot = 0;
        for (const auto& s : by_c0) {
            const uint32_t lo = std::max(n0, s.c0), hi = std::min(n1, s.c0 + s.w);
            if (s.w && lo < hi) {
                seg.insert(seg.end(), {s.bank, waddr + (s.off_tiles + lo - s.c0) * w.tb,
                                       s.row_stride ? s.row_stride : s.w * w.tb, hi - lo});
                tot += hi - lo;
            }
        }
        TT_FATAL(tot == n1 - n0, "automatmul 1D: strip segments do not cover a slice");
        seg[0] = (seg.size() - 1) / 4;
        maxseg = std::max(maxseg, seg[0]);
        segs.push_back(std::move(seg));
    }
    hw::Defines in1_def{{"SKIP_MCAST", "1"}};
    // BLK (DESIGN.md 2.46): the [N, K] weight's K strips, q = ibw / 8 tiles per read (the price's cost1d::trb8_q)
    const uint32_t trb8 = cost1d::trb8_q(cost1d::trb8_weight(w), ibw, sw, w.tb);
    if (w.trb) {
        in1_def.emplace_back("AMM_IN1_COLREAD", "1");  // [N, K]: column-major tile order (consecutive banks)
        if (trb8) {
            TT_FATAL(il && sh == 1 && sw == 1, "automatmul 1D: the [N, K] K-strip read needs sw = 1");
            in1_def.emplace_back("AMM_IN1_TRB8", std::to_string(trb8));
        }
    }
    if (bias) {
        in1_def.emplace_back("FUSE_BIAS", "1");
    }
    if (!il) {
        in1_def.insert(in1_def.end(), {{"IN1_STRIPS", "1"}, {"IN1_MAXSEG", std::to_string(maxseg)},
                                       {"IN1_NSLOT", std::to_string(nslot1)}});
        // strip_vcmap: wstream's static request VC per bank (bank & 3), 2 bits per bank
        uint32_t vcmap = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            vcmap += (b & 3) << (2 * b);
        }
        in1_def.emplace_back("AMM_IN1_VCMAP", std::to_string(vcmap));
        if (w.kt8) {
            in1_def.emplace_back("IN1_KPERM", std::to_string(w.kt8));
            in1_def.emplace_back("IN1_KPERM_R", std::to_string(w.kr));
        }
        if (w.out_perm) {
            in1_def.emplace_back("AMM_OUT_PERM_WB", std::to_string(w.out_perm));
        }
    }
    in1_def.emplace_back("AMM_OUT_WFLUSH", "1");  // out_wflush() default
    // DOOR5 (DESIGN.md 2.94): the il tile read in chunks of at most il_cap() reads in flight (cost1d::il_cap; ILCF2
    // prices the chunks' round trips); the [N, K] reads (COLREAD / TRB8) keep their block-wide issue
    const uint32_t il_capv = (il && !w.trb && ibw * pcn > cost1d::il_cap()) ? cost1d::il_cap() : 0;
    if (il_capv) {
        in1_def.emplace_back("AMM_IL_CAP", std::to_string(il_capv));
    }
    const uint32_t o_dram = io.out_l1 ? 0 : 1;
    const bool wr_r1 = o_dram != 0;  // out_noc1(): DRAM outputs written on NoC1 by the in0 RISC
    hw::Defines ow_def;
    if (wr_r1) {
        in1_def.emplace_back("AMM_OUT_R1", "1");
        ow_def = {{"AMM_OW_NF", std::to_string(NFo)}, {"AMM_OW_SW", std::to_string(swo)},
                  {"AMM_OW_SH", std::to_string(sh)},  {"AMM_OW_TB", std::to_string(otb)},
                  {"AMM_OW_DRAM", std::to_string(o_dram)}};
        if (w.out_perm && !il) {  // N14: the interleaved read comes out in natural column order
            ow_def.emplace_back("AMM_OUT_PERM_WB", std::to_string(w.out_perm));
        }
        if (pk) {  // PK: the writer's th-row pages (amm_out_r1.h AMM_OW_PK)
            ow_def.insert(ow_def.end(), {{"AMM_OW_PK", std::to_string(pk)},
                                         {"AMM_OW_PKPB", std::to_string(hw::out_tile_bytes(th, epi.odt, tw))},
                                         {"AMM_OW_PKMT", std::to_string(Mtp)}});
        }
        if (out_posted()) {  // KRN (DESIGN.md 2.41): posted output pages, the writer's own fence (amm_ow_fence.h)
            ow_def.emplace_back("AMM_OUT_POSTED", "1");
            if (otb % 64 != 0 && debug::get_or("OW_A64", "1") != "0") {  // NAT15 (DESIGN.md 2.75): [32, 16] bf8 / bf4 pages: the fence's reads 64 B-aligned
                ow_def.emplace_back("AMM_OW_A64", "1");
            }
            if (cfg.fence_early && !epi.rm) {  // KRN7: the planner's per-program pick (DESIGN.md 2.41; NAT12b: not rm)
                ow_def.emplace_back("AMM_FENCE_EARLY", "1");
            }
        }
    }

    // NAT12b: a row-major output: compute's untilize pass into CB 11, the writer's row pages (amm_rm.h): the in0 RISC's
    // NoC1 writer (DRAM) or the in1 RISC's (L1)
    constexpr uint32_t CB_RM = 11;
    if (epi.rm) {
        TT_FATAL(io.out_rowb != 0 && !io.out_sharded && !hw::is_pair(epi.act),
                 "automatmul 1D: a row-major output needs an interleaved output, no SwiGLU");
        const hw::Defines rm_def{{"AMM_OUT_RM", std::to_string(CB_RM)},
                                 {"AMM_RM_M", std::to_string(io.M) + "u"},
                                 {"AMM_RM_N", std::to_string(io.out_n) + "u"},
                                 {"AMM_RM_E", epi.odt == Dt::FP32 ? "4u" : "2u"},
                                 {"AMM_RM_ROWB", std::to_string(io.out_rowb) + "u"},
                                 {"AMM_RM_DRAM", io.out_l1 ? "0" : "1"},
                                 {"AMM_RM_ROWS", std::to_string(Mt) + "u"},
                                 {"AMM_RM_W", std::to_string(pcno) + "u"}};
        (wr_r1 ? ow_def : in1_def).insert((wr_r1 ? ow_def : in1_def).end(), rm_def.begin(), rm_def.end());
        if (debug::get_or("RM_ROT", "1") == "0") {  // NAT19: the probe's A / B of the writer's bank rotation
            (wr_r1 ? ow_def : in1_def).emplace_back("AMM_RM_NOROT", "1");
        }
    }

    // ILNOC1 (DESIGN.md 2.33 round 12; default on since INT4, device A/Bs 272080 QB2 / 272081 Galaxy; debug hook
    // 1D_ILNOC1=0: off, the earlier program): on NoC0 the
    // responses of the two DRAM doors that share a row (one in the west DRAM column, banks 0-3, one in the east, 4-7)
    // cross each other's first link; each receiver core reads the other side's door of that pair on NoC1 from its
    // NoC1 RISC (in0r_il.cpp): west cores (physical x < 9) the east bank, east cores the west bank. The pair comes from
    // the die's runtime DRAM view through tt-metal's bank -> worker anchors (WeightLayout::readers, j = 0: the anchor
    // row of each bank's NoC0 endpoint); none (no row shared): the hook changes nothing.
    std::optional<std::pair<uint32_t, uint32_t>> xpair;
    // BLK (DESIGN.md 2.46): an [N, K] weight with TRB8's K strips reads its cross bank's strips on NoC1 as well
    if (il && (!w.trb || trb8) && w.batch == 1 && debug::get_or("1D_ILNOC1", "1") != "0") {
        std::map<uint32_t, uint32_t> row_of;
        if (std::all_of(w.bank_row.begin(), w.bank_row.end(), [](int32_t r) { return r >= 0; })) {
            // HRV2 (DESIGN.md 2.53): the die's bank rows, also on a sub-device view (whose readers are the
            // rectangle's only): the row-11 pair's crossing links are the die's whatever cores read them
            for (uint32_t b = 0; b < w.bank_row.size(); ++b) {
                row_of[b] = uint32_t(w.bank_row[b]);
            }
        } else {
            for (const auto& r : w.readers) {
                if (r[3] == 0) {
                    row_of[r[2]] = r[1];
                }
            }
        }
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        for (uint32_t bw = 0; bw < 4; ++bw) {
            for (uint32_t be = 4; be < 8; ++be) {
                if (row_of.count(bw) && row_of.count(be) && row_of[bw] == row_of[be]) {
                    pairs.emplace_back(bw, be);
                }
            }
        }
        if (pairs.size() == 1) {
            xpair = pairs[0];
        }
    }
    const std::vector<int> px_il =
        cfg.phys_x.size() >= cfg.geo_gx ? std::vector<int>(cfg.phys_x.begin(), cfg.phys_x.begin() + cfg.geo_gx)
                                        : phys_columns(cfg.east_anchor, cfg.geo_gx);
    auto il_xbank = [&](const Core& c) -> uint32_t {  // the bank this core reads on NoC1 (8: none)
        if (!xpair || c == snd) {
            return 8;
        }
        return px_il.at(c.first) < 9 ? xpair->second : xpair->first;
    };
    constexpr uint32_t IL_SEM = 4;  // 3 semaphores: the block count, the block address (RISCV_0), the NoC1 count
    // FAB: the dedicated sender's two L1 counters (blocks landed, blocks sent) after the program's other semaphores
    const uint32_t ded_sem = xpair ? IL_SEM + 3 : 4u;
    if (xpair) {
        in1_def.emplace_back("AMM_IL_NOC1", "1");
        in1_def.emplace_back("AMM_IL_SEM", std::to_string(IL_SEM));
    }

    Mode1DProgram out;
    std::map<Core, std::vector<uint32_t>> rt_s, rt_r, rt_1;
    const auto st = noc0({gx - 1, gy - 1}), en = noc0({0, 0});
    const Core msnd = ded ? dsnd : snd;  // the multicasting core
    rt_s[msnd] = {ded ? 0u : io.a_addr, koff, st[0], st[1], en[0], en[1], Mtp, 0};  // (PK: rows in th-row pages)
    if (!ded) {
        out.io_slots.push_back({0, snd, 0, 0, 0});
    }
    const auto sn = noc0(msnd);
    for (const auto& c : recv) {
        rt_r[c] = {sn[0], sn[1]};
    }
    uint32_t il_arg1 = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Core c = holder[i];
        std::vector<uint32_t> args{waddr, w.trb ? pcn * i * Kt : pcn * i, 0, 0, 0, 0, 0, io.out_addr, pcno * i};
        const std::vector<uint32_t> wpad =
            i == n - 1 ? std::vector<uint32_t>{last_bw, Mt / sh, sh, 0, pcn / sw, last_nz_sb_w, last_sb_w / q,
                                               skip_sub_addr, skip_w}
                       : std::vector<uint32_t>{pcn, Mt / sh, sh, 0, pcn / sw, pcn / sw, swo, 0, 0};
        args.insert(args.end(), wpad.begin(), wpad.end());
        // bias addr, bias start tile (NAT: FUSE_BIAS), N blocks inside the tensor
        args.insert(args.end(), {bias ? io.bias_addr : 0u, bias ? pcn * i : 0u, 1});
        if (xpair) {  // ILNOC1: runtime arg AMM_IL_ARG
            il_arg1 = args.size();
            args.push_back(il_xbank(c));
        }
        const uint32_t seg_base = args.size();
        if (!il) {
            args.insert(args.end(), segs[i].begin(), segs[i].end());
            args.resize(args.size() + 4 * maxseg - (segs[i].size() - 1), 0);
        }
        rt_1[c] = args;
        out.io_slots.push_back({1, c, 7, 2, 0});
        if (bias) {
            out.io_slots.push_back({1, c, 18, 3, 0});  // the bias address (io 3)
        }
        out.io_slots.push_back({1, c, 0, 1, 0});
        for (uint32_t s = 0; !il && s < segs[i][0]; ++s) {
            const uint32_t idx = seg_base + 1 + 4 * s + 1;
            out.io_slots.push_back({1, c, idx, 1, args[idx] - waddr});
        }
        if (wr_r1) {
            const std::vector<uint32_t> wa{io.out_addr, pcno * i, wpad[1], wpad[2], wpad[3],
                                           wpad[5],     wpad[6],  wpad[7], wpad[8]};
            if (!ded && c == snd) {
                auto& r = rt_s[c];
                r = {io.a_addr, koff, st[0], st[1], en[0], en[1], Mtp, 0};
                r.insert(r.end(), wa.begin(), wa.end());
                out.io_slots.push_back({0, c, 8, 2, 0});
            } else {
                auto& r = rt_r[c];
                r = {sn[0], sn[1]};
                r.insert(r.end(), wa.begin(), wa.end());
                out.io_slots.push_back({2, c, 2, 2, 0});
            }
        }
    }
    uint32_t il_arg_r = 0;
    if (xpair) {  // ILNOC1: each receiver's NoC1 reads (runtime args from AMM_IL_ARG of in0r_il.cpp)
        in1_def.emplace_back("AMM_IL_ARG", std::to_string(il_arg1));
        for (uint32_t i = 0; i < n; ++i) {
            const Core c = holder[i];
            if (!ded && c == snd) {
                continue;
            }
            auto& r = rt_r[c];
            il_arg_r = r.size();
            r.insert(r.end(), {il_xbank(c), waddr, w.trb ? pcn * i * Kt : pcn * i, i == n - 1 ? last_bw : pcn});
            out.io_slots.push_back({2, c, il_arg_r + 1, 1, 0});
        }
    }
    auto to_rt = [](const std::map<Core, std::vector<uint32_t>>& m) {
        KernelDescriptor::RuntimeArgs r;
        for (const auto& [c, v] : m) {
            r.emplace_back(CoreCoord{c.first, c.second}, v);
        }
        return r;
    };
    auto dm = [](DataMovementProcessor p, NOC nn) { return DataMovementConfigDescriptor{.processor = p, .noc = nn}; };
    const std::string kdir = io.kernel_dir;
    auto& pd = out.program;
    {
        KernelDescriptor k;
        k.kernel_source = kdir + (ded ? "/in0d_mc.cpp"
                                  : cfg.in0_amm ? (wr_r1 ? "/in0s_wr.cpp" : "/mm2d_in0_sender.cpp")
                                                : (wr_r1 ? "/in0s_tt_wr.cpp" : "/tt_mm2d_in0_sender.cpp"));
        k.core_ranges = hw::rects_crs({msnd});
        k.compile_time_args = in0_s_ct;
        if (cfg.in0_amm) {
            k.compile_time_args.push_back(io.in_l1 ? 0 : 1);
        } else {
            k.compile_time_args.insert(k.compile_time_args.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
            k.compile_time_args.insert(k.compile_time_args.end(), {0, 0, 0});
        }
        k.runtime_args = to_rt(rt_s);
        k.defines = {{"IN0_NSLOT", std::to_string(nslot0)}};
        if (pk) {  // PK: th-row pages stacked into 32-row tiles (mm2d_in0_sender.cpp)
            k.defines.emplace_back("AMM_IN0_PK", std::to_string(pk));
            k.defines.emplace_back("AMM_IN0_PKPB", std::to_string(hw::dt_tile_bytes(epi.idt, th)));
            // TINY15 (DESIGN.md 2.97 TINY15): debug hook TINY_PKK: p = the prefetch with two slots (AMM_IN0_PF2), s = the
            // bank-major stateful page issue (AMM_IN0_PKST); A / B only
            const std::string pkk = debug::get_or("TINY_PKK", "");
            if (pkk.find('p') != std::string::npos) {
                k.defines.emplace_back("AMM_IN0_PF2", "1");
            }
            if (pkk.find('s') != std::string::npos) {
                k.defines.emplace_back("AMM_IN0_PKST", "1");
            }
        }
        if (ded) {  // FAB: the multicaster writes no output
            k.defines.emplace_back("AMM_DED_SEM", std::to_string(ded_sem));
        } else {
            k.defines.insert(k.defines.end(), ow_def.begin(), ow_def.end());
        }
        k.named_compile_time_args = {{"cb_in0", 0}, {"cb_in0_sharded", 2}, {"cb_sparsity", 6}, {"num_active", 0}};
        if (wr_r1 && !ded) {
            k.named_compile_time_args.emplace_back("cb_out", 4);
        }
        k.config = dm(DataMovementProcessor::RISCV_1, NOC::NOC_1);
        pd.kernels.push_back(std::move(k));
    }
    {
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_in1_sender_writer.cpp";
        k.core_ranges = work_crs;
        k.compile_time_args = in1_ct;
        k.runtime_args = to_rt(rt_1);
        k.defines = in1_def;
        k.named_compile_time_args = {{"cb_in1", 1}, {"cb_bias", 3}, {"cb_out", 4}, {"cb_sparsity", 7}, {"num_active", 0}};
        k.config = dm(DataMovementProcessor::RISCV_0, NOC::NOC_0);
        pd.kernels.push_back(std::move(k));
    }
    {
        KernelDescriptor k;
        k.kernel_source = kdir + (xpair ? "/in0r_il.cpp" : (wr_r1 ? "/in0r_wr.cpp" : "/tt_mm2d_in0_receiver.cpp"));
        k.core_ranges = hw::rects_crs(recv);
        k.compile_time_args = in0_r_ct;
        k.runtime_args = to_rt(rt_r);
        k.defines = ow_def;
        k.named_compile_time_args = {{"cb_in0", 0}};
        if (xpair) {  // ILNOC1: the in1 accessor and block geometry; the semaphores and the runtime-arg base
            k.compile_time_args.insert(k.compile_time_args.end(), w_accessor_ct.begin(), w_accessor_ct.end());
            if (w.trb) {  // BLK: [N, K] K strips (in0r_il.cpp AMM_IL_TRB8)
                k.compile_time_args.insert(k.compile_time_args.end(), {1u, ibw, pcn, ibw, hw::NUM_BANKS});
                k.defines.emplace_back("AMM_IL_TRB8", std::to_string(trb8));
                k.defines.emplace_back("AMM_IL_KT", std::to_string(Kt));
            } else {
                k.compile_time_args.insert(k.compile_time_args.end(), {NF, ibw, pcn, ibw * NF, hw::NUM_BANKS});
            }
            k.defines.emplace_back("AMM_IL_SEM", std::to_string(IL_SEM));
            k.defines.emplace_back("AMM_IL_ARG", std::to_string(il_arg_r));
            // DBK (DESIGN.md 2.33 round 17): round 12's block order (0, the default); A / B arms, each needing a second
            // in0 slot: 1D_ILCRED=1 the credit before the cross reads' barrier (1), 1D_ILPOLL=1 one polling loop (2),
            // 1D_ILEVT=1 one event loop with no blocking wait (3)
            k.defines.emplace_back("AMM_IL_ORDER", std::to_string(il_order(nslot0)));
            if (il_capv) {  // DOOR5: the cross reads in the same chunks
                k.defines.emplace_back("AMM_IL_CAP", std::to_string(il_capv));
            }
            if (wr_r1) {
                k.defines.emplace_back("AMM_OUT_R1", "1");
            }
            k.named_compile_time_args.emplace_back("cb_in1", 1);
        }
        if (wr_r1) {
            k.named_compile_time_args.emplace_back("cb_out", 4);
        }
        k.config = dm(DataMovementProcessor::RISCV_1, NOC::NOC_1);
        pd.kernels.push_back(std::move(k));
    }
    {
        ComputeConfigDescriptor cc;
        cc.math_fidelity = fidelity(w.fidelity);
        const bool d32 = hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7
        cc.fp32_dest_acc_en = d32;
        cc.dst_full_sync_en = false;
        cc.math_approx_mode = false;
        cc.unpack_to_dest_mode.assign(64, UnpackToDestMode::Default);
        if (d32) {
            cc.unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
        }
        KernelDescriptor k;
        k.kernel_source = kdir + "/mm2d_compute.cpp";
        k.core_ranges = work_crs;
        k.compile_time_args = comp_ct;
        if (d32) {  // ISR-7: only with the fp32 Dst
            k.defines = {{"FP32_DEST_ACC_EN", "1"}};
        }
        if (l1acc_en) {
            k.defines.emplace_back("PACKER_L1_ACC", "1");
        }
        if (debug::get("SKIPMM") == std::optional<std::string>("1")) {
            k.defines.emplace_back("AMM_SKIP_MM", "1");  // experiment (AMM_DEBUG=SKIPMM=1): data movement and packing only
        }
        if (w.tr_tiles()) {  // NWT R2: [N, K] or transposed-tile storage: matmul_block (no row loop)
            k.defines.emplace_back("AMM_IN1_TR", "1");
            if (trb8) {  // BLK: the in1 block column-major and K-permuted (the reader's AMM_IN1_TRB8 placement)
                k.defines.emplace_back("AMM_IN1_TRB8", std::to_string(trb8));
            }
        } else if (thc == 32 && tw == 32) {  // (NAT7: tiny tiles; NAT8: the row MOP is 32x32-only: matmul_block)
            k.defines.emplace_back("AMM_FAST_MM", "1");
            if (pk == 4) {  // PK: the row MOP's SrcB walk over four stacked 8-row pages (mm_fast.h)
                k.defines.emplace_back("AMM_IN0_PK", "4");
            }
        }
        if (tra) {
            k.defines.emplace_back("AMM_IN0_TR", "1");  // NAT-4: the in0 transpose pass (cb 0 -> cb 10)
            if (tw != 32 && debug::get_or("TR_TDIM", "1") != "0") {  // NAT15 (DESIGN.md 2.75): the pass packs 4-face in0 tiles between 2-face partials packs
                k.defines.emplace_back("AMM_TR_TDIM", "1");
            }
        }
        if (bias) {
            k.defines.emplace_back("AMM_BIAS", std::to_string(CB_BTMP));  // the bias pass's fp32 scratch CB
        }
        // NAT8: a [32, 16] output tile is Dst faces 0-1: act_half's 16-row form covers it (as mm2d_program.cpp)
        const auto ad = hw::act_defines(epi.act, tw == 32 ? 0 : hw::act_half_t16(epi.act), epi.odt);
        k.defines.insert(k.defines.end(), ad.begin(), ad.end());
        if (epi.rm) {
            k.defines.emplace_back("AMM_OUT_RM", std::to_string(CB_RM));  // NAT12b / NAT19: the untilize per subblock row
            if (epi.odt == Dt::BF16) {
                k.defines.emplace_back("AMM_RM_FAST", "1");  // NAT19: tt-metal's fast untilize (bf16; contiguous rows)
            }
        }
        k.named_compile_time_args = {{"cb_in0", 0},       {"cb_in1", 1}, {"cb_bias", 3},         {"cb_out", 4},
                                     {"cb_intermed0", 5}, {"cb_in0_transposed", 10}, {"bias_ntiles", pcn}};
        k.config = cc;
        pd.kernels.push_back(std::move(k));
    }
    const tt::DataFormat out_fmt = hw::dt_format(epi.odt);
    const uint32_t in0_tb = hw::dt_tile_bytes(epi.idt, thc);  // the activation's dtype (NAT) and tile height (TINY10)
    pd.cbs.push_back(cb(Mt * ibw * nslot0 * in0_tb, box, 0, hw::dt_format(epi.idt), in0_tb, tdesc));
    pd.cbs.push_back(cb(pcn * ibw * nslot1 * w.tb, box, 1, weight_format(w.wdtype), w.tb, std::nullopt, tile_w));
    // (NAT19: a row-major output: CB 4 holds one subblock row, untilized into CB_RM, the block, never refilled)
    pd.cbs.push_back(cb((epi.rm ? sh * pcno : Mt * pcno) * otb, box, 4, out_fmt, otb, tdesc, tile_w));
    if (epi.rm) {
        pd.cbs.push_back(cb(Mt * pcno * otb, box, CB_RM, out_fmt, otb));
    }
    // ISR-7: the partials in the Dst's format; INT: a fused bias's scratch (NAT) too (a bf16 Dst packs bf16 tiles)
    const bool d32 = hw::dst_fp32(w.dst_fp32, epi.fp32_out());
    const uint32_t ptb = hw::part_tile_bytes(thc, d32) * tw / 32;  // (NAT8: [th, tw] partials tiles)
    const tt::DataFormat pfmt = d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    pd.cbs.push_back(cb(Mt * pcn * ptb, box, 5, pfmt, ptb, tdesc, tile_w));
    if (tra) {  // NAT-4: the transposed in0 block
        pd.cbs.push_back(cb(Mt * ibw * in0_tb, box, 10, hw::dt_format(epi.idt), in0_tb));
    }
    if (bias) {
        const uint32_t btb = hw::dt_tile_bytes(epi.bdt, th) * tw / 32;  // NAT: the bias's dtype (TINY2: th rows; NAT8: [32, tw])
        pd.cbs.push_back(cb(pcn * btb, box, CB_BIAS, hw::dt_format(epi.bdt), btb, tdesc, tile_w));
        pd.cbs.push_back(cb(sh * sw * ptb, box, CB_BTMP, pfmt, ptb, tdesc, tile_w));
    }
    if (ded) {  // FAB: the dedicated sender's reader (RISCV_0, NoC0), kernel index 4
        KernelDescriptor k;
        k.kernel_source = kdir + "/in0d_rd.cpp";
        k.core_ranges = hw::rects_crs({dsnd});
        k.compile_time_args = in0_s_ct;
        k.compile_time_args.push_back(1);  // IN0_DRAM (ct 28)
        std::map<Core, std::vector<uint32_t>> rt_d;
        rt_d[dsnd] = {io.a_addr, koff, st[0], st[1], en[0], en[1], Mt, 0};
        k.runtime_args = to_rt(rt_d);
        k.defines = {{"IN0_NSLOT", std::to_string(nslot0)}, {"AMM_DED_SEM", std::to_string(ded_sem)}};
        k.named_compile_time_args = {{"cb_in0", 0}};
        k.config = dm(DataMovementProcessor::RISCV_0, NOC::NOC_0);
        out.io_slots.push_back({uint32_t(pd.kernels.size()), dsnd, 0, 0, 0});
        pd.kernels.push_back(std::move(k));
    }
    for (uint32_t i = 0; i < ded_sem + (ded ? 2u : 0u); ++i) {
        SemaphoreDescriptor s;
        s.id = i;
        s.core_ranges = box;
        s.initial_value = 0;
        pd.semaphores.push_back(s);
    }
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::mode1d
