// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Port of _rowsmode.shape / _grid_rects / program. Kernels: astream_out.cpp (a one-member band per core), wdist.cpp
// (one weight sender per grid rectangle, resident weight), compute.cpp (one binary per row count).

#include "rows_program.hpp"

#include <algorithm>
#include <map>
#include <set>

#include <tt_stl/assert.hpp>

#include "../amm_debug.hpp"
#include "../amm_hw.hpp"
#include "../amm_lock_scheme.hpp"
#include "../bands/bands_geometry.hpp"

namespace ttnn::experimental::prim::automatmul::rows {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t ROWS_L1 = 1400 * 1024;
constexpr uint32_t W_SENDERS = 2;
constexpr uint32_t SEM_AV0 = 3, SEM_AC = 2, SEM_W0 = 8, S_MAX_AST = 4;
constexpr uint32_t ROWS_N1 = 2;
constexpr uint32_t cb_in0 = 0, cb_in1 = 1, cb_out = 16, cb_part = 24, cb_recv = 25, cb_cnt = 30;
constexpr uint32_t cb_bias = 5;  // NAT5: the fused row bias (Nt tiles, every computing core; as BANDS's)
// NAT17 / NAT19 (NAT13-2, DESIGN.md "Row-major output"): a row-major output: compute.cpp untilizes cb_out into CB_RM
// (two tile rows of the core's width; amm_rm.h untilize_rows) after the last pack; astream_out writes its rows as row
// pages (amm_rm.h; posted through the fence on DRAM, never fence-early; a row flushed before its pop: AMM_RM_RING)
constexpr uint32_t CB_RM = 11;
hw::Defines rm_defines(const CallIo& io, Dt odt) {
    hw::Defines d{{"AMM_OUT_RM", std::to_string(CB_RM)},
            {"AMM_RM_M", std::to_string(io.M) + "u"},
            {"AMM_RM_N", std::to_string(io.out_n) + "u"},
            {"AMM_RM_E", odt == Dt::FP32 ? "4u" : "2u"},
            {"AMM_RM_ROWB", std::to_string(io.out_rowb) + "u"},
            {"AMM_RM_DRAM", io.out_l1 ? "0" : "1"},
            {"AMM_RM_RING", "1"}};
    if (debug::get_or("RM_ROT", "1") == "0") {  // NAT19: the probe's A / B of the writer's bank rotation (amm_rm.h)
        d.emplace_back("AMM_RM_NOROT", "1");
    }
    return d;
}

}  // namespace

std::vector<GridRect> grid_rects(const WeightLayout& w) {
    std::vector<uint32_t> cols(w.gx);
    for (uint32_t x = 0; x < w.gx; ++x) {
        cols[x] = x;
    }
    std::stable_sort(cols.begin(), cols.end(), [&](uint32_t a, uint32_t b) {
        return w.co.at({a, 0})[0] < w.co.at({b, 0})[0];
    });
    std::vector<std::vector<uint32_t>> runs;
    for (auto x : cols) {
        if (!runs.empty() && w.co.at({x, 0})[0] == w.co.at({runs.back().back(), 0})[0] + 1) {
            runs.back().push_back(x);
        } else {
            runs.push_back({x});
        }
    }
    std::vector<GridRect> out;
    for (const auto& run : runs) {
        GridRect r{UINT32_MAX, UINT32_MAX, 0, 0, {}};
        for (auto x : run) {
            for (uint32_t y = 0; y < w.gy; ++y) {
                r.cores.emplace_back(x, y);
                const auto& v = w.co.at({x, y});
                r.x0 = std::min(r.x0, v[0]);
                r.y0 = std::min(r.y0, v[1]);
                r.x1 = std::max(r.x1, v[0]);
                r.y1 = std::max(r.y1, v[1]);
            }
        }
        out.push_back(std::move(r));
    }
    return out;
}

namespace {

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

CBDescriptor cb(uint32_t total, const CoreRangeSet& cores, uint8_t index, tt::DataFormat fmt, uint32_t page,
                std::optional<uint32_t> tile_h) {
    CBDescriptor d;
    d.total_size = total;
    d.core_ranges = cores;
    CBFormatDescriptor f;
    f.buffer_index = index;
    f.data_format = fmt;
    f.page_size = page;
    if (tile_h.has_value()) {
        f.tile = TileDescriptor(*tile_h, 32, false);
    }
    d.format_descriptors.push_back(f);
    return d;
}

}  // namespace

std::optional<RowsShape> shape(const WeightLayout& w, const Epilogue& epi, uint32_t M, std::optional<uint32_t> cb_room) {
    const uint32_t th = 32;
    const uint32_t Mt = (M + 31) / 32, Kt = w.Kt, Nt = w.Nt;
    const uint32_t C = w.gx * w.gy;
    if (Mt < C) {
        return std::nullopt;
    }
    const uint32_t U = Mt * (32 / th);
    const uint32_t q = U / C, r = U % C;
    const uint32_t mr = q + (r ? 1 : 0);
    const uint32_t act_tb = hw::dt_tile_bytes(epi.idt, th);  // the activation's dtype (NAT)
    uint32_t kb = 0;
    for (auto d : hw::divisors(Kt)) {
        if (d * Nt * w.tb <= 98304 && d * mr * act_tb <= 32768) {
            kb = std::max(kb, d);
        }
    }
    if (kb == 0) {
        kb = 1;
    }
    const uint32_t NB = Kt / kb;
    const bool spill = mr * Nt > 8;
    const uint32_t w_b = Kt * Nt * w.tb;
    const uint32_t out_b = static_cast<uint32_t>(mr * Nt * th * 64 * hw::out_scale(epi.act, epi.odt));
    // NAT5: a fused bias adds the partials (every output tile of the core) to the bias row after all of K, as BANDS
    const bool bias = epi.bias && !hw::is_pair(epi.act);
    const uint32_t part_b = ((spill || bias) ? mr * Nt : 1) * th * 128;
    const uint32_t bias_b = bias ? Nt * hw::dt_tile_bytes(epi.bdt, 32) + 16 : 0;  // (+ its count word)
    std::vector<uint32_t> depths{NB};
    for (uint32_t d : {8u, 6u, 4u, 3u}) {
        if (d < NB) {
            depths.push_back(d);
        }
    }
    const uint32_t budget = cb_room.has_value() ? std::min(ROWS_L1, *cb_room) : ROWS_L1;
    for (auto Da : depths) {
        uint32_t kcb = 1;
        if (spill) {
            for (auto c : hw::divisors(NB)) {
                if (c * kb <= 32 && (Da >= NB || (c + 1 <= Da && Da % c == 0))) {
                    kcb = std::max(kcb, c);
                }
            }
        }
        // (NAT17: + a row-major output's CB, two tile rows of Nt tiles)
        const uint32_t rm_b = epi.rm ? std::min<uint32_t>(2, mr) * Nt * th * 64 * uint32_t(hw::out_scale(epi.act, epi.odt)) : 0;
        const uint32_t need = w_b + Da * kb * mr * act_tb + out_b + part_b + bias_b + NB * 16 + rm_b;
        if (need <= budget) {
            if (Da < NB) {
                return std::nullopt;  // resident activation only
            }
            return RowsShape{Mt, q, r, mr, C, kb, NB, std::min(Da, NB), kcb, need, std::min(W_SENDERS, NB), spill};
        }
    }
    return std::nullopt;
}

RowsProgram build_rows_program(
    const WeightLayout& w, const Epilogue& epi, const CallIo& io, const AutomatmulRowsProgramConfig& cfg) {
    const uint32_t th = 32;
    const auto shp = shape(w, epi, io.M, io.cb_room);
    TT_FATAL(shp.has_value(), "automatmul ROWS: no shape for M={}", io.M);
    TT_FATAL(!io.in_sharded && !io.out_sharded, "automatmul ROWS: interleaved io only (its readers / writers walk banks)");
    const auto& sh = *shp;
    const uint32_t Kt = w.Kt, Nt = w.Nt, kb = sh.kb, NB = sh.NB, Da = sh.Da, mr = sh.mr, KCB = sh.KCB;
    const uint32_t gx = w.gx, gy = w.gy;
    std::vector<Core> cores;
    for (uint32_t y = 0; y < gy; ++y) {
        for (uint32_t x = 0; x < gx; ++x) {
            cores.emplace_back(x, y);
        }
    }
    const CoreRangeSet everyone = hw::rects_crs(cores);
    const uint32_t act_tb = hw::dt_tile_bytes(epi.idt, th);
    const bool pair = hw::is_pair(epi.act);
    const uint32_t out_Nt = pair ? Nt / 2 : Nt;
    // extra rows to the cores that read the activation fastest (the two east-most NoC columns, then bottom rows)
    std::set<uint32_t> nxs;
    for (const auto& c : cores) {
        nxs.insert(w.co.at(c)[0]);
    }
    std::vector<uint32_t> nx(nxs.begin(), nxs.end());
    const std::set<uint32_t> east(nx.end() - std::min<size_t>(2, nx.size()), nx.end());
    std::vector<Core> order = cores;
    std::stable_sort(order.begin(), order.end(), [&](const Core& a, const Core& b) {
        const auto& va = w.co.at(a);
        const auto& vb = w.co.at(b);
        return std::make_tuple(!east.contains(va[0]), -int64_t(va[1]), -int64_t(va[0])) <
               std::make_tuple(!east.contains(vb[0]), -int64_t(vb[1]), -int64_t(vb[0]));
    });
    const std::set<Core> extra(order.begin(), order.begin() + sh.r);
    std::map<Core, std::pair<uint32_t, uint32_t>> rows;
    std::vector<std::pair<uint32_t, std::vector<Core>>> groups;  // row count -> cores, first-seen order
    uint32_t mt0 = 0;
    for (const auto& c : cores) {
        const uint32_t n = sh.q + (extra.contains(c) ? 1 : 0);
        rows[c] = {mt0, n};
        mt0 += n;
        auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.first == n; });
        if (it == groups.end()) {
            groups.push_back({n, {c}});
        } else {
            it->second.push_back(c);
        }
    }
    RowsProgram out;
    auto& pd = out.program;
    const uint32_t otb = hw::out_tile_bytes(th, epi.odt);
    pd.cbs.push_back(cb(NB * kb * mr * act_tb, everyone, cb_in0, hw::dt_format(epi.idt), act_tb, th));
    pd.cbs.push_back(cb(mr * out_Nt * otb, everyone, cb_out, hw::dt_format(epi.odt), otb, th));
    if (epi.rm) {  // NAT17 (NAT13-2): two tile rows of the row-major block (the writer flushes a row before its pop)
        TT_FATAL(th == 32 && !pair && io.out_rowb != 0 && !io.out_sharded,
                 "automatmul ROWS: a row-major output needs 32-row tiles, an interleaved output, no SwiGLU");
        pd.cbs.push_back(cb(std::min<uint32_t>(2, mr) * out_Nt * otb, everyone, CB_RM, hw::dt_format(epi.odt), otb, th));
    }
    const bool d32 = hw::dst_fp32(w.dst_fp32, epi.fp32_out());  // ISR-7: the partials in the Dst's format
    const uint32_t ptb = hw::part_tile_bytes(th, d32);
    const bool bias = epi.bias;
    TT_FATAL(!(bias && pair), "automatmul ROWS: a fused bias needs no SwiGLU");
    pd.cbs.push_back(cb(((sh.spill || bias) ? mr * Nt : 1) * ptb, everyone, cb_part,
                        d32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b, ptb, th));
    if (bias) {  // NAT5: the bias tiles of every output column, distributed with the weight (wdist.cpp AMM_BIAS)
        const uint32_t btb = hw::dt_tile_bytes(epi.bdt, 32);
        pd.cbs.push_back(cb(Nt * btb, everyone, cb_bias, hw::dt_format(epi.bdt), btb, th));
    }
    pd.cbs.push_back(cb(Kt * Nt * w.tb, everyone, cb_in1, weight_format(w.wdtype), w.tb, std::nullopt));
    auto xy = [&](const Core& c) {
        const auto& v = w.co.at(c);
        return (v[0] << 16) | v[1];
    };
    std::map<Core, std::vector<uint32_t>> a_rt;
    for (const auto& c : cores) {
        const auto [m0, n] = rows[c];
        const uint32_t G = bands::chunk_blocks(NB, Da, std::max<uint32_t>(n, 1) * kb * act_tb, 32768);
        std::vector<uint32_t> a{n ? 1u : 0u, io.a_addr, io.out_addr, NB, kb, n, m0, 1, 0, xy(c), 0, 0, 0};
        a.resize(23, 0);
        a.insert(a.end(), {0, 0, 0, Nt, 1, G, 0, xy(c), 0, 0, n});
        a_rt[c] = a;
    }
    const uint32_t in_dram = io.in_l1 ? 0 : 1;
    // NAT5 in0_column_offset: Kt_in (compile arg 2) is the wider activation's width, AMM_IN_KOFF the window's start
    TT_FATAL(!epi.ktf || w.kt8 == 0, "automatmul ROWS: in0_column_offset needs natural K order");
    std::vector<uint32_t> a_ct{cb_in0, cb_out, epi.ktf ? epi.ktf : Kt, out_Nt, Da, SEM_AV0, SEM_AC, 0, 0, in_dram, w.kt8, w.kr};
    a_ct.insert(a_ct.end(), io.a_accessor_ct.begin(), io.a_accessor_ct.end());
    a_ct.insert(a_ct.end(), io.out_accessor_ct.begin(), io.out_accessor_ct.end());
    a_ct.insert(a_ct.end(), {cb_part, cb_recv, SEM_AV0 + S_MAX_AST});
    std::set<uint32_t> nys;
    for (const auto& c : cores) {
        nys.insert(w.co.at(c)[1]);
    }
    std::vector<uint32_t> ny(nys.begin(), nys.end());
    const std::set<uint32_t> top_y(ny.begin(), ny.begin() + std::min<size_t>(ROWS_N1, ny.size()));
    std::set<Core> top, rest;
    for (const auto& c : cores) {
        (top_y.contains(w.co.at(c)[1]) ? top : rest).insert(c);
    }
    struct Part {
        std::set<Core> cores;
        NOC anoc, wnoc;
    };
    std::vector<Part> parts;
    if (!rest.empty()) {
        parts.push_back({rest, NOC::NOC_0, NOC::NOC_1});
    }
    if (!top.empty()) {
        parts.push_back({top, NOC::NOC_1, NOC::NOC_0});
    }
    // weight distribution
    const auto rects = grid_rects(w);
    std::vector<Strip> strips;
    for (const auto& s : w.live()) {
        if (s.w > 0) {
            strips.push_back(s);
        }
    }
    std::map<Core, uint32_t> side_of;
    for (uint32_t i = 0; i < rects.size(); ++i) {
        for (const auto& c : rects[i].cores) {
            side_of[c] = i;
        }
    }
    std::map<uint32_t, Core> senders;
    for (uint32_t i = 0; i < rects.size(); ++i) {
        bool have = false;
        std::tuple<uint32_t, Core> best{};
        for (const auto& c : rects[i].cores) {
            if (top.contains(c)) {
                continue;
            }
            const auto& v = w.co.at(c);
            const std::tuple<uint32_t, Core> key{
                bands::mc_route_hops({v[0], v[1]}, {rects[i].x0, rects[i].y0, rects[i].x1, rects[i].y1}, true), c};
            if (!have || key < best) {
                best = key;
                have = true;
            }
        }
        TT_FATAL(have, "automatmul ROWS: no weight sender for rectangle {}", i);
        senders[i] = std::get<1>(best);
    }
    const uint32_t waddr = io.w_addr;
    std::vector<uint32_t> st_args;
    for (const auto& st : strips) {
        st_args.insert(st_args.end(), {st.bank, waddr + st.off_tiles * w.tb, st.w, st.c0,
                                       st.row_stride ? st.row_stride : st.w * w.tb});
    }
    std::map<Core, std::vector<uint32_t>> w_rt;
    for (const auto& c : cores) {
        const uint32_t i = side_of.at(c);
        const auto& r = rects[i];
        const bool snd = senders.at(i) == c;
        std::vector<uint32_t> a{snd ? 1u : 0u, i};
        if (snd) {
            a.insert(a.end(), {r.x1, r.y1, r.x0, r.y0, static_cast<uint32_t>(r.cores.size() - 1)});
        } else {
            a.insert(a.end(), 5, 0);
        }
        a.insert(a.end(), st_args.begin(), st_args.end());
        if (bias) {
            a.push_back(snd ? io.bias_addr : 0u);  // NAT5: wdist.cpp runtime arg 7 + 5 NS (the sender reads the bias)
        }
        w_rt[c] = a;
    }
    // (NAT5: one more count word, the bias's, after the NB blocks')
    pd.cbs.push_back(cb((NB + (bias ? 1 : 0)) * 16, everyone, cb_cnt, tt::DataFormat::UInt32, 16, std::nullopt));
    const std::string kdir = io.kernel_dir;
    auto subset = [](const std::map<Core, std::vector<uint32_t>>& m, const std::set<Core>& cs) {
        KernelDescriptor::RuntimeArgs r;
        for (const auto& c : cs) {
            r.emplace_back(CoreCoord{c.first, c.second}, m.at(c));
        }
        return r;
    };
    auto sorted_cores = [](const std::set<Core>& cs) { return std::vector<Core>(cs.begin(), cs.end()); };
    for (const auto& p : parts) {  // wdist, one per part
        KernelDescriptor k;
        k.kernel_source = kdir + "/wdist.cpp";
        k.core_ranges = hw::rects_crs(sorted_cores(p.cores));
        k.compile_time_args = {cb_in1, w.tb, Nt, kb, NB, SEM_W0, static_cast<uint32_t>(strips.size()), cb_cnt,
                               cfg.wdist_ra};
        if (bias) {  // NAT5: the bias's TensorAccessor (compile args 9..); its pages through the output permutation
            k.compile_time_args.insert(k.compile_time_args.end(), io.bias_accessor_ct.begin(),
                                       io.bias_accessor_ct.end());
            k.defines.emplace_back("AMM_BIAS", std::to_string(cb_bias));
            if (w.out_perm) {
                k.defines.emplace_back("AMM_OUT_PERM_WB", std::to_string(w.out_perm));
            }
        }
        k.runtime_args = subset(w_rt, p.cores);
        k.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = p.wnoc};
        pd.kernels.push_back(std::move(k));
    }
    for (const auto& p : parts) {  // astream_out, one per part
        KernelDescriptor k;
        k.kernel_source = kdir + "/astream_out.cpp";
        k.core_ranges = hw::rects_crs(sorted_cores(p.cores));
        k.compile_time_args = a_ct;
        k.runtime_args = subset(a_rt, p.cores);
        if (w.out_perm) {
            k.defines.emplace_back("AMM_OUT_PERM_WB", std::to_string(w.out_perm));
        }
        if (pair) {
            k.defines.emplace_back("AMM_OUT_PAIR", "1");
        }
        k.defines.emplace_back("ACT_RA", std::to_string(cfg.act_ra));
        if (epi.ktf) {
            k.defines.emplace_back("AMM_IN_KOFF", std::to_string(epi.koff));  // NAT5
        }
        if (!io.out_l1 && !io.out_sharded && out_posted()) {  // KRN (DESIGN.md 2.41): posted output, own fence
            k.defines.emplace_back("AMM_OUT_POSTED", "1");
            if (fence_early_astream() && !epi.rm) {  // KRN7: ROWS keeps the flush-first fence by default (DESIGN.md 2.41)
                k.defines.emplace_back("AMM_FENCE_EARLY", "1");
            }
        }
        if (epi.rm) {  // NAT17 (NAT13-2)
            const auto rd = rm_defines(io, epi.odt);
            k.defines.insert(k.defines.end(), rd.begin(), rd.end());
        }
        k.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = p.anoc};
        pd.kernels.push_back(std::move(k));
    }
    ComputeConfigDescriptor cc;
    cc.math_fidelity = fidelity(w.fidelity);
    cc.fp32_dest_acc_en = d32;
    cc.dst_full_sync_en = true;
    cc.math_approx_mode = false;
    cc.unpack_to_dest_mode.assign(64, UnpackToDestMode::Default);
    if (d32) {
        cc.unpack_to_dest_mode[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (epi.fp32_out() && !bias) {  // (a fused bias unpacks the partials to SrcA for the add, as BANDS)
        cc.unpack_to_dest_mode[cb_part] = UnpackToDestMode::UnpackToDestFp32;
    }
    for (const auto& [n, cs] : groups) {
        if (n == 0) {
            continue;
        }
        const bool spill = n * Nt > 8;
        uint32_t sbw = 1;
        for (auto d : hw::divisors(Nt)) {
            if (d <= 8) {
                sbw = std::max(sbw, d);
            }
        }
        uint32_t sbh = n;
        if (spill) {
            sbh = 1;
            for (auto d : hw::divisors(n)) {
                if (d * sbw <= 8 && d <= sbw) {
                    sbh = std::max(sbh, d);
                }
            }
        }
        const uint32_t sbw_ = spill ? sbw : Nt;
        KernelDescriptor k;
        k.kernel_source = kdir + "/compute.cpp";
        k.core_ranges = hw::rects_crs(cs);
        k.compile_time_args = {cb_in0, cb_in1, cb_out, cb_part, n, Nt, kb, NB, sbh, sbw_, spill ? 1u : 0u,
                               spill ? KCB : 1u, Da >= NB ? 1u : 0u, 1, 0, Nt, sbh, sbw_, cb_recv};
        // NWT R2: transposed-tile storage: each in1 tile transposed in the unpacker (matmul_block, no row loop)
        k.defines = w.tr_tiles() ? hw::Defines{{"AMM_IN1_TR", "1"}} : hw::fast_mm_defines(th);
        const auto ad = hw::act_defines(epi.act, 0, epi.odt);
        k.defines.insert(k.defines.end(), ad.begin(), ad.end());
        if (bias) {
            k.defines.emplace_back("AMM_BIAS", std::to_string(cb_bias));
        }
        if (epi.rm) {
            k.defines.emplace_back("AMM_OUT_RM", std::to_string(CB_RM));  // NAT17: the untilize pass after the last pack
            if (epi.odt == Dt::BF16) {
                k.defines.emplace_back("AMM_RM_FAST", "1");  // NAT19: tt-metal's fast untilize (bf16)
            }
        }
        for (const auto& c : cs) {
            k.runtime_args.emplace_back(CoreCoord{c.first, c.second}, std::vector<uint32_t>{1, 0, 0, 0});
        }
        k.config = cc;
        pd.kernels.push_back(std::move(k));
    }
    for (uint32_t i = 0; i < SEM_W0 + rects.size(); ++i) {
        SemaphoreDescriptor s;
        s.id = i;
        s.core_ranges = everyone;
        s.initial_value = 0;
        pd.semaphores.push_back(s);
    }
    // io slots: activation / output per core (astream kernels), weight addresses per core (wdist kernels)
    for (uint32_t pi = 0; pi < parts.size(); ++pi) {
        for (const auto& c : parts[pi].cores) {
            out.io_slots.push_back(IoSlot{static_cast<uint32_t>(parts.size() + pi), c, 1, 0, 0});
            out.io_slots.push_back(IoSlot{static_cast<uint32_t>(parts.size() + pi), c, 2, 2, 0});
            for (uint32_t s = 0; s < strips.size(); ++s) {
                out.io_slots.push_back(IoSlot{pi, c, 7 + 5 * s + 1, 1, strips[s].off_tiles * w.tb});
            }
            if (bias && senders.at(side_of.at(c)) == c) {  // NAT5: the sender's bias address (io 3)
                out.io_slots.push_back(IoSlot{pi, c, static_cast<uint32_t>(7 + 5 * strips.size()), 3, 0});
            }
        }
    }
    return out;
}

}  // namespace ttnn::experimental::prim::automatmul::rows
