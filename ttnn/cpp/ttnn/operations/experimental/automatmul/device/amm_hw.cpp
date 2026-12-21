// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Blackhole constants and the compute cycle hooks (amm_hw.hpp). mm_pair_cycles and act_cycles return AICLK cycles of
// one core with both operands in L1, measured by one-core probes at 1.35 GHz (cycles do not move with f); the cost
// models multiply them by tile counts and divide by the solved clock. Provenance per constant below; the older
// register with classes is qwen38-mm-bw/fp_model/CONSTANTS_REGISTER.md §1. DESIGN §1.6, §1.7, §2.8, §2.15.

#include "amm_hw.hpp"
#include "amm_debug.hpp"

// the cycle-model hooks round as the Python reference: no FMA contraction
#pragma STDC FP_CONTRACT OFF

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <tt_stl/assert.hpp>
#if __has_include(<tt-metalium/data_formats/data_format.hpp>)  // tt-metal main
#include <tt-metalium/data_formats/data_format.hpp>
#else
#include <tt-metalium/tt_backend_api_types.hpp>
#endif

namespace ttnn::experimental::prim::automatmul::hw {

uint32_t tile_bytes(WeightDtype d) {
    switch (d) {
        case WeightDtype::BF16: return 2048;
        case WeightDtype::BF8: return 1088;
        case WeightDtype::BF4: return 576;
        case WeightDtype::FP32: return 4096;
    }
    return 0;
}

uint32_t tile_bytes(WeightDtype d, uint32_t tw) { return (tile_bytes(d) * tw / 32 + 63) / 64 * 64; }

std::vector<uint32_t> divisors(uint32_t x) {
    std::vector<uint32_t> d;
    for (uint32_t i = 1; i <= x; ++i) {
        if (x % i == 0) {
            d.push_back(i);
        }
    }
    return d;
}

std::vector<std::vector<uint32_t>> strip_widths(uint32_t Nt) {
    const uint32_t S = NUM_BANKS * STRIPS_PER_BANK;
    const uint32_t q = Nt / S, r = Nt % S;
    std::vector<std::vector<uint32_t>> out(NUM_BANKS, std::vector<uint32_t>(STRIPS_PER_BANK));
    for (uint32_t b = 0; b < NUM_BANKS; ++b) {
        const uint32_t extra = r / NUM_BANKS + (b < r % NUM_BANKS ? 1 : 0);
        for (uint32_t j = 0; j < STRIPS_PER_BANK; ++j) {
            out[b][j] = q + (j < extra ? 1 : 0);
        }
    }
    return out;
}

std::vector<std::vector<uint32_t>> pair_widths(uint32_t Nt) {
    TT_FATAL(Nt % 2 == 0, "automatmul: a paired weight needs an even tile count, got {}", Nt);
    auto w = strip_widths(Nt / 2);
    for (auto& row : w) {
        for (auto& x : row) {
            x *= 2;
        }
    }
    return w;
}

namespace {

const std::map<std::string, uint32_t>& kact() {
    static const std::map<std::string, uint32_t> m{{"GELU", 1}, {"GELU_TANH", 2}, {"TANH", 3}, {"SILU", 4},
                                                   {"RELU6", 5}, {"SIGMOID", 6}, {"HARDSIGMOID", 7}, {"HARDTANH", 8},
                                                   {"SELU", 9},  {"SOFTPLUS", 10}};  // (NAT round 3: the last two)
    return m;
}

uint32_t f32_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}

constexpr uint32_t ACT_FAST_FORM = 4;  // form H with SFPLOADMACRO co-issue (_hw.ACT_FAST_FORM; DESIGN §2.15)

}  // namespace

std::optional<ActKey> act_key(const std::optional<std::string>& activation) {
    if (!activation.has_value()) {
        return std::nullopt;
    }
    if (activation->rfind("KEY:", 0) == 0) {  // a key (op, p0, p1, p2) as the package spells it: KEY:op:p0:p1:p2
        std::vector<std::string> f;
        size_t at = 4;
        for (size_t c = activation->find(':', at); c != std::string::npos; c = activation->find(':', at)) {
            f.push_back(activation->substr(at, c - at));
            at = c + 1;
        }
        f.push_back(activation->substr(at));
        if (f.size() != 4) {
            throw std::invalid_argument("automatmul: activation key " + *activation + " is not KEY:op:p0:p1:p2");
        }
        return ActKey{f[0], uint32_t(std::stoul(f[1])), uint32_t(std::stoul(f[2])), uint32_t(std::stoul(f[3]))};
    }
    std::string s = *activation;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    // _hw.ACT_STRINGS: (op, params)
    struct E {
        const char* op;
        std::vector<float> p;
    };
    static const std::map<std::string, E> strings{
        {"relu", {"RELU", {}}},          {"relu6", {"RELU6", {}}},          {"gelu", {"GELU", {0.0f}}},
        {"gelu_approx", {"GELU", {1.0f}}}, {"gelu_tanh", {"GELU_TANH", {}}}, {"silu", {"SILU", {}}},
        {"tanh", {"TANH", {}}},          {"sigmoid", {"SIGMOID", {0.0f, 0.0f}}},
        {"sigmoid_approx", {"SIGMOID", {0.0f, 1.0f}}}, {"hardsigmoid", {"HARDSIGMOID", {}}},
        {"hardtanh", {"HARDTANH", {-1.0f, 1.0f}}},     {"swiglu", {"SWIGLU", {}}},
        {"selu", {"SELU", {1.0507009873554805f, 1.6732632423543772f}}},  // NAT round 3: (scale, alpha)
        {"softplus", {"SOFTPLUS", {1.0f, 20.0f}}}};                         // (beta, threshold)
    auto it = strings.find(s);
    if (it == strings.end()) {
        throw std::invalid_argument("automatmul: activation " + *activation + " not supported");
    }
    const std::string op = it->second.op;
    const auto& p = it->second.p;
    auto pv = [&](size_t i) -> std::optional<float> { return i < p.size() ? std::optional<float>(p[i]) : std::nullopt; };
    if (op == "RELU" || op == "SWIGLU") {
        return ActKey{op, 0, 0, 0};
    }
    uint32_t p0 = 0, p1 = 0;
    if (op == "GELU" || op == "TANH" || op == "HARDSIGMOID") {
        p0 = static_cast<uint32_t>(static_cast<int>(pv(0).value_or(0.0f)));
    } else if (op == "GELU_TANH") {
        p0 = pv(0).value_or(0.0f) != 0.0f ? 1 : 0;
    } else if (op == "RELU6") {
        p0 = pv(0) ? f32_bits(*pv(0)) : 0x40C00000u;
    } else if (op == "SIGMOID") {
        p0 = static_cast<uint32_t>(static_cast<int>(pv(0).value_or(0.0f)));
        p1 = static_cast<uint32_t>(static_cast<int>(pv(1).value_or(0.0f)));
    } else if (op == "HARDTANH") {
        p0 = pv(0) ? f32_bits(*pv(0)) : 0xBF800000u;
        p1 = pv(1) ? f32_bits(*pv(1)) : 0x3F800000u;
    } else if (op == "SELU") {  // NAT round 3: (scale, alpha)
        p0 = f32_bits(pv(0).value_or(1.0507009873554805f));
        p1 = f32_bits(pv(1).value_or(1.6732632423543772f));
    } else if (op == "SOFTPLUS") {  // (beta, threshold); the kernel's 1 / beta: act_defines
        p0 = f32_bits(pv(0).value_or(1.0f));
        p1 = f32_bits(pv(1).value_or(20.0f));
    }
    return ActKey{op, p0, p1, 0};
}

bool act_fastable(const ActKey& k) {
    return k.op == "SILU" || k.op == "SWIGLU" || ((k.op == "GELU" || k.op == "GELU_TANH") && k.p0 == 0) ||
           (k.op == "SIGMOID" && k.p0 == 0 && k.p1 == 0);
}

std::optional<ActKey> act_variant(const std::optional<ActKey>& key, Dt odt, bool exact) {
    // NAT12 (UNARY: tt-metal's own SFPU op, p2 holds its second parameter): no implementation bits
    if (!key.has_value() || key->op == "RELU" || key->op == "UNARY") {
        return key;
    }
    // debug hooks ACT_FAST (default ACT_FAST_FORM) / ACT_ROWS != "0" (amm_debug)
    // Debug hook ACT_FAST (_debug.py): the bf16-output epilogue form, 4 (default) form H with SFPLOADMACRO co-issue,
    // 3 form H, 0 tt-metal's fp32-accurate forms. Debug hook ACT_ROWS (_debug.py): "0" the faces 0-1 epilogue instead
    // of the rows form (default rows form). Read through debug::act_fast_form / act_rows (amm_debug.hpp).
    static_assert(ACT_FAST_FORM == 4);
    // (the fast forms leave Dst in bf16 precision: an fp32 output keeps the exact form; bf8 / bf4 outputs are coarser
    // than bf16, so they take the fast forms as bf16 does)
    // math_approx_mode=False (exact): tt-metal's forms, the form ACT_FAST=0 selects
    const uint32_t fast = (!exact && odt != Dt::FP32 && act_fastable(*key)) ? debug::act_fast_form() : 0;
    const bool rows = debug::act_rows();
    ActKey k = *key;
    k.p2 = (fast & 3) | ((fast & 4) ? 8 : 0) | (rows ? 4 : 0);
    return k;
}

bool is_pair(const std::optional<ActKey>& key) { return key.has_value() && key->op == "SWIGLU"; }

uint32_t act_fast(const ActKey& k) { return k.op == "UNARY" ? 0 : (k.p2 & 3) | ((k.p2 & 8) ? 4 : 0); }

uint32_t act_half(const std::optional<ActKey>& key, uint32_t M, uint32_t th) {
    if (!key.has_value() || !(th <= 16 || M <= 16) || !act_fast(*key) || !act_fastable(*key)) {
        return 0;
    }
    if ((key->p2 & 4) && (th == 16 || th == 32)) {
        return std::max<uint32_t>(1, std::min<uint32_t>(16, M));
    }
    return 16;
}

UnaryDefinesFn& unary_defines_fn() {
    static UnaryDefinesFn f = nullptr;
    return f;
}

Defines act_defines(const std::optional<ActKey>& key, uint32_t half, Dt odt) {
    if (!key.has_value()) {
        return {};
    }
    if (key->op == "RELU") {
        return {{"AMM_PACK_RELU", "1"}};
    }
    if (key->op == "UNARY") {  // NAT12: tt-metal's SFPU defines (amm_unary.cpp registers the builder: it needs ttnn)
        if (unary_defines_fn() == nullptr) {
            throw std::invalid_argument("automatmul: no UNARY activation defines in this build (amm_unary.cpp)");
        }
        return unary_defines_fn()(*key, odt);
    }
    Defines impl;
    if (act_fast(*key)) {
        impl.emplace_back("AMM_ACT_FAST", std::to_string(act_fast(*key)));
    }
    if (half) {
        impl.emplace_back("AMM_ACT_HALF", "1");
        impl.emplace_back("AMM_ACT_ROWS", std::to_string(half));
    }
    Defines out;
    if (key->op == "SWIGLU") {
        out.emplace_back("AMM_SWIGLU", "1");
    } else {
        out.emplace_back("AMM_SFPU_ACT", std::to_string(kact().at(key->op)));
        out.emplace_back("AMM_ACT_P0", std::to_string(key->p0) + "u");
        out.emplace_back("AMM_ACT_P1", std::to_string(key->p1) + "u");
        uint32_t p2 = 0;
        if (key->op == "SOFTPLUS") {  // tt-metal's PARAM2: 1 / beta (beta in p0)
            float beta;
            std::memcpy(&beta, &key->p0, 4);
            p2 = f32_bits(1.0f / beta);
        }
        out.emplace_back("AMM_ACT_P2", std::to_string(p2) + "u");
    }
    out.insert(out.end(), impl.begin(), impl.end());
    return out;
}

Defines fast_mm_defines(uint32_t th) { return th == 32 ? Defines{{"AMM_FAST_MM", "1"}} : Defines{}; }

uint32_t dt_tile_bytes(Dt d, uint32_t th) {
    switch (d) {
        case Dt::BF16: return th * 64;
        case Dt::FP32: return th * 128;
        case Dt::BF8: return th * 34;  // th x 32 bytes of mantissas + one shared exponent byte per 16 datums
        case Dt::BF4: return th * 18;  // th x 16 bytes of mantissas + one exponent byte per 16 datums
    }
    return th * 64;
}

const char* dt_name(Dt d) {
    switch (d) {
        case Dt::BF16: return "bf16";
        case Dt::FP32: return "fp32";
        case Dt::BF8: return "bf8";
        case Dt::BF4: return "bf4";
    }
    return "bf16";
}

double out_scale(const std::optional<ActKey>& key, Dt odt) {
    return (is_pair(key) ? 0.5 : 1.0) * double(dt_tile_bytes(odt, 32)) / 2048.0;
}

tt::DataFormat dt_format(Dt d) {
    switch (d) {
        case Dt::BF16: return tt::DataFormat::Float16_b;
        case Dt::FP32: return tt::DataFormat::Float32;
        case Dt::BF8: return tt::DataFormat::Bfp8_b;
        case Dt::BF4: return tt::DataFormat::Bfp4_b;
    }
    return tt::DataFormat::Float16_b;
}

double in_scale(Dt idt) { return double(dt_tile_bytes(idt, 32)) / 2048.0; }

uint32_t out_tile_bytes(uint32_t th, Dt odt) { return dt_tile_bytes(odt, th); }

std::vector<int> model_columns(uint32_t gx) {  // HRV2: 6 west columns, then 10, 11, ... (amm_hw.hpp)
    std::vector<int> c;
    const int west = std::max(6, int(gx) - 7);  // (an unharvested 14-column grid: all 7)
    for (int x = 1; x <= west && c.size() < gx; ++x) {
        c.push_back(x);
    }
    for (int x = 10; c.size() < gx; ++x) {
        c.push_back(x);
    }
    return c;
}

uint32_t model_east_anchor(uint32_t gx) { return std::min<uint32_t>(gx, 7); }

std::vector<Core> bbox_cores(const std::vector<Core>& cores) {
    TT_FATAL(!cores.empty(), "automatmul: bbox of no cores");
    uint32_t x0 = UINT32_MAX, y0 = UINT32_MAX, x1 = 0, y1 = 0;
    for (const auto& [x, y] : cores) {
        x0 = std::min(x0, x);
        y0 = std::min(y0, y);
        x1 = std::max(x1, x);
        y1 = std::max(y1, y);
    }
    std::vector<Core> out;
    for (uint32_t y = y0; y <= y1; ++y) {
        for (uint32_t x = x0; x <= x1; ++x) {
            out.emplace_back(x, y);
        }
    }
    return out;
}

tt::tt_metal::CoreRangeSet rects_crs(const std::vector<Core>& cores) {
    std::map<uint32_t, std::set<uint32_t>> rows;
    for (const auto& [x, y] : cores) {
        rows[y].insert(x);
    }
    struct Run {
        uint32_t a, b, y;
    };
    std::vector<Run> runs;
    for (const auto& [y, xs] : rows) {
        auto it = xs.begin();
        uint32_t a = *it, b = *it;
        for (++it; it != xs.end(); ++it) {
            if (*it == b + 1) {
                b = *it;
            } else {
                runs.push_back({a, b, y});
                a = b = *it;
            }
        }
        runs.push_back({a, b, y});
    }
    std::vector<std::array<uint32_t, 4>> boxes;  // x0, x1, y0, y1
    for (const auto& r : runs) {
        bool merged = false;
        for (auto& bx : boxes) {
            if (bx[0] == r.a && bx[1] == r.b && bx[3] + 1 == r.y) {
                bx[3] = r.y;
                merged = true;
                break;
            }
        }
        if (!merged) {
            boxes.push_back({r.a, r.b, r.y, r.y});
        }
    }
    std::vector<tt::tt_metal::CoreRange> ranges;
    for (const auto& bx : boxes) {
        ranges.emplace_back(tt::tt_metal::CoreCoord{bx[0], bx[2]}, tt::tt_metal::CoreCoord{bx[1], bx[3]});
    }
    return tt::tt_metal::CoreRangeSet(ranges);
}


// ----------------------------------------------------------------------------------- cycle model hooks (_hw)
// Fidelity phases per MVMUL (LoFi 1, HiFi2 2, HiFi4 4). Spec: ISA fidelity phases. DESIGN §1.6.
uint32_t mvmul_phases(Fidelity fid) {
    switch (fid) {
        case Fidelity::LoFi: return 1;
        case Fidelity::HiFi2: return 2;
        case Fidelity::HiFi4: return 4;
    }
    return 1;
}

bool tiny_pair_on() {
    if (bands_head_scope()) {
        return false;  // TINY12: the BANDS walk's own pricing (as before 2.97)
    }
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local bool on = true;
    if (const uint64_t g = debug::generation(); g != gen) {
        on = debug::get_or("TINY_PAIR", "") != "0";
        gen = g;
    }
    return on;
}

int bands_xp_mode() {
    thread_local uint64_t gen = ~uint64_t(0);
    thread_local int m = 1;
    if (const uint64_t g = debug::generation(); g != gen) {
        const std::string v = debug::get_or("BANDS_XP", "");
        m = v == "0" ? 0 : (v == "all" ? 2 : 1);
        gen = g;
    }
    return m;
}

double mm_pair_cycles(
    uint32_t th, uint32_t sh, uint32_t sw, Fidelity fid, uint32_t w_tile_bytes, uint32_t kdepth, std::optional<bool> fast) {
    // MVMUL: th / 8 row groups x 4 face pairs x phases (16 / 32 / 64 cycles for 32-row tiles). Spec: ISA MVMUL on 8-row
    // groups; CAT CMP-2. DESIGN §1.6.
    const double mv = double((th / 8) * 4 * mvmul_phases(fid));
    // SrcA unpack of the weight tile: ~16 cycles any format, 17 for bf16. Measured: one-core probe p5 (exabox_llk),
    // MEAS_cp s7. DESIGN §1.6 "Unpack".
    const double ua = w_tile_bytes >= 2048 ? 17.0 : 16.0;
    const bool f = fast.has_value() ? *fast : (th == 32 && sw >= sh);
    // 8 / 16-row activation tiles (TINY2, DESIGN.md 2.78; was FIT2c's max(ua, th / 8 x 4 x phases), which priced an
    // 8-row HiFi2 pair at 17 cycles and an 8-row HiFi4 one at 17 against 22 / 46 measured). matmul_block on a th-row
    // in0 tile (th <= 16: the "16x32" in0 class of llk_math_matmul.h) runs 8 MVMULs per fidelity phase, not th / 8 x 4,
    // plus the partial-face MOP's per-phase turnaround: hw::C_TINY_PH[th] cycles per pair per phase (K, stamped). The
    // unpacker (llk_unpack_AB_matmul: reuse_a = sw >= sh) binds only at LoFi or a 1 x 1 subblock: a wide subblock
    // streams the weight tiles and unpacks the activation tile once per call row (C_TINY_UW + C_TINY_UA_ROW / sw), a
    // tall one streams the activation tiles and reuses the weight tile down the column (C_TINY_UA_COL +
    // C_TINY_UW_REUSE / sh), a 1 x 1 re-unpacks both per pair (ua + C_TINY_U11). + the per-subblock call as before.
    // TINY10 (DESIGN.md 2.97): debug hook TINY_PAIR=0 prices the tiny pair as the head before 2.97 did (A / B only)
    if (th < 32 && !tiny_pair_on()) {
        return std::max(ua, mv) + C_SUB_CALL / double(std::max<uint32_t>(1, sh * sw * kdepth));
    }
    if (th < 32) {
        const double math = (th <= 8 ? C_TINY_PH8 : C_TINY_PH16) * double(mvmul_phases(fid));
        const double un = (sh == 1 && sw == 1) ? ua + C_TINY_U11
                          : sw >= sh           ? C_TINY_UW + C_TINY_UA_ROW / double(sw)
                                               : C_TINY_UA_COL + C_TINY_UW_REUSE / double(sh);
        return std::max(un, math) + C_SUB_CALL / double(std::max<uint32_t>(1, sh * sw * kdepth));
    }
    // sw = 1 re-unpacks the activation tile on every pair: +9 (25 at LoFi). Measured: probe p5; MEAS_cp s7 measures
    // +4.5 / +6.9 / +11.9 by format (bf16 / bf4 / bf8), so one value is a known simplification (CONSTANTS_REGISTER §1).
    // The per-subblock call C_SUB_CALL (and matmul_block's C_MMB_PAIR per pair), spread over the subblock's pairs: see
    // amm_hw.hpp (FIT2c, DESIGN §2.48; replaces the p5 least-squares per-call terms). DESIGN §1.6, §2.8.
    const double call = C_SUB_CALL / double(std::max<uint32_t>(1, sh * sw * kdepth));
    if (f) {
        const double un = ua + (sw == 1 ? 9.0 : 0.0);
        return std::max(un, mv) + call;
    }
    // matmul_block: with sw < sh it reuses the weight tile down the column and unpacks the activation per pair at
    // 16 + 9 / sh (the +9 re-unpack once per sh pairs; D)
    const double un = sw >= sh ? (ua + (sw == 1 ? 9.0 : 0.0)) : 16.0 + 9.0 / double(sh);
    return std::max(un, mv) + C_MMB_PAIR + call;
}

namespace {
// (a, b) of a + b r from a whole-tile (32 rows) and a faces 0-1 (16 rows) measurement: b per SFPU row, a per tile.
std::pair<double, double> ab(double full, double half) { return {2 * half - full, (full - half) / 16}; }
// the same from the 8- and 4-row measurements (the rows form below 16 rows, _BF3)
std::pair<double, double> ab_lo(double r8, double r4) { return {2 * r4 - r8, (r8 - r4) / 4}; }

// Epilogue pack-thread cycles per output tile = a + b x r (r SFPU rows: 32 whole tile, 16 faces 0-1; one SFPU row = 4
// tile rows x 8 columns): the row loop's body b per row, a per tile. K (stamped, FIT2c, DESIGN §2.48): b and a read off
// two stamps of the same code at the rows the price uses (whole-tile forms: 32 and 16 rows, ab(); the rows form below
// 16 rows, _BF3: 8 and 4 rows, ab_lo()), one-core act_probe (8 Dst tiles x R passes, R = 8 and 136 differenced): QB2
// p02t05 2026-11-18 job 219932 (fast 0) and p01t01 220411 (form H); the other rows measured on the same runs sit on
// the line within 1-4 cycles (32 / 16 / 8 / 4). Was a least-squares fit over the four rows (F). The *_APPROX LUT forms
// as before (ab of their 32 / 16-row stamps). SELU / SOFTPLUS: Measured NAT round 3 (below). RELU6 / HARDSIGMOID /
// HARDTANH: K (stamped, FIT2c batch 2, exabox 289682 QB2 p03t06 d0, act_probe): 218 / 274 / 210 cycles per tile at
// 32, 16, 8 and 4 rows alike (tt-metal's whole-tile forms, as SELU / SOFTPLUS); was one 32-row stamp taken
// proportional to the rows [A]. DESIGN §1.7, §2.15, §2.48.
const std::map<std::string, std::pair<double, double>>& act_ab() {
    static const std::map<std::string, std::pair<double, double>> m{
        {"RELU", {0.0, 0.0}}, {"SILU", ab(1714.06, 862.87)}, {"GELU", ab(2830.98, 1430.9)},
        {"GELU_APPROX", ab(210, 111)},
        {"GELU_TANH", ab(1938.09, 974.85)}, {"GELU_TANH_APPROX", ab(1394, 703)}, {"TANH", ab(1514.38, 759.43)},
        {"TANH_APPROX", ab(146, 79)}, {"SIGMOID", ab(1681.95, 846.97)}, {"SIGMOID_APPROX", ab(210, 111)},
        {"RELU6", ab(218.0, 218.0)}, {"HARDSIGMOID", ab(274.0, 274.0)}, {"HARDTANH", ab(210.0, 210.0)},
        {"SWIGLU", ab(905.08, 455.45)},
        {"SILU_BF3", ab_lo(201.02, 118.89)}, {"SIGMOID_BF3", ab_lo(188.87, 112.83)},
        {"GELU_TANH_BF3", ab_lo(227.96, 134.95)}, {"SWIGLU_BF3", ab_lo(108.45, 63.44)},
        {"GELU_BF3", ab_lo(335.96, 182.91)},
        // NAT round 3 [M] QB2 qb2-120-p04t03 (test_act_selu_softplus_cycles, act_probe): tt-metal's forms, whole tile
        // whatever the rows (rows 16 = rows 32): selu 1398.98, softplus 875.81 cycles per tile
        {"SELU", ab(1398.98, 1398.98)}, {"SOFTPLUS", ab(875.81, 875.81)}};
    return m;
}
// An op without a measurement (none today): a placeholder [A] (CONSTANTS_REGISTER §1: SW). PROVENANCE UNKNOWN.
constexpr std::pair<double, double> ACT_AB_DEFAULT{0.0, 2000.0 / 32};
// Form 4 (default; SFPLOADMACRO co-issue, amm_act.h amm_lm_*) per op (P, O): P = the schedule's period in cycles per
// SFPU row (the issue-slot floor, from the macro schedule), O = cycles per call outside it (fill, drain, constants;
// predicted from the instruction counts). Measured: QB2 qb2-120-p01t01 job 232591 (act_probe, a3_bench.py) per tile
// at 32 / 16 rows, the model within 1 cycle. DESIGN §2.15 (A3).
const std::map<std::string, std::pair<double, double>>& act_lm() {
    static const std::map<std::string, std::pair<double, double>> m{
        {"SILU", {13, 81.4}}, {"SIGMOID", {12, 76.7}}, {"GELU_TANH", {16, 85.7}}, {"GELU", {21, 90.3}},
        {"SWIGLU", {15, 70.1}}};
    return m;
}
// Whole tiles run one call's n tiles as one stream; priced at the probe's n = 8 (a tile costs 32 P + O / 8): the
// probe's batch, an assumption about the kernel's call size. DESIGN §2.15.
constexpr uint32_t ACT_LM_TILES_PER_CALL = 8;
// NAT12: a UNARY op's per-application cycles (its init + the matmul re-init) spread over 8 tiles, the same assumption
// about the final subblock's size as ACT_LM_TILES_PER_CALL (subblocks hold up to 8 Dst tiles). DESIGN.md "Native
// epilogue: price".
constexpr double ACT_MATH_TILES_PER_CALL = 8.0;

double act_lm_cycles(const std::string& op, uint32_t r) {
    const auto [P, O] = act_lm().at(op);
    if (op == "SWIGLU") {
        return (P * r + O) / 2;
    }
    return P * r + (r == 32 ? O / ACT_LM_TILES_PER_CALL : O);
}

std::string act_name(const ActKey& k) {
    const auto& op = k.op;
    if (((op == "GELU" || op == "GELU_TANH" || op == "TANH") && k.p0) || (op == "SIGMOID" && k.p1)) {
        return op + "_APPROX";
    }
    uint32_t f = act_fast(k);
    if (f == 4 && !act_lm().contains(op)) {
        f = 3;
    }
    return op + ((f && act_fastable(k)) ? "_BF" + std::to_string(f) : std::string());
}
}  // namespace

double act_cycles(const std::optional<ActKey>& key, uint32_t half) {
    if (!key.has_value() || key->op == "RELU") {
        return 0.0;
    }
    if (key->op == "UNARY") {  // NAT12: per tile + the application's init spread over ACT_MATH_TILES_PER_CALL tiles
        const auto c = unary_cycles(*key);
        return c.tile + c.call / ACT_MATH_TILES_PER_CALL;
    }
    const uint32_t r = half == 0 ? 32 : 4 * ((half + 3) / 4);
    std::string name = act_name(*key);
    if (name.size() > 4 && name.ends_with("_BF4")) {
        if (r >= 16) {
            return act_lm_cycles(name.substr(0, name.size() - 4), r);
        }
        name = name.substr(0, name.size() - 1) + "3";
    }
    const auto it = act_ab().find(name);
    const auto [a, b] = it != act_ab().end() ? it->second : ACT_AB_DEFAULT;
    return a + b * r;
}

double act_cyc_arg(const std::optional<ActKey>& key, uint32_t half) {
    if (key.has_value() && key->op == "UNARY") {
        return -act_cycles(key, 0);
    }
    return act_cycles(key, half);
}

// NAT12 (DESIGN.md "Native epilogue: price"): math-thread AICLK cycles of tt-metal's SFPU op for a UNARY key (the
// get_defines SFPU_OP_INIT / FUNC_ACTIVATION pair, fp32 Dst, math_approx_mode false as every automatmul program and
// tt-metal's unary program) per 32x32 tile and per application (the op's init + mm2d_compute's matmul_block_init +
// row_mop_init after it), keyed by the key's (p0, p1, p2) = (UnaryOpType value | parameter count << 16, the parameters'
// fp32 bits) in this tree (the op's name is checked against ttnn's enum where the program's defines are built:
// amm_unary.cpp priced_unary_defines). Source: act_probe.cpp's AMM_MATH_ACT mode (one core, 8 and 2 tiles per application,
// R = 8 / 264 passes differenced: tile = (c8 - c2) / 6, call = c2 - 2 tile): one measured hardware constant per op and
// parameter set, DESIGN.md "Native epilogue: price" (job, node, values). Parameters the table does not hold for a
// measured op: the dearest of that op's measured parameter sets (its code for other parameter values is one of them).
const std::map<std::tuple<uint32_t, uint32_t, uint32_t>, UnaryCycles>& unary_table() {
    static const std::map<std::tuple<uint32_t, uint32_t, uint32_t>, UnaryCycles> m{
        // UNARY_TABLE_BEGIN (gen_unary_table.py from the probe's UNARY_CYC lines: {p0, p1, p2}, {name, tile, call})
        // QB2 exabox jobs 293302 / 293390 (qb2-120-p01t01) and 292986 (qb2-120-p03t06), 2026-12-18, act_probe AMM_MATH_ACT: the dearer of each term over the runs
        {{16u, 0u, 0u}, {"ABS", 146.0, 93.0}},
        {{17u, 0u, 0u}, {"ABS_INT32", 146.0, 93.0}},
        {{37u, 0u, 0u}, {"ACOS", 1967.0, 141.0}},
        {{38u, 0u, 0u}, {"ACOSH", 3247.0, 142.9}},
        {{65598u, 1069547520u, 0u}, {"ADD_UNARY_SFPU", 146.0, 93.0}},
        {{92u, 0u, 0u}, {"ALT_COMPLEX_ROTATE90", 114.2, 97.5}},
        {{36u, 0u, 0u}, {"ASIN", 1871.0, 136.1}},
        {{42u, 0u, 0u}, {"ASINH", 4495.0, 142.0}},
        {{41u, 0u, 0u}, {"ATAN", 1327.0, 136.2}},
        {{43u, 0u, 0u}, {"ATANH", 2447.0, 143.9}},
        {{74u, 0u, 0u}, {"BITCAST", 0.0, 120.5}},
        {{76u, 0u, 0u}, {"BITWISE_NOT", 258.0, 148.9}},
        {{111u, 0u, 0u}, {"CBRT", 991.0, 124.9}},
        {{81u, 0u, 0u}, {"CEIL", 478.0, 149.1}},
        {{65643u, 1065353216u, 0u}, {"CELU", 1318.0, 122.9}},
        {{131180u, 3212836864u, 1065353216u}, {"CLAMP_TSS", 399.1, 126.3}},
        {{13u, 0u, 0u}, {"COS", 1007.0, 132.3}},
        {{14u, 0u, 0u}, {"COSH", 1455.0, 139.1}},
        {{116u, 0u, 0u}, {"DIGAMMA", 3234.0, 156.1}},
        {{65601u, 1069547520u, 0u}, {"DIV_UNARY_SFPU", 154.0, 106.0}},
        {{65567u, 1065353216u, 0u}, {"ELU", 1295.0, 122.0}},
        {{20u, 0u, 0u}, {"EQZ", 222.0, 152.2}},
        {{44u, 0u, 0u}, {"ERF", 1314.0, 150.1}},
        {{65580u, 1065353216u, 0u}, {"ERF", 1314.0, 150.0}},
        {{45u, 0u, 0u}, {"ERFC", 2594.0, 150.1}},
        {{52u, 0u, 0u}, {"ERFINV", 2767.0, 129.1}},
        {{0u, 0u, 0u}, {"EXP", 1011.0, 122.2}},
        {{65536u, 0u, 0u}, {"EXP", 1011.0, 122.2}},
        {{65536u, 1065353216u, 0u}, {"EXP", 126.0, 177.1}},
        {{32u, 0u, 0u}, {"EXP2", 1026.0, 159.0}},
        {{34u, 0u, 0u}, {"EXPM1", 1826.0, 159.2}},
        {{65625u, 1069547520u, 0u}, {"FILL", 85.7, 111.4}},
        {{80u, 0u, 0u}, {"FLOOR", 478.0, 149.1}},
        {{65623u, 1069547520u, 0u}, {"FMOD", 2263.0, 115.0}},
        {{83u, 0u, 0u}, {"FRAC", 403.7, 116.0}},
        {{2u, 0u, 0u}, {"GELU", 210.0, 105.0}},
        {{3u, 0u, 0u}, {"GELU_TANH", 1874.0, 135.3}},
        {{24u, 0u, 0u}, {"GEZ", 354.0, 157.6}},
        {{22u, 0u, 0u}, {"GTZ", 290.1, 151.8}},
        {{94u, 0u, 0u}, {"HARDMISH", 370.0, 76.0}},
        {{65636u, 1056964608u, 0u}, {"HARDSHRINK", 214.0, 91.0}},
        {{102u, 0u, 0u}, {"HARDSIGMOID", 274.0, 90.0}},
        {{103u, 0u, 0u}, {"HARDSWISH", 338.0, 84.0}},
        {{65569u, 1056964608u, 0u}, {"HEAVISIDE", 486.0, 149.0}},
        {{53u, 0u, 0u}, {"I0", 1250.0, 149.0}},
        {{54u, 0u, 0u}, {"I1", 3631.0, 128.8}},
        {{60u, 0u, 0u}, {"IDENTITY", 0.0, 120.4}},
        {{51u, 0u, 0u}, {"ISFINITE", 274.0, 85.1}},
        {{46u, 0u, 0u}, {"ISINF", 338.0, 78.9}},
        {{49u, 0u, 0u}, {"ISNAN", 338.0, 85.9}},
        {{48u, 0u, 0u}, {"ISNEGINF", 402.5, 76.0}},
        {{47u, 0u, 0u}, {"ISPOSINF", 402.0, 76.0}},
        {{65566u, 1036831949u, 0u}, {"LEAKY_RELU", 218.0, 95.1}},
        {{25u, 0u, 0u}, {"LEZ", 376.0, 152.1}},
        {{7u, 0u, 0u}, {"LOG", 1091.0, 124.0}},
        {{65543u, 0u, 0u}, {"LOG", 1091.0, 124.1}},
        {{65543u, 1065353216u, 0u}, {"LOG", 1091.0, 124.1}},
        {{11u, 0u, 0u}, {"LOG10", 1330.0, 125.2}},
        {{65547u, 1065353216u, 0u}, {"LOG10", 1330.0, 125.0}},
        {{8u, 0u, 0u}, {"LOG1P", 1362.0, 125.0}},
        {{65544u, 1065353216u, 0u}, {"LOG1P", 1362.0, 125.0}},
        {{10u, 0u, 0u}, {"LOG2", 1394.0, 124.0}},
        {{65546u, 1065353216u, 0u}, {"LOG2", 1394.0, 124.0}},
        {{50u, 0u, 0u}, {"LOGICAL_NOT_UNARY", 386.0, 149.3}},
        {{113u, 0u, 0u}, {"LOGIT", 1647.8, 128.4}},
        {{65649u, 981668463u, 0u}, {"LOGIT", 2051.9, 128.4}},
        {{112u, 0u, 0u}, {"LOGSIGMOID", 1146.8, 91.8}},
        {{23u, 0u, 0u}, {"LTZ", 290.0, 151.9}},
        {{131177u, 1069547520u, 1048576000u}, {"MAC_TSS", 301.8, 90.4}},
        {{65631u, 1056964608u, 0u}, {"MAXIMUM", 110.0, 161.1}},
        {{65632u, 1056964608u, 0u}, {"MINIMUM", 110.0, 161.2}},
        {{65629u, 0u, 0u}, {"MISH", 2327.0, 126.2}},
        {{65629u, 1065353216u, 0u}, {"MISH", 1483.0, 116.2}},
        {{65600u, 1069547520u, 0u}, {"MUL_UNARY_SFPU", 146.0, 93.0}},
        {{61u, 0u, 0u}, {"NEG", 146.0, 93.1}},
        {{21u, 0u, 0u}, {"NEZ", 222.0, 152.1}},
        {{131189u, 1065353216u, 1065353216u}, {"POLYGAMMA", 3378.0, 125.9}},
        {{65564u, 1075838976u, 0u}, {"POWER", 4538.0, 130.8}},
        {{65565u, 1077936128u, 0u}, {"POWER_ITERATIVE", 210.0, 90.0}},
        {{65626u, 1048576000u, 0u}, {"PRELU_SFPU", 322.0, 149.0}},
        {{119u, 0u, 0u}, {"QUICK_GELU", 1074.0, 120.0}},
        {{131129u, 1073741824u, 0u}, {"RDIV", 434.0, 77.0}},
        {{1u, 0u, 0u}, {"RECIP", 211.0, 140.1}},
        {{4u, 0u, 0u}, {"RELU", 178.0, 98.0}},
        {{40u, 0u, 0u}, {"RELU6", 218.0, 90.1}},
        {{65562u, 1065353216u, 0u}, {"RELU_MAX", 218.0, 90.2}},
        {{65563u, 1056964608u, 0u}, {"RELU_MIN", 182.0, 98.0}},
        {{65622u, 1069547520u, 0u}, {"REMAINDER", 2583.0, 115.1}},
        {{65620u, 1073741824u, 0u}, {"ROUND", 442.0, 114.0}},
        {{65646u, 1073741824u, 0u}, {"RPOW", 4921.5, 150.1}},
        {{39u, 0u, 0u}, {"RSQRT", 1042.0, 126.0}},
        {{65575u, 0u, 0u}, {"RSQRT", 1042.0, 126.0}},
        {{65592u, 1065353216u, 0u}, {"RSUB", 146.0, 93.2}},
        {{6u, 0u, 0u}, {"SIGMOID", 1543.0, 130.4}},
        {{18u, 0u, 0u}, {"SIGN", 274.0, 85.0}},
        {{35u, 0u, 0u}, {"SIGNBIT", 74.0, 162.0}},
        {{58u, 0u, 0u}, {"SILU", 1599.0, 131.1}},
        {{12u, 0u, 0u}, {"SIN", 879.0, 134.1}},
        {{15u, 0u, 0u}, {"SINH", 1775.0, 139.0}},
        {{65654u, 1106247680u, 0u}, {"SOFTCAP", 823.7, 136.1}},
        {{65635u, 1056964608u, 0u}, {"SOFTSHRINK", 502.0, 113.1}},
        {{106u, 0u, 0u}, {"SOFTSIGN", 610.0, 152.2}},
        {{5u, 0u, 0u}, {"SQRT", 978.0, 116.1}},
        {{65541u, 0u, 0u}, {"SQRT", 978.0, 115.9}},
        {{19u, 0u, 0u}, {"SQUARE", 114.0, 106.1}},
        {{65599u, 1069547520u, 0u}, {"SUB_UNARY_SFPU", 146.0, 93.3}},
        {{55u, 0u, 0u}, {"TAN", 1871.0, 133.1}},
        {{9u, 0u, 0u}, {"TANH", 1506.0, 159.0}},
        {{65545u, 1065353216u, 0u}, {"TANH", 146.0, 106.0}},
        {{97u, 0u, 0u}, {"TANHSHRINK", 2706.0, 132.2}},
        {{131170u, 1056964608u, 0u}, {"THRESHOLD", 182.0, 94.0}},
        {{72u, 0u, 0u}, {"TILED_PROD", 139.9, 85.2}},
        {{82u, 0u, 0u}, {"TRUNC", 382.0, 149.2}},
        {{131145u, 1065353216u, 0u}, {"TYPECAST", 354.1, 161.9}},
        {{65603u, 1056964608u, 0u}, {"UNARY_EQ", 310.0, 82.0}},
        {{65606u, 1056964608u, 0u}, {"UNARY_GE", 278.0, 85.0}},
        {{65604u, 1056964608u, 0u}, {"UNARY_GT", 278.0, 85.1}},
        {{65607u, 1056964608u, 0u}, {"UNARY_LE", 278.0, 85.0}},
        {{65605u, 1056964608u, 0u}, {"UNARY_LT", 278.0, 85.1}},
        {{65602u, 1056964608u, 0u}, {"UNARY_NE", 310.0, 82.0}},
        {{131176u, 1073741824u, 3212836864u}, {"WHERE_TSS", 580.8, 90.3}},
        {{131186u, 1061997773u, 1061997773u}, {"XIELU", 3327.0, 136.0}},
        // UNARY_TABLE_END
    };
    return m;
}

UnaryCycles unary_cycles(const ActKey& key) {
    const auto& t = unary_table();
    const auto it = t.find({key.p0, key.p1, key.p2});
    if (it != t.end()) {
        return it->second;
    }
    std::optional<UnaryCycles> worst;
    for (const auto& [k, c] : t) {
        if ((std::get<0>(k) & 0xFFFFu) == (key.p0 & 0xFFFFu) &&
            (!worst || c.tile + c.call / 8.0 > worst->tile + worst->call / 8.0)) {
            worst = c;
        }
    }
    if (worst) {
        return *worst;
    }
    // Debug hook UNARY_BOUND (_debug.py): an unmeasured op priced at an upper bound (the dearest stock fp32 SFPU
    // epilogue, accurate erf GELU: 2830.98 per tile, act_ab; 200 per application) for the job that measures the
    // table; off, such an op is refused (no price without its measurement)
    if (debug::get_or("UNARY_BOUND", "") == "1") {
        return UnaryCycles{"", 2830.98, 200.0};
    }
    throw std::invalid_argument("automatmul: activation UnaryOpType " + std::to_string(key.p0 & 0xFFFFu) +
                                " has no measured epilogue cycles (hw::unary_table); it cannot be priced");
}

uint32_t act_half_t16(const std::optional<ActKey>& key) {
    if (!key.has_value()) {
        return 0;
    }
    if (const uint32_t h = act_half(key, 16, 16); h != 0) {
        return h;
    }
    return key->op == "SILU" && act_fast(*key) == 0 ? 16 : 0;  // (priced at act_ab's measured 16-row SILU stamp)
}

double act_tail_cycles(const std::optional<ActKey>& key, uint32_t tiles, uint32_t M, uint32_t th) {
    return tiles * act_cycles(key, act_half(key, M, th));
}

}  // namespace ttnn::experimental::prim::automatmul::hw
