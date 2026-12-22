// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// USE2 (DESIGN.md 2.51): plan structs <-> JSON (plan_json.hpp). Each `fields` lists every member of its struct through
// a structured binding of the whole struct: adding a member to the struct breaks the binding here (the compiler names
// the count), so the export cannot silently drop it. Doubles round-trip exactly (nlohmann writes max_digits10);
// non-finite doubles are written as "inf" / "-inf" / "nan".

#include "plan_json.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ttnn::experimental::prim::automatmul::cost::plan_json {

namespace {

using json = nlohmann::json;

// ---- every member of each plan struct (a new member: list it here; the binding's count enforces it)
template <class F>
void fields(dispatch::Terms& t, F&& fn) {
    auto& [disp, disp_bin, replay10, n_kg] = t;
    fn("disp", disp);
    fn("disp_bin", disp_bin);
    fn("replay10", replay10);
    fn("n_kg", n_kg);
}

template <class F>
void fields(cost2d::Terms& t, F&& fn) {
    auto& [f, rho, fill, compute, exp_in0, exp_in1, out_tail, busy, period, cores, nb, nslot0, nslot1, nob, hb0, disp] = t;
    fn("f", f);
    fn("rho", rho);
    fn("fill", fill);
    fn("compute", compute);
    fn("exp_in0", exp_in0);
    fn("exp_in1", exp_in1);
    fn("out_tail", out_tail);
    fn("busy", busy);
    fn("period", period);
    fn("cores", cores);
    fn("nb", nb);
    fn("nslot0", nslot0);
    fn("nslot1", nslot1);
    fn("nob", nob);
    fn("hb0", hb0);  // NAT29
    fn("disp", disp);
}

template <class F>
void fields(cost2d::Cfg& c, F&& fn) {
    auto& [grid_x, grid_y, pcm, pcn, ibw, sh, sw, pad, read_ahead, in0_amm, Mt, Nt, budget, cores, l1acc, oscale, ocb,
           rem, tr, nob, nobw, Nt_full, nt0, out_px, out_perm, dst16, atb, bias, il, trb, bias_tb, l1b, l1shr, l1shc,
           tra, rm, rm_wb, mmb, th, bl1, sp_res, sp_s1, sp_mc, sp_vc, sp_frd, natw, bq, bg, tw, hb0, tern, ta_tb, tbb, tern_s1] = c;
    fn("grid_x", grid_x);
    fn("grid_y", grid_y);
    fn("pcm", pcm);
    fn("pcn", pcn);
    fn("ibw", ibw);
    fn("sh", sh);
    fn("sw", sw);
    fn("pad", pad);
    fn("read_ahead", read_ahead);
    fn("in0_amm", in0_amm);
    fn("Mt", Mt);
    fn("Nt", Nt);
    fn("budget", budget);
    fn("cores", cores);
    fn("l1acc", l1acc);
    fn("oscale", oscale);
    fn("ocb", ocb);
    fn("rem", rem);
    fn("tr", tr);
    fn("nob", nob);
    fn("nobw", nobw);
    fn("Nt_full", Nt_full);
    fn("nt0", nt0);
    fn("out_px", out_px);
    fn("out_perm", out_perm);
    fn("dst16", dst16);
    fn("atb", atb);
    fn("bias", bias);
    fn("il", il);
    fn("trb", trb);
    fn("bias_tb", bias_tb);
    fn("l1b", l1b);
    fn("l1shr", l1shr);
    fn("l1shc", l1shc);
    fn("tra", tra);
    fn("rm", rm);  // NAT12b
    fn("rm_wb", rm_wb);  // NAT20
    fn("mmb", mmb);
    fn("th", th);  // NAT7: tiny activation tiles
    fn("bl1", bl1);
    fn("sp_res", sp_res);  // SPM: sparse_matmul's resident activation
    fn("sp_s1", sp_s1);  // SPM2: its weight read-ahead slots
    fn("sp_mc", sp_mc);  // SPM2: its activation multicast
    fn("sp_vc", sp_vc);  // SPM4: its weight reads' static VC per bank
    fn("sp_frd", sp_frd);  // SPM4: its grouped stateful weight reads
    fn("natw", natw);
    fn("bq", bq);
    fn("bg", bg);
    fn("tw", tw);  // NAT8: the weight's tile width
    fn("hb0", hb0);  // NAT29: block 0 in two half-depth parts
    fn("tern", tern);  // GCL5 (C9): the fused addcmul's form, its operands' tile bytes, s = 1
    fn("ta_tb", ta_tb);
    fn("tbb", tbb);
    fn("tern_s1", tern_s1);
}

template <class F>
void fields(cost2d::Chunk& c, F&& fn) {
    auto& [cfg, mt0, nt0, Mt, Nt, t_us, terms] = c;
    fn("cfg", cfg);
    fn("mt0", mt0);
    fn("nt0", nt0);
    fn("Mt", Mt);
    fn("Nt", Nt);
    fn("t_us", t_us);
    fn("terms", terms);
}

template <class F>
void fields(cost1d::Geo& g, F&& fn) {
    auto& [east, gx, gy, phys_x, oy, place_x] = g;
    fn("east", east);
    fn("gx", gx);
    fn("gy", gy);
    fn("phys_x", phys_x);
    fn("oy", oy);
    fn("place_x", place_x);  // FIT2 piece 9: the placement's columns under the harvest margin (unset in a plan)
}

template <class F>
void fields(cost1d::Cfg& c, F&& fn) {
    auto& [pcn, n, bbox, ibw, sh, sw, pad, in0_amm, corner, nslot0, nslot1, Mt, Nt, place, w_interleaved, il, trb, mmb,
           th, kt, trb8, geo, oscale, ocb, dst16, atb, bias, tra, rm, rm_wb, l1b, l1shr, l1shc, subdev, fence_early, ded, tw,
           pk, pk_mt, pk_pb, pk_ob, pk_pcn0, pk_rep] = c;
    fn("pcn", pcn);
    fn("n", n);
    fn("bbox", bbox);
    fn("ibw", ibw);
    fn("sh", sh);
    fn("sw", sw);
    fn("pad", pad);
    fn("in0_amm", in0_amm);
    fn("corner", corner);
    fn("nslot0", nslot0);
    fn("nslot1", nslot1);
    fn("Mt", Mt);
    fn("Nt", Nt);
    fn("place", place);
    fn("w_interleaved", w_interleaved);
    fn("il", il);
    fn("trb", trb);
    fn("mmb", mmb);
    fn("th", th);  // NAT7
    fn("kt", kt);
    fn("trb8", trb8);
    fn("geo", geo);
    fn("oscale", oscale);
    fn("ocb", ocb);
    fn("dst16", dst16);
    fn("atb", atb);
    fn("bias", bias);
    fn("tra", tra);
    fn("rm", rm);  // NAT12b
    fn("rm_wb", rm_wb);  // NAT20
    fn("l1b", l1b);
    fn("l1shr", l1shr);
    fn("l1shc", l1shc);
    fn("subdev", subdev);
    fn("fence_early", fence_early);
    fn("ded", ded);
    fn("tw", tw);  // NAT8: the weight's tile width
    fn("pk", pk);  // PK (DESIGN.md 2.103)
    fn("pk_mt", pk_mt);
    fn("pk_pb", pk_pb);
    fn("pk_ob", pk_ob);
    fn("pk_pcn0", pk_pcn0);  // TINY16: PK's compute test at the finest slice width
    fn("pk_rep", pk_rep);    // TINY17: PK in place of the th-row program's pick (no compute test)
}

template <class F>
void fields(BandsVariant& v, F&& fn) {
    auto& [swap, act, compact, l1b, snd] = v;
    fn("swap", swap);
    fn("act", act);
    fn("compact", compact);
    fn("l1b", l1b);
    fn("snd", snd);  // R2D5 (DESIGN.md 2.66): GATHER's forced sender count; absent in older plans (read as 0)
}

template <class F>
void fields(PlanC& p, F&& fn) {
    auto& [mode, t_us, t_bands, tile_h, Mt, blocks, P, cs, ks, variant, chunks, cfg1d, terms] = p;
    (void)t_bands;  // TINY12: planning only (the BANDS-vs-BANDS price), not part of a stored plan
    fn("mode", mode);
    fn("t_us", t_us);
    fn("tile_h", tile_h);
    fn("Mt", Mt);
    fn("blocks", blocks);
    fn("P", P);
    fn("cs", cs);
    fn("ks", ks);
    fn("variant", variant);
    fn("chunks", chunks);
    fn("cfg1d", cfg1d);
    fn("terms", terms);
}

template <class F>
void fields(CallPlan& p, F&& fn) {
    auto& [plan, half32, rm_tiled, act_after] = p;
    fn("plan", plan);
    fn("half32", half32);
    fn("rm_tiled", rm_tiled);    // NAT13
    fn("act_after", act_after);  // NAT13
}

template <class F>
void fields(L1sChoice& c, F&& fn) {
    auto& [gather, P, cs, ks, variant, s_force, interleaved, native2d] = c;
    fn("gather", gather);
    fn("P", P);
    fn("cs", cs);
    fn("ks", ks);
    fn("variant", variant);
    fn("s_force", s_force);
    fn("interleaved", interleaved);
    fn("native2d", native2d);
}

// ---- generic encode / decode
template <class T>
struct is_opt : std::false_type {};
template <class T>
struct is_opt<std::optional<T>> : std::true_type {};
template <class T>
struct is_vec : std::false_type {};
template <class T, class A>
struct is_vec<std::vector<T, A>> : std::true_type {};
template <class T>
struct is_pair : std::false_type {};
template <class A, class B>
struct is_pair<std::pair<A, B>> : std::true_type {};

[[noreturn]] void bad(const std::string& at) {
    throw std::invalid_argument("automatmul: plan file: field " + at + " is missing or has the wrong type");
}

template <class T>
json enc(const T& v) {
    if constexpr (std::is_same_v<T, bool>) {
        return json(v);
    } else if constexpr (std::is_enum_v<T>) {
        return json(int64_t(v));
    } else if constexpr (std::is_floating_point_v<T>) {
        if (std::isfinite(v)) {
            return json(double(v));
        }
        return json(std::isnan(v) ? "nan" : (v > 0 ? "inf" : "-inf"));
    } else if constexpr (std::is_integral_v<T>) {
        return json(v);
    } else if constexpr (std::is_same_v<T, std::string>) {
        return json(v);
    } else if constexpr (is_opt<T>::value) {
        return v ? enc(*v) : json(nullptr);
    } else if constexpr (is_vec<T>::value) {
        json a = json::array();
        for (const auto& x : v) {
            a.push_back(enc(x));
        }
        return a;
    } else if constexpr (is_pair<T>::value) {
        json a = json::array();
        a.push_back(enc(v.first));
        a.push_back(enc(v.second));
        return a;
    } else {
        json o = json::object();
        // (fields only reads through the references here)
        fields(const_cast<T&>(v), [&o](const char* n, auto& x) { o[n] = enc(x); });
        return o;
    }
}

template <class T>
void dec(const json& j, T& v, const std::string& at) {
    if constexpr (std::is_same_v<T, bool>) {
        if (!j.is_boolean()) {
            bad(at);
        }
        v = j.get<bool>();
    } else if constexpr (std::is_enum_v<T>) {
        if (!j.is_number_integer()) {
            bad(at);
        }
        v = T(j.get<int64_t>());
    } else if constexpr (std::is_floating_point_v<T>) {
        if (j.is_number()) {
            v = T(j.get<double>());
        } else if (j.is_string()) {
            const auto s = j.get<std::string>();
            if (s == "nan") {
                v = std::numeric_limits<T>::quiet_NaN();
            } else if (s == "inf") {
                v = std::numeric_limits<T>::infinity();
            } else if (s == "-inf") {
                v = -std::numeric_limits<T>::infinity();
            } else {
                bad(at);
            }
        } else {
            bad(at);
        }
    } else if constexpr (std::is_integral_v<T>) {
        if (!j.is_number_integer()) {
            bad(at);
        }
        v = j.get<T>();
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (!j.is_string()) {
            bad(at);
        }
        v = j.get<std::string>();
    } else if constexpr (is_opt<T>::value) {
        if (j.is_null()) {
            v.reset();
        } else {
            typename T::value_type x{};
            dec(j, x, at);
            v = std::move(x);
        }
    } else if constexpr (is_vec<T>::value) {
        if (!j.is_array()) {
            bad(at);
        }
        v.clear();
        for (size_t i = 0; i < j.size(); ++i) {
            typename T::value_type x{};
            dec(j[i], x, at + "[" + std::to_string(i) + "]");
            v.push_back(std::move(x));
        }
    } else if constexpr (is_pair<T>::value) {
        if (!j.is_array() || j.size() != 2) {
            bad(at);
        }
        dec(j[0], v.first, at + "[0]");
        dec(j[1], v.second, at + "[1]");
    } else {
        if (!j.is_object()) {
            bad(at);
        }
        fields(v, [&j, &at](const char* n, auto& x) {
            const auto it = j.find(n);
            if (it == j.end()) {
                // R2D5: a plan exported before BandsVariant::snd (default 0); NAT8: before Cfg::tw (32x32 tiles);
                // PK: before Cfg::pk* (0: off)
                if (std::string_view(n) == "snd" || std::string_view(n) == "tw" || std::string_view(n).starts_with("pk")) {
                    return;
                }
                bad(at + "." + n);
            }
            dec(*it, x, at + "." + n);
        });
    }
}

}  // namespace

nlohmann::json encode(const CallPlan& p) { return enc(p); }
nlohmann::json encode(const L1sChoice& c) { return enc(c); }

CallPlan decode_call(const nlohmann::json& j) {
    CallPlan p;
    dec(j, p, "call");
    return p;
}

L1sChoice decode_l1s(const nlohmann::json& j) {
    L1sChoice c;
    dec(j, c, "l1s");
    return c;
}

}  // namespace ttnn::experimental::prim::automatmul::cost::plan_json
