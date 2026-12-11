// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// AICLK under the TDP contour (port of _cost2d.clock / solve_clock / contour_from_probe / censor / use_contour): the
// clock at an activity G (busy core-cycles per second) by precision, and the fixed point f = clock(activity(T(f))) the
// cost models solve. The contour is per die (_clockcal: AMM_DIE_CONTOUR, the cache); the default is die p03t08's.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::experimental::prim::automatmul::clk {

inline constexpr double F_MAX = 1.35;     // GHz AICLK cap
inline constexpr double F_MIN = 0.800;    // GHz firmware floor (asic_fmin)
inline constexpr double F_CENSOR = 0.02;  // a probe point within 2 % of F_MIN is on the clamp

using Point = std::pair<double, double>;  // (AICLK GHz, G busy core-cycles / s)
using Key = std::pair<std::string, std::string>;  // (dtype "bf16" | "bf8" | "bf4", fidelity)
using Contour = std::map<Key, std::vector<Point>>;

// {(dtype, fid): ((cores, TFLOPS), ...)} and cycles per tile pair -> contour (_cost2d.contour_from_probe)
Contour contour_from_probe(
    const std::map<Key, std::vector<std::pair<int, double>>>& tflops, const std::map<Key, double>& cyc);
const Contour& tdp_p03t08();
// the contour in use (process-wide, as _cost2d.TDP); use_contour merges a die's points over it
const Contour& tdp();
void use_contour(const Contour& c);
void reset_contour();  // back to tdp_p03t08()
std::vector<Point> censor(std::vector<Point> pts);

// ISR-7 dst16: a bf16 Dst reads the "fid|d16" contour (calibrate_clock's bf16-Dst probe) when present
double clock(const std::string& dtype, const std::string& fid, double gcyc, bool dst16 = false);

// ---- per-die contour (port of _clockcal's cache logic; the die identity comes from the caller)
// power per busy cycle by FPU duty (_cost2d.duty_k)
// il: _cost2d.DUTY_K_IL (ACT's points below the 2D range; the 1D interleaved read, NTP)
double duty_k(const std::string& dtype, const std::string& fid, double d, bool il = false);
// PSF: the duties at which u * duty_k(c / u) (busy cycles at u core cycles) can change slope: the table's points and
// where a segment crosses the 0.5 floor (a lower bound of busy over u >= u0 is its least at u0 and these knots)
std::vector<double> duty_k_knots(const std::string& dtype, const std::string& fid, bool il = false);
// PSF: whether clock(dtype, fid, G, dst16) is non-increasing in the activity G on the contour in use, never below F_MIN
bool clock_monotone(const std::string& dtype, const std::string& fid, bool dst16 = false);
// {(dtype, fid): ((cores, f GHz, cycles per pair), ...)} -> contour (_cost2d.contour_from_mb1a)
Contour contour_from_mb1a(const std::map<Key, std::vector<std::array<double, 3>>>& points);
// a cache record ({"points": ...} or {"contour": {"dtype|fid": [[f, G], ...]}} or the plain map) -> contour
// (_clockcal.contour_from_record); the JSON text is parsed here
Contour contour_from_record_json(const std::string& json_text);
// nullopt: missing, unreadable, wrong format, or recorded for another firmware bundle (_clockcal.read_cache)
// GLX: also nullopt when the record's chip TDP limit (tdp_w) differs from tdp by more than 0.5 W (a contour is the
// activity at which vcore power reaches the limit: measured under one site cap it is wrong under another)
std::optional<Contour> read_cache(const std::string& path, const std::optional<std::string>& fw = std::nullopt,
                                  std::optional<double> tdp = std::nullopt);
std::string cache_dir();                      // AMM_CACHE_DIR or ~/.cache/automatmul
std::string cache_path(const std::string& key);  // contour_<key>.json
std::string key_of(const std::vector<uint64_t>& chip_ids);  // "+".join("%016x")
// AMM_DIE_CONTOUR, else the cache of key, else nullopt (_clockcal.resolve)
std::optional<Contour> resolve(const std::optional<std::string>& key, const std::optional<std::string>& fw = std::nullopt,
                               std::optional<double> tdp = std::nullopt);
Contour merge_min(const std::vector<Contour>& contours);
// the default contour overlaid with the pointwise minimum of the given per-device contours (_clockcal.apply)
void apply(const std::vector<Contour>& contours);

// PSF step 4 (DESIGN.md 2.36): the contour of one (dtype, fid, dst16) as linear pieces f = a + b G on [g0, g1],
// looked up once (clock() looks the contour up by string keys on every call); lo: the piece is max(F_MIN, a + b G)
struct Curve {
    struct Piece {
        double g0, g1, a, b;
        bool lo;
    };
    std::vector<Piece> pieces;
    bool monotone = false;  // clock_monotone: the fixed point below is unique
    double at(double G) const {
        for (const auto& p : pieces) {
            if (G <= p.g1) {
                const double v = p.a + p.b * G;
                return p.lo ? std::max(F_MIN, v) : v;
            }
        }
        const auto& p = pieces.back();
        const double v = p.a + p.b * G;
        return p.lo ? std::max(F_MIN, v) : v;
    }
};
Curve curve(const std::string& dtype, const std::string& fid, bool dst16 = false);
// the same, kept per thread until the contour in use changes (contour_generation: bumped by use_contour / reset /
// apply); the reference is valid until the next call
const Curve& curve_cached(const std::string& dtype, const std::string& fid, bool dst16 = false);
uint64_t contour_generation();

// The AICLK fixed point f = clock(busy / (T(f) 1e3)) in closed form, for a period T(f) that is convex and piecewise
// linear in 1 / f (a max of a + b / f terms and sums of such: every bound's and steady-state price's form) and a
// monotone contour: g(f) = clock(..) - f falls with f, so its root is unique. On a bracket where T is one line a + b / f
// (checked: T at the bracket's middle in 1 / f on the chord; T convex, so then linear on all of it) and the activity
// on one contour piece f = alpha + beta G, the root solves a quadratic: 1e3 a f^2 + (1e3 b - 1e3 alpha a - beta busy) f
// - 1e3 alpha b = 0. Otherwise the bracket is split (at a contour piece's end, else at its middle). T is evaluated a
// handful of times. -> (f, T(f))
template <typename TF>
std::pair<double, double> fixed_clock(TF T, double busy, const Curve& c) {
    auto act = [&](double t) { return c.at(busy / (t * 1e3)); };
    double fh = F_MAX, Th = T(fh);
    if (act(Th) >= fh) {
        return {fh, Th};
    }
    double fl = F_MIN, Tl = T(fl);
    if (act(Tl) <= fl) {
        return {fl, Tl};
    }
    for (int it = 0; it < 80; ++it) {
        const double xl = 1.0 / fl, xh = 1.0 / fh, xm = 0.5 * (xl + xh);
        const double fm = 1.0 / xm, Tm = T(fm);
        const double chord = Th + (Tl - Th) * (xm - xh) / (xl - xh);
        if (std::abs(Tm - chord) <= 1e-12 * std::max(1.0, std::abs(Tm))) {
            const double b = (Tl - Th) / (xl - xh), a = Th - b * xh;
            const double Gl = busy / (1e3 * (a + b / fl)), Gh = busy / (1e3 * (a + b / fh));
            // the contour pieces the activity crosses on [fl, fh] (G rises with f)
            const Curve::Piece* pc = nullptr;
            double split = 0.0;
            for (size_t i = 0; i < c.pieces.size(); ++i) {
                const auto& p = c.pieces[i];
                const bool last = i + 1 == c.pieces.size();
                if (Gl <= p.g1 || last) {
                    if (Gh <= p.g1 || last) {
                        pc = &p;
                    } else {
                        split = p.g1;
                    }
                    break;
                }
            }
            if (pc && !(pc->lo && pc->a + pc->b * Gh < F_MIN)) {
                const double A = 1e3 * a, B = 1e3 * b - 1e3 * pc->a * a - pc->b * busy, C = -1e3 * pc->a * b;
                double f = 0.0;
                if (A == 0.0) {
                    f = -C / B;
                } else {
                    const double d = std::sqrt(std::max(0.0, B * B - 4 * A * C));
                    const double q = -0.5 * (B + (B >= 0 ? d : -d));
                    const double r1 = q / A, r2 = q != 0.0 ? C / q : r1;
                    f = (r1 >= fl - 1e-12 && r1 <= fh + 1e-12) ? r1 : r2;
                }
                f = std::min(fh, std::max(fl, f));
                return {f, T(f)};
            }
            if (pc) {  // the F_MIN floor inside the bracket: split where the piece reaches it
                split = (F_MIN - pc->a) / pc->b;
            }
            if (split > Gl && split < Gh) {
                const double fs = b / (busy / (1e3 * split) - a);
                if (fs > fl && fs < fh) {
                    const double Ts = T(fs);
                    if (act(Ts) >= fs) {
                        fl = fs;
                        Tl = Ts;
                    } else {
                        fh = fs;
                        Th = Ts;
                    }
                    continue;
                }
            }
        }
        if (act(Tm) >= fm) {
            fl = fm;
            Tl = Tm;
        } else {
            fh = fm;
            Th = Tm;
        }
        if (fh - fl <= 1e-13 * fh) {
            break;
        }
    }
    return {fl, Tl};
}

// run(f) -> (T, state); act(T, state, f) -> the clock at that run's activity. -> the accepted iterate (f, T, state).
template <typename State>
struct SolveResult {
    double f = 0, T = 0;
    State state;
};

template <typename State, typename Run, typename Act>
SolveResult<State> solve_clock(Run run, Act act, double f_max = F_MAX, double tol = 5e-4, int iters = 10,
                               double f_lo = 0.0) {
    const double fh0 = f_max;
    double fh = fh0;
    auto [Th, sh] = run(fh);
    double gh = act(Th, sh, fh) - fh;
    if (gh >= 0) {
        return {fh, Th, std::move(sh)};
    }
    const double a0 = act(Th, sh, fh);
    double fl = std::max(F_MIN, std::min(fh, std::max(a0, f_lo)));
    auto [Tl, sl] = run(fl);
    double gl = act(Tl, sl, fl) - fl;
    if (gl <= 0) {
        return {fl, Tl, std::move(sl)};
    }
    int side = 0;
    for (int i = 0; i < iters; ++i) {
        if (fh - fl < tol) {
            break;
        }
        double fm = (fl * gh - fh * gl) / (gh - gl);
        fm = std::min(std::max(fm, fl + 0.1 * tol), fh - 0.1 * tol);
        auto [Tm, sm] = run(fm);
        const double gm = act(Tm, sm, fm) - fm;
        if (gm >= 0) {
            fl = fm;
            Tl = Tm;
            sl = std::move(sm);
            gl = gm;
            if (side == -1) {
                gh *= 0.5;
            }
            side = -1;
        } else {
            fh = fm;
            Th = Tm;
            sh = std::move(sm);
            gh = gm;
            if (side == 1) {
                gl *= 0.5;
            }
            side = 1;
        }
    }
    return {fl, Tl, std::move(sl)};
}

}  // namespace ttnn::experimental::prim::automatmul::clk
