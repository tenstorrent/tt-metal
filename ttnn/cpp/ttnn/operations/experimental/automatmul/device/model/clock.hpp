// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// AICLK under the TDP contour (port of _cost2d.clock / solve_clock / contour_from_probe / censor / use_contour): the
// clock at an activity G (busy core-cycles per second) by precision, and the fixed point f = clock(activity(T(f))) the
// cost models solve. The contour is per die (_clockcal: AMM_DIE_CONTOUR, the cache); the default is die p03t08's.
//
// The model (DESIGN §1.8, §2.0 "Clock", §2.10): AICLK is set by the firmware's TDP loop, so f is a function of the
// load's power, and power is counted in busy core-cycles per second G. The callers form
//   busy = compute cycles x duty_k(precision, FPU duty) x in0_k(activation format) + k_dram_b() per DRAM byte +
//   k_noc_b() per NoC-only byte
// (CAL2, DESIGN §2.72: the role probes' terms, below; the cost models cost1d / cost2d / cost_bands / cost_rows form it), divide by the period T to
// get G = busy / (T us x 1e3), and read f = clock(dtype, fid, G) off the die's contour: piecewise linear in G per
// precision, F_MAX below the measured range, never below F_MIN (the firmware floor). The period itself depends on f
// (cycles / f), so f is a fixed point f = clock(busy / T(f)); g(f) = clock(...) - f falls with f, so the root is
// unique.
// Two solvers: solve_clock (regula falsi, Illinois, over a run per trial clock: the estimates, 3-6 runs) and
// fixed_clock (closed form where the period is a max of a + b / f terms: the bounds and the closed-form prices;
// DESIGN §2.36 PSF step 4, §2.38).
// Units: f in GHz; G in 1e9 busy core-cycles per second (core-GHz: G = cores x f when every core is busy); busy in
// core-cycles; T in us (so G = busy / (T x 1e3)).
// Provenance of the default contour: Measured die qb2-120-p03t08, tt-metal's L1-resident 2D matmul at 32 / 55 / 88 /
// 110 cores under the 125 W TDP (perf-data/raw/ttop_same/amm10/tdp_probe.jsonl) x cycles per tile pair on 8 cores
// at 1.35 GHz (amm10/cyc_probe.jsonl). DESIGN §1.8, §2.10.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::experimental::prim::automatmul::clk {

// GHz AICLK cap. Spec + Measured: CAT CLK-1 (AICLK max 1.35 GHz). DESIGN §1.8.
inline constexpr double F_MAX = 1.35;     // GHz AICLK cap
// GHz firmware floor: p300c asic_fmin = 800 MHz in every table of bundles 19.2-19.17; aiclk_ppm.c clamps the target to
// >= fmin, and no kernel-NOP throttler runs at the floor. Spec: tt-zephyr-platforms spirom_data_tables, bh_arc
// aiclk_ppm.c / throttler.c; tt-regen-spec hw/blackhole/perf.yaml. DESIGN §1.8 "AICLK floor 0.800 GHz (CLK)", §2.10.
inline constexpr double F_MIN = 0.800;    // GHz firmware floor (asic_fmin)
// A probe point within 2 % of F_MIN reads the clamp, not a TDP equilibrium: the 1 ms DVFS loop dithers above the floor
// (Measured: p01t01 110-core points 0.806-0.815; a deeply clamped load reads 0.800, MEAS_cp s12). DESIGN §1.8, §2.10.
inline constexpr double F_CENSOR = 0.02;  // a probe point within 2 % of F_MIN is on the clamp

// CLK (DESIGN §2.47): a pinned AICLK. A model run with the clock forced (e.g. tt_umd arc_msg 0x33, prefill) runs at
// that clock whatever its activity: the clock is flat, not the TDP contour. all: every die in use is pinned (clock()
// returns f); else the slowest die sets the time (as merge_min): min(f, the contour's clock). CAL (§2.57): per
// MeshDevice, in its Model (die_contour.cpp: amm.set_clock, else AMM_AICLK_MHZ; the whole mesh, so all is true there);
// set_pin sets the process default model's (outside any ModelScope). A new model has a new generation, so curve_cached
// re-derives.
struct Pin {
    double f = 0.0;  // GHz, F_MIN <= f <= F_MAX
    bool all = true;
};
void set_pin(std::optional<Pin> p);
std::optional<Pin> pin();  // the pin of the model in use (model())
// the pinned clock when every die in use is pinned (the clock is that constant), else nullopt
std::optional<double> flat_pin();
// the clock a price without a clock solve takes (plan_batched / plan_sparse): the pinned clock, else F_MAX (a pinned
// clock is also an upper bound on the clock of a die that is not pinned)
double price_clock();

using Point = std::pair<double, double>;  // (AICLK GHz, G busy core-cycles / s)
using Key = std::pair<std::string, std::string>;  // (dtype "bf16" | "bf8" | "bf4", fidelity)
using Contour = std::map<Key, std::vector<Point>>;

// CAL (DESIGN §2.57): the clock model of one MeshDevice. Every planning entry with a device (native_matmul, mlp, the
// collectives, plan_info) runs under a ModelScope of its device's model, so a plan depends only on its own device's
// contour and pin: opening another device, or a submesh, never changes it. Outside any scope (offline tools, tests
// without a device) the functions here read the process default model: the default contour, no pin, changed only by
// use_contour / reset_contour / apply / set_pin.
struct Model {
    Contour contour;         // the default contour overlaid with the device's own (cache record, Galaxy record)
    std::optional<Pin> pin;  // the device's pinned clock (amm.set_clock, AMM_AICLK_MHZ): every die of the mesh
    uint64_t cid = 0;        // the contour's content hash: the same in every process for one contour (plan-cache keys)
    uint64_t gen = 0;        // unique per model (curve_cached)
};
using ModelPtr = std::shared_ptr<const Model>;
// own: the device's contour (nullopt: the default); cid: ignored (Model::cid is the contour's content hash)
ModelPtr make_model(const std::optional<Contour>& own, std::optional<Pin> pin, uint64_t cid);
uint64_t new_contour_id();
// one device's current model, shared by the device's weight layouts (WeightLayout::clock): set_clock / calibrate
// replace the model in place
class ModelSlot {
public:
    explicit ModelSlot(ModelPtr m) : m_(std::move(m)) {}
    ModelPtr get() const {
        std::lock_guard<std::mutex> lock(mu_);
        return m_;
    }
    void set(ModelPtr m) {
        std::lock_guard<std::mutex> lock(mu_);
        m_ = std::move(m);
    }

private:
    mutable std::mutex mu_;
    ModelPtr m_;
};
// the model the clock functions read on this thread: the innermost ModelScope's, else the process default
const Model& model();
ModelPtr model_ptr();  // the same, owned
class ModelScope {
public:
    explicit ModelScope(ModelPtr m);  // nullptr: no change (the enclosing model stays)
    ~ModelScope();
    ModelScope(const ModelScope&) = delete;
    ModelScope& operator=(const ModelScope&) = delete;

private:
    ModelPtr m_;
    const Model* prev_ = nullptr;
    bool set_ = false;
};

// {(dtype, fid): ((cores, TFLOPS), ...)} and cycles per tile pair -> contour (_cost2d.contour_from_probe)
// G = TFLOPS x 1e3 x cycles per pair / 65536 (a 32x32x32 tile pair is 65536 flops); f = G / cores (each core busy).
Contour contour_from_probe(
    const std::map<Key, std::vector<std::pair<int, double>>>& tflops, const std::map<Key, double>& cyc);
const Contour& tdp_p03t08();
// the contour of the model in use (CAL: the ModelScope's device's, else the process default); use_contour merges a
// die's points over the default's
const Contour& tdp();
void use_contour(const Contour& c);
void reset_contour();  // back to tdp_p03t08()
std::vector<Point> censor(std::vector<Point> pts);

// ISR-7 dst16: a bf16 Dst reads the "fid|d16" contour (calibrate_clock's bf16-Dst probe) when present
// AICLK (GHz) at gcyc busy core-cycles per second on the contour in use (fallbacks: bf8 of that fidelity, then bf8
// HiFi2). Linear between points, clamped to >= F_MIN. Mechanism: the busy-cycle power model (MEAS_cp s2: automatmul's
// kernel draws the probe kernel's power per busy cycle, 1.00 +- 0.03). DESIGN §1.8, §2.10, §2.25 ISR-7.
double clock(const std::string& dtype, const std::string& fid, double gcyc, bool dst16 = false);

// ---- per-die contour (port of _clockcal's cache logic; the die identity comes from the caller)
// power per busy cycle by FPU duty (_cost2d.duty_k)
// il: _cost2d.DUTY_K_IL (ACT's points below the 2D range; the 1D interleaved read, NTP)
// Power per busy cycle relative to the contour kernel (k = 1 at its 1x4 duty) as a function of the FPU duty d = MVMUL
// cycles / kernel cycles; piecewise linear in d, extrapolated with the end segments, floored at 0.5 (clock.cpp: the
// tables and their sources). DESIGN §1.8 "Power per busy cycle", §2.10 CLK, §2.28 ACT, §2.30 NTP.
double duty_k(const std::string& dtype, const std::string& fid, double d, bool il = false);
// TINY4 (DESIGN.md 2.78 (b)): power per busy cycle of a th-row (8 / 16) activation tile's matmul, by its FPU duty d
// (8 x phases MVMUL cycles per pair / the pair's cycles, as duty_k's) and its subblock class (sub_class: 0 a 1 x 1, 1 a
// wide subblock (sw >= sh), 2 a tall one): measured points only (calibrate role "mm:<th>:<sh>x<sw>", clock.cpp), linear
// between a class's points, the end point's k beyond them (no extrapolation); a class without points reads its
// (precision, th) points merged; a precision without points (by fidelity, as duty_k) or th >= 32: duty_k (il). Debug hook
// TINY_K=0: duty_k for every tile height (A / B).
int sub_class(int64_t sh, int64_t sw);
double duty_k_th(const std::string& dtype, const std::string& fid, double d, uint32_t th, int sub, bool il = false);
// TINY11 (DESIGN.md 2.97): the BANDS loop's own power per busy cycle on th-row (8 / 16) tiles, by its FPU duty d (as
// duty_k_th's) : measured on the BANDS program itself (the clock the TDP limiter settles at, sysfs AICLK, against the
// die's contour; Galaxy TINY11 power job), linear between the measured points, the end point's k beyond them; a
// (precision, th) without BANDS points: duty_k_th. Debug hook TINY_KB=0: duty_k_th (TINY10's pricing, A / B).
double duty_k_bands(const std::string& dtype, const std::string& fid, double d, uint32_t th, int sub);
// the least of duty_k_th over the three classes (a lower bound of the activity whatever the subblock)
double duty_k_th_min(const std::string& dtype, const std::string& fid, double d, uint32_t th, bool il = false);
// duty_k_knots' counterpart: the points of every class of (dtype, fid, th) (th >= 32 or no points: duty_k_knots)
std::vector<double> duty_k_knots_th(const std::string& dtype, const std::string& fid, uint32_t th, bool il = false);
// CAL2 (DESIGN §2.72): the activation format's FPU power. The contour kernel (calibrate.cpp's probe) multiplies a bf16
// activation; the multiplier's switching power per busy cycle depends on the operands' live mantissa bits, so a plan's
// compute busy cycles count at in0_k of its activation's format: 1 at bf16, below 1 at bf8 / bf4, above 1 at fp32.
// act_bpd: the activation's bytes per datum in its tiles (hw::dt_tile_bytes / (th x 32): fp32 4, bf16 2, bf8 34 / 32,
// bf4 18 / 32). Measured (class M): CAL-1's role probe "in0:<fmt>" against its bf16 twin, same die and session, QB2 and
// Galaxy (clock.cpp: the points).
double in0_k(double act_bpd);
// CAL2 (DESIGN §2.72): busy core-cycle equivalents per DRAM byte (read or written) and per NoC-only byte (an L1-to-L1
// transfer or a multicast, counted once), relative to the contour kernel's busy FPU cycle. Measured (class M): the role
// probes "dram_tile:<b>" / "dram_strip:<b>" (DRAM) and "noc_far:<b>" (an L1 read ~11 hops away, a multicast row's
// path) against the contour kernel on the same die and session (clock.cpp: the points). Every cost model's TDP
// activity (cost1d / cost2d / cost_bands / cost_rows / ccl_model) takes its byte terms from these (k_dram_b / k_noc_b).
// QB2 (exabox 291532, qb2-120-p03t06 dies 0-3, 55 / 88 cores, bf8 LoFi, 8-32 KB per K block): DRAM 32 points
// (tile pages 0.0182, strips 0.0175), mean 0.0178 (sd 0.003); noc_far 16 points, mean 0.0147 (sd 0.0035); noc_near
// 0.0036. Galaxy (291533, a09u08 chips 0 / 20, 32 cores): 0.0124 / 0.0117 / 0.0014, read on a 32-to-55-core chord of a
// contour that bends sharply above 32 cores (the chord's slope 42 against >= 53 locally): a lower bound, consistent
// with QB2's within that bias. One constant for both platforms (the same silicon; ratios die-independent, §2.10): QB2's,
// whose contour points 22 cores apart read the local slope. DESIGN §2.72.
inline constexpr double K_DRAM_B = 0.0178;
inline constexpr double K_NOC_B = 0.0147;
// the form before CAL2 (MEAS_cp s3: AICLK -1.2 % per 100 GB/s of paced DRAM reads on the bf8 LoFi contour): the default
// while the hook CAL2 is off
inline constexpr double K_DRAM_B_CPS3 = 0.022, K_NOC_B_CPS3 = 0.011;
// debug hook CAL2 (_debug.py): "1" prices the TDP activity with the role terms (in0_k, K_DRAM_B, K_NOC_B); default off
// (held: two of its five device-checked pick moves measured slower on QB2, DESIGN §2.72 "Device"): in0_k = 1 and the
// CP s3 per-byte constants
bool cal2_roles();
double k_dram_b();  // CAL2=1: K_DRAM_B, else K_DRAM_B_CPS3
double k_noc_b();   // CAL2=1: K_NOC_B, else K_NOC_B_CPS3
// NAT25 (DESIGN.md 2.99.4): busy core-cycle equivalents per DRAM write request (a NoC write packet and its GDDR write
// command), on top of its bytes (k_dram_b): a row-major output's small row segments draw per request, not per byte.
// Measured (class M; Galaxy 75 W, profiler-free stamps: the clock = cycles / us over two trace lengths, busy = the
// contour's G at that clock x the period): the same 2D plan with the in-place weight's column-permuted row writes (one
// 64 B request a tile row) against its natural-order writes (one request a block row), every other activity equal (the
// tiled-output twins differ by 1.004): q27_o_p512 +75776 requests +0.164e6 / +0.165e6 busy (298743 a09u08 / 298775
// a09u20, two dies), l70_wo_p1k +57344 requests +0.125e6 (298775): 2.17 / 2.18 / 2.19 a request. Read requests: not
// resolved (q27_o's tiled twins, ~7.4 k more tile reads natw: |d| < 0.5 %), not counted. Debug hook WREQ=0: off (A / B)
inline constexpr double K_WREQ = 2.18;
double k_wreq();  // K_WREQ, or 0 under WREQ=0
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
// (the 0.5 W tolerance is a software choice that separates distinct caps such as 75 W vs 130 W; DESIGN §2.21 GLX)
std::optional<Contour> read_cache(const std::string& path, const std::optional<std::string>& fw = std::nullopt,
                                  std::optional<double> tdp = std::nullopt);
std::string cache_dir();                      // AMM_CACHE_DIR or ~/.cache/automatmul
std::string cache_path(const std::string& key);  // contour_<key>.json (a key over 160 characters: contour_mesh<n>_<hash>.json)
std::string key_of(const std::vector<uint64_t>& chip_ids);  // "+".join("%016x")
// AMM_DIE_CONTOUR, else the cache of key, else nullopt (_clockcal.resolve)
std::optional<Contour> resolve(const std::optional<std::string>& key, const std::optional<std::string>& fw = std::nullopt,
                               std::optional<double> tdp = std::nullopt);
// Pointwise minimum over dies: the slowest die sets an SPMD program's time. DESIGN §2.10 "Mesh".
Contour merge_min(const std::vector<Contour>& contours);
// the process default model's contour: the default overlaid with the pointwise minimum of the given contours
// (_clockcal.apply; CAL: offline tools only, the op keeps one model per MeshDevice)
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
// the same, kept per thread until the model in use changes (contour_generation: the model's generation, unique per
// model); the reference is valid until the next call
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
    if (c.pieces.size() == 1 && c.pieces[0].b == 0.0 && !c.pieces[0].lo) {  // CLK: a pinned clock, flat: f is that
        return {c.pieces[0].a, T(c.pieces[0].a)};
    }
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
// Regula falsi with the Illinois halving on g(f) = act - f (falls with f). g(F_MAX) >= 0: F_MAX. Else the clock at
// F_MAX's activity is a lower bracket (activity is highest at F_MAX), clamped to F_MIN. tol 5e-4 GHz (BANDS / ROWS
// pass 1e-3) is the solve's resolution, which TIE = 5e-4 matches (DESIGN §2.0 "Ties"); iters bounds the runs. Returns
// the lower end fl: the highest clock known not to exceed the fixed point. DESIGN §2.0 "Clock", §2.10.
template <typename State>
struct SolveResult {
    double f = 0, T = 0;
    State state;
};

template <typename State, typename Run, typename Act>
SolveResult<State> solve_clock(Run run, Act act, double f_max = F_MAX, double tol = 5e-4, int iters = 10,
                               double f_lo = 0.0) {
    // CLK: a pinned clock needs no case here: act() returns the pin p, so below F_MAX the bracket's low end is p itself
    // (g(p) = 0: two runs, F_MAX then p, the same path as a contour flat at p; BANDS / ROWS carry state from one run to
    // the next, DESIGN §2.38) and at F_MAX one run (every caller passes f_lo 0 <= p)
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
