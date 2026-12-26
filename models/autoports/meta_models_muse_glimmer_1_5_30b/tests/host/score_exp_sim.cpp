// The exps of tt/kernels/prefill/score_exp.hpp on a model of the Blackhole SFPU: decodes the instruction words the kernel issues, cycle by
// cycle, with SFPLOADMACRO schedules. DEST is 32-bit as in the kernel, so scores are fp32: every bf16 value with |x| <= 43.8 and 4 million
// random fp32 values up to there must give the same bits from both versions, also with random gaps
// in the issue; two operations on one unit, a read of a product in the cycle after it, two writes of a register in one cycle, or an
// issued instruction dropped for a scheduled one stop the run. Rules: github.com/tenstorrent/tt-isa-documentation (SFPLOADMACRO, SFPMAD,
// VectorUnit, VectorUnitMAD). What it cannot show: that the documentation describes the chip. That is the device test's job.
// g++ -std=c++20 -O2 -w -I$TT_METAL_HOME/tt_metal/tt-llk/tt_llk_blackhole/common/inc -I$TT_METAL_HOME/runtime/sfpi/include score_exp_sim.cpp
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define TT_ALWAYS_INLINE inline
std::vector<uint32_t> prog;
namespace ckernel { inline bool is_valid(uint32_t v, uint32_t bits) { return v < (1u << bits); } }
#define __builtin_rvtt_ttinsn(IP, ENC, F, D, S) prog.push_back(ENC)
#include "ckernel_ops.h"
#undef TTI_INSN
#undef TT_INSN
#define TTI_INSN(ENC) prog.push_back(ENC)
#define TT_INSN(ENC) prog.push_back(ENC)
namespace sfpi { typedef int v; }
#include "sfpi_constants.h"
namespace p_sfpu { enum : uint32_t { LREG0, LREG1, LREG2, LREG3, LREG4, LREG5, LREG6, LREG7, LCONST_0 = 9, LCONST_1 = 10, LREG12 = 12, LREG13, LREG14 }; }
namespace InstrModLoadStore { enum : uint32_t { DEFAULT = 0 }; }
constexpr uint32_t ADDR_MOD_6 = 6, ADDR_MOD_7 = 7;
struct NoExec {};
template <class T, class F> void load_replay_buf(uint32_t a, uint32_t n, F f) { TTI_REPLAY(a, n, 0, 1); f(); }
namespace sfpu { inline void _sfpu_load_config32_(uint32_t r, uint32_t hi, uint32_t lo) { TTI_SFPLOADI(0, 10, lo); TTI_SFPLOADI(0, 8, hi); TTI_SFPCONFIG(0, r, 0); } }
#define SCORE_EXP_HOST
#include "../../tt/kernels/prefill/score_exp.hpp"

constexpr int N = 256;  // lanes; a row pair of DEST is one vector here
using V = std::array<uint32_t, N>;
[[noreturn]] void die(const char* m, long c) { printf("FAIL cycle %ld: %s\n", c, m); exit(1); }

uint32_t mad(uint32_t a, uint32_t b, uint32_t c) {  // VectorUnitMAD.md, Blackhole
    auto E = [](uint32_t x) { return int(x >> 23 & 255); };
    const int ea = E(a), eb = E(b), ec = E(c);
    if (ea == 255 || eb == 255 || ec == 255) return 0x7fc00000;  // only garbage of junk registers gets here
    const uint32_t ms = (a ^ b) >> 31, cs = c >> 31;
    const int raw = ea + eb - 127;
    const bool mz = !ea || !eb || raw < 0;
    const int me = mz ? 0 : std::min(raw, 255);
    if (me == 255) return ms << 31 | 0x7f800000;
    const int mx = std::max(me, ec), sm = mx - me, sc = mx - ec, m_sh = (mz || sm >= 32) ? 31 : sm, c_sh = sc >= 32 ? 31 : sc;
    auto man = [](uint32_t x, int e) -> uint64_t { return e ? 0x800000 | (x & 0x7fffff) : 0; };
    const uint64_t p = man(a, ea) * man(b, eb);
    const uint32_t pc = (p >> 21 << 1) | ((p & 0x1fffff) != 0), cc = man(c, ec) << 3;
    uint32_t am = pc >> m_sh, ac = cc >> c_sh;
    if ((pc & ((1u << m_sh) - 1)) && am) am |= 1;
    if ((cc & ((1u << c_sh) - 1)) && ac) ac |= 1;
    const int32_t sum = (ms ? -int32_t(am) : int32_t(am)) + (cs ? -int32_t(ac) : int32_t(ac));
    const uint32_t mag = std::abs(sum);
    if (!mag) return (ms & cs) << 31;
    const int l = std::countl_zero(mag) - 3;
    const bool sub = mx + 2 == l;
    const uint32_t nm = mag << (sub ? l - 1 : l), rd = (nm >> 5) + ((nm >> 4 & 1) && (nm & 0x2f));
    const int ex = mx + 2 - l + (rd >> (sub ? 23 : 24) & 1);
    if (ex >= 255) return uint32_t(sum < 0) << 31 | 0x7f800000;
    return uint32_t(sum < 0) << 31 | (ex <= 0 ? 0 : uint32_t(ex) << 23 | (rd & 0x7fffff));
}
uint32_t shift(uint32_t x, int32_t n) { return n >= 0 ? x << (n & 31) : x >> (-n & 31); }
uint32_t cast(uint32_t c) {
    const uint32_t mg = c & 0x7fffffff, lz = mg ? std::countl_zero(mg) : 157, nm = mg << (lz & 31);
    uint32_t d = (c & 0x80000000) + ((157 - lz) << 23) + (nm >> 8);
    return d + ((nm >> 7 & 1) && (nm & 0x17f));
}
uint32_t to_bf16(uint32_t x) {
    const uint32_t e = x >> 23 & 255;
    if (!e) return 0;
    if (e == 255) return x & 0xff800000;
    const uint32_t d = x & 0xffff;
    return x - d + (d > 0x8000 || (d == 0x8000 && (x >> 16 & 1)) ? 0x10000 : 0);  // see main: the documented tie rule is tried too
}
bool tie_up = false;

enum Unit { LOAD, SIMPLE, MAD, ROUND, STORE, NONE };
struct Op { uint32_t w; Unit u; uint32_t va, vb, vc, vd; bool sched; uint32_t addr; };
struct Sfpu {
    V L[17]{};
    std::vector<V> dest;
    uint32_t seq[4]{}, tmpl[4]{}, misc = 0;
    uint32_t replay[32]{};
    int64_t rwc = 0;
    long cyc = 0, issued = 0;
    struct Pend { Op o; int delay; bool ready; };
    std::vector<Pend> pend;
    int late = -1; bool late_sched = false; V late_v{};  // product that lands at the end of this cycle
    std::mt19937 rng{1};
    double gap = 0;

    static Unit unit(uint32_t op) {
        switch (op) {
            case 0x70: case 0x71: case 0x93: return LOAD;
            case 0x84: return MAD;
            case 0x8e: case 0x94: return ROUND;
            case 0x72: return STORE;
            case 0x8f: return NONE;
            case 0x91: return SIMPLE;
            default: return SIMPLE;
        }
    }
    static Op decode(uint32_t w) {
        const uint32_t op = w >> 24;
        Op o{w, unit(op), w >> 16 & 15, w >> 12 & 15, w >> 8 & 15, w >> 4 & 15, false, 0};
        if (op == 0x70 || op == 0x71 || op == 0x72) o.vd = w >> 20 & 15;
        return o;
    }
    static bool dyadic(uint32_t op) { return op == 0x82 || op == 0x83 || op == 0x7a; }  // SETEXP, SETMAN, SHFT: B is the destination
    std::vector<uint32_t> reads(const Op& o) {
        const uint32_t op = o.w >> 24, mod = o.w & 15;
        switch (op) {
            case 0x84: return {o.va, o.vb, o.vc};
            case 0x94: return {o.vb, o.vc};
            case 0x82: case 0x83: case 0x7a: return {o.vb, o.vc};
            case 0x77: case 0x78: case 0x90: case 0x8e: return {o.vc};
            case 0x72: return {o.vd};
            case 0x91: return {0};
            default: return {};
        }
    }
    // one cycle: an issued operation (or none) and the scheduled ones that are due
    void cycle(const uint32_t* w) {
        std::vector<Op> now;
        for (size_t i = 0; i < pend.size();) {
            if (pend[i].ready) { now.push_back(pend[i].o); pend.erase(pend.begin() + i); } else ++i;
        }
        Op is{};
        if (w) {
            is = decode(*w);
            if (!dyadic(*w >> 24)) {} else is.vb = is.vd;
            ++issued;
            for (auto& p : pend) if (--p.delay == 0) p.ready = true;
            const bool is_tmpl = is.u != NONE && (*w >> 24) != 0x91 && (*w >> 24) != 0x93 && is.vd >= 12 && is.u != STORE;
            if (is_tmpl) { tmpl[is.vd - 12] = *w; w = nullptr; }
            else if (is.u != NONE) now.push_back(is);
        }
        // conflicts
        for (size_t i = 0; i < now.size(); ++i)
            for (size_t j = i + 1; j < now.size(); ++j) {
                if (now[i].u == now[j].u) die("two operations on one unit", cyc);
                const bool sr = (now[i].u == SIMPLE && now[j].u == ROUND) || (now[i].u == ROUND && now[j].u == SIMPLE);
                if (sr && (now[i].vd == 16) == (now[j].vd == 16)) die("simple and round unit write the same kind of register", cyc);
            }
        const int was_late = late; const bool was_sched = late_sched; const V was_v = late_v;
        late = -1;
        struct W { uint32_t r; V v; };
        std::vector<W> wr;
        for (const Op& o : now) {
            for (uint32_t r : reads(o)) if (int(r) == was_late) die("read of a product in the cycle after it", cyc);
            const uint32_t op = o.w >> 24, mod = o.w & 15;
            V d{};
            const V &a = L[o.va], &b = L[o.vb], &c = L[o.vc];
            switch (op) {
                case 0x70: case 0x93: {
                    const uint32_t am = o.w >> 13 & 7, imm = o.w & 0x3ff;
                    const uint32_t row = (rwc + (imm & ~1u)) & 0x3ff;
                    if (imm & 1 && op == 0x70) die("odd row", cyc);
                    if (row / 2 >= dest.size()) die("row outside the tiles", cyc);
                    if (am == 6) rwc += 2; else if (am != 7) die("address mode", cyc);
                    const uint32_t vd = op == 0x70 ? o.vd : (o.w >> 20 & 3) | (imm & 1) << 2;
                    wr.push_back({vd, dest[row / 2]});
                    if (op == 0x93) schedule(o.w >> 22 & 3, vd, row);
                    break;
                }
                case 0x71: {
                    const uint32_t m = o.w >> 16 & 15, i = o.w & 0xffff;
                    d = L[o.vd];
                    for (auto& x : d) x = m == 8 ? (i << 16 | (x & 0xffff)) : m == 10 ? ((x & 0xffff0000) | i) : m == 1 ? ((i & 0x8000) << 16 | ((i >> 10 & 31) + 112) << 23 | (i & 0x3ff) << 13) : i << 16;
                    wr.push_back({o.vd, d}); break;
                }
                case 0x72: {
                    if (!o.sched) { const uint32_t am = o.w >> 13 & 7; const_cast<Op&>(o).addr = (rwc + (o.w & 0x3ff)) & 0x3ff; if (am == 6) rwc += 2; }
                    if (o.addr / 2 >= dest.size()) die("store outside the tiles", cyc);
                    dest[o.addr / 2] = L[o.vd]; break;
                }
                case 0x84: for (int i = 0; i < N; ++i) d[i] = mad(a[i], b[i], c[i]); if (mod) die("MAD mode", cyc); late = o.vd; late_sched = o.sched; late_v = d; break;
                case 0x77: for (int i = 0; i < N; ++i) d[i] = int32_t(c[i] >> 23 & 255) - 127; if (mod) die("EXEXP mode", cyc); wr.push_back({o.vd, d}); break;
                case 0x78: for (int i = 0; i < N; ++i) d[i] = (mod & 1 ? 0 : 1u << 23) + (c[i] & 0x7fffff); wr.push_back({o.vd, d}); break;
                case 0x7a: if (mod) die("SHFT mode", cyc); for (int i = 0; i < N; ++i) d[i] = shift(b[i], c[i]); wr.push_back({o.vd, d}); break;
                case 0x94: if (mod != 5) die("SHFT2 mode", cyc); for (int i = 0; i < N; ++i) d[i] = shift(b[i], c[i]); wr.push_back({o.vd, d}); break;
                case 0x82: if (mod != 2) die("SETEXP mode", cyc); for (int i = 0; i < N; ++i) d[i] = (c[i] & 0x807fffff) | (b[i] & 0x7f800000); wr.push_back({o.vd, d}); break;
                case 0x83: if (mod) die("SETMAN mode", cyc); for (int i = 0; i < N; ++i) d[i] = (c[i] & 0xff800000) | (b[i] & 0x7fffff); wr.push_back({o.vd, d}); break;
                case 0x90: if (mod) die("CAST mode", cyc); for (int i = 0; i < N; ++i) d[i] = cast(c[i]); wr.push_back({o.vd, d}); break;
                case 0x8e: if (mod != 1) die("RND mode", cyc); for (int i = 0; i < N; ++i) d[i] = tie_up ? ((c[i] >> 23 & 255) ? (c[i] & 0xffff0000) + ((c[i] & 0xffff) >= 0x8000 ? 0x10000 : 0) : 0) : to_bf16(c[i]); wr.push_back({o.vd, d}); break;
                case 0x91: {
                    const uint32_t r = o.vd, im = o.w >> 8 & 0xffff, v = mod & 1 ? im : L[0][0];
                    if (r < 4) tmpl[r] = v; else if (r < 8) seq[r - 4] = v; else if (r == 8) misc = v; else if (r >= 12 && r < 15) for (auto& x : L[r]) x = v; else die("SFPCONFIG", cyc);
                    break;
                }
                default: printf("opcode %x\n", op); die("unknown instruction", cyc);
            }
        }
        if (was_late >= 0) wr.push_back({uint32_t(was_late), was_v});
        for (size_t i = 0; i < wr.size(); ++i) for (size_t j = i + 1; j < wr.size(); ++j) if (wr[i].r == wr[j].r) die("two writes of a register in one cycle", cyc);
        for (auto& x : wr) L[x.r] = x.v;
        ++cyc;
    }
    void schedule(uint32_t m, uint32_t vd, uint32_t row) {
        if ((misc >> 8 & 15) != 15 || !(misc >> 4 >> m & 1)) die("macro configuration", cyc);
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = seq[m] >> 8 * i & 255, k = b & 7, dl = b >> 3 & 7;
            if (!b) continue;
            const Unit u = Unit(SIMPLE + i);
            for (auto& p : pend) if (p.o.u == u && p.delay == int(dl) && !p.ready) die("a schedule replaces another", cyc);
            Op o;
            if (i == 3) { if (k != 3) die("store byte", cyc); o = Op{0x72000000, STORE, 0, 0, 0, b & 64 ? 16u : vd, true, row}; }
            else {
                if (k < 4) die("sequence byte", cyc);
                o = decode(tmpl[k - 4]); o.sched = true;
                if (o.u != u) die("template on the wrong unit", cyc);
                if (dyadic(o.w >> 24)) o.vb = o.vd;
                if (b & 128) o.vb = vd; else o.vc = vd;
                o.vd = b & 64 ? 16 : vd;
            }
            pend.push_back({o, int(dl), dl == 0});
        }
    }
    void issue(uint32_t w) {
        while (gap > 0 && std::uniform_real_distribution<>(0, 1)(rng) < gap) cycle(nullptr);
        // the automatic stall sees issued operations only
        Op o = decode(w); if (dyadic(w >> 24)) o.vb = o.vd;
        if (late >= 0 && !late_sched && (w >> 24) != 0x8f && !(o.vd >= 12 && o.u != STORE)) for (uint32_t r : reads(o)) if (int(r) == late) { stalls++; cycle(nullptr); break; }
        cycle(&w);
    }
    long stalls = 0;
    void run(const std::vector<uint32_t>& p) {
        for (size_t i = 0; i < p.size(); ++i) {
            if (p[i] >> 24 != 0x04) { issue(p[i]); continue; }
            const uint32_t st = p[i] >> 14 & 1023, n = p[i] >> 4 & 1023;
            if (p[i] & 1) { if (st + n > 32 || i + n >= p.size()) die("replay buffer", cyc); std::copy_n(&p[i + 1], n, replay + st); i += n; }
            else for (uint32_t k = 0; k < n; ++k) issue(replay[st + k]);
        }
        for (int i = 0; i < 12; ++i) cycle(nullptr);  // the packer waits for an idle SFPU; no instruction comes to its help
        if (!pend.empty()) die("operations still wait at the end", cyc);
    }
};

int main() {
    std::vector<uint32_t> in;
    for (uint32_t h = 0; h < 65536; ++h) { const float x = std::bit_cast<float>(h << 16); if (std::fabs(x) <= 43.8f) in.push_back(h << 16); }
    const size_t inputs = in.size();
    std::mt19937 g{7};
    std::uniform_real_distribution<float> any(-43.8f, 43.8f);
    while (in.size() < inputs + (4u << 20)) in.push_back(std::bit_cast<uint32_t>(any(g)));
    std::shuffle(in.begin(), in.end(), g);
    double worst = 0;
    size_t kept = 0;
    for (int tiles : {1, 2, 4, 8}) for (int ties = 0; ties < 2; ++ties) for (double gap : {0.0, 0.02, 0.3, 0.7}) {
        tie_up = ties;
        const size_t rows = 32 * tiles;
        for (size_t at = 0; at < in.size(); at += rows * N) {
            Sfpu s[2];
            for (int v = 0; v < 2; ++v) {
                s[v].dest.resize(rows);
                for (size_t r = 0; r < rows; ++r) for (int l = 0; l < N; ++l) s[v].dest[r][l] = in[(at + r * N + l) % in.size()];
                for (auto& L : s[v].L) for (auto& x : L) x = g();  // garbage
                for (auto& x : s[v].L[9]) x = 0; for (auto& x : s[v].L[10]) x = 0x3f800000;
                s[v].gap = gap; s[v].rng.seed(g());
                prog.clear();
                if (v) score_exp_macro_init(); else score_exp_init();
                s[v].run(prog);
                const long c0 = s[v].cyc, i0 = s[v].issued, st0 = s[v].stalls;
                prog.clear();
                if (v) score_exp_macro(16 * tiles); else for (int f = 0; f < 4 * tiles; ++f) score_exp_face();
                s[v].run(prog);
                if (!gap && !at && !ties) printf("%d tiles, %s: %ld instructions, %ld stalls, %.2f cycles per vector\n", tiles, v ? "macro" : "short", s[v].issued - i0, s[v].stalls - st0, double(s[v].cyc - c0 - 12) / rows);
            }
            for (size_t r = 0; r < rows; ++r) for (int l = 0; l < N; ++l) {
                const uint32_t x = in[(at + r * N + l) % in.size()], a = s[0].dest[r][l], b = s[1].dest[r][l];
                kept |= a & 0xffff;
                if (a != b) { printf("x %g: short %08x macro %08x\n", std::bit_cast<float>(x), a, b); die("different bits", r); }
                const double e = std::exp(double(std::bit_cast<float>(x)));
                worst = std::max(worst, std::fabs(std::bit_cast<float>(a) / e - 1));
            }
        }
    }
    printf("OK: %zu scores, same bits from both, with and without gaps; largest relative error against exp %.4f\n", in.size(), worst);
    if (kept) die("a result is not bf16", 0);
}
