// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// The hub core of the sparse layers on the host: d_b.hpp's item() (ROWS: s_d_b.hpp's, one row in the job) from the first histogram to the
// final list. The other 23 cores, the other three chips and the hub's compute threads are played here. Args: cases, print
#ifdef ROWS
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/s_d_b.hpp"
#else
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_b.hpp"
#endif
#include <algorithm>
#include <random>
#include <set>
#include <sys/mman.h>
using namespace dsa;
#ifdef ROWS
constexpr uint32_t aHIN = YIN, aHSUM = YSUM, aHXIN = YXIN, aHTOT = YTOT, aSEL = YSEL, aAMB = YAMB, aAX = YAX, aCUT = fb(0) + FCUT, aLIST = fb(0) + FLST, aHEAD = fb(0) + FHDR, aSCORES = SCO;
#else
constexpr uint32_t aHIN = HIN, aHSUM = HSUM, aHXIN = HXIN, aHTOT = HTOT, aSEL = SELIN, aAMB = AMBIN, aAX = AXIN, aCUT = CUT, aLIST = LST, aHEAD = HDR2, aSCORES = SCORES;
#endif
constexpr uint32_t CHIP = 1, LANE = 0x100000, EVER = 0x3FFFFFFF;  // LANE: lane block, on other cores
using fake::word;

struct World {
    std::vector<uint32_t> score;  // of every group in front of the token's own, by its number over all chips
    Win c;
    uint32_t rounds = 0, lists = 0, cmd = 0, most = 0, here = 0;  // rounds, lists: over all items; here: rounds of this item
    bool tied = false, none = false;
    static uint32_t core(uint32_t g) { return (g >> 6) % K; }
    static uint32_t chip_of(uint32_t g) { return g & 3; }
    bool value(uint32_t g, uint32_t& x) const {
        x = score[g];
        if (c.tie) {
            if (x < c.v) return false;
            x = x > c.v ? 0xFFFFFFFF : 0xFFFFF - g;
        }
        return x >= c.lo;
    }
    void histograms(bool first) {
        std::vector<uint32_t> h(K * 256), all(4 * 256);
        for (uint32_t g = 0; g < score.size(); ++g) {
            uint32_t b, x;
            if (first) {
                b = std::clamp((int32_t)(score[g] - Y_LO) >> Y_SH, 0, 255);
            } else {
                if (!value(g, x) || x >= c.hi) continue;
                b = (x - c.lo) >> c.sh;
            }
            ++all[chip_of(g) * 256 + b];
            if (chip_of(g) == CHIP) ++h[core(g) * 256 + b];
        }
        std::vector<std::function<void()>> e;
        for (uint32_t k = 0; k < K; ++k)
            if (k != HUB) e.push_back([=] { fake::put(B + aHIN + k * 1024, &h[k * 256], 1024), ++word(B + C_HIST); });
        const uint32_t gen = rounds++ & 1;
        ++here;
        for (uint32_t k = 0; k < 4; ++k)
            if (k != CHIP) e.push_back([=] { fake::put(B + aHXIN + (gen * 4 + k) * 1024, &all[k * 256], 1024), ++word(B + C_HX + 16 * k); });
        for (size_t i = e.size(); i > 1; --i) std::swap(e[i - 1], e[fake::rnd(i)]);
        for (auto& f : e) fake::others.push_back(f);
    }
    void final_lists(const uint16_t* pt) {
        std::vector<std::vector<uint32_t>> s(K, {0, 0, 0, 0}), a(K, {0, 0, 0, 0}), x4(4, {0, 0, 0, 0});
        for (uint32_t g = 0; g < score.size(); ++g) {
            uint32_t x;
            if (!value(g, x)) continue;
            const uint32_t key = c.tie ? x : (x - c.lo) << 18 | (0x3FFFF - g), G = pt[g >> 6] * 16 + (g >> 2 & 15);
            if (x < c.hi) x4[chip_of(g)].push_back(key);
            if (chip_of(g) != CHIP) continue;
            if (x >= c.hi) s[core(g)].push_back(G); else a[core(g)].push_back(key), a[core(g)].push_back(G);
        }
        const bool cand = c.n;
        for (uint32_t k = 0; k < K; ++k) {
            if (k == HUB) continue;
            s[k][0] = s[k].size() - 4, a[k][0] = (a[k].size() - 4) / 2;
            fake::others.push_back([=, v = s[k]] { fake::put(B + aSEL + k * SELS, v.data(), v.size() * 4), ++word(B + C_SEL); });
            if (cand) fake::others.push_back([=, v = a[k]] { fake::put(B + aAMB + k * AMBS, v.data(), v.size() * 4), ++word(B + C_AMB); });
        }
        if (!cand) return;
        const uint32_t gen = lists++ & 1;
        for (uint32_t k = 0; k < 4; ++k) {
            x4[k][0] = x4[k].size() - 4;
            if (k != CHIP) fake::others.push_back([=, v = x4[k]] { fake::put(B + aAX + (gen * 4 + k) * AXS, v.data(), v.size() * 4), ++word(B + C_AX + 16 * k); });
        }
    }
    void left(const fake::Write& w, const uint16_t* pt) {
        if (!w.own || w.count || w.dst != B + aCUT) return;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(w.data.data());
        c = Win{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
        tied |= c.tie;
        if (!c.fin) return histograms(false);
        none = !c.n;
        final_lists(pt);
    }
    void compute() {  // the hub's compute threads: sums of histograms, on command
        if (word(B + CMD) == cmd) return;
        cmd = word(B + CMD);
        const uint32_t type = word(B + CMD + 4), n = type == 1 ? K : 4, from = B + (type == 1 ? aHIN : aHXIN + word(B + CMD + 8) * 4096), to = B + (type == 1 ? aHSUM : aHTOT);
        if (type > 2) return;
        fake::read(from, n * 1024);
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t s = 0;
            for (uint32_t k = 0; k < n; ++k) s += word(from + k * 1024 + i * 4);
            word(to + i * 4) = s;
        }
    }
};
// scores as the kernels compare them: bits of fp32 values around 96
std::vector<uint32_t> scores(uint32_t n, uint32_t kind, std::mt19937& r) {
    std::normal_distribution<float> wide(96, 2), narrow(96, 0.0003f), far(96, 40);
    std::uniform_real_distribution<float> even(81, 111);
    std::vector<uint32_t> v(n);
    for (auto& s : v) {
        float f = kind == 0 ? wide(r) : kind == 1 ? narrow(r) : kind == 2 ? 95.f + r() % 3 : kind == 3 ? std::max(1.f, far(r)) : even(r);
        memcpy(&s, &f, 4);
    }
    return v;
}
int main(int, char** v) {
    const int cases = atoi(v[1]), ITEMS = 4;
    if (mmap(fake::mem(fake::BASE), fake::BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) return 2;
    int items = 0, reported = 0, wrong = 0, none = 0, tied = 0, more = 0, most = 0, mine = 0;
    std::string first;
    auto say = [&](int t, uint32_t i, const std::string& s) { if (first.empty()) first = "case " + std::to_string(t) + ", policy " + std::to_string(fake::policy) + ", item " + std::to_string(i) + ": " + s; };
    for (int t = 0; t < cases; ++t) {
        for (fake::policy = 0; fake::policy < 3; ++fake::policy) {
            std::mt19937 r(t);
            for (uint32_t i = 0; i < fake::BYTES; i += 4) word(fake::BASE + i) = 0xDEAD0000 | (i >> 2 & 0xFFFF);
            fake::fly.clear(), fake::others.clear(), fake::state = t * 7 + 1, fake::idle = 0;
            fake::args[0] = HUB;
            uint32_t* a = fake::common + DSA_ARG0;
            for (uint32_t i = 0; i < K; ++i) a[A_KXY + i] = i == HUB ? fake::x | fake::y << 8 : (20 + i) | 9 << 8;
            a[A_B] = fake::BASE, a[A_L] = fake::BASE + LANE, a[A_CHIP] = CHIP, a[A_LXY] = 50 | 50 << 8, a[A_LXY + 1] = 51 | 50 << 8;
            a[A_BOX] = 1 | 1 << 8 | 4 << 16 | 4 << 24, a[A_BOX + 1] = 5 | 5 << 8 | 8 << 16 | 6 << 24;  // two boxes: a train may not go to both
            const uint32_t b = fake::BASE;
            for (uint32_t i = 0; i < 0x280; i += 4) if (i < CUT || i >= CUT + 32) word(b + i) = 0;
            for (uint32_t c : {C_PT, C_QI, C_QI + 16, C_ROW, C_W, DONE_A}) word(b + c) = EVER;
            start();
            uint16_t* pt = reinterpret_cast<uint16_t*>(fake::mem(b + PT));
            std::vector<uint16_t> pages(4096);
            for (uint32_t i = 0; i < 4096; ++i) pages[i] = i + 1;
            std::shuffle(pages.begin(), pages.end(), r);
            memcpy(pt, pages.data(), 8192);
            World w;
            fake::on_left = [&](const fake::Write& x) { w.left(x, pages.data()); };
            fake::on_compute = [&] { w.compute(); };
            for (uint32_t it = 1; it <= (uint32_t)ITEMS; ++it) {
                const uint32_t pos = 2048 + r() % (r() % 2 ? 512 : 9000), own = pos >> 2, kind = r() % 5;
                const bool part = (own & 3) == CHIP;
                w.score = scores(own, kind, r), w.here = 0, w.tied = w.none = false;
                const uint32_t n = groups_of(own, CHIP), nb = (n + 15) >> 4;
                const Mine m{((nb > HUB ? (nb - HUB + K - 1) / K : 0) + 3) >> 2, n};
                {
                    const uint32_t keep = me;
                    me = HUB;
                    for (uint32_t i = 0; i < m.batches; ++i)
                        for (uint32_t k = 0; k < 64; ++k) { const uint32_t g = m.local(i, k); word(b + aSCORES + i * 256 + k * 4) = g < n ? w.score[g * 4 + CHIP] : 0x43000000; }
                    me = keep;
                }
                w.histograms(true);
#ifdef ROWS
                item(Batch{it, it - 1, 0, 1, 0, 5, {pos, 0, 0, 0}});
#else
                item(Job{it, pos, 0, 5, 0});
#endif
                std::vector<uint32_t> order(own);
                for (uint32_t i = 0; i < own; ++i) order[i] = i;
                std::sort(order.begin(), order.end(), [&](uint32_t p, uint32_t q) { return w.score[p] != w.score[q] ? w.score[p] > w.score[q] : p < q; });
                std::multiset<uint32_t> want, got;
                for (uint32_t i = 0; i < std::min(own, PRIOR); ++i) if ((order[i] & 3) == CHIP) want.insert(pages[order[i] >> 6] * 16 + (order[i] >> 2 & 15));
                const uint32_t ownG = pages[own >> 6] * 16 + (own >> 2 & 15), len = word(b + aHEAD);
                if (part) want.insert(ownG);
                for (uint32_t i = 0; i < len && i < 516; ++i) got.insert(word(b + aLIST + 4 * i));
                const bool ok = want == got && (!part || word(b + aLIST + 4 * (len - 1)) == ownG);
                wrong += !ok, reported += !fake::found.empty(), ++items;
                if (!fake::found.empty()) say(t, it, fake::found[0]);
                if (!ok) say(t, it, "wrong list");
                fake::found.clear();
                none += w.none, tied += w.tied, more += w.here > 1, most = std::max(most, (int)w.here), mine += part;
            }
        }
    }
    printf("%d items: own group here %d, no candidates %d, several rounds %d (up to %d), by group number %d; reported %d, wrong lists %d%s%s\n", items, mine, none, more, most, tied, reported, wrong, first.empty() ? "" : "; first: ", first.c_str());
    return reported || wrong;
}
