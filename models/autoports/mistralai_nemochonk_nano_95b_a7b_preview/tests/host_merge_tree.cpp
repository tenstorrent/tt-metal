// Host check of tt/moe/kernels/merge_tree.hpp against the linear k-way merge of router_stage.hpp (router_finalize),
// on random sorted candidate records (NH 4 and 16, short / empty records, repeated order keys).
// g++ -O2 -std=c++17 -o /tmp/mt tests/host_merge_tree.cpp && /tmp/mt
#include <cstdint>
#include <cstdio>
#include <random>
#include <algorithm>
#include <vector>
#include "../tt/moe/kernels/merge_tree.hpp"

constexpr uint32_t K = 10, CW = 48;

template <uint32_t NH>
uint32_t linear(const uint32_t* cands, uint32_t* ord, uint32_t* id, uint32_t* pb) {  // router_finalize's merge
    uint32_t head[NH], ho[NH], hi[NH];
    for (uint32_t r = 0; r < NH; ++r) {
        head[r] = 0;
        ho[r] = cands[r * CW];
        hi[r] = cands[r * CW + 16];
    }
    uint32_t cnt = 0;
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t best = NH, bo = 0, bi = 0;
        for (uint32_t r = 0; r < NH; ++r) {
            const uint32_t o = ho[r];
            if (o != 0 && (o > bo || (o == bo && hi[r] < bi))) {
                best = r;
                bo = o;
                bi = hi[r];
            }
        }
        if (best == NH) break;
        const uint32_t* c = cands + best * CW;
        ord[k] = bo;
        id[k] = bi;
        pb[k] = c[32 + head[best]];
        cnt = k + 1;
        const uint32_t h = ++head[best];
        ho[best] = h < K ? c[h] : 0;
        hi[best] = h < K ? c[16 + h] : 0;
    }
    return cnt;
}

template <uint32_t NH>
int run(std::mt19937& g, int trials) {
    int bad = 0;
    for (int t = 0; t < trials; ++t) {
        std::vector<uint32_t> c(NH * CW, 0);
        const uint32_t span = (t % 3 == 0) ? 20 : 1000000;  // small span: many equal order keys
        uint32_t next_id = 0;
        for (uint32_t r = 0; r < NH; ++r) {
            uint32_t n = (g() % 4 == 0) ? g() % (K + 1) : K;  // some short or empty records
            std::vector<std::pair<uint32_t, uint32_t>> e;
            for (uint32_t j = 0; j < n; ++j) e.push_back({1 + g() % span, next_id + j * NH + r});
            std::sort(e.begin(), e.end(), [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            for (uint32_t j = 0; j < n; ++j) {
                c[r * CW + j] = e[j].first;
                c[r * CW + 16 + j] = e[j].second;
                c[r * CW + 32 + j] = g();
            }
        }
        next_id += 1000;
        uint32_t o1[K], i1[K], p1[K], o2[K], i2[K], p2[K];
        const uint32_t n1 = linear<NH>(c.data(), o1, i1, p1);
        const uint32_t n2 = nemo_moe::merge_tree<NH, K>([&](uint32_t h) { return c.data() + h * CW; }, o2, i2, p2);
        bool ok = n1 == n2;
        for (uint32_t k = 0; ok && k < n1; ++k) ok = o1[k] == o2[k] && i1[k] == i2[k] && p1[k] == p2[k];
        bad += !ok;
    }
    printf("NH=%u trials=%d mismatches=%d\n", NH, trials, bad);
    return bad;
}

int main() {
    std::mt19937 g(1234);
    int bad = run<4>(g, 200000) + run<16>(g, 200000) + run<2>(g, 50000) + run<8>(g, 50000);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad != 0;
}
