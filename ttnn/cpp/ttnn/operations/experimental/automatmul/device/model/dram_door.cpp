// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// GDDR6 page locality at one DRAM door (GDDR1, DESIGN §2.85). Model, constants and sources: dram_door.hpp.

#include "dram_door.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace ttnn::experimental::prim::automatmul::noc::gddr {

namespace {
// bank index (BG1 BA1 BA0 BG0) and row of one word's byte address
inline void word_bank_row(uint64_t a, int& bank, uint32_t& row) {
    bank = static_cast<int>(((a >> 8) & 1) | (((a >> 14) & 1) << 1) | (((a >> 15) & 1) << 2) | (((a >> 16) & 1) << 3));
    row = static_cast<uint32_t>(a >> 17);
}
using Key = std::pair<uint16_t, std::array<uint32_t, 16>>;
inline Key key_of(const BankRows& b) { return {b.mask, b.row}; }
inline BankRows of_key(const Key& k) { return BankRows{k.first, k.second}; }

double t_bus(uint32_t bytes) {
    const int64_t words = std::max<int64_t>(1, (static_cast<int64_t>(bytes) + WORD_B - 1) / WORD_B);
    return static_cast<double>(words) * T_BURST;
}
double t_conf(double tb, bool write) {
    const double chain = write ? T_RCD_WR + (tb - T_BURST) + WL_NS + T_BURST + T_WR + T_RP
                               : T_RCD_RD + (tb - T_BURST) + T_RTP + T_RP;
    return std::max(T_RC, chain);
}
}  // namespace

BankRows touched(uint64_t addr, uint32_t bytes) {
    BankRows r;
    const uint64_t w0 = addr / WORD_B, w1 = (addr + std::max<uint32_t>(bytes, 1) - 1) / WORD_B;
    for (uint64_t w = w0; w <= w1; ++w) {
        int b;
        uint32_t row;
        word_bank_row(w * WORD_B, b, row);
        r.mask |= static_cast<uint16_t>(1u << b);
        r.row[b] = row;  // a request inside one 128 KB set opens one row per bank
    }
    return r;
}

bool conflict(const BankRows& a, const BankRows& b) {
    const uint16_t common = a.mask & b.mask;
    for (int i = 0; i < 16; ++i) {
        if (((common >> i) & 1) && a.row[i] != b.row[i]) {
            return true;
        }
    }
    return false;
}

Locality door_locality(const std::vector<DoorStream>& streams, uint32_t bytes, bool write) {
    Locality L;
    L.t_bus_ns = t_bus(bytes);
    L.t_conf_ns = t_conf(L.t_bus_ns, write);
    const int words = static_cast<int>(std::lround(L.t_bus_ns / T_BURST));
    L.window = std::max(1, QUEUE_DEPTH / words);
    std::vector<std::vector<BankRows>> keys;
    for (const auto& s : streams) {
        if (s.addr.empty()) {
            continue;
        }
        std::vector<BankRows> v;
        v.reserve(s.addr.size());
        for (uint64_t a : s.addr) {
            v.push_back(touched(a, bytes));
        }
        keys.push_back(std::move(v));
    }
    const int ns = static_cast<int>(keys.size());
    if (ns == 0) {
        return L;
    }
    // heads of two different streams: independent, each uniform over its window -> sum over stream pairs of the
    // conflicting key pairs, from per-stream key histograms (exact; O(K^2) in distinct keys)
    std::vector<std::map<Key, double>> hist(ns);
    std::map<Key, double> all;
    for (int j = 0; j < ns; ++j) {
        const double w = 1.0 / static_cast<double>(keys[j].size());
        for (const auto& k : keys[j]) {
            hist[j][key_of(k)] += w;
            all[key_of(k)] += w;
        }
    }
    auto conf_mass = [](const std::map<Key, double>& A, const std::map<Key, double>& B) {
        double c = 0;
        for (const auto& [ka, wa] : A) {
            const BankRows ba = of_key(ka);
            for (const auto& [kb, wb] : B) {
                if (conflict(ba, of_key(kb))) {
                    c += wa * wb;
                }
            }
        }
        return c;
    };
    if (ns >= 2) {
        double same = 0;
        for (int j = 0; j < ns; ++j) {
            same += conf_mass(hist[j], hist[j]);
        }
        L.p_other = (conf_mass(all, all) - same) / (static_cast<double>(ns) * (ns - 1));
    }
    // a stream with itself m requests apart, from its own sequence
    auto p_self = [&](int m) {
        double c = 0, n = 0;
        for (const auto& v : keys) {
            for (size_t u = 0; u + m < v.size(); ++u) {
                c += conflict(v[u], v[u + m]) ? 1.0 : 0.0;
                n += 1.0;
            }
        }
        return n > 0 ? c / n : 0.0;
    };
    L.p_self1 = p_self(1);
    // (a) another stream's head k back (k % s != 0): random, so each conflict costs its own bubble; the nearest
    //     conflicting service back sets the wait (bubbles shrink with distance)
    double pen = 0, clean = 1;
    if (ns >= 2) {
        const double pe = std::pow(L.p_other, L.window);
        for (int k = 1; L.t_conf_ns - k * L.t_bus_ns > 0; ++k) {
            if (k % ns == 0) {
                continue;
            }
            pen += (L.t_conf_ns - k * L.t_bus_ns) * pe * clean;
            clean *= 1.0 - pe;
        }
    }
    // (b) a stream with itself m requests back (door distance m s): periodic, so it is a rate bound, not a per-request
    //     bubble: a fraction p_self(m) of the stream's requests reopen a bank every m s services -> T_conf / (m s) each
    double tau = L.t_bus_ns + pen;
    for (int m = 1; m * ns * L.t_bus_ns < L.t_conf_ns; ++m) {
        tau = std::max(tau, p_self(m) * L.t_conf_ns / (m * ns));
    }
    pen = tau - L.t_bus_ns;
    L.penalty_ns = pen;
    return L;
}

double door_locality_cycles(const std::vector<DoorStream>& streams, uint32_t bytes, bool write, double f_ghz) {
    return door_locality(streams, bytes, write).penalty_ns * f_ghz;
}

std::vector<DoorStream> il_door_streams(uint32_t page_bytes, int Nt, int bank, int depth, uint64_t base) {
    std::vector<DoorStream> out;
    for (int nt = 0; nt < Nt; ++nt) {
        DoorStream s;
        for (int kt = 0; static_cast<int>(s.addr.size()) < depth && kt < depth * 8; ++kt) {
            const int64_t p = static_cast<int64_t>(kt) * Nt + nt;
            if (p % 8 == bank) {
                s.addr.push_back(base + static_cast<uint64_t>(p / 8) * page_bytes);
            }
        }
        if (!s.addr.empty()) {
            out.push_back(std::move(s));
        }
    }
    return out;
}

double rows_locality_cycles(uint32_t bytes, int n_rows, bool write, double f_ghz) {
    std::vector<DoorStream> st;
    const bool single = bytes <= 256;  // fits one BG0 half when 256 B-aligned
    const int nb = single ? 16 : 8;
    for (int r = 0; r < n_rows; ++r) {
        const int b = r % nb;
        const uint64_t set = static_cast<uint64_t>(r / nb) << 17;
        const uint64_t a = single ? set + (static_cast<uint64_t>(b & 1) << 8) + (static_cast<uint64_t>(b >> 1) << 14)
                                  : set + (static_cast<uint64_t>(b) << 14);
        st.push_back(DoorStream{{a}});
    }
    return door_locality_cycles(st, bytes, write, f_ghz);
}

double t_bus_ns(uint32_t bytes) { return t_bus(bytes); }
double t_conf_ns(uint32_t bytes, bool write) { return t_conf(t_bus(bytes), write); }

double door_mix_ns(double mix) { return mix * (WL_NS + T_BURST + T_WTR); }

}  // namespace ttnn::experimental::prim::automatmul::noc::gddr
