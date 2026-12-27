# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Can data, or another count, be taken for what a wait of the 16-user program waits for? On the host from the kernels' own sources, no boards.
The table: tt/kernels/flags.md; the verify pass: test_flags.py.

 waits   the kernels that tt/decode16/program.py builds, with all they include, as the default mode compiles them: every wait on a word of L1,
         every tag and every open loop must stand in WAITS below with the flag it looks at. A new one has none and fails
 places  every part of L1 that something writes, per kind of core, and every flag. No two parts overlap but those named here, and a flag lies in
         its own part, behind the data of its packet. The hub's multicasts reach every core, so their counters are parts of every core
 lists   the one place with two uses, HIN and SEL: the end of a list against all pairs of counts and all ends of histograms, for more items than
         an image can live (262,144 steps of 12 sparse layers); the ends of histograms, where a list's words can have any value, are cleared
         before the query goes out
Controls, which must be reported: the build before the fix, a block of the selection moved into the window's units, a counter put on a
multicast's, a wait that has no entry.

Waits on circular buffers are only counted: their counts are registers, not L1. What it cannot see: orders of arrival; a new use of L1 without
a wait (the parts were listed by reading); a new look at a word that is neither a loop, a tag nor one of the wait functions.
  python tests/test_flags16.py [commit]      without one: the files as they are"""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
M = "models/autoports/tencent_hy4_1_flash"
ROOT, KERNELS = HERE[: -len(f"/{M}/tests")], f"{M}/tt/kernels"
BEFORE = "6ccbcdf5d03"
MAIN = r"""
#include <cstdio>
#include <vector>
#include "u_dsa.hpp"
#include "v_map.h"
using namespace d16;
struct Part { const char* name; uint32_t a, b; };
struct Flag { const char *name, *part; uint32_t at, data, end; };  // [data, end): what else its packet or stage writes
int bad = 0;
bool is(const char* a, const char* b) { return !__builtin_strcmp(a, b); }
void check(const char* core, const std::vector<Part>& p, const std::vector<Flag>& f, const std::vector<std::pair<const char*, const char*>>& may) {
    for (size_t i = 0; i < p.size(); ++i)
        for (size_t j = i + 1; j < p.size(); ++j) {
            if (p[i].a >= p[j].b || p[j].a >= p[i].b) continue;
            bool ok = false;
            for (auto& m : may) ok |= is(m.first, p[i].name) && is(m.second, p[j].name);
            if (!ok) printf("%s: %s (%#x-%#x) and %s (%#x-%#x) overlap\n", core, p[i].name, p[i].a, p[i].b, p[j].name, p[j].a, p[j].b), ++bad;
        }
    for (auto& x : f) {
        uint32_t own = 0, others = 0;
        for (auto& q : p) if (x.at + 4 > q.a && x.at < q.b) (is(q.name, x.part) ? own : others)++;
        if (own != 1 || others || (x.at + 4 > x.data && x.at < x.end)) printf("%s: flag %s at %#x: own part %u, others %u, own data %#x-%#x\n", core, x.name, x.at, own, others, x.data, x.end), ++bad;
    }
    printf("%s: %zu parts, %zu flags\n", core, p.size(), f.size());
    for (auto& x : f) printf("FLAG %s:%s\n", core, x.name);
}
// what lies on every core: the hub's multicasts and their counters, notes, state, header, table
std::vector<Part> all(std::initializer_list<std::pair<const char*, uint32_t>> own, std::vector<Flag>& f) {
    std::vector<Part> p{{"STUCK", STUCK, STUCK + 48}, {"S_NONE", S_NONE, S_NONE + 4}, {"STATE", STATE, STATE + 96}, {"STAMPS", STAMPS, STAMPS + 768}, {"HDR", HDR, HDR + HDR_BYTES}, {"TABLE", TABLE, X}, {"S_SRC", S_SRC, S_SRC + 4},
                        {"X", X, X + 96 * H16}, {"MX", MX, MX + 48 * H16}, {"SCORES", SCORES, SCORES + 16 * H32}, {"UNI", UNI, UNI + UNI_BYTES}, {"K", K, K + 512 * U}, {"ROPE", ROPE, ROPE + 4 * T32}, {"PARM", PARM, PARM + T32}, {"EVB", EVB, EVB + 3072 * U}};
    for (auto& s : {std::pair<const char*, uint32_t>{"S_X", S_X}, {"S_H", S_H}, {"S_Q", S_Q}, {"S_MX", S_MX}, {"S_ID", S_ID}, {"S_MS", S_MS}, {"S_K", S_K}, {"S_TW", S_TW}, {"S_SC", S_SC}, {"S_EV", S_EV}}) p.push_back({s.first, s.second, s.second + 4});
    for (auto& s : own) p.push_back({s.first, s.second, s.second + 4});
    for (auto& q : p) if (q.b - q.a == 4 && q.a != S_NONE && q.a != S_SRC) f.push_back({q.name, q.name, q.a});
    return p;
}
int main() {
    {
        std::vector<Flag> f{{"V_IN", "V_IN", VUK + vs::V_IN}, {"C_L1", "C_L1", VUK + vs::C_L1}, {"C_L2", "C_L2", VUK + vs::C_L2}, {"URDY", "URDY", URDY}};
        std::vector<Part> p = all({{"S_G", S_G}, {"S_HALF", S_HALF}, {"S_KV", S_KV}, {"S_QS", S_QS}, {"S_UIQ", S_UIQ}, {"S_UQV", S_UQV}}, f);
        for (Part q : std::vector<Part>{{"other items", PRIV, UW + 256}, {"UIQ", UIQ, UIT}, {"UIT", UIT, UIP}, {"UIP", UIP, UIP + 4 * IPK}, {"UQST", UQST, UQST + 12 * QPK}, {"UQT", UQT, UPT}, {"UPT", UPT, UOS},
            {"UOS", UOS, UOB}, {"UOB", UOB, UCH}, {"UCH", UCH, UCH + 8 * OPK}, {"UDT..USINK", UDT, USINK + 12 * 64}, {"UBD", UBD, UBD + 32}, {"URDY", URDY, URDY + 16}, {"UCL", UCL, UCL + 32}, {"UUN", UUN, UUN_END}}) p.push_back(q);
        const uint32_t V = VUK;
        for (Part q : std::vector<Part>{{"V_IN", vs::V_IN, 16}, {"C_L1", vs::C_L1, vs::C_L1 + 16}, {"C_L2", vs::C_L2, vs::C_L2 + 16}, {"PTB", vs::PTB, vs::PTB + 128}, {"UCUT", vs::UCUT, vs::UCUT + 32}, {"CMD", vs::CMD, vs::CMD + 32},
                 {"UST", vs::UST, vs::UST + 256}, {"HDR2", vs::HDR2, vs::HDR2 + 16}, {"HDR1", vs::HDR1, vs::HDR1 + 16}, {"LST", vs::LST, vs::LST + 4 * (vs::PRIOR + 1)}, {"UQ", vs::UQ, vs::UQ + vs::QTAG + 4}, {"UW", vs::UW, vs::UW + 64},
                 {"HIN", vs::HIN, vs::HIN + vs::K * 1024}, {"SEL", vs::SEL, vs::SEL + vs::SELN * vs::SELS}, {"HX", vs::HX, vs::HX + 8192}, {"HTOT", vs::HTOT, vs::HTOT + 1024}, {"AX", vs::AX, vs::AX + 4 * vs::AXS}})
            p.push_back({q.name, V + q.a, V + q.b});
        for (uint32_t i = 0; i < 2; ++i) f.push_back({"CMD", "CMD", V + vs::CMD + i * 16 + 12, V + vs::CMD + i * 16, V + vs::CMD + i * 16 + 12}), f.push_back({"UBD", "UBD", UBD + i * 16 + 12, UBD + i * 16, UBD + i * 16 + 12});
        for (uint32_t w = 0; w < 2; ++w) for (uint32_t b = 0; b < 2; ++b) f.push_back({"UCL", "UCL", UCL + w * 16 + b * 4});
        for (uint32_t c = 0; c < 4; ++c) {
            f.push_back({"UIP", "UIP", UIP + c * IPK + H16 + 12, UIP + c * IPK, UIP + c * IPK + H16});
            f.push_back({"AX", "AX", V + vs::AX + (c + 1) * vs::AXS - 4, V + vs::AX + c * vs::AXS, V + vs::AX + c * vs::AXS + 4 * (1 + vs::CAP)});
            for (uint32_t r = 0; r < 2; ++r) { const uint32_t s = V + vs::HX + r * 4096 + c * 1024; f.push_back({"HX", "HX", s + 1020, s, s + vs::BINS * 2}); }
            for (uint32_t k = 0; k < 3; ++k) { const uint32_t s = UQST + (c * 3 + k) * QPK; f.push_back({"UQST", "UQST", s + QPK - 4, s, s + 12 * 256}); }
            for (uint32_t k = 0; k < 2; ++k) { const uint32_t s = UCH + (c * 2 + k) * OPK; f.push_back({"UCH", "UCH", s + OPK - 4, s, s + 4096}); }  // among the divisors: an odd column, not used
        }
        check("user", p, f, {{"HIN", "SEL"}, {"EVB", "UUN"}});
    }
    for (uint32_t key = 0; key < 2; ++key) {  // K cores 0-15 have a window, 16-23 the new keys
        std::vector<Flag> f;
        std::vector<Part> p = key ? all({}, f) : all({{"S_KROT", S_KROT}, {"S_KQ", S_KQ}, {"S_KTOK", S_KTOK}, {"S_KWIN", S_KWIN}}, f);
        const uint32_t V = VBK;
        if (key) {
            p.push_back({"constants of keys", VKK, VKK + vs::KIN}), p.push_back({"KIN", VKK + vs::KIN, VKK + vs::KIN + 16 * vs::KINS}), p.push_back({"KW", VKK + vs::KW_OUT, VKK + vs::VK_SIZE});
            for (uint32_t u = 0; u < U; ++u) { const uint32_t s = VKK + vs::KIN + u * vs::KINS; f.push_back({"KIN", "KIN", s + 1024, s, s + 1024}); }
        } else {
            for (Part q : std::vector<Part>{{"KTOK", KTOK, KQ}, {"KQ", KQ, KP}, {"KP..KT", KP, KT + T32}, {"KO", KO, KEND}}) p.push_back(q);
            for (uint32_t i = 0; i < 16; ++i) p.push_back({"window", kl(i), kl(i) + KUNIT});
#ifdef PAGE  // the builds before it have no such place
            p.push_back({"KPAGE", KPAGE, KPAGE + KUNIT});
#endif
            for (uint32_t t = 0; t < KNQ; ++t) f.push_back({"KQ", "KQ", KQ + t * KSLOT + 1024, KQ + t * KSLOT, KQ + t * KSLOT + 1024});
        }
        for (Part q : std::vector<Part>{{"CUT", vs::CUT, vs::CUT + U * 32}, {"SEGH", vs::SEGH, vs::SEGH + 16}, {"SEG", vs::SEG, vs::SEG + U * 32}, {"BUSY", vs::BUSY, vs::BUSY + 16}, {"STAMPS", vs::STAMPS, vs::STAMPS + 1024}, {"PT", vs::PT, vs::HS},
                 {"HS", vs::HS, vs::HS + 1024}, {"LO", vs::LO, vs::LO + 16 + vs::PRIOR * 4 + vs::CAP * 8}, {"ADR", vs::ADR, vs::ADR + vs::ADRP * 256}, {"KRING", vs::KRING, vs::KRING + vs::RINGP * vs::KEYPAGE}, {"Q", vs::Q, vs::Q + U * vs::QS},
                 {"SCORES", vs::SCORES, vs::SCORES + vs::CHUNK * 256}, {"behind SCORES", vs::SHORT, vs::VB_SIZE}})
            p.push_back({q.name, V + q.a, V + q.b});
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t c = V + vs::CUT + u * 32, q = V + vs::Q + u * vs::QS;
            f.push_back({"CUT", "CUT", c + 28, c, c + 24}), f.push_back({"Q", "Q", q + vs::QTAG, q, q + vs::WQ + 1024});
        }
        f.push_back({"SEGH 8", "SEGH", V + vs::SEGH + 8, V + vs::SEGH, V + vs::SEGH + 8}), f.push_back({"SEGH 12", "SEGH", V + vs::SEGH + 12, V + vs::SEGH, V + vs::SEGH + 12}), f.push_back({"BUSY", "BUSY", V + vs::BUSY});
        check(key ? "Kn" : "K", p, f, {});
    }
    {
        const uint32_t V = LVK;
        std::vector<Flag> f;
        std::vector<Part> p = all({}, f);
        for (Part q : std::vector<Part>{{"slots of other items", PRIV, LCNT}, {"LCNT", LCNT, LCNT + 17 * 16}, {"sent", LCNT + 17 * 16, LCNT + 1024}, {"LDESC", V + vs::LDESC, V + vs::LDESC + 512}, {"LSLOT", V + vs::LSLOT, V + vs::LSLOT + 16 * 1024}, {"LCAND", V + vs::LCAND, V + vs::LCAND + 8 * vs::AXS},
                            {"LIQ", LIQ, LIQ + 8 * IPK}, {"LQV", LQV, LQV + 24 * QPK}, {"LOC", LOC, LOC + 48 * OPK}}) p.push_back(q);
        for (uint32_t i = 0; i < 17; ++i) f.push_back({"LCNT", "LCNT", LCNT + i * 16});
        for (uint32_t i = 0; i < 8; ++i) {
            for (uint32_t k = 0; k < 3; ++k) { const uint32_t s = V + vs::LDESC + i * 64 + k * 16; f.push_back({"LDESC", "LDESC", s + 12, s, s + 12}); }
            f.push_back({"LIQ", "LIQ", LIQ + i * IPK + IPK - 4, LIQ + i * IPK, LIQ + i * IPK + H16});
        }
        for (uint32_t i = 0; i < 24; ++i) f.push_back({"LQV", "LQV", LQV + i * QPK + QPK - 4, LQV + i * QPK, LQV + i * QPK + 12 * 256});
        for (uint32_t i = 0; i < 48; ++i) f.push_back({"LOC", "LOC", LOC + i * OPK + OPK - 4, LOC + i * OPK, LOC + i * OPK + 4096});
        check("lane", p, f, {});
    }
    {  // the host's rows lie on the hub alone
        std::vector<Flag> f;
        std::vector<Part> p = all({{"S_XG", S_XG}, {"S_WTS", S_WTS}, {"S_QIN", S_QIN}, {"S_IDS", S_IDS}, {"S_MSG", S_MSG}, {"S_KM", S_KM}, {"S_BW", S_BW}, {"S_LX", S_LX}, {"S_LX", S_LX + 16}, {"S_LX", S_LX + 32}, {"S_LX", S_LX + 48},
                                   {"S_BEST", S_BEST}, {"S_BEST", S_BEST + 16}, {"S_BEST", S_BEST + 32}, {"S_BEST", S_BEST + 48}, {"S_QF", S_QF}}, f);
        for (Part q : std::vector<Part>{{"tables", PRIV, UBITS}, {"UBITS", UBITS, UBITS + U * 64}, {"TWH", TWH, TWH + 64 * 256}, {"ULOG", ULOG, ULOG + 1024}, {"HUB2", HUB2, HIST + 256 * 64}}) p.push_back(q);
        for (uint32_t g = 0; g < 4; ++g) p.push_back({"EVR", EVR + g * EVS, EVR + (g + 1) * EVS}), f.push_back({"EVR", "EVR", EVR + g * EVS, EVR + g * EVS + 64, EVR + (g + 1) * EVS});
        check("hub", p, f, {});
    }
    {
        std::vector<Flag> f;
        std::vector<Part> p = all({{"S_IN", S_IN}, {"S_IN2", S_IN2}, {"S_EI", S_EI}, {"S_NX", S_NX}, {"S_ITEM", S_ITEM}}, f);
        for (Part q : std::vector<Part>{{"IN", IN, IN + 3 * WS * H32}, {"IN2", IN2, IN2 + 30 * H32}, {"P", P, P + 8 * PST}, {"P2", P2, P2 + 4 * P2ST}, {"PO", PO, PO + 0x1000}, {"XO", XO, XO + 0x1000}, {"V..SO", d16::V, SO + 4 * T32},
                 {"CO", CO, CO + 2 * CO_BYTES}, {"EI", EI, EI + 15 * H32}, {"PE", PE, PE + 20 * PST}, {"ES", ES, ES + 9 * T32}, {"SV", SV, SV + 4 * T32}, {"ECO", ECO, ECO + 4 * ECO_BYTES}}) p.push_back(q);
        for (uint32_t i = 0; i < 8; ++i) f.push_back({"P", "P", P + i * PST + 3 * H16, P + i * PST, P + i * PST + 3 * H16});
        for (uint32_t i = 0; i < 4; ++i) f.push_back({"P2", "P2", P2 + i * P2ST + 2 * H16, P2 + i * P2ST, P2 + i * P2ST + 2 * H16});
        for (uint32_t i = 0; i < 20; ++i) f.push_back({"PE", "PE", PE + i * PST + 3 * H16, PE + i * PST, PE + i * PST + 3 * H16});
        check("own", p, f, {});
    }
    {  // OL is the upper part of MX's place: attention and MoE are different items
        std::vector<Flag> f;
        std::vector<Part> p = all({{"S_PAIR", S_PAIR}, {"S_OL", S_OL}, {"S_GU", S_GU}, {"S_KO", S_KO}}, f);
        for (Part q : std::vector<Part>{{"OL", OL, OL + 16 * H16}, {"results", PRIV, RINGS}, {"RINGS", RINGS, HIGH}, {"HIGH", HIGH, W_END}}) p.push_back(q);
        check("W", p, f, {{"MX", "OL"}, {"EVB", "HIGH"}});
    }
    // HIN and SEL
    uint32_t shared = 0, hits = 0, first = 0, differ = 0;
    for (uint32_t r = 0; r < vs::SELN; ++r) shared += vs::SEL + (r + 1) * vs::SELS - 4 < vs::HIN + vs::K * 1024;
    struct { uint32_t seq; } J;
    struct { uint32_t rel; } m;
    const uint32_t ITEMS = 262144 * 12, most = vs::CHUNK * 64;
    for (J.seq = 1; J.seq <= ITEMS; ++J.seq)
        for (m.rel = 0; m.rel < vs::K; ++m.rel) {
            const uint32_t v = @SENT@;
            if ((v >> 16 <= most && (v & 0xFFFF) <= most) || v >> 6 <= ITEMS) {  // two counts, or the end of some histogram
                if (v >> 16 <= most && (v & 0xFFFF) <= most && J.seq >= 1024) first = first ? first : J.seq;
                ++hits;
            }
            differ += v != @WAITED@;
        }
    printf("lists: %u of %u ends lie in histograms; ends that counts or a histogram's end can equal: %u (with a count in the upper half: from item %u); sent and awaited differ: %u\n", shared, vs::SELN, hits, first, differ);
    return (bad != 0) + 2 * (hits || differ);
}
"""


# file: what it looks at -> flags as core:name (K 0-15: with a window, Kn 16-23: new keys only), or
#   fn   the wait function itself, or a flag's number handed on: its callers are listed
#   set  a tag that is written, or part of a tag's definition
#   -    no word in L1 that another core or RISC writes: a search, a count of its own, the NoC's own registers
WAITS = {
    "engram_loop.hpp": {"wait_rows(uint32_t region, uint32_t seq)": "fn", "while(true)": "fn", "while(bytes)": "-"},
    "fab_ring.hpp": {"while(conn.get_num_free_write_slots() != conn.num_buffers_per_channel)": "-", "wait_ge(uint32_t a, uint32_t v)": "fn", "while((int32_t)(*W(a) - v) < 0)": "fn"},
    "u_att_c.hpp": {"tag(seq, b + 1)": "user:UBD", "while(d[3] != t )": "user:UBD"},
    "u_att_dm.hpp": {
        "wait_tag(uint32_t a, uint32_t v)": "fn", "while(*L(a) != v )": "fn", "wait_tag(B + URDY, seq)": "user:URDY", "tag(seq, b)": "user:UCL", "wait_tag(B + VUK + vs::C_L1, seq)": "user:C_L1",
        "wait_tag(B + VUK + vs::C_L2, seq)": "user:C_L2", "tag(seq, h.b)": "set", "while(part(h, true))": "-", "while(h.got != h.put)": "-", "tag(seq, b + 1)": "set", "wait_tag(B + UCH + (c * 2 + k) * OPK + OPK - 4, item + 1)": "user:UCH"},
    "u_att_in.hpp": {"reached_ahead(uint32_t sem, uint32_t v)": "fn", "reached(sem, v)": "fn", "wait_for(sem, v)": "fn", "here(c)": "user:UIP user:UQST"},
    "u_best.hpp": {"for (;;)": "-"},
    "u_dm.hpp": {"reached(uint32_t a, uint32_t v)": "fn", "wait_for(uint32_t a, uint32_t v)": "fn", "for (;;)": "fn", "reached(a, v)": "fn", "while(!noc_cmd_buf_ready(noc_index, b))": "-"},
    "u_hub_dm.cpp": {
        "while(!noc_cmd_buf_ready(noc_index, read_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_reg_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_at_cmd_buf))": "-", "wait_for(B + S_BW, WS * ++heads)": "hub:S_BW",
        "wait_for(B + S_BEST + 16 * c, heads)": "hub:S_BEST", "wait_for<true>(B + reg, h[H_FEED])": "hub:EVR", "wait_for(B + S_KM, g += U)": "hub:S_KM", "wait_for(B + S_LX + 16 * c, (c == chip ? 16 : 2) * moe)": "hub:S_LX",
        "wait_for(B + S_IDS, U * moe)": "hub:S_IDS", "wait_for(B + S_WTS, U * moe)": "hub:S_WTS", "wait_for(B + S_MSG, 6 * moe)": "hub:S_MSG", "wait_for(B + S_QIN, WS * att)": "hub:S_QIN", "wait_for(B + S_QF, U)": "hub:S_QF",
        "wait_for(B + S_XG, xg += OWN)": "hub:S_XG"},
    "u_k.hpp": {"wait(B + d16::S_H, 2 * it + 1)": "K:S_H Kn:S_H"},
    "u_k_a.cpp": {"wait_for(a, v)": "fn", "wait_for(B + S_KTOK, y.seq)": "K:S_KTOK"},
    "u_k_b.cpp": {"wait_for(a, v)": "fn", "wait_for(B + S_KROT, y.seq * K_HEADS)": "K:S_KROT", "wait_for(B + S_KQ, y.seq * WS)": "K:S_KQ"},
    "u_k_c.cpp": {
        "wait_until(uint32_t a, uint32_t v, C c)": "fn", "for (;;)": "fn", "wait_eq(uint32_t a, uint32_t v)": "fn", "wait_until(a, v, [&]": "fn", "wait_eq(B + d16::S_KWIN, seq)": "K:S_KWIN",
        "wait_eq(Q + q * d16::KSLOT + 1024, seq)": "K:KQ"},
    "u_k_dm.hpp": {"wait_for(B + S_KQ, seq * WS)": "K:S_KQ"},
    "u_lane.cpp": {
        "while(todo)": "lane:LCNT", "reached(B + LCNT + 16 * s, sent[s] + 1)": "lane:LCNT", "phase(16, 1, [&]": "fn", "phase(0, 16, [&]": "fn", "phase(0, LATO / 2, [&]": "fn", "wait_for(B + S_X, it + 1)": "lane:S_X",
        "while(iq || qv || o || sel.todo)": "lane:LDESC lane:LIQ lane:LQV lane:LOC", "there(a, IPK)": "lane:LIQ", "there(a, QPK)": "lane:LQV", "there(a, OPK)": "lane:LOC"},
    "u_lane_sel.hpp": {"tag(seq, sent[i])": "lane:LDESC"},
    "u_own_dm.cpp": {
        "wait_for(B + base + c * step + len, it + 1)": "fn", "wait_for(B + S_NX, it + 1)": "own:S_NX", "wait_for(B + S_H, 2 * it + 1)": "own:S_H", "wait_for(B + S_EI, ei += 15)": "own:S_EI",
        "from_peers(it, PE + m * 4 * PST, PST, 3 * H16)": "own:PE", "wait_for(B + S_K, ++k)": "own:S_K", "wait_for(B + S_IN, in += WS)": "own:S_IN", "from_peers(it, P2, P2ST, 2 * H16)": "own:P2",
        "wait_for(B + S_IN2, in2 += 9)": "own:S_IN2", "from_peers(it, P + (it & 1) * 4 * PST, PST, 3 * H16)": "own:P"},
    "u_own_prep.cpp": {"wait_for(B + S_ITEM, it)": "own:S_ITEM"},
    "u_read.cpp": {
        "while(xi < items && entry(B, item0 + xi, ntab)[T_KIND] != MOE)": "-", "while(si < items && entry(B, item0 + si, ntab)[T_BURSTS] == 0)": "-", "while(!noc_cmd_buf_ready(noc_index, read_cmd_buf))": "-",
        "while(si < items || xi < items || fly || e < n)": "W:S_ID", "reached(B + S_ID, round + 1)": "W:S_ID"},
    "u_user_dm.cpp": {
        "wait_for(B + S_G, g += OWN)": "user:S_G", "wait_for(B + S_KV, kv += LATS)": "user:S_KV", "wait_for(B + S_QS, WS * ++qs)": "user:S_QS", "wait_for(B + S_UQV, WS * sparse)": "user:S_UQV", "wait_for(B + S_KV, kv)": "user:S_KV",
        "reached_ahead(B + S_UIQ, WS * sparse)": "user:S_UIQ", "reached_ahead(B + S_UQV, WS * sparse)": "user:S_UQV", "wait_for(B + S_SC, ++moe)": "user:S_SC", "wait_for(B + S_HALF, moe)": "user:S_HALF",
        "wait_for(B + S_ID, moe)": "user:S_ID"},
    "u_user_half.cpp": {"wait_for(B + S_X, it + 1)": "user:S_X", "wait_for(B + S_SC, ++moe)": "user:S_SC"},
    "u_w_c.cpp": {
        "wait_sem(uint32_t s, uint32_t v)": "fn", "while((int32_t)(*L(B + s) - v) < 0)": "fn", "wait_all(uint32_t s, uint32_t v)": "fn", "wait_all(S_ID, round_ + 1)": "W:S_ID", "wait_all(S_TW, round_ + 1)": "W:S_TW",
        "wait_sem(S_X, item + 1)": "W:S_X", "wait_sem(S_GU, 4 * (moe + 1))": "W:S_GU", "wait_sem(S_MX, moe + 1)": "W:S_MX", "wait_sem(S_MS, moe + 1)": "W:S_MS", "wait_sem(S_Q, att + 1)": "W:S_Q", "wait_sem(S_PAIR, pairs += 3)": "W:S_PAIR",
        "wait_sem(S_PAIR, pairs += 2)": "W:S_PAIR", "wait_sem(S_OL, ++swa)": "W:S_OL"},
    "u_w_io.cpp": {"wait_for(B + S_EV, ++eng)": "W:S_EV", "wait_for(B + S_KO, ko += 2 * U)": "W:S_KO", "wait_for(B + S_X, it + 2)": "W:S_X", "wait_for(B + S_KO, ko += U)": "W:S_KO"},
    "v_a.hpp": {"wait_eq(B + BUSY, 0)": "K:BUSY Kn:BUSY", "while(core_begin(n, j) > p)": "-", "tag(J.seq, pass)": "set", "while(s < ns || fly)": "-"},
    "v_b.hpp": {
        "wait_eq(B + SEGH + 12, tag(J.seq, pass))": "K:SEGH_12 Kn:SEGH_12", "tag(J.seq, pass)": "K:SEGH_12 Kn:SEGH_12", "tag(J.seq, 0)": "set", "tag(J.seq, round[s] + 1)": "K:CUT Kn:CUT", "tag(J.seq, m.rel)": "set", "tag(J.seq, round[s])": "set"},
    "v_c.hpp": {
        "wait_eq(uint32_t a, uint32_t v)": "fn", "while(*W(a) != v && !(V_GIVE_UP(t0, a, v)))": "fn", "while((int32_t)((x = *W(a)) - want) < 0 && !(V_GIVE_UP(t0, a, want)))": "K:SEGH_8 Kn:SEGH_8", "wait_eq(q + QTAG, seq)": "K:Q Kn:Q"},
    "v_dm.h": {"wait_eq(uint32_t a, uint32_t v)": "fn", "while(*W(a) != v && !(V_GIVE_UP(t0, a, v)))": "fn"},
    "v_kb.hpp": {"wait_eq(B + KIN + u * KINS + 1024, J.seq)": "Kn:KIN"},
    "v_map.h": {"tag(uint32_t seq, uint32_t k)": "set", "tag(seq, pass)": "set"},
    "v_u.hpp": {
        "while(lo < hi)": "-", "while(true)": "-", "while(a[i] > x)": "-", "while(a[j] < x)": "-", "while(above + s < need)": "-", "while(z <= me)": "-", "tag(seq, cmds)": "set", "tag(seq, sent++)": "set", "tag(seq, round + 1)": "set",
        "tag(seq, round)": "user:HIN user:HX", "wait_eq(B + HIN + r * 1024 + 1020, tag(seq, round))": "user:HIN", "wait_eq(in + c * 1024 + 1020, tag(seq, round))": "user:HX", "wait_eq(B + V_IN, J.seq)": "user:V_IN",
        "wait_eq((uint32_t)(s + 3), LISTED | tag(J.seq, r))": "user:SEL", "tag(J.seq, r)": "user:SEL", "wait_eq((uint32_t)(y + AXS / 4 - 1), J.seq)": "user:AX"},
    "v_uc.hpp": {"while(c[3] != tag(seq, i) && !(V_GIVE_UP(t0, C + (i & 1) * 16 + 12, tag(seq, i))))": "user:CMD", "tag(seq, i)": "user:CMD"},
}  # fmt: skip
SHARED = {"user:HIN", "user:SEL"}  # `lists` checks these
NAMES = r"wait_for(?:<\w+>)?|reached|reached_ahead|wait|wait_sem|wait_all|wait_eq|wait_tag|wait_until|wait_ge|wait_rows|from_peers|phase|there|here|tag|while"
CB = r"(?:QRD|RD_\w|FR_\w|bnd::H_X|uint32_t cb)"  # here(CB) of u_att_c.hpp is one on a circular buffer
MODE = {"HAS_DSA": 2, "U_GUESS": 0, "K_WHEN": 0, "U_SUM": 1, "U_ROT": 4, "U_BAIL": None, "DEC_BAIL": None}  # the default mode; None: not defined


def live(text):
    """the text without comments and without what MODE switches off. An #if that depends on something else counts as true both ways"""
    out, st = [], []  # per #if: this branch counts, a branch before was surely taken

    def value(word, e):
        if word != "if":
            return None if e not in MODE else (MODE[e] is not None) == (word == "ifdef")
        for n, v in MODE.items():
            e = re.sub(rf"\b{n}\b", str(v or 0), e)
        try:
            return bool(eval(re.sub(r"!(?!=)", " not ", e.replace("&&", " and ").replace("||", " or ")), {"__builtins__": {}}))
        except (NameError, SyntaxError):
            return None

    for line in re.sub(r"/\*.*?\*/", " ", text, flags=re.S).split("\n"):
        line = re.sub(r"//.*", "", line)
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if not m:
            out += [line] * all(s[0] for s in st)
        elif m[1] == "endif":
            st.pop()
        elif m[1] == "else":
            st[-1] = [not st[-1][1], True]
        elif m[1] == "elif":
            v = value("if", m[2].strip())
            st[-1] = [not st[-1][1] and v is not False, st[-1][1] or v is True]
        else:
            v = value(m[1], m[2].strip())
            st.append([v is not False, v is True])
    assert not st
    return "\n".join(out)


def closed(t, i, pair="()"):
    d = 0
    for j in range(i, len(t)):
        d += (t[j] == pair[0]) - (t[j] == pair[1])
        if d == 0:
            return t[i : j + 1]


def looks(t):
    t, r = re.sub(r"^\s*#.*$", "", t, flags=re.M), []
    for m in re.finditer(rf"\b({NAMES})\s*(?=\()|\bfor \(;;\)", t):
        x = "for (;;)" if not m[1] else m[1] + re.sub(r"\s+", " ", closed(t, m.end()))
        if not re.match(rf"here\({CB}\)$", x):
            r.append(re.sub(r"\[&\].*", "[&]", x))
    return r


def waits(k, flags):
    """the kernels of k against WAITS and the flags whose places were checked -> what does not fit"""
    src = open(f"{k}/../decode16/program.py").read()
    bad = [f"the default of {n} is not {v}" for n, v in (("HY41_GUESS", '"0"'), ("HY41_KWHEN", '"0"'), ("HY41_SUM", '"1"'), ("HY41_ROT", '"4"')) if f'os.environ.get("{n}", {v})' not in src]
    todo, seen = [f for f in re.findall(r'"(u_\w+\.cpp)"', src) if f != "u_lane_take.cpp"], {}  # that one: only of the deleted first sparse version, still in BEFORE
    while todo:
        f = todo.pop()
        if f not in seen:
            seen[f] = live(open(f"{k}/{f}").read())
            names = [(i, i.split("/")[-1]) for i in re.findall(r'^\s*#\s*include\s+"([^"]+)"', seen[f], flags=re.M)]
            todo += [b for i, b in names if ("/" not in i or f"/{M}/" in "/" + i) and os.path.exists(f"{k}/{b}")]
    # of the one-user program's d_*.hpp the selection takes single functions: none of them may wait
    one, rest = "\n".join(t for f, t in seen.items() if f.startswith("d_")), {f: t for f, t in seen.items() if not f.startswith("d_")}
    bad += [f"{f}: the namespace dsa as a whole" for f, t in rest.items() if "using namespace dsa" in t]
    called, done = set(re.findall(r"\bdsa::(\w+)\s*\(", "\n".join(rest.values()))), set()
    while called:
        f = called.pop()
        done.add(f)
        for m in re.finditer(rf"\b{f}\s*(?=\([^;{{}}]*\)\s*\{{)", one):
            body = closed(one, one.index("{", m.end() + len(closed(one, m.end())) - 1), "{}")
            bad += [f"dsa::{f} waits: {x}" for x in looks(body)]
            called |= {n for n in re.findall(r"\b(\w+)\s*\(", body) if re.search(rf"\b(?:inline|void)\b[^;\n]*\b{n}\(", one)} - done
    n, used = 0, set()
    for f, t in rest.items():
        table, found = WAITS.get(f, {}), looks(t)
        n += len(found)
        bad += [f"{f}: {x} has no entry" for x in found if x not in table] + [f"{f}: entry {x} matches nothing" for x in table if x not in found]
        used |= {w for x in found for w in table.get(x, "-").split() if w not in ("fn", "set", "-")}
    bad += [f"entry for {f}, which is not part of the program" for f in WAITS if f not in rest]
    bad += [f"{w}: its place is not checked" for w in sorted(used - flags - SHARED)]
    everywhere = {x.split(":")[1] for x in flags if all(f"{c}:{x.split(':')[1]}" in flags for c in ("hub", "own", "W", "user", "K", "Kn", "lane"))}
    idle = sorted(x for x in flags - used if x.split(":")[1] not in everywhere)
    cbs = sum(len(re.findall(r"\bcb_wait_front\(|\bcb_reserve_back\(|\btake\(|\bgive\(|\bnext\(", t)) for t in rest.values())
    print(f"waits: {len(rest)} files, {n} looks at L1 and loops, {len(used)} flags; {cbs} uses of circular buffers; places checked that nobody waits for, but for multicasts: {' '.join(idle) or 'none'}")
    for b in bad[:12]:
        print("  ", b)
    return bool(bad)



def sources(d, name, commit=None, change=None):
    k = f"{d}/{name}/{KERNELS}"
    os.makedirs(k), os.makedirs(f"{k}/../decode16")
    names = subprocess.check_output(["git", "ls-tree", "--name-only", commit, f"{KERNELS}/"], cwd=ROOT, text=True).split() if commit else [f"{KERNELS}/{f}" for f in os.listdir(f"{ROOT}/{KERNELS}")]
    for f in [n for n in names if n.endswith((".h", ".hpp", ".cpp"))] + [f"{M}/tt/decode16/program.py"]:
        text = subprocess.check_output(["git", "show", f"{commit}:{f}"], cwd=ROOT, text=True) if commit else open(f"{ROOT}/{f}").read()
        if change and f.endswith("/" + change[0]):
            assert text.count(change[1]) == 1, change
            text = text.replace(change[1], change[2])
        open(f"{d}/{name}/{f}", "w").write(text)
    return k


def run(k):
    """-> (the checks that found something, what the program printed)"""
    u, b = open(f"{k}/v_u.hpp").read(), open(f"{k}/v_b.hpp").read()
    sent = re.search(r"\blists\(m, c, B, (.*), q\[s\]\);", b).group(1)
    waited = re.search(r"wait_eq\(\(uint32_t\)\(s \+ 3\), (.*)\);", u).group(1)
    ns = lambda e: re.sub(r"\b(LISTED|tag)\b", r"vs::\1", e)
    open(f"{k}/t.cpp", "w").write(MAIN.replace("@SENT@", f"({ns(sent)})").replace("@WAITED@", f"({re.sub(r', r[)]', ', m.rel)', ns(waited))})"))
    subprocess.check_call(["g++", "-std=c++20", "-O2", "-w", *(["-DPAGE"] if "KPAGE =" in open(f"{k}/u.hpp").read() else []), f"-I{k}", f"-I{k[: -len(KERNELS) - 1]}", f"{k}/t.cpp", "-o", f"{k}/t"])
    p = subprocess.run([f"{k}/t"], text=True, capture_output=True, timeout=120)
    assert 0 <= p.returncode < 4, p
    out = [x for x in p.stdout.split("\n") if x]
    flags = {x[5:].replace(" ", "_") for x in out if x.startswith("FLAG ")}
    out = [x for x in out if not x.startswith("FLAG ")]
    print("\n".join(x for x in out if "overlap" not in x and ": flag" not in x))
    print("\n".join(["  " + x for x in out if "overlap" in x or ": flag" in x][:4]))
    # the ends of the histograms are cleared, and that before the first query is sent
    clear = u.find("for (uint32_t r = 0; r < u.cores; ++r) W(B + HIN + r * 1024 + 1020)[0] = 0;")
    cleared = 0 <= clear < u.index("noc_async_write_one_packet(B + UQ, at(u.xy[r]")
    print("ends of the histograms cleared before the query:", "yes" if cleared else "NO")
    return {n for n, x in (("places", p.returncode & 1), ("lists", p.returncode & 2 or not cleared), ("waits", waits(k, flags))) if x}


def main(commit=None):
    ok = True
    cases = (("these files" if not commit else commit, set(), commit, None),
             (f"{BEFORE}, before the fix", {"lists", "waits"}, BEFORE, None),  # waits: the table names the list's tag as it is now
             ("the selection's block moved into the window", {"places"}, commit, ("u_dsa.hpp", "VBK = 0xBC000", "VBK = 0xB0000")),
             ("the current page's place moved into the selection's block", {"places"}, commit, ("u.hpp", "KPAGE = 0xE7C00", "KPAGE = 0xE7000")),
             ("the index query's counter at the address of the hub's S_ID", {"places"}, commit, ("u_dsa.hpp", "S_UIQ = 160", "S_UIQ = 96")),
             ("a wait nobody has entered", {"waits"}, commit, ("u_own_dm.cpp", "give(H_P);  // the constants", "wait_for(B + PO, it); give(H_P);")))  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        for i, (name, expected, c, change) in enumerate(cases):
            print(f"=== {name}: {' and '.join(sorted(expected)) or 'nothing'} to be reported", flush=True)
            found = run(sources(d, str(i), c, change))
            ok &= found == expected
            print("as expected" if found == expected else f"WRONG: {sorted(found)} reported", flush=True)
    print("RES", "PASS" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
