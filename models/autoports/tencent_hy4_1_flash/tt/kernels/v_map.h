// Selection for sparse attention, 16 users at once: which 511 earlier groups of 4 tokens every user attends to. Shared by the
// K cores (v_a, v_b, v_c), the user cores (v_u, v_uc), the lanes (v_lane) and the test. Order, ties and DRAM layout: d_map.h.
//
// A batch is 4 blocks of 16 keys of one user on this chip (1024 tokens of context). The chip's batches of all users stand in one
// list, and core j of the 24 takes the part [N j / 24, N (j + 1) / 24) of it: a user lies on few cores, and only those get its
// query. A pair's score does not depend on that. More than CAPT batches: several passes, the users in row order.
//   K core j     key pages (before the query is there) -> scores -> a histogram per user -> user core
//   user core u  sum over the cores -> sum over the chips -> cut -> the cores' lists; the candidates of the cut's bucket go round
//                once more. HDR1, LST, HDR2 as in d_b.hpp
// No multicasts and no counters: every message ends with a word made of the item's number.
// The order of a list: the certain ones by batch, the candidates by batch, the own group. Rows and neighbours do not change it.
#pragma once
#include <cstdint>
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_map.h"
#ifndef V_ARG0
#define V_ARG0 0
#endif
namespace vs {
using dsa::CAP; using dsa::KEYPAGE; using dsa::PRIOR; using dsa::PTPAGE;
constexpr uint32_t K = 24, U = 16, BINS = 504, YLO = 0x42B00000, YSH = 12;  // scores -8 .. 7.75 in steps of 1/32; the ends take the rest
constexpr uint32_t CHUNK = 96, CAPT = K * CHUNK, RINGP = 24, ADRP = 8;      // batches a core keeps; key pages; bucket tiles
constexpr uint32_t OFFB = 0x40000000;                                       // bucket tiles hold OFFB + 2 x bucket (a plain float for the packer)
constexpr uint32_t GID = 0x7FFFF;  // a group in the pool; above it K cores keep batch * 64 + word
constexpr uint32_t tag(uint32_t seq, uint32_t k) { return seq << 6 | k; }
// The end of a core's list. Histograms land at the same place before the list does, and two counts can equal tag() (from item 1024 on: r and
// 1). A count is at most CHUNK * 64, so they never have the top bit
constexpr uint32_t LISTED = 0x80000000;
static_assert(CHUNK * 64 < 0x8000);
// common runtime args from V_ARG0 on. KEYS: bytes per bank and layer of the keys
enum Arg : uint32_t { A_VB, A_VU, A_VL, A_CHIP, A_KEY, A_KEYS, A_PT, A_KXY, A_UXY = A_KXY + K, A_LXY = A_UXY + U, A_PART = A_LXY + 2, A_VK, A_END };
struct Job { uint32_t seq, sub; const volatile uint32_t *pos, *slot; };     // seq from 1, never the same again; pos -1: row not in use
// K cores, from A_VB. CUT [user]: lo, hi, shift, flags (1 final, 2 tie), tied score, -, -, tag
constexpr uint32_t CUT = 0, SEGH = 0x200, SEG = 0x210, BUSY = 0x420, STAMPS = 0x440, PT = 0x840, HS = 0x1440, LO = 0x1C40, ADR = 0x2880,
                   KRING = 0x3080, Q = KRING + RINGP * KEYPAGE, QS = 0x1440, QTAG = 0x140C, SCORES = Q + U * QS, SHORT = SCORES + CHUNK * 256, NSHORT = 640 + 3 * U, NTMP = SHORT + NSHORT * 8, LOK = NTMP + 512, VB_SIZE = LOK + CAP * 8;
// SEGH: segments, last pass, segments() | segments << 1 | last pass (one word for the compute threads), tag. Nobody waits for a compute thread
// on a core that has no batches in a pass, so a thread that comes late can find a later pass or item here: then there was nothing for it
constexpr uint32_t segments(uint32_t seq, uint32_t pass) { return tag(seq, pass) << 6; }  // seq modulo 2^20
static_assert(U < 32);
enum Seg : uint32_t { S_U, S_B0, S_NB, S_PT, S_N, S_REL };                  // user, first batch, batches, its page table entries, groups on this chip, which of the user's cores
constexpr uint32_t WQ = 4096;                                               // in Q: 4 tiles, then the weight tile
static_assert(LO + 16 + PRIOR * 4 + CAP * 8 <= ADR && KRING % 64 == 0 && Q % 16 == 0);
// user cores, from A_VU. In: UQ (4 tiles), UW (16 fp32), then V_IN = seq
constexpr uint32_t V_IN = 0, C_L1 = 0x10, C_L2 = 0x20, PTB = 0x40, UCUT = 0xC0, CMD = 0xE0, UST = 0x100, HDR2 = 0x2E0, HDR1 = 0x2F0, LST = 0x300, UQ = 0xB40, UW = 0x1F60,
                   HIN = 0x1FC0, SELS = 3088, SELN = 15, SEL = HIN, HX = 0xD4C0, HTOT = HX + 0x2000, AXS = 528, AX = HTOT + 1024, VU_SIZE = 0x10400;
static_assert(SEL + SELN * SELS <= HX && HIN + K * 1024 <= HX && AX + 4 * AXS <= VU_SIZE && LST + 4 * (PRIOR + 1) <= UQ && 16 + PRIOR * 4 + CAP * 8 <= SELS);
// V_COUNT (tests only, HY41_COUNT=1): a word per sparse layer of the last step: groups of this chip's list | cut among equal scores << 10 | seq << 11
constexpr uint32_t UNOTE = UST + 4 * 64;
static_assert(UNOTE + 12 * 4 <= HDR2 && PRIOR + 1 < 1024);
// lanes, from A_VL, users u with u % 2 == lane: descriptors [u / 2][4]: to, bytes, last of the item, tag; slots [u / 2][2] for the
// histograms of even and odd rounds and [u / 2] for the candidates. With these three a slot is free when its next packet comes:
// what the other chips sent in between shows that they had the one before
constexpr uint32_t LDESC = 0, LSLOT = 0x200, LCAND = LSLOT + 16 * 1024, VL_SIZE = LCAND + 8 * AXS;
// The new tokens' keys: layer sub's K core 16 + sub % 8 (no window attention there) norms them, and pools those of a finished group.
// From A_VK: constants of two layers [sub / 8] (as in d_map.h: value and gate matrix, two norms, cos and sin of 3 positions, biases),
// inbox [user]: key 128 fp32, cos and sin of the position, tag; work areas
constexpr uint32_t KEY0 = 16, KC_V = 0, KC_G = 0x8000, KC_NT = 0x10000, KC_NK = 0x10200, KC_R3 = 0x10400, KC_APE = 0x10800, KCS = 0x12800, KIN = 2 * KCS, KINS = 1040,
                   KW_OUT = KIN + 16 * KINS + 0x300, KW_TKS = KW_OUT + 0x400, KW_PART = KW_TKS + 0x1000, KW_G = KW_PART + 0x400, KW_V = KW_G + 0x2000, KW_PO = KW_V + 0x2000,
                   KW_LIN = KW_PO + 0x2000, KW_KEY = KW_LIN + 0x1000, VK_SIZE = KW_KEY + 0x400;
static_assert(KW_PART % 64 == 0 && KW_G % 64 == 0);
constexpr uint32_t key_core(uint32_t sub) { return KEY0 + (sub & 7); }
// CBs of the K cores (numbers as in d_map.h): formats F32, Q, KEY, S; KR key pages, VSB bucket tiles (keys: results), VGO keys: work. User core: formats VINT, VINTO, signal VR
#ifndef V_CBS
#define V_CBS
constexpr uint32_t C_F32 = dsa::C_F32, C_Q = dsa::C_Q, C_KEY = dsa::C_KEY, C_S = dsa::C_S, KR = dsa::KR, VSB = dsa::SB, VGO = dsa::SA;
constexpr uint32_t C_INT = dsa::C_INT, C_INTO = dsa::C_INTO, VR = 26;
#endif
inline uint32_t groups_of(uint32_t own, uint32_t chip) { return (own + 3 - chip) >> 2; }  // groups < own with g % 4 == chip
inline uint32_t batches_of(uint32_t pos, uint32_t chip) {
    const uint32_t own = pos >> 2;
    return (int32_t)pos < 0 || own <= PRIOR ? 0 : (groups_of(own, chip) + 63) >> 6;
}
// the users of the pass that begins with user u: returns the next pass's first user (or U), n = batches on this chip
inline uint32_t pass_end(const volatile uint32_t* pos, uint32_t u, uint32_t chip, uint32_t& n) {
    uint32_t s = 0;
    n = 0;
    for (; u < U; ++u) {
        s += batches_of(pos[u], 0);
        if (s > CAPT) break;
        n += batches_of(pos[u], chip);
    }
    return u;
}
inline uint32_t core_begin(uint32_t n, uint32_t j) { return n * j / K; }
}  // namespace vs
