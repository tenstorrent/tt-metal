// Sparse attention of the verify pass: up to 4 rows of a pass (a batch: consecutive positions of one slot) in one job. The stages, roles of
// the 24 K cores, DRAM layout and constants are those of d_map.h; every stage runs over all rows of the batch before the next one starts. Per
// row: a front block (queries, sums, list), a block on the lanes, a hub core. A row's list and the order of its sums are those it has alone.
//   units    those of all rows are numbered one after the other: unit n on core n % 24, its tiles at lin(n), pin(n) of the column cores. If a
//            batch has more than NU, it goes on in parts (part_end), one after the other
//   rows     concern each other in two ways: a row's group holds tokens of rows before it (their latents come from L1, d_map's ROW), and a row
//            may complete a group that is a candidate for the rows behind it (its key is written, then the block with it is scored)
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_map.h"
#ifndef SV_NU
#define SV_NU 72
#endif
#ifndef SV_YLO
#define SV_YLO 0x42A00000
#endif
namespace dsa {
constexpr uint32_t NB = 4, NU = 72, NUSE = SV_NU;  // NUSE: smaller only in tests of the parts. A row has 65 at most
constexpr uint32_t YLO = SV_YLO;  // Y_LO, where the first histogram's window begins; another one only in tests of scores outside it
#ifdef DFLY
constexpr bool HAS_INDEX = false;  // the drafter's layers: the groups are given, and nothing of the target's state is written
#else
constexpr bool HAS_INDEX = true;
#endif
struct Batch { uint32_t seq, before, first, n, slot, sub, pos[NB]; };  // seq: batches so far, from 1; before: rows of all batches before; first: its first row
// Counters that several rows have: word i of the same 16 B. The source of a multicast has the same place in its 16 B
constexpr uint32_t C_KD = 0x200, C_PN = 0x210, C_PG = 0x240, KDF = 0x260, PGF = 0x270;  // key of the batch written; parts: cores done, go; their sources
// front block of a row
constexpr uint32_t FQV = 0, FQI = 0x9000, FSUM = 0xA000, FWT = 0xC000, FHOWN = 0xC400, FROW = 0xC800, FCUT = 0xCD00, FHDR = 0xCD40, FLST = FHDR + 16, FSO = 0xD5C0, FAO = 0xDE00,
                   FOUT = 0xE240, FS = 0xEA40;
constexpr uint32_t FRONT = 0x800, OOUTS = FRONT + NB * FS, KRINGS = OOUTS + NB * 4096, SCO = KRINGS + RINGP * KEYPAGE, SCO1 = 0x3000, UNIT4 = (SCO + NB * SCO1 + 63) / 64 * 64, HUBA = (UNIT4 + 3 * UNIT + 63) / 64 * 64;
constexpr uint32_t fb(uint32_t i) { return FRONT + i * FS; }
// a hub core, one per row
constexpr uint32_t YIN = HUBA, YSUM = YIN + K * 1024, YXIN = YSUM + 1024, YTOT = YXIN + 8192, YAMB = YTOT + 1024, YAX = YAMB + K * AMBS, YSEL = YAX + 8 * AXS, YEND = YSEL + K * SELS;
constexpr uint32_t hub_of(uint32_t i) { return i < 3 ? HUB - i : 18; }
// HOME (no hub): the rows' latents; core KC (no hub, not HOME): the rows' token keys
constexpr uint32_t ZIN = HUBA, ZOUT = ZIN + NB * 4096, TKI = HUBA, TKO = TKI + NB * 4096;
constexpr uint32_t LINA = (YEND + 63) / 64 * 64, NLA = (PT - LINA) / TS, PINS = STAMPS + 0x800, LINB = PINS + NU * TS, B_END = LINB + (NU - NLA) * TS;
constexpr uint32_t pin(uint32_t n) { return PINS + n * TS; }
constexpr uint32_t lin(uint32_t n) { return n < NLA ? LINA + n * TS : LINB + (n - NLA) * TS; }
constexpr uint32_t qv_of(uint32_t i, uint32_t t) { return fb(i) + FQV + qv_at(t) - QV; }
static_assert(FS % 64 == 0 && FHDR + 16 + 2064 <= FSO && FSO + SELS <= FAO && FAO + AMBS <= FOUT && FOUT + 2048 <= FS && LINA < PT && B_END <= 0x142400 + 0x8000 - DBLK);
static_assert(PINS % 64 == 0 && UNIT4 % 64 == 0 && NUSE <= NU && Y_LO == 0x42A00000);
constexpr uint32_t units_of(uint32_t m) { return (m + 7) >> 3; }
// the rows from i on whose units fit together: the first row that does not belong to the part
template <class M>
inline uint32_t part_end(uint32_t i, uint32_t n, M m) {
    uint32_t sum = units_of(m(i)), e = i + 1;
    while (e < n && sum + units_of(m(e)) <= NUSE) sum += units_of(m(e++));
    return e;
}
constexpr uint32_t tag_of(uint32_t seq, uint32_t part) { return seq * 4 + part; }
// The 16 B behind a tile at lin(n) or pin(n): tag, MARK. Between two batches the window layers' units and new latents (s.hpp KL2, KO, KTOKS) lie
// over most of them, and a pair of bf16 there, (v, 0), can be any tag from 128 to 65535. MARK is two NaNs, which no data has: flags.md
constexpr uint32_t MARK = 0xFFFFFFFF;
constexpr bool is_here(uint32_t w0, uint32_t w1, uint32_t tag) { return w0 == tag && w1 == MARK; }
}  // namespace dsa
