// DSA attention (sparse: the 511 best earlier groups of 4 tokens, and the own one), decode: constants and the L1 map shared
// by the K cores (d_a, d_b, d_compute), the fabric lanes (d_lane) and the test.
//
// Group g lives on chip g % 4. One user, 24 K cores in two boxes (16 + 8), core j:
//   sums     j 0-7 the index query of bank j, j 8-19 the 12 pieces of kv_a (latent 0-7, krot 8, token key 9-10, head weights 11)
//   scores   every core: the KV blocks B with B % 24 == j, 16 keys a block and chip
//   HUB      histogram of the scores over all cores and chips -> the bucket of the 511th -> exact cut inside it -> lists
//   units    unit k = 8 selected groups = 32 tokens, on core k % 24: P_k = exp(Q . L_k^T / 16)
//   keys     the token key of a new token, and the pooled key of its group with the group's last token: on core KC = the layer's
//            number among the sparse layers, behind the output
//   columns  core d < 16: o[32 heads, latent columns 32 d..] = sum_k P_k . L_k; core 16: the same with ones = the divisor
// The lanes then bring the sums of head h to its owner chip h / 8, whose W cores add the four chips' parts.
//
// score order: y = bits(score + 96) as an integer, so buckets are shifts; equal scores: the lower group id wins.
#pragma once
#include <cstdint>
#ifndef DSA_ARG0
#define DSA_ARG0 0
#endif
namespace dsa {
constexpr uint32_t K = 24, HUB = 23, HOME = 20, WCORE = 19, COLS = 17, PRIOR = 511, CAP = 128;
constexpr uint32_t KEYPAGE = 2176, GROUP = 4608, PIECES = 36, RINGP = 16, TS = 2112;  // TS: a 2048 B tile, 16 B with its sequence number, padding
constexpr uint32_t Y_LO = 0x42A00000, Y_SH = 14;                                      // first window: [-16, 16) in 256 buckets
// DRAM, interleaved: latents, page (layer * pool + block) * 16 + group in block; keys, page layer * (pool rounded up to 8) +
// block; token keys of unfinished groups, page layer * 16 + slot: [4 tokens x 128] bf16; page table, page slot: 4096 u16.
// block 0 is never written
constexpr uint32_t PARTPAGE = 1024, PTPAGE = 8192;
// standalone test's item table, 8 words each: position, slot
enum Tab : uint32_t { T_POS, T_SLOT };
struct Job { uint32_t seq, pos, slot, sub, rope; };  // seq: number of the item, from 1, never reset. sub: layer. rope: L1, cos and sin
// K cores: counters (16 B apart)
constexpr uint32_t C_SUM = 0x00, C_HOME = 0x10, C_W = 0x20, C_QI = 0x30, C_QV = 0x50, C_CUT = 0x70, C_L1 = 0x80, C_L2 = 0x90, C_ROW = 0xA0, C_HIST = 0xB0,
                   C_HX = 0xC0, C_AMB = 0x100, C_AX = 0x110, C_SEL = 0x150, CMD = 0x170, C_SENT = 0x180, FLAG_B = 0x190, DONE_A = 0x1A0, DONE_B = 0x1B0,
                   SAVE = 0x1C0, C_PT = 0x220, C_TK = 0x230, C_TKS = 0x250;  // SAVE: running counts between launches: DM b 10 words, compute 2
// C_SENT (HOME): WCORE's multicasts of head weights have been acknowledged, HOME may send its own
// CUT: lo, hi, shift, 1 = final, candidates in [lo, hi), wanted of them, 1 = tie mode, the tied score. HDR1: n1. HDR2: groups, tokens
constexpr uint32_t CUT = 0x200, HDR2 = 0x240, ROW = 0x300, QIDX = 0x800, QV = 0x1800, SUMIN = 0xA800, SUMOUT = 0xC800, HOMEIN = 0xCC00, ROWOUT = 0xDC00,
                   WTILE = 0xE400, KRING = 0xE800, SCORES = 0x17000, HOWN = 0x1A000, HIN = 0x1A400, HSUM = 0x20400, HXIN = 0x20800, HTOT = 0x22800,
                   AMBIN = 0x22C00, AMBS = 1088, AXIN = 0x29400, AXS = 576, SELIN = 0x2E000, SELS = 2112, HDR1 = 0x3A9F0, LST = 0x3AA00,
                   SELOUT = 0x3B200, AMBOUT = 0x3BA40, UNITS = 0x3C100, PIN = 0x58000, LIN = 0x7A000, PT = 0x9C000, OOUT = 0xBC000, ONES = 0xBD000,
                   TABLE = 0xBF000, ITD = 0xC0000, STAMPS = 0xC8000, SIZE = 0xCC000;  // ITD (test): 1 KB per item: cos, sin of the position. STAMPS: the last 8 items
// HOME: the latent norm's weights, 2 KB per layer. KC, one layer each: [128 x 128] value and gate matrices, two norms, cos and sin
// of 3 positions, the 4 tokens' biases; work areas
constexpr uint32_t LATW = 0x9E000, KM_V = 0x9E000, KM_G = 0xA6000, KN_T = 0xAE000, KN_K = 0xAE200, ROPE3 = 0xAE400, APE = 0xB0000, TKIN = 0xB2000,
                   TKOUT = 0xB3000, TKS = 0xB3400, TKP = 0xB4400, KG = 0xB4800, KV = 0xB6800, KPO = 0xB8800, KLIN = 0xBA800, KEYO = 0xBB800;
constexpr uint32_t UNIT = 18 * TS;
static_assert(AMBIN + K * AMBS <= AXIN && AXIN + 8 * AXS <= SELIN && SELIN + K * SELS <= HDR1 && UNITS + 3 * UNIT <= PIN && PIN + 65 * TS <= LIN && LIN + 65 * TS <= PT);
static_assert(KRING + RINGP * KEYPAGE <= SCORES && UNITS % 64 == 0 && KRING % 64 == 0);
// tile t of the query (0-15 latent, 16-17 rotary) in QV: one half per lane, contiguous
constexpr uint32_t qv_at(uint32_t t) { return QV + (t < 8 ? t : t == 16 ? 8 : t < 16 ? t + 1 : 17) * 2048; }

// lanes. Exchanges: 0 index query, 1 qv, 2 histogram (lane 0), 3 candidates in the cut's bucket (lane 1), 4 sums to the owner chips
constexpr uint32_t L_OWN = 0, L_FAB = 0x50, LX0 = 0x400, STG0 = 0xC00, LX1 = 0x1400, X1 = 4608, STG1 = 0x5C00, LX2 = 0xA400, LX3 = 0xA800, LX4O = 0xB000,
                   LX4I = 0xF400, X4 = 4352, L_FLAG = 0x13800, L_SAVE = 0x13820, L_STAMPS = 0x13840, L_SIZE = 0x18000;
// a histogram of the next round may arrive while the lane still sends the last one's: two buffers in turn, as at the hubs (HXIN)
constexpr uint32_t lx2(uint32_t gen) { return LX2 + gen * 0x800; }
static_assert(LX2 + 0x400 <= LX3 && LX3 + 16 + CAP * 4 <= LX2 + 0x800 && LX2 + 0x800 + 0x400 <= LX4O);
constexpr uint32_t N0 = 4, N1 = 24, N4 = 2 * COLS;  // arrivals from this chip before an exchange is sent
constexpr uint32_t l_fab(uint32_t x, uint32_t c) { return L_FAB + (x * 4 + c) * 16; }
// W cores: per chip the sum over its tokens (512 bf16) and the divisor's part (16 equal fp32), and their count
constexpr uint32_t W_NUM = 0, W_DEN = 4096, W_SIZE = 4096 + 256;
// common runtime args from DSA_ARG0 on: K block, lane block, W block, W count, items, chip, the four DRAM buffers, bytes per bank and
// layer of latents and keys, the boxes (2 x x0 y0 x1 y1 packed), then K, 2 lanes, 32 W
enum Arg : uint32_t { A_B, A_L, A_W, A_WO, A_N, A_CHIP, A_LAT, A_KEY, A_PART, A_PT, A_LATS, A_KEYS, A_BOX, A_KXY = A_BOX + 2, A_LXY = A_KXY + K, A_WXY = A_LXY + 2 };
// CBs of the K cores: 0-9 formats only; handshakes: key pages, results to DM a and b
// (0-7 belong to the sliding-window kernels)
constexpr uint32_t C_F32 = 8, C_Q = 9, C_KEY = 10, C_L = 11, C_INT = 12, C_S = 13, C_O32 = 14, C_ROW16 = 15, C_INTO = 16, C_P = 17, KR = 18, SA = 19, SB = 20,
                   C_B16 = 21, SC = 22, C_H32 = 23, C_F16 = 24;
// a wait that gives up (tests of the decode program): notes counter, wanted, had. The decode program's block lies DBLK before A_B
constexpr uint32_t DBLK = 0x42000, LBLK = 0x20000, D_STUCK = 0x200;
}  // namespace dsa
