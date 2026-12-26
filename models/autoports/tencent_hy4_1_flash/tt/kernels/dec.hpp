// The resident decode program, one user: what every kernel shares. The step is a list of ITEMS (half-layers: attention or
// MLP), each ending in the layer boundary (norm of its output, stream update, next mix, next input). L1 offsets are into one
// buffer at the same address on every core; semaphores are counters that only grow, so no reset and no race.
#pragma once
#include <cstdint>
namespace dec {
// START: embedding of the token -> first input. ENG: engram layer in front of an attention item. HEAD: logits and sampling
enum Kind : uint32_t { SWA = 0, DSA = 1, MOE = 2, DENSE = 3, START = 4, ENG = 5, HEAD = 6 };
constexpr uint32_t WS = 32, OWNERS = 48, LANES = 2, T32 = 4096, TOPK = 16;
// common runtime args
enum Arg : uint32_t { A_BASE, A_SPARE, A_ITEMS, A_TABLE, A_CHIP, A_ROOT, A_TOPK, A_RING_S, A_RING_E, A_N };
#define DEC_ARGS                                                                                                              \
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE),                                                             \
                   items = get_common_arg_val<uint32_t>(dec::A_ITEMS), ntab = get_common_arg_val<uint32_t>(dec::A_TABLE),      \
                   chip = get_common_arg_val<uint32_t>(dec::A_CHIP);                                                          \
    (void)B; (void)items; (void)ntab; (void)chip;
// item i of the run uses table entry i % ntab. Table (every core), 32 B per entry
constexpr uint32_t TABLE = 0x1000;
enum Tab : uint32_t { T_KIND, T_CONST, T_SUB, T_STATIC, T_BURSTS, T_EXPERTS, T_FLAGS };  // T_SUB: number among the items of its kind.
// T_STATIC: this core's DRAM address. T_FLAGS bit 0: the extent ends here

// semaphores (16 B apart), by who waits on them. Every core: X
constexpr uint32_t S_X = 0;
constexpr uint32_t S_Q = 32, S_PAIR = 48, S_OL = 64, S_GU = 80, S_MX = 96, S_ID = 112, S_MS = 128, S_EV = 400;              // W
constexpr uint32_t S_K = 16, S_IN = 144, S_IN2 = 160, S_P = 176, S_EI = 416, S_NX = 432, S_ITEM = 448;                     // owner
constexpr uint32_t S_O = 192, S_FAB = 208;                                                                               // lane (FAB: 4 chips)
constexpr uint32_t S_G = 272, S_XG = 288, S_QIN = 304, S_LX = 320, S_IDS = 336, S_MSG = 352, S_BW = 384, S_BEST = 464;     // root
constexpr uint32_t S_SC = 368;                                                                                           // topk
constexpr uint32_t S_SRC = 480;
// DEC_BAIL (tests): a wait longer than this many cycles notes (counter address, wanted, had) once per RISC and goes on
constexpr uint32_t STUCK = 0x200;      // [who] x 16 B
// Counters only grow, also from one launch to the next: every RISC keeps its own running counts here, [who] x 8 words.
// Word 7 is the number of items done (the host zeroes everything once).
constexpr uint32_t STATE = 0x280;
constexpr uint32_t STAMPS = 0x400;     // [who 0-3][item % 4][16]
enum Who : uint32_t { DM0 = 0, DM1 = 1, TR = 2 };
constexpr uint32_t stamp_at(uint32_t who, uint32_t item, uint32_t k) { return STAMPS + who * 256 + (item & 3) * 64 + k * 4; }

// all cores: the layer input, 3072 bf16. Multicasts of the root go to the whole grid: X, Q, MX, ID, MS and K are reserved everywhere
constexpr uint32_t X = 0x2000;
constexpr uint32_t Q = 0x3800, MX = 0x4000, ID = 0x4C00, MS = 0x4D00, K = 0x5000, COMMON_END = 0x5600;
// W cores
constexpr uint32_t QP = 0x5600, OL = 0x5800, GUIN = 0x5C00, AO = 0x6400, OQA = 0x6600, OQB = 0x6800, OKV = 0x6C00, OG = 0x7800, OQV = 0x7C00, OQR = 0x8000, OV = 0x8400,
                   OGU = 0x8800, OPO = 0x8A00, META = 0x8C00, OPR = 0x8E00, OSD = 0x9600, OEX = 0xA200, OOP = 0xBA00, ROPE = 0xEA00, EV = 0xEC00, OEG = 0xF800,
                   SAMP = 0xFFC0, RINGS = 0x10000;      // EV: 768 B per engram layer. SAMP: 1 / temperature, noise on, seed 0, seed 1
constexpr uint32_t OHD = OOP, OBEST = OSD;                                     // LM head: 30 tiles of logits; best per lane
constexpr uint32_t DGI = OSD;                                                  // layer 0: gated activations, 16x16 tiles
// owners (48 x 64 hidden values)
constexpr uint32_t PO = 0x5800, XO = 0x5C00, VR = 0x6000, V = 0x8000, IN = 0xA000, IN2 = 0xC000, G = 0xD000, FO = 0xD800, BIAS = 0xE000, P = 0x11000, EI = 0x12000,
                   ES = 0x13000, NX = 0x14000, ECE = 0x18000, EB4 = 0x1C000, CONSTS = 0x20000;
constexpr uint32_t GENS = 8;                                                   // P and the lanes' packets: buffers by exchange number
constexpr uint32_t C_F = 0, C_N = 8192, CONST_BYTES = 8704;                    // per item: F fp32 2 tiles, then [output norm, next norm] 64 fp32 each
// root
constexpr uint32_t GI = 0x6000, FI = 0x9000, O = 0xF000, GS = 0x10000, FS = 0x11000, T = 0x12000, QIN = 0x16000, LX = 0x17000, IDSRC = 0x17C00, MSG = 0x17D00, HCB = 0x18000,
                   BW = 0x1A000, BEST = 0x1A400, BESTS = 0x1A440, TOK = 0x1A480, QWS = 0x20000;   // HCB: per item, base[8] and scale[2] of the next mix
// topk core
constexpr uint32_t SCORES = 0x6000, TB = 0x7000, TO = 0x8000, TIDS = 0x9000, TBIAS = 0xA000;       // TBIAS: 2048 per MoE layer
// lanes
constexpr uint32_t LS = 0x6000, PKT = 3072, PART = 128;
}  // namespace dec
