// The resident decode program, one user: what every kernel shares. The step is a list of ITEMS (half-layers: attention or
// MLP), each ending in the layer boundary (norm of its output, stream update, next mix, next input). L1 offsets are into one
// buffer at the same address on every core; semaphores are counters that only grow, so no reset and no race.
#pragma once
#include <cstdint>
namespace dec {
enum Kind : uint32_t { SWA = 0, DSA = 1, MOE = 2, DENSE = 3 };
constexpr uint32_t WS = 32, OWNERS = 48, LANES = 2, T32 = 4096, TOPK = 16;
// common runtime args
enum Arg : uint32_t { A_BASE, A_ITEM0, A_ITEMS, A_TABLE, A_CHIP, A_ROOT, A_TOPK, A_RING_S, A_RING_E, A_N };
#define DEC_ARGS                                                                                                              \
    const uint32_t B = get_common_arg_val<uint32_t>(dec::A_BASE), item0 = get_common_arg_val<uint32_t>(dec::A_ITEM0),          \
                   items = get_common_arg_val<uint32_t>(dec::A_ITEMS), ntab = get_common_arg_val<uint32_t>(dec::A_TABLE),      \
                   chip = get_common_arg_val<uint32_t>(dec::A_CHIP);                                                          \
    (void)B; (void)item0; (void)items; (void)ntab; (void)chip;
// item i of the run uses table entry i % ntab. Table (every core), 32 B per entry
constexpr uint32_t TABLE = 0x1000;
enum Tab : uint32_t { T_KIND, T_CONST, T_BIAS, T_STATIC, T_BURSTS, T_EXPERTS, T_FLAGS };  // T_STATIC: this core's DRAM address. T_FLAGS bit 0: the extent ends here

// semaphores (16 B apart). Every core: X. W: Q PAIR OL GU MX ID MS. Owner: K IN IN2 P. Lane: O FAB x4. Root: G XG QIN LX IDS MSG. Topk: SC
constexpr uint32_t S_X = 0, S_K = 16, S_Q = 32, S_PAIR = 48, S_OL = 64, S_GU = 80, S_MX = 96, S_ID = 112, S_MS = 128, S_IN = 144, S_IN2 = 160,
                   S_P = 176, S_O = 192, S_FAB = 208, S_G = 272, S_XG = 288, S_QIN = 304, S_LX = 320, S_IDS = 336, S_MSG = 352, S_SC = 368, S_SRC = 480;
// DEC_BAIL (tests): a wait longer than this many cycles notes (counter address, wanted, had) once per RISC and goes on
constexpr uint32_t STUCK = 0x200;      // [who] x 16 B
constexpr uint32_t STAMPS = 0x400;  // [who 0-3][item % 4][16]
enum Who : uint32_t { DM0 = 0, DM1 = 1, TR = 2 };
constexpr uint32_t stamp_at(uint32_t who, uint32_t item, uint32_t k) { return STAMPS + who * 256 + (item & 3) * 64 + k * 4; }

// all cores: the layer input, 3072 bf16
constexpr uint32_t X = 0x2000;
// W cores
constexpr uint32_t Q = 0x3800, QP = 0x4000, OL = 0x4200, AO = 0x4600, MX = 0x4800, ID = 0x5400, MS = 0x5500, GUIN = 0x5800, OQA = 0x6000, OKV = 0x6400,
                   OG = 0x7000, OQB = 0x7400, OQV = 0x7800, OV = 0x7C00, OGU = 0x8000, OPO = 0x8400, META = 0x8800, OPR = 0x9000, OSD = 0x9800, OEX = 0xA800,
                   OOP = 0xC000, ROPE = 0xF000, RINGS = 0x10000;
// owners (48 x 64 hidden values) and the root: the boundary, as in bnd.hpp
constexpr uint32_t VR = 0x4000, V = 0x6000, IN = 0x8000, IN2 = 0xA000, G = 0xB000, FO = 0xB800, PO = 0xC000, P = 0xC400, XO = 0xC800, K = 0xD000,
                   CONSTS = 0x10000;                                  // per item: F 8192 (fp32), then N 2 x 4096
constexpr uint32_t C_F = 0, C_NW = 8192, CONST_BYTES = 16384;
constexpr uint32_t BIAS = 0xD600;                                       // owners 6, 7: 256 per MoE layer, routing bias of 64 experts
constexpr uint32_t GI = 0x4000, FI = 0x7000, O = 0xD800, GS = 0xE800, FS = 0xF800, T = 0x10800, QIN = 0x14800, QWS = 0x20000, LX = 0x17000, IDSRC = 0x17C00,
                   MSG = 0x17D00, HCB = 0x18000;                      // HCB: per item, base[8] and scale[2] of the NEXT mix, fp32
// topk core
constexpr uint32_t SCORES = 0x4000, TB = 0x5000, TO = 0x6000, TIDS = 0x7000, TBIAS = 0x8000;  // TBIAS: 2048 per MoE layer
// lanes
constexpr uint32_t LS = 0x4000, PKT = 3072, PART = 128;
constexpr uint32_t lane_of(uint32_t owner) { return owner & 1; }
}  // namespace dec
