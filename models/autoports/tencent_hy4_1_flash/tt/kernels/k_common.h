// K cores (sliding-window attention on the latent KV): constants and the L1 map shared by k_a, k_b, k_compute and the test.
//
// 16 K cores. Bucket 1: every core serves the one user, core c holds window unit c (32 positions) for the scores and latent
// columns 32c..32c+31 of the whole window for the output. Bucket 16: core c serves user c alone and holds its whole window.
// A window unit is 32 positions x 640 values as 20 bf16 tiles: 16 latent, 2 krot high, 2 krot low (krot = high + low).
// The user's DRAM ring is 32 such units (1024 positions), one 40960 B page each; position p is at window slot p % 512, so
// the window in L1 is always 16 full units and only the unit of p is merged from two ring pages.
#pragma once
#include <cstdint>

constexpr uint32_t B = get_compile_time_arg_val(0);       // users in the bucket: 1 or 16
constexpr uint32_t ROT_LO = get_compile_time_arg_val(1);  // 1: use the low halves of krot and q_rot
constexpr uint32_t NSEQ = get_compile_time_arg_val(2);    // layers to run
constexpr uint32_t CB_IN0 = get_compile_time_arg_val(3), CB_IN1 = get_compile_time_arg_val(4), CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t SIG_A = get_compile_time_arg_val(6), SIG_B = get_compile_time_arg_val(7);
constexpr bool SPREAD = B == 1;
constexpr uint32_t K = 16, H = 16;                  // K cores, heads per chip
constexpr uint32_t UNITS = SPREAD ? 1 : 16;         // window units per core
constexpr uint32_t OUT_TILES = SPREAD ? 1 : 16;     // output tile columns per core
constexpr uint32_t CT = SPREAD ? 1 : 4;             // of them per DEST block
constexpr uint32_t UNIT = 40960, LT = 2048, NQ = 20;
constexpr uint32_t EMPTY = 0xFFFFFFFF;               // never a pair of packed bf16 values
constexpr uint32_t SLOT = 1040;                     // a [16 heads x 32] bf16 tile and 16 B with its sequence number

// offsets in the K block of L1 (64 B aligned base, the same on all K cores)
constexpr uint32_t CNT_Q = 0, CNT_ROT = 16, Q_DONE = 32, CNT_D = 48, WIN = 64, CNT_KV = 80, BAD = 96;
constexpr uint32_t OFF_Q = 256, OFF_P = OFF_Q + NQ * SLOT, OFF_SUM = OFF_P + K * SLOT, OFF_T = OFF_SUM + K * 1024;
constexpr uint32_t OFF_O = OFF_T + 2048, OFF_D = OFF_O + 16 * 1024, OFF_L = OFF_D + (SPREAD ? 16 * LT : 0);
static_assert(OFF_L % 64 == 0 && OFF_D % 64 == 0);

// common runtime args
constexpr uint32_t A_BASE = 0, A_TABLE = 1, A_RING = 2, A_CNT_O = 3, A_RES = 4, A_KXY = 5, A_WXY = A_KXY + K;
// layer table entry (words): first ring page of the layer, L1 address of the token rows, W-side address of o, L1 address of the
// heads' exp(sink) (16 bf16 high, 16 bf16 low), then
// (slot, position) per row
constexpr uint32_t ENTRY = 4 + 2 * B;
