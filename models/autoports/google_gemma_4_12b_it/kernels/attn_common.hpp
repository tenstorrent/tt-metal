// SPDX-License-Identifier: Apache-2.0
// Attention stage (gemma-4-12B decode): ids and argument layout shared by attn_{reader,writer,compute}.cpp and
// mirrored in tt/attn_stage.py.
#pragma once
#include <cstdint>

namespace attn {

// core role variant (kernel define): H cores carry the norm/rope code, reducers the combine code
#ifdef ATTN_ROLE_H
constexpr bool ROLE_H = true;
#else
constexpr bool ROLE_H = false;
#endif
#ifdef ATTN_ROLE_R
constexpr bool ROLE_R = true;
#else
constexpr bool ROLE_R = false;
#endif

// compile-time args
constexpr uint32_t CT_HDT = 0;      // head_dim / 32
constexpr uint32_t CT_NQ = 1;       // q heads per kv group (2 sliding, 16 full)
constexpr uint32_t CT_G = 2;        // kv groups (8 sliding, 1 full)
constexpr uint32_t CT_KB = 3;       // tile rows per chunk
constexpr uint32_t CT_BST = 4;      // tile rows per cache block (1 sliding, 4 full)
constexpr uint32_t CT_NRT = 5;      // rotated tiles per half (4 sliding, 2 full)
constexpr uint32_t CT_SLIDING = 6;  // 1 sliding, 0 full
constexpr uint32_t CT_N = 7;        // chunk cores
constexpr uint32_t CT_PMAX = 8;     // reducer stack rows
constexpr uint32_t CT_NKVH = 9;     // kv H cores (k and v H cores signalling the hub)
constexpr uint32_t CT_RPH = 10;     // reducers per q head (each owns HDT / RPH output tiles)
constexpr uint32_t CT_TH = 11;      // M activation tile height (2/4/8/16): q/k/v in and attn out are [TH, 32] tiles
constexpr uint32_t CT_PSMIN = 13;   // fewest chunks per piece
constexpr uint32_t CT_KVBF = 16;    // K/V cache dtype: 1 bf16 (2048 B tiles), 0 bfp8_b (1088 B)
constexpr uint32_t CT_RB = 14;      // reducer stack ring blocks (32 slots each)
constexpr uint32_t CT_RBS = 15;     // ring blocks the credit schedule assumes (<= CT_RB; < CT_RB only to test)
constexpr uint32_t CT_TAPER = 21;   // piece taper F << 8 | T (attn_plan.hpp; 0 off)
constexpr uint32_t CT_CGRP = 22;
constexpr uint32_t CT_PS2 = 23;     // long-segment pieces PSBIG << 16 | NPU2 (attn_plan.hpp; 0 off)    // chunks per
                                    // compute group (one online-softmax step over CGRP chunks; 1 off)
constexpr uint32_t CT_DYN = 20;     // 1: pieces claimed at run time (fetch-add on the hub's SEM_FREE), not dealt
constexpr uint32_t CT_SNAKE = 19;   // 1: odd dealing rounds run from the last core
constexpr uint32_t CT_EAGER = 18;   // 1: reducers take every ready block at each piece boundary (tokens in CB_RTOK)
constexpr uint32_t CT_OF32 = 17;    // 1: partial rows (O, l, m) in fp32 on the reducer stack (ATTN_O_FP32), 0: bf16
constexpr uint32_t CT_NPU =
    12;  // most pieces (partial softmaxes) per user and kv group: fixes the batch-invariant split

// runtime args (per core); common runtime args: virtual xy (x<<16|y) of every chunk core, by chunk index
constexpr uint32_t RA_C = 0;
constexpr uint32_t RA_HKIND = 1;  // 0 none, 1 q, 2 k, 3 v, 4 kv (full layer: K and V from raw k)
constexpr uint32_t RA_HHEAD = 2;
constexpr uint32_t RA_RED = 3;  // reducer index r = head * RPH + part, NONE if not a reducer
constexpr uint32_t RA_B = 4;
constexpr uint32_t RA_POS = 5;
constexpr uint32_t RA_PT = 6;
constexpr uint32_t RA_PT_PAGE = 7;
constexpr uint32_t RA_KC = 8;
constexpr uint32_t RA_VC = 9;
constexpr uint32_t RA_QROWS = 10;
constexpr uint32_t RA_KVP = 11;
constexpr uint32_t RA_OSTK = 12;
constexpr uint32_t RA_ATTN = 13;
constexpr uint32_t RA_HIN = 14;
constexpr uint32_t RA_ROPE = 15;  // fp32 [max_pos, 2*n_rot] rows: cos | sin
constexpr uint32_t RA_ROPE_PAGE = 16;
constexpr uint32_t RA_NW = 17;
constexpr uint32_t RA_MYXY = 18;
constexpr uint32_t RA_DBG = 19;
constexpr uint32_t RA_NRECT = 20;  // chunk-core rectangles (x0,y0,x1,y1 virtual), up to 4
constexpr uint32_t RA_RECTS = 21;
constexpr uint32_t RA_NOUT = 37;  // (M columns << 8) | output cores per column
constexpr uint32_t RA_OUTS = 38;  // output cores, column-major (x<<16|y), up to 8
constexpr uint32_t RA_QB = 46;    // chunk index of the q H core of head 0 (head h at QB + h)
constexpr uint32_t RA_KB = 47;    // k H core of group 0 (full: the kv core)
constexpr uint32_t RA_VB = 48;    // v H core of group 0 (full: the kv core)
constexpr uint32_t RA_RB = 49;    // reducer 0 (reducer r at RB + r)
constexpr uint32_t RA_HUB = 50;   // hub core (x<<16|y): gathers the "H done" signals
constexpr uint32_t RA_ISHUB = 51;
// q rows of all users [B][16 heads][hd] gathered on the hub and multicast to every chunk core (small B), 0 = off
constexpr uint32_t RA_QALL = 52;
constexpr uint32_t RA_CNT = 53;  // reducers: per-user piece arrival counters (16 words, L1)
constexpr uint32_t RA_COUNT = 54;
// Common runtime args, per kernel (each kernel's copy sits in the kernel config ring, so each gets only what it reads):
//   writer: [0, N_XY) xy of the chunk cores, then with ATTN_WEIGHTS N + 1 cumulative plan-core weights (sum 65536);
//   reader: [0, N_XY) xy of the chunk cores (K/V holder lookup), [N_XY] xy of the core holding the DYN claim counter
//           (SEM_FREE); with ATTN_STOP_ON [N_XY + 1] the late-stop factor x256 and [N_XY + 2, N_XY + 2 + N) per plan
//           core 1 if it may stop; then with ATTN_WEIGHTS the N + 1 weights;
//   compute: none.
constexpr uint32_t N_XY = 90;

constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t HK_NONE = 0, HK_Q = 1, HK_K = 2, HK_V = 3, HK_KV = 4;

// semaphores (A cores own ids 8..15; SEM_ATTN lives on the M cores)
constexpr uint32_t SEM_QKV = 8;
constexpr uint32_t SEM_H = 9;     // chunk cores: all H outputs ready (one multicast increment from the hub)
constexpr uint32_t SEM_HUB = 10;  // hub: H cores done (unicast increments)
constexpr uint32_t SEM_FREE = 11;  // DYN: on the hub, the next piece number to claim (fetch-add by every reader)
constexpr uint32_t SEM_OUT = 12;  // hub: reducers' output tiles landed on the M cores
constexpr uint32_t SEM_ATTN = 0;

constexpr uint32_t NQH = 16;                // q heads
constexpr uint32_t BF_TILE = 2048;          // bf16 32x32 tile
constexpr uint32_t EPS_BITS = 0x358637BDu;  // 1e-6f

// circular buffers
constexpr uint32_t CB_PLAN = 0;
constexpr uint32_t CB_K = 1;
constexpr uint32_t CB_V = 2;
constexpr uint32_t CB_MASK = 3;
constexpr uint32_t CB_SCAL = 4;
constexpr uint32_t CB_ZERO = 5;
constexpr uint32_t CB_QRM = 6;
constexpr uint32_t CB_Q = 7;
constexpr uint32_t CB_S = 8;
constexpr uint32_t CB_P = 9;
constexpr uint32_t CB_MA = 10;
constexpr uint32_t CB_MB = 11;
constexpr uint32_t CB_LA = 12;
constexpr uint32_t CB_LB = 13;
constexpr uint32_t CB_CORR = 32;  // ids >= 32: not used by the tilize/untilize helpers
constexpr uint32_t CB_OA = 15;
constexpr uint32_t CB_OB = 16;
constexpr uint32_t CB_FIN = 17;
constexpr uint32_t CB_ORM = 18;
constexpr uint32_t CB_HX = 19;
constexpr uint32_t CB_COS = 20;   // RoPE tiles (fp32): NRT cos tiles, then NRT sin tiles
constexpr uint32_t CB_RSTG = 21;  // RoPE rows (fp32, row-major [32 users, 2*n_rot]: cos | sin), tilized into CB_COS
constexpr uint32_t CB_NW = 22;
constexpr uint32_t CB_SQ = 23;
constexpr uint32_t CB_HSC = 24;
constexpr uint32_t CB_RS = 25;
constexpr uint32_t CB_XN = 26;
constexpr uint32_t CB_QT = 27;
constexpr uint32_t CB_QROWS = 28;
constexpr uint32_t CB_KOUT = 29;
constexpr uint32_t CB_VOUT = 30;
constexpr uint32_t CB_OSTK = 31;
constexpr uint32_t CB_STK = 14;
constexpr uint32_t CB_MREF = 33;
constexpr uint32_t CB_SEL = 34;
constexpr uint32_t CB_E = 35;
constexpr uint32_t CB_ET = 36;
constexpr uint32_t CB_W = 37;
constexpr uint32_t CB_LINV = 38;
constexpr uint32_t CB_ACC = 39;  // reducer accumulators (fp32): W @ O parts, W @ l
constexpr uint32_t CB_ROUT = 40;
constexpr uint32_t CB_WSCR = 41;
constexpr uint32_t CB_RSCR = 42;
// reducer output staging (rows 0..15 of each output tile, 1 KB each)
constexpr uint32_t CB_OSTG = 43;
// reader: -max mask tile (rows 0..15)
constexpr uint32_t CB_NEG = 44;
constexpr uint32_t CB_RTOK = 45;
constexpr uint32_t CB_PIECE =
    46;  // DYN: reader -> compute, per claimed piece [nch, mask_first, mask_last, red blocks]; nch 0 ends
constexpr uint32_t CB_WPC = 47;  // DYN: reader -> writer, per claimed piece [valid, b, g, i, k0, k1]  // EAGER: writer
                                 // -> compute, one word per token: 1 = take a reducer block, 0 = done

// plan words (reader -> compute, in CB_PLAN)
constexpr uint32_t PL_NPIECES = 0;
constexpr uint32_t PL_NBLK = 1;
constexpr uint32_t PL_PIECES = 2;  // PL_W words per piece: nch, mask_first, mask_last, reducer blocks after it
constexpr uint32_t PL_W = 4;
constexpr uint32_t MAXP = 48;

// debug timestamps (words in the per-core dbg buffer)
constexpr uint32_t DBG_W_START = 0, DBG_W_HIN = 1, DBG_W_HOUT = 2, DBG_W_Q = 3, DBG_W_PART = 4, DBG_W_RIN = 5,
                   DBG_W_ROUT = 6, DBG_R_START = 8, DBG_R_KV = 9, DBG_R_END = 10;

}  // namespace attn
