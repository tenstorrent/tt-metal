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
constexpr uint32_t CT_NKVH = 9;     // kv H cores (SEM_KV target)

// runtime args
constexpr uint32_t RA_C = 0;
constexpr uint32_t RA_HKIND = 1;  // 0 none, 1 q, 2 k, 3 v, 4 kv (full layer: K and V from raw k)
constexpr uint32_t RA_HHEAD = 2;
constexpr uint32_t RA_RHEAD = 3;  // reducer head, NONE if not a reducer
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
constexpr uint32_t RA_COS = 15;
constexpr uint32_t RA_SIN = 16;
constexpr uint32_t RA_ROPE_PAGE = 17;
constexpr uint32_t RA_NW = 18;
constexpr uint32_t RA_MYXY = 19;
constexpr uint32_t RA_DBG = 20;
constexpr uint32_t RA_NRECT = 21;  // chunk-core rectangles (x0,y0,x1,y1 virtual), up to 4
constexpr uint32_t RA_RECTS = 22;
constexpr uint32_t RA_NOUT = 38;  // (M columns << 8) | output cores per column; RA_OUTS: column-major x<<16|y
constexpr uint32_t RA_OUTS = 39;
constexpr uint32_t RA_QH = 47;   // 16 q H cores (x<<16|y)
constexpr uint32_t RA_KH = 63;   // 8 k H cores (full: [0] = kv core)
constexpr uint32_t RA_VH = 71;   // 8 v H cores (full: [0] = kv core)
constexpr uint32_t RA_RED = 79;  // 16 reducer cores
constexpr uint32_t RA_HUB = 95;  // hub core (x<<16|y): gathers "H done" and "output written" signals
constexpr uint32_t RA_ISHUB = 96;
constexpr uint32_t RA_COUNT = 97;

constexpr uint32_t NONE = 0xFFFFFFFFu;
constexpr uint32_t HK_NONE = 0, HK_Q = 1, HK_K = 2, HK_V = 3, HK_KV = 4;

// semaphores (A cores own ids 8..15; SEM_ATTN lives on the M cores)
constexpr uint32_t SEM_QKV = 8;
constexpr uint32_t SEM_H = 9;     // chunk cores: all H outputs ready (one multicast increment from the hub)
constexpr uint32_t SEM_HUB = 10;  // hub: H cores done (unicast increments)
constexpr uint32_t SEM_PART = 11;
constexpr uint32_t SEM_OUT = 12;  // hub: reducers' output tiles landed on the M cores
constexpr uint32_t SEM_ATTN = 0;

constexpr uint32_t NQH = 16;                // q heads
constexpr uint32_t KV_TILE = 1088;          // bfp8 32x32 tile
constexpr uint32_t BF_TILE = 2048;          // bf16 32x32 tile
constexpr uint32_t VOFF = 16 * KV_TILE;     // V tiles in the kvp buffer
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
constexpr uint32_t CB_COS = 20;
constexpr uint32_t CB_SIN = 21;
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
constexpr uint32_t CB_W2 = 39;
constexpr uint32_t CB_ROUT = 40;
constexpr uint32_t CB_WSCR = 41;
constexpr uint32_t CB_RSCR = 42;
constexpr uint32_t CB_OSTG = 43;
constexpr uint32_t CB_NEG =
    44;  // reader: -max mask tile (rows 0..15)  // reducer output staging: HDT x 1 KB (rows 0..15 of each output tile)

// plan words (reader -> compute, in CB_PLAN)
constexpr uint32_t PL_NPIECES = 0;
constexpr uint32_t PL_NBLK = 1;
constexpr uint32_t PL_PIECES = 2;  // 3 words per piece: nch, mask_first, mask_last
constexpr uint32_t MAXP = 20;

// debug timestamps (words in the per-core dbg buffer)
constexpr uint32_t DBG_W_START = 0, DBG_W_HIN = 1, DBG_W_HOUT = 2, DBG_W_Q = 3, DBG_W_PART = 4, DBG_W_RIN = 5,
                   DBG_W_ROUT = 6, DBG_R_START = 8, DBG_R_KV = 9, DBG_R_END = 10;

}  // namespace attn
