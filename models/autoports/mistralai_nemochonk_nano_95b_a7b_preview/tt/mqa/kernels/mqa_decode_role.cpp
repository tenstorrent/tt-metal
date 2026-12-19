// SPDX-License-Identifier: Apache-2.0
// Sparse MQA (DSA) decode stage, one program per chip. The caches are sharded by sequence over the ND chips (chip c
// holds positions [32c, 32c+32) of every block of 32*ND positions, cache.py); every chip runs all 16 heads over its own
// positions and the chips merge: the top-2048 selection by mesh histograms, the attention flash-decoding style.
//
// Cores: user groups of G cores (up to MAXR rectangles), one group per user of the batch; core 0 of a group is its
// leader. Core g owns the chip's local key groups j (32 positions of block j) with j % G == g. One CCL core per chip
// (mqa_ccl_role.cpp) carries the cross-chip traffic: the leaders and combiners write into its buffer, it sends fused
// write + semaphore-increment packets to the leaders of the other chips.
// Per core and step:
//   NCRISC  constants (leader reads + multicasts), meta, input tiles, indexer-key tiles of its groups; leader: this
//           chip's q heads to the mesh, then the gathered q of all 16 heads to its group; K|V rows of the selected keys.
//   TRISC   q placement, score tiles (8 key groups x 4 heads per matmul tile, relu, weighted head sum by a second
//           matmul: 1024 scores per fp32 tile), owner's key-tile patch, flash attention of the 16 heads over its
//           selected rows, rescale to the chip max, combiner: Sel16 x stacked partials; leader: the mesh combine of
//           its chip's 4 heads (alpha = exp(M_c - M), Sel4 sum over chips, / L).
//   BRISC   appends, 16-bit radix select of the mesh top-2048 (two 8-bit histogram rounds: slices merged over the NoC
//           in the chip, chip histograms all-gathered over the fabric by the leaders; tie quotas by chip then core
//           order), selected list, max exchange, partial sends; combiners: chip partials to the owning chips;
//           leader: final output rows.
// Selection: exact top-2048 of the scores rounded to 16 bits (bf16-truncated order key); ties at the threshold are
// taken in chip, then core order. Positions t < 2048: every position 0..t (dense), no scoring.
#include "../../fused/kernels/fused_common.hpp"
#include "mqa_decode_common.hpp"
#include "mqa_fp8.h"

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "../../fused/kernels/sfpu_round.h"
#include "mqa_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#endif

using namespace mqa;

#define NAMED(x) get_named_compile_time_arg_val(x)
constexpr uint32_t G = NAMED("G");
constexpr uint32_t GX = NAMED("GX");
constexpr uint32_t ND = NAMED("ND");       // chips the sequence is sharded over
constexpr uint32_t BLK = 32 * ND;          // positions per block
constexpr uint32_t NB = NAMED("NB");       // batch (users)
constexpr uint32_t SELCAP = NAMED("SELCAP");
constexpr uint32_t DBGW = NAMED("DBGW");  // dbg page words: 16 + SELCAP (+ 2064 dbgo dump area)
constexpr uint32_t DBGO_OFS = 4 * (16 + SELCAP);  // dbgo dump area in the dbg page (bytes)
constexpr uint32_t SROWS = NAMED("SROWS");  // stack rows per combiner d tile: max(32, 16 G)
constexpr uint32_t KEYCAP = NAMED("KEYCAP");
// landing mode (the stage as a role of the fused mixer program): inputs from [RR,32]-tile landings, output face rows
// into the relay's landing. IN_LAND = 0: inputs / output as DRAM rows (standalone interim form)
constexpr uint32_t IN_LAND = NAMED("IN_LAND");
constexpr uint32_t RR = NAMED("RR");            // rows per landing tile (rows_for(B)); user u: row tile u / RR, row u % RR
constexpr uint32_t NW = NAMED("NW");            // cores per group with h-statistics tiles: min(G, 3 RR)
constexpr uint32_t T3 = 3 * RR;                 // act row tile (96 [RR,32] bf16 tiles) as 32x32 bf16 tiles
constexpr uint32_t COUT_PAGES = NAMED("COUT_PAGES");
constexpr uint32_t s_lact = NAMED("s_lact");    // act landed (count c_lact)
constexpr uint32_t c_lact = NAMED("c_lact");
constexpr uint32_t s_lidx = NAMED("s_lidx");    // mqa_idx landed: qi_raw 16 | ki_raw 4 | wi 1, fp32
constexpr uint32_t c_lidx = NAMED("c_lidx");
constexpr uint32_t s_lqkv = NAMED("s_lqkv");    // mqa_qkv landed: q 32 | kv 16, bf16
constexpr uint32_t c_lqkv = NAMED("c_lqkv");
constexpr uint32_t s_out = NAMED("s_out");      // relay core: output rows landed (one per user)
constexpr uint32_t LIDX_RT = 21 * RR * 128;     // bytes per row tile of the landings
constexpr uint32_t LQKV_RT = 48 * RR * 64;
constexpr uint32_t LOUT_RT = 32 * RR * 64;
constexpr uint32_t F32_INV_D = 0x39AAAAABu;     // 1 / 3072
constexpr uint32_t F32_INV_128 = 0x3C000000u;   // 1 / 128
constexpr uint32_t F32_EPS = 0x358637BDu;       // 1e-6 (indexer LayerNorms)
constexpr uint32_t cb_const = NAMED("cb_const");
constexpr uint32_t cb_in = NAMED("cb_in");
constexpr uint32_t cb_meta = NAMED("cb_meta");
constexpr uint32_t cb_qa = NAMED("cb_qa");
constexpr uint32_t cb_qrm = NAMED("cb_qrm");  // NCRISC -> TRISC: q of all heads, RM [32 rows x 256] (TRISC tilizes)
constexpr uint32_t cb_qsel = NAMED("cb_qsel");
constexpr uint32_t cb_wsel = NAMED("cb_wsel");
constexpr uint32_t cb_tmp = NAMED("cb_tmp");
constexpr uint32_t cb_kidx = NAMED("cb_kidx");
constexpr uint32_t cb_kold = NAMED("cb_kold");
constexpr uint32_t cb_patched = NAMED("cb_patched");
constexpr uint32_t cb_relu = NAMED("cb_relu");
constexpr uint32_t cb_scores = NAMED("cb_scores");
constexpr uint32_t cb_kvrm = NAMED("cb_kvrm");
constexpr uint32_t cb_kv = NAMED("cb_kv");
constexpr uint32_t cb_amask = NAMED("cb_amask");  // BRISC -> TRISC: meta2 page (always), then the mask (if needed)
constexpr uint32_t cb_s = NAMED("cb_s");
constexpr uint32_t cb_p = NAMED("cb_p");
constexpr uint32_t cb_m = NAMED("cb_m");
constexpr uint32_t cb_l = NAMED("cb_l");
constexpr uint32_t cb_cm = NAMED("cb_cm");
constexpr uint32_t cb_corr = NAMED("cb_corr");
constexpr uint32_t cb_x = NAMED("cb_x");  // landing mode, leader: NCRISC -> TRISC fp32: qi_raw (4 tiles, rows h), ki_raw;
                                          // unpacked to DST in fp32 (copy_tile only)
constexpr uint32_t cb_o = NAMED("cb_o");
constexpr uint32_t cb_mx = NAMED("cb_mx");  // TRISC -> BRISC fp32: row maxima; combiner: W; leader: chip l (col 0)
constexpr uint32_t cb_M = NAMED("cb_M");    // BRISC -> TRISC fp32: combiner: m, M (flat); leader: M_c, M, l_c rows
// combiner, BRISC -> TRISC bf16: weighted selection tiles [RT <= 32]; reuses cb_qsel (32 pages, drained after scoring)
constexpr uint32_t cb_wsc = cb_qsel;
constexpr uint32_t NA = (G + 31) / 32;  // combiner A tiles (row maxima)
constexpr uint32_t RT = SROWS / 32;       // stack tile pairs (O | l) per combiner d tile
constexpr uint32_t cb_ofin = NAMED("cb_ofin");  // TRISC -> BRISC: per d tile k, RM [32 x 64] = O_k | l (stack rows)
constexpr uint32_t cb_stackrm = NAMED("cb_stackrm");
constexpr uint32_t cb_stack = NAMED("cb_stack");
constexpr uint32_t cb_cout = NAMED("cb_cout");
constexpr uint32_t cb_land = NAMED("cb_land");  // leader: landing of the chips' partials (LROW rows, RM)
// DM-only buffers: one CB (same L1 address on every core), byte offsets
constexpr uint32_t cb_dm = NAMED("cb_dm");
constexpr uint32_t o_pt = NAMED("o_pt");
constexpr uint32_t o_xchg = NAMED("o_xchg");
constexpr uint32_t o_keys = NAMED("o_keys");
constexpr uint32_t o_sel = NAMED("o_sel");
constexpr uint32_t o_stage = NAMED("o_stage");
constexpr uint32_t o_lq = NAMED("o_lq");  // [ND][2 KB] q heads of every chip (leader lands them, multicasts to the group)
constexpr uint32_t o_lh = NAMED("o_lh");  // leader: [2 rounds][ND][HWORDS] chip histograms (bins | slice totals)
// program semaphores (ids; the CCL core's ones are incremented by the group cores)
constexpr uint32_t s_const = NAMED("s_const");    // group: gathered q landed
constexpr uint32_t s_in = NAMED("s_in");          // slice inbox: G per round
constexpr uint32_t s_merged = NAMED("s_merged");  // leader inbound: merged slices (G per round), maxima (G),
                                                  // local combiners' rows (8)
constexpr uint32_t s_glob = NAMED("s_glob");      // group: round results (1, 2), quotas (3)
constexpr uint32_t s_comb = NAMED("s_comb");      // combiner: stack rows landed
constexpr uint32_t s_meta = NAMED("s_meta");      // NCRISC -> BRISC: meta copy written
constexpr uint32_t s_patch = NAMED("s_patch");    // BRISC -> NCRISC: patched key tiles written back
constexpr uint32_t s_sel = NAMED("s_sel");        // BRISC -> NCRISC: selected list ready
constexpr uint32_t s_stat = NAMED("s_stat");      // leader: h-statistics partials landed (NW)
constexpr uint32_t s_kln = NAMED("s_kln");        // owner: the new indexer key landed in I_KLN (kI split)
constexpr uint32_t s_qln = NAMED("s_qln");        // group: normalized indexer q / key tiles landed (1)
constexpr uint32_t s_cq = NAMED("s_cq");          // CCL core: q heads staged (NB)
constexpr uint32_t s_ch0 = NAMED("s_ch0");        // CCL core: round-1 chip histograms staged (NB)
constexpr uint32_t s_ch1 = NAMED("s_ch1");        // CCL core: round-2 chip histograms staged (NB)
// sel24: round 3's own count (NB; its data in round 1's slots). Not s_ch0's 2nd count: a dense user's up-front
// increments would let round 1's phase go out before every user staged round 1, and with one increment round 3's never
// went out (mqa_sel24: CCL core polling, b2 t=[20, 40])
constexpr uint32_t s_ch2 = NAMED("s_ch2");
constexpr uint32_t s_cp = NAMED("s_cp");          // CCL core: partial rows staged (9 NB)
// switchable paths (decode.py NEMO_MQA_EXP): lscale default on (checked), mask opt-in until checked
constexpr bool EXP_LSCALE = NAMED("EXP_LSCALE") != 0;  // core partials: O scaled by bf16(l) / l
constexpr bool EXP_MASK = NAMED("EXP_MASK") != 0;      // attention mask by doubling NoC copies
// kI split: the leader multicasts qI alone (right after it); the new indexer key is normalized by the core holding
// position t (core 1 when that is the leader), off the leader's chain, and written to the owner's I_KLN tile
// (cores of one group only: with G = 1 the leader would be both consumers of cb_cout)
constexpr bool EXP_KSPLIT = NAMED("EXP_KSPLIT") != 0 && G > 1;
// speculative round 2: the previous step's round-1 bucket (per user, DRAM page A_SPEC) gets its low-byte histogram in
// the first pass; both histograms go out in one exchange; when round 1 lands on that bucket the threshold comes out of
// it (no rescan, no second exchange), else the normal round 2 runs
constexpr bool EXP_SPEC = NAMED("EXP_SPEC") != 0;
// small-write runs (combiner head rows, the leader's output rows) as stateful one-packet NoC writes, grouped by
// destination core (each plain noc_async_write reprograms the command buffer: ~60 ticks a 32 B write)
constexpr bool EXP_OUTW = NAMED("EXP_OUTW") != 0;
// pass 1 (keys + histogram) with 4 independent score loads in flight (L1 loads ~12-20 ticks each; the histogram's
// local stores in between kept the compiler from hoisting them: ~27 ticks a key)
constexpr bool EXP_FASTH = NAMED("EXP_FASTH") != 0;
// mesh combine distributed over the combiners: once the leader's landing is complete (every chip's rows of this chip's
// heads) it signals the combiners (s_comb + 1); each copies the landing (one NoC read), combines and writes its own d
// tiles (k % G == g). The leader no longer combines all 8 tiles and writes all 32 output rows alone. Landing mode: the
// relay gets one increment per combiner (min(G, 8) per user) instead of one per user.
constexpr bool EXP_MCOMB = NAMED("EXP_MCOMB") != 0;
// pass 1 (keys + round-1 histogram) split between BRISC (key columns 0..15 of every group) and NCRISC (16..31):
// NCRISC reads the score tiles without popping them (BRISC pops a tile once NCRISC's s_nsp count passed it), between
// its key-tile pushes; its histogram goes through X_SEND, its keys into the L1 key array (copied into BRISC's local
// keys when they live there)
constexpr bool EXP_NSPLIT = NAMED("EXP_NSPLIT") != 0;
// diagnosis (debug runs, t < 512): core g = 0 also dumps its partial tiles O~_0, l~ and its combiner output o_0 into
// the debug page, words [528, 2064) (bf16 tiles); the leader also its mesh-combine inputs into words [272, 520): fm
// row 0 (M_c, M, l_c: 8 columns each), U rows 0..3 x cols 0..15 of both cb_m pages (fp32), stack tile 0 face 0 rows
// 0..7 (bf16), out tile 0 face 0 rows 0..3 (bf16)
constexpr bool EXP_DBGO = NAMED("EXP_DBGO") != 0;
constexpr bool EXP_KLNX3 = NAMED("EXP_KLNX3") != 0;  // klnx with 3 bf16 parts (opt-in)
constexpr bool EXP_KX = NAMED("EXP_KX") != 0;
// qlnx (opt-in, landing mode): the q-LayerNorm path in fp32. The h^2 views as exact bf16 hi / lo pairs (not bf16
// rounded), the h-statistics partials split hi / lo before each row-sum matmul (srcA / srcB keep tf32 bits only),
// rstd and mu rstd through cb_corr as hi rows 0..15 / lo rows 16..31, and c1 / c2 as bf16 hi / lo (const rows
// 16..31). Each source alone flipped 1-9 of the 512 e4m3 qI values per row (host emulation, mqa_diag SC8 rows)
constexpr bool EXP_QLNX = NAMED("EXP_QLNX") != 0;  // kring: spill only the keys past the ring (opt-in)
// mesh-output rounding to 1+6 bits via bf16 with ties to even (mqa_sfpu::round_r7_even); off: ties away straight from
// fp32 (biased at t < 32). Default since mqa_r7e at 6be4517dda7 (NEMO_MQA_EXP=nor7even: the old rounding)
constexpr bool EXP_R7EVEN = NAMED("EXP_R7EVEN") != 0;
// fp8 indexer (cache.IDX_FP8, the checkpoint config's act_quant): the indexer cache holds bf16 tiles of fp8-qdq'd keys
// (IDXB = 2048 B per tile; else bfp8_b, 1088), qI and the new key are quantized per head / token (mqa_fp8.h, e4m3 with
// a pow2 scale per 128 values): landing mode on the leader's BRISC (qI from the fp32 q-LayerNorm tile TRISC leaves in
// cb_s, the new key from cb_cout page 0), DRAM mode on each core's NCRISC (the staged bf16 rows). Key tiles go in KH
// sub-pushes of KT tiles (bf16: 2 x 16, the kidx CB holding 32 pages)
constexpr bool FP8IDX = NAMED("FP8IDX") != 0;
// qfast (opt-in): the in-stage qdq with one pass of 32-bit loads (4 in flight) into local memory and word stores
// (the two-pass 16-bit / volatile form cost ~27K ticks on the leader's BRISC at b1, mqa_fp8t)
constexpr bool EXP_QFAST = NAMED("EXP_QFAST") != 0;
constexpr uint32_t IDXB = NAMED("IDXB");
constexpr uint32_t KH = FP8IDX ? 2 : 1;
constexpr uint32_t KT = 32 / KH;
constexpr uint32_t KG = 8 / KH;  // key groups per sub-push
// kring (opt-in): L1 independent of max_ctx. Keys: an L1 ring of KL1 16-bit keys (dm o_keys); a user with more owned
// keys (nkeys > KL1) writes each score tile's 1024 keys (2 KB) to its DRAM page (A_DBGK: [user, core] pages of KEYCAP
// keys, the debug layout) and the round-2 histogram and the compaction stream them back in halves of the ring. Page
// table: only this core's groups j = g + i G (every access is to an own group): entry i at dm(o_pt) + 4 i. KDUMP: the
// debug key dump (debug runs)
constexpr bool KRING = NAMED("KRING") != 0;
constexpr uint32_t KL1 = NAMED("KL1");
constexpr bool KDUMP = NAMED("KDUMP") != 0;
// scan4: the key scans (rounds 2 / 3, compaction) load 4 words before using them (the histogram stores may alias the
// key array for the compiler, so it issued each L1 load after the previous key's store: one load latency per word)
constexpr bool EXP_SCAN4 = NAMED("EXP_SCAN4") != 0;
// klnx: the new key's LayerNorm statistics from fp32 sums (the row-sum matmuls truncated X, X (.) X and the row sums
// to tf32 in the source registers: mu / var off by ~1e-3 relative, moving keys across e4m3 midpoints: the fp8 append
// check's 1-ulp misses). Each operand is split hi / lo into rows the matmul also sums (rows 0..3 -> 4..7, 0..7 -> 8..15)
constexpr bool EXP_KLNX = NAMED("EXP_KLNX") != 0;
constexpr uint32_t KR = (KRING && KEYCAP > KL1) ? KL1 : KEYCAP;  // keys held in L1
// kring with a KV pool of <= 65536 blocks: the core's page-table entries as 16-bit block ids (8 KB less at 1M, G=2)
constexpr bool PT16 = KRING && NAMED("PT16") != 0;
// sel24 (opt-in): selection at 24 key bits instead of 16 (the 16-bit select was out of the |gain - 1| < 1e-3 bound vs
// the fp8-indexer golden: mqa_fp8a, CPU emulations emu_sel24 / emu_split): 32-bit keys (okey, 0 = not a key), a 3rd
// radix round on bits 15..8 inside the 16-bit threshold bucket (inbox / merged / chip-histogram slots and global
// semaphores alternate with round 1's), tie quotas and the compaction at 24 bits. The scores: head weights as a hi + lo
// bf16 pair (I_WT + I_WLO) and the ReLU operand split hi (13 low bits cleared: exact in the tf32 source register) +
// lo, w_hi r_hi + w_hi r_lo + w_lo r_hi. Not built with spec or nsplit (decode.py raises)
constexpr bool EXP_SEL24 = NAMED("EXP_SEL24") != 0;
static_assert(!(EXP_SEL24 && (EXP_SPEC || EXP_NSPLIT)), "sel24 is not built with spec / nsplit");
static_assert(!EXP_QLNX || (IN_LAND && RR <= 8 && 2 * NW <= 32 && (T3 + G - 1) / G <= 16),
              "qlnx: landing mode, users in rows 0..7, hi / lo rows of the leader's stats, 2 squares pages per view");
template <bool B> struct KeyT { using t = uint16_t; };
template <> struct KeyT<true> { using t = uint32_t; };
using key_t = typename KeyT<EXP_SEL24>::t;
using pt_t = typename KeyT<!PT16>::t;  // page-table entry
constexpr uint32_t KBY = sizeof(key_t);  // bytes per key
constexpr uint32_t KPW = 4 / KBY;        // keys per 32-bit word
constexpr uint32_t NRND = EXP_SEL24 ? 3 : 2;  // radix rounds
constexpr uint32_t N_INX = N_IN + (EXP_SEL24 ? 1 : 0);  // cb_in tiles (sel24: + I_WLO)
constexpr uint32_t WSELP = EXP_SEL24 ? 8 : 4;           // cb_wsel pages (sel24: hi 0..3, lo 4..7)
// bf16 of v (nearest, ties to even) and bf16(v - bf16(v)) (finite normal v; 0 below the fp32 normal range)
FORCE_INLINE uint16_t bf16_rne(uint32_t v) { return (uint16_t)((v + 0x7FFFu + ((v >> 16) & 1u)) >> 16); }
FORCE_INLINE uint16_t bf16_lo(uint32_t v) {
    const uint32_t ev = (v >> 23) & 0xFF;
    if (ev == 0 || ev == 0xFF) return 0;
    const uint32_t h = (uint32_t)bf16_rne(v) << 16;
    const uint32_t eh = (h >> 23) & 0xFF;
    int32_t mh = (int32_t)((h & 0x7FFFFF) | 0x800000);
    if (eh == ev + 1) {
        mh <<= 1;  // the rounding carried into the exponent: hi in v's units
    } else if (eh != ev) {
        return 0;
    }
    const int32_t d = (int32_t)((v & 0x7FFFFF) | 0x800000) - mh;  // |d| <= 2^15, units 2^(ev - 150)
    if (d == 0) return 0;
    const uint32_t sg = (v & 0x80000000u) ^ (d < 0 ? 0x80000000u : 0u);
    const uint32_t a = (uint32_t)(d < 0 ? -d : d);
    const uint32_t p = 31 - __builtin_clz(a);
    const int32_t e = (int32_t)ev - 23 + (int32_t)p;  // biased exponent of a 2^(ev - 150)
    if (e <= 0) return 0;
    return bf16_rne(sg | ((uint32_t)e << 23) | ((a << (23 - p)) & 0x7FFFFF));
}
// (per user at run time: only from NSP_MIN owned key groups on; below it the split cost more than it saved: b16 G=2
// 4K (16 groups per core) +7.8 us, 32K (128 groups) -32 us, mqa_times2)
constexpr uint32_t NSP_MIN = 64;
constexpr uint32_t s_nsp = NAMED("s_nsp");        // NCRISC -> BRISC: score tiles done (+1 once its histogram is in L1)
constexpr uint32_t s_entry = NAMED("s_entry");    // CCL core: leaders entered the program (NB; entry handshake)

// common runtime args (per chip)
enum : uint32_t {
    A_IDX = 0, A_KV, A_PT, A_PTB, A_POS, A_Q, A_QI, A_WI, A_KVNEW, A_KINEW, A_OUT, A_CONST, A_DBG, A_DBGK,
    // rank (mesh column), CCL core (x | y << 16), CCL staging L1 addresses: q [NB][2 KB], hist [2][NB][1 KB],
    // partials [NB][ND - 1 other chips][4 rows][LROW]; global semaphores (L1 addresses): q, hist round 1, 2, partials landed
    A_RANK, A_CCLXY, A_CQ, A_CH, A_CP, A_GQ, A_GH0, A_GH1, A_GP,
    // landing mode: act, mqa_idx, mqa_qkv landing addresses (same on every core), relay landing address and core
    A_LACT, A_LIDX, A_LQKV, A_LOUT, A_OUTXY,
    // speculative round 2: per-user 64 B DRAM pages, word 0 = previous round-1 bucket + 1 (0: none)
    A_SPEC, A_NCOMMON
};
// per-core runtime args: u, g, number of group rectangles, the one holding this core, MAXR x (x0 y0 x1 y1 virtual NOC0
// order, core count), then G peers (x | y << 16) in core order
constexpr uint32_t MAXR = 3;
enum : uint32_t { P_U = 0, P_G, P_NR, P_SR, P_R0, P_PEERS = P_R0 + 5 * MAXR };

#if NC_DM
FORCE_INLINE uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
FORCE_INLINE uint32_t parg(uint32_t i) { return get_arg_val<uint32_t>(i); }
FORCE_INLINE volatile tt_l1_ptr uint32_t* L1W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
FORCE_INLINE volatile tt_l1_ptr uint16_t* L1H(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(a); }
FORCE_INLINE uint32_t base_of(uint32_t cb) { return ncf::cb_base(cb); }
FORCE_INLINE uint32_t dm(uint32_t off) { return ncf::cb_base(cb_dm) + off; }
FORCE_INLINE uint64_t peer_addr(uint32_t s, uint32_t addr) {
    const uint32_t xy = parg(P_PEERS + s);
    return get_noc_addr(xy & 0xFFFF, xy >> 16, addr);
}
FORCE_INLINE uint64_t ccl_addr(uint32_t addr) {
    const uint32_t xy = carg(A_CCLXY);
    return get_noc_addr(xy & 0xFFFF, xy >> 16, addr);
}
FORCE_INLINE uint64_t self_addr(uint32_t addr) { return get_noc_addr(my_x[noc_index], my_y[noc_index], addr); }
FORCE_INLINE uint64_t rect_mcast(uint32_t r, uint32_t addr) {
    const uint32_t a = P_R0 + 5 * r;
    return ncf::mcast_addr(parg(a), parg(a + 1), parg(a + 2), parg(a + 3), addr);
}
// cores of rectangle r other than this one
FORCE_INLINE uint32_t rect_others(uint32_t r) { return parg(P_R0 + 5 * r + 4) - (r == parg(P_SR) ? 1 : 0); }
// face-layout byte offset of element (r, c) in a 32x32 tile of `esz`-byte elements
FORCE_INLINE uint32_t tofs(uint32_t r, uint32_t c, uint32_t esz) {
    return ((((r >> 4) << 1) + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15)) * esz;
}
// copy 16 bf16 (32 B) from src to a face row of a bf16 tile, scaled by 2^-shift (exact exponent shift)
FORCE_INLINE void put16(uint32_t dst, uint32_t src, uint32_t shift) {
    volatile tt_l1_ptr uint16_t* d = L1H(dst);
    volatile tt_l1_ptr uint16_t* s = L1H(src);
    for (uint32_t i = 0; i < 16; ++i) {
        uint16_t v = s[i];
        if (shift) {
            const uint32_t e = (v >> 7) & 0xFF;
            v = (e <= shift || e == 0xFF) ? (e == 0xFF ? v : (uint16_t)(v & 0x8000)) : (uint16_t)(v - (shift << 7));
        }
        d[i] = v;
    }
}
FORCE_INLINE void l1copy(uint32_t dst, uint32_t src, uint32_t bytes) { noc_async_read(self_addr(src), dst, bytes); }
// increment a semaphore on every core of the group, this one included
FORCE_INLINE void group_inc(uint32_t sem) {
    for (uint32_t r = 0, nr = parg(P_NR); r < nr; ++r) {
        if (const uint32_t n = rect_others(r)) {
            noc_semaphore_inc_multicast(rect_mcast(r, get_semaphore(sem)), 1, n);
        }
    }
    noc_semaphore_inc(self_addr(get_semaphore(sem)), 1);
    noc_async_atomic_barrier();
}
// write `bytes` at `src` to the same address on every core of the group (this one included), then signal `sem`
FORCE_INLINE void group_put(uint32_t src, uint32_t dst, uint32_t bytes, uint32_t sem) {
    for (uint32_t r = 0, nr = parg(P_NR); r < nr; ++r) {
        const uint32_t n = parg(P_R0 + 5 * r + 4);
        if (r == parg(P_SR)) {
            if (n > 1) {
                noc_async_write_multicast_loopback_src(src, rect_mcast(r, dst), bytes, n);
            } else if (src != dst) {
                noc_async_write(src, self_addr(dst), bytes);
            }
        } else {
            noc_async_write_multicast(src, rect_mcast(r, dst), bytes, n);
        }
    }
    noc_async_write_barrier();
    group_inc(sem);
}
FORCE_INLINE void cbarrier() { asm volatile("" ::: "memory"); }
// page-table slot of local key group j (always an own group: j = g + i G)
FORCE_INLINE uint32_t pti(uint32_t j) { return KRING ? j / G : j; }
// fp8 qdq in place of one group of 128 bf16 values held in 8 runs of 16 (run i at run(i))
template <typename F>
FORCE_INLINE void qdq_bf16_group(F run) {
    if constexpr (EXP_QFAST) {
        // one pass of 32-bit loads (2 bf16 each, 4 in flight) into registers / local memory, word stores back (the L1
        // loads cost 12-20 ticks each: the 16-bit two-pass form was ~2x slower)
        static uint32_t v[64];  // local data memory
        uint32_t amax = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(run(i));
            for (uint32_t w = 0; w < 8; w += 4) {
                const uint32_t a0 = p[w], a1 = p[w + 1], a2 = p[w + 2], a3 = p[w + 3];
                v[i * 8 + w] = a0;
                v[i * 8 + w + 1] = a1;
                v[i * 8 + w + 2] = a2;
                v[i * 8 + w + 3] = a3;
            }
        }
        for (uint32_t n = 0; n < 64; ++n) {
            const uint32_t lo = (v[n] & 0x7FFFu) << 16, hi = v[n] & 0x7FFF0000u;
            amax = lo > amax ? lo : amax;
            amax = hi > amax ? hi : amax;
        }
        const int32_t se = mqa_fp8::scale_exp(amax);
        for (uint32_t i = 0; i < 8; ++i) {
            uint32_t* p = reinterpret_cast<uint32_t*>(run(i));
            for (uint32_t w = 0; w < 8; ++w) {
                const uint32_t x = v[i * 8 + w];
                p[w] = (mqa_fp8::qdq(x << 16, se) >> 16) | (mqa_fp8::qdq(x & 0xFFFF0000u, se) & 0xFFFF0000u);
            }
        }
        asm volatile("fence" ::: "memory");
        return;
    }
    uint32_t amax = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        volatile tt_l1_ptr uint16_t* p = L1H(run(i));
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t a = (uint32_t)(p[c] & 0x7FFFu) << 16;
            amax = a > amax ? a : amax;
        }
    }
    const int32_t se = mqa_fp8::scale_exp(amax);
    for (uint32_t i = 0; i < 8; ++i) {
        volatile tt_l1_ptr uint16_t* p = L1H(run(i));
        for (uint32_t c = 0; c < 16; ++c) {
            p[c] = (uint16_t)(mqa_fp8::qdq((uint32_t)p[c] << 16, se) >> 16);
        }
    }
}
// key n = 32 i + c: owned group i (local group j = g + i G), position c of the group; 0 = not a key
FORCE_INLINE uint32_t key_code(uint32_t n, uint32_t g) { return (g + (n >> 5) * G) * 32 + (n & 31); }
FORCE_INLINE uint32_t okey(uint32_t v) { return (v & 0x80000000u) ? ~v : (v | 0x80000000u); }
FORCE_INLINE uint32_t okey_inv(uint32_t k) { return (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k; }
constexpr uint32_t NEG_INF = 0xFF800000u;
#endif

#if defined(COMPILE_FOR_NCRISC)
static uint32_t nhist_local[EXP_NSPLIT ? NBINS : 1];  // NCRISC's pass-1 histogram (its local data memory)
static uint32_t nhist2_local[(EXP_NSPLIT && EXP_SPEC) ? NBINS : 1];
#endif

#if defined(COMPILE_FOR_BRISC)
static uint32_t hist_local[NBINS];  // BRISC local data memory
static uint32_t hist2_local[EXP_SPEC ? NBINS : 1];  // speculative low-byte histogram of the predicted bucket
// the keys too while they fit (KEYCAP <= 1024: 32K context at G = 8, 128K at G = 32): the round-2 histogram and the
// compaction rescan them (L1 loads cost 12-20 ticks each, local ones ~2)
constexpr uint32_t KEYS_LOCAL = 1024;
static uint16_t keys_local[KEYS_LOCAL];
#endif
#if defined(COMPILE_FOR_TRISC)
// matmul at HiFi2 (the kernel runs HiFi4): exact when in0 (srcB) has <= 7 significant bits, e.g. a 0/1 placement
// matrix, and in1 (srcA) <= 10 (bf16). Always paired with its own init (the MOP carries the fidelity).
// Out-of-line wrappers of the LLK calls used at many sites: each inlined call site costs its full unpack / math /
// pack sequence in every TRISC binary, and the role's five binaries must fit the kernel config buffer (~69 KB with
// its args). A call costs a few cycles; the calls are per tile or per phase.
#define NL_FN [[gnu::noinline, gnu::noclone]] static void  // noclone: no constant-propagated copies
NL_FN NL_cb_wait_front(uint32_t cb, uint32_t n) { cb_wait_front(cb, n); }
NL_FN NL_cb_pop_front(uint32_t cb, uint32_t n) { cb_pop_front(cb, n); }
NL_FN NL_cb_reserve_back(uint32_t cb, uint32_t n) { cb_reserve_back(cb, n); }
NL_FN NL_cb_push_back(uint32_t cb, uint32_t n) { cb_push_back(cb, n); }
NL_FN NL_tile_regs_acquire() { tile_regs_acquire(); }
NL_FN NL_tile_regs_commit() { tile_regs_commit(); }
NL_FN NL_tile_regs_wait() { tile_regs_wait(); }
NL_FN NL_tile_regs_release() { tile_regs_release(); }
NL_FN NL_reconfig_data_format(uint32_t a, uint32_t b) { reconfig_data_format(a, b); }
NL_FN NL_reconfig_data_format_srca(uint32_t a) { reconfig_data_format_srca(a); }
NL_FN NL_pack_reconfig_data_format(uint32_t a) { pack_reconfig_data_format(a); }
NL_FN NL_matmul_init(uint32_t a, uint32_t b, uint32_t t = 0) { matmul_init(a, b, t); }
NL_FN NL_matmul_tiles(uint32_t a, uint32_t b, uint32_t i, uint32_t j, uint32_t d) { matmul_tiles(a, b, i, j, d); }
NL_FN NL_copy_init(uint32_t a) { copy_init(a); }
NL_FN NL_copy_tile(uint32_t a, uint32_t i, uint32_t d) { copy_tile(a, i, d); }
NL_FN NL_mul_binary_tile_init() { mul_binary_tile_init(); }
NL_FN NL_mul_binary_tile(uint32_t a, uint32_t b, uint32_t c) { mul_binary_tile(a, b, c); }
NL_FN NL_sub_binary_tile_init() { sub_binary_tile_init(); }
NL_FN NL_sub_binary_tile(uint32_t a, uint32_t b, uint32_t c) { sub_binary_tile(a, b, c); }
NL_FN NL_add_binary_tile_init() { add_binary_tile_init(); }
NL_FN NL_add_binary_tile(uint32_t a, uint32_t b, uint32_t c) { add_binary_tile(a, b, c); }
NL_FN NL_binop_with_scalar_tile_init() { binop_with_scalar_tile_init(); }
NL_FN NL_mul_unary_tile(uint32_t d, uint32_t v) { mul_unary_tile(d, v); }
NL_FN NL_add_unary_tile(uint32_t d, uint32_t v) { add_unary_tile(d, v); }
NL_FN NL_exp_tile_init() { exp_tile_init(); }
NL_FN NL_exp_tile(uint32_t d) { exp_tile(d); }
NL_FN NL_pack_tile(uint32_t d, uint32_t cb, uint32_t i) { pack_tile(d, cb, i); }
NL_FN NL_round_bf16(uint32_t d) {
    MATH((mqa_sfpu::round_bf16_init()));
    MATH((mqa_sfpu::round_bf16_tile(d)));
}
NL_FN NL_round_bf16_rows16(uint32_t d) {
    MATH((mqa_sfpu::round_bf16_init()));
    MATH((mqa_sfpu::round_bf16_rows16(d)));
}
NL_FN NL_split_bf16(uint32_t d) {
    MATH((mqa_sfpu::round_bf16_init()));
    MATH((mqa_sfpu::split_bf16_tile(d)));
}
NL_FN NL_split_half(uint32_t d) {
    MATH((mqa_sfpu::round_bf16_init()));
    MATH((mqa_sfpu::split_half_tile(d)));
}
NL_FN NL_fold_half(uint32_t d) {
    MATH((mqa_sfpu::round_bf16_init()));
    MATH((mqa_sfpu::fold_half_tile(d)));
}
ALWI void matmul_init_hf2(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    MATH((llk_math_matmul_init<MathFidelity::HiFi2, MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
ALWI void matmul_tiles_hf2(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t idst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<MathFidelity::HiFi2, MM_THROTTLE>(idst)));
}
#endif

void kernel_main() {
    ncf::Tracer tr;
    tr.init(NAMED("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    // =============================================================== NCRISC: reads
    const uint32_t u = parg(P_U), g = parg(P_G);
    const uint32_t rank = carg(A_RANK);
    tr.mark(1);
    // ---- constants, built by every core in its own L1 (no group traffic: 26 cores multicasting their DRAM shares
    //      to the group took ~50K ticks, the leader reading all 28 tiles and multicasting them ~9K): the zero and ones
    //      tiles from DRAM, the layer's LayerNorm tiles on the leader only (landing mode), the 0/1 patterns
    //      (decode.py const_tiles) as zero-tile copies plus single 1.0 stores; position and page table with them
    cb_reserve_back(cb_const, N_CONST);
    const uint32_t cbase = get_write_ptr(cb_const);
    const uint32_t stage = dm(o_stage);
    {
        const InterleavedAddrGen<true> pg{.bank_base_address = carg(A_POS), .page_size = 128};
        noc_async_read(pg.get_noc_addr(0), stage, 128);
        if constexpr (EXP_SPEC) {
            const InterleavedAddrGen<true> sg{.bank_base_address = carg(A_SPEC), .page_size = 64};
            noc_async_read(sg.get_noc_addr(u), stage + 128, 64);
        }
        const uint32_t ptb = carg(A_PTB);
        const InterleavedAddrGen<true> ptg{.bank_base_address = carg(A_PT), .page_size = ptb};
        if constexpr (!KRING) {
            noc_async_read(ptg.get_noc_addr(u), dm(o_pt), ptb);
        }
        const InterleavedAddrGen<true> cg{.bank_base_address = carg(A_CONST), .page_size = 2048};
        noc_async_read(cg.get_noc_addr(K_ZERO), cbase + K_ZERO * 2048, 2048);
        noc_async_read(cg.get_noc_addr(K_ONES), cbase + K_ONES * 2048, 2048);
        if (IN_LAND && g == 0) {
            for (const uint32_t i : {K_C1, K_C2}) {
                noc_async_read(cg.get_noc_addr(i), cbase + i * 2048, 2048);
            }
        }
        if (IN_LAND && (g == 0 || EXP_KSPLIT)) {
            for (const uint32_t i : {K_KG, K_KB}) {
                noc_async_read(cg.get_noc_addr(i), cbase + i * 2048, 2048);
            }
        }
        noc_async_read_barrier();
        const uint32_t zt = cbase + K_ZERO * 2048;
        for (uint32_t i = 0; i < N_CONST; ++i) {
            const bool loaded = i == K_ZERO || i == K_ONES || (IN_LAND && g == 0 && (i == K_C1 || i == K_C2)) ||
                                (IN_LAND && (g == 0 || EXP_KSPLIT) && (i == K_KG || i == K_KB));
            if (!loaded && !(i == K_SELR && RR == 1)) {
                l1copy(cbase + i * 2048, zt, 2048);
            }
        }
        if (RR == 1) {
            l1copy(cbase + K_SELR * 2048, cbase + K_ONES * 2048, 2048);
        }
        noc_async_read_barrier();
        if constexpr (KRING) {
            // this core's page-table entries (j = g + i G) up to the user's block (pos in stage): the row read in halves
            // of the key ring (free until pass 1), the next half in flight while this one is picked
            constexpr uint32_t PCH = KR * KBY / 8;  // entries per half ring
            static_assert(PCH % G == 0, "page-table chunk: a multiple of G entries");
            const uint32_t ring = dm(o_keys);
            volatile tt_l1_ptr pt_t* ptl = reinterpret_cast<volatile tt_l1_ptr pt_t*>(dm(o_pt));
            invalidate_l1_cache();
            const int32_t tp = static_cast<int32_t>(L1W(stage)[u]);
            const uint32_t need = tp >= 0 ? (static_cast<uint32_t>(tp) / BLK + G) / G * G : G;
            const uint32_t nent = (ptb / 4) < need ? (ptb / 4) : need;
            const uint32_t nch = (nent + PCH - 1) / PCH;
            auto issue = [&](uint32_t c) {
                const uint32_t ne = (nent - c * PCH) < PCH ? (nent - c * PCH) : PCH;
                noc_async_read(ptg.get_noc_addr(u, c * PCH * 4), ring + (c & 1) * PCH * 4, ne * 4);
            };
            issue(0);
            for (uint32_t c = 0; c < nch; ++c) {
                noc_async_read_barrier();
                if (c + 1 < nch) issue(c + 1);
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* src = L1W(ring + (c & 1) * PCH * 4);
                const uint32_t ne = (nent - c * PCH) < PCH ? (nent - c * PCH) : PCH;
                for (uint32_t e = g; e < ne; e += G) {  // c * PCH is a multiple of G
                    ptl[(c * PCH + e) / G] = (pt_t)src[e];
                }
            }
            noc_async_read_barrier();
        }
        constexpr uint16_t ONE = 0x3F80;  // bf16 1.0
        auto set1 = [&](uint32_t tile, uint32_t r, uint32_t c) { L1H(cbase + tile * 2048 + tofs(r, c, 2))[0] = ONE; };
        for (uint32_t m = 0; m < 8; ++m) {
            for (uint32_t h = 0; h < 4; ++h) {
                set1(K_P0 + m, 4 * m + h, h);
                set1(K_PALL, 4 * m + h, h);
                for (uint32_t r = 0; r < 4; ++r) {
                    set1(K_C0 + r, 8 * r + m, 4 * m + h);
                }
            }
        }
        for (uint32_t rr = 0; rr < 32; ++rr) {
            set1(K_SEL4, rr % 4, rr);
            set1(K_SEL16, rr % 16, rr);
        }
        for (uint32_t k = 0; k < 4; ++k) {
            for (uint32_t h = 0; h < 4; ++h) {
                set1(K_PT0 + k, h, 4 * k + h);
            }
        }
        if (RR > 1) {
            for (uint32_t i = 0; i < 32; ++i) {
                for (uint32_t rr = i % RR; rr < 32; rr += RR) {
                    set1(K_SELR, i, rr);
                }
            }
        }
        cbarrier();
    }
    volatile tt_l1_ptr pt_t* pt = reinterpret_cast<volatile tt_l1_ptr pt_t*>(dm(o_pt));
    // pos < 0: inactive row: no keys anywhere (every core empty: the output row is 0), no append, no page-table use
    const uint32_t traw = L1W(stage)[u];
    const bool active = static_cast<int32_t>(traw) >= 0;
    const uint32_t t = active ? traw : 0;
    const uint32_t jb = t / BLK, ob = t % BLK;
    const uint32_t has_last = (ob >= 32 * rank) ? 1 : 0;      // this chip holds positions of block jb
    const uint32_t nloc = active ? jb + has_last : 0;          // local key groups with positions <= t
    const uint32_t jlast = nloc ? nloc - 1 : 0;
    const uint32_t lim = has_last ? ((ob - 32 * rank + 1) < 32 ? (ob - 32 * rank + 1) : 32) : 32;  // valid in jlast
    const uint32_t dense = (t + 1 <= TOPK) ? 1 : 0;
    const uint32_t owner = (active && ob / 32 == rank && jb % G == g) ? 1 : 0;  // holds position t
    const uint32_t ngroups = (nloc > g) ? (nloc - 1 - g) / G + 1 : 0;
    const uint32_t npush = dense ? 0 : (ngroups + 7) / 8;  // pushes of 8 key groups
    const uint32_t g_own = jb % G;                             // owner core of position t (on the chip holding it)
    const uint32_t kc = !IN_LAND ? 0
                        : EXP_KSPLIT ? ((active && ob / 32 == rank && g == ((g_own != 0 || G == 1) ? g_own : 1)) ? 1 : 0)
                                     : (g == 0 ? 1 : 0);   // this core normalizes the new indexer key
    {
        cb_reserve_back(cb_meta, 1);
        volatile tt_l1_ptr uint32_t* mt = L1W(get_write_ptr(cb_meta));
        volatile tt_l1_ptr uint32_t* mb = L1W(dm(o_xchg) + 4 * X_META);
        const uint32_t spec = EXP_SPEC ? L1W(stage + 128)[0] : 0;
        const uint32_t vals[9] = {ngroups, dense, owner, t, jlast, npush, lim, kc, spec};
        for (uint32_t i = 0; i < 9; ++i) {
            mt[i] = vals[i];
            mb[i] = vals[i];
        }
        cb_push_back(cb_meta, 1);
        *L1W(get_semaphore(s_meta)) = 1;  // BRISC may read the meta copy
    }
    tr.mark(0x11);
    cb_push_back(cb_const, N_CONST);
    tr.mark(0x10);
    const uint32_t zero_tile = cbase + K_ZERO * 2048;
    if constexpr (IN_LAND) {
        const uint32_t rt = u / RR, r = u % RR;
        // ---- h statistics for the q-LayerNorm: core g takes the 32x32 views g, g + G, .. of its user's act row tile
        //      (user r owns the face rows = r mod RR of every view); TRISC sums them, BRISC sends the partials
        const uint32_t nst = (g < T3) ? (T3 - 1 - g) / G + 1 : 0;
        if (nst) {
            noc_semaphore_wait_min(L1W(get_semaphore(s_lact)), c_lact);
            cb_reserve_back(cb_kvrm, 32);  // the whole CB, so the attention's chunks start at its base again
            const uint32_t kb = get_write_ptr(cb_kvrm);
            const uint32_t src = carg(A_LACT) + rt * T3 * 2048;
            for (uint32_t i = 0; i < nst; ++i) {
                l1copy(kb + i * 2048, src + (g + i * G) * 2048, 2048);
            }
            noc_async_read_barrier();
            cb_push_back(cb_kvrm, 32);
        }
        tr.mark(0x12);
        noc_semaphore_wait_min(L1W(get_semaphore(s_lidx)), c_lidx);
        const uint32_t lidx = carg(A_LIDX) + rt * LIDX_RT + r * 64;  // + n RR 128: face 0 of tile n, + RR 64: face 1
        // ---- leader: qi_raw (tiles 0..15: head h, d chunk k = tile 4h + k) as rows 4k + h of one fp32 tile, ki_raw
        //      (tiles 16..19) as rows 0..3 of a 2nd; TRISC normalizes them and the leader multicasts the result
        if (g == 0 || kc) {
            cb_reserve_back(cb_x, 2);
            const uint32_t xt = get_write_ptr(cb_x);
            for (uint32_t i = 0; i < 4; ++i) {
                l1copy(xt + i * 2048, zero_tile, 2048);
            }
            noc_async_read_barrier();
            for (uint32_t n = (g == 0 ? 0 : 16); n < (kc ? 20 : 16); ++n) {
                const uint32_t dst = (n < 16) ? xt + tofs(4 * (n & 3) + (n >> 2), 0, 4) : xt + 4096 + tofs(n - 16, 0, 4);
                l1copy(dst, lidx + n * RR * 128, 64);
                l1copy(dst + 1024, lidx + n * RR * 128 + RR * 64, 64);  // face 1 = face 0 + 256 fp32
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, 2);
        }
        tr.mark(2);
        // ---- input tiles: tiles I_QT .. I_KLN come from the leader; zero the others, then place w and the new key
        cb_reserve_back(cb_in, N_INX);
        const uint32_t ib = get_write_ptr(cb_in);
        for (uint32_t i = N_LN; i < N_INX; ++i) {
            l1copy(ib + i * 2048, zero_tile, 2048);
        }
        noc_async_read_barrier();
        {  // w: fp32 cols 0..3 of row r of tile 20 -> bf16 (nearest)
            volatile tt_l1_ptr uint32_t* wsrc = L1W(lidx + 20 * RR * 128);
            for (uint32_t h = 0; h < 4; ++h) {
                const uint32_t v = wsrc[h];
                L1H(ib + I_WT * 2048 + tofs(0, h, 2))[0] = bf16_rne(v);
                if constexpr (EXP_SEL24) {
                    L1H(ib + I_WLO * 2048 + tofs(0, h, 2))[0] = bf16_lo(v);
                }
            }
        }
        if (EXP_KSPLIT && kc) {  // the new key (rows 0..3 of faces 0, 1) -> the owner's I_KLN tile
            cb_wait_front(cb_cout, COUT_PAGES);  // tile 0 (whole-CB step: the combiner phases start at its base)
            const uint32_t kb = get_read_ptr(cb_cout);
            const uint32_t dst = ib + I_KLN * 2048;
            noc_async_write(kb, peer_addr(g_own, dst), 128);
            noc_async_write(kb + 512, peer_addr(g_own, dst + 512), 128);
            noc_async_write_barrier();
            noc_semaphore_inc(peer_addr(g_own, get_semaphore(s_kln)), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_cout, COUT_PAGES);
        }
        noc_semaphore_wait_min(L1W(get_semaphore(s_qln)), 1);  // the leader's normalized tiles landed
        tr.mark(0x13);
        const uint32_t r_new = t & 31;
        if (owner) {
            if constexpr (EXP_KSPLIT) {
                noc_semaphore_wait_min(L1W(get_semaphore(s_kln)), 1);
            }
            for (uint32_t k = 0; k < 4; ++k) {  // key [32k + c] = I_KLN row k -> I_KNEW tile k, row t % 32
                l1copy(ib + (I_KNEW + k) * 2048 + tofs(r_new, 0, 2), ib + I_KLN * 2048 + tofs(k, 0, 2), 32);
                l1copy(ib + (I_KNEW + k) * 2048 + tofs(r_new, 16, 2), ib + I_KLN * 2048 + tofs(k, 16, 2), 32);
            }
            noc_async_read_barrier();
            for (uint32_t rr = 0; rr < r_new; ++rr) {
                for (uint32_t c = 0; c < 32; c += 16) {
                    volatile tt_l1_ptr uint32_t* d = L1W(ib + I_KEEP * 2048 + tofs(rr, c, 2));
                    for (uint32_t i = 0; i < 8; ++i) {
                        d[i] = 0x3F803F80u;
                    }
                }
            }
        }
    } else {
        // ---- leader: this chip's 4 q heads to its landing slot and (ND > 1) to the CCL core for the other chips
        if (g == 0) {
            const InterleavedAddrGen<true> qg{.bank_base_address = carg(A_Q), .page_size = 2048};
            const uint32_t mine = dm(o_lq) + rank * 2048;
            noc_async_read(qg.get_noc_addr(u), mine, 2048);
            noc_async_read_barrier();
            if (ND > 1) {
                noc_async_write(mine, ccl_addr(carg(A_CQ) + u * 2048), 2048);
                noc_async_write_barrier();
                noc_semaphore_inc(ccl_addr(get_semaphore(s_cq)), 1);
                noc_async_atomic_barrier();
            }
        }
        tr.mark(2);

        // ---- input tiles (bf16): zero them, then place the rows
        cb_reserve_back(cb_in, N_INX);
        const uint32_t ib = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < N_INX; ++i) {
            l1copy(ib + i * 2048, zero_tile, 2048);
        }
        {  // stage: qI [4 x 128] (1 KB) | w (64 B) | kI_t (256 B); the barrier also covers the zero copies
            const InterleavedAddrGen<true> qig{.bank_base_address = carg(A_QI), .page_size = 1024};
            const InterleavedAddrGen<true> wg{.bank_base_address = carg(A_WI), .page_size = 64};
            const InterleavedAddrGen<true> kg{.bank_base_address = carg(A_KINEW), .page_size = 256};
            noc_async_read(qig.get_noc_addr(u), stage, 1024);
            noc_async_read(wg.get_noc_addr(u), stage + 1024, 64);
            if (owner) {
                noc_async_read(kg.get_noc_addr(u), stage + 1088, 256);
            }
            noc_async_read_barrier();
        }
        if constexpr (FP8IDX) {  // fp8 indexer: qI per head, the new key per token (bf16 rows as staged)
            invalidate_l1_cache();
            for (uint32_t h = 0; h < 4; ++h) {
                qdq_bf16_group([&](uint32_t i) { return stage + (h * 128 + i * 16) * 2; });
            }
            if (owner) {
                qdq_bf16_group([&](uint32_t i) { return stage + 1088 + i * 32; });
            }
        }
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t k = 0; k < 4; ++k) {  // indexer q
                const uint32_t src = stage + (h * 128 + k * 32) * 2;
                put16(ib + (I_QT + k) * 2048 + tofs(h, 0, 2), src, 0);
                put16(ib + (I_QT + k) * 2048 + tofs(h, 16, 2), src + 32, 0);
            }
            L1H(ib + I_WT * 2048 + tofs(0, h, 2))[0] = L1H(stage + 1024)[h];
            if constexpr (EXP_SEL24) {  // the producer's lo half in wi cols 4..7 (0: none)
                L1H(ib + I_WLO * 2048 + tofs(0, h, 2))[0] = L1H(stage + 1024)[4 + h];
            }
        }
        const uint32_t r_new = t & 31;
        if (owner) {
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t src = stage + 1088 + k * 64;
                put16(ib + (I_KNEW + k) * 2048 + tofs(r_new, 0, 2), src, 0);
                put16(ib + (I_KNEW + k) * 2048 + tofs(r_new, 16, 2), src + 32, 0);
            }
            for (uint32_t r = 0; r < r_new; ++r) {
                for (uint32_t c = 0; c < 32; c += 16) {
                    volatile tt_l1_ptr uint32_t* d = L1W(ib + I_KEEP * 2048 + tofs(r, c, 2));
                    for (uint32_t i = 0; i < 8; ++i) {
                        d[i] = 0x3F803F80u;
                    }
                }
            }
        }
    }
    cb_push_back(cb_in, N_INX);
    tr.mark(3);

    // local key group j = block j of the page table: one tile row (4 tiles) of the chip's indexer cache
    const InterleavedAddrGen<true> idxg{.bank_base_address = carg(A_IDX), .page_size = IDXB};
    if (owner) {  // the old tiles of the last key group (patched by TRISC, written back by BRISC)
        cb_reserve_back(cb_kold, 4);
        const uint32_t kb = get_write_ptr(cb_kold);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_read(idxg.get_noc_addr(pt[pti(jb)] * 4 + k), kb + k * IDXB, IDXB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_kold, 4);
    }
    // ---- NSPLIT: NCRISC's half of pass 1 (key columns 16..31 of every owned group), score tiles in arrival order
    const uint32_t nsp_tiles = (EXP_NSPLIT && !dense && ngroups >= NSP_MIN) ? (ngroups + 31) / 32 : 0;
    uint32_t nsp_done = 0;
    const uint32_t nsp_a0 = nsp_tiles ? (uint16_t)reg_read((uintptr_t)get_cb_tiles_acked_ptr(cb_scores)) : 0;
    const uint32_t nsp_base = get_read_ptr(cb_scores);  // never popped here: the front at kernel start
    const uint32_t nsp_page = get_local_cb_interface(cb_scores).fifo_page_size;
    const uint32_t nsp_npages = get_local_cb_interface(cb_scores).fifo_num_pages;
    const uint32_t nsp_b1p = (EXP_SPEC && L1W(dm(o_xchg) + 4 * X_META)[M_SPEC]) ? L1W(dm(o_xchg) + 4 * X_META)[M_SPEC] - 1
                                                                                : 0x1000;
    if constexpr (EXP_NSPLIT) {
        for (uint32_t b = 0; b < NBINS; ++b) {
            nhist_local[b] = 0;
            if constexpr (EXP_SPEC) {
                nhist2_local[b] = 0;
            }
        }
    }
    auto nsp_avail = [&]() {
        return (uint16_t)((uint16_t)reg_read((uintptr_t)get_cb_tiles_received_ptr(cb_scores)) - (uint16_t)nsp_a0) > nsp_done;
    };
    auto nsp_tile = [&]() {
        const uint32_t b = nsp_done;
        invalidate_l1_cache();  // the tile page was read before (CB wrap): drop stale cache lines
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(nsp_base + ((b % nsp_npages) * nsp_page));
        uint16_t* keys = reinterpret_cast<uint16_t*>(dm(o_keys));
        for (uint32_t f = 1; f < 4; f += 2) {
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t i = b * 32 + (f >> 1) * 16 + r;
                if (i >= ngroups) break;
                uint16_t* kr = keys + i * 32 + 16;
                const uint32_t* src = sp + f * 256 + r * 16;
                const uint32_t lm = (g + i * G == jlast) ? lim : 32;
                const uint32_t nv = lm <= 16 ? 0 : (lm - 16 < 16 ? lm - 16 : 16);
                auto put = [&](uint32_t v, uint32_t c) {
                    uint32_t k16 = okey(v) >> 16;
                    k16 += (k16 == 0);
                    nhist_local[k16 >> 8]++;
                    if constexpr (EXP_SPEC) {
                        if ((k16 >> 8) == nsp_b1p) nhist2_local[k16 & 0xFF]++;
                    }
                    kr[c] = (uint16_t)k16;
                };
                uint32_t c = 0;
                for (; c + 4 <= nv; c += 4) {
                    const uint32_t v0 = src[c], v1 = src[c + 1], v2 = src[c + 2], v3 = src[c + 3];
                    put(v0, c);
                    put(v1, c + 1);
                    put(v2, c + 2);
                    put(v3, c + 3);
                }
                for (; c < nv; ++c) {
                    put(src[c], c);
                }
                for (uint32_t c = nv; c < 16; ++c) {
                    kr[c] = 0;
                }
            }
        }
        cbarrier();
        ++nsp_done;
        *L1W(get_semaphore(s_nsp)) = nsp_done;  // BRISC may pop this tile
    };
    // ---- key tiles of the owned groups, 8 groups (32 tiles) per S_r tile in KH sub-pushes, zero tiles past the
    //      last group
    for (uint32_t pi = 0; pi < npush; ++pi) {
        for (uint32_t hh = 0; hh < KH; ++hh) {
            if constexpr (EXP_NSPLIT) {  // never block on the key CB while a score tile waits (TRISC needs both)
                while (!cb_pages_reservable_at_back(cb_kidx, KT)) {
                    if (nsp_done < nsp_tiles && nsp_avail()) nsp_tile();
                }
            }
            cb_reserve_back(cb_kidx, KT);
            const uint32_t kb = get_write_ptr(cb_kidx);
            for (uint32_t mm = 0; mm < KG; ++mm) {
                const uint32_t i = pi * 8 + hh * KG + mm;
                if (i < ngroups) {
                    const uint32_t j = g + i * G;
                    if (owner && j == jb) {
                        noc_semaphore_wait(L1W(get_semaphore(s_patch)), 1);  // BRISC wrote the patched tiles
                    }
                    for (uint32_t k = 0; k < 4; ++k) {
                        noc_async_read(idxg.get_noc_addr(pt[pti(j)] * 4 + k), kb + (mm * 4 + k) * IDXB, IDXB);
                    }
                } else {
                    for (uint32_t k = 0; k < 4; ++k) {  // (bfp8 zeros: all-zero bytes too)
                        l1copy(kb + (mm * 4 + k) * IDXB, zero_tile, IDXB);
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_kidx, KT);
            if constexpr (EXP_NSPLIT) {
                if (nsp_done < nsp_tiles && nsp_avail()) nsp_tile();
            }
        }
    }
    if constexpr (EXP_NSPLIT) {
        if (nsp_tiles) {
            while (nsp_done < nsp_tiles) {
                while (!nsp_avail()) {
                }
                nsp_tile();
            }
            volatile tt_l1_ptr uint32_t* hx = L1W(dm(o_xchg) + 4 * X_SEND);
            for (uint32_t b = 0; b < NBINS; ++b) {
                hx[b] = nhist_local[b];
                if constexpr (EXP_SPEC) {
                    hx[NBINS + b] = nhist2_local[b];
                }
            }
            *L1W(get_semaphore(s_nsp)) = nsp_tiles + 1;  // histogram in L1
        }
    }
    tr.mark(4);

    // ---- leader: this chip's 4 q heads (q landing tiles 0..31) to its landing slot and to the CCL core
    if (IN_LAND && g == 0) {
        noc_semaphore_wait_min(L1W(get_semaphore(s_lqkv)), c_lqkv);
        const uint32_t mine = dm(o_lq) + rank * 2048;
        const uint32_t lq = carg(A_LQKV) + (u / RR) * LQKV_RT + (u % RR) * 32;
        for (uint32_t n = 0; n < 32; ++n) {
            l1copy(mine + n * 64, lq + n * RR * 64, 32);
            l1copy(mine + n * 64 + 32, lq + n * RR * 64 + RR * 32, 32);
        }
        noc_async_read_barrier();
        if (ND > 1) {
            noc_async_write(mine, ccl_addr(carg(A_CQ) + u * 2048), 2048);
            noc_async_write_barrier();
            noc_semaphore_inc(ccl_addr(get_semaphore(s_cq)), 1);
            noc_async_atomic_barrier();
        }
    }
    // ---- q of all 16 heads: leader waits for the other chips' heads, multicasts them to its group
    if (g == 0) {
        if (ND > 1) {
            volatile tt_l1_ptr uint32_t* gs = L1W(carg(A_GQ));
            noc_semaphore_wait_min(gs, ND - 1);
            noc_semaphore_set(gs, 0);
            tr.mark(0x30);
        }
        group_put(dm(o_lq), dm(o_lq), ND * 2048, s_const);
    } else {
        noc_semaphore_wait_min(L1W(get_semaphore(s_const)), 1);
    }
    cb_reserve_back(cb_qrm, N_QA);  // rows 4r+h = head 4r+h (chip r's slot is its 4 rows), rows >= 4 ND zero
    {
        const uint32_t qb = get_write_ptr(cb_qrm);
        l1copy(qb, dm(o_lq), ND * 2048);
        for (uint32_t r = 4 * ND; r < 32; r += 4) {
            l1copy(qb + r * 512, zero_tile, 2048);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_qrm, N_QA);
    tr.mark(5);

    // ---- gather K|V rows of the selected keys (local position codes j*32 + r), 32 rows (32 KB) per chunk
    noc_semaphore_wait(L1W(get_semaphore(s_sel)), 1);
    tr.mark(6);
    const uint32_t nsel = L1W(dm(o_sel))[0];
    volatile tt_l1_ptr uint32_t* sel = L1W(dm(o_sel)) + 16;
    const InterleavedAddrGen<true> kvg{.bank_base_address = carg(A_KV), .page_size = 1024};
    const uint32_t nchunk = (nsel + 31) / 32;
    for (uint32_t c = 0; c < nchunk; ++c) {
        cb_reserve_back(cb_kvrm, 16);
        const uint32_t kb = get_write_ptr(cb_kvrm);
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t n = c * 32 + r;
            if (n < nsel) {
                const uint32_t p = sel[n];
                noc_async_read(kvg.get_noc_addr(pt[pti(p >> 5)] * 32 + (p & 31)), kb + r * 1024, 1024);
            } else {
                l1copy(kb + r * 1024, zero_tile, 1024);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_kvrm, 16);
    }
    tr.mark(7);

#elif defined(COMPILE_FOR_BRISC)
    // =============================================================== BRISC: appends, selection, exchanges, sends
    const uint32_t u = parg(P_U), g = parg(P_G);
    const uint32_t rank = carg(A_RANK);
    const uint32_t xb = dm(o_xchg);
    volatile tt_l1_ptr uint32_t* X = L1W(xb);
    if (ND > 1 && g == 0) {  // entry handshake: this leader's program CBs (cb_dm, cb_land) are live; the CCL core
        noc_semaphore_inc(ccl_addr(get_semaphore(s_entry)), 1);  // announces once all leaders of the chip entered
    }
    noc_semaphore_wait(L1W(get_semaphore(s_meta)), 1);
    tr.mark(0x10);
    const uint32_t ngroups = X[X_META + M_NGROUPS], dense = X[X_META + M_DENSE], owner = X[X_META + M_OWNER];
    const uint32_t t = X[X_META + M_T], jlast = X[X_META + M_JLAST], lim_last = X[X_META + M_LIM];
    // combiner: reserve the stack (senders write into it)
    const uint32_t my_ndt = (g < 8) ? ((8 - g + G - 1) / G) : 0;  // d tiles k with k % G == g
    if (my_ndt) {
        cb_reserve_back(cb_stackrm, my_ndt * (SROWS / 32) * 2);
    }
    uint32_t land = 0;
    if (g == 0) {  // leader: landing of the chips' partials; zero the rows no chip writes
        cb_reserve_back(cb_land, LPAGES);
        land = get_write_ptr(cb_land);
        if (ND > 1 && dense) {  // dense users skip the histogram rounds; keep the CCL phases moving
            noc_semaphore_inc(ccl_addr(get_semaphore(s_ch0)), 1);
            noc_semaphore_inc(ccl_addr(get_semaphore(s_ch1)), 1);
            if constexpr (EXP_SEL24) {
                noc_semaphore_inc(ccl_addr(get_semaphore(s_ch2)), 1);
            }
        }
    }
    if constexpr (IN_LAND) {
        // ---- h statistics: the leader's tiles A (sum h) | B (sum h^2) in cb_M take row g = core g's partial (rows
        //      < NW, written whole by the cores; the leader zeroes the rest), then go to TRISC
        const uint32_t r = u % RR;
        const uint32_t nst = (g < T3) ? (T3 - 1 - g) / G + 1 : 0;
        if (g == 0) {  // rows NW.. of both tiles: NoC copies of the zero tile (L1 stores one word at a time: ~5K ticks)
            cb_reserve_back(cb_M, 2);
            const uint32_t mb = get_write_ptr(cb_M);
            const uint32_t zt = base_of(cb_const) + K_ZERO * 2048;
            for (uint32_t tl = 0; tl < 2; ++tl) {
                for (uint32_t half = 0; half < 2; ++half) {
                    constexpr uint32_t NWR = EXP_QLNX ? 2 * NW : NW;  // rows the cores write (qlnx: hi, lo)
                    const uint32_t r0 = (NWR > 16 * half) ? NWR : 16 * half;
                    if (r0 < 16 * half + 16) {
                        for (uint32_t f = 0; f < 2; ++f) {
                            l1copy(mb + tl * 4096 + (2 * half + f) * 1024 + (r0 - 16 * half) * 64, zt, (16 * half + 16 - r0) * 64);
                        }
                    }
                }
            }
            noc_async_read_barrier();
        }
        if (nst) {  // my partials (row r of TRISC's tiles, replicated over the columns) -> row g of the leader's
            cb_wait_front(cb_mx, 2);
            const uint32_t zb = get_read_ptr(cb_mx);
            for (uint32_t tl = 0; tl < 2; ++tl) {
                const uint32_t src = zb + tl * 4096 + tofs(r, 0, 4);
                const uint32_t dst = base_of(cb_M) + tl * 4096 + tofs(g, 0, 4);
                noc_async_write(src, peer_addr(0, dst), 64);
                noc_async_write(src, peer_addr(0, dst + 1024), 64);
                if constexpr (EXP_QLNX) {  // the lo sums (row 8 + r) -> row NW + g
                    const uint32_t slo = zb + tl * 4096 + tofs(8 + r, 0, 4);
                    const uint32_t dlo = base_of(cb_M) + tl * 4096 + tofs(NW + g, 0, 4);
                    noc_async_write(slo, peer_addr(0, dlo), 64);
                    noc_async_write(slo, peer_addr(0, dlo + 1024), 64);
                }
            }
            noc_async_write_barrier();
            noc_semaphore_inc(peer_addr(0, get_semaphore(s_stat)), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_mx, 2);
            tr.mark(0x11);
        }
        if (g == 0) {
            noc_semaphore_wait_min(L1W(get_semaphore(s_stat)), NW);
            tr.mark(0x12);
            cb_push_back(cb_M, 2);
            cb_reserve_back(cb_M, 3);  // pad to the whole CB: the combiner phases start at its base again
            cb_push_back(cb_M, 3);
            // normalized indexer q (4 tiles) and new key (1 tile) from TRISC -> every core's cb_in
            cb_wait_front(cb_cout, COUT_PAGES);
            tr.mark(0x13);
            if constexpr (FP8IDX) {
                // fp8 indexer: TRISC left the fp32 q-LayerNorm tile (rows 4k + h = head h, d chunk k) in cb_s (its
                // first, whole-CB push: at the base; TRISC writes cb_s again only after cb_in, i.e. after this
                // multicast) and the bf16 new key in cb_cout page 0 (rows k = key [32k + c]). qI_k -> page k row h,
                // per head (the PT_k placement), the key -> page 4 rows 0..3, per token
                invalidate_l1_cache();
                const uint32_t co = get_read_ptr(cb_cout);
                const uint32_t qs = base_of(cb_s);
                for (uint32_t r = 0; r < 4; ++r) {
                    for (uint32_t c = 0; c < 32; c += 16) {
                        volatile tt_l1_ptr uint32_t* d = L1W(co + 4 * 2048 + tofs(r, c, 2));
                        volatile tt_l1_ptr uint32_t* sp = L1W(co + tofs(r, c, 2));
                        for (uint32_t w = 0; w < 8; ++w) {
                            d[w] = sp[w];
                        }
                    }
                }
                qdq_bf16_group([&](uint32_t i) { return co + 4 * 2048 + tofs(i >> 1, (i & 1) * 16, 2); });
                const uint32_t zt = base_of(cb_const) + K_ZERO * 2048;
                for (uint32_t k = 0; k < 4; ++k) {
                    l1copy(co + k * 2048, zt, 2048);
                }
                noc_async_read_barrier();
                if constexpr (EXP_QFAST) {
                    for (uint32_t h = 0; h < 4; ++h) {  // one pass of loads (4 in flight) per head, word stores
                        static uint32_t v[128];  // local data memory
                        uint32_t amax = 0;
                        for (uint32_t k = 0; k < 4; ++k) {
                            for (uint32_t c = 0; c < 32; c += 16) {
                                const uint32_t* sp = reinterpret_cast<const uint32_t*>(qs + tofs(4 * k + h, c, 4));
                                uint32_t* vv = v + k * 32 + c;
                                for (uint32_t w = 0; w < 16; w += 4) {
                                    const uint32_t a0 = sp[w], a1 = sp[w + 1], a2 = sp[w + 2], a3 = sp[w + 3];
                                    vv[w] = a0;
                                    vv[w + 1] = a1;
                                    vv[w + 2] = a2;
                                    vv[w + 3] = a3;
                                }
                            }
                        }
                        for (uint32_t n = 0; n < 128; ++n) {
                            const uint32_t a = v[n] & 0x7FFFFFFFu;
                            amax = a > amax ? a : amax;
                        }
                        const int32_t se = mqa_fp8::scale_exp(amax);
                        for (uint32_t k = 0; k < 4; ++k) {
                            for (uint32_t c = 0; c < 32; c += 16) {
                                uint32_t* d = reinterpret_cast<uint32_t*>(co + k * 2048 + tofs(h, c, 2));
                                const uint32_t* vv = v + k * 32 + c;
                                for (uint32_t w = 0; w < 8; ++w) {
                                    d[w] = (mqa_fp8::qdq(vv[2 * w], se) >> 16) |
                                           (mqa_fp8::qdq(vv[2 * w + 1], se) & 0xFFFF0000u);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t h = 0; h < 4; ++h) {
                        uint32_t amax = 0;
                        for (uint32_t k = 0; k < 4; ++k) {
                            for (uint32_t c = 0; c < 32; c += 16) {
                                volatile tt_l1_ptr uint32_t* sp = L1W(qs + tofs(4 * k + h, c, 4));
                                for (uint32_t w = 0; w < 16; ++w) {
                                    const uint32_t a = sp[w] & 0x7FFFFFFFu;
                                    amax = a > amax ? a : amax;
                                }
                            }
                        }
                        const int32_t se = mqa_fp8::scale_exp(amax);
                        for (uint32_t k = 0; k < 4; ++k) {
                            for (uint32_t c = 0; c < 32; c += 16) {
                                volatile tt_l1_ptr uint32_t* sp = L1W(qs + tofs(4 * k + h, c, 4));
                                volatile tt_l1_ptr uint16_t* d = L1H(co + k * 2048 + tofs(h, c, 2));
                                for (uint32_t w = 0; w < 16; ++w) {
                                    d[w] = (uint16_t)(mqa_fp8::qdq(sp[w], se) >> 16);
                                }
                            }
                        }
                    }
                }
                asm volatile("fence" ::: "memory");  // the stores reach L1 before the multicast reads them
                tr.mark(0x14);
            }
            group_put(get_read_ptr(cb_cout), base_of(cb_in), (EXP_KSPLIT ? 4 : N_LN) * 2048, s_qln);
            cb_pop_front(cb_cout, COUT_PAGES);
        }
    }
    tr.mark(1);

    // ---- owner of position t: appends (K|V row, patched indexer-key tiles). Landing mode: the K|V row lands
    //      with q after the indexer inputs, so it is appended after the selection (before the gather reads it)
    volatile tt_l1_ptr pt_t* pt = reinterpret_cast<volatile tt_l1_ptr pt_t*>(dm(o_pt));
    auto append_kv = [&]() {
        const uint32_t stage = dm(o_stage) + 4096;
        if constexpr (IN_LAND) {  // K | V: tiles 32..47 of the qkv landing, row u % RR
            noc_semaphore_wait_min(L1W(get_semaphore(s_lqkv)), c_lqkv);
            const uint32_t lkv = carg(A_LQKV) + (u / RR) * LQKV_RT + 32 * RR * 64 + (u % RR) * 32;
            for (uint32_t n = 0; n < 16; ++n) {
                l1copy(stage + n * 64, lkv + n * RR * 64, 32);
                l1copy(stage + n * 64 + 32, lkv + n * RR * 64 + RR * 32, 32);
            }
        } else {
            const InterleavedAddrGen<true> ng{.bank_base_address = carg(A_KVNEW), .page_size = 1024};
            noc_async_read(ng.get_noc_addr(u), stage, 1024);
        }
        noc_async_read_barrier();
        const InterleavedAddrGen<true> kvg{.bank_base_address = carg(A_KV), .page_size = 1024};
        noc_async_write(stage, kvg.get_noc_addr(pt[pti(t / BLK)] * 32 + (t & 31)), 1024);
        noc_async_write_barrier();
    };
    if (owner) {
        const uint32_t jb = t / BLK;
        if constexpr (!IN_LAND) {
            append_kv();
        }
        cb_wait_front(cb_patched, 4);
        const InterleavedAddrGen<true> idxg{.bank_base_address = carg(A_IDX), .page_size = IDXB};
        const uint32_t pb = get_read_ptr(cb_patched);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_write(pb + k * IDXB, idxg.get_noc_addr(pt[pti(jb)] * 4 + k), IDXB);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_patched, 4);
        *L1W(get_semaphore(s_patch)) = 1;
    }
    tr.mark(2);

    volatile tt_l1_ptr uint32_t* selbuf = L1W(dm(o_sel));
    volatile tt_l1_ptr uint32_t* sel = selbuf + 16;
    uint32_t nsel = 0;
    bool spec_hit = false;  // EXP_SPEC: round 2 came out of round 1's exchange
    const uint32_t dbg_addr = carg(A_DBG);
    uint32_t dinfo[4] = {0, 0, 0, 0};
    if (dense) {
        for (uint32_t i = 0; i < ngroups; ++i) {
            const uint32_t j = g + i * G;
            const uint32_t lim = (j == jlast) ? lim_last : 32;
            for (uint32_t c = 0; c < lim; ++c) {
                sel[nsel++] = j * 32 + c;
            }
        }
    } else {
        // ---- keys + round-1 histogram as the score tiles arrive (plain loads: data are stable after the waits)
        // the histogram lives in BRISC local memory (single-cycle increments); copied to L1 for the NoC exchange
        uint32_t* H = hist_local;
        uint32_t* H2 = hist2_local;
        const uint32_t spec = X[X_META + M_SPEC];
        const uint32_t b1p = (EXP_SPEC && spec) ? spec - 1 : 0x1000;  // predicted round-1 bucket (0x1000: none)
        for (uint32_t b = 0; b < NBINS; ++b) {
            H[b] = 0;
            if constexpr (EXP_SPEC) {
                H2[b] = 0;
            }
        }
        key_t* keys = (KEYCAP <= KEYS_LOCAL && !EXP_SEL24) ? reinterpret_cast<key_t*>(keys_local)
                                                            : reinterpret_cast<key_t*>(dm(o_keys));
        const uint32_t ntiles = (ngroups + 31) / 32;
        const bool nsp = EXP_NSPLIT && ngroups >= NSP_MIN;  // NCRISC takes key columns 16..31 (same test as NCRISC's)
        const bool spill = KRING && ngroups * 32 > KR;    // kring: this user's keys go through the ring to DRAM
        // EXP_KX (spilled): score tiles 0 .. KXR / 1024 - 1 stay in the ring's first KXR keys; later tiles go through
        // the last 1024 keys (one tile, then DRAM page offset b 1024), and the scans stream only those back
        constexpr uint32_t KXR = KR - 1024;
        constexpr uint32_t KXT = KXR / 1024;
        const InterleavedAddrGen<true> dk{.bank_base_address = carg(A_DBGK), .page_size = KEYCAP * KBY};
        const uint32_t kpage = u * G + g;
        for (uint32_t b = 0; b < ntiles; ++b) {
            if (spill && b >= (EXP_KX ? KXT + 1 : KR / 1024)) {
                noc_async_writes_flushed();  // the ring slot's previous tile left for DRAM
            }
            cb_wait_front(cb_scores, 1);
            cbarrier();
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_scores));
            for (uint32_t f = 0; f < 4; f += (nsp ? 2 : 1)) {  // NSPLIT: NCRISC takes faces 1, 3
                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t i = b * 32 + (f >> 1) * 16 + r;
                    if (i >= ngroups) break;  // rows past the owned groups: no keys
                    key_t* kr = keys +
                                (spill ? (EXP_KX ? (b < KXT ? i * 32 : KXR + ((i * 32) & 1023)) : ((i * 32) & (KR - 1)))
                                       : i * 32) +
                                (f & 1) * 16;
                    const uint32_t* src = sp + f * 256 + r * 16;
                    const uint32_t lim = (g + i * G == jlast) ? lim_last : 32;
                    const uint32_t c0 = (f & 1) * 16;
                    const uint32_t nv = lim <= c0 ? 0 : (lim - c0 < 16 ? lim - c0 : 16);
                    auto put = [&](uint32_t v, uint32_t c) {
                        if constexpr (EXP_SEL24) {
                            uint32_t k = okey(v);
                            k += (k == 0);
                            H[k >> 24]++;
                            kr[c] = k;
                        } else {
                            uint32_t k16 = okey(v) >> 16;
                            k16 += (k16 == 0);
                            H[k16 >> 8]++;
                            if constexpr (EXP_SPEC) {
                                if ((k16 >> 8) == b1p) H2[k16 & 0xFF]++;
                            }
                            kr[c] = (key_t)k16;
                        }
                    };
                    uint32_t c = 0;
                    if constexpr (EXP_FASTH) {
                        for (; c + 4 <= nv; c += 4) {
                            const uint32_t v0 = src[c], v1 = src[c + 1], v2 = src[c + 2], v3 = src[c + 3];
                            put(v0, c);
                            put(v1, c + 1);
                            put(v2, c + 2);
                            put(v3, c + 3);
                        }
                    }
                    for (; c < nv; ++c) {
                        put(src[c], c);
                    }
                    for (uint32_t c = nv; c < 16; ++c) {
                        kr[c] = 0;  // not a key
                    }
                }
            }
            cbarrier();
            if (spill && !(EXP_KX && b < KXT)) {  // this tile's 1024 keys -> the DRAM page (the stores have landed:
                                                  // read the last back)
                const uint32_t slot = EXP_KX ? KXR : ((b * 1024) & (KR - 1));
                const uint32_t src = reinterpret_cast<uint32_t>(keys) + slot * KBY;
                const uint32_t il = (b * 32 + 31 < ngroups ? b * 32 + 31 : ngroups - 1) * 32 + 31;  // last key stored
                (void)reinterpret_cast<volatile key_t*>(keys)[EXP_KX ? KXR + (il & 1023) : (il & (KR - 1))];
                noc_async_write(src, dk.get_noc_addr(kpage, b * 1024 * KBY), 1024 * KBY);
            }
            if (nsp) {
                noc_semaphore_wait_min(L1W(get_semaphore(s_nsp)), b + 1);  // NCRISC read its half of this tile
            }
            cb_pop_front(cb_scores, 1);
        }
        if (spill) {
            noc_async_write_barrier();  // in DRAM before the round-2 / compaction reads
        }
        if constexpr (EXP_NSPLIT) {  // NCRISC's histogram (X_SEND) and keys (L1 array, columns 16..31)
            if (nsp && ntiles) {
                noc_semaphore_wait_min(L1W(get_semaphore(s_nsp)), ntiles + 1);
                invalidate_l1_cache();
                const uint32_t* hx = reinterpret_cast<const uint32_t*>(xb + 4 * X_SEND);
                for (uint32_t b = 0; b < NBINS; b += 4) {
                    const uint32_t a0 = hx[b], a1 = hx[b + 1], a2 = hx[b + 2], a3 = hx[b + 3];
                    H[b] += a0;
                    H[b + 1] += a1;
                    H[b + 2] += a2;
                    H[b + 3] += a3;
                }
                if constexpr (EXP_SPEC) {
                    for (uint32_t b = 0; b < NBINS; ++b) H2[b] += hx[NBINS + b];
                }
                if (keys != reinterpret_cast<key_t*>(dm(o_keys))) {
                    const uint32_t* kl = reinterpret_cast<const uint32_t*>(dm(o_keys));
                    uint32_t* kd = reinterpret_cast<uint32_t*>(keys);
                    for (uint32_t i = 0; i < ngroups; ++i) {
                        for (uint32_t w = 8; w < 16; w += 4) {
                            const uint32_t a0 = kl[i * 16 + w], a1 = kl[i * 16 + w + 1], a2 = kl[i * 16 + w + 2],
                                           a3 = kl[i * 16 + w + 3];
                            kd[i * 16 + w] = a0;
                            kd[i * 16 + w + 1] = a1;
                            kd[i * 16 + w + 2] = a2;
                            kd[i * 16 + w + 3] = a3;
                        }
                    }
                }
            }
        }
        if (EXP_KX && KDUMP && carg(A_DBGK) && spill) {  // debug: the resident tiles into the page too
            noc_async_write(dm(o_keys), dk.get_noc_addr(kpage), KXR * KBY);
            noc_async_write_barrier();
        }
        if (KDUMP && carg(A_DBGK) && !spill) {
            for (uint32_t n = ngroups * 32; n < KR; ++n) keys[n] = 0;  // not keys (debug dump only)
            if (keys != reinterpret_cast<key_t*>(dm(o_keys))) {
                key_t* kl1 = reinterpret_cast<key_t*>(dm(o_keys));
                for (uint32_t n = 0; n < KR; ++n) kl1[n] = keys[n];
                cbarrier();
            }
            noc_async_write(dm(o_keys), dk.get_noc_addr(kpage), KR * KBY);
            noc_async_write_barrier();
        }
        const uint32_t nkeys = ngroups * 32;
        const uint32_t* keys32 = reinterpret_cast<const uint32_t*>(keys);
        // every key word (2 keys) in order: fn(word index, word); spilled: from DRAM in halves of the ring, the next
        // half read while this one is scanned
        auto run = [&](const uint32_t* w, uint32_t n0, uint32_t nw, auto&& fn) {
            uint32_t n = 0;
            if constexpr (EXP_SCAN4) {
                for (; n + 4 <= nw; n += 4) {
                    const uint32_t a = w[n], b = w[n + 1], c = w[n + 2], d = w[n + 3];
                    fn(n0 + n, a);
                    fn(n0 + n + 1, b);
                    fn(n0 + n + 2, c);
                    fn(n0 + n + 3, d);
                }
            }
            for (; n < nw; ++n) fn(n0 + n, w[n]);
        };
        bool smark = true;  // StepTrace marks 0x7C (chunk landed) / 0x7D (scan done) on the first spilled scan only
        auto scan = [&](auto&& fn) {  // words of KPW keys (16-bit: 2, sel24: 1)
            if (!spill) {
                run(keys32, 0, nkeys / KPW, fn);
                return;
            }
            if constexpr (EXP_KX) {  // resident keys from L1, the rest streamed through the slot's halves
                run(keys32, 0, KXR / KPW, fn);
                constexpr uint32_t HX = 512;
                const uint32_t slot = reinterpret_cast<uint32_t>(keys) + KXR * KBY;
                const uint32_t nx = nkeys - KXR;
                const uint32_t nch = (nx + HX - 1) / HX;
                auto issue = [&](uint32_t c) {
                    const uint32_t nk = (nx - c * HX) < HX ? (nx - c * HX) : HX;
                    noc_async_read(dk.get_noc_addr(kpage, (KXR + c * HX) * KBY), slot + (c & 1) * HX * KBY, nk * KBY);
                };
                issue(0);
                for (uint32_t c = 0; c < nch; ++c) {
                    noc_async_read_barrier();
                    if (smark) tr.mark(0x7C);
                    if (c + 1 < nch) issue(c + 1);
                    invalidate_l1_cache();
                    const uint32_t* w = reinterpret_cast<const uint32_t*>(slot + (c & 1) * HX * KBY);
                    const uint32_t nk = (nx - c * HX) < HX ? (nx - c * HX) : HX;
                    run(w, (KXR + c * HX) / KPW, nk / KPW, fn);
                }
                if (smark) tr.mark(0x7D);
                smark = false;
                return;
            }
            constexpr uint32_t HK = KR / 2;
            const uint32_t ring = reinterpret_cast<uint32_t>(keys);
            const uint32_t nch = (nkeys + HK - 1) / HK;
            auto issue = [&](uint32_t c) {
                const uint32_t nk = (nkeys - c * HK) < HK ? (nkeys - c * HK) : HK;
                noc_async_read(dk.get_noc_addr(kpage, c * HK * KBY), ring + (c & 1) * HK * KBY, nk * KBY);
            };
            issue(0);
            for (uint32_t c = 0; c < nch; ++c) {
                noc_async_read_barrier();
                if (smark) tr.mark(0x7C);  // chunk c landed (spill cost: kringd)
                if (c + 1 < nch) issue(c + 1);
                invalidate_l1_cache();
                const uint32_t* w = reinterpret_cast<const uint32_t*>(ring + (c & 1) * HK * KBY);
                const uint32_t nk = (nkeys - c * HK) < HK ? (nkeys - c * HK) : HK;
                run(w, c * (HK / KPW), nk / KPW, fn);
            }
            if (smark) tr.mark(0x7D);
            smark = false;
        };
        // ---- one radix round: slices of the local histograms merged over the NoC (core s sums bins
        //      [s*SS, s*SS+SS) of every core), merged slices to the leader, chip histograms over the fabric,
        //      the leader sums the mesh histogram and multicasts the round's result
        constexpr uint32_t SS = NBINS / G;
        // chip histogram slots (bytes): this chip's in the CCL staging, the peers' in o_lh. EXP_SPEC: round 1 sends
        // [bins | totals] of both the high byte and the predicted bucket's low byte (2 HB), round 2 has its own slots
        constexpr uint32_t HB = HWORDS * 4;
        // sel24's round 3 (rnd 2) reuses round 1's slots (inbox, merged, chip histograms, s_ch0, GH0): every core and chip
        // is past round 1 once round 2's exchange completed
        auto stg_slot = [&](uint32_t rnd) {
            return EXP_SPEC ? (rnd ? 2 * NB * HB + u * HB : u * 2 * HB) : ((rnd & 1) * NB + u) * HB;
        };
        auto lh_slot = [&](uint32_t rnd, uint32_t c) {
            return EXP_SPEC ? (rnd ? 2 * ND * HB + c * HB : c * 2 * HB) : ((rnd & 1) * ND + c) * HB;
        };
        auto xres = [&](uint32_t rnd) { return rnd == 0 ? X_RES1 : rnd == 1 ? X_RES2 : X_RES3; };
        auto rmark = [&](uint32_t a, uint32_t rnd) { return rnd < 2 ? a + rnd : 0x70 + (a - 0x20) / 2; };
        auto xround = [&](uint32_t rnd) {
            const bool two = EXP_SPEC && rnd == 0;  // + the speculative low-byte histogram
            const uint32_t inbox = xb + 4 * (X_INBOX + (rnd & 1) * NBINS);
            if (two) {  // per slice owner: [high-byte bins of its slice | low-byte bins of its slice]
                uint32_t* hl1 = reinterpret_cast<uint32_t*>(xb + 4 * X_SEND);
                for (uint32_t s = 0; s < G; ++s) {
                    for (uint32_t i = 0; i < SS; ++i) {
                        hl1[s * 2 * SS + i] = H[s * SS + i];
                        hl1[s * 2 * SS + SS + i] = H2[s * SS + i];
                    }
                }
                cbarrier();
                for (uint32_t s = 0; s < G; ++s) {
                    noc_async_write(xb + 4 * (X_SEND + s * 2 * SS), peer_addr(s, inbox + 4 * g * 2 * SS), 8 * SS);
                }
            } else {
                {
                    uint32_t* hl1 = reinterpret_cast<uint32_t*>(xb + 4 * X_HIST);
                    for (uint32_t b = 0; b < NBINS; ++b) hl1[b] = H[b];
                    cbarrier();
                }
                for (uint32_t s = 0; s < G; ++s) {
                    noc_async_write(xb + 4 * (X_HIST + s * SS), peer_addr(s, inbox + 4 * g * SS), 4 * SS);
                }
            }
            noc_async_write_barrier();
            for (uint32_t s = 0; s < G; ++s) {  // unicast: many producers multicasting into one box serialize
                noc_semaphore_inc(peer_addr(s, get_semaphore(s_in)), 1);
            }
            noc_async_atomic_barrier();
            noc_semaphore_wait_min(L1W(get_semaphore(s_in)), G * (rnd + 1));
            tr.mark(rmark(0x20, rnd));
            cbarrier();
            const uint32_t* in = reinterpret_cast<const uint32_t*>(inbox);
            uint32_t* ms = reinterpret_cast<uint32_t*>(xb + 4 * X_MS);
            auto merge = [&](uint32_t* out, uint32_t stride, uint32_t off) {
                uint32_t tot = 0;
                for (uint32_t b = 0; b < SS; ++b) {
                    uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;  // independent loads in flight
                    uint32_t s = 0;
                    for (; s + 4 <= G; s += 4) {
                        acc0 += in[s * stride + off + b];
                        acc1 += in[(s + 1) * stride + off + b];
                        acc2 += in[(s + 2) * stride + off + b];
                        acc3 += in[(s + 3) * stride + off + b];
                    }
                    for (; s < G; ++s) acc0 += in[s * stride + off + b];
                    const uint32_t acc = acc0 + acc1 + acc2 + acc3;
                    out[b] = acc;
                    tot += acc;
                }
                return tot;
            };
            const uint32_t merged = xb + 4 * (X_MERGED + (rnd & 1) * HWORDS);
            if (two) {  // high byte -> the leader's round-1 chip histogram, low byte -> its round-2 one (X_STG staging)
                uint32_t* ms2 = reinterpret_cast<uint32_t*>(xb + 4 * X_STG);
                ms[SS] = merge(ms, 2 * SS, 0);
                ms[SS + 1] = merge(ms2, 2 * SS, SS);
                noc_async_write(xb + 4 * X_STG, peer_addr(0, merged + 4 * (HWORDS + g * SS)), 4 * SS);
            } else {
                ms[SS] = merge(ms, SS, 0);  // slice total, to the leader's 16 B slot
            }
            noc_async_write(xb + 4 * X_MS, peer_addr(0, merged + 4 * g * SS), 4 * SS);
            noc_async_write(xb + 4 * (X_MS + SS), peer_addr(0, xb + 4 * (X_STOT + 4 * g)), two ? 8 : 4);
            noc_async_write_barrier();
            noc_semaphore_inc(peer_addr(0, get_semaphore(s_merged)), 1);
            noc_async_atomic_barrier();
            tr.mark(rmark(0x2A, rnd));
            if (g == 0) {
                noc_semaphore_wait_min(L1W(get_semaphore(s_merged)), G * (rnd + 1));
                cbarrier();
                uint32_t* mine = reinterpret_cast<uint32_t*>(merged);
                uint32_t* mine2 = mine + HWORDS;  // two: the low-byte chip histogram
                for (uint32_t s = 0; s < G; ++s) mine[NBINS + s] = L1W(xb + 4 * (X_STOT + 4 * s))[0];
                if (two) {
                    for (uint32_t s = 0; s < G; ++s) mine2[NBINS + s] = L1W(xb + 4 * (X_STOT + 4 * s))[1];
                }
                if (ND > 1) {
                    noc_async_write(merged, ccl_addr(carg(A_CH) + stg_slot(rnd)), two ? 2 * HB : HB);
                    noc_async_write_barrier();
                    noc_semaphore_inc(ccl_addr(get_semaphore(rnd == 2 ? s_ch2 : (rnd & 1) ? s_ch1 : s_ch0)), 1);
                    noc_async_atomic_barrier();
                    tr.mark(rmark(0x22, rnd));
                    volatile tt_l1_ptr uint32_t* gs = L1W(carg((rnd & 1) ? A_GH1 : A_GH0));
                    noc_semaphore_wait_min(gs, ND - 1);
                    tr.mark(rmark(0x24, rnd));
                    noc_semaphore_set(gs, 0);
                    cbarrier();
                }
                // threshold bin: slice totals from the top, then the bins of the slice that crosses TOPK
                auto thresh = [&](const uint32_t* const* h, uint32_t& above) {
                    uint32_t st = G - 1;
                    for (;; --st) {
                        uint32_t tt = 0;
                        for (uint32_t c = 0; c < ND; ++c) tt += h[c][NBINS + st];
                        if (above + tt >= TOPK || st == 0) break;
                        above += tt;
                    }
                    uint32_t bt = st * SS + SS - 1;
                    for (;; --bt) {
                        uint32_t tt = 0;
                        for (uint32_t c = 0; c < ND; ++c) tt += h[c][bt];
                        if (above + tt >= TOPK || bt == st * SS) break;
                        above += tt;
                    }
                    return bt;
                };
                // round 2's result: threshold low byte, count above it, ties, this chip's tie quota
                auto low = [&](const uint32_t* const* h, const uint32_t* me, uint32_t above, uint32_t xr = X_RES2) {
                    const uint32_t bt = thresh(h, above);
                    volatile tt_l1_ptr uint32_t* res = X + xr;
                    const uint32_t ties = TOPK - above;
                    uint32_t lower = 0;  // ties of the chips before this one
                    for (uint32_t c = 0; c < rank; ++c) lower += h[c][bt];
                    const uint32_t left = ties > lower ? ties - lower : 0;
                    res[0] = bt;
                    res[1] = above;
                    res[2] = ties;
                    res[3] = left < me[bt] ? left : me[bt];
                };
                const uint32_t* hc[8];  // chip histograms (bins | slice totals)
                for (uint32_t c = 0; c < ND; ++c) {
                    hc[c] = c == rank ? mine : reinterpret_cast<const uint32_t*>(dm(o_lh) + lh_slot(rnd, c));
                }
                // EXP_SPEC: the tie quotas of the cores here too (one put less): every core's count of bin b2 is in the
                // inbox of b2's slice owner; read it ([core][slice bins], round 1 hit: [core][high | low slice])
                auto lead_quota = [&](bool hl) {
                    const uint32_t b2 = X[X_RES2];
                    const uint32_t stride = hl ? 2 * SS : SS;
                    noc_async_read(peer_addr(b2 / SS, xb + 4 * (X_INBOX + (hl ? 0 : NBINS))), xb + 4 * X_SEND,
                                   4 * G * stride);
                    noc_async_read_barrier();
                    const uint32_t* in = reinterpret_cast<const uint32_t*>(xb + 4 * X_SEND);
                    const uint32_t off = (hl ? SS : 0) + b2 % SS;
                    uint32_t left = X[X_RES2 + 3];
                    for (uint32_t s = 0; s < G; ++s) {
                        const uint32_t c = in[s * stride + off];
                        const uint32_t q = left < c ? left : c;
                        X[X_QUOTA + s] = q;
                        left -= q;
                    }
                };
                uint32_t nput = 16;
                if (rnd == 2) {  // sel24: bits 15..8 inside the 16-bit threshold bucket
                    low(hc, mine, X[X_RES2 + 1], X_RES3);
                } else if (rnd) {
                    low(hc, mine, X[X_RES1 + 1]);
                    if constexpr (EXP_SPEC) {
                        lead_quota(false);
                        nput = 4 * (16 + G);
                    }
                } else {
                    uint32_t above = 0;
                    const uint32_t bt = thresh(hc, above);
                    volatile tt_l1_ptr uint32_t* res = X + X_RES1;
                    res[0] = bt;
                    res[1] = above;
                    res[2] = 0;  // speculation hit: round 2's result follows in X_RES2
                    if (two && bt == b1p) {
                        const uint32_t* hc2[8];
                        for (uint32_t c = 0; c < ND; ++c) {
                            hc2[c] = c == rank ? mine2
                                               : reinterpret_cast<const uint32_t*>(dm(o_lh) + lh_slot(0, c) + HB);
                        }
                        low(hc2, mine2, above);
                        res[2] = 1;
                        lead_quota(true);
                        nput = 4 * (32 + G);
                    }
                    if constexpr (EXP_SPEC) {  // this step's bucket: the next step's prediction
                        volatile tt_l1_ptr uint32_t* sp = L1W(dm(o_stage) + 192);
                        sp[0] = bt + 1;
                        const InterleavedAddrGen<true> sg{.bank_base_address = carg(A_SPEC), .page_size = 64};
                        noc_async_write(dm(o_stage) + 192, sg.get_noc_addr(u), 64);
                    }
                }
                tr.mark(rmark(0x26, rnd));
                group_put(xb + 4 * xres(rnd), xb + 4 * xres(rnd), nput, s_glob);
                tr.mark(rmark(0x28, rnd));
            }
            noc_semaphore_wait_min(L1W(get_semaphore(s_glob)), rnd + 1);
        };
        tr.mark(3);
        xround(0);
        const uint32_t b1 = X[X_RES1];
        const bool hit = EXP_SPEC && X[X_RES1 + 2] == 1;
        spec_hit = hit;
        tr.mark(4);
        if (hit) {
            if (g == 0 && ND > 1) {  // round 2 skipped: keep the CCL phases moving (its packet is not read)
                noc_semaphore_inc(ccl_addr(get_semaphore(s_ch1)), 1);
                noc_async_atomic_barrier();
            }
        } else {
            // ---- round 2: low byte inside bucket b1
            for (uint32_t b = 0; b < NBINS; ++b) H[b] = 0;
            if constexpr (EXP_SEL24) {
                scan([&](uint32_t, uint32_t k) {
                    if (k && (k >> 24) == b1) H[(k >> 16) & 0xFF]++;
                });
            } else {
                scan([&](uint32_t, uint32_t w) {
                    const uint32_t k0 = w & 0xFFFF, k1 = w >> 16;
                    if (k0 && (k0 >> 8) == b1) H[k0 & 0xFF]++;
                    if (k1 && (k1 >> 8) == b1) H[k1 & 0xFF]++;
                });
            }
            xround(1);
            if constexpr (EXP_SEL24) {  // ---- round 3: bits 15..8 inside the 16-bit bucket (b1, b2)
                const uint32_t t16 = (b1 << 8) | X[X_RES2];
                for (uint32_t b = 0; b < NBINS; ++b) H[b] = 0;
                scan([&](uint32_t, uint32_t k) {
                    if (k && (k >> 16) == t16) H[(k >> 8) & 0xFF]++;
                });
                xround(2);
            }
        }
        const uint32_t nglob = EXP_SPEC ? (hit ? 1 : 2) : NRND + 1;  // EXP_SPEC: the quotas come with the result
        constexpr uint32_t XF = EXP_SEL24 ? X_RES3 : X_RES2;           // the last round's result
        const uint32_t b2 = X[XF];  // the last round's bin (sel24: bits 15..8)
        const uint32_t tau = EXP_SEL24 ? (((b1 << 8) | X[X_RES2]) << 8) | b2 : (b1 << 8) | b2;
        // ---- tie quotas in core order: the owner of bin b2's slice holds every core's count of it
        //      (hit: in round 1's inbox, [core][high-byte slice | low-byte slice])
        if (!EXP_SPEC && g == b2 / SS) {  // the last round's inbox (rounds alternate inboxes)
            volatile tt_l1_ptr uint32_t* in = L1W(xb + 4 * (X_INBOX + (hit ? SS : ((NRND - 1) & 1) * NBINS)));
            const uint32_t stride = hit ? 2 * SS : SS;
            uint32_t left = X[XF + 3];
            for (uint32_t s = 0; s < G; ++s) {
                const uint32_t c = in[s * stride + b2 % SS];
                const uint32_t q = left < c ? left : c;
                X[X_QUOTA + s] = q;
                left -= q;
            }
            group_put(xb + 4 * X_QUOTA, xb + 4 * X_QUOTA, 4 * G, s_glob);
        }
        noc_semaphore_wait_min(L1W(get_semaphore(s_glob)), nglob);
        uint32_t quota = X[X_QUOTA + g];
        dinfo[0] = tau;
        dinfo[1] = X[XF + 1];
        dinfo[2] = X[XF + 2];
        dinfo[3] = quota;
        // ---- compaction (local position codes j*32 + r)
        uint32_t* selw = reinterpret_cast<uint32_t*>(dm(o_sel)) + 16;
        if constexpr (EXP_SEL24) {
            scan([&](uint32_t n, uint32_t k) {
                const uint32_t k24 = k >> 8;
                if (k && (k24 > tau || (k24 == tau && quota > 0)) && nsel < SELCAP) {
                    if (k24 == tau) --quota;
                    selw[nsel++] = key_code(n, g);
                }
            });
        } else
        scan([&](uint32_t n2, uint32_t w) {
            if ((w & 0xFFFF) < tau && (w >> 16) < tau) return;  // fast path: neither selected
            for (uint32_t e = 0; e < 2; ++e) {
                const uint32_t k16 = e ? (w >> 16) : (w & 0xFFFF);
                if (k16 && (k16 > tau || (k16 == tau && quota > 0)) && nsel < SELCAP) {
                    if (k16 == tau) --quota;
                    selw[nsel++] = key_code(2 * n2 + e, g);
                }
            }
        });
    }
    selbuf[0] = nsel;
    if constexpr (IN_LAND) {
        if (owner) {
            append_kv();
        }
    }
    *L1W(get_semaphore(s_sel)) = 1;
    tr.mark(5);
    const uint32_t zero_tile = base_of(cb_const) + K_ZERO * 2048;
    if (g == 0 && ND < 8) {  // zero the landing rows no chip writes (rows >= 4 ND), off the critical path
        for (uint32_t off = 4 * ND * LROW; off < 32 * LROW; off += 2048) {
            const uint32_t n = 32 * LROW - off < 2048 ? 32 * LROW - off : 2048;
            l1copy(land + off, zero_tile, n);
        }
    }
    const uint32_t nchunk = (nsel + 31) / 32;
    const uint32_t lastvalid = nsel - (nchunk ? (nchunk - 1) * 32 : 0);
    {
        cb_reserve_back(cb_amask, 1);
        volatile tt_l1_ptr uint32_t* m2 = L1W(get_write_ptr(cb_amask));
        m2[M2_NCHUNK] = nchunk;
        m2[M2_LASTVALID] = lastvalid;
        cb_push_back(cb_amask, 1);
    }
    // attention mask for a partial last chunk: -inf on columns >= lastvalid
    if constexpr (EXP_MASK) {
    if (nchunk && lastvalid < 32) {
        // row 0 by 32 stores, the other rows by doubling NoC copies (1024 single L1 stores took ~14K ticks, on the
        // critical path: the attention's last chunk waits for the mask)
        cb_reserve_back(cb_amask, 1);
        const uint32_t mb = get_write_ptr(cb_amask);
        for (uint32_t c = 0; c < 32; ++c) {
            L1H(mb + tofs(0, c, 2))[0] = (c >= lastvalid) ? 0xF149 : 0;  // -1e30: finite, so lo = S - hi stays 0
        }
        (void)L1H(mb + tofs(0, 31, 2))[0];  // the stores have landed before the NoC reads them
        for (uint32_t nr = 1; nr < 16; nr *= 2) {  // face rows [0, nr) -> [nr, 2 nr) of faces 0 and 1 (32 B a row)
            l1copy(mb + nr * 32, mb, nr * 32);
            l1copy(mb + 512 + nr * 32, mb + 512, nr * 32);
            noc_async_read_barrier();
        }
        l1copy(mb + 1024, mb, 1024);  // faces 2, 3 = faces 0, 1
        noc_async_read_barrier();
        cb_push_back(cb_amask, 1);
    }
    } else {
    if (nchunk && lastvalid < 32) {
        cb_reserve_back(cb_amask, 1);
        const uint32_t mb = get_write_ptr(cb_amask);
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t c = 0; c < 32; ++c) {
                L1H(mb + tofs(r, c, 2))[0] = (c >= lastvalid) ? 0xF149 : 0;  // -1e30: finite, so lo = S - hi stays 0
            }
        }
        cb_push_back(cb_amask, 1);
    }
    }
    if (dbg_addr) {
        const InterleavedAddrGen<true> dg{.bank_base_address = dbg_addr, .page_size = 4 * DBGW};
        for (uint32_t i = 0; i < 4; ++i) selbuf[1 + i] = dinfo[i];
        noc_async_write(dm(o_sel), dg.get_noc_addr(u * G + g), 4 * (16 + SELCAP));
        noc_async_write_barrier();
    }

    // ---- my row maxima (16 heads, fp32 bits) to the combiners: each scales the partials to the group max
    //      itself (no max exchange on the critical path)
    volatile tt_l1_ptr uint32_t* mym = X + X_MYMX;
    if (g < 8 && G < 32) {  // combiner: rows G..31 of its A tile are padding (-3.4e38), while TRISC attends
        uint32_t* a = reinterpret_cast<uint32_t*>(base_of(cb_M));
        for (uint32_t r = G; r < 32; ++r) {
            uint32_t* row = a + (r >> 4) * 512 + (r & 15) * 16;
            for (uint32_t c = 0; c < 16; ++c) {
                row[c] = M_EMPTY;
                row[256 + c] = M_EMPTY;
            }
        }
    }
    if (nchunk) {
        cb_wait_front(cb_mx, 1);
        const uint32_t mb = get_read_ptr(cb_mx);
        for (uint32_t h = 0; h < NH; ++h) {
            mym[h] = L1W(mb + tofs(h, 0, 4))[0];
        }
        cb_pop_front(cb_mx, 1);
    } else {
        for (uint32_t h = 0; h < NH; ++h) mym[h] = M_EMPTY;
    }
    // straight into the combiners' A tiles (cb_M, fp32, row r of tile r / 32 = [m of core r | m of core r+1 mod G]:
    // every column half holds every core, and row 2 rt is the weight row of stack tile rt); covered by the s_comb
    // increments below
    const uint32_t rl = (g + G - 1) % G;
    const uint32_t a_lo = base_of(cb_M) + (g >> 5) * 4096 + tofs(g & 31, 0, 4);
    const uint32_t a_hi = base_of(cb_M) + (rl >> 5) * 4096 + tofs(rl & 31, 16, 4);
    for (uint32_t c = 0; c < (G < 8 ? G : 8); ++c) {
        noc_async_write(xb + 4 * X_MYMX, peer_addr(c, a_lo), 4 * NH);
        noc_async_write(xb + 4 * X_MYMX, peer_addr(c, a_hi), 4 * NH);
    }
    const uint32_t base_in = dense ? 0 : 2 * G;  // leader inbound count after the selection
    tr.mark(6);

    // ---- send partials as tile faces: per d tile k, faces 0-1 of O_k (rows = heads, relative to my row max) and
    //      of l (replicated over the columns) into combiner k % G's stack tile pair kk RT + g / 2 (kk = k / G): my
    //      16 rows are faces 0-1 (g even) or 2-3 (g odd). A core without keys sends zeros and l = 1e-30
    const uint32_t sbase = base_of(cb_stackrm) + (g & 1) * 1024;
    uint32_t o0 = xb + 4 * X_SEND;
    if (nchunk) {
        cb_wait_front(cb_ofin, 9);
        o0 = get_read_ptr(cb_ofin);
        if (EXP_DBGO && g == 0 && carg(A_DBG)) {
            l1copy(dm(o_sel) + 4 * 528, o0, 2048);
            l1copy(dm(o_sel) + 4 * 1040, o0 + 8 * 2048, 2048);
            noc_async_read_barrier();
        }
    } else {
        l1copy(o0, zero_tile, 1024);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 256; ++i) L1W(o0 + 1024)[i] = L_EMPTY | (L_EMPTY << 16);
    }
    for (uint32_t k = 0; k < 8; ++k) {
        const uint32_t dst = sbase + (((k / G) * RT + (g >> 1)) * 2) * 2048;
        noc_async_write(nchunk ? o0 + k * 2048 : o0, peer_addr(k % G, dst), 1024);
        noc_async_write(nchunk ? o0 + 8 * 2048 : o0 + 1024, peer_addr(k % G, dst + 2048), 1024);
    }
    noc_async_write_barrier();
    for (uint32_t k = 0; k < 8; ++k) {
        noc_semaphore_inc(peer_addr(k % G, get_semaphore(s_comb)), 1);
    }
    noc_async_atomic_barrier();
    if (nchunk) {
        cb_pop_front(cb_ofin, 9);
    }
    tr.mark(7);

    // ---- combiner: chip partial o_c (normalized) of d tile k; rows of chip d's heads to chip d's leader
    //      (this chip: the leader's landing; other chips: the CCL core's staging, sent as one packet per chip)
    //      stack rows 16 g + h are weighted by exp(m_g,h - R_h) inside the selection matmul (R_h = max_g m_g,h;
    //      TRISC builds the weighted selection tiles from the A tiles the cores wrote)
    if (my_ndt) {
        if (G == 1) {  // rows 16..31 of the stack tiles (faces 2-3) are padding: zero
            for (uint32_t t = 0; t < my_ndt * RT * 2; ++t) {
                l1copy(base_of(cb_stackrm) + t * 2048 + 1024, zero_tile, 1024);
            }
            noc_async_read_barrier();
        }
        noc_semaphore_wait_min(L1W(get_semaphore(s_comb)), G * my_ndt);
        cbarrier();
        cb_reserve_back(cb_M, NA);  // the cores' row maxima landed (A tiles) -> TRISC: reference, weights
        cb_push_back(cb_M, NA);
        tr.mark(0x44);
        cb_push_back(cb_stackrm, my_ndt * (SROWS / 32) * 2);
        cb_wait_front(cb_mx, 1);  // reference R (row 0, cols h and 16 + h)
        if (g == 0) {
            for (uint32_t h = 0; h < NH; ++h) X[X_MAXR + h] = L1W(get_read_ptr(cb_mx))[h];
        }
        cb_pop_front(cb_mx, 1);
        tr.mark(0x45);
        cb_wait_front(cb_cout, my_ndt);
        const uint32_t cb0 = get_read_ptr(cb_cout);
        const uint32_t land0 = base_of(cb_land);
        if (EXP_DBGO && g == 0 && carg(A_DBG)) {
            if (!nchunk) {  // no partial tiles: zeros
                l1copy(dm(o_sel) + 4 * 528, zero_tile, 2048);
                l1copy(dm(o_sel) + 4 * 1040, zero_tile, 2048);
            }
            l1copy(dm(o_sel) + 4 * 1552, cb0, 2048);
            noc_async_read_barrier();
            const InterleavedAddrGen<true> dg{.bank_base_address = carg(A_DBG), .page_size = 4 * DBGW};
            noc_async_write(dm(o_sel) + 4 * 528, dg.get_noc_addr(u * G + g) + DBGO_OFS + 4 * 528, 4 * 1536);
            noc_async_write_barrier();
        }
        if constexpr (EXP_OUTW) {  // this chip's rows to the leader, then the other chips' to the CCL core
            noc_async_write_one_packet_set_state(peer_addr(0, land0), 32);
            for (uint32_t kk = 0; kk < my_ndt; ++kk) {
                const uint32_t k = g + kk * G;
                for (uint32_t hh = 0; hh < 4; ++hh) {
                    const uint32_t s0 = cb0 + kk * 2048 + tofs(4 * rank + hh, 0, 2);
                    const uint32_t dst = land0 + (4 * rank + hh) * LROW + 64 * k;
                    noc_async_write_one_packet_with_state(s0, dst);
                    noc_async_write_one_packet_with_state(s0 + 512, dst + 32);
                }
            }
            if (ND > 1) {
                noc_async_write_one_packet_set_state(ccl_addr(carg(A_CP)), 32);
                for (uint32_t kk = 0; kk < my_ndt; ++kk) {
                    const uint32_t k = g + kk * G;
                    for (uint32_t h = 0; h < 4 * ND; ++h) {
                        const uint32_t d = h / 4, hh = h % 4;
                        if (d == rank) continue;
                        const uint32_t s0 = cb0 + kk * 2048 + tofs(h, 0, 2);
                        const uint32_t dst = carg(A_CP) + ((u * (ND - 1) + d - (d > rank)) * 4 + hh) * LROW + 64 * k;
                        noc_async_write_one_packet_with_state(s0, dst);
                        noc_async_write_one_packet_with_state(s0 + 512, dst + 32);
                    }
                }
            }
        } else {
        for (uint32_t kk = 0; kk < my_ndt; ++kk) {
            const uint32_t k = g + kk * G;
            for (uint32_t h = 0; h < 4 * ND; ++h) {  // head h = 4d + hh: its two 32 B face rows straight from the tile
                const uint32_t s0 = cb0 + kk * 2048 + tofs(h, 0, 2);
                const uint32_t d = h / 4, hh = h % 4;
                const uint64_t dst = d == rank ? peer_addr(0, land0 + (4 * rank + hh) * LROW + 64 * k)
                                               : ccl_addr(carg(A_CP) + ((u * (ND - 1) + d - (d > rank)) * 4 + hh) * LROW + 64 * k);
                noc_async_write(s0, dst, 32);
                noc_async_write(s0 + 512, dst + 32, 32);
            }
        }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(peer_addr(0, get_semaphore(s_merged)), my_ndt);
        if (ND > 1) {
            noc_semaphore_inc(ccl_addr(get_semaphore(s_cp)), my_ndt);
        }
        noc_async_atomic_barrier();
        cb_pop_front(cb_cout, my_ndt);
    }
    tr.mark(8);

    // ---- leader: chip M and l of each head to the chips' landings, then the mesh combine of this chip's heads
    if (g == 0) {
        cb_wait_front(cb_mx, 1);  // chip l (col 0, rows 0..15)
        const uint32_t lb = get_read_ptr(cb_mx);
        volatile tt_l1_ptr uint32_t* ml = X + X_ML;
        for (uint32_t h = 0; h < NH; ++h) {
            ml[4 * h] = X[X_MAXR + h];
            ml[4 * h + 1] = L1W(lb + tofs(h, 0, 4))[0];
            ml[4 * h + 2] = 0;
            ml[4 * h + 3] = 0;
        }
        cb_pop_front(cb_mx, 1);
        for (uint32_t h = 0; h < 4 * ND; ++h) {
            const uint32_t d = h / 4, hh = h % 4;
            if (d == rank) {
                l1copy(land + (4 * rank + hh) * LROW + 512, xb + 4 * (X_ML + 4 * h), 16);
            } else {
                noc_async_write(xb + 4 * (X_ML + 4 * h),
                                ccl_addr(carg(A_CP) + ((u * (ND - 1) + d - (d > rank)) * 4 + hh) * LROW + 512), 16);
            }
        }
        noc_async_write_barrier();
        noc_async_read_barrier();  // also the landing zero copies
        if (ND > 1) {
            noc_semaphore_inc(ccl_addr(get_semaphore(s_cp)), 1);
            noc_async_atomic_barrier();
            if (dense || spec_hit) {  // the other chips' (unused) histograms of the skipped rounds
                for (uint32_t r = dense ? 0 : 1; r < 2; ++r) {
                    volatile tt_l1_ptr uint32_t* gs = L1W(carg(r ? A_GH1 : A_GH0));
                    noc_semaphore_wait_min(gs, ND - 1);
                    noc_semaphore_set(gs, 0);
                }
            }
            volatile tt_l1_ptr uint32_t* gp = L1W(carg(A_GP));
            noc_semaphore_wait_min(gp, ND - 1);
            noc_semaphore_set(gp, 0);
        }
        noc_semaphore_wait_min(L1W(get_semaphore(s_merged)), base_in + 8);
        tr.mark(9);
        if constexpr (EXP_MCOMB) {  // landing complete: the other combiners copy it and combine their d tiles
            for (uint32_t c = 1; c < (G < 8 ? G : 8); ++c) {
                noc_semaphore_inc(peer_addr(c, get_semaphore(s_comb)), 1);
            }
            noc_async_atomic_barrier();
        }
    }
    if (EXP_MCOMB && g != 0 && my_ndt) {  // combiner: the leader's landing (rows 4c + h, M | l at 512) -> my cb_land
        noc_semaphore_wait_min(L1W(get_semaphore(s_comb)), G * my_ndt + 1);
        cb_reserve_back(cb_land, LPAGES);
        land = get_write_ptr(cb_land);
        noc_async_read(peer_addr(0, base_of(cb_land)), land, 32 * LROW);
        noc_async_read_barrier();
        tr.mark(0x46);
    }
    if (g == 0 || (EXP_MCOMB && my_ndt)) {
        // fm tiles (fp32, row 0, column r = 4c + h): M_c[h], M[h] = max_c M_c[h], l_c[h]; columns >= 4 ND zero
        // (row form: the mesh weights come out as the row the U broadcast reads, no transpose)
        cb_reserve_back(cb_M, 3);
        const uint32_t fb = get_write_ptr(cb_M);
        if constexpr (EXP_OUTW) {  // 4 ND columns by stores (head maxima once), the rest by NoC copies of zeros
            uint32_t mc[32], lc[32], hm[4] = {0, 0, 0, 0};
            for (uint32_t r = 0; r < 4 * ND; ++r) {
                mc[r] = L1W(land + r * LROW + 512)[0];
                lc[r] = L1W(land + r * LROW + 516)[0];
                const uint32_t k = okey(mc[r]);
                hm[r % 4] = k > hm[r % 4] ? k : hm[r % 4];
            }
            for (uint32_t i = 0; i < 4; ++i) hm[i] = okey_inv(hm[i]);
            for (uint32_t r = 0; r < 4 * ND; ++r) {
                L1W(fb + tofs(0, r, 4))[0] = mc[r];
                L1W(fb + 4096 + tofs(0, r, 4))[0] = hm[r % 4];
                L1W(fb + 8192 + tofs(0, r, 4))[0] = lc[r];
            }
            for (uint32_t r0 = 4 * ND; r0 < 32; r0 = (r0 < 16) ? 16 : 32) {  // cols r0 .. end of their face, row 0
                const uint32_t n = ((r0 < 16) ? 16 - r0 : 32 - r0) * 4;
                for (uint32_t t = 0; t < 3; ++t) {
                    l1copy(fb + t * 4096 + tofs(0, r0, 4), zero_tile, n);
                }
            }
            noc_async_read_barrier();
        } else
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t mc = 0, mm = 0, lc = 0;
            if (r < 4 * ND) {
                mc = L1W(land + r * LROW + 512)[0];
                lc = L1W(land + r * LROW + 516)[0];
                uint32_t best = 0;
                for (uint32_t c = 0; c < ND; ++c) {
                    const uint32_t k = okey(L1W(land + (4 * c + r % 4) * LROW + 512)[0]);
                    best = k > best ? k : best;
                }
                mm = okey_inv(best);
            }
            L1W(fb + tofs(0, r, 4))[0] = mc;
            L1W(fb + 4096 + tofs(0, r, 4))[0] = mm;
            L1W(fb + 8192 + tofs(0, r, 4))[0] = lc;
            if (EXP_DBGO && g == 0 && r < 8) {
                L1W(dm(o_sel) + 4 * (272 + r))[0] = mc;
                L1W(dm(o_sel) + 4 * (280 + r))[0] = mm;
                L1W(dm(o_sel) + 4 * (288 + r))[0] = lc;
            }
        }
        cb_push_back(cb_M, 3);
        cb_push_back(cb_land, LPAGES);
        // final rows of this chip's 4 heads -> out[u][h*256 + 32k ..] (MCOMB: my d tiles k = g + j G, page j)
        const uint32_t nout = EXP_MCOMB ? my_ndt : 8;
        cb_wait_front(cb_cout, nout);
        cbarrier();
        const uint32_t cb0 = get_read_ptr(cb_cout);
        if (EXP_DBGO && g == 0 && carg(A_DBG)) {  // mesh-combine inputs (TRISC has packed U and the stack by now)
            l1copy(dm(o_sel) + 4 * 296, base_of(cb_m), 256);
            l1copy(dm(o_sel) + 4 * 360, base_of(cb_m) + 4096, 256);
            l1copy(dm(o_sel) + 4 * 424, base_of(cb_stack), 256);
            l1copy(dm(o_sel) + 4 * 488, cb0, 128);
            noc_async_read_barrier();
            const InterleavedAddrGen<true> dg{.bank_base_address = carg(A_DBG), .page_size = 4 * DBGW};
            noc_async_write(dm(o_sel) + 4 * 272, dg.get_noc_addr(u * G + g) + DBGO_OFS + 4 * 272, 4 * 248);
            noc_async_write_barrier();
        }
        if constexpr (IN_LAND) {  // face rows straight into the relay's landing: head h, d tile k -> tile 8h + k, row u % RR
            const uint32_t oxy = carg(A_OUTXY);
            const uint32_t lo = carg(A_LOUT) + (u / RR) * LOUT_RT + (u % RR) * 32;
            if constexpr (EXP_OUTW) {
                noc_async_write_one_packet_set_state(get_noc_addr(oxy & 0xFFFF, oxy >> 16, lo), 32);
                for (uint32_t j = 0; j < nout; ++j) {
                    const uint32_t k = EXP_MCOMB ? g + j * G : j;
                    for (uint32_t h = 0; h < 4; ++h) {
                        const uint32_t d = lo + (8 * h + k) * RR * 64;
                        noc_async_write_one_packet_with_state(cb0 + j * 2048 + tofs(h, 0, 2), d);
                        noc_async_write_one_packet_with_state(cb0 + j * 2048 + tofs(h, 16, 2), d + RR * 32);
                    }
                }
            } else
            for (uint32_t j = 0; j < nout; ++j) {
                const uint32_t k = EXP_MCOMB ? g + j * G : j;
                for (uint32_t h = 0; h < 4; ++h) {
                    const uint32_t d = lo + (8 * h + k) * RR * 64;
                    noc_async_write(cb0 + j * 2048 + tofs(h, 0, 2), get_noc_addr(oxy & 0xFFFF, oxy >> 16, d), 32);
                    noc_async_write(cb0 + j * 2048 + tofs(h, 16, 2), get_noc_addr(oxy & 0xFFFF, oxy >> 16, d + RR * 32),
                                    32);
                }
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(oxy & 0xFFFF, oxy >> 16, get_semaphore(s_out)), 1);
            noc_async_atomic_barrier();
        } else {
            const InterleavedAddrGen<true> og{.bank_base_address = carg(A_OUT), .page_size = 2048};
            for (uint32_t j = 0; j < nout; ++j) {
                const uint32_t k = EXP_MCOMB ? g + j * G : j;
                for (uint32_t h = 0; h < 4; ++h) {
                    const uint32_t st = xb + 4 * (X_SEND + k * 64) + h * 64;
                    uint32_t* sw = reinterpret_cast<uint32_t*>(st);
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(cb0 + j * 2048 + tofs(h, 0, 2));
                    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(cb0 + j * 2048 + tofs(h, 16, 2));
                    for (uint32_t i = 0; i < 8; ++i) {
                        sw[i] = s0[i];
                        sw[8 + i] = s1[i];
                    }
                    cbarrier();
                    noc_async_write(st, og.get_noc_addr(u, (h * 256 + 32 * k) * 2), 64);
                }
            }
            noc_async_write_barrier();
        }
        cb_pop_front(cb_cout, nout);
    }
    tr.mark(10);

#elif defined(COMPILE_FOR_TRISC)
    // =============================================================== TRISC: compute
    const uint32_t g = get_arg_val<uint32_t>(P_G);
    compute_kernel_hw_startup(cb_const, cb_in, cb_qsel);
    NL_cb_wait_front(cb_const, N_CONST);
    tr.mark(0x10);
    NL_cb_wait_front(cb_meta, 1);
    const uint32_t ngroups = read_tile_value(cb_meta, 0, M_NGROUPS);
    const uint32_t dense = read_tile_value(cb_meta, 0, M_DENSE);
    const uint32_t owner = read_tile_value(cb_meta, 0, M_OWNER);
    const uint32_t npush = read_tile_value(cb_meta, 0, M_NPUSH);
    const uint32_t kc = read_tile_value(cb_meta, 0, M_KC);
    NL_cb_pop_front(cb_meta, 1);
    if constexpr (IN_LAND) {
        const uint32_t nst = (g < T3) ? (T3 - 1 - g) / G + 1 : 0;
        if (nst) {
            // ---- h-statistics partials of my act views X_i: SelR x X_i and SelR x (X_i (.) X_i), summed over i, then
            //      x ONES: row i = user (i mod RR)'s sum of h / h^2 over my views, in every column -> cb_mx (BRISC)
            NL_cb_wait_front(cb_kvrm, 32);
            NL_reconfig_data_format(cb_kvrm, cb_kvrm);
            NL_pack_reconfig_data_format(cb_kv);
            NL_cb_reserve_back(cb_kv, 32);  // whole CBs: the attention's chunks start at the bases again
            mul_init(cb_kvrm, cb_kvrm);
            for (uint32_t i = 0; i < nst; ++i) {
                NL_tile_regs_acquire();
                mul_tiles(cb_kvrm, cb_kvrm, i, i, 0);
                if constexpr (EXP_QLNX) {  // the exact square as bf16 hi (page 2i) + lo (page 2i + 1)
                    NL_split_bf16(0);
                } else {
                    NL_round_bf16(0);
                }
                NL_tile_regs_commit();
                NL_tile_regs_wait();
                if constexpr (EXP_QLNX) {
                    NL_pack_tile(0, cb_kv, 2 * i);
                    NL_pack_tile(1, cb_kv, 2 * i + 1);
                } else {
                    NL_pack_tile(0, cb_kv, i);
                }
                NL_tile_regs_release();
            }
            NL_cb_push_back(cb_kv, 32);
            NL_cb_wait_front(cb_kv, 32);
            NL_pack_reconfig_data_format(cb_corr);
            NL_cb_reserve_back(cb_corr, 2);
            NL_tile_regs_acquire();
            NL_reconfig_data_format(cb_kvrm, cb_const);
            NL_matmul_init(cb_const, cb_kvrm, 0);
            for (uint32_t i = 0; i < nst; ++i) {
                NL_matmul_tiles(cb_const, cb_kvrm, K_SELR, i, 0);
            }
            NL_reconfig_data_format(cb_kv, cb_const);
            NL_matmul_init(cb_const, cb_kv, 0);
            for (uint32_t i = 0; i < (EXP_QLNX ? 2 * nst : nst); ++i) {
                NL_matmul_tiles(cb_const, cb_kv, K_SELR, i, 1);
            }
            if constexpr (EXP_QLNX) {  // the partials (rows 0..7: users, RR <= 8): hi, lo into rows 8..15
                MATH((mqa_sfpu::round_bf16_init()));
                MATH((mqa_sfpu::split_rows_tile<4, 4>(0)));
                MATH((mqa_sfpu::split_rows_tile<4, 4>(1)));
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_corr, 0);
            NL_pack_tile(1, cb_corr, 1);
            NL_tile_regs_release();
            NL_cb_push_back(cb_corr, 2);
            NL_cb_pop_front(cb_kv, 32);
            NL_cb_pop_front(cb_kvrm, 32);
            NL_cb_wait_front(cb_corr, 2);
            NL_reconfig_data_format(cb_const, cb_corr);
            NL_pack_reconfig_data_format(cb_mx);
            NL_matmul_init(cb_corr, cb_const, 0);
            NL_cb_reserve_back(cb_mx, 2);
            NL_tile_regs_acquire();
            NL_matmul_tiles(cb_corr, cb_const, 0, K_ONES, 0);
            NL_matmul_tiles(cb_corr, cb_const, 1, K_ONES, 1);
            if constexpr (EXP_QLNX) {  // row r (hi sums) + row 8 + r (lo sums) -> hi in row r, lo in row 8 + r
                MATH((mqa_sfpu::round_bf16_init()));
                MATH((mqa_sfpu::split_rows_fold_tile<4, 4>(0)));
                MATH((mqa_sfpu::split_rows_fold_tile<4, 4>(1)));
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_mx, 0);
            NL_pack_tile(1, cb_mx, 1);
            NL_tile_regs_release();
            NL_cb_push_back(cb_mx, 2);
            NL_cb_pop_front(cb_corr, 2);
            tr.mark(0x11);
        }
        if (g == 0) {
            // ---- leader: mu = sum h / D, rstd = (sum h^2 / D - mu^2 + eps)^-1/2 from the cores' partial rows
            NL_cb_wait_front(cb_M, 2);
            NL_reconfig_data_format(cb_M, cb_const);
            NL_pack_reconfig_data_format(cb_corr);
            NL_matmul_init(cb_const, cb_M, 0);
            NL_cb_reserve_back(cb_corr, 2);
            NL_tile_regs_acquire();
            NL_matmul_tiles(cb_const, cb_M, K_ONES, 0, 0);
            NL_matmul_tiles(cb_const, cb_M, K_ONES, 1, 1);
            NL_binop_with_scalar_tile_init();
            NL_mul_unary_tile(0, F32_INV_D);
            NL_mul_unary_tile(1, F32_INV_D);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(0, 0, 2);
            NL_sub_binary_tile_init();
            NL_sub_binary_tile(1, 2, 1);
            NL_binop_with_scalar_tile_init();
            NL_add_unary_tile(1, F32_EPS);
            rsqrt_tile_init();
            rsqrt_tile(1);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(0, 1, 0);  // mu rstd
            if constexpr (EXP_QLNX) {  // hi rows 0..15, lo rows 16..31 (every element holds the value)
                NL_split_half(0);
                NL_split_half(1);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(1, cb_corr, 0);  // rstd
            NL_pack_tile(0, cb_corr, 1);  // mu rstd
            NL_tile_regs_release();
            NL_cb_push_back(cb_corr, 2);
            NL_cb_pop_front(cb_M, 2);
            NL_cb_wait_front(cb_M, 3);  // the pad pages
            NL_cb_pop_front(cb_M, 3);
            NL_cb_wait_front(cb_corr, 2);
            NL_cb_wait_front(cb_x, 2);
            tr.mark(0x12);
            // ---- qI = qi_raw rstd - (mu rstd) c1 + c2 on one tile (row 4k + h = head h, d chunk k), bf16 nearest, then
            //      qI_k = PT_k x qI (rows 4k + h -> rows h; exact) -> cb_cout tiles 0..3
            //      (cb_p in whole-CB steps: LLK tile indices do not wrap at the CB end, so the kI pass's 2 tiles must
            //      start at its base)
            const uint32_t cb_qo = FP8IDX ? cb_s : cb_p;  // fp8: the fp32 tile for BRISC (cb_s: whole CB, 4 pages)
            const uint32_t nqo = FP8IDX ? 4 : 2;
            NL_pack_reconfig_data_format(cb_qo);
            NL_cb_reserve_back(cb_qo, nqo);
            NL_tile_regs_acquire();
            NL_reconfig_data_format_srca(cb_x);
            NL_copy_init(cb_x);
            NL_copy_tile(cb_x, 0, 0);
            NL_reconfig_data_format_srca(cb_corr);
            NL_copy_init(cb_corr);
            NL_copy_tile(cb_corr, 0, 1);
            NL_copy_tile(cb_corr, 1, 2);
            NL_reconfig_data_format_srca(cb_const);
            NL_copy_init(cb_const);
            NL_copy_tile(cb_const, K_C1, 3);
            if constexpr (EXP_QLNX) {  // rows 0..15 += rows 16..31: rstd, mu rstd, c1 in fp32
                NL_fold_half(1);
                NL_fold_half(2);
                NL_fold_half(3);
            }
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(0, 1, 0);
            NL_mul_binary_tile(3, 2, 3);
            NL_sub_binary_tile_init();
            NL_sub_binary_tile(0, 3, 0);
            NL_copy_init(cb_const);
            NL_copy_tile(cb_const, K_C2, 1);
            if constexpr (EXP_QLNX) {
                NL_fold_half(1);
            }
            NL_add_binary_tile_init();
            NL_add_binary_tile(0, 1, 0);
            if constexpr (!FP8IDX) {
                NL_round_bf16(0);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_qo, 0);
            NL_tile_regs_release();
            NL_cb_push_back(cb_qo, nqo);
            NL_cb_pop_front(cb_corr, 2);
            NL_cb_wait_front(cb_qo, nqo);
            NL_pack_reconfig_data_format(cb_cout);
            NL_cb_reserve_back(cb_cout, COUT_PAGES);  // the whole CB: the combiner phases start at its base again
            if constexpr (FP8IDX) {  // BRISC quantizes the fp32 tile (read in place) into cb_cout pages 0..3
                NL_cb_pop_front(cb_s, 4);
            } else {
            NL_reconfig_data_format(cb_p, cb_const);
            NL_matmul_init(cb_const, cb_p, 0);
            NL_tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                NL_matmul_tiles(cb_const, cb_p, K_PT0 + k, 0, k);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                NL_pack_tile(k, cb_cout, k);
            }
            NL_tile_regs_release();
            NL_cb_pop_front(cb_p, 2);
            }
            tr.mark(0x13);
            if constexpr (EXP_KSPLIT) {
                NL_cb_push_back(cb_cout, COUT_PAGES);
            }
        }
        if (kc) {
            if (EXP_KSPLIT && g != 0) {
                NL_cb_wait_front(cb_x, 2);
            }
            // ---- kI = LN(ki_raw) gamma + beta over the 128 values (rows 0..3 of x tile 1)
            //      T1 = X x ONES, T2 = (X (.) X) x ONES (row sums), ONES x T -> totals in every element
            //      cb_x unpacks to DST in fp32 (exact; srcA / srcB would truncate it to tf32): X and X (.) X on the
            //      SFPU, packed to cb_corr (fp32) for the row-sum matmuls
            NL_pack_reconfig_data_format(cb_corr);
            NL_cb_reserve_back(cb_corr, 2);
            NL_tile_regs_acquire();
            NL_reconfig_data_format_srca(cb_x);
            NL_copy_init(cb_x);
            NL_copy_tile(cb_x, 1, 0);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(0, 0, 1);
            if constexpr (EXP_KLNX3) {  // rows 0..3: hi, 4..7: mid, 8..11: lo (bf16 parts; zero before)
                MATH((mqa_sfpu::round_bf16_init()));
                MATH((mqa_sfpu::split3_rows_tile<2, false>(0)));
                MATH((mqa_sfpu::split3_rows_tile<2, false>(1)));
            } else if constexpr (EXP_KLNX) {  // rows 0..3: hi, rows 4..7: lo (zero before)
                MATH((mqa_sfpu::round_bf16_init()));
                MATH((mqa_sfpu::split_rows_tile<2, 2>(0)));
                MATH((mqa_sfpu::split_rows_tile<2, 2>(1)));
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(1, cb_corr, 0);  // X (.) X
            NL_pack_tile(0, cb_corr, 1);  // X
            NL_tile_regs_release();
            NL_cb_push_back(cb_corr, 2);
            NL_cb_wait_front(cb_corr, 2);
            NL_cb_reserve_back(cb_p, 2);
            NL_pack_reconfig_data_format(cb_p);
            NL_tile_regs_acquire();
            NL_reconfig_data_format(cb_const, cb_corr);
            NL_matmul_init(cb_corr, cb_const, 0);
            NL_matmul_tiles(cb_corr, cb_const, 1, K_ONES, 0);
            NL_matmul_tiles(cb_corr, cb_const, 0, K_ONES, 1);
            if constexpr (EXP_KLNX3) {  // row sums of the parts (rows 0..11) -> rows 0..3, split again into 3 parts
                MATH((mqa_sfpu::round_bf16_init()));
                MATH((mqa_sfpu::split3_rows_tile<2, true>(0)));
                MATH((mqa_sfpu::split3_rows_tile<2, true>(1)));
            } else if constexpr (EXP_KLNX) {  // the row sums (rows 0..7): hi, lo into rows 8..15 (zero: rows 8.. of X are)
                MATH((mqa_sfpu::round_bf16_init()));
                MATH((mqa_sfpu::split_rows_tile<4, 4>(0)));
                MATH((mqa_sfpu::split_rows_tile<4, 4>(1)));
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_p, 0);
            NL_pack_tile(1, cb_p, 1);
            NL_tile_regs_release();
            NL_cb_push_back(cb_p, 2);
            NL_cb_pop_front(cb_corr, 2);
            NL_cb_wait_front(cb_p, 2);
            NL_tile_regs_acquire();
            NL_reconfig_data_format(cb_p, cb_const);
            NL_matmul_init(cb_const, cb_p, 0);
            NL_matmul_tiles(cb_const, cb_p, K_ONES, 0, 0);
            NL_matmul_tiles(cb_const, cb_p, K_ONES, 1, 1);
            NL_binop_with_scalar_tile_init();
            NL_mul_unary_tile(0, F32_INV_128);  // mu
            NL_mul_unary_tile(1, F32_INV_128);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(0, 0, 2);
            NL_sub_binary_tile_init();
            NL_sub_binary_tile(1, 2, 1);
            NL_binop_with_scalar_tile_init();
            NL_add_unary_tile(1, F32_EPS);
            rsqrt_tile_init();
            rsqrt_tile(1);  // rstd
            NL_reconfig_data_format_srca(cb_x);
            NL_copy_init(cb_x);
            NL_copy_tile(cb_x, 1, 2);
            NL_sub_binary_tile_init();
            NL_sub_binary_tile(2, 0, 2);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(2, 1, 2);
            NL_reconfig_data_format_srca(cb_const);
            NL_copy_init(cb_const);
            NL_copy_tile(cb_const, K_KG, 3);
            NL_mul_binary_tile(2, 3, 2);
            NL_copy_init(cb_const);
            NL_copy_tile(cb_const, K_KB, 3);
            NL_add_binary_tile_init();
            NL_add_binary_tile(2, 3, 2);
            NL_round_bf16(2);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            if constexpr (EXP_KSPLIT) {  // kc is never the leader here (G > 1): its cb_cout is free until the combine
                NL_cb_reserve_back(cb_cout, COUT_PAGES);
                NL_pack_reconfig_data_format(cb_cout);
                NL_pack_tile(2, cb_cout, 0);
            } else {
                NL_pack_reconfig_data_format(cb_cout);  // the packer was last set for cb_p (fp32): kI went out as fp32
                NL_pack_tile(2, cb_cout, 4);
            }
            NL_tile_regs_release();
            NL_cb_pop_front(cb_p, 2);
            if constexpr (EXP_KSPLIT) {
                NL_cb_push_back(cb_cout, COUT_PAGES);
            }
        }
        if (g == 0 || kc) {
            NL_cb_pop_front(cb_x, 2);
        }
        if (!EXP_KSPLIT && g == 0) {
            NL_cb_push_back(cb_cout, COUT_PAGES);
        }
    }
    NL_cb_wait_front(cb_in, N_INX);
    tr.mark(1);

    // ---- owner: patch the last key group's tiles: old * keep + new
    if (owner) {
        NL_cb_wait_front(cb_kold, 4);
        NL_cb_reserve_back(cb_patched, 4);
        NL_reconfig_data_format(cb_kold, cb_in);
        NL_pack_reconfig_data_format(cb_patched);
        for (uint32_t k = 0; k < 4; ++k) {
            mul_init(cb_kold, cb_in);
            NL_tile_regs_acquire();
            mul_tiles(cb_kold, cb_in, k, I_KEEP, 0);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in, I_KNEW + k, 0);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_patched, k);
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_patched, 4);
        NL_cb_pop_front(cb_kold, 4);
    }

    if (!dense && npush > 0) {
        // ---- q placements: qsel[m*4+k] = P_m x Qt_k (HiFi2 is exact: P_m is 0/1), 4 tiles per DST round
        NL_reconfig_data_format(cb_in, cb_const);
        NL_pack_reconfig_data_format(cb_qsel);
        matmul_init_hf2(cb_const, cb_in, 0);
        NL_cb_reserve_back(cb_qsel, 32);
        for (uint32_t m = 0; m < 8; ++m) {
            NL_tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                matmul_tiles_hf2(cb_const, cb_in, K_P0 + m, I_QT + k, k);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                NL_pack_tile(k, cb_qsel, m * 4 + k);
            }
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_qsel, 32);
        // ---- Wrow = Wt x Pall^T (row 0: w at cols 4m+h), Wsel_r = C_r * bcast_rows(Wrow)
        NL_reconfig_data_format(cb_const, cb_in);
        NL_pack_reconfig_data_format(cb_tmp);
        NL_matmul_init(cb_in, cb_const, 1);
        NL_cb_reserve_back(cb_tmp, 2);  // whole CB (2 tiles), so later 2-tile uses do not straddle the wrap
        NL_tile_regs_acquire();
        NL_matmul_tiles(cb_in, cb_const, I_WT, K_PALL, 0);
        if constexpr (EXP_SEL24) {
            NL_matmul_tiles(cb_in, cb_const, I_WLO, K_PALL, 1);
        }
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_tmp, 0);
        if constexpr (EXP_SEL24) {
            NL_pack_tile(1, cb_tmp, 1);
        }
        NL_tile_regs_release();
        NL_cb_push_back(cb_tmp, 2);
        NL_cb_wait_front(cb_tmp, 2);
        NL_reconfig_data_format(cb_const, cb_tmp);
        NL_pack_reconfig_data_format(cb_wsel);
        mul_bcast_rows_init(cb_const, cb_tmp);
        NL_cb_reserve_back(cb_wsel, WSELP);
        for (uint32_t r = 0; r < WSELP; ++r) {  // sel24: pages 4..7 from Wrow's lo half (cb_tmp tile 1)
            NL_tile_regs_acquire();
            mul_tiles_bcast_rows(cb_const, cb_tmp, K_C0 + (r & 3), r >> 2, 0);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_wsel, r);
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_wsel, WSELP);
        NL_cb_pop_front(cb_tmp, 2);
        NL_cb_wait_front(cb_qsel, 32);
        NL_cb_wait_front(cb_wsel, WSELP);
        tr.mark(2);

        // ---- scores: per 32 key groups one fp32 tile [group x key]
        const uint32_t ntiles = (ngroups + 31) / 32;
        uint32_t pi = 0;
        for (uint32_t b = 0; b < ntiles; ++b) {
            const uint32_t nr = (b + 1 == ntiles) ? (npush - b * 4) : 4;  // S_r tiles in this block
            // cb_relu pages: sel24 packs hi, lo per S_r tile (the packer writes in order: hi_r at 2 r, lo_r at 2 r + 1)
            constexpr uint32_t RP = EXP_SEL24 ? 8 : 4;
            NL_cb_reserve_back(cb_relu, RP);
            for (uint32_t r = 0; r < nr; ++r, ++pi) {
                NL_reconfig_data_format(cb_kidx, cb_qsel);
                NL_pack_reconfig_data_format(cb_relu);
                NL_matmul_init(cb_qsel, cb_kidx, 1);
                NL_tile_regs_acquire();
                for (uint32_t hh = 0; hh < KH; ++hh) {  // KH sub-pushes of KG groups (KT tiles)
                    NL_cb_wait_front(cb_kidx, KT);
                    for (uint32_t mm = 0; mm < KG; ++mm) {
                        const uint32_t m = hh * KG + mm;
                        for (uint32_t k = 0; k < 4; ++k) {
                            NL_matmul_tiles(cb_qsel, cb_kidx, m * 4 + k, mm * 4 + k, 0);
                        }
                    }
                    NL_cb_pop_front(cb_kidx, KT);
                }
                relu_tile_init();
                relu_tile(0);
                if constexpr (EXP_SEL24) {
                    MATH((mqa_sfpu::round_bf16_init()));
                    MATH((mqa_sfpu::split_tf32_tile(0)));
                }
                NL_tile_regs_commit();
                NL_tile_regs_wait();
                NL_pack_tile(0, cb_relu, EXP_SEL24 ? 2 * r : r);
                if constexpr (EXP_SEL24) {
                    NL_pack_tile(1, cb_relu, 2 * r + 1);
                }
                NL_tile_regs_release();
            }
            NL_cb_push_back(cb_relu, RP);
            NL_cb_wait_front(cb_relu, RP);
            NL_reconfig_data_format(cb_relu, cb_wsel);
            NL_pack_reconfig_data_format(cb_scores);
            NL_matmul_init(cb_wsel, cb_relu, 0);
            NL_cb_reserve_back(cb_scores, 1);
            NL_tile_regs_acquire();
            for (uint32_t r = 0; r < nr; ++r) {
                if constexpr (EXP_SEL24) {  // w_hi r_hi + w_hi r_lo + w_lo r_hi
                    NL_matmul_tiles(cb_wsel, cb_relu, r, 2 * r, 0);
                    NL_matmul_tiles(cb_wsel, cb_relu, r, 2 * r + 1, 0);
                    NL_matmul_tiles(cb_wsel, cb_relu, 4 + r, 2 * r, 0);
                } else {
                    NL_matmul_tiles(cb_wsel, cb_relu, r, r, 0);
                }
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_scores, 0);
            NL_tile_regs_release();
            NL_cb_push_back(cb_scores, 1);
            NL_cb_pop_front(cb_relu, RP);
        }
        NL_cb_pop_front(cb_qsel, 32);
        NL_cb_pop_front(cb_wsel, WSELP);
    }
    tr.mark(3);

    // ---- attention over the selected rows (online softmax), 32 rows per chunk
    {  // q rows -> tiles (the 1/16 scale is applied to the scores), while the selection runs (NCRISC always lands q)
        NL_cb_wait_front(cb_qrm, N_QA);
        NL_reconfig_data_format_srca(cb_qrm);
        NL_pack_reconfig_data_format(cb_qa);
        tilize_init(cb_qrm, N_QA, cb_qa);
        NL_cb_reserve_back(cb_qa, N_QA);
        tilize_block(cb_qrm, N_QA, cb_qa);
        NL_cb_push_back(cb_qa, N_QA);
        tilize_uninit(cb_qrm, cb_qa);
        NL_cb_pop_front(cb_qrm, N_QA);
        NL_cb_wait_front(cb_qa, N_QA);
    }
    NL_cb_wait_front(cb_amask, 1);
    const uint32_t nchunk = read_tile_value(cb_amask, 0, M2_NCHUNK);
    const uint32_t lastvalid = read_tile_value(cb_amask, 0, M2_LASTVALID);
    NL_cb_pop_front(cb_amask, 1);
    // passes of up to 2 chunks (64 keys): one softmax update and one set of op inits per pass
    for (uint32_t c0 = 0; c0 < nchunk; c0 += 2) {
        const bool first = (c0 == 0);
        const uint32_t n = (nchunk - c0) < 2 ? (nchunk - c0) : 2;
        // tilize [32 rows x 512] per chunk i -> K tiles 16 i + 0..7, V tiles 16 i + 8..15
        NL_reconfig_data_format_srca(cb_kvrm);
        NL_pack_reconfig_data_format(cb_kv);
        tilize_init(cb_kvrm, 16, cb_kv);
        for (uint32_t i = 0; i < n; ++i) {
            NL_cb_wait_front(cb_kvrm, 16);
            NL_cb_reserve_back(cb_kv, 16);
            tilize_block(cb_kvrm, 16, cb_kv);
            NL_cb_push_back(cb_kv, 16);
            NL_cb_pop_front(cb_kvrm, 16);
        }
        tilize_uninit(cb_kvrm, cb_kv);
        NL_cb_wait_front(cb_kv, 16 * n);
        tr.mark(0x50);
        // S_i = Qa K_i^T (+ mask) x 1/16, as hi = tf32(S_i) (tile 2i: the max reduce reads it exactly) and
        // lo = S_i - hi (tile 2i + 1): the FPU's tf32 operands then lose nothing of S. (pack_tile packs in order:
        // its tile index is ignored unless out_of_order_output.)
        NL_reconfig_data_format(cb_kv, cb_qa);
        NL_pack_reconfig_data_format(cb_s);
        NL_cb_reserve_back(cb_s, 2 * n);
        for (uint32_t i = 0; i < n; ++i) {
            NL_reconfig_data_format(cb_kv, cb_qa);
            NL_matmul_init(cb_qa, cb_kv, 1);
            NL_tile_regs_acquire();
            for (uint32_t k = 0; k < 8; ++k) {
                NL_matmul_tiles(cb_qa, cb_kv, k, 16 * i + k, 0);
            }
            tr.mark(0x56);
            const bool masked = (c0 + i + 1 == nchunk) && lastvalid < 32;
            if (masked) {  // + mask (0 / -1e30) on the SFPU: an FPU add would truncate S to tf32 (dest -> srcA)
                NL_cb_wait_front(cb_amask, 1);
                tr.mark(0x57);
                NL_reconfig_data_format_srca(cb_amask);
                NL_copy_init(cb_amask);
                NL_copy_tile(cb_amask, 0, 1);
                NL_add_binary_tile_init();
                NL_add_binary_tile(0, 1, 0);
            }
            NL_binop_with_scalar_tile_init();
            NL_mul_unary_tile(0, 0x3D800000u);  // x 1/16 = head_dim^-0.5 (exact)
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            MATH((ncf_sfpu::round_srcb_init()));
            MATH((ncf_sfpu::round_tf32_tile(1)));
            NL_sub_binary_tile_init();
            NL_sub_binary_tile(0, 1, 0);
            tr.mark(0x58);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(1, cb_s, 2 * i);
            NL_pack_tile(0, cb_s, 2 * i + 1);
            NL_tile_regs_release();
            if (masked) {
                NL_cb_pop_front(cb_amask, 1);
            }
        }
        NL_cb_push_back(cb_s, 2 * n);
        NL_cb_wait_front(cb_s, 2 * n);
        tr.mark(0x51);
        // cm = rowmax(S)
        NL_reconfig_data_format(cb_s, cb_const);
        NL_pack_reconfig_data_format(cb_cm);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_const, cb_cm);
        NL_cb_reserve_back(cb_cm, 1);
        NL_tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_const, 2 * i, K_ONES, 0);
        }
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_cm, 0);
        NL_tile_regs_release();
        reduce_uninit();
        NL_cb_push_back(cb_cm, 1);
        NL_cb_wait_front(cb_cm, 1);
        // m_new = max(m, cm); corr = exp(m - m_new)
        NL_cb_reserve_back(cb_m, 1);
        if (first) {
            NL_reconfig_data_format_srca(cb_cm);
            NL_pack_reconfig_data_format(cb_m);
            NL_copy_init(cb_cm);
            NL_tile_regs_acquire();
            NL_copy_tile(cb_cm, 0, 0);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_m, 0);
            NL_tile_regs_release();
            NL_cb_push_back(cb_m, 1);
        } else {
            // in DST: d1 = max(m_old, cm) (new max), d0 = exp(m_old - d1) (correction); cb_m front = old max.
            // (Only tile index 0 of cb_m is read: LLK tile indices past the front do not wrap at the CB end.)
            NL_reconfig_data_format_srca(cb_m);
            NL_pack_reconfig_data_format(cb_m);
            NL_cb_reserve_back(cb_corr, 1);
            NL_copy_init(cb_m);
            NL_tile_regs_acquire();
            NL_copy_tile(cb_m, 0, 0);
            NL_copy_init(cb_cm);
            NL_copy_tile(cb_cm, 0, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 1);
            NL_sub_binary_tile_init();
            NL_sub_binary_tile(0, 1, 0);
            NL_exp_tile_init();
            NL_exp_tile(0);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(1, cb_m, 0);
            NL_pack_reconfig_data_format(cb_corr);
            NL_pack_tile(0, cb_corr, 0);
            NL_tile_regs_release();
            NL_cb_push_back(cb_m, 1);
            NL_cb_push_back(cb_corr, 1);
            NL_cb_pop_front(cb_m, 1);  // drop old max
        }
        NL_cb_pop_front(cb_cm, 1);
        NL_cb_wait_front(cb_m, 1);
        tr.mark(0x52);
        // P = exp((hi - m) + lo): hi - m exact on the FPU (both tf32), lo added on the SFPU. (S - m from a plain fp32 S
        // truncated S to tf32 first: a per-key error of |S| 2^-10 in the exponent, visible as a 1e-3 gain scatter when
        // few keys carry the weight.)
        NL_pack_reconfig_data_format(cb_p);
        NL_cb_reserve_back(cb_p, n);
        for (uint32_t i = 0; i < n; ++i) {
            NL_tile_regs_acquire();
            NL_reconfig_data_format(cb_s, cb_m);
            sub_bcast_cols_init(cb_s, cb_m);
            sub_tiles_bcast_cols(cb_s, cb_m, 2 * i, 0, 0);
            NL_reconfig_data_format_srca(cb_s);
            NL_copy_init(cb_s);
            NL_copy_tile(cb_s, 2 * i + 1, 1);
            NL_add_binary_tile_init();
            NL_add_binary_tile(0, 1, 0);
            NL_exp_tile_init();
            NL_exp_tile(0);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_p, i);
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_p, n);
        NL_cb_pop_front(cb_s, 2 * n);
        NL_cb_wait_front(cb_p, n);
        tr.mark(0x53);
        // l = l * corr + P x ONES: the same P operand (srcB) as in P V, so numerator and denominator see identical
        // probabilities; l comes out replicated over the 32 columns
        NL_reconfig_data_format(cb_const, cb_p);
        NL_pack_reconfig_data_format(cb_l);
        NL_cb_reserve_back(cb_l, 1);
        NL_matmul_init(cb_p, cb_const, 0);
        NL_tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            NL_matmul_tiles(cb_p, cb_const, i, K_ONES, 0);
        }
        if (!first) {
            NL_cb_wait_front(cb_corr, 1);
            NL_reconfig_data_format(cb_l, cb_corr);
            mul_bcast_cols_init(cb_l, cb_corr, true);
            mul_tiles_bcast_cols(cb_l, cb_corr, 0, 0, 0);
        }
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_l, 0);
        NL_tile_regs_release();
        NL_cb_push_back(cb_l, 1);
        if (!first) {
            NL_cb_pop_front(cb_l, 1);
        }
        tr.mark(0x54);
        // O = O * corr + P V
        NL_reconfig_data_format(cb_kv, cb_p);
        NL_pack_reconfig_data_format(cb_o);
        NL_cb_reserve_back(cb_o, 8);
        NL_matmul_init(cb_p, cb_kv, 0);
        for (uint32_t d = 0; d < 8; ++d) {
            if (!first && d) {
                NL_matmul_init(cb_p, cb_kv, 0);  // after the previous tile's bcast multiply
            }
            NL_tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                NL_matmul_tiles(cb_p, cb_kv, i, 16 * i + 8 + d, 0);
            }
            if (!first) {
                NL_reconfig_data_format(cb_o, cb_corr);
                mul_bcast_cols_init(cb_o, cb_corr, true);
                mul_tiles_bcast_cols(cb_o, cb_corr, d, 0, 0);
                NL_reconfig_data_format(cb_kv, cb_p);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_o, d);
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_o, 8);
        if (!first) {
            NL_cb_pop_front(cb_o, 8);
            NL_cb_pop_front(cb_corr, 1);
        }
        NL_cb_pop_front(cb_p, n);
        NL_cb_pop_front(cb_kv, 16 * n);
        NL_cb_wait_front(cb_o, 8);
        NL_cb_wait_front(cb_l, 1);
        tr.mark(0x55);
    }
    tr.mark(4);
    if (nchunk) {
        // row maxima to BRISC (the combiners scale the partials to the group max)
        NL_cb_reserve_back(cb_mx, 1);
        NL_reconfig_data_format_srca(cb_m);
        NL_pack_reconfig_data_format(cb_mx);
        NL_copy_init(cb_m);
        NL_tile_regs_acquire();
        NL_copy_tile(cb_m, 0, 0);
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_mx, 0);
        NL_tile_regs_release();
        NL_cb_push_back(cb_mx, 1);
        NL_cb_pop_front(cb_m, 1);
        if constexpr (EXP_LSCALE) {
        // O_k (8 tiles) and l as bf16 tiles (BRISC sends their head rows as tile faces). l goes out rounded (l~), and
        // O is scaled by l~ / l first, so that the combiners' (sum W O) / (sum W l) uses one consistent l: with O and
        // l rounded independently a core's output was off by l's rounding, up to 2^-8 per head (gain 0.996 when one
        // core held all keys)
        NL_pack_reconfig_data_format(cb_ofin);
        NL_cb_reserve_back(cb_ofin, 9);
        for (uint32_t d0 = 0; d0 < 9; d0 += 3) {  // 3 tiles + the factor per DST round (fp32 DST, half sync)
            const uint32_t nd = (9 - d0) < 3 ? (9 - d0) : 3;
            NL_tile_regs_acquire();
            // dst 3 = l~ / l (l is replicated over the columns: an elementwise factor per row)
            NL_reconfig_data_format_srca(cb_l);
            NL_copy_init(cb_l);
            NL_copy_tile(cb_l, 0, 3);
            NL_copy_tile(cb_l, 0, 2);
            NL_round_bf16_rows16(2);
            recip_tile_init();
            recip_tile(3);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(2, 3, 3);
            NL_reconfig_data_format_srca(cb_o);
            NL_copy_init(cb_o);
            for (uint32_t j = 0; j < nd; ++j) {
                const uint32_t d = d0 + j;
                if (d < 8) {
                    NL_copy_tile(cb_o, d, j);
                } else {
                    NL_reconfig_data_format_srca(cb_l);
                    NL_copy_init(cb_l);
                    NL_copy_tile(cb_l, 0, j);
                }
            }
            NL_mul_binary_tile_init();
            for (uint32_t j = 0; j < nd; ++j) {
                if (d0 + j < 8) {
                    NL_mul_binary_tile(j, 3, j);
                }
            }
            for (uint32_t j = 0; j < nd; ++j) {
                NL_round_bf16_rows16(j);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            for (uint32_t j = 0; j < nd; ++j) {
                NL_pack_tile(j, cb_ofin, d0 + j);
            }
            NL_tile_regs_release();
        }
        } else {
        // O_k (8 tiles) and l as bf16 tiles (BRISC sends their head rows as tile faces)
        NL_reconfig_data_format_srca(cb_o);  // cb_o, cb_l: fp32
        NL_pack_reconfig_data_format(cb_ofin);
        NL_copy_init(cb_o);
        NL_cb_reserve_back(cb_ofin, 9);
        for (uint32_t d0 = 0; d0 < 9; d0 += 4) {  // 4 tiles per DST round (fp32 DST, half sync)
            const uint32_t nd = (9 - d0) < 4 ? (9 - d0) : 4;
            NL_tile_regs_acquire();
            for (uint32_t j = 0; j < nd; ++j) {
                const uint32_t d = d0 + j;
                if (d < 8) {
                    NL_copy_tile(cb_o, d, j);
                } else {
                    NL_reconfig_data_format_srca(cb_l);
                    NL_copy_init(cb_l);
                    NL_copy_tile(cb_l, 0, j);
                }
                NL_round_bf16_rows16(j);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            for (uint32_t j = 0; j < nd; ++j) {
                NL_pack_tile(j, cb_ofin, d0 + j);
            }
            NL_tile_regs_release();
        }
        }
        NL_cb_push_back(cb_ofin, 9);
        NL_cb_pop_front(cb_o, 8);
        NL_cb_pop_front(cb_l, 1);
    }
    tr.mark(5);

    // ---- combiner: o_k = (Sel16 x O-stack) / (Sel16 x l-stack); the leader (d tile 0) also hands BRISC the chip l
    const uint32_t my_ndt = (g < 8) ? ((8 - g + G - 1) / G) : 0;
    if (my_ndt) {
        {
            // R = column max of the A tiles (row r: m of core r | m of core r+1; padding -3.4e38): row 0 holds R_h
            // in columns h and 16 + h (tf32-exact: the row maxima are FPU max-reduce outputs). R -> BRISC (ML)
            NL_cb_wait_front(cb_M, NA);
            NL_reconfig_data_format(cb_M, cb_const);
            NL_pack_reconfig_data_format(cb_tmp);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_M, cb_const, cb_tmp);
            NL_cb_reserve_back(cb_tmp, 1);
            NL_cb_reserve_back(cb_mx, 1);
            NL_tile_regs_acquire();
            for (uint32_t i = 0; i < NA; ++i) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_COL>(cb_M, cb_const, i, K_ONES, 0);
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_tile(0, cb_tmp, 0);
            NL_pack_reconfig_data_format(cb_mx);
            NL_pack_tile(0, cb_mx, 0);
            NL_tile_regs_release();
            reduce_uninit();
            NL_cb_push_back(cb_tmp, 1);
            NL_cb_push_back(cb_mx, 1);
            NL_cb_wait_front(cb_tmp, 1);
            // W = exp(A - bcast_rows(R)) -> cb_relu (8 pages, drained in 4s: tiles 0, 1 do not wrap)
            NL_reconfig_data_format(cb_M, cb_tmp);
            NL_pack_reconfig_data_format(cb_relu);
            NL_cb_reserve_back(cb_relu, NA);
            for (uint32_t i = 0; i < NA; ++i) {
                sub_bcast_rows_init(cb_M, cb_tmp);
                NL_tile_regs_acquire();
                sub_tiles_bcast_rows(cb_M, cb_tmp, i, 0, 0);
                NL_exp_tile_init();
                NL_exp_tile(0);
                if constexpr (EXP_OUTW) {  // W to the nearest bf16 once: the selection tiles are exact copies of it
                    NL_round_bf16(0);
                }
                NL_tile_regs_commit();
                NL_tile_regs_wait();
                NL_pack_tile(0, cb_relu, i);
                NL_tile_regs_release();
            }
            NL_cb_push_back(cb_relu, NA);
            NL_cb_pop_front(cb_tmp, 1);
            NL_cb_pop_front(cb_M, NA);
            NL_cb_wait_front(cb_relu, NA);
            // weighted selection tile rt = Sel16 (x) bcast(row 2 rt of W)
            NL_reconfig_data_format(cb_const, cb_relu);
            NL_pack_reconfig_data_format(cb_wsc);
            // W is rounded to the nearest bf16 before the bf16 pack: truncated, every weight below the max (1) came
            // out up to 2^-7 low, shifting the mix toward the dominant cores (gain +1e-3 at t = 40)
            NL_cb_reserve_back(cb_wsc, RT);
            for (uint32_t r0 = 0; r0 < RT; r0 += 4) {  // 4 tiles per DST round
                const uint32_t nr = (RT - r0) < 4 ? (RT - r0) : 4;
                mul_bcast_rows_init(cb_const, cb_relu);
                NL_tile_regs_acquire();
                for (uint32_t j = 0; j < nr; ++j) {
                    const uint32_t rt = r0 + j;
                    mul_tiles_bcast_rows(cb_const, cb_relu, K_SEL16, (2 * rt) >> 5, j, (2 * rt) & 31);
                }
                if constexpr (!EXP_OUTW) {
                    for (uint32_t j = 0; j < nr; ++j) {
                        NL_round_bf16(j);
                    }
                }
                NL_tile_regs_commit();
                NL_tile_regs_wait();
                for (uint32_t j = 0; j < nr; ++j) {
                    NL_pack_tile(j, cb_wsc, r0 + j);
                }
                NL_tile_regs_release();
            }
            NL_cb_push_back(cb_wsc, RT);
            NL_cb_pop_front(cb_relu, NA);
            tr.mark(0x40);
        }
        NL_cb_wait_front(cb_stackrm, my_ndt * RT * 2);  // tile pairs (O | l), written by the cores as faces
        tr.mark(0x41);
        NL_cb_wait_front(cb_wsc, RT);
        tr.mark(0x42);
        NL_cb_reserve_back(cb_cout, my_ndt);
        for (uint32_t kk = 0; kk < my_ndt; ++kk) {
            // dst0 = sum_rt W x O_rt ; dst1 = sum_rt W x l_rt (l replicated over the columns; the leader's d tile 0
            // also keeps it in dst2: the chip l for the mesh combine). o = dst0 / dst1 in fp32 on the SFPU, rounded to
            // bf16 before the pack (the packer truncates; truncated, o was 2^-9 low on average)
            const bool give_l = (g == 0 && kk == 0);
            NL_reconfig_data_format(cb_stackrm, cb_wsc);
            NL_matmul_init(cb_wsc, cb_stackrm, 0);
            NL_tile_regs_acquire();
            for (uint32_t rt = 0; rt < RT; ++rt) {
                NL_matmul_tiles(cb_wsc, cb_stackrm, rt, (kk * RT + rt) * 2, 0);
                NL_matmul_tiles(cb_wsc, cb_stackrm, rt, (kk * RT + rt) * 2 + 1, 1);
                if (give_l) {
                    NL_matmul_tiles(cb_wsc, cb_stackrm, rt, (kk * RT + rt) * 2 + 1, 2);
                }
            }
            recip_tile_init();
            recip_tile(1);
            NL_mul_binary_tile_init();
            NL_mul_binary_tile(0, 1, 0);
            NL_round_bf16_rows16(0);
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            NL_pack_reconfig_data_format(cb_cout);
            NL_pack_tile(0, cb_cout, kk);
            if (give_l) {
                NL_cb_reserve_back(cb_mx, 1);
                NL_pack_reconfig_data_format(cb_mx);
                NL_pack_tile(2, cb_mx, 0);
                NL_cb_push_back(cb_mx, 1);
            }
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_cout, my_ndt);
        NL_cb_pop_front(cb_stackrm, my_ndt * RT * 2);
        NL_cb_pop_front(cb_wsc, RT);
    }
    tr.mark(6);

    // ---- leader: mesh combine of this chip's 4 heads over the chips' partials (rows r = 4c + h)
    //      w_r = l_c exp(M_c - M); out_k = (U x o_k) / (U x ONES) with U[h, r] = w_r (r % 4 == h)
    //      (MCOMB: every combiner, for its d tiles k = g + j G)
    if (EXP_MCOMB ? (my_ndt != 0) : (g == 0)) {
        NL_cb_wait_front(cb_M, 3);
        // wT (row 0) = exp(M_c - M) l_c: the subtract on the FPU (tf32-exact operands: FPU max-reduce outputs), exp
        // and the product with l in fp32 on the SFPU
        NL_reconfig_data_format(cb_M, cb_M);
        NL_pack_reconfig_data_format(cb_cm);
        sub_init(cb_M, cb_M);
        NL_cb_reserve_back(cb_cm, 1);
        NL_tile_regs_acquire();
        sub_tiles(cb_M, cb_M, 0, 1, 0);
        NL_exp_tile_init();
        NL_exp_tile(0);
        NL_copy_init(cb_M);
        NL_copy_tile(cb_M, 2, 1);
        NL_mul_binary_tile_init();
        NL_mul_binary_tile(0, 1, 0);
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_cm, 0);
        NL_tile_regs_release();
        NL_cb_push_back(cb_cm, 1);
        NL_cb_pop_front(cb_M, 3);
        NL_cb_wait_front(cb_cm, 1);
        // U = Sel4 (x) bcast_rows(wT): U[h, r] = w_r if r % 4 == h, rounded to bf16 (the FPU multiplies it exactly;
        // numerator U x o_k and denominator U x ONES use the same rounded weights, so the normalization is exact)
        NL_reconfig_data_format(cb_const, cb_cm);
        NL_pack_reconfig_data_format(cb_m);
        mul_bcast_rows_init(cb_const, cb_cm);
        NL_cb_reserve_back(cb_m, 1);
        NL_tile_regs_acquire();
        mul_tiles_bcast_rows(cb_const, cb_cm, K_SEL4, 0, 0);
        NL_round_bf16_rows16(0);
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_m, 0);
        NL_tile_regs_release();
        NL_cb_push_back(cb_m, 1);
        NL_cb_pop_front(cb_cm, 1);
        NL_cb_wait_front(cb_m, 1);
        // tilize the landing rows (9 tiles wide; tile 8 holds M, l: unused)
        NL_cb_wait_front(cb_land, LPAGES);
        NL_reconfig_data_format_srca(cb_land);
        NL_pack_reconfig_data_format(cb_stack);
        tilize_init(cb_land, LPAGES, cb_stack);
        NL_cb_reserve_back(cb_stack, LPAGES);
        tilize_block(cb_land, LPAGES, cb_stack);
        NL_cb_push_back(cb_stack, LPAGES);
        tilize_uninit(cb_land, cb_stack);
        NL_cb_pop_front(cb_land, LPAGES);
        NL_cb_wait_front(cb_stack, LPAGES);
        // out_k = (U x o_k) / (U x ONES) in fp32 on the SFPU, rounded to the 1+6 mantissa bits the wo matvec
        // multiplies (LoFi srcB)
        // 1 / (U x ONES) once (the same for every d tile) -> cb_cm
        NL_reconfig_data_format(cb_const, cb_m);
        NL_pack_reconfig_data_format(cb_cm);
        NL_matmul_init(cb_m, cb_const, 0);
        NL_cb_reserve_back(cb_cm, 1);
        NL_tile_regs_acquire();
        NL_matmul_tiles(cb_m, cb_const, 0, K_ONES, 0);
        recip_tile_init();
        recip_tile(0);
        MATH((ncf_sfpu::round_srcb_init()));
        MATH((ncf_sfpu::round_tf32_tile(0)));  // srcA keeps tf32 (truncating): round first, so the unpack is exact
        NL_tile_regs_commit();
        NL_tile_regs_wait();
        NL_pack_tile(0, cb_cm, 0);
        NL_tile_regs_release();
        NL_cb_push_back(cb_cm, 1);
        NL_cb_wait_front(cb_cm, 1);
        const uint32_t nout = EXP_MCOMB ? my_ndt : 8;
        NL_cb_reserve_back(cb_cout, nout);
        NL_pack_reconfig_data_format(cb_cout);
        for (uint32_t k0 = 0; k0 < nout; k0 += 3) {  // 3 d tiles per DST round (+ the 1 / (U x ONES) tile)
            const uint32_t n = (nout - k0 < 3) ? nout - k0 : 3;
            NL_tile_regs_acquire();
            NL_reconfig_data_format(cb_stack, cb_m);
            NL_matmul_init(cb_m, cb_stack, 0);
            for (uint32_t j = 0; j < n; ++j) {
                NL_matmul_tiles(cb_m, cb_stack, 0, EXP_MCOMB ? g + (k0 + j) * G : k0 + j, j);
            }
            NL_reconfig_data_format_srca(cb_cm);
            NL_copy_init(cb_cm);
            NL_copy_tile(cb_cm, 0, 3);
            NL_mul_binary_tile_init();
            for (uint32_t j = 0; j < n; ++j) {
                NL_mul_binary_tile(j, 3, j);
            }
            MATH((ncf_sfpu::round_srcb_init()));
            for (uint32_t j = 0; j < n; ++j) {  // 1+6 bits via bf16, ties to even (see mqa_sfpu::round_r7_even)
                if constexpr (EXP_R7EVEN) {
                    MATH((mqa_sfpu::round_r7_even_rows16(j)));
                } else {
                    MATH((ncf_sfpu::round_srcb_tile(j)));
                }
            }
            NL_tile_regs_commit();
            NL_tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) {
                NL_pack_tile(j, cb_cout, k0 + j);
            }
            NL_tile_regs_release();
        }
        NL_cb_push_back(cb_cout, nout);
        NL_cb_pop_front(cb_cm, 1);
        NL_cb_pop_front(cb_stack, LPAGES);
        NL_cb_pop_front(cb_m, 1);
    }
    NL_cb_pop_front(cb_in, N_INX);
    NL_cb_pop_front(cb_const, N_CONST);
    tr.mark(7);
#endif
}
