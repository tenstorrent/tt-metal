// The verify pass (tt/spec): up to 8 consecutive positions of one user, the rows of a pass. Made from the 16-user program (u.hpp, commit
// 46646cb): the same items, table, stages and L1 map; a row takes the place of a user, and the kernels say "user" for it.
// Activations are tiles of 8 rows x 32 values ("row tiles": 512 B bf16, 1 KB fp32), faces of 8 x 16. Matmuls take and give them as such. Steps
// value by value treat a row tile as ONE 16x16 face (rows 0-7: values 0-15 of the rows, rows 8-15: values 16-31), so two of them in a
// row are a 16x32 tile, four a full one. Constants from the host keep tiles of 16 rows (N32: 2 KB fp32).
#pragma once
#include <cstdint>
namespace sv {
enum Kind : uint32_t { SWA = 0, DSA = 1, MOE = 2, DENSE = 3, START = 4, ENG = 5, HEAD = 6, FSTART = 7, FUSE = 8, FATT = 9, FMLP = 10, FHEAD = 11, FNORM = 12, FCHAIN = 13 };
// F..: the drafter (DFly2.1, ref/dfly.py), a second program made from the same sources with DFLY defined. Its items follow the pass's in one table and
// go on with the same counters, so both work on one L1 image. Its plain residual is a boundary with one stream: x + u o w, then k x n (s_user_c.cpp).
// Rows 0-3: the anchor and three mask tokens at p.. p + 3. FSTART: accepts, embeddings; row 5 = the target's last hidden state at p - 1.
// FUSE: eh_proj, gates. FHEAD: the target's LM head. FNORM: hidden_norm. FCHAIN: a draft after the other
constexpr bool is_start(uint32_t kind) { return kind == START || kind == FSTART || kind == FNORM; }  // the streams are new
constexpr bool is_head(uint32_t kind) { return kind == HEAD || kind == FHEAD || kind == FCHAIN; }    // no boundary behind it
constexpr bool is_sparse(uint32_t kind) { return kind == DSA || kind == FATT; }
#ifdef DFLY
constexpr bool IS_DFLY = true;  // the pass's own items are not compiled into the drafter's kernels
#else
constexpr bool IS_DFLY = false;
#endif
constexpr uint32_t FROWS = 4, FHID = 5, MASK_ID = 120009, NATT = 47;  // NATT: attention layers, 42 of the target
constexpr uint32_t U = 8, WS = 32, OWN = 32, LANES = 2, TOPK = 16, H16 = 512, H32 = 1024, N32 = 2048, T32 = 4096;
constexpr uint32_t LATO = 16, EXO = 24;  // owners of the latents (12) and routing scores (4), one tile each; of the experts' sum, two tiles each
enum Arg : uint32_t { A_BASE, A_MBOX, A_ITEMS, A_TABLE, A_CHIP, A_HUB, A_LOGITS, A_ROPET, A_PLO, A_PHI, A_CONSTS };
#define U_ARGS                                                                                                          \
    const uint32_t B = get_common_arg_val<uint32_t>(sv::A_BASE), items = get_common_arg_val<uint32_t>(sv::A_ITEMS),       \
                   ntab = get_common_arg_val<uint32_t>(sv::A_TABLE), chip = get_common_arg_val<uint32_t>(sv::A_CHIP);     \
    (void)B; (void)items; (void)ntab; (void)chip;
constexpr uint32_t TABLE = 0x1000;  // 32 B per item, every core
// A launch's first entry: the pass begins at the table's start, the drafter behind the pass's items. Item numbers go on over all launches, and two passes may follow
// each other without a drafter between them, so the entry does not follow from the number
constexpr uint32_t first_entry(uint32_t items, uint32_t ntab) { return IS_DFLY ? ntab - items : 0; }
enum Tab : uint32_t { T_KIND, T_CONST, T_SUB, T_STATIC, T_BURSTS, T_EXPERTS, T_FLAGS, T_BIG };  // as in dec.hpp. BIG: see OEX

// semaphores (16 B apart): counters that only grow
constexpr uint32_t S_X = 0, S_SRC = 480, S_H = 496;                                                                      // all; hub's scratch
constexpr uint32_t S_Q = 16, S_PAIR = 32, S_OL = 48, S_GU = 64, S_MX = 80, S_ID = 96, S_MS = 112;                        // W
constexpr uint32_t S_K = 128, S_IN = 144, S_IN2 = 160, S_EI = 176, S_NX = 192, S_ITEM = 208;                             // owner
constexpr uint32_t S_SC = 288, S_G = 304, S_HALF = 208;                                                                                // user core
constexpr uint32_t S_TW = 224;                                                                                           // W: weights (multicast)
constexpr uint32_t S_XG = 144, S_WTS = 304, S_QIN = 32, S_IDS = 48, S_MSG = 64, S_KM = 320, S_BW = 336, S_LX = 352, S_BEST = 416;      // hub, LX and BEST: 4 chips (Q, MX, ID, TW, MS, K, SC, X, H are multicast: no other use of their addresses anywhere)
constexpr uint32_t S_KO = 144, S_KV = 48, S_QS = 64;                                                                                // W: o from the K cores; user core: the owners' parts of the token's latent
constexpr uint32_t S_KROT = 144, S_KQ = 160, S_KTOK = 176, S_KWIN = 192;                                                  // K cores; KWIN: set by the core itself
// sparse layers, one job per user: S_QF hub: users' query factors here (cleared by the hub); S_DO W: chips' sums, 4 a job; S_GO W and
// K cores: jobs that all 24 K cores have finished; S_KJ K core 0: the cores' reports of that, two a core
constexpr uint32_t S_QF = 240, S_DO = 240, S_GO = 256, S_KJ = 272;
constexpr uint32_t S_NONE = 0x240;  // every core: takes a multicast's flag that nobody waits for (never S_SRC itself: the hub's own copy of it comes late)
constexpr uint32_t STUCK = 0x200, STATE = 0x280, STAMPS = 0x400;
enum Who : uint32_t { DM0 = 0, DM1 = 1, TR = 2 };
constexpr uint32_t stamp_at(uint32_t who, uint32_t item, uint32_t k) { return STAMPS + who * 256 + (item & 3) * 64 + k * 4; }

// step header, multicast by START: words 0-15 feed and reload numbers, whether any user samples, then position [16] (-1: row not in use), slot [16]
constexpr uint32_t HDR = 0x700, H_FEED = 0, H_RELOAD = 1, H_NOISE = 2, H_ACC = 3, H_NEXT = 4, H_DRAFTS = 5, H_PREV = 6, H_PREV2 = 7, H_POS = 16, H_SLOT = 32, H_SEED0 = 48, H_SEED1 = 64, H_TOKEN = 80, HDR_BYTES = 384;
// H_ACC: the last row whose tokens were all right; H_NEXT: the drafter has prepared the next pass (its first token is that row's result);
// H_DRAFTS: how many it makes; 0: no drafter follows, the pass publishes its results itself. H_PREV: the token before row 0's; H_PREV2: the one before that,
// after FSTART. The drafter publishes one line for both programs, words: the two tokens before the anchor, anchor, 4 drafts (NONE: not made), then at
// L_ACC and L_POS the accepted row and the anchor's position mod 2^16. A row's engram rows belong to words i, i + 1, i + 2 (engram.cpp mode 3)
constexpr uint32_t L_ACC = 8, L_POS = 9;
// host -> hub, a page in DRAM that the hub reads to MBL: 0 reload number, 1 feed, 2 drafts, 3 limit (rows at or beyond this position are dropped; 0: none; read every pass), 4 the token before row 0's, then per user token, position, slot, 1/T, noise, seed (2 words), each [16]
constexpr uint32_t MB_RELOAD = 0, MB_FEED = 1, MB_DRAFTS = 2, MB_LIMIT = 3, MB_PREV = 4, MB_TOKEN = 16, MB_POS = 32, MB_SLOT = 48, MB_INVT = 64, MB_NOISE = 80, MB_SEED0 = 96, MB_SEED1 = 112, MB_WORDS = 128, MBL = 0xC00;

// Every core: targets of the hub's multicasts
constexpr uint32_t X = 0x2000;                               // 96 half tiles bf16
constexpr uint32_t MX = 0x1A000, Q = MX, OL = MX + 0x8000;   // latents of the MoE: 48 half tiles; attention: normed query 32. OL: W only
constexpr uint32_t SCORES = 0x26000, MS = 0x26000;           // 16 half tiles fp32; later in the item the experts' sum, 12 half tiles bf16
// the experts that some user needs: a bit per expert [16 words], before each word the number of bits below it [17 words, the last one: all].
// Rank k in this set: reader k % 4 of every bank takes it. Weights: fp32 [rank][user], at TW
constexpr uint32_t UNI = 0x2E000, UNI_BYTES = 144;
constexpr uint32_t K = 0x2E800;                              // per user 512 B: rows 0-3 u_i, rows 4-7 k_i, repeated over 16 columns
constexpr uint32_t ROPE = 0x30800, RT = 2048;                // 16x32 tiles [theta][cos, sin], 64 values per row: 4 pieces of 8 x 16
constexpr uint32_t PARM = 0x34800;                           // fp32 tile, a face each: 1/T, noise (0 or 1), seed 0, seed 1; rows = users
constexpr uint32_t PRIV = 0x35800;
// Engram rows: the host writes them to the hub only (EVR + g EVS: flag line, then the rows of 16 users; the same core and address as
// the one-user program's root, dec.hpp). The hub sends the rows of the layer at hand to every core at EVB and counts S_EV.
// END: the L1 buffers of both programs have the same size, so that they lie at the same address.
constexpr uint32_t EVR = 0x112000, EVS = 49216, HIGH = 0x142400, EVB = HIGH + 0x8000, S_EV = 0x900, END = EVR + 4 * EVS + 98304;

// W cores. Items reuse the same space; the io RISC has sent everything before the next item starts
constexpr uint32_t OOP = PRIV;                                                                               // 96 half tiles fp32 (192 KB)
// OEX: the experts' sum. Which experts a reader adds up depends on the other users, so the sum must not depend on the grouping:
// each expert's output x is rounded to multiples of 2^(m-23) as (x + T_BIG) - T_BIG, T_BIG = 1.5 x 2^m. All sums below 2^(m+1) are
// then exact. (Accumulating on top of T_BIG instead does not do: the packer rounds ties to even, so they depend on the sum so far.)
constexpr uint32_t OEX = PRIV, OSD = OEX + 48 * H32, OPR = OSD + 24 * H32, OGU = OPR + 16 * H32, OPO = OGU + 3 * H32;
constexpr uint32_t OEG = PRIV, OHD = PRIV, TEV = HIGH;                                                       // TEV: this chip's engram inputs, 12 half tiles bf16
constexpr uint32_t RINGS = PRIV + 96 * H32;
constexpr uint32_t GUIN = HIGH, TW = EVB;
constexpr uint32_t OKV = HIGH, OQB = OKV + 18 * H32, OG = OQB + 4 * H32, OV = OG + 4 * H32, QP = OV + 4 * H32, OQV = QP + 6 * H16, OQR = OQV + 8 * H16,
                   AO = OQR + 2 * H32, OQA = AO + 4 * H16;
// The query's norm is x w / rms(x). x w goes round as it is; 1 / rms(x) is one factor of all scores of a user, so it can come later:
// the sums of squares of the 32 W cores meet on the user core, the K core multiplies in the exponential.
// WQN: w, 32 values per attention layer; WQX: those of the layer at hand in four rows; OQS: sums of squares; OQN: x w, bf16
// WQN lasts from step to step, so it lies behind the engram rows and the experts' weights that every core receives at EVB
static_assert(OQA + H32 <= EVB + 3072 * 16);
constexpr uint32_t WQN = EVB + 3072 * 16, WQX = WQN + NATT * 128 + 128, OQS = WQX + N32, OQN = OQS + H32, W_END = OQN + H16;
// sparse layers: per user the chips' sums (d_map.h W_NUM, W_DEN), kv_a and index query as half tiles, the users' o one after the other. All is
// used before the output projection writes OOP. QF: rms factors of the queries, a row per user, comes with Q
constexpr uint32_t OSUM = PRIV, OSUM1 = 4352, DKV = OSUM + U * OSUM1, DIQ = DKV + 23 * H32, OLU = DIQ + 2 * H32, QF = SCORES;
static_assert(OLU + (U + 1) * 1024 <= PRIV + 96 * H32);  // the pack of the last user's o writes a whole tile
constexpr uint32_t OPD = HIGH, DGI = OPD + 8 * H32;                                                          // layer 0
constexpr uint32_t OBEST = HIGH, BESTW = OBEST + T32;                                                        // sampler
// owners: 96 hidden values = 3 half tiles j. IN [j][W core], IN2 [j][8 banks, up projection, 3 of zeros], P [2][chip][j]
// A packet between chips ends in 16 B whose first word is the item's number + 1: the same NoC write, so it lands last and tells
// that the packet is there. (A fabric packet with an atomic of its own runs at less than half the rate.) PST, P2ST: room for a
// packet of 3 and of 2 half tiles
constexpr uint32_t PST = 3 * H16 + 64, P2ST = 2 * H16 + 64, TAIL = 16;
constexpr uint32_t IN = PRIV, IN2 = IN + 3 * WS * H32, NB = 12, P = IN2 + 3 * NB * H32, P2 = P + 2 * 4 * PST, PO = P2 + 4 * P2ST, XO = PO + 0x1000;
constexpr uint32_t V = XO + 0x1000, VR = V + 6 * T32, WT = VR + 6 * T32, AH = WT + 6 * T32, SO = AH + T32;  // V [j]: a full tile, rows 4 u + stream
constexpr uint32_t CO = SO + 4 * T32, CO_BYTES = 0x4800;  // two items' constants: F 3 tiles, N 3 half tiles (rows 0-3 output norm, 4-7 next norm, 8-11 score bias)
constexpr uint32_t EI = CO + 2 * CO_BYTES, PE = EI + 5 * 3 * H32, ES = PE + 5 * 4 * PST, SV = ES + 9 * T32, ECO = SV + 4 * T32;  // engram layers
constexpr uint32_t ECO_BYTES = 6 * N32;  // per layer: j x [rows 0-3 nn, 4-7 scale gamma, 8-11 gamma, 12-15 b_4 / 4], j x [b_0..3 / 4]
// user cores
constexpr uint32_t GI = PRIV, GS = GI + WS * H16, UT = GS + T32, UO = UT + 4 * T32, TB = UO + T32, TO = TB + T32, TIDS = TO + T32, THALF = TIDS + 256, HCB = THALF + 512,
                   TBIAS = HCB + 128 * 64;
// attention: the token's latent and rotary part (fp32, 576 values in order), its cos and sin, the row the K core keeps (640 bf16), the latent norms
constexpr uint32_t LATS = 18, ULAT = TBIAS + 42 * 2048, UROT = ULAT + T32, UTOK = UROT + T32, UQS = UTOK + 2048, UQK = UQS + T32, LNW = UQK + T32, UW = LNW + 42 * 2048;  // UW: weights on their way, 16 B apart. UQS: sums of squares of the query [32], then zeros; UQK: log2(e) / 16 / rms
// K cores (s_k.hpp). A pass with more than 4 rows: core c serves row c. Up to 4 rows: cores c and c + 4 serve row c, half h the scores of
// units 8 h.. and the values 256 h.. of the output; they exchange exponentials and sums. The order of every sum is the same in both ways. Constants: KSINK exp(sink) of the 16 heads per attention layer, fp32. State: none, the rings are in DRAM
constexpr uint32_t KUNIT = 40960, KSLOT = 1040, KNQ = 20, KTOKEN = 1280;
constexpr uint32_t KTOK = PRIV, KSINK = KTOK + 0x800, KQ = KSINK + 0xC00, KP = KQ + KNQ * KSLOT, KSUM = KP + 16 * KSLOT, KT = KSUM + T32;
// the block of the sparse layers' kernels (d_map.h) lies at 0x42000, its counters first, its constants from 0xE0000 to 0xFF800. The window
// shares its working space: units 0-11 at KL, 12-15 at KL2. KROPE: cos, sin of a job's position
constexpr uint32_t DBLK = 0x42000, KL = 0x42400, KROPE = 0x102000, KL2 = 0x10A800, KO = KL2 + 4 * KUNIT, KTOKS = KO + 16 * 1024, KEND = KTOKS + U * KTOKEN;  // KTOKS: the latents of rows 0 to own row; S_KTOK counts them
constexpr uint32_t KSUM2 = 0x139000;  // the sums over units 8-15; KSUM: those over units 0-7
static_assert(KEND <= KSUM2 && KSUM2 + T32 <= HIGH);
template <class P>
inline bool halved(const P* h) { return (int32_t)h[H_POS + 4] < 0; }  // h: the pass's header
constexpr uint32_t kl(uint32_t i) { return i < 12 ? KL + i * KUNIT : KL2 + (i - 12) * KUNIT; }
// hub
constexpr uint32_t RHI = PRIV, RLO = RHI + 4 * T32, EMB = RLO + 4 * T32, HUB2 = HIGH, BW = HUB2, BEST = BW + WS * 128, BESTS = BEST + 128,
                   TOK = BESTS + 512, LINE = TOK + 128, HIST = LINE + 128;  // HIST: [256 feeds][16]
constexpr uint32_t UBITS = EMB + 0x1000, TWH = UBITS + 1024;  // the users' bits [16][16 words], the weights before their multicast (zeros between items)
// lanes
constexpr uint32_t LS1 = PRIV, LS2 = LS1 + 8 * H32, LS3 = LS2 + 12 * P2ST, LSE = LS3 + 2 * 16 * PST, LSB = LSE + 5 * 16 * PST, LCNT = LSB + 256, LDSA = 0xA8000;  // LDSA: the sparse layers' lane block. LCNT: a counter per slot (16 owners, the hub), 16 B apart
// ---- drafter. FCHAIN, step i: hub sends the last token's embedding as row i of FE and its 1 / rms (FR); W cores: gate and up, down to 128 values, their sums meet on
// the hub (FLI) and with the other chips' (FL4); times the slot's scale to all as row i of FLB, the other rows zero; W cores add out_proj to the logits, best of all
constexpr uint32_t S_FLO = 0x910, S_FLI = 0x950, S_FE = 0x960, S_FLB = 0x970;  // hub: other chips' sums, W cores' sums; W: embedding, FLB
constexpr uint32_t FE = MX, FR = FE + 96 * H16, FLB = FR + H32;
constexpr uint32_t FIN = HIGH;                                                                         // W, FUSE: 48 inputs, three 16x16 tiles
constexpr uint32_t FLH = OHD + 30 * H32, FOE = FLH + 2 * H32, FGL = FOE + 2 * H32, FOL = FGL + H32;  // W, FCHAIN: products with the hidden state, the embedding; gated; down
// hub. FLI [W core][128 fp32]; FLS: their sum; FL4 [chip][128]; FLT: the chips' sum x slot scale; FLP: source of FLB; FEM: an embedding; FEB: source of FE and FR;
// FSC: slot scales, each in 4 rows of 16; FRC: a page of the table of 1 / rms; FCN: counts that go on over the launches
constexpr uint32_t FLI = PRIV + 0x10000, FLS = FLI + WS * 512, FL4 = FLS + T32, FLT = FL4 + T32, FLP = FLT + T32, FSC = FLP + 4 * H16, FEM = FSC + T32, FEB = FEM + 6144, FRC = FEB + 96 * H16 + H32, FCN = FRC + 64, FEND = FCN + 64;
constexpr uint32_t FLL = LS1;  // lane 0: the chip's sum
static_assert(S_EV + 16 <= S_FLO && S_FLB + 16 <= MBL && FLB + 4 * H16 <= UNI && FEND <= EVR && FOL + 4 * H32 <= RINGS);
}  // namespace sv
