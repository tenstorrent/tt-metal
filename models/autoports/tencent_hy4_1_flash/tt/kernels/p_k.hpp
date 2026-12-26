// Prefill, sliding-window attention of one layer: q_a, kv_a and gate of a chunk (raw, 2D matmul's output block) -> gate x head
// values, the input of o_proj, and the latent ring in DRAM. Scores and values in K/V form, 16 heads per chip.
//  1. the cores of the input block: norms and rope per tile row at one owner core, results parked in DRAM; the gates' sigmoid runs on
//     the SFPU behind the first matmuls of the passes
//  2. per pass, 8 heads x G groups of cores: a group serves ATT tile rows of tokens; q = q_a W, [K | V]^T = W lat^T for a share of
//     the rows, exchanged along the head's cores; scores, 2^x, values
// Offsets, sizes and the shape are defines, made by tt/prefill/swa.py. All counts and flags of the control block are 0 when the stage starts.
#pragma once
#include <cstdint>
constexpr uint32_t R = PK_R, PER = PK_PER, G = PK_G, PASSES = PK_PASSES, ATT = PK_ATT, SL = PK_ATT + 16;
constexpr uint32_t T8 = 1088, T16 = 2048, T32 = 4096;
constexpr uint32_t WPAGE = 16 * T8, LPAGE = 20 * T16, QPAGE = 32 * T16, OPAGE = 8 * T16, KRPAGE = 2 * T32;
constexpr uint32_t WQ_PAGES = 16, WKV_PAGES = 14, HEAD_PAGES = 30;
constexpr uint32_t QROW = 6 * T16 + 2 * T32, KROW = 6 * T8, VROW = 8 * T16, PROW = KROW + VROW, PRODS = 3, GSLOTS = 16;
// control block
enum : uint32_t {
    C_BAR = 0x00, C_RAWQ = 0x10, C_RAWK = 0x20 /* and 0x30 */, C_WR = 0x40, C_GR = 0x50, C_KV = 0x60,  // counts
    F_BAR = 0x80, F_W = 0x90, F_G = 0xA0, L_PROD = 0xB0, L_OUT = 0xC0, L_A = 0xD0,                    // flags
    F_SRC = 0xE0, F_SRC2 = 0xF0, L_IN = 0x4C /* constants, rope and prior row are here */, SINK = 0x100, STAMP_A = 0x140, STAMP_B = 0x180, STAMP_C = 0x1C0, XYS = 0x200, TILECOLS = 0x400, CHUNK = 0x500 /* start, end, slot, ring: from the chunk page, the last word of the line says that they are here */, CTL = 0x600
};
// TILECOLS: per output column of this core's input block: kind (0 gate, 1 q_a, 2 kv_a) << 8 | tile index
enum : uint32_t { A_B, A_W, A_CONST, A_ROPE, A_RING, A_QA, A_LAT, A_KR, A_G, A_O, A_CHUNK, A_RINGPAGE, A_CPAGE, A_WPAGE };  // A_RINGPAGE: the layer's first page, rings of 32 pages follow. A_CPAGE: the layer's 7 pages of constants: weights of the norms (q 4, k 2), sink terms
// circular buffers: formats at explicit addresses, then handshakes of 16 B pages
enum : uint32_t { F8 = 0, F16 = 1, F32S = 2, F32D = 3, O16 = 4, O32 = 5, O8 = 6,
                  H_TASK = 7, H_DONE = 8, H_GATE = 9, H_W = 10, H_QA = 11, H_LAT = 12, H_PROD = 13, H_KV = 14, H_KR = 15, H_G = 16, H_OUT = 17, H_L1 = 18 };
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
constexpr uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
// pages of the parked gates (16 heads per tile row) and of the first pass's values (8): the heads turn with the row, or all rows of a core,
// and of a head, would lie in the same bank
inline uint32_t gate_page(uint32_t row, uint32_t h) { return row * 16 + ((h + row) & 15); }
inline uint32_t value_page(uint32_t row, uint32_t h) { return row * 8 + ((h + row) & 7); }
struct Span { uint32_t a, b; uint32_t n() const { return b - a; } };
inline Span span(uint32_t i, uint32_t each, uint32_t all) { return {umin(i * each, all), umin(i * each + each, all)}; }
struct Me {
    uint32_t x, y, P, g = 99, j = 0;
    Me(uint32_t core, uint32_t start) : x(core % 11), y(core / 11), P(umin(16, start / 32)) {
        if (y < 8) g = x, j = y;
        else if (x < 8) g = 3 + y, j = x;
    }
    // input block
    uint32_t rows() const { return span(x, PER, R).n(); }
    uint32_t row0() const { return x * PER; }
    bool owns_q() const { return y < rows(); }
    uint32_t n_k() const { return y < 6 ? 0 : (rows() + 9 - y) / 4; }  // rows y - 6 and y - 2 of the column
    uint32_t k_row(uint32_t i) const { return row0() + y - 6 + 4 * i; }
    uint32_t core() const { return y * 11 + x; }
    int32_t prior() const { return core() >= 22 && core() < 22 + P ? (int32_t)core() - 22 : -1; }
    // passes
    bool works(uint32_t) const { return PASSES == 2 ? g < 13 : g < 12; }
    uint32_t half(uint32_t p) const { return PASSES == 2 ? p : g / G; }
    uint32_t gi() const { return PASSES == 2 ? g : g % G; }
    uint32_t head(uint32_t p) const { return half(p) * 8 + j; }
    Span att() const { return span(gi(), ATT, R); }
    uint32_t kvr() const { return (R + P + G - 1) / G; }
    Span kv() const { return span(gi(), kvr(), R + P); }
    uint32_t first(uint32_t i) const { const uint32_t v = umin(i * ATT, R) + P; return v > 16 ? v - 16 : 0; }  // group i's K/V slot 0
};
inline uint32_t core_of(uint32_t g, uint32_t j) { return g < 11 ? j * 11 + g : (g - 3) * 11 + j; }
struct Chunk { uint32_t start, end, ring; };
template <class F>
inline Chunk chunk(uint32_t B, F refresh) {  // valid once NCRISC has read the chunk's page
    do refresh();
    while (W32(B + CHUNK)[4] != 1);
    return {W32(B + CHUNK)[0], W32(B + CHUNK)[1], W32(B + CHUNK)[3]};
}
#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
inline uint64_t page(uint32_t addr, uint32_t size, uint32_t i, uint32_t off = 0) { return get_noc_addr_from_bank_id<true>(i & 7, addr + (i >> 3) * size + off); }
inline uint32_t xy(uint32_t core) { return W32(get_common_arg_val<uint32_t>(A_B) + XYS)[core]; }
inline uint64_t at(uint32_t core, uint32_t a) { const uint32_t c = xy(core); return get_noc_addr(c & 0xffff, c >> 16, a); }
inline void push(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void pop(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
#endif
