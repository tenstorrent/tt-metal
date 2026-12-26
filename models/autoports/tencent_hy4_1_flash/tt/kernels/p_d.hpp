// Prefill, sparse attention of one layer, stage 1 (kernels p_d1_*): from the first matmul's output block (raw q_a, kv_a, token keys,
// head weights) to everything later stages and decode need. One core per tile row of 32 tokens and kind, in the row's grid column:
//  - query rows (y = r): norm -> DRAM
//  - key rows (y = 4 + r): latents' norm, rope, token keys' norm, pooling over groups of 4, the pooled keys' norm and rope, head
//    weights. A chip writes the groups g with g % 4 == chip to the pool, in decode's layout (d_map.h): a latent page is 36 pieces of
//    [4 tokens x 16], a quarter of a tile face each. 16 keys of a block share a page and its exponents: one core per block collects it.
// Offsets are defines, made by tt/prefill/dsa.py. Counts start at 0: the control block comes from an image.
#pragma once
#include <cstdint>
constexpr uint32_t R = PD_R, PER = PD_PER;
constexpr uint32_t T8 = 1088, T16 = 2048, T32 = 4096, KT = 23;  // KT: raw tiles of a key row: latent 16, rotary 2, token key 4, head weights 1
constexpr uint32_t GROUP = 4608, KEYPAGE = 2176, PARTPAGE = 1024, PTPAGE = 8192, QPAGE = 32 * T16, KRPAGE = 2 * T32, CPAGES = 27;
enum : uint32_t { C_RAWQ = 0x10, C_RAWK = 0x20, C_KEY = 0x30, C_CHUNK = 0x40, CHUNK = 0x80, STAMP_A = 0x140, STAMP_B = 0x180, STAMP_C = 0x1C0, XYS = 0x200, TILECOLS = 0x600, CTL = 0x1000 };
enum : uint32_t { A_B, A_CONST, A_ROPE, A_ROPEK, A_LAT, A_KEY, A_PART, A_PT, A_QA, A_HW, A_GATE, A_SUB, A_CHUNK };
enum : uint32_t { F8 = 0, F16 = 1, F32S = 2, F32D = 3, O16 = 4, O32 = 5, O8 = 6, H_TASKQ = 7, H_DONEQ = 8, H_TASKK = 9, H_DONEK = 10, H_L1 = 11, H_GATE = 12 };
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }
// the chunk page (start, end, slot, -) is read by NCRISC; the others wait for it
inline uint32_t chunk(uint32_t b, uint32_t i) { return W32(b + CHUNK)[i]; }
constexpr uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
constexpr uint32_t GSLOTS = 16;
struct Me {
    uint32_t x, y;
    explicit Me(uint32_t core) : x(core % 11), y(core / 11) {}
    uint32_t rows() const { return umin((x + 1) * PER, R) - umin(x * PER, R); }
    bool q() const { return y < rows(); }
    uint32_t q_row() const { return x * PER + y; }
    bool k() const { return y >= 4 && y - 4 < rows(); }
    uint32_t k_row() const { return x * PER + y - 4; }
    int32_t block() const { return y == 9 && x < (R + 7) / 8 ? (int32_t)x : -1; }  // collects the keys of this block of the chunk
};
#if !defined(COMPILE_FOR_TRISC)
#include "api/dataflow/dataflow_api.h"
inline uint32_t carg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline void wait_ge(uint32_t a, uint32_t v) {
    while ((int32_t)(*W32(a) - v) < 0) invalidate_l1_cache();
}
inline uint64_t page(uint32_t addr, uint32_t size, uint32_t i, uint32_t off = 0) { return get_noc_addr_from_bank_id<true>(i & 7, addr + (i >> 3) * size + off); }
inline uint64_t at(uint32_t core, uint32_t a) { const uint32_t c = W32(carg(A_B) + XYS)[core]; return get_noc_addr(c & 0xffff, c >> 16, a); }
inline void push(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void pop(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
#endif
