// helpers of the data-movement kernels of the 16-user decode program (dec_dm.hpp, own copy)
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "s.hpp"
namespace sv {
inline volatile tt_l1_ptr uint32_t* L(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline bool reached(uint32_t a, uint32_t v) { return (int32_t)(*L(a) - v) >= 0; }
uint32_t stuck_at;  // B + STUCK + 16 * who, set by U_WHO
template <bool host = false>  // host: all bits set (the host's loop has ended) ends the wait too
inline void wait_for(uint32_t a, uint32_t v) {
#ifdef U_BAIL
    const uint32_t t0 = get_timestamp_32b();
#endif
    for (;;) {
        invalidate_l1_cache();
        if (reached(a, v) || (host && *L(a) == 0xffffffff)) return;
#ifdef U_BAIL
        if (get_timestamp_32b() - t0 > U_BAIL) {
            if (stuck_at && L(stuck_at)[0] == 0) { L(stuck_at)[1] = v; L(stuck_at)[2] = *L(a); L(stuck_at)[0] = a; }
            return;
        }
#endif
    }
}
struct Counts {  // running counts of one RISC, kept in L1 between launches
    uint32_t addr, n[8];
    explicit Counts(uint32_t a) : addr(a) { invalidate_l1_cache(); for (uint32_t i = 0; i < 8; ++i) n[i] = L(a)[i]; }
    void save(uint32_t items) { n[7] += items; for (uint32_t i = 0; i < 8; ++i) L(addr)[i] = n[i]; }
    uint32_t& operator[](uint32_t i) { return n[i]; }
};
#define U_WHO(w)                                       \
    sv::stuck_at = B + sv::STUCK + 16 * (w);           \
    sv::Counts cnt(B + sv::STATE + 32 * (w));          \
    const uint32_t item0 = cnt[7], tab0 = first_entry(items, ntab) - item0; \
    (void)tab0
inline volatile tt_l1_ptr uint32_t* entry(uint32_t base, uint32_t item, uint32_t tab0) { return L(base + TABLE + (item + tab0) * 32); }
inline void stamp(uint32_t base, uint32_t who, uint32_t item, uint32_t k) { *L(base + stamp_at(who, item, k)) = get_timestamp_32b(); }
inline uint64_t at(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFF, xy >> 8, addr); }
// the sampler's two seeds for the token at `pos`; prefill uses the same
inline uint32_t fmix(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6b;
    h ^= h >> 13; h *= 0xc2b2ae35;
    return h ^ h >> 16;
}
inline void seeds(uint32_t seed0, uint32_t seed1, uint32_t pos, uint32_t& s0, uint32_t& s1) {
    s0 = fmix(seed0 ^ fmix(pos));
    s1 = fmix(seed1 ^ (s0 * 0x9E3779B9u + pos));
}
// A count may overtake the data written just before it: the two leave from different command buffers. So data first, then
// wait until it has left, then count.
inline void count_up(uint64_t a) {
    noc_async_writes_flushed();
    noc_semaphore_inc(a, 1);
}
template <class W, class C>
inline void write_and_count(uint32_t n, W write, C counter) {
    for (uint32_t i = 0; i < n; i += 8) {
        const uint32_t e = i + 8 < n ? i + 8 : n;
        for (uint32_t j = i; j < e; ++j) write(j);
        noc_async_writes_flushed();
        for (uint32_t j = i; j < e; ++j) noc_semaphore_inc(counter(j), 1);
    }
}
// Writes of one size, one packet each, alternating between two command buffers (k_dm.h). end() before any flush or barrier
struct Tx {
    static constexpr uint32_t BUF[2] = {write_cmd_buf, write_reg_cmd_buf};
    uint32_t n = 0;
    static FORCE_INLINE uint32_t core(uint32_t xy) { return (uint32_t)(at(xy, 0) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK; }
    FORCE_INLINE void begin(uint32_t len) {
        for (uint32_t b : BUF) ncrisc_noc_write_set_state<false, true>(noc_index, b, get_noc_addr(0, 0, 0), len, NOC_UNICAST_WRITE_VC);
    }
    FORCE_INLINE void send(uint32_t core, uint32_t src, uint32_t dst) {
        const uint32_t b = BUF[n & 1];
        while (!noc_cmd_buf_ready(noc_index, b));
        NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_RET_ADDR_COORDINATE, core);
        NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_TARG_ADDR_LO, src);
        NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_RET_ADDR_LO, dst);
        NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        ++n;
    }
    FORCE_INLINE void end() {
        noc_nonposted_writes_num_issued[noc_index] += n;
        noc_nonposted_writes_acked[noc_index] += n;
        n = 0;
    }
};
inline uint32_t bits_in(uint32_t v) {
    v -= v >> 1 & 0x55555555;
    v = (v & 0x33333333) + (v >> 2 & 0x33333333);
    return ((v + (v >> 4)) & 0x0F0F0F0F) * 0x01010101 >> 24;
}
// CB handshakes with the compute kernel: one page = one event
inline void give(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void take(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
}  // namespace sv
