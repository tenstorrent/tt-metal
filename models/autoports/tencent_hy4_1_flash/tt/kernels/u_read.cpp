// W core, data movement: everything this core reads from its DRAM bank (dec_read.cpp for 16 users). Which reader takes an
// expert depends only on its number (id % 4) and each reader takes its experts in ascending order: a user's sum is then made
// of the same numbers in the same order whoever the neighbours are (their experts add exact zeros to it).
#include "u_dm.hpp"
using namespace d16;
constexpr uint32_t ROLE = DM0;
constexpr uint32_t BURST = 16384, SS = 8, SE = 12, FLY = get_compile_time_arg_val(0), SLOTS_S = get_compile_time_arg_val(1), SLOTS_E = get_compile_time_arg_val(2),
                   APRON = get_compile_time_arg_val(3);
constexpr uint32_t EXPERT = 124416, XB = (EXPERT + BURST - 1) / BURST, LAST = EXPERT - (XB - 1) * BURST, NQ = 128;  // NQ: experts of one reader
static_assert(SLOTS_E % XB == 0);
struct Ring {
    uint32_t cb, base, slots, wr = 0, ld = 0, fly = 0;
};
uint8_t list[NQ], rank_of[NQ];  // id / 4 of the experts to read, and back
void kernel_main() {
    U_ARGS;
    U_WHO(ROLE);
    const uint32_t bank = get_arg_val<uint32_t>(0), reader = get_arg_val<uint32_t>(1);
    Ring s{SS, B + RINGS, SLOTS_S}, x{SE, B + RINGS + SLOTS_S * BURST + APRON, SLOTS_E};
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), BURST, reader);
    const uint32_t zero = (uint32_t)get_noc_addr_from_bank_id<true>(bank, 0);
    uint32_t head = 1, tail = 1, fly = 0, len = BURST;
    Ring* of[FLY + 1];
    uint32_t si = 0, sp = 0;              // static: item, burst
    uint32_t& round = cnt[0];
    uint32_t xi = 0, e = 0, n = 0, p = 0;  // experts: item, next expert of n, burst
    // the ids of a round are looked at in small steps between reads: 0 waiting, 1-16 users' ids, 17-32 users' weights
    uint32_t step = 0;
    uint32_t bits[NQ / 32];
    auto next_moe = [&]() { while (xi < items && entry(B, item0 + xi, ntab)[T_KIND] != MOE) ++xi; };
    next_moe();
    auto next_static = [&]() { while (si < items && entry(B, item0 + si, ntab)[T_BURSTS] == 0) ++si; };
    next_static();
    auto issue = [&](Ring& r, uint32_t addr, uint32_t size) {
        if (size != len) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, size);
            len = size;
        }
        noc_async_read_set_trid(head);
        noc_async_read_one_packet_with_state_with_trid(zero, addr, r.base + r.wr * BURST, head);
        of[head] = &r;
        r.wr = r.wr + 1 == r.slots ? 0 : r.wr + 1;
        head = head == FLY ? 1 : head + 1;
        r.fly++;
        fly++;
    };
    volatile tt_l1_ptr uint32_t *meta = L(B + META), *table = L(B + META + 16);
    const volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(B + IDS);
    const volatile tt_l1_ptr uint32_t* w = L(B + IDS + 512);
    const volatile tt_l1_ptr uint8_t* ends = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(B + IDS + 1536);
    uint32_t xbase = 0;
    while (si < items || xi < items || fly || e < n) {
        if (fly < FLY) {
            if (e < n && cb_pages_reservable_at_back(SE, x.fly + 1)) {
                issue(x, xbase + (4 * list[e] + reader) * EXPERT + p * BURST, p == XB - 1 ? LAST : BURST);
                if (++p == XB) p = 0, ++e;
                continue;
            }
            if (si < items && cb_pages_reservable_at_back(SS, s.fly + 1)) {
                volatile tt_l1_ptr uint32_t* t = entry(B, item0 + si, ntab);
                issue(s, t[T_STATIC] + sp * BURST, BURST);
                if (sp == 0) stamp(B, ROLE, item0 + si, 1);
                if (++sp == t[T_BURSTS]) { sp = 0; ++si; next_static(); }
                continue;
            }
        }
        if (fly && ncrisc_noc_read_with_transaction_id_flushed(noc_index, tail)) {
            Ring& r = *of[tail];
            tail = tail == FLY ? 1 : tail + 1;
            fly--;
            r.fly--;
            if (&r == &s && r.ld == 0) {  // a block of tiles may run over the ring's end
                noc_async_write(r.base, get_noc_addr(r.base + r.slots * BURST), APRON);
                noc_async_write_barrier();
            }
            r.ld = r.ld + 1 == r.slots ? 0 : r.ld + 1;
            cb_push_back(r.cb, 1);
            continue;
        }
        if (xi >= items || (step == 0 && e < n)) continue;
        if (step == 0) {
            invalidate_l1_cache();
            if (!reached(B + S_ID, round + 1)) continue;
            stamp(B, ROLE, item0 + xi, 0);
            for (uint32_t i = 0; i < NQ / 32; ++i) bits[i] = 0;
            step = 1;
        } else if (step <= U) {
            const uint32_t u = step - 1;
            for (uint32_t i = reader ? ends[4 * u + reader - 1] : 0, z = ends[4 * u + reader]; i < z; ++i) {
                const uint32_t id = ids[u * TOPK + i];
                bits[id >> 7] |= 1u << (id >> 2 & 31);
            }
            if (++step > U) {
                uint32_t k = 0;
                for (uint32_t j = 0; j < NQ / 32; ++j)
                    for (uint32_t b = bits[j]; b; b &= b - 1) {
                        const uint32_t q = 32 * j + __builtin_ctz(b);
                        rank_of[q] = k;
                        for (uint32_t i = 0; i < U; ++i) table[k * U + i] = 0;
                        list[k++] = q;
                    }
                n = k;
                e = p = 0;
                xbase = entry(B, item0 + xi, ntab)[T_EXPERTS];
            }
        } else {
            const uint32_t u = step - U - 1;
            for (uint32_t i = reader ? ends[4 * u + reader - 1] : 0, z = ends[4 * u + reader]; i < z; ++i) table[rank_of[ids[u * TOPK + i] >> 2] * U + u] = w[u * TOPK + i];
            if (++step > 2 * U) {
                meta[1] = n;
                (void)table[n ? n * U - 1 : 0];
                (void)meta[1];
                meta[0] = ++round;
                stamp(B, ROLE, item0 + xi, 2);
                step = 0;
                ++xi;
                next_moe();
            }
        }
    }
    noc_async_read_set_trid(0);
    cnt.save(items);
}
