// W core, data movement: everything this core reads from its DRAM bank. Two rings: the static weight stream of all items,
// read ahead as far as the ring allows, and the routed experts, which go first as soon as their ids are known. One user:
// expert k of the 16 belongs to reader k % 4 of every bank. Bursts of 16 KB, FLY in flight, landing in order.
#include "dec_dm.hpp"
using namespace dec;
// this kernel is on DM RISC 1 where the bank is read on NoC 0, on RISC 0 otherwise; its place in the L1 tables is fixed
constexpr uint32_t ROLE = DM0;
constexpr uint32_t BURST = 16384, SS = 8, SE = 12, FLY = get_compile_time_arg_val(0), SLOTS_S = get_compile_time_arg_val(1), SLOTS_E = get_compile_time_arg_val(2),
                   APRON = get_compile_time_arg_val(3);
constexpr uint32_t EXPERT = 124416, XB = (EXPERT + BURST - 1) / BURST, LAST = EXPERT - (XB - 1) * BURST;
static_assert(SLOTS_E % XB == 0);
struct Ring {
    uint32_t cb, base, slots, wr = 0, ld = 0, fly = 0;
};
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(ROLE);
    const uint32_t bank = get_arg_val<uint32_t>(0), reader = get_arg_val<uint32_t>(1);
    Ring s{SS, B + RINGS, SLOTS_S}, x{SE, B + RINGS + SLOTS_S * BURST + APRON, SLOTS_E};
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), BURST, reader);
    const uint32_t zero = (uint32_t)get_noc_addr_from_bank_id<true>(bank, 0);
    uint32_t head = 1, tail = 1, fly = 0, len = BURST;
    Ring* of[FLY + 1];
    uint32_t si = 0, sp = 0;                           // static: item, burst
    uint32_t& round = cnt[0];
    uint32_t xi = 0, e = TOPK, p = 0;                  // experts: item, next expert, burst
    uint16_t ids[TOPK];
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
    volatile tt_l1_ptr uint32_t* meta = L(B + META);
    uint32_t xbase = 0;
#ifdef DEC_LOG  // tests/test_gap.py: cycles of this step with no read under way, by the kind of the item the chip is at; behind them the length of the loop. In words 4-12 of this RISC's first stamps, which it does not use
    volatile tt_l1_ptr uint32_t* log = L(B + stamp_at(ROLE, 0, 4));
    for (uint32_t i = 0; i < 9; ++i) log[i] = 0;
    const uint32_t begun = get_timestamp_32b();
    uint32_t last = begun;
#endif
    while (si < items || xi < items || fly) {
#ifdef DEC_LOG
        const uint32_t at = get_timestamp_32b();
        if (!fly) {
            invalidate_l1_cache();
            const uint32_t x = *L(B + S_X);
            log[x > item0 ? entry(B, x - 1, ntab)[T_KIND] : 7] += at - last;
        }
        last = at;
        log[8] = at - begun;
#endif
        if (e >= TOPK && xi < items) {  // are the next experts known?
            invalidate_l1_cache();
            if (reached(B + S_ID, round + 1)) {
                const volatile tt_l1_ptr uint16_t* id = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(B + ID);
                const volatile tt_l1_ptr uint32_t* w = L(B + ID + 32);
                for (uint32_t i = 0; i < TOPK; ++i) ids[i] = id[i];
                for (uint32_t i = 0; i < 4; ++i) meta[4 + i] = w[4 * i + reader];
                meta[1] = 4;
                (void)meta[1];
                meta[0] = ++round;
                xbase = entry(B, item0 + xi, ntab)[T_EXPERTS];
                stamp(B, ROLE, item0 + xi, 0);
                e = reader;
                p = 0;
                ++xi;
                next_moe();
            }
        }
        if (fly < FLY) {
            if (e < TOPK && cb_pages_reservable_at_back(SE, x.fly + 1)) {
                issue(x, xbase + ids[e] * EXPERT + p * BURST, p == XB - 1 ? LAST : BURST);
                if (++p == XB) p = 0, e += 4;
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
        }
    }
    noc_async_read_set_trid(0);
    cnt.save(items);
}
