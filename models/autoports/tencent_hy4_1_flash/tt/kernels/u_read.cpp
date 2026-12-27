// W core, data movement: everything this core reads from its DRAM bank (dec_read.cpp for 16 users). The experts that some user
// needs, in ascending order, go to the bank's four readers in turn: equal work whatever they are.
#include "u_dm.hpp"
#include "u_guess.hpp"
using namespace d16;
constexpr uint32_t ROLE = DM0;
constexpr uint32_t BURST = 16384, SS = 8, SE = 12, FLY = get_compile_time_arg_val(0), SLOTS_S = get_compile_time_arg_val(1), SLOTS_E = get_compile_time_arg_val(2),
                   APRON = get_compile_time_arg_val(3);
constexpr uint32_t EXPERT = 124416, XB = (EXPERT + BURST - 1) / BURST, LAST = EXPERT - (XB - 1) * BURST, NQ = 64;  // NQ: experts of one reader, at most 16 x 16 / 4
static_assert(SLOTS_E % XB == 0);
struct Ring {
    uint32_t cb, base, slots, wr = 0, ld = 0, fly = 0;
};
uint16_t list[NQ];  // the experts to read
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
    [[maybe_unused]] uint32_t step = 0, rank = 0;  // the set is looked at in small steps between reads: 0 waiting, then one word at a time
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
    const volatile tt_l1_ptr uint32_t* uni = L(B + UNI);
    uint32_t xbase = 0;
#if U_GUESS
    // More guesses than the ring holds are allowed: the rest waits for room like any expert, and attention's weights go on meanwhile (below).
    // Counted since the load of the program, for the tests: cnt[1] guesses that found the ring full, cnt[2] other experts that did, cnt[3] items whose guesses
    // were all asked for before the set was there, cnt[4] after it
    uint32_t mine = 0;  // 0: the guesses of this item not looked at, 1: they are the list
    uint32_t full = NQ;
    auto early = [&]() { invalidate_l1_cache(); return mine == 1 && !reached(B + S_ID, round + 1); };
#endif
    while (si < items || xi < items || fly || e < n) {
        if (fly < FLY) {
#if U_GUESS  // attention's weights go before guesses
            const bool later = si < items && e < n && cb_pages_reservable_at_back(SS, s.fly + 1) && early();
#else
            constexpr bool later = false;
#endif
            if (e < n && !later && cb_pages_reservable_at_back(SE, x.fly + 1)) {
                issue(x, xbase + list[e] * EXPERT + p * BURST, p == XB - 1 ? LAST : BURST);
                if (++p == XB) p = 0, ++e;
#if U_GUESS
                if (e == n && p == 0 && mine == 1) ++cnt[early() ? 3 : 4];
#endif
                continue;
            }
#if U_GUESS
            if (e < n && !later && e != full) full = e, ++cnt[mine == 1 ? 1 : 2];
#endif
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
        if (xi >= items || (step == 0 && (e < n || p))) continue;
        if (step == 0) {
            invalidate_l1_cache();
#if U_GUESS
            if (mine == 0) {
                if (!reached(B + S_ID, round)) continue;
                const volatile tt_l1_ptr uint16_t* g = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(B + guess_at(round));
                xbase = entry(B, item0 + xi, ntab)[T_EXPERTS];
                n = e = 0;
                full = NQ;
                for (uint32_t k = reader; k < GN; k += 4) if (g[k]) list[n++] = g[k] - 1;
                mine = 1;
                continue;
            }
#endif
            if (!reached(B + S_ID, round + 1)) continue;
            stamp(B, ROLE, item0 + xi, 0);
            xbase = entry(B, item0 + xi, ntab)[T_EXPERTS];
            n = e = rank = 0;
            step = 1;
        } else {
#if U_GUESS
            rest_of(uni, reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(B + guess_at(round)), reader, [&](uint32_t j, uint32_t low, uint32_t) { list[n++] = 32 * j + __builtin_ctz(low); });
            step = 16;
            mine = 0;
            full = NQ;
#else
            const uint32_t j = step - 1;
            for (uint32_t b = uni[j]; b; b &= b - 1, ++rank)
                if ((rank & 3) == reader) list[n++] = 32 * j + __builtin_ctz(b);
#endif
            if (++step > 16) {
                ++round;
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
