// Multicasts with path reservation in a tight loop, for m_mcast.py: does one get lost when another holds its virtual channel?
// Writes its result words at B + RESULT and never waits without a limit, so that it ends (and can be read) after a multicast got stuck.
#include "api/dataflow/dataflow_api.h"
enum : uint32_t { TOKEN = 0x40, RESULT = 0x80, FLAG = 0x100, SRC = 0x1000, DST = 0x10000 };
enum : uint32_t { R_SENT, R_OWN, R_BUSY_LO, R_BUSY_HI, R_TIME_LO, R_TIME_HI, R_STUCK, R_AT, R_MAX, R_DONE };
inline volatile tt_l1_ptr uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint32_t now() { return get_timestamp_32b(); }
constexpr uint32_t LIMIT = 100'000'000;  // cycles without progress, 74 ms: stuck
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), len = get_common_arg_val<uint32_t>(1), gap = get_common_arg_val<uint32_t>(2), most = get_common_arg_val<uint32_t>(3), linked = get_common_arg_val<uint32_t>(4),
                   mega = get_common_arg_val<uint32_t>(5), reserve = get_common_arg_val<uint32_t>(6);
    const uint32_t x0 = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2), y1 = get_arg_val<uint32_t>(3), dests = get_arg_val<uint32_t>(4), me = get_arg_val<uint32_t>(5),
                   vc = get_arg_val<uint32_t>(6), next = get_arg_val<uint32_t>(7), first = get_arg_val<uint32_t>(8),
                   dests2 = get_arg_val<uint32_t>(13);  // a second box, in turn with the first one; `most` counts in cores of the first one
    const bool turns = next != 0;
    auto rect = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return noc_index == 0 ? get_noc_multicast_addr(a, b, c, d, 0) : get_noc_multicast_addr(c, d, a, b, 0); };
    const uint64_t box = rect(x0, y0, x1, y1), box2 = dests2 ? rect(get_arg_val<uint32_t>(9), get_arg_val<uint32_t>(10), get_arg_val<uint32_t>(11), get_arg_val<uint32_t>(12)) : 0;
    volatile tt_l1_ptr uint32_t* r = W32(B + RESULT);
    for (uint32_t i = 0; i < 16; ++i) r[i] = 0;
    uint32_t rnd = 0x9E3779B9u * (me + 1), sent = 0, own = 0, most_wait = 0, stuck = 0, turn = first;
    uint64_t busy = 0, time = 0;
    const uint64_t end = (uint64_t)mega << 20;
    uint32_t last = now();
    // waits for ok(); what: 1 room in the command buffer, 2 acknowledgement, 3 the turn
    auto until = [&](uint32_t what, auto ok) {
        const uint32_t t = now();
        while (!ok())
            if (now() - t > LIMIT) { stuck = what; return false; }
        const uint32_t w = now() - t;
        if (what == 2 && w > most_wait) most_wait = w;
        return true;
    };
    auto unacked = [&] { return noc_nonposted_writes_acked[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED); };
    auto send = [&](uint32_t src, uint32_t dst, uint32_t n, bool more) {
        if (!until(1, [&] { return noc_cmd_buf_ready(noc_index, write_cmd_buf); })) return false;
        ncrisc_noc_fast_write<noc_mode>(noc_index, write_cmd_buf, src, (dests2 && (sent & 1) ? box2 : box) | dst, n, vc, true, more, dests2 && (sent & 1) ? dests2 : dests, reserve);
        return true;
    };
    while (!stuck && time < end) {
        rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5;
        if (turns && !until(3, [&] { invalidate_l1_cache(); return (int32_t)(*W32(B + TOKEN) - turn) >= 0; })) {
            stuck = 0;  // the one in front has ended; one that lost a multicast says so itself
            break;
        }
        for (const uint32_t t = now(), g = rnd & gap; now() - t < g;);
        const uint32_t n = ((rnd >> 16) % (len / 64) + 1) * 64, t0 = now();
        own += unacked() != 0;
        if (!send(B + SRC, B + DST + me * 4096, n, linked)) break;
        if (linked && !send(B + FLAG, B + FLAG + 0x100 + me * 16, 4, false)) break;
        if (!until(2, [&] { return unacked() <= (most - 1) * dests * (linked ? 2 : 1); })) break;
        const uint32_t t1 = now();
        busy += t1 - t0;
        ++sent;
        if (turns) {
            ++turn;
            noc_semaphore_inc(get_noc_addr(next & 0xff, next >> 8, B + TOKEN), 1);
        }
        time += t1 - last;
        last = t1;
    }
    if (!stuck) until(2, [&] { return unacked() == 0; });
    r[R_SENT] = sent; r[R_OWN] = own; r[R_BUSY_LO] = (uint32_t)busy; r[R_BUSY_HI] = busy >> 32; r[R_TIME_LO] = (uint32_t)time; r[R_TIME_HI] = time >> 32;
    r[R_STUCK] = stuck; r[R_AT] = unacked(); r[R_MAX] = most_wait; r[R_DONE] = 0xD0E;
    (void)r[R_DONE];
}
