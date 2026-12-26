// Straight lines of multicasts WITHOUT path reservation that cross, for m_mcast.py's case lines_free: blocks of several packets, a flag behind
// each, nothing linked, no acknowledgement awaited in between. Role 0 sends (up to two lines in turn), role 1 checks on every core that a flag
// never comes before its data.
#include "api/dataflow/dataflow_api.h"
enum : uint32_t { FLAG = 0x200, LAST = 0x300, RESULT = 0x80, CHECK = 0xC0, FLAGS = 0x1000, SRC = 0x10000, DST = 0x20000, BLOCK = 0x10000, PKT = 0x4000 };
inline volatile tt_l1_ptr uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint32_t now() { return get_timestamp_32b(); }
constexpr uint32_t LIMIT = 100'000'000;  // cycles without progress, 74 ms: stuck
void send_lines(uint32_t B, uint32_t mega) {
    const uint32_t lines = get_arg_val<uint32_t>(1);
    uint64_t to[2];
    uint32_t dests[2], slot[2], last[2] = {0, 0};
    for (uint32_t i = 0; i < lines; ++i) {
        auto a = [&](uint32_t k) { return get_arg_val<uint32_t>(2 + i * 6 + k); };
        to[i] = noc_index == 0 ? get_noc_multicast_addr(a(0), a(1), a(2), a(3), 0) : get_noc_multicast_addr(a(2), a(3), a(0), a(1), 0);
        dests[i] = a(4);
        slot[i] = a(5);
    }
    uint32_t n = 0, own = 0, longest = 0, stuck = 0, t = now();
    uint64_t time = 0;
    const uint64_t end = (uint64_t)mega << 20;
    auto unacked = [&] { return noc_nonposted_writes_acked[noc_index] - NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED); };
    auto until = [&](uint32_t what, auto ok) {
        const uint32_t t0 = now();
        while (!ok())
            if (now() - t0 > LIMIT) { stuck = what; return false; }
        if (now() - t0 > longest) longest = now() - t0;
        return true;
    };
    auto send = [&](uint32_t i, uint32_t src, uint32_t dst, uint32_t len) {
        if (!until(1, [&] { return noc_cmd_buf_ready(noc_index, write_cmd_buf); })) return false;
        ncrisc_noc_fast_write<noc_mode>(noc_index, write_cmd_buf, src, to[i] | dst, len, NOC_MULTICAST_WRITE_VC, true, false, dests[i], false);
        return true;
    };
    while (!stuck && time < end) {
        const uint32_t i = lines == 2 ? n & 1 : 0;
        ++n;
        own += unacked() != 0;
        // the flag's source is not written again before 64 further blocks; a packet that takes a later block's stamp along does no harm
        const uint32_t f = B + FLAGS + (n & 63) * 16;
        for (uint32_t p = 1; p <= BLOCK / PKT; ++p) W32(B + SRC + p * PKT - 4)[0] = n;
        W32(f)[0] = n;
        (void)W32(f)[0];
        bool ok = true;
        for (uint32_t p = 0; ok && p < BLOCK / PKT; ++p) ok = send(i, B + SRC + p * PKT, B + DST + slot[i] * BLOCK + p * PKT, PKT);
        if (!ok || !send(i, f, B + FLAG + slot[i] * 16, 4)) break;
        last[i] = n;
        if (!until(2, [&] { return unacked() <= 256; })) break;  // about 8 blocks
        const uint32_t t1 = now();
        time += t1 - t;
        t = t1;
    }
    for (uint32_t i = 0; !stuck && i < lines; ++i) {
        const uint32_t f = B + FLAGS + (64 + i) * 16;
        W32(f)[0] = last[i];
        (void)W32(f)[0];
        send(i, f, B + LAST + slot[i] * 16, 4);
    }
    if (!stuck) until(2, [&] { return unacked() == 0; });
    volatile tt_l1_ptr uint32_t* r = W32(B + RESULT);
    r[0] = n; r[1] = own; r[2] = (uint32_t)time; r[3] = time >> 32; r[4] = stuck; r[5] = unacked(); r[6] = longest; r[7] = 0xD0E;
    (void)r[7];
}
void check_lines(uint32_t B) {
    uint32_t seen[2] = {0, 0}, open = get_arg_val<uint32_t>(1), checks = 0, early = 0, back = 0, t = now();
    while (open) {
        invalidate_l1_cache();
        for (uint32_t s = 0; s < 2; ++s) {
            if (!(open >> s & 1)) continue;
            const uint32_t l = W32(B + LAST + s * 16)[0], f = W32(B + FLAG + s * 16)[0];
            if (f != seen[s]) {
                invalidate_l1_cache();
                for (uint32_t p = 1; p <= BLOCK / PKT; ++p) early += (int32_t)(W32(B + DST + s * BLOCK + p * PKT - 4)[0] - f) < 0;
                back += (int32_t)(f - seen[s]) < 0;
                seen[s] = f;
                ++checks;
                t = now();
            }
            if (l && l == seen[s]) open &= ~(1u << s);
        }
        if (now() - t > LIMIT) break;
    }
    volatile tt_l1_ptr uint32_t* r = W32(B + CHECK);
    r[0] = checks; r[1] = early; r[2] = back; r[3] = open; r[4] = seen[0]; r[5] = seen[1]; r[6] = 0xD0E;
    (void)r[6];
}
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0);
    if (get_arg_val<uint32_t>(0) == 0) send_lines(B, get_common_arg_val<uint32_t>(1));
    else check_lines(B);
}
