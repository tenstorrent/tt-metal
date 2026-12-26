// Bank-side core that reads and forwards on one NoC with one RISC: p_x_read.cpp and p_x_send.cpp in one loop. For the readers
// on NoC 0: four of them share a grid column, and NoC 1, which goes along the column first, let them send at half the rate.
#include "p_x.hpp"

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1), bank = get_arg_val<uint32_t>(0), reader = get_arg_val<uint32_t>(1);
    constexpr uint32_t RB = 0, SLOTS = 16, FLY = 4;
    const uint32_t ring = get_write_ptr(RB);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), BURST, reader);
    const uint32_t zero = (uint32_t)get_noc_addr_from_bank_id<true>(bank, 0);
    uint32_t seen[PW], scan = 0, len = BURST, src = 0, k = 0, p = XB;
    // bursts asked for, landed, sent, gone from L1; burst i is piece i % XB of request i / XB
    uint32_t asked = 0, landed = 0, sent = 0, gone = 0, mark[SLOTS], to[4], xy[4], fl[4];
    for (uint32_t i = 0; i < PW; ++i) seen[i] = 0;
    uint32_t spent[4] = {0, 0, 0, 0};
    wait_eq(B + C_LIST, 1);
    invalidate_l1_cache();
    const uint32_t total = (W32(B + LIST)[0] + 3 - reader) / 4;
    uint32_t last = get_timestamp_32b();
    const uint32_t first = last;
    while (k < total || p < XB || gone < asked) {
        const uint32_t t = get_timestamp_32b();
        if (p == XB && gone == asked) spent[0] += t - last;
        else if (asked - gone == SLOTS) spent[1] += t - last;
        else if (asked - landed == FLY) spent[2] += t - last;
        if (sent > gone) spent[3] += t - last;
        last = t;
        if (p < XB && asked - landed < FLY && asked - gone < SLOTS) {
            const uint32_t size = p == XB - 1 ? LAST : BURST;
            if (size != len) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, size);
                len = size;
            }
            const uint32_t id = 1 + asked % FLY;
            noc_async_read_set_trid(id);
            noc_async_read_one_packet_with_state_with_trid(zero, src + p * BURST, ring + (asked % SLOTS) * BURST, id);
            ++asked;
            ++p;
        }
        if (landed < asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % FLY)) ++landed;
        if (sent < landed && noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
            const uint32_t r = (sent / XB) & 3, q = sent % XB;
            noc_async_write(ring + (sent % SLOTS) * BURST, at(B, WK + xy[r], to[r] + q * BURST), q == XB - 1 ? LAST : BURST);
            if (q == XB - 1) {
                const uint32_t s = B + STAGE + 16 * ((sent / XB) & 15);
                *W32(s) = fl[r] >> 8;
                (void)*W32(s);
                noc_async_write(s, at(B, WK + xy[r], B + FLAGS + (fl[r] & 0xff) * 16), 4);
            }
            mark[sent % SLOTS] = noc_nonposted_writes_num_issued[noc_index];
            ++sent;
        }
        if (gone < sent && (int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark[gone % SLOTS]) >= 0) ++gone;
        if (p < XB || k == total || k - gone / XB >= 3) continue;
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 16; ++i) {  // a few mailboxes at a time: bursts keep moving
            const uint32_t w = scan;
            scan = scan + 1 == PW ? 0 : scan + 1;
            volatile uint32_t* m = W32(B + MAIL + w * 16);
            if (m[3] == seen[w]) continue;
            seen[w] = m[3];
            src = base + m[0] * EXPERT;
            xy[k & 3] = w; to[k & 3] = m[1]; fl[k & 3] = m[2];
            ++k;
            p = 0;
            break;
        }
    }
    noc_async_write_barrier();
    noc_async_read_set_trid(0);
    W32(B + STAMPS)[16] = get_timestamp_32b();
    W32(B + STAMPS)[17] = k;
    for (uint32_t i = 0; i < 3; ++i) W32(B + STAMPS)[20 + i] = spent[i];
    W32(B + STAMPS)[23] = first;
    W32(B + STAMPS)[24] = spent[3];
    if (bank == 0 && reader == 0) check_tasks(B);
}
