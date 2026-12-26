// Bank-side core, reads: serves the workers' requests for expert slices from its bank, bursts of 16 KB into a ring. Task t of
// the list is served by reader t % 4 of every bank, so all readers have the same work and know how much.
#include "p_x.hpp"

void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(1), bank = get_arg_val<uint32_t>(0), reader = get_arg_val<uint32_t>(1);
    constexpr uint32_t RB = 0, SLOTS = 16, FLY = 4;
    const uint32_t ring = get_write_ptr(RB);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), BURST, reader);
    const uint32_t zero = (uint32_t)get_noc_addr_from_bank_id<true>(bank, 0);
    uint32_t seen[PW], total = 0, scan = 0, head = 1, tail = 1, fly = 0, len = BURST, wr = 0, p = XB, src = 0, k = 0;
    for (uint32_t i = 0; i < PW; ++i) seen[i] = 0;
    wait_eq(B + C_LIST, 1);
    invalidate_l1_cache();
    total = (W32(B + LIST)[0] + 3 - reader) / 4;
    // where the time goes, cycles: 0 no request known and nothing under way, 1 ring full, 2 only waiting for DRAM
    uint32_t spent[3] = {0, 0, 0}, last = get_timestamp_32b(), first = last;
    for (;;) {
        const uint32_t t = get_timestamp_32b();
        if (p == XB && fly == 0) spent[0] += t - last;
        else if (p < XB && fly < FLY && !cb_pages_reservable_at_back(RB, fly + 1)) spent[1] += t - last;
        else if (fly == FLY) spent[2] += t - last;
        last = t;
        if (p < XB && fly < FLY && cb_pages_reservable_at_back(RB, fly + 1)) {
            const uint32_t size = p == XB - 1 ? LAST : BURST;
            if (size != len) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, size);
                len = size;
            }
            noc_async_read_set_trid(head);
            noc_async_read_one_packet_with_state_with_trid(zero, src + p * BURST, ring + wr * BURST, head);
            wr = (wr + 1) % SLOTS;
            head = head == FLY ? 1 : head + 1;
            ++fly;
            ++p;
            continue;
        }
        if (fly && ncrisc_noc_read_with_transaction_id_flushed(noc_index, tail)) {
            tail = tail == FLY ? 1 : tail + 1;
            --fly;
            cb_push_back(RB, 1);
            continue;
        }
        if (p < XB) continue;
        if (k == total) {
            if (fly == 0) break;
            continue;
        }
        invalidate_l1_cache();
        for (uint32_t i = 0; i < PW; ++i) {
            const uint32_t w = scan;
            scan = scan + 1 == PW ? 0 : scan + 1;
            volatile uint32_t* m = W32(B + MAIL + w * 16);
            if (m[3] == seen[w]) continue;
            seen[w] = m[3];
            src = base + m[0] * EXPERT;
            // for the sender: {worker, address, slot | flag << 8}; at most ring / burst + 1 requests are under way
            volatile uint32_t* d = W32(B + HDR + (k++ & 15) * 16);
            d[0] = w; d[1] = m[1]; d[2] = m[2];
            (void)d[2];
            p = 0;
            break;
        }
    }
    noc_async_read_set_trid(0);
    W32(B + HDR + (k & 15) * 16)[0] = STOP;
    (void)W32(B + HDR + (k & 15) * 16)[0];
    cb_reserve_back(RB, 1);
    cb_push_back(RB, 1);
    W32(B + STAMPS)[16] = get_timestamp_32b();
    W32(B + STAMPS)[17] = k;
    for (uint32_t i = 0; i < 3; ++i) W32(B + STAMPS)[20 + i] = spent[i];
    W32(B + STAMPS)[23] = first;
    if (bank == 0 && reader == 0) check_tasks(B);
}
