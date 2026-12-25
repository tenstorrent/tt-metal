// W core, data movement: streams this core's share of the routed experts into the weight ring of w_reader.cpp (same ring,
// SYNC CB, apron and transaction ids: bursts of 16 KB, one push per landed burst; an expert takes 8 ring slots).
// It also decides which experts are this core's, from the ids alone, while it reads: the k-th distinct expert, in order of
// first appearance over users then ranks, belongs to reader k % 4 of every bank. The first user's 16 ids are distinct, so
// the first reads go out at once; the other users' ids are taken in between bursts.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t BURST = 16384, SYNC = get_compile_time_arg_val(0), SLOTS = get_compile_time_arg_val(1), APRON = get_compile_time_arg_val(2);
constexpr uint32_t FLY = get_compile_time_arg_val(3), B = get_compile_time_arg_val(4);  // bursts in flight, users
constexpr uint32_t EXPERT = 124416, BURSTS = (EXPERT + BURST - 1) / BURST, LAST = EXPERT - (BURSTS - 1) * BURST, TOPK = 16;

uint16_t rank_of[512];  // local memory: 1 + position of an expert in the union, 0 = not in it

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0), reader = get_arg_val<uint32_t>(1), ring = get_arg_val<uint32_t>(2);
    const uint32_t flags = get_arg_val<uint32_t>(3), res_base = get_arg_val<uint32_t>(4), rounds = get_arg_val<uint32_t>(5);
    uint32_t wr = get_arg_val<uint32_t>(6);  // ring slot of the first burst
    const uint32_t in_base = get_arg_val<uint32_t>(7), in_step = get_arg_val<uint32_t>(8);
    const uint32_t meta_base = get_arg_val<uint32_t>(9), meta_step = get_arg_val<uint32_t>(10);
    volatile tt_l1_ptr uint32_t* ids_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags);
    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags + 16);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t ld = wr, head = 1, tail = 1, len = 0;

    for (uint32_t round = 0; round < rounds; ++round) {
        // DRAM offset (in the bank) of expert 0 of this layer
        const uint64_t src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(11 + round));
        const uint32_t base = (uint32_t)src;
        const tt_l1_ptr uint16_t* ids = reinterpret_cast<const tt_l1_ptr uint16_t*>(in_base + round * in_step);
        const tt_l1_ptr uint32_t* w = reinterpret_cast<const tt_l1_ptr uint32_t*>(in_base + round * in_step + B * TOPK * 2);
        volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base + round * meta_step);
        volatile tt_l1_ptr uint32_t* table = meta + 4;  // [experts of this core][users] fp32
        volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res_base + round * 128);
        uint16_t list[64];
        uint32_t n = 0, mine = 0;  // distinct experts so far, and this core's
        noc_async_read_one_packet_set_state<true>(src, BURST, reader);
        len = BURST;

        while (*ids_ready < round + 1) invalidate_l1_cache();
        res[0] = get_timestamp_32b();
        for (uint32_t i = 0; i < TOPK; ++i) {
            const uint32_t e = ids[i];
            rank_of[e] = ++n;
            if ((i & 3) == reader) list[mine++] = e;
        }
        const uint32_t firsts = mine;
        uint32_t e = 0, p = 0, inflight = 0, users = 0, cleaned = 0, landed = 0;
        for (;;) {
            if (e < mine && inflight < FLY && cb_pages_reservable_at_back(SYNC, inflight + 1)) {
                const uint32_t size = p == BURSTS - 1 ? LAST : BURST;
                if (size != len) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_AT_LEN_BE, size);
                    len = size;
                }
                noc_async_read_set_trid(head);
                noc_async_read_one_packet_with_state_with_trid(base, list[e] * EXPERT + p * BURST, ring + wr * BURST, head);
                wr = wr + 1 == SLOTS ? 0 : wr + 1;
                head = head == FLY ? 1 : head + 1;
                inflight++;
                if (++p == BURSTS) p = 0, ++e;
                continue;
            }
            if (inflight && ncrisc_noc_read_with_transaction_id_flushed(noc_index, tail)) {
                tail = tail == FLY ? 1 : tail + 1;
                inflight--;
                if (ld == 0) {  // a block of tiles may run over the ring's end
                    noc_async_write(ring, get_noc_addr(ring + SLOTS * BURST), APRON);
                    noc_async_write_barrier();
                }
                ld = ld + 1 == SLOTS ? 0 : ld + 1;
                cb_push_back(SYNC, 1);
                if (landed++ == 0) res[1] = get_timestamp_32b();
                continue;
            }
            if (users < B) {
                invalidate_l1_cache();
                if (*w_ready < round + 1) continue;
                const tt_l1_ptr uint16_t* id = ids + users * TOPK;
                const tt_l1_ptr uint32_t* wt = w + users * TOPK;
                if (users == 0)
                    for (uint32_t j = 0; j < firsts * B; ++j) table[j] = 0;
                for (uint32_t i = 0; i < TOPK; ++i) {
                    const uint32_t x = id[i];
                    uint32_t k = rank_of[x];
                    if (k == 0) {
                        k = rank_of[x] = ++n;
                        if (((k - 1) & 3) == reader) {
                            for (uint32_t j = 0; j < B; ++j) table[mine * B + j] = 0;
                            list[mine++] = x;
                        }
                    }
                    if (((k - 1) & 3) == reader) table[((k - 1) >> 2) * B + users] = wt[i];
                }
                if (++users == B) {
                    meta[1] = mine;
                    (void)meta[1];
                    meta[0] = round + 1;
                    res[3] = get_timestamp_32b();
                }
                continue;
            }
            if (cleaned < B) {
                for (uint32_t i = 0; i < TOPK; ++i) rank_of[ids[cleaned * TOPK + i]] = 0;
                cleaned++;
                continue;
            }
            if (e == mine && !inflight) break;
        }
        res[2] = get_timestamp_32b();
        res[4] = mine;
        res[5] = n;
    }
    noc_async_read_set_trid(0);
}
