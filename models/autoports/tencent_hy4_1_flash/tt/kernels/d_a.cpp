// K core of the DSA layers, data movement A (NoC 0): streams the pooled keys of its KV blocks, then its half of the units
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_dm.h"
using namespace dsa;
void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), B = arg(A_B), chip = arg(A_CHIP), N = arg(A_N);
    constexpr uint32_t FLY = 8;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    uint32_t w = 0;  // ring page
    for (uint32_t it = 0; it < N; ++it) {
        volatile tt_l1_ptr uint32_t *t = W(B + TABLE + it * 32), *st = W(B + STAMPS + it * 192);
        const uint32_t pos = t[T_POS], own = pos >> 2, n = groups_of(own, chip), key = t[T_KEY];
        volatile tt_l1_ptr uint16_t* pt = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + PT + t[T_SLOT] * 8192);
        st[0] = get_timestamp_32b();
        if (own > PRIOR) {
            const uint32_t nb = (n + 15) >> 4, mine = nb > me ? (nb - me + K - 1) / K : 0;
            uint32_t q = 0, fly = 0, head = 1, tail = 1;
            while (q < mine || fly) {
                if (q < mine && fly < FLY && cb_pages_reservable_at_back(KR, fly + 1)) {
                    const uint32_t p = pt[me + q * K];
                    noc_async_read_set_trid(head);
                    noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(p & 7, key + (p >> 3) * KEYPAGE), B + KRING + w * KEYPAGE, KEYPAGE);
                    w = (w + 1) % RINGP;
                    head = head == FLY ? 1 : head + 1;
                    ++fly;
                    ++q;
                } else if (fly && ncrisc_noc_read_with_transaction_id_flushed(noc_index, tail)) {
                    tail = tail == FLY ? 1 : tail + 1;
                    --fly;
                    cb_push_back(KR, 1);
                }
            }
            noc_async_read_set_trid(0);
            for (; q & 3; ++q) {  // the scores are computed for 4 blocks at a time
                cb_reserve_back(KR, 1);
                cb_push_back(KR, 1);
                w = (w + 1) % RINGP;
            }
        }
        st[1] = get_timestamp_32b();  // keys read
        Units u{B, me, 0, DONE_A, t[T_LAT], it + 1};
        u.run(pos, (own & 3) == chip, DONE_B);
        st[2] = get_timestamp_32b();  // P sent
        if (me < COLS) send_columns(B, me, 0);
        st[3] = get_timestamp_32b();
        noc_async_writes_flushed();
    }
    noc_async_full_barrier();
}
