// Prefill, shuffle, every core: its table from DRAM; on a lane core the runs for the fabric into the ring; what stays on the
// chip into place; the images of the next stages; then waits for this core's packets.
#include "p_load.hpp"
#include "p_s.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), C = B + get_common_arg_val<uint32_t>(1), S = B + get_common_arg_val<uint32_t>(2);
    const uint32_t table = get_common_arg_val<uint32_t>(3), pages = get_common_arg_val<uint32_t>(4), core = get_arg_val<uint32_t>(0);
    constexpr uint32_t PAGE = 16384;
    const uint32_t ring = S + pages * PAGE;
    W32(C + S_STAMP)[0] = get_timestamp_32b();
    // where its table lies: first page, offset there (then all of it is in that page), bytes
    const uint32_t first = get_arg_val<uint32_t>(1), off = get_arg_val<uint32_t>(2), bytes = get_arg_val<uint32_t>(3);
    for (uint32_t p = 0; p * PAGE < bytes; ++p) {
        const uint32_t i = first + p, n = bytes - p * PAGE;
        noc_async_read(get_noc_addr_from_bank_id<true>(i & 7, table + (i >> 3) * PAGE + off), S + p * PAGE, n < PAGE ? n : PAGE);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile uint32_t* h = W32(S);
    const uint32_t nl = h[0], nh = h[1], arrivals = h[2];
    volatile uint32_t* e = h + 4;
#ifdef LANE
    W32(C + S_TABLE)[0] = S;
    W32(C + S_HEAD)[0] = 0;
    W32(C + S_TAIL)[0] = 0;
    W32(C + S_TABLE)[1] = 1;  // the sender may start
    uint32_t asked = 0, landed = 0, packet = 0, fill = 0, whole = 0;  // runs asked for, landed; packets begun, bytes in it, packets landed
    while (landed < nl) {
        invalidate_l1_cache();
        if (asked < nl && asked - landed < 8 && packet - W32(C + S_TAIL)[0] < S_SLOTS) {
            volatile uint32_t* w = e + 4 * asked;
            noc_async_read_set_trid(1 + asked % 8);
            noc_async_read(get_noc_addr(w[0] & 0xff, w[0] >> 8 & 0xff, B + (w[1] & 0xffff) * 64), ring + packet % S_SLOTS * S_PKT + fill, w[2] & 0xffff);
            ++asked;
            if (w[2] & S_MORE) fill += w[2] & 0xffff;
            else fill = 0, ++packet;
        }
        if (landed < asked && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % 8))
            if (!(e[4 * landed++ + 2] & S_MORE)) W32(C + S_HEAD)[0] = ++whole;
    }
    noc_async_read_set_trid(0);
#endif
    e += 4 * nl;
    for (uint32_t i = 0; i < nh; ++i, e += 4) noc_async_read(get_noc_addr(e[0] & 0xff, e[0] >> 8 & 0xff, B + (e[1] & 0xffff) * 64), B + (e[1] >> 16) * 64, e[2]);
    noc_async_read_barrier();
    load_images(B, core, 5);
    W32(C + S_STAMP)[1] = get_timestamp_32b();
    const uint32_t want = W32(C + S_EXP)[0] + arrivals;
    W32(C + S_EXP)[0] = want;
    wait_ge(C + S_ARR, want);
    W32(C + S_STAMP)[2] = get_timestamp_32b();
}
