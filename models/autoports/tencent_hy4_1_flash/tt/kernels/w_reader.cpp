// W core, data movement: streams one contiguous extent of one DRAM bank into the weight ring, 16 KB per burst.
// The ring is followed by an apron that repeats its first bytes, so a block of tiles may run over the ring's end.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t BURST = 16384, SYNC = get_compile_time_arg_val(0), SLOTS = get_compile_time_arg_val(1), APRON = get_compile_time_arg_val(2);
    constexpr uint32_t FLY = get_compile_time_arg_val(3);  // bursts in flight, one transaction id each
    const uint32_t bank = get_arg_val<uint32_t>(0), addr = get_arg_val<uint32_t>(1), bursts = get_arg_val<uint32_t>(2);
    const uint32_t ring = get_arg_val<uint32_t>(3), vc = get_arg_val<uint32_t>(4), out = get_arg_val<uint32_t>(5), id = get_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* res = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
    res[0] = id;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const uint64_t src = get_noc_addr_from_bank_id<true>(bank, addr);
    noc_async_read_one_packet_set_state<true>(src, BURST, vc);
    const uint32_t base = (uint32_t)src;
    uint32_t issued = 0, landed = 0, wr = 0, ld = 0, head = 1, tail = 1;
    res[1] = get_timestamp_32b();
    while (landed < bursts) {
        while (issued < bursts && issued - landed < FLY) {
            cb_reserve_back(SYNC, issued - landed + 1);  // slots in flight are reserved, not pushed
            noc_async_read_set_trid(head);
            noc_async_read_one_packet_with_state_with_trid(base, issued * BURST, ring + wr * BURST, head);
            wr = wr + 1 == SLOTS ? 0 : wr + 1;
            head = head == FLY ? 1 : head + 1;
            issued++;
        }
        noc_async_read_barrier_with_trid(tail);
        tail = tail == FLY ? 1 : tail + 1;
        if (ld == 0) {
            noc_async_write(ring, get_noc_addr(ring + SLOTS * BURST), APRON);
            noc_async_write_barrier();
        }
        ld = ld + 1 == SLOTS ? 0 : ld + 1;
        cb_push_back(SYNC, 1);
        landed++;
    }
    res[2] = get_timestamp_32b();
    noc_async_read_set_trid(0);
}
