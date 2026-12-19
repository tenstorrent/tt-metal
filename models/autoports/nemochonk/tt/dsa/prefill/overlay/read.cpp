// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// The original decode layout has three contiguous slots per bank.
// Rotate banks first so all six cores pull different banks in a wave.
template <uint32_t Start, uint32_t Tiles, uint32_t Chunk>
static inline void read_pass(uint32_t begin) {
    constexpr uint32_t packet = Chunk * 1024;
    constexpr uint32_t depth = 48 / Chunk;
    static_assert(Tiles % Chunk == 0 && 48 % Chunk == 0);
    for (uint32_t wave = 0; wave < 4; ++wave) {
        const uint32_t t = get_arg_val<uint32_t>(0) + 6 * wave;
        const uint64_t base = get_noc_addr_from_bank_id<true>(t % 8, get_arg_val<uint32_t>(1));
        const uint32_t offset = (416 * (t / 8) + Start) * 2048;
        noc_async_read_one_packet_set_state<true>(base, packet, get_arg_val<uint32_t>(2 + wave));
        uint32_t write = get_write_ptr(1), previous = 0, next = 1;
        for (uint32_t panel = 0; panel < 8; ++panel) {
            for (uint32_t k = 0; k < Tiles; k += Chunk) {
                cb_reserve_back(1, previous ? 2 * Chunk : Chunk);
                noc_async_read_set_trid(next);
                for (uint32_t i = 0; i < 2; ++i) {
                    noc_async_read_one_packet_with_state_with_trid(
                        base, offset + k * 2048 + i * packet, write + i * packet, next);
                }
                write += Chunk * 2048;
                if (write == begin + 48 * 2048) {
                    write = begin;
                }
                if (previous) {
                    noc_async_read_barrier_with_trid(previous);
                    cb_push_back(1, Chunk);
                }
                previous = next;
                next = next == depth ? 1 : next + 1;
            }
        }
        noc_async_read_barrier_with_trid(previous);
        cb_push_back(1, Chunk);
    }
}

void kernel_main() {
#ifdef DSA_GATE_SIX
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(DSA_GATE_SIX)), 1);
#endif
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const uint32_t begin = get_write_ptr(1);
    read_pass<0, 288, 12>(begin);
    read_pass<288, 128, 8>(begin);
}
