// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace product_dma {
// A 768-wide BF16 row spans eight disjoint 192-byte W2 outputs.
// The latent input is dense. Each scattered product occupies a
// 2048-byte page with the same live prefix and a separate zero tail.
template <uint32_t page>
struct Stripe {
    static_assert(page == 1536 || page == 2048);
    uint64_t base[8];

    template <typename Accessor>
    Stripe(const Accessor& tensor, uint32_t column) {
        // Interleaved DRAM. After one full bank cycle, each local
        // address advances by a single aligned page.
        for (uint32_t b = 0; b < 8; ++b) {
            base[b] = tensor.get_noc_addr(b) + 192 * column;
        }
    }

    inline uint64_t address(uint32_t row) const { return base[row & 7] + (row >> 3) * page; }

    template <typename Entry>
    inline void fetch(Entry entry, uint32_t count, uint32_t dst) const {
        static_assert(page == 1536);
#pragma GCC unroll 2
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read_one_packet(address(entry[2 + i] / 10), dst + 192 * i, 192);
        }
    }

    template <typename Entry>
    inline void scatter(Entry entry, uint32_t count, uint32_t src) const {
        static_assert(page == 2048 && noc_mode == DM_DEDICATED_NOC);
        // The write command buffer is private to this RISC. No
        // intervening write or barrier can change its packet length
        // or observe the counters before the entire group is issued.
        noc_assert_ret_addr_mid_matches(noc_index, write_cmd_buf, base[0]);
        noc_async_write_one_packet_set_state(base[0], 192);
#pragma GCC unroll 2
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t from = src + 192 * i;
            const uint64_t to = address(entry[2 + i]);
            tt_buf_rw::note_opaque();
            RECORD_NOC_EVENT_WITH_ADDR(NocEventType::WRITE_, from, to, 192, NOC_UNICAST_WRITE_VC, false, noc_index);
            WAYPOINT("NWPW");
            DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc_index, to, from, 192);
            noc_assert_ret_addr_mid_matches(noc_index, write_cmd_buf, to);
            noc_write_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDl, CQ_NOC_SEND, CQ_NOC_WAIT, false>(
                noc_index, from, to);
            WAYPOINT("NWPD");
        }
        // Nonposted unicast. Retain the same write barrier before
        // recycling CB17 and announcing the 24-way panel watermark.
        noc_increment_nonposted_writes_issued(noc_index, count);
        noc_increment_nonposted_writes_acked(noc_index, count);
    }
};
}  // namespace product_dma
