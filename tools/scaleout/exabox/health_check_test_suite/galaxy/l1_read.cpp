// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The kernel of l1_read.py, for one data-movement RISC of every worker core: fill the buffer with a pattern, then read the
// core's whole L1 through its own NoC port again and again, and look at the core's ECC counters after every pass. After an
// error the buffer is written again, or the row itself when it is not in the buffer, so that a flipped bit that only stayed
// in L1 is seen once and a weak cell again. The ECC interrupt is off while it runs: the firmware's handler would halt the
// core at an uncorrectable error, and here such an error is a result.
#include "api/dataflow/dataflow_api.h"
#include "hostdev/l1_ecc_halt_constants.h"

constexpr uint32_t AT = get_compile_time_arg_val(0), BYTES = get_compile_time_arg_val(1);
constexpr uint32_t OUT_AT = get_compile_time_arg_val(2), END = get_compile_time_arg_val(3);  // END: of the L1 read
constexpr uint32_t PACKET = 16384, LAST = AT + BYTES - PACKET;  // the reads land in the buffer's last packet
constexpr uint32_t CTRL = RISCV_DEBUG_REG_ECC_CTRL, CLR = ECC_CTRL_COUNTS_CLR | ECC_CTRL_IRQ_CLR, ROW_BYTES = 512;
enum { LAUNCH, PASSES, HITS, WEAK, FILLED, SINGLE, DOUBLE, ROW, BANKS, NODE };  // the core's results, as in l1_read.py

static volatile uint32_t& reg(uint32_t a) { return *reinterpret_cast<volatile uint32_t*>(a); }
static uint32_t seen[END / ROW_BYTES / 32 + 1];  // a bit per row with an error in this launch: it was written since
static uint32_t view(EccView v) {
    reg(CTRL) = uint32_t(v);  // with no interrupt enabled
    (void)uint32_t(reg(CTRL));
    return reg(RISCV_DEBUG_REG_ECC_STATUS);
}

void kernel_main() {
    const uint32_t launch = get_arg_val<uint32_t>(0), pattern = get_arg_val<uint32_t>(1), ms = get_arg_val<uint32_t>(2);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(OUT_AT);
    for (uint32_t i = 0; i < 16; ++i) {
        out[i] = 0;
    }
    const uint32_t armed = reg(CTRL) & ~(ECC_CTRL_VIEW_MASK | CLR);
    view(EccView::L1_COUNTS);
    auto fill = [&] {
        auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(AT);
        for (uint32_t i = 0; i < BYTES / 4; i += 4) {
            p[i] = pattern;
            p[i + 1] = pattern;
            p[i + 2] = pattern;
            p[i + 3] = pattern;
        }
        (void)uint32_t(p[BYTES / 4 - 1]);  // every write has landed: its errors, in L1 never written, count as before
        asm volatile("fence" ::: "memory");
    };
    fill();
    uint32_t last = view(EccView::L1_COUNTS);  // the counters wrap: only a change says something
    uint32_t passes = 0, hits = 0, weak = 0, in_buffer = 0, single = 0, twice = 0, row = 0xFFFF, banks = 0;
    const uint32_t start = get_timestamp_32b();
    while (get_timestamp_32b() - start < ms * 1350000) {
        for (uint32_t a = 0; a < END; a += PACKET) {
            noc_async_read(get_noc_addr(a), LAST, a + PACKET > END ? END - a : PACKET);
        }
        noc_async_read_barrier();
        ++passes;
        const uint32_t s = view(EccView::L1_COUNTS);
        if ((s ^ last) & (ECC_DBE_COUNT_MASK | ECC_DBE_OVERFLOW_MASK | ECC_SBE_COUNT_MASK)) {
            const uint32_t v3 = view(EccView::LAST_L1_ERROR_BANKS_0_15), v6 = view(EccView::LAST_L1_ERROR_BANKS_16_31);
            const uint32_t at = v3 & ECC_LAST_ERR_VALID_MASK ? v3 & ECC_LAST_ERR_ROW_MASK : 0xFFFF;
            const uint32_t two = (s - last) & ECC_DBE_COUNT_MASK, place = at * ROW_BYTES;
            if (at != 0xFFFF && place >= END) {  // the hardware's scrubber counts errors in the unpopulated rows
                last = s;
                continue;
            }
            const bool filled = place >= AT && place + ROW_BYTES <= AT + BYTES;
            ++hits;
            if (at != 0xFFFF) {
                weak += (seen[at / 32] >> at % 32 & 1) || (two && filled);
                seen[at / 32] |= 1u << at % 32;
            }
            in_buffer += filled;
            single +=
                (((s & ECC_SBE_COUNT_MASK) - (last & ECC_SBE_COUNT_MASK)) & ECC_SBE_COUNT_MASK) >> ECC_SBE_COUNT_SHIFT;
            twice += two;
            row = at;
            banks = (v3 & ECC_LAST_ERR_BANKS_MASK) >> ECC_LAST_ERR_BANKS_SHIFT | (v6 & ECC_LAST_ERR_BANKS_MASK) << 4;
            if (place < END && !filled) {  // over the NoC: a RISC must not load an uncorrectable word
                noc_async_read(get_noc_addr(place), LAST, ROW_BYTES);
                noc_async_read_barrier();
                noc_async_write(LAST, get_noc_addr(place), ROW_BYTES);
                noc_async_write_barrier();
            }
            fill();
            last = view(EccView::L1_COUNTS);
        }
    }
    out[PASSES] = passes;
    out[HITS] = hits;
    out[WEAK] = weak;
    out[FILLED] = in_buffer;
    out[SINGLE] = single;
    out[DOUBLE] = twice;
    out[ROW] = row;
    out[BANKS] = banks;
    out[NODE] = NOC_CMD_BUF_READ_REG(0, 0, NOC_NODE_ID);
    reg(CTRL) = CLR;
    reg(CTRL) = armed | uint32_t(EccView::L1_COUNTS);
    out[LAUNCH] = launch + 1;
}
