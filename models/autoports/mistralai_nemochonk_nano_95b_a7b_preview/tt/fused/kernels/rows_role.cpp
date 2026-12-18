// SPDX-License-Identifier: Apache-2.0
// ROWS role (mqa_block.py): converts between an L1 landing of [R,32] tiles (RT row tiles x K/32 tiles; per tile
// face0 R x 16 then face1 R x 16, bf16) and a DRAM ROW_MAJOR bf16 tensor [B, K] (one page per row). NCRISC converts;
// BRISC runs send stages (send.hpp, as feeder_role) that may wait on the semaphore NCRISC raises when done.
//
// NCRISC per-core args: mode (0 tiles -> DRAM rows, 1 DRAM rows -> tiles), wait sem (NO_SEM none), wait count,
// landing L1 address, K, B, DRAM address, round (1: round each bf16 to 1+6 mantissa bits, mode 1), done sem (raised
// by 1 on this core when the landing / the DRAM rows are complete; NO_SEM none).
#include "fused_common.hpp"
#include "send.hpp"

namespace {
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("rows_cb_stage");
constexpr uint32_t R = get_named_compile_time_arg_val("rows_R");
constexpr uint32_t RT = get_named_compile_time_arg_val("rows_RT");
}  // namespace

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_BRISC)
    ncf::ArgCursor c{0, false};
    const uint32_t n = c.next();
    for (uint32_t i = 0; i < n; ++i) {
        ncf::send_stage(c, tr, 0x10 + 2 * i);
    }
#elif defined(COMPILE_FOR_NCRISC)
    ncf::ArgCursor a{0, false};
    const uint32_t mode = a.next();
    const uint32_t wsem = a.next();
    const uint32_t wcount = a.next();
    const uint32_t land = a.next();
    const uint32_t K = a.next();
    const uint32_t B = a.next();
    const uint32_t dram = a.next();
    const uint32_t rnd = a.next();
    const uint32_t dsem = a.next();
    const uint32_t row_bytes = K * 2;
    const uint32_t KT = K / 32;
    const uint32_t stage = get_write_ptr(cb_stage);
    const uint64_t me = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    const InterleavedAddrGen<true> gen = {.bank_base_address = dram, .page_size = row_bytes};
    if (wsem != ncf::NO_SEM) {
        noc_semaphore_wait_min(ncf::sem_ptr(ncf::resolve_sem(wsem)), wcount);
    }
    tr.mark(0x60 + mode);
    if (mode == 1 && B < RT * R) {
        // rows >= B of the last row tile: zero (they reach the matvec)
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land);
        for (uint32_t i = 0; i < RT * KT * R * 16; ++i) {
            z[i] = 0;
        }
    }
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t rt = b / R, r = b % R;
        if (mode == 1) {
            noc_async_read(get_noc_addr(b, gen), stage, row_bytes);
            noc_async_read_barrier();
            if (rnd) {
                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                for (uint32_t i = 0; i < K / 2; ++i) {
                    const uint32_t v = w[i];
                    const uint32_t lo = ((v & 0xFFFFu) + 1u) & 0xFFFEu;
                    const uint32_t hi = (((v >> 16) + 1u) & 0xFFFEu) << 16;
                    w[i] = hi | lo;
                }
            }
        }
        for (uint32_t k = 0; k < KT; ++k) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t t = land + ((rt * KT + k) * R * 32 + f * R * 16 + r * 16) * 2;
                const uint32_t s = stage + (k * 32 + f * 16) * 2;
                if (mode == 1) {
                    noc_async_read(me | s, t, 32);
                } else {
                    noc_async_read(me | t, s, 32);
                }
            }
        }
        noc_async_read_barrier();
        if (mode == 0) {
            noc_async_write(stage, get_noc_addr(b, gen), row_bytes);
            noc_async_write_barrier();
        }
    }
    tr.mark(0x62 + mode);
    if (dsem != ncf::NO_SEM) {
        noc_semaphore_inc(me | ncf::resolve_sem(dsem), 1);
        noc_async_atomic_barrier();
    }
#endif
}
