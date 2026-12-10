// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d, regime flat_rows: the data-movement kernel (R threads, no ring, no writer kernel beside it).
// flat_rows_compute.cpp describes the regime and the cluster's per-call buffer.
//
//   stage     once NEO 0's packer has published the band's -inf ("band cleared", flag word 0), the band rows inside the
//             image are read into the band: image row (band row 0's + u) lands at band stick u * pitch + left, W
//             sticks. The host hands the rows over as segments, runs of consecutive band rows that lie in one shard of
//             the input (the cluster's own shard, or a neighbour's for the halo): the shard's core, the L1 address of
//             the run's first stick, the band row and the row count. A segment latches its source once and issues one
//             read a row (the rows are W sticks apart in the shard and pitch sticks apart in the band); thread k takes
//             segments k, k + R, .... A row outside the image is in no segment: it stays -inf. Then the thread's "band
//             staged" flag word.
//             An input interleaved in L1 (FLAT_BANKS: the L1 banks) has no rows in one place: a band row is W stick
//             pieces, the cluster's stick out of each full-C page, and the pages are dealt over the banks. The
//             cluster's one segment is then its pages, walked in runs of one bank: the bank latched once a run through
//             the input's accessor (BankView), a read a piece. Where the banks outnumber the threads (FLAT_PAGE_ORDER)
//             the pages are walked in page order instead, thread k the pages k, k + R, ..., each piece with its own
//             bank.
// The thread ends with its stage-in: the NEOs' packers write the result shard themselves (pack_rows.h).
//
// The thread executes as little as it can before its first read: on this part a data-movement thread starts well
// after the compute threads, and everything it does before the band is staged is on the call's critical path. So the
// host hands it the rows as segments (a stateless read per stretch of a row through the input's accessor is slower),
// and, because the firmware hands a data-movement thread its runtime args through the uncached alias of L1
// (firmware_common.h, firmware_config_init), where every load is slow, what a thread needs before its first read is
// laid out by the host as pairs at 8-byte boundaries, one 64-bit load each (`arg_pair`: three loads where there were
// six).
//
// Every transfer carries the user transaction id and one barrier closes each phase.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t W = get_arg(args::img_w);
    constexpr uint32_t pitch = get_arg(args::pitch);
    constexpr uint32_t S = get_arg(args::stick_bytes);
    constexpr uint32_t flags_off = get_arg(args::flags_off);
    constexpr uint32_t segs_max = get_arg(args::stage_segs);  // the segments of the cluster with the most
    constexpr NocOptVals txn = {.trid = 0};
    // A row's read is one packet where a row fits one (its length latched with the source); else the length a read.
    constexpr uint32_t row_bytes = W * S;
    constexpr uint32_t row_packet = row_bytes <= NOC_MAX_BURST_SIZE ? row_bytes : NOC_MAX_BURST_SIZE + 1;
    static_assert(pitch >= W);

    // Two runtime args side by side at an 8-byte boundary, in one load (the host's order: `reader_rt`). A base that is
    // not 8-byte aligned (the reader not the first kernel of its group) takes two.
    static_assert(args::flat_addr.byte_offset % 8 == 0 && args::flat_epoch.byte_offset == args::flat_addr.byte_offset + 4 &&
                  args::seg0_xy.byte_offset % 8 == 0, "the reader's runtime args are pairs at 8-byte boundaries");
    auto arg_pair = [](const uint32_t byte_offset) __attribute__((always_inline)) -> uint64_t {
        const uintptr_t at = get_arg_addr(byte_offset / sizeof(uint32_t));
        if (__builtin_expect((at & 7u) == 0, 1)) {
            return *reinterpret_cast<volatile uint64_t*>(at);
        }
        const volatile uint32_t* const w = reinterpret_cast<volatile uint32_t*>(at);
        const uint32_t lo = w[0];
        return lo | static_cast<uint64_t>(w[1]) << 32;
    };
    const uint64_t head = arg_pair(args::flat_addr.byte_offset);
    const uint32_t buf = static_cast<uint32_t>(head);
    const uint32_t epoch = static_cast<uint32_t>(head >> 32);
    const uint32_t t = R == 1 ? 0 : get_my_thread_id();
    Noc noc;
    const CoreLocalMem<uint8_t> local_l1(uintptr_t{0});
    auto flag = [&](const uint32_t i) __attribute__((always_inline)) -> volatile uint32_t* {
        return reinterpret_cast<volatile uint32_t*>(buf + flags_off + i * 16 + MEM_L1_UNCACHED_BASE);
    };

    // The band's -inf has landed (NEO 0 packs every tile of the band).
    while (*flag(0) != epoch) {
    }
    {
        // Segment s is four consecutive runtime args (the host's schema): its shard's core (x | y << 16), the L1
        // address of its first stick there, its first stick's byte offset in the buffer, its rows. Read where used,
        // as the pairs (xy, src) and (dst, rows).
        static_assert(args::seg1_xy.byte_offset == args::seg0_xy.byte_offset + 16 &&
                      args::seg0_rows.byte_offset == args::seg0_xy.byte_offset + 12, "a segment is four args in a row");
#ifdef FLAT_BANKS
        // The cluster's one segment: its pages [page0, page0 + pages) of the tensor, W a band row; page f lies on bank
        // f % banks at the bank's page f / banks, and the cluster's stick ch_off bytes into it. Run i is the pages
        // page0 + i, page0 + i + step, ...: one bank (step is a multiple of the banks: the banks, times the threads that
        // share one where the threads outnumber the banks), so its source is latched once and a piece is one read;
        // thread k takes runs k, k + R, .... Page page0 + g lands at band stick (g / W) * pitch + g % W of the first.
        constexpr uint32_t banks = FLAT_BANKS;
        constexpr uint32_t page_stride = get_arg(args::in_page_stride);
        static_assert(banks == NUM_L1_BANKS, "the host's count of L1 banks is the part's");
        constexpr uint32_t share = (R + banks - 1) / banks;
        constexpr uint32_t step = banks * share;
        constexpr uint32_t dj = step % W;
        constexpr uint32_t dst_step = ((step / W) * pitch + dj) * S;
        (void)segs_max;
        const uint64_t seg_a = arg_pair(args::seg0_xy.byte_offset), seg_b = arg_pair(args::seg0_xy.byte_offset + 8);
        const uint32_t page0 = static_cast<uint32_t>(seg_a);
        const uint32_t ch_off = static_cast<uint32_t>(seg_a >> 32);
        const uint32_t dst0 = buf + static_cast<uint32_t>(seg_b);
        const uint32_t pages = static_cast<uint32_t>(seg_b >> 32);
        const auto acc_in = TensorAccessor(tensor::input);
        const BankView in_banks(acc_in);
#ifdef FLAT_PAGE_ORDER
        // Thread t takes the pages t, t + R, ... in page order, so the pieces a cluster has out at any time are spread
        // over the banks (in runs of one bank the eight clusters that hold one tile of channels each of the same pages
        // ask one bank for a run's pieces in a row). The tag and the packet length are latched once a thread; a piece
        // then names its own bank.
        // Raw NoC (the library's own two functions under Noc::set_async_read_state and Noc::async_read_with_state,
        // called directly): ncrisc_noc_read_set_state without a length writes the bank's coordinates alone, and
        // ncrisc_noc_read_with_state is the stateful one-packet issue, on the address the accessor gave once. Through
        // the Noc object a piece with its own bank is a latch and a stateful read, which write the length and the tag
        // again and take the address from the bank tables twice, and the thread is bound by what it executes a piece:
        // the direct calls measured faster than that, than the library's stateless read a piece (Noc::async_read: five
        // register writes), and than the public one-packet state setter (coordinates and length) where a piece's bank
        // is not the bank of the piece before.
        (void)step;
        (void)dj;
        (void)dst_step;
        using Banks = std::remove_cv_t<decltype(in_banks)>;
        const uint8_t noc_id = noc.get_noc_id();
        noc.set_async_read_state<NocOptions::TXN_ID, S>(in_banks, S, {.bank_id = 0, .offset_bytes = 0}, txn);
        if (t < pages) {
            const uint32_t q = (page0 + t) / banks;
            uint32_t bank = page0 + t - q * banks;
            uint32_t off = q * page_stride + ch_off;
            uint32_t j = t % W;
            uint32_t dst = dst0 + ((t / W) * pitch + j) * S;
            for (uint32_t g = t; g < pages; g += R) {
                const uint64_t src = noc_traits_t<Banks>::template src_addr<Noc::AddressType::NOC>(
                    in_banks, noc, {.bank_id = bank, .offset_bytes = off});
                ncrisc_noc_read_set_state<noc_mode, false, false>(noc_id, read_cmd_buf, src);
                ncrisc_noc_read_with_state<noc_mode, true, true>(noc_id, read_cmd_buf, static_cast<uint32_t>(src), dst);
                bank += R % banks;
                off += (R / banks) * page_stride;
                if (bank >= banks) {  // the banks' next page
                    bank -= banks;
                    off += page_stride;
                }
                j += R % W;
                dst += ((R / W) * pitch + R % W) * S;
                if (j >= W) {  // the next band row
                    j -= W;
                    dst += (pitch - W) * S;
                }
            }
        }
#else
        for (uint32_t i = t; i < step && i < pages; i += R) {
            const uint32_t q = (page0 + i) / banks;
            const uint32_t bank = page0 + i - q * banks;
            uint32_t off = q * page_stride + ch_off;
            uint32_t j = i % W;
            uint32_t dst = dst0 + ((i / W) * pitch + j) * S;
            noc.set_async_read_state<NocOptions::TXN_ID, S>(in_banks, S, {.bank_id = bank, .offset_bytes = off}, txn);
            for (uint32_t g = i; g < pages; g += step, off += share * page_stride) {
                const CoreLocalMem<uint8_t> to(uintptr_t{dst});
                noc.async_read_with_state<NocOptions::DEFAULT, S>(
                    in_banks, to, S, {.bank_id = bank, .offset_bytes = off}, {.offset_bytes = 0});
                j += dj;
                dst += dst_step;
                if (j >= W) {  // the next band row
                    j -= W;
                    dst += (pitch - W) * S;
                }
            }
        }
#endif
#else
        for (uint32_t s = t; s < segs_max; s += R) {
            const uint64_t seg_b = arg_pair(args::seg0_xy.byte_offset + 16 * s + 8);  // dst, rows
            const uint32_t rows = static_cast<uint32_t>(seg_b >> 32);
            if (rows == 0) {
                continue;
            }
            const uint64_t seg_a = arg_pair(args::seg0_xy.byte_offset + 16 * s);  // xy, src
            const uint32_t xy = static_cast<uint32_t>(seg_a);
            uint32_t src = static_cast<uint32_t>(seg_a >> 32);
            uint32_t dst = buf + static_cast<uint32_t>(seg_b);
            noc.set_async_read_state<NocOptions::TXN_ID, row_packet>(
                UnicastEndpoint{}, row_bytes, {.noc_x = xy & 0xffffu, .noc_y = xy >> 16, .addr = src}, txn);
            for (uint32_t i = 0; i < rows; ++i, src += row_bytes, dst += pitch * S) {
                const CoreLocalMem<uint8_t> to(uintptr_t{dst});
                noc.async_read_with_state<NocOptions::DEFAULT, row_packet>(
                    local_l1, to, row_bytes, {.offset_bytes = src}, {.offset_bytes = 0});
            }
        }
#endif
    }
    noc.async_read_barrier<NocOptions::TXN_ID>(txn);
    *flag(C + t) = epoch;
    asm volatile("fence" ::: "memory");

    // Every transfer carried the user id: the hart's tag register is already handed back. Kept explicit.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
