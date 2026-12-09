// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rm_dm_only_convert: bf16 -> uint8 ROW_MAJOR typecast done entirely on a data-movement RISC-V.
//
// Replaces R2's reader compaction -> SFPU pseudo-tile -> writer expansion with ONE in-place pass per staged
// block: each staged row slot (aligned page, bank-run order) holds W bf16 values; the RISC rewrites the slot's
// leading bytes with the W uint8 results (slot i of the out stride `out_slot`), and the bank runs are written
// straight out of the same staging ring. No compute kernel, no pseudo-tiles.
//
// No helper is bypassed: there is no dataflow/compute helper for an interleaved RM bank-run stream nor for a
// RISC-V elementwise conversion; the NoC calls are the same raw TensorAccessor calls R2 already uses.
//
// Conversion (proved equal to the CURRENT op over all 65536 bf16 patterns on device, test_lutgen.py):
//   u8 = low byte of (sign ? -trunc(|x|) : trunc(|x|)), with 0 when |x| < 1 or exponent >= 142 (incl. inf/NaN).
//   mode 0 (lut): 64 KiB table in L1 indexed by the bf16 bit pattern (table produced by the current op).
//   mode 1 (int): the exact integer re-implementation below.
//
// In-place is safe for any W: out slot stride <= in slot stride, out row i bytes [i*oa, i*oa+W) never reach an
// unread input word (each out word j is stored after input words 2j, 2j+1 of the same row were loaded).
//
// role 0 (full): this RISC reads, converts and writes its own row range on its own NoC (ring of nbuf blocks).
// role 1 (reader): reads (+ converts if conv_here) blocks into the ring, signals cb_sync.
// role 2 (writer): waits cb_sync, (+ converts if conv_here), writes the block, frees the ring slot.
// lut_role: 0 = no LUT (int mode), 1 = load the LUT and publish it via cb_lut, 2 = wait for the other RISC's LUT.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#if defined(RC_EP)  // Perf 2 coordinator: the op's graduated writer endpoint split
#include "../../../kernels/gen_typecast_dram_endpoint.hpp"
#define EPA(x) ep.apply(x)
#else
#define EPA(x) (x)
#endif
#if defined(RC_ZONES)
#include "api/debug/kernel_profiler.hpp"
#define RC_CONV_ZONE() DeviceZoneScopedSumN1("CONV")
#else
#define RC_CONV_ZONE()
#endif

namespace {

FORCE_INLINE uint32_t cvt_int(uint32_t h) {
    const uint32_t e = (h >> 7) & 0xff;
    const uint32_t m = (h & 0x7f) | 0x80;
    uint32_t k = e - 127;
    k = k < 15 ? k : 15;  // k = 15 (|x| < 1 or exponent >= 142): (m << 15) >> 7 has a zero low byte
    const uint32_t mag = (m << k) >> 7;
    const uint32_t s = 0u - (h >> 15);
    return (mag ^ s) - s;  // low byte = two's-complement low byte of the signed truncation
}

template <uint32_t mode>
FORCE_INLINE uint32_t cvt(const uint8_t* lut, uint32_t h) {
    if constexpr (mode == 0 || mode == 4) {
        return lut[h];
    } else {
        return cvt_int(h);
    }
}

// Convert `rows` staged rows in place: input slot stride in_slot, output slot stride out_slot (<= in_slot).
template <uint32_t W, uint32_t in_slot, uint32_t out_slot, uint32_t mode>
FORCE_INLINE void convert_block(uint32_t base, uint32_t rows, const uint8_t* lut, uint32_t out_base = 0xFFFFFFFFu) {
    // base: first input row slot; out_base: first output row slot (defaults to base). Callers converting a
    // sub-range of slots [s0, s0+n) pass base = buf + s0*in_slot, out_base = buf + s0*out_slot.
    const uint32_t obase = out_base == 0xFFFFFFFFu ? base : out_base;
    RC_CONV_ZONE();
    if constexpr (mode == 2) {
        return;  // ablation only (output wrong): measures the pure NoC pipeline
    } else if constexpr (mode == 3) {
        riscv_wait(rows * 32);  // ablation only: RISC busy as long as the LUT convert, without touching L1
    } else if constexpr (W == 3 && mode == 4) {
        // LUT, 4 rows per step, software-pipelined: the 8 data loads of step i+1 are issued before the 12 table
        // loads of step i are consumed, so load latencies overlap (in-order core, non-blocking loads).
        uint32_t src = base;
        uint32_t i = 0;
        for (; i + 4 <= rows; i += 4) {
            const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
            const uint32_t a0 = s[0], a1 = s[1];
            const uint32_t c0 = s[in_slot / 4], c1 = s[in_slot / 4 + 1];
            const uint32_t e0 = s[2 * in_slot / 4], e1 = s[2 * in_slot / 4 + 1];
            const uint32_t g0 = s[3 * in_slot / 4], g1 = s[3 * in_slot / 4 + 1];
            const uint32_t x0 = lut[a0 & 0xffff], x1 = lut[a0 >> 16], x2 = lut[a1 & 0xffff];
            const uint32_t y0 = lut[c0 & 0xffff], y1 = lut[c0 >> 16], y2 = lut[c1 & 0xffff];
            const uint32_t z0 = lut[e0 & 0xffff], z1 = lut[e0 >> 16], z2 = lut[e1 & 0xffff];
            const uint32_t w0 = lut[g0 & 0xffff], w1 = lut[g0 >> 16], w2 = lut[g1 & 0xffff];
            auto* d = reinterpret_cast<tt_l1_ptr uint32_t*>(obase + (src - base) / in_slot * out_slot);
            d[0] = x0 | (x1 << 8) | (x2 << 16);
            d[out_slot / 4] = y0 | (y1 << 8) | (y2 << 16);
            d[2 * out_slot / 4] = z0 | (z1 << 8) | (z2 << 16);
            d[3 * out_slot / 4] = w0 | (w1 << 8) | (w2 << 16);
            src += 4 * in_slot;
        }
        for (; i < rows; ++i) {
            const uint32_t a0 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[0];
            const uint32_t a1 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[1];
            reinterpret_cast<tt_l1_ptr uint32_t*>(src)[0] =
                lut[a0 & 0xffff] | (lut[a0 >> 16] << 8) | (lut[a1 & 0xffff] << 16);
            src += in_slot;
        }
    } else if constexpr (W == 3) {
        uint32_t src = base;
        uint32_t dst = obase;
#pragma GCC unroll 2
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t w0 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[0];
            const uint32_t w1 = reinterpret_cast<const tt_l1_ptr uint32_t*>(src)[1];
            const uint32_t b0 = cvt<mode>(lut, w0 & 0xffff);
            const uint32_t b1 = cvt<mode>(lut, w0 >> 16);
            const uint32_t b2 = cvt<mode>(lut, w1 & 0xffff);
            reinterpret_cast<tt_l1_ptr uint32_t*>(dst)[0] = (b0 & 0xff) | ((b1 & 0xff) << 8) | ((b2 & 0xff) << 16);
            src += in_slot;
            dst += out_slot;
        }
    } else {
        constexpr uint32_t in_words = (W + 1) / 2;  // input words touched (last may be half)
        constexpr uint32_t out_words = (W + 3) / 4;
        uint32_t src = base;
        uint32_t dst = obase;
        for (uint32_t i = 0; i < rows; ++i) {
            const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src);
            auto* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
            for (uint32_t j = 0; j < out_words; ++j) {
                const uint32_t wa = s[2 * j];
                const uint32_t wb = (2 * j + 1 < in_words) ? s[2 * j + 1] : 0;
                d[j] = (cvt<mode>(lut, wa & 0xffff) & 0xff) | ((cvt<mode>(lut, wa >> 16) & 0xff) << 8) |
                       ((cvt<mode>(lut, wb & 0xffff) & 0xff) << 16) | ((cvt<mode>(lut, wb >> 16) & 0xff) << 24);
            }
            src += in_slot;
            dst += out_slot;
        }
    }
}

// Rows held by the first runs/2 bank runs of a block (staging order), runs = min(rows, nb).
FORCE_INLINE uint32_t half_rows(uint32_t rows, uint32_t nb) {
    const uint32_t runs = rows < nb ? rows : nb;
    const uint32_t q = rows / nb;
    const uint32_t r = rows - q * nb;
    const uint32_t j = runs / 2;
    return j * q + (j < r ? j : r);
}

// Bank runs of a block of `rows` rows (same layout as R2's for_each_run): run j = rows j, j+nb, ...
template <typename Fn>
FORCE_INLINE void for_each_run(uint32_t rows, uint32_t nb, Fn&& fn) {
    const uint32_t runs = rows < nb ? rows : nb;
    const uint32_t q = rows / nb;
    const uint32_t r = rows - q * nb;
    for (uint32_t j = 0; j < runs; ++j) {
        fn(j, j * q + (j < r ? j : r), q + (j < r ? 1 : 0));
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t in_slot = get_compile_time_arg_val(0);
    constexpr uint32_t out_slot = get_compile_time_arg_val(1);
    constexpr uint32_t W = get_compile_time_arg_val(2);
    constexpr uint32_t rows_per_block = get_compile_time_arg_val(3);
    constexpr uint32_t nbuf = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ring = get_compile_time_arg_val(5);
    constexpr uint32_t cb_lut = get_compile_time_arg_val(6);
    constexpr uint32_t mode = get_compile_time_arg_val(7);
    constexpr uint32_t role = get_compile_time_arg_val(8);
    constexpr uint32_t conv_here = get_compile_time_arg_val(9);
    constexpr uint32_t lut_role = get_compile_time_arg_val(10);
    constexpr uint32_t lut_page = get_compile_time_arg_val(11);
    constexpr uint32_t lut_pages = get_compile_time_arg_val(12);
    constexpr uint32_t cb_sync = get_compile_time_arg_val(13);
    constexpr uint32_t per_run = get_compile_time_arg_val(14);    // role 0: convert + write one bank run at a time
    constexpr uint32_t conv_only = get_compile_time_arg_val(15);  // ablation: no NoC in the block loop
    constexpr uint32_t split = get_compile_time_arg_val(16);      // roles 1/2: reader converts even, writer odd blocks
    constexpr uint32_t lag_free = get_compile_time_arg_val(17);   // role 6: release slots one block late (write trids)
    constexpr auto src_args = TensorAccessorArgs<18>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto lut_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t lut_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    const auto src = TensorAccessor(src_args, src_addr, in_slot);
    const auto dst = TensorAccessor(dst_args, dst_addr, out_slot);
#if defined(RC_EP)
    gen_ep::WriteEndpointSplit ep;
    ep.init();
#endif
    const uint32_t nb = src.contiguous_page_stride();
    // roles 5/6 (TRISC convert): ring and LUT live in a host-allocated L1 scratch (addresses in common args 5, 6)
    const uint32_t ring0 = role >= 5 ? get_common_arg_val<uint32_t>(5) : ((get_write_ptr(cb_ring) + 63) & ~63u);
    const uint32_t lut_l1 = role >= 5 ? get_common_arg_val<uint32_t>(6) : get_write_ptr(cb_lut);
    constexpr uint32_t block_bytes = rows_per_block * in_slot;
    const uint32_t end_row = start_row + num_rows;

    const uint8_t* lut = nullptr;
    if constexpr (lut_role != 0) {
        lut = reinterpret_cast<const uint8_t*>(lut_l1);
    }
    auto block_rows = [&](uint32_t blk) { return (end_row - blk < rows_per_block) ? (end_row - blk) : rows_per_block; };
    auto issue_read = [&](uint32_t blk, uint32_t buf) {
        if constexpr (conv_only) {
            return;
        }
        for_each_run(block_rows(blk), nb, [&](uint32_t j, uint32_t slot, uint32_t cnt) {
            noc_async_read(src.get_noc_addr(blk + j), buf + slot * in_slot, cnt * in_slot);
        });
    };
    auto issue_write = [&](uint32_t blk, uint32_t buf) {
        if constexpr (conv_only) {
            return;
        }
        for_each_run(block_rows(blk), nb, [&](uint32_t j, uint32_t slot, uint32_t cnt) {
            noc_async_write(buf + slot * out_slot, EPA(dst.get_noc_addr(blk + j)), cnt * out_slot);
        });
    };
    auto load_lut = [&]() {
        if constexpr (lut_role == 1) {
            const auto lsrc = TensorAccessor(lut_args, lut_addr, lut_page);
            const uint32_t l1 = lut_l1;
            for (uint32_t p = 0; p < lut_pages; ++p) {
                noc_async_read(lsrc.get_noc_addr(p), l1 + p * lut_page, lut_page);
            }
        }
    };
    auto publish_lut = [&]() {
        if constexpr (lut_role == 1) {
            cb_reserve_back(cb_lut, 1);
            cb_push_back(cb_lut, 1);
        } else if constexpr (lut_role == 2) {
            cb_wait_front(cb_lut, 1);
        }
    };

    if constexpr (role == 0) {
        // nbuf - 1 blocks of reads in flight, one transaction id per ring slot (trid = slot + 1), LUT on trid 15.
        // Iteration b: wait block b's trid; refill slot (b-1)%nbuf with block b+nbuf-1 (its old writes, issued
        // one iteration ago, flushed first); convert block b in place; write it out.
        constexpr uint32_t lut_trid = 15;
        static_assert(nbuf + 1 < lut_trid, "ring depth vs LUT trid");
        if constexpr (lut_role == 1) {
            noc_async_read_set_trid(lut_trid);
            load_lut();
        }
        const uint32_t nblocks = (num_rows + rows_per_block - 1) / rows_per_block;
        for (uint32_t k = 0; k + 1 < nbuf && k < nblocks; ++k) {
            noc_async_read_set_trid(k + 1);
            issue_read(start_row + k * rows_per_block, ring0 + k * block_bytes);
        }
        if constexpr (lut_role == 1) {
            noc_async_read_barrier_with_trid(lut_trid);
        }
        publish_lut();
        uint32_t stage = 0;
        uint32_t refill = nbuf - 1;  // slot the next prefetch lands in
        for (uint32_t b = 0; b < nblocks; ++b) {
            const uint32_t blk = start_row + b * rows_per_block;
            const uint32_t buf = ring0 + stage * block_bytes;
            noc_async_read_barrier_with_trid(stage + 1);
            const uint32_t pre = b + nbuf - 1;
            if (pre < nblocks) {
                noc_async_writes_flushed();  // the writes that last used slot `refill` left L1
                noc_async_read_set_trid(refill + 1);
                issue_read(start_row + pre * rows_per_block, ring0 + refill * block_bytes);
                refill = (refill + 1 == nbuf) ? 0 : refill + 1;
            }
            if constexpr (per_run) {
                // convert bank run j, then write it at once: run j's write drains while run j+1 converts
                for_each_run(block_rows(blk), nb, [&](uint32_t j, uint32_t slot, uint32_t cnt) {
                    convert_block<W, in_slot, out_slot, mode>(buf + slot * in_slot, cnt, lut, buf + slot * out_slot);
                    if constexpr (!conv_only) {
                        noc_async_write(buf + slot * out_slot, EPA(dst.get_noc_addr(blk + j)), cnt * out_slot);
                    }
                });
            } else {
                convert_block<W, in_slot, out_slot, mode>(buf, block_rows(blk), lut);
                issue_write(blk, buf);
            }
            stage = (stage + 1 == nbuf) ? 0 : stage + 1;
        }
        noc_async_read_set_trid(0);
        noc_async_write_barrier();
    } else if constexpr (role == 5) {
        // TRISC-convert reader: reads only; publishes `landed` (token<<16 | blocks landed) to the flag page; reuses a
        // ring slot once the writer's `freed` count says its previous block left L1. LUT first (TRISCs read it).
        const uint32_t token = get_common_arg_val<uint32_t>(4) << 16;
        volatile tt_l1_ptr uint32_t* flags =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(3));
        if constexpr (lut_role == 1) {
            load_lut();
            noc_async_read_barrier();
        }
        const uint32_t nblocks = (num_rows + rows_per_block - 1) / rows_per_block;
        auto wait_freed = [&](uint32_t n) {
            if (n == 0) {
                return;
            }
            uint32_t v;
            do {
                invalidate_l1_cache();
                v = flags[16];
            } while ((v & 0xffff0000u) != token || (v & 0xffffu) < n);
        };
        uint32_t next = 0;
        uint32_t issue_slot = 0;
        auto try_issue = [&](uint32_t landed) {
            while (next < nblocks && next < landed + nbuf - 1) {
                wait_freed(next >= nbuf ? next - nbuf + 1 : 0);
                noc_async_read_set_trid(issue_slot + 1);
                issue_read(start_row + next * rows_per_block, ring0 + issue_slot * block_bytes);
                issue_slot = (issue_slot + 1 == nbuf) ? 0 : issue_slot + 1;
                ++next;
            }
        };
        try_issue(0);
        uint32_t stage = 0;
        for (uint32_t b = 0; b < nblocks; ++b) {
            noc_async_read_barrier_with_trid(stage + 1);
            flags[0] = token | (b + 1);
            try_issue(b + 1);
            stage = (stage + 1 == nbuf) ? 0 : stage + 1;
        }
        noc_async_read_set_trid(0);
    } else if constexpr (role == 6) {
        // TRISC-convert writer: waits until the 3 TRISCs' done counts reach block b, writes it, publishes `freed`.
        const uint32_t token = get_common_arg_val<uint32_t>(4) << 16;
        volatile tt_l1_ptr uint32_t* flags =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(3));
        const uint32_t nblocks = (num_rows + rows_per_block - 1) / rows_per_block;
        auto done = [&](uint32_t i, uint32_t n) {
            const uint32_t v = flags[4 + 4 * i];
            return (v & 0xffff0000u) == token && (v & 0xffffu) >= n;
        };
        uint32_t stage = 0;
        uint32_t prev_stage = 0;
        for (uint32_t b = 0; b < nblocks; ++b) {
            const uint32_t blk = start_row + b * rows_per_block;
            const uint32_t buf = ring0 + stage * block_bytes;
            do {
                invalidate_l1_cache();
            } while (!(done(0, b + 1) && done(1, b + 1) && done(2, b + 1)));
            if constexpr (lag_free) {
                // writes of block b on trid stage+1; release block b-1's slot once ITS writes left L1, so the
                // write queue never drains between blocks
                noc_async_write_set_trid(stage + 1);
                issue_write(blk, buf);
                if (b > 0) {
                    noc_async_write_flushed_with_trid(prev_stage + 1);
                    flags[16] = token | b;
                }
                prev_stage = stage;
            } else {
                issue_write(blk, buf);
                noc_async_writes_flushed();
                flags[16] = token | (b + 1);
            }
            stage = (stage + 1 == nbuf) ? 0 : stage + 1;
        }
        noc_async_write_barrier();
        noc_async_write_set_trid(0);
    } else if constexpr (role == 1) {
        // Reader: up to nbuf - 1 blocks of reads in flight (trid = slot + 1), a ring slot is reused only once
        // the writer popped it (cb_sync counts the blocks the reader handed over). conv_here: convert every
        // block; split: convert the even blocks (the writer converts the odd ones).
        load_lut();
        if constexpr (lut_role == 1) {
            noc_async_read_barrier();
        }
        publish_lut();
        const uint32_t nblocks = (num_rows + rows_per_block - 1) / rows_per_block;
        uint32_t next = 0;
        uint32_t inflight = 0;
        uint32_t issue_slot = 0;
        auto try_issue = [&]() {
            while (next < nblocks && inflight + 1 < nbuf) {
                cb_reserve_back(cb_sync, inflight + 1);
                noc_async_read_set_trid(issue_slot + 1);
                issue_read(start_row + next * rows_per_block, ring0 + issue_slot * block_bytes);
                issue_slot = (issue_slot + 1 == nbuf) ? 0 : issue_slot + 1;
                ++inflight;
                ++next;
            }
        };
        try_issue();
        uint32_t stage = 0;
        for (uint32_t b = 0; b < nblocks; ++b) {
            const uint32_t blk = start_row + b * rows_per_block;
            const uint32_t buf = ring0 + stage * block_bytes;
            noc_async_read_barrier_with_trid(stage + 1);
            if constexpr (conv_here) {
                if constexpr (split == 2) {
                    // half split: the reader converts the rows of the first half of the bank runs
                    const uint32_t rows = block_rows(blk);
                    convert_block<W, in_slot, out_slot, mode>(buf, half_rows(rows, nb), lut);
                } else if (split == 0 || (b & 1) == 0) {
                    convert_block<W, in_slot, out_slot, mode>(buf, block_rows(blk), lut);
                }
            }
            cb_push_back(cb_sync, 1);
            --inflight;
            try_issue();
            stage = (stage + 1 == nbuf) ? 0 : stage + 1;
        }
        noc_async_read_set_trid(0);
    } else {
        load_lut();
        if constexpr (lut_role == 1) {
            noc_async_read_barrier();
        }
        publish_lut();
        const uint32_t nblocks = (num_rows + rows_per_block - 1) / rows_per_block;
        uint32_t stage = 0;
        for (uint32_t b = 0; b < nblocks; ++b) {
            const uint32_t blk = start_row + b * rows_per_block;
            const uint32_t buf = ring0 + stage * block_bytes;
            cb_wait_front(cb_sync, 1);
            if constexpr (conv_here && split == 2) {
                const uint32_t rows = block_rows(blk);
                const uint32_t runs = rows < nb ? rows : nb;
                for_each_run(rows, nb, [&](uint32_t j, uint32_t slot, uint32_t cnt) {
                    if (j >= runs / 2) {
                        convert_block<W, in_slot, out_slot, mode>(
                            buf + slot * in_slot, cnt, lut, buf + slot * out_slot);
                    }
                    noc_async_write(buf + slot * out_slot, EPA(dst.get_noc_addr(blk + j)), cnt * out_slot);
                });
            } else if constexpr (conv_here) {
                if (split == 0 || (b & 1) == 1) {
                    for_each_run(block_rows(blk), nb, [&](uint32_t j, uint32_t slot, uint32_t cnt) {
                        convert_block<W, in_slot, out_slot, mode>(
                            buf + slot * in_slot, cnt, lut, buf + slot * out_slot);
                        noc_async_write(buf + slot * out_slot, EPA(dst.get_noc_addr(blk + j)), cnt * out_slot);
                    });
                } else {
                    issue_write(blk, buf);
                }
            } else {
                issue_write(blk, buf);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_sync, 1);
            stage = (stage + 1 == nbuf) ? 0 : stage + 1;
        }
        noc_async_write_barrier();
    }
}
