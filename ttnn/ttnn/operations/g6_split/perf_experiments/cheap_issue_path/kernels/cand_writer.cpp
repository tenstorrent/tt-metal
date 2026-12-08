// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split permute writer — CANDIDATE of perf idea C (cheap issue path), experiment only.
//
// Same dataflow as kernels/g6_split_writer.cpp (cb_page_stage -> piece k page q, carry cursor),
// with independently switchable levers (host defines, see cand_program_descriptor.py):
//   CAND_HC    host-precomputed cursor (o, i, j, k) in per-core RT args: no on-device decode
//              (divisions + piece search) at kernel start.
//   CAND_HOIST one TensorAccessor (base 0) built once; the piece base rides as the address
//              offset. Only when every piece shares accessor group and aligned page size
//              (compile-time facts) — otherwise falls back to the per-page accessor.
//   CAND_OP    one-packet NoC write (noc_async_write<page_bytes>): the page size is a compile-time
//              constant <= NOC_MAX_BURST_SIZE, so the any-length split loop is compiled out.
//   CAND_NFL   no writes_flushed / cb_pop_front after the LAST block (the final write barrier
//              covers it and nobody refills the CB).
//   CAND_FUSED this kernel also reads x (no separate reader kernel, no CB handoff): per block,
//              read -> read barrier -> write -> flush. x TensorAccessorArgs follow acc3.
//
// Raw dataflow API: kernel_lib has no page-permutation stream helper (op_design.md);
// noc_async_write<page_bytes> is the one-packet form of the same raw call.
//
// CT args:  [0] cb_page_stage, [1] block_tiles, [2] A_d, [3] inner, [4] page_bytes,
//           [5] bank_stride, [6] P, [7] write_trids, [8] cb_depth_blocks, [9] num_acc_groups,
//           [10] stage page stride, [11..18] piece table CT block, [19..] 4 x TensorAccessorArgs,
//           (CAND_FUSED) then TensorAccessorArgs(x)
// Common RT: piece table (base addresses first); (CAND_FUSED) x base address after the table
// Per-core RT: [0] p_begin, [1] num_pages, (CAND_HC) [2] o, [3] i, [4] j, [5] k

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "cand_pieces.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t A_d = get_compile_time_arg_val(2);
    constexpr uint32_t inner = get_compile_time_arg_val(3);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t bank_stride = get_compile_time_arg_val(5);
    constexpr uint32_t total_pages = get_compile_time_arg_val(6);
    constexpr uint32_t write_trids = get_compile_time_arg_val(7);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t num_groups = get_compile_time_arg_val(9);
    constexpr uint32_t stage_page_bytes = get_compile_time_arg_val(10);
    using Pieces = PieceTable<11, 0>;
    constexpr uint32_t K = Pieces::K;
    constexpr auto acc0 = TensorAccessorArgs<11 + PIECE_TABLE_CT_ARGS>();
    constexpr auto acc1 = TensorAccessorArgs<acc0.next_compile_time_args_offset()>();
    constexpr auto acc2 = TensorAccessorArgs<acc1.next_compile_time_args_offset()>();
    constexpr auto acc3 = TensorAccessorArgs<acc2.next_compile_time_args_offset()>();

    static_assert(write_trids == 0 || write_trids >= 2, "write_trids: 0 (flush-all) or >= 2 (sliding window)");
    static_assert(write_trids <= NOC_MAX_TRANSACTION_ID, "write_trids exceeds the NoC transaction id range");
    static_assert(write_trids <= cb_depth_blocks, "trid window must fit in the CB ring");

    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    constexpr uint32_t page_size = stage_page_bytes;

#if defined(CAND_HOIST)
    constexpr bool hoist = (num_groups == 1) && (Pieces::mode == 0) && (Pieces::apsz_reg == Pieces::apsz_last);
#else
    constexpr bool hoist = false;
#endif
    // Base-0 accessor; used only when `hoist` (otherwise optimised away).
    const auto acc_h = TensorAccessor(acc0, 0, Pieces::apsz_reg);

    constexpr uint32_t slab = A_d * inner;
    uint32_t p, o, i, r, k, j, lt_k, piece_addr, piece_grp, piece_apsz;
    auto enter_piece = [&](uint32_t kk) {
        k = kk;
        lt_k = Pieces::len(kk);
        piece_addr = Pieces::addr(kk);
        if constexpr (!hoist) {
            piece_grp = Pieces::group(kk);
            piece_apsz = Pieces::apsz(kk);
        }
    };
    auto decode = [&](uint32_t page) {
        p = page;
        o = page / slab;
        const uint32_t rem = page - o * slab;
        i = rem / inner;
        r = rem - i * inner;
        uint32_t kk = 0;
        uint32_t start = 0;
        while (kk + 1 < K && i >= start + Pieces::len(kk)) {
            start += Pieces::len(kk);
            ++kk;
        }
        j = i - start;
        enter_piece(kk);
    };
    auto step = [&]() {
        ++p;
        if (++r == inner) {
            r = 0;
            ++j;
            if (++i == A_d) {
                i = 0;
                j = 0;
                ++o;
                if (k != 0) {
                    enter_piece(0);
                }
            } else if (j == lt_k) {
                j = 0;
                enter_piece(k + 1);
            }
        }
    };
    auto advance = [&]() {
        if (p + bank_stride >= total_pages) {
            decode((p % bank_stride) + 1);
        } else {
            for (uint32_t s = 0; s < bank_stride; ++s) {
                step();
            }
        }
    };
#if defined(CAND_HC)
    // Host decoded p_begin: (o, i, j, k); r = p_begin - (o*A_d + i)*inner.
    p = p_begin;
    o = get_arg_val<uint32_t>(2);
    i = get_arg_val<uint32_t>(3);
    j = get_arg_val<uint32_t>(4);
    r = p_begin - (o * A_d + i) * inner;
    enter_piece(get_arg_val<uint32_t>(5));
#else
    decode(p_begin);
#endif

    // NoC address of page q of the current piece.
    auto dst_addr = [&](uint32_t q) -> uint64_t {
        if constexpr (hoist) {
            return acc_h.get_noc_addr(q, piece_addr);
        } else {
            uint64_t dst = 0;
            with_piece_accessor<num_groups>(
                acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& a) {
                    dst = a.get_noc_addr(q);
                });
            return dst;
        }
    };
    auto write_one = [&](uint32_t l1_addr, uint32_t q) {
#if defined(CAND_OP)
        if constexpr (page_bytes <= NOC_MAX_BURST_SIZE) {
            noc_async_write<page_bytes>(l1_addr, dst_addr(q), page_bytes);
        } else {
            noc_async_write(l1_addr, dst_addr(q), page_bytes);
        }
#else
        if constexpr (hoist) {
            noc_async_write(l1_addr, dst_addr(q), page_bytes);
        } else {
            with_piece_accessor<num_groups>(
                acc0, acc1, acc2, acc3, piece_grp, piece_addr, piece_apsz, [&](const auto& a) {
                    noc_async_write_page(q, a, l1_addr, page_bytes);
                });
        }
#endif
    };

    const uint32_t num_blocks = (num_pages + block_tiles - 1) / block_tiles;

    auto write_block = [&](uint32_t k_blk, uint32_t l1_addr) {
        const uint32_t left = num_pages - k_blk * block_tiles;
        const uint32_t n_pages = left < block_tiles ? left : block_tiles;
        if constexpr (bank_stride == 1) {
            for (uint32_t n = 0; n < n_pages; ++n) {
                write_one(l1_addr, (o * lt_k + j) * inner + r);
                l1_addr += page_size;
                step();
            }
        } else {
            uint64_t run_dst = 0;
            uint32_t run_bytes = 0;
            for (uint32_t n = 0; n < n_pages; ++n) {
                const uint64_t dst = dst_addr((o * lt_k + j) * inner + r);
                if (run_bytes != 0 && dst != run_dst + run_bytes) {
                    noc_async_write(l1_addr, run_dst, run_bytes);
                    l1_addr += run_bytes;
                    run_bytes = 0;
                }
                if (run_bytes == 0) {
                    run_dst = dst;
                }
                run_bytes += page_size;
                advance();
            }
            noc_async_write(l1_addr, run_dst, run_bytes);
        }
    };

#if defined(CAND_FUSED)
    // Reader folded in: x pages [p_begin, p_begin + num_pages) contiguous walk (bank_stride == 1).
    static_assert(bank_stride == 1, "CAND_FUSED: contiguous walk only");
    static_assert(write_trids == 0, "CAND_FUSED: flush-all retire only");
    constexpr auto x_args = TensorAccessorArgs<acc3.next_compile_time_args_offset()>();
    constexpr uint32_t x_crta = (Pieces::mode == 0) ? K : 3 * K;
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(x_crta), page_size);
    const uint32_t stage = get_write_ptr(cb_page_stage);
    uint32_t xp = p_begin;
    for (uint32_t kb = 0; kb < num_blocks; ++kb) {
        const uint32_t left = num_pages - kb * block_tiles;
        const uint32_t n_pages = left < block_tiles ? left : block_tiles;
        uint32_t l1 = stage;
        for (uint32_t n = 0; n < n_pages; ++n) {
#if defined(CAND_OP)
            if constexpr (page_size <= NOC_MAX_BURST_SIZE) {
                noc_async_read<page_size>(x_acc.get_noc_addr(xp), l1, page_size);
            } else {
                noc_async_read_page(xp, x_acc, l1);
            }
#else
            noc_async_read_page(xp, x_acc, l1);
#endif
            l1 += page_size;
            ++xp;
        }
        noc_async_read_barrier();
        write_block(kb, stage);
        if (kb + 1 < num_blocks) {
            noc_async_writes_flushed();  // stage is reused by the next block's reads
        }
    }
#else
    if constexpr (write_trids == 0) {
        for (uint32_t kb = 0; kb < num_blocks; ++kb) {
            cb_wait_front(cb_page_stage, block_tiles);
            write_block(kb, get_read_ptr(cb_page_stage));
#if defined(CAND_NFL)
            if (kb + 1 == num_blocks) {
                break;  // last block: the final barrier retires it; the CB is not reused
            }
#endif
            noc_async_writes_flushed();
            cb_pop_front(cb_page_stage, block_tiles);
        }
    } else {
        const uint32_t block_bytes = block_tiles * page_size;
        const uint32_t cb_bytes = cb_depth_blocks * block_bytes;
        const uint32_t cb_base = get_read_ptr(cb_page_stage);
        const uint32_t cb_end = cb_base + cb_bytes;
        for (uint32_t kb = 0; kb < num_blocks; ++kb) {
            const uint32_t trid = (kb % write_trids) + 1;
            if (kb >= write_trids) {
                noc_async_write_flushed_with_trid(trid);
                cb_pop_front(cb_page_stage, block_tiles);
            }
            const uint32_t in_flight = (kb < write_trids) ? kb : (write_trids - 1);
            cb_wait_front(cb_page_stage, (in_flight + 1) * block_tiles);
            uint32_t slot = get_read_ptr(cb_page_stage) + in_flight * block_bytes;
            if (slot >= cb_end) {
                slot -= cb_bytes;
            }
            noc_async_write_set_trid(trid);
            write_block(kb, slot);
        }
        const uint32_t to_drain = num_blocks < write_trids ? num_blocks : write_trids;
        for (uint32_t d = 0; d < to_drain; ++d) {
            noc_async_write_flushed_with_trid(((num_blocks - to_drain + d) % write_trids) + 1);
            cb_pop_front(cb_page_stage, block_tiles);
        }
        noc_async_write_set_trid(0);
    }
#endif
    noc_async_write_barrier();
}
