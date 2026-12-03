// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// scaffold_trim variant of the page walk. Same transfers, same L1 slot order as the op's walk; what
// changes is the non-NoC work around them:
//   - the walk takes the rotation already reduced modulo the block's run count (host-computed), so
//     there is no remu on the reader -> writer critical path (G6T_KDIV restores the in-kernel modulo
//     for the per-lever ablation);
//   - OnePacket (compile time, host proves block bytes <= NOC_MAX_BURST_SIZE) issues each run with
//     noc_async_{read,write}_one_packet instead of the any-length loop.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace g6_copy {

template <bool IsRead, bool OnePacket>
FORCE_INLINE void issue_run(uint64_t noc_addr, uint32_t l1_addr, uint32_t bytes) {
    if constexpr (IsRead) {
        if constexpr (OnePacket) {
            noc_async_read_one_packet(noc_addr, l1_addr, bytes);
        } else {
            noc_async_read(noc_addr, l1_addr, bytes);
        }
    } else {
        if constexpr (OnePacket) {
            noc_async_write_one_packet(l1_addr, noc_addr, bytes);
        } else {
            noc_async_write(l1_addr, noc_addr, bytes);
        }
    }
}

// k: first run of the walk, already in [0, min(block_len, num_banks)).
template <bool IsRead, bool OnePacket, typename Accessor>
FORCE_INLINE void transfer_block(
    const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t k, uint32_t l1_base) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t block_end = block_first + block_len;
    const uint32_t num_banks = accessor.contiguous_page_stride();
    const uint32_t num_runs = block_len < num_banks ? block_len : num_banks;
#if defined(G6T_KDIV)
    k = k % num_runs;
#endif
    uint32_t l1_addr = l1_base;
    for (uint32_t i = 0; i < num_runs; ++i) {
        const uint32_t page = block_first + k;
        const uint32_t run_bytes = accessor.num_contiguous_pages(page, block_end) * page_bytes;
        issue_run<IsRead, OnePacket>(accessor.get_noc_addr(page), l1_addr, run_bytes);
        l1_addr += run_bytes;
        if (++k == num_runs) {
            k = 0;
        }
    }
}

// Bank-major walk: unchanged from the op (BANK_AFFINITY, off by default), compiled only when on.
template <bool IsRead, bool OnePacket, typename Accessor>
FORCE_INLINE void transfer_block_bank_major(
    const Accessor& accessor, uint32_t j_first, uint32_t len, uint32_t tensor_pages, uint32_t l1_base) {
    const uint32_t page_bytes = accessor.get_aligned_page_size();
    const uint32_t num_banks = accessor.contiguous_page_stride();
    const uint32_t q = tensor_pages / num_banks;
    const uint32_t r = tensor_pages % num_banks;
    const uint32_t big_banks_end = r * (q + 1);

    const uint32_t j_end = j_first + len;
    uint32_t j = j_first;
    uint32_t l1_addr = l1_base;
    while (j < j_end) {
        uint32_t bank, slot, bank_pages;
        if (j < big_banks_end) {
            bank = j / (q + 1);
            slot = j - bank * (q + 1);
            bank_pages = q + 1;
        } else {
            const uint32_t rest = j - big_banks_end;
            bank = r + rest / q;
            slot = rest - (bank - r) * q;
            bank_pages = q;
        }
        const uint32_t want = (j_end - j) < (bank_pages - slot) ? (j_end - j) : (bank_pages - slot);
        const uint32_t page = slot * num_banks + bank;
        const uint32_t run = accessor.num_contiguous_pages(page, page + (want - 1) * num_banks + 1);
        const uint32_t run_bytes = run * page_bytes;
        issue_run<IsRead, OnePacket>(accessor.get_noc_addr(page), l1_addr, run_bytes);
        l1_addr += run_bytes;
        j += run;
    }
}

template <bool IsRead, bool BankMajor, bool OnePacket, uint32_t TensorPages, typename Accessor>
FORCE_INLINE void walk_block(
    const Accessor& accessor, uint32_t block_first, uint32_t block_len, uint32_t k, uint32_t l1_base) {
#if defined(G6T_NONOC)
    return;  // ablation only: every NoC transfer stubbed, CB handshake kept (output is wrong)
#endif
    if constexpr (BankMajor) {
        transfer_block_bank_major<IsRead, OnePacket>(accessor, block_first, block_len, TensorPages, l1_base);
    } else {
        transfer_block<IsRead, OnePacket>(accessor, block_first, block_len, k, l1_base);
    }
}

}  // namespace g6_copy
