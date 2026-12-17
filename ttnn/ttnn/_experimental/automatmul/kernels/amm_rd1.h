// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// KRN (DESIGN.md 2.41, the collectives fix): DRAM reads on NoC1 at most 1024 B per command (amm_lock_scheme.hpp
// RD1_MAX). With fabric enabled the routers (EDM) write every incoming payload to this die's DRAM with acked writes on
// NoC1 (edm_to_local_chip_noc = 1; fabric_edm_packet_transmission.hpp), at any time during a collective: a NoC1 DRAM
// read reply longer than 1 KiB can then meet the response-VC lock (AGENT_RULES "Response-VC lock", rule (c)). On NoC0
// the read keeps its size: every DRAM write of the collectives' programs on NoC0 is posted with the writer's fence
// (rule (b)). noc_index is the kernel's compile-time NoC, so a swapped kernel (CCL_SWAP, xrd snd0) gets the right form.
// A transaction id set before the call (noc_async_read_set_trid) tags every piece.
// FAB (DESIGN.md 2.41 item 4, the fabric bit): the host defines AMM_RD1 on every NoC1 data-movement kernel of a program
// built for a fabric-enabled multi-device mesh (the same routers' acked NoC1 writes can land in this die's DRAM while any
// program runs). amm_read<DRAM> / amm_read_page then split the kernel's DRAM reads on NoC1; L1 reads, NoC0 reads and
// every read without AMM_RD1 are the plain noc_async_read / noc_async_read_page, unchanged. Each piece is a plain
// noc_async_read (the price's RD1_WS_PLAIN per further piece, amm_lock_scheme.hpp); in dedicated NoC mode a plain read
// never rewrites NOC_CTRL, so the pieces keep the static VC the kernel's reads already use.
#pragma once
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

#ifndef AMM_RD1_MAX
#define AMM_RD1_MAX 1024u
#endif

// ICACHE (DESIGN.md 2.51): one noc_async_read call site per use (it is inlined into per-block loops that must fit RISCV
// NC's 512 B instruction cache); the same commands in the same order as the loop-and-tail form: AMM_RD1_MAX-byte
// reads, then the remainder (<= AMM_RD1_MAX).
FORCE_INLINE void amm_dram_read(uint64_t src, uint32_t dst, uint32_t bytes) {
    if constexpr (noc_index == 1) {
        while (true) {
            const uint32_t n = bytes > AMM_RD1_MAX ? AMM_RD1_MAX : bytes;
            noc_async_read(src, dst, n);
            if (n == bytes) {
                break;
            }
            src += n;
            dst += n;
            bytes -= n;
        }
    } else {
        noc_async_read(src, dst, bytes);
    }
}

#ifdef AMM_RD1  // (FAB: only kernels built under the fabric bit use these; the others compile as before)
// FAB: a read the kernel issues on its NoC; DRAM: the source is a DRAM bank (compile time)
template <bool DRAM>
FORCE_INLINE void amm_read(uint64_t src, uint32_t dst, uint32_t bytes) {
#ifdef AMM_RD1
    if constexpr (DRAM) {
        amm_dram_read(src, dst, bytes);
        return;
    }
#endif
    noc_async_read(src, dst, bytes);
}
// FAB: noc_async_read_page through a TensorAccessor (one page of its aligned page size)
template <typename Acc>
FORCE_INLINE void amm_read_page(uint32_t id, const Acc& s, uint32_t dst) {
#ifdef AMM_RD1
    if constexpr (Acc::is_dram) {
        amm_dram_read(s.get_noc_addr(id), dst, s.get_aligned_page_size());
        return;
    }
#endif
    noc_async_read_page(id, s, dst);
}
// FAB: `bytes` of page `id` through a TensorAccessor
template <typename Acc>
FORCE_INLINE void amm_read_acc(const Acc& s, uint32_t id, uint32_t dst, uint32_t bytes) {
    amm_read<Acc::is_dram>(s.get_noc_addr(id), dst, bytes);
}
#endif  // AMM_RD1
