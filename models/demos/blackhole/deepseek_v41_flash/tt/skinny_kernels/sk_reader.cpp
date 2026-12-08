// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// skinny-matmul chains, NCRISC: stream up to three weight shards from this core's DRAM bank into ONE ring cb_w with the
// blaze DRAMStreamingMatmul reader (reused as is). Phase p streams columns of per_core_n tiles, K in nsub blocks of sbk
// tiles each. A phase with pn == 0 is skipped. The ring is continuous across the phases (the next phase prefetches
// while the compute side is busy with the exchange between two matmuls). CT args: 0 cb_w, 1 bank_id, 2 vc, then per
// phase p (0..2) 9 values at 3 + 9 p: addr, page, npages, sbk, pn, blk, nsub, nbuf, (spare)

#include "models/demos/deepseek_v3_b1/unified_kernels/dram_streaming_matmul.hpp"
#include "models/demos/blackhole/deepseek_v41_flash/tt/skinny_kernels/stream_rt.hpp"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t bank_id = get_compile_time_arg_val(1);
    constexpr uint32_t vc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_unused = 31;
#ifdef RT_BANK
    // DSV41_DENSE_RECT: one reader kernel on whole column spans, bank id / vc as runtime args 0 / 1 (0xFFFFFFFF: idle
    // core)
    const uint32_t rt_bank = get_arg_val<uint32_t>(0);
    const uint32_t rt_vc = get_arg_val<uint32_t>(1);
    if (rt_bank == 0xFFFFFFFFu) {
        return;
    }
#define SK_STREAM(p)                                                                                              \
    dram_stream_rt<cb_w, SKP(p, 0), SKP(p, 1), SKP(p, 2), SKP(p, 3), SKP(p, 4), SKP(p, 5), SKP(p, 6), SKP(p, 7)>( \
        rt_bank, rt_vc)
#endif

#ifdef WAIT_SEM
    {
        // merged with the router (tt/router_shared.py): its 60 cores signal once their weight reads have landed, so the
        // two streams do not share the DRAM banks and the router's serial tail runs under this stream
        DeviceZoneScopedN("N_WAIT");
        volatile tt_l1_ptr uint32_t* ws = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(WAIT_SEM));
        noc_semaphore_wait_min(ws, WAIT_COUNT);
        *ws = 0;
    }
#endif
#define SKP(p, k) get_compile_time_arg_val(3 + 9 * (p) + (k))
    constexpr uint32_t pn0 = SKP(0, 4);
    constexpr uint32_t pn1 = SKP(1, 4);
    constexpr uint32_t pn2 = SKP(2, 4);

    if constexpr (pn0 > 0) {
#ifdef RT_BANK
        DeviceZoneScopedN("N_P0");
        SK_STREAM(0);
    }
#else
        using MM = deepseek_b1_ops::DRAMStreamingMatmul::ReaderCTArgs<
            cb_w,
            cb_unused,
            SKP(0, 0),
            SKP(0, 1),
            SKP(0, 2),
            SKP(0, 3),
            SKP(0, 4),
            SKP(0, 5),
            SKP(0, 4),
            SKP(0, 6),
            bank_id,
            vc>;
        deepseek_b1_ops::DRAMStreamingMatmul::Op<MM, true, true, false, 0, false, false, SKP(0, 7)> mm;
        DeviceZoneScopedN("N_P0");
        mm();
    }
#endif
    if constexpr (pn1 > 0) {
#ifdef RT_BANK
        DeviceZoneScopedN("N_P1");
        SK_STREAM(1);
    }
#else
        using MM = deepseek_b1_ops::DRAMStreamingMatmul::ReaderCTArgs<
            cb_w,
            cb_unused,
            SKP(1, 0),
            SKP(1, 1),
            SKP(1, 2),
            SKP(1, 3),
            SKP(1, 4),
            SKP(1, 5),
            SKP(1, 4),
            SKP(1, 6),
            bank_id,
            vc>;
        deepseek_b1_ops::DRAMStreamingMatmul::Op<MM, true, true, false, 0, false, false, SKP(1, 7)> mm;
        DeviceZoneScopedN("N_P1");
        mm();
    }
#endif
    if constexpr (pn2 > 0) {
#ifdef RT_BANK
        DeviceZoneScopedN("N_P2");
        SK_STREAM(2);
    }
#else
        using MM = deepseek_b1_ops::DRAMStreamingMatmul::ReaderCTArgs<
            cb_w,
            cb_unused,
            SKP(2, 0),
            SKP(2, 1),
            SKP(2, 2),
            SKP(2, 3),
            SKP(2, 4),
            SKP(2, 5),
            SKP(2, 4),
            SKP(2, 6),
            bank_id,
            vc>;
        deepseek_b1_ops::DRAMStreamingMatmul::Op<MM, true, true, false, 0, false, false, SKP(2, 7)> mm;
        DeviceZoneScopedN("N_P2");
        mm();
    }
#endif
}
