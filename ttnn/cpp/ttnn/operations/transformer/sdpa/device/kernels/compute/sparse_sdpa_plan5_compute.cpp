// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa_plan, the three TRISCs (workers 2-4): bin, own and apply, integer work on L1 only; see
// sparse_sdpa_plan_common.hpp. Compiled once per TRISC with one of TRISC_UNPACK / TRISC_MATH / TRISC_PACK.
#include <cstdint>
#include "api/compute/common.h"
#include "api/debug/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_plan_common.hpp"

using namespace sparse_sdpa::plan5;

#if defined(TRISC_UNPACK)
constexpr uint32_t kWorker = 2;
#elif defined(TRISC_MATH)
constexpr uint32_t kWorker = 3;
#elif defined(TRISC_PACK)
constexpr uint32_t kWorker = 4;
#else
#error "sparse_sdpa_plan compute kernel built for an unknown TRISC"
#endif

void kernel_main() {
    local_semaphore::wait_at_least(local_semaphore::addr(SEM_SCRATCH), 1);  // the scratch CB's address, from worker 0
    const uint32_t scratch = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_semaphore::addr(SEM_SCRATCH));
    const Layout L{scratch, get_arg_val<uint32_t>(0)};
    local_semaphore::wait_at_least(local_semaphore::addr(7), 1);  // the rows landed
    if constexpr (!ATOMIC_COUNTS) {
        {
            DeviceZoneScopedN("PT_BIN");
            bin(L, kWorker);
        }
        done(kWorker, PHASE_BIN);
        wait_done_all(PHASE_BIN);
        merge(L, kWorker);
        done(kWorker, PHASE_MERGE);
    }
    wait_go(GO_OWN);
    {
        DeviceZoneScopedN("PT_OWN");
        own(L, kWorker);
    }
    done(kWorker, PHASE_OWN);
    wait_go(GO_APPLY);
    {
        DeviceZoneScopedN("PT_APPLY");
        apply(L, kWorker);
    }
    done(kWorker, PHASE_APPLY);
}
