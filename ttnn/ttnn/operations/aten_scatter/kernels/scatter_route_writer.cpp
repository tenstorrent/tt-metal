// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant scatter (regime scatter_route) — the writer kernel (BRISC, NoC1): sender half 1 (the second
// half of this core's index tiles, scatter_route_sender.hpp), the global barrier, then its share of the owner role
// (scatter_route_owner.hpp). See scatter_route_args.hpp.
//
//   barrier (once) — this core's two sender halves are placed (run_sender_half), then the global barrier on the
//                    multicast channel: core 0 waits for every other core's ready and multicasts the go flag
//                    (kernel_lib McastArgs send_signal / receive_signal). After it every sender's buckets and table are
//                    final, and the writer passes "go" to the reader (dense: the reader is the second owner RISC).
//
// Helper note: the barrier is kernel_lib's McastArgs (send_signal / receive_signal); no other kernel_lib helper
// applies — raw byte moves and RISC-V stores of element bits (op_design.md, "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "scatter_route_args.hpp"
#include "scatter_route_owner.hpp"
#include "scatter_route_sender.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace scatter_route;

void kernel_main() {
    constexpr bool dense = get_compile_time_arg_val(ct::dense) != 0;
    constexpr uint32_t owner_riscs = dense ? 2 : 1;  // touched-only: the writer alone (one first-touch bitmap)
    constexpr uint32_t cb_sync_to_reader = get_compile_time_arg_val(ct::cb_sync_to_reader);
    constexpr auto mcast = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("mcast_ct_offset"),
        get_named_compile_time_arg_val("mcast_rt_offset")>();

    // this core's sender half 1, then (inside) half 0's "placed": the core's buckets and table are final
    run_sender_half();
    // barrier: every core's (role-polymorphic: a one-core rectangle has a root and no receiver)
    {
        SCATTER_ZONE("barrier");
        Noc noc;
        if (auto sender = mcast.optional_sender(noc)) {
            sender->send_signal();  // core 0: every other core's ready, then the go flag
        } else if (auto receiver = mcast.optional_receiver(noc)) {
            receiver->receive_signal();  // ready to core 0, then wait for the go flag
        }
    }
    if constexpr (owner_riscs == 2) {
        signal(cb_sync_to_reader);  // "go": the reader's owner share may pull
    }
    run_owner</*role=*/1, owner_riscs>();
}
