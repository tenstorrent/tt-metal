// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Raises a device event the way a kernel would: writes a tile event record, then announces it to ARC with a message
// arc_pmm_prepare_message() builds. When the helper declines (translation off), the message word is left unchanged.
// compile-time arg 0: record address
// arg 0: L1 address of the 4-byte message word
// args 1-5: record words 1-5 (type, cause, 3 data words)

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "arc_pmm.h"

void kernel_main() {
    constexpr uint32_t record_addr = get_compile_time_arg_val(0);
    const uint32_t message_addr = get_arg_val<uint32_t>(0);

    volatile tt_l1_ptr uint32_t* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(record_addr);
    for (uint32_t i = 1; i <= 5; i++) {
        record[i] = get_arg_val<uint32_t>(i);
    }
    record[0] = tile_event_record_magic;

    Noc noc;
    volatile tt_l1_ptr uint32_t* message = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(message_addr);
    if (arc_pmm_prepare_message<record_addr>(noc.get_noc_id(), message)) {
        UnicastEndpoint src;
        UnicastEndpoint dst;
        noc.async_write(
            src,
            dst,
            sizeof(uint32_t),
            {.addr = message_addr},
            {.noc_x = arc_noc_x, .noc_y = arc_noc_y, .addr = arc_pmm_message_addr});
        noc.async_writes_flushed();
    }
}
