// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of reader.cpp (named args; the source coordinates are the common runtime array sub_coords).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"
#include "log_helpers.hpp"

void kernel_main() {
    // ============ Compile-time arguments ============
    constexpr uint32_t local_addr = get_arg(args::local_addr);
    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t bytes_per_transaction = get_arg(args::bytes_per_transaction);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t mode = get_arg(args::mode);
    constexpr uint32_t num_subordinates = get_arg(args::num_subordinates);
    constexpr uint32_t stateful = get_arg(args::stateful);
    constexpr uint32_t num_virtual_channels = get_arg(args::num_virtual_channels);

    // Metadata args (for logging only)
    constexpr uint32_t memory_type = get_arg(args::memory_type);
    constexpr uint32_t mechanism = get_arg(args::mechanism);
    constexpr uint32_t pattern = get_arg(args::pattern);
    constexpr uint32_t same_axis = get_arg(args::same_axis);
    constexpr uint32_t loopback_meta = get_arg(args::loopback_meta);

    Noc noc(noc_index);
    UnicastEndpoint unicast_ep;
    auto sub_coords = get_arg(args::sub_coords);

    // ============ MODE 0: READ SINGLE (one_from_one) ============
    if constexpr (mode == READER_MODE_SINGLE) {
        // Source core coordinates
        uint32_t src_x = sub_coords[0];
        uint32_t src_y = sub_coords[1];

        if constexpr (stateful) {
            {
                DeviceZoneScopedN("RISCV1");
                noc.set_async_read_state(
                    unicast_ep, bytes_per_transaction, {.noc_x = src_x, .noc_y = src_y, .addr = local_addr});
                for (uint32_t i = 0; i < num_of_transactions; i++) {
                    noc.async_read_with_state(
                        unicast_ep,
                        unicast_ep,
                        bytes_per_transaction,
                        {.noc_x = src_x, .noc_y = src_y, .addr = local_addr},
                        {.addr = local_addr});
                }
                noc.async_read_barrier();
            }
        } else {
            {
                DeviceZoneScopedN("RISCV1");
                for (uint32_t i = 0; i < num_of_transactions; i++) {
                    uint32_t vc = i % num_virtual_channels;
                    noc.async_read<NocOptions::CUSTOM_VC>(
                        unicast_ep,
                        unicast_ep,
                        bytes_per_transaction,
                        {.noc_x = src_x, .noc_y = src_y, .addr = local_addr},
                        {.addr = local_addr},
                        NocOptVals{.vc = vc});
                }
                noc.async_read_barrier();
            }
        }

        log_estimator_metadata(
            test_id,
            noc.get_noc_id(),
            num_of_transactions,
            bytes_per_transaction,
            memory_type,
            mechanism,
            pattern,
            0,
            same_axis,
            stateful,
            loopback_meta);
    }
    // ============ MODE 1: READ MULTI (one_from_all, all_from_all) ============
    else if constexpr (mode == READER_MODE_MULTI) {
        {
            DeviceZoneScopedN("RISCV1");
            for (uint32_t sub = 0; sub < num_subordinates; sub++) {
                uint32_t src_x = sub_coords[sub * 2];
                uint32_t src_y = sub_coords[sub * 2 + 1];

                if constexpr (stateful) {
                    noc.set_async_read_state(
                        unicast_ep, bytes_per_transaction, {.noc_x = src_x, .noc_y = src_y, .addr = local_addr});

                    for (uint32_t i = 0; i < num_of_transactions; i++) {
                        noc.async_read_with_state(
                            unicast_ep,
                            unicast_ep,
                            bytes_per_transaction,
                            {.noc_x = src_x, .noc_y = src_y, .addr = local_addr},
                            {.addr = local_addr});
                    }
                } else {
                    for (uint32_t i = 0; i < num_of_transactions; i++) {
                        uint32_t vc = i % num_virtual_channels;
                        noc.async_read<NocOptions::CUSTOM_VC>(
                            unicast_ep,
                            unicast_ep,
                            bytes_per_transaction,
                            {.noc_x = src_x, .noc_y = src_y, .addr = local_addr},
                            {.addr = local_addr},
                            NocOptVals{.vc = vc});
                    }
                }
            }
            noc.async_read_barrier();
        }

        log_estimator_metadata(
            test_id,
            noc.get_noc_id(),
            num_of_transactions * num_subordinates,
            bytes_per_transaction,
            memory_type,
            mechanism,
            pattern,
            num_subordinates,
            same_axis,
            stateful,
            loopback_meta);
    }
}
