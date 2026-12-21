// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of writer.cpp (named args; the subordinate coordinates are the common runtime array sub_coords).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"
#include "log_helpers.hpp"

void kernel_main() {
    // ============ Compile-time arguments ============
    // Common args
    constexpr uint32_t src_addr = get_arg(args::src_addr);
    constexpr uint32_t dst_addr = get_arg(args::dst_addr);
    constexpr uint32_t num_of_transactions = get_arg(args::num_of_transactions);
    constexpr uint32_t bytes_per_transaction = get_arg(args::bytes_per_transaction);
    constexpr uint32_t test_id = get_arg(args::test_id);
    constexpr uint32_t mode = get_arg(args::mode);
    constexpr uint32_t num_subordinates = get_arg(args::num_subordinates);
    constexpr uint32_t stateful = get_arg(args::stateful);
    constexpr uint32_t num_virtual_channels = get_arg(args::num_virtual_channels);

    // Multicast-specific args (unused modes set to 0)
    constexpr uint32_t loopback = get_arg(args::loopback);
    uint32_t mcast_start_x = get_arg(args::mcast_start_x);
    uint32_t mcast_start_y = get_arg(args::mcast_start_y);
    uint32_t mcast_end_x = get_arg(args::mcast_end_x);
    uint32_t mcast_end_y = get_arg(args::mcast_end_y);

    // Unicast single: packed destination coordinate
    constexpr uint32_t packed_dest_coord = get_arg(args::packed_dest_coord);

    // Metadata args (for logging only, not used in kernel logic)
    constexpr uint32_t memory_type = get_arg(args::memory_type);
    constexpr uint32_t mechanism = get_arg(args::mechanism);
    constexpr uint32_t pattern = get_arg(args::pattern);
    constexpr uint32_t same_axis = get_arg(args::same_axis);
    constexpr uint32_t loopback_meta = get_arg(args::loopback_meta);

    Noc noc(noc_index);
    UnicastEndpoint unicast_ep;
    MulticastEndpoint multicast_ep;

    // ============ MODE 0: UNICAST SINGLE (one_to_one) ============
    if constexpr (mode == WRITER_MODE_UNICAST_SINGLE) {
        constexpr uint32_t dest_x = packed_dest_coord >> 16;
        constexpr uint32_t dest_y = packed_dest_coord & 0xFFFF;

        if constexpr (stateful) {
            {
                DeviceZoneScopedN("RISCV0");
                noc.set_async_write_state(
                    unicast_ep, bytes_per_transaction, {.noc_x = dest_x, .noc_y = dest_y, .addr = dst_addr});
                for (uint32_t i = 0; i < num_of_transactions; i++) {
                    noc.async_write_with_state(
                        unicast_ep,
                        unicast_ep,
                        bytes_per_transaction,
                        {.addr = src_addr},
                        {.noc_x = dest_x, .noc_y = dest_y, .addr = dst_addr});
                }
                noc.async_write_barrier();
            }
        } else {
            {
                DeviceZoneScopedN("RISCV0");
                for (uint32_t i = 0; i < num_of_transactions; i++) {
                    uint32_t vc = i % num_virtual_channels;
                    noc.async_write<NocOptions::CUSTOM_VC>(
                        unicast_ep,
                        unicast_ep,
                        bytes_per_transaction,
                        {.addr = src_addr},
                        {.noc_x = dest_x, .noc_y = dest_y, .addr = dst_addr},
                        NocOptVals{.vc = vc});
                }
                noc.async_write_barrier();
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
    // ============ MODE 1: UNICAST MULTI (one_to_all unicast, all_to_all) ============
    else if constexpr (mode == WRITER_MODE_UNICAST_MULTI) {
        auto sub_coords = get_arg(args::sub_coords);
        {
            DeviceZoneScopedN("RISCV0");
            for (uint32_t sub = 0; sub < num_subordinates; sub++) {
                uint32_t dest_packed = sub_coords[sub];
                uint32_t dest_x = dest_packed >> 16;
                uint32_t dest_y = dest_packed & 0xFFFF;

                if constexpr (stateful) {
                    noc.set_async_write_state(
                        unicast_ep, bytes_per_transaction, {.noc_x = dest_x, .noc_y = dest_y, .addr = dst_addr});
                    for (uint32_t i = 0; i < num_of_transactions; i++) {
                        noc.async_write_with_state(
                            unicast_ep,
                            unicast_ep,
                            bytes_per_transaction,
                            {.addr = src_addr},
                            {.noc_x = dest_x, .noc_y = dest_y, .addr = dst_addr});
                    }
                } else {
                    for (uint32_t i = 0; i < num_of_transactions; i++) {
                        // uint32_t vc = i % num_virtual_channels;
                        noc.async_write(
                            unicast_ep,
                            unicast_ep,
                            bytes_per_transaction,
                            {.addr = src_addr},
                            {.noc_x = dest_x, .noc_y = dest_y, .addr = dst_addr});
                    }
                }
            }
            noc.async_write_barrier();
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
    // ============ MODE 2: MULTICAST (non-linked) ============
    else if constexpr (mode == WRITER_MODE_MULTICAST) {
        if (noc_index == 1) {
            uint32_t tmp;
            tmp = mcast_start_x;
            mcast_start_x = mcast_end_x;
            mcast_end_x = tmp;
            tmp = mcast_start_y;
            mcast_start_y = mcast_end_y;
            mcast_end_y = tmp;
        }

        constexpr NocOptions mcast_opts = loopback ? NocOptions::MCAST_INCL_SRC : NocOptions::DEFAULT;

        {
            DeviceZoneScopedN("RISCV0");
            for (uint32_t i = 0; i < num_of_transactions; i++) {
                noc.async_write_multicast<mcast_opts>(
                    unicast_ep,
                    multicast_ep,
                    bytes_per_transaction,
                    num_subordinates,
                    {.addr = src_addr},
                    {.noc_x_start = mcast_start_x,
                     .noc_y_start = mcast_start_y,
                     .noc_x_end = mcast_end_x,
                     .noc_y_end = mcast_end_y,
                     .addr = dst_addr});
            }
            noc.async_write_barrier();
        }

        log_estimator_metadata(
            test_id,
            noc.get_noc_id(),
            num_of_transactions,
            bytes_per_transaction,
            memory_type,
            mechanism,
            pattern,
            num_subordinates,
            same_axis,
            stateful,
            loopback_meta);
    }
    // ============ MODE 3: MULTICAST LINKED ============
    else if constexpr (mode == WRITER_MODE_MULTICAST_LINKED) {
        if (noc_index == 1) {
            uint32_t tmp;
            tmp = mcast_start_x;
            mcast_start_x = mcast_end_x;
            mcast_end_x = tmp;
            tmp = mcast_start_y;
            mcast_start_y = mcast_end_y;
            mcast_end_y = tmp;
        }

        constexpr NocOptions mcast_opts = loopback ? NocOptions::MCAST_INCL_SRC : NocOptions::DEFAULT;

        {
            DeviceZoneScopedN("RISCV0");
            // All but the last packet: linked=true to reserve the VC path
            for (uint32_t i = 0; i < num_of_transactions - 1; i++) {
                noc.async_write_multicast<mcast_opts>(
                    unicast_ep,
                    multicast_ep,
                    bytes_per_transaction,
                    num_subordinates,
                    {.addr = src_addr},
                    {.noc_x_start = mcast_start_x,
                     .noc_y_start = mcast_start_y,
                     .noc_x_end = mcast_end_x,
                     .noc_y_end = mcast_end_y,
                     .addr = dst_addr},
                    true);  // linked
            }
            // Last packet: unlinked to release the VC
            noc.async_write_multicast<mcast_opts>(
                unicast_ep,
                multicast_ep,
                bytes_per_transaction,
                num_subordinates,
                {.addr = src_addr},
                {.noc_x_start = mcast_start_x,
                 .noc_y_start = mcast_start_y,
                 .noc_x_end = mcast_end_x,
                 .noc_y_end = mcast_end_y,
                 .addr = dst_addr});
            noc.async_write_barrier();
        }

        log_estimator_metadata(
            test_id,
            noc.get_noc_id(),
            num_of_transactions,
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
