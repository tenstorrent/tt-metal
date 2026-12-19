// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Rotating-sender timing kernel. Every core on a line stages its shard before the measured loop,
// then senders take `sends_per_turn` consecutive sends per turn without DRAM traffic or extra
// barriers. Both faces pass the turn, not the send, as the round. Results are written once after
// the loop: with equal addresses every landing region ends with sender 0's shard (sends forward
// the region in place), otherwise with the last sender's shard.
// The untimed verify mode (equal addresses, payload sends) stamps each send's first word with its
// index and checks it on every receiver; a missed payload leaves the first word corrupted.
#include <stdint.h>
#include <optional>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t turns = get_compile_time_arg_val(0);
    constexpr uint32_t sends_per_turn = get_compile_time_arg_val(1);
    constexpr uint32_t payload_pages = get_compile_time_arg_val(2);
    constexpr bool equal_addresses = get_compile_time_arg_val(3);
    constexpr bool caller_managed = get_compile_time_arg_val(4);
    constexpr bool control = get_compile_time_arg_val(5);
    constexpr bool verify = get_compile_time_arg_val(6);
    constexpr uint32_t page_bytes = 2048;
    constexpr uint32_t payload_bytes = payload_pages * page_bytes;
    constexpr auto input_args = TensorAccessorArgs<7>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("mcast_ct_offset"),
        get_named_compile_time_arg_val("mcast_rt_offset")>();

    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1));
    const uint32_t rank = get_arg_val<uint32_t>(2);

    Noc noc;
    CircularBuffer stage(0), land(1);
    stage.reserve_back(payload_pages);
    land.reserve_back(payload_pages);
    const uint32_t stage_addr = stage.get_write_ptr(), land_addr = land.get_write_ptr();
    const uint32_t staged_addr = equal_addresses ? land_addr : stage_addr;
    for (uint32_t page = 0; page < payload_pages; ++page) {
        noc.async_read(
            input,
            CoreLocalMem<uint32_t>(staged_addr + page * page_bytes),
            page_bytes,
            {.page_id = rank * payload_pages + page},
            {});
    }
    noc.async_read_barrier();

    static_assert(!verify || (equal_addresses && !control && !caller_managed));
    volatile tt_l1_ptr uint32_t* land_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land_addr);
    bool mismatch = false;

    auto sender = mc.optional_sender(noc);
    auto receiver = mc.optional_receiver(noc);
    for (uint32_t turn = 0; turn < turns; ++turn) {
        const bool sends = mc.should_send(turn);
        for (uint32_t block = 0; block < sends_per_turn; ++block) {
            const uint32_t marker = turn * sends_per_turn + block + 1;
            if (sends) {
                if constexpr (verify) {
                    land_words[0] = marker;
                }
                if constexpr (control) {
                    if constexpr (caller_managed) {
                        sender->send_signal<SourceL1Guard::CallerManaged>();
                    } else {
                        sender->send_signal();
                    }
                } else if constexpr (caller_managed) {
                    sender->send<SourceL1Guard::CallerManaged>(staged_addr, land_addr, payload_bytes);
                } else {
                    sender->send(staged_addr, land_addr, payload_bytes);
                }
            } else if (receiver) {
                if constexpr (control) {
                    receiver->receive_signal(turn);
                } else {
                    receiver->receive(turn);
                    if constexpr (verify) {
                        mismatch |= land_words[0] != marker;
                    }
                }
            }
        }
    }
    noc.async_write_barrier();
    if constexpr (verify) {
        // The shard is uniform, so the second word restores the first unless a send was missed.
        land_words[0] = mismatch ? ~land_words[1] : land_words[1];
    }

    for (uint32_t page = 0; page < payload_pages; ++page) {
        noc.async_write(
            CoreLocalMem<uint32_t>(land_addr + page * page_bytes),
            output,
            page_bytes,
            {},
            {.page_id = rank * payload_pages + page});
    }
    noc.async_write_barrier();
}
