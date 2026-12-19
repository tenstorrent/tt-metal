// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include <optional>
#include <type_traits>
#include <utility>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
using namespace dataflow_kernel_lib;

// These type checks must compile in passing integration tests, not only in
// negative contracts where an intended compiler error could mask their failure.
static_assert(std::is_same_v<
              decltype(detail::make_mcast_semaphore<SemaphoreBindingToken{0, SemScope::EXTERNAL}>()),
              Semaphore<ProgrammableCoreType::TENSIX>>);
static_assert(std::is_same_v<
              decltype(detail::make_mcast_semaphore<SemaphoreBindingToken{0, SemScope::DM_LOCAL_CACHED}>()),
              Semaphore<ProgrammableCoreType::TENSIX>>);
static_assert(McastSemaphoreBinding{SemaphoreBindingToken{0, SemScope::EXTERNAL}}.scope == SemScope::EXTERNAL);
static_assert(
    McastSemaphoreBinding{SemaphoreBindingToken{0, SemScope::DM_LOCAL_CACHED}}.scope == SemScope::DM_LOCAL_CACHED);
static_assert(std::is_same_v<decltype(detail::make_mcast_semaphore<nullptr>()), std::nullptr_t>);

template <typename Pipe, typename = void>
struct HasRoundOnlyReceive : std::false_type {};
template <typename Pipe>
struct HasRoundOnlyReceive<Pipe, std::void_t<decltype(std::declval<Pipe&>().receive(0u))>> : std::true_type {};

template <typename Pipe, typename = void>
struct HasReceiveAndForward : std::false_type {};
template <typename Pipe>
struct HasReceiveAndForward<
    Pipe,
    std::void_t<
        decltype(std::declval<Pipe&>().receive_and_forward(0u, 2048u, 0u)),
        decltype(std::declval<Pipe&>().template receive_and_forward<SourceL1Guard::CallerManaged>(0u, 2048u, 0u))>>
    : std::true_type {};

void kernel_main() {
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("mcast_ct_offset"),
        get_named_compile_time_arg_val("mcast_rt_offset")>();
    constexpr auto absent = McastArgs<
        get_named_compile_time_arg_val("absent_mcast_ct_offset"),
        get_named_compile_time_arg_val("absent_mcast_rt_offset")>();
    constexpr auto barrier = McastArgs<
        get_named_compile_time_arg_val("barrier_mcast_ct_offset"),
        get_named_compile_time_arg_val("barrier_mcast_rt_offset")>();
    static_assert(!absent.active);
    constexpr uint32_t base = 0;
    constexpr uint32_t rounds = get_compile_time_arg_val(base);
    constexpr bool control = get_compile_time_arg_val(base + 1);
    constexpr bool caller_managed = get_compile_time_arg_val(base + 2);
    constexpr bool dynamic = get_compile_time_arg_val(base + 3);
    constexpr uint32_t max_pages = get_compile_time_arg_val(base + 4);
    constexpr bool mixed_events = get_compile_time_arg_val(base + 5);
    constexpr bool delayed = get_compile_time_arg_val(base + 6);
    constexpr bool receiver_caller_managed = get_compile_time_arg_val(base + 7);
    constexpr bool alternating = get_compile_time_arg_val(base + 8);
    constexpr bool round_only_receive = get_compile_time_arg_val(base + 9);
    constexpr uint32_t control_value = get_compile_time_arg_val(base + 10);
    constexpr auto input_args = TensorAccessorArgs<base + 11>();
    static_assert(
        HasRoundOnlyReceive<decltype(mc.receiver(std::declval<const Noc&>()))>::value ==
        (mc.transfer_mode == TransferMode::Multicast));
    static_assert(HasReceiveAndForward<decltype(mc.receiver(std::declval<const Noc&>()))>::value);
    static_assert(HasReceiveAndForward<detail::InactiveReceiverPipe>::value);
    static_assert(
        std::is_same_v<
            decltype(absent.optional_sender(std::declval<const Noc&>())),
            std::optional<detail::InactiveSenderPipe>> &&
        std::is_same_v<
            decltype(absent.optional_receiver(std::declval<const Noc&>())),
            std::optional<detail::InactiveReceiverPipe>>);
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(1));
    const uint32_t input_base = get_arg_val<uint32_t>(2);
    const uint32_t output_base = get_arg_val<uint32_t>(3);
    const bool inside = get_arg_val<uint32_t>(4);
    const bool spectator = get_arg_val<uint32_t>(5);
    Noc noc;
    CircularBuffer source(0), destination(1);
    source.reserve_back(2 * max_pages);
    destination.reserve_back(2 * max_pages);
    const uint32_t source_addr = source.get_write_ptr(), destination_addr = destination.get_write_ptr();
    // Multicast tests protect sentinel initialization with the attached start barrier.
    // Positional API tests have no barrier; initializing their landing region could race
    // a valid handshake-free transfer, so leave it untouched.
    if constexpr (barrier.active) {
        for (uint32_t i = 0; i < 4096 * max_pages / 4; ++i) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(destination_addr)[i] = 0x5a5a5a5a;
        }
    }
    auto sender = mc.optional_sender(noc);
#ifdef MCAST_TEST_DELAY_RECEIVER_CONSTRUCTION
    if (inside) {
        riscv_wait(1000000);
    }
#endif
    auto receiver = mc.optional_receiver(noc);
    auto barrier_sender = barrier.optional_sender(noc);
    auto barrier_receiver = barrier.optional_receiver(noc);
    // Start and finish barriers include nonparticipants, so their sentinel is observed after all
    // payload writes, without racing initialization or a sender's final transfer.
    if (barrier_sender) {
        barrier_sender->send_signal();
    } else if (barrier_receiver) {
        barrier_receiver->receive_signal();
    }
    for (uint32_t r = 0; r < rounds; ++r) {
        const uint32_t pages = dynamic ? (r % 2 ? max_pages : 1) : 1;
        const uint32_t dst = destination_addr + (dynamic && (r % 2) ? 2048 * max_pages : 0);
        const bool in_place = !alternating || (r / mc.num_senders) % 2 == 0;
        const bool control_event = control || (mixed_events && (r % 2));
        // Rotating Flag senders send only VALID.
        const uint32_t signal_value =
            mc.signal == DataReadySignal::Counter || mc.rotating ? VALID : control_value + (mixed_events ? r % 3 : 0);
        if (mc.should_send(r)) {
#ifdef MCAST_TEST_STRESS_FLAG_SOURCE_LIFETIME
            // Keep writes ahead of the flag multicast so a premature source clear is observable.
            for (uint32_t i = 0; i < 8; ++i) {
                noc.async_write(CoreLocalMem<uint32_t>(source_addr), output, 2048, {}, {.page_id = output_base});
            }
#endif
            if (control_event) {
                if constexpr (caller_managed) {
                    sender->send_signal<SourceL1Guard::CallerManaged>(signal_value);
#ifndef MCAST_TEST_STRESS_FLAG_SOURCE_LIFETIME
                    noc.async_write_barrier();
#endif
                } else {
                    sender->send_signal(signal_value);
                }
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) =
                    mc.signal == DataReadySignal::Counter ? r + 1 : signal_value;
            } else {
                const uint32_t src = in_place ? dst : source_addr;
                for (uint32_t p = 0; p < pages; ++p) {
                    noc.async_read(
                        input,
                        CoreLocalMem<uint32_t>(src + 2048 * p),
                        2048,
                        {.page_id = input_base + r * max_pages + p},
                        {});
                }
                noc.async_read_barrier();
                if constexpr (caller_managed) {
                    sender->send<SourceL1Guard::CallerManaged>(src, dst, 2048 * pages);
#ifndef MCAST_TEST_STRESS_FLAG_SOURCE_LIFETIME
                    noc.async_write_barrier();
#endif
                } else {
                    sender->send(src, dst, 2048 * pages);
                }
            }
        } else if (receiver) {
            if constexpr (delayed) {
                if (r % 3 == 0) {
                    for (uint32_t i = 0; i < 10000; ++i) {
                        asm volatile("nop");
                    }
                }
            }
            if (control_event) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst) = receiver->receive_signal(r);
            } else {
                [&](auto& pipe) {
                    if constexpr (round_only_receive) {
                        pipe.receive(r);
                    } else if constexpr (receiver_caller_managed) {
                        pipe.template receive_and_forward<SourceL1Guard::CallerManaged>(dst, 2048 * pages, r);
                        for (uint32_t i = 0; i < 64; ++i) {
                            asm volatile("nop");
                        }
                        noc.async_writes_flushed();
                    } else {
                        pipe.receive_and_forward(dst, 2048 * pages, r);
                    }
                }(*receiver);
            }
        }
#ifndef MCAST_TEST_SUPPRESS_ROUND_OUTPUT
        if (inside) {
            for (uint32_t p = 0; p < pages; ++p) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(dst + 2048 * p),
                    output,
                    2048,
                    {},
                    {.page_id = output_base + r * max_pages + p});
            }
            noc.async_write_barrier();
        }
#endif
    }
#ifdef MCAST_TEST_SUPPRESS_ROUND_OUTPUT
    if (inside) {
        noc.async_write(
            CoreLocalMem<uint32_t>(destination_addr), output, 2048 * max_pages, {}, {.page_id = output_base});
        noc.async_write_barrier();
    }
#endif
    if (barrier_sender) {
        barrier_sender->send_signal();
    } else if (barrier_receiver) {
        barrier_receiver->receive_signal();
    }
    if (barrier.active && spectator) {
        noc.async_write(
            CoreLocalMem<uint32_t>(destination_addr), output, 2048, {}, {.page_id = output_base + rounds * max_pages});
        noc.async_write_barrier();
    }
}
