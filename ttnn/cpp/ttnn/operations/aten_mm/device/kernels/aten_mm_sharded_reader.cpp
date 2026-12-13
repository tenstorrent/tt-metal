// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_mm, height-sharded mode — reader (NCRISC / NoC0).
//
// A, the residual and the output are height-sharded in L1 on one grid; their CBs are globally allocated on the shards
// (aten_mm_sharded_program_factory.cpp). This kernel hands compute the A shard and the residual shard in place
// (reserve + push, no data movement), then streams B in num_chunks chunks of nc output columns: chunk c holds B's
// tiles (k, c * nc + j) at slot position k * nc + j, followed by the bias row's nc tiles (has_bias). Every core
// consumes every chunk, so each is multicast: chunk c on channel c % num_senders, whose fixed sender reads it from DRAM
// into its staging slot ahead of the round (its first chunk at kernel start, its next one right after sending), then
// multicasts it into every core's B ring slot (its own included); the other cores ack and wait.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

// B's multicast channels, attached back to back by the host (as aten_mm_dataflow_common.hpp's PanelSliceChannels):
// channel s's sender multicasts from its staging slot into every core's ring slot (its own included: the send's source
// and destination differ) and returns once the source has been read out; every other core acks and waits.
template <uint32_t CT, uint32_t RT, uint32_t N>
struct BChannels {
    using Head = dataflow_kernel_lib::McastArgs<CT, RT>;
    using Next = BChannels<Head::next_compile_time_args_offset(), Head::next_runtime_args_offset(), N - 1>;
    static bool can_send(uint32_t s) {
        if (s == 0) {
            constexpr Head channel{};
            return channel.can_send();
        }
        return Next::can_send(s - 1);
    }
    static void send(uint32_t s, const Noc& noc, uint32_t src, uint32_t dst, uint32_t bytes) {
        if (s == 0) {
            constexpr Head channel{};
            channel.optional_sender(noc)->send(src, dst, bytes);
        } else {
            Next::send(s - 1, noc, src, dst, bytes);
        }
    }
    static void receive(uint32_t s, const Noc& noc, uint32_t round) {
        if (s == 0) {
            constexpr Head channel{};
            channel.optional_receiver(noc)->receive(round);  // (one core: no receiver role, a no-op)
        } else {
            Next::receive(s - 1, noc, round);
        }
    }
};
template <uint32_t CT, uint32_t RT>
struct BChannels<CT, RT, 0> {
    static bool can_send(uint32_t) { return false; }
    static void send(uint32_t, const Noc&, uint32_t, uint32_t, uint32_t) {}
    static void receive(uint32_t, const Noc&, uint32_t) {}
};

void kernel_main() {
    constexpr uint32_t mt = get_named_compile_time_arg_val("mt");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t nt = get_named_compile_time_arg_val("nt");
    constexpr uint32_t nc = get_named_compile_time_arg_val("nc");
    constexpr uint32_t num_chunks = get_named_compile_time_arg_val("num_chunks");
    constexpr uint32_t chunk_tiles = get_named_compile_time_arg_val("chunk_tiles");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr bool transpose_b = get_named_compile_time_arg_val("transpose_b") != 0;
    constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
    constexpr bool has_residual = get_named_compile_time_arg_val("has_residual") != 0;
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_b = get_named_compile_time_arg_val("cb_b");
    constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t chunk_bytes = chunk_tiles * tile_bytes;
    constexpr uint32_t num_senders = get_named_compile_time_arg_val("num_senders");

    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t bias_addr = get_common_arg_val<uint32_t>(1);
    constexpr auto b_args = TensorAccessorArgs<0>();
    constexpr auto bias_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto b_acc = TensorAccessor(b_args, b_addr, tile_bytes);
    [[maybe_unused]] const auto bias_acc = TensorAccessor(bias_args, bias_addr, tile_bytes);

    // The shards, in place: compute reads them straight from L1.
    cb_reserve_back(cb_a, mt * kt);
    cb_push_back(cb_a, mt * kt);
    if constexpr (has_residual) {
        cb_reserve_back(cb_res, mt * nt);
        cb_push_back(cb_res, mt * nt);
    }

    // Chunk c from DRAM into `dst`: B tile (k, n0 + j) at k * nc + j (stored (n0 + j, k) with transpose_b), then the
    // bias row's tiles n0 + j at kt * nc + j.
    auto read_chunk = [&](uint32_t c, uint32_t dst) {
        const uint32_t n0 = c * nc;
        for (uint32_t k = 0; k < kt; ++k) {
            for (uint32_t j = 0; j < nc; ++j) {
                const uint32_t page = transpose_b ? (n0 + j) * kt + k : k * nt + (n0 + j);
                noc_async_read_page(page, b_acc, dst + (k * nc + j) * tile_bytes);
            }
        }
        if constexpr (has_bias) {
            for (uint32_t j = 0; j < nc; ++j) {
                noc_async_read_page(n0 + j, bias_acc, dst + (kt * nc + j) * tile_bytes);
            }
        }
    };

    // The num_senders channels the host attached back to back (chunk c on channel c % num_senders, fixed senders).
    using Channels = BChannels<
        get_named_compile_time_arg_val("b_mcast_ct_offset"),
        get_named_compile_time_arg_val("b_mcast_rt_offset"),
        num_senders>;
    Noc noc;
    constexpr uint32_t NONE = 0xFFFFFFFFu;
    uint32_t mine = NONE;  // the channel this core sends on (at most one: the senders differ)
    for (uint32_t s = 0; s < num_senders; ++s) {
        if (Channels::can_send(s)) {
            mine = s;
        }
    }

    const uint32_t stage = get_write_ptr(cb_stage);
    if (mine != NONE) {
        MaybeDeviceZoneScope("reader_b_stage");
        read_chunk(mine, stage);  // its round may be ahead: the read lands meanwhile
    }

    for (uint32_t c = 0; c < num_chunks; ++c) {
        cb_reserve_back(cb_b, chunk_tiles);
        const uint32_t slot = get_write_ptr(cb_b);
        const uint32_t s = c % num_senders;
        if (s == mine) {
            MaybeDeviceZoneScope("reader_b_send");  // includes the staged read's barrier and the receivers' acks
            noc_async_read_barrier();
            Channels::send(s, noc, stage, slot, chunk_bytes);  // returns once the staging slot has been read out
            if (c + num_senders < num_chunks) {
                read_chunk(c + num_senders, stage);
            }
        } else {
            MaybeDeviceZoneScope("reader_b_recv");
            Channels::receive(s, noc, 0);
        }
        cb_push_back(cb_b, chunk_tiles);
    }
    noc_async_read_barrier();
}
