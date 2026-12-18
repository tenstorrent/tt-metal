// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_stream.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_lanes.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/codegen/conv2d_codegen_program_factory.hpp"

namespace ttnn::operations::experimental::quasar::conv2d_codegen {

namespace {

using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::TensorParamName;
using ttnn::prim::conv2d_codegen_kernel_args::bind_named_tensors;
using ttnn::prim::conv2d_codegen_kernel_args::set_named_args;
using ttnn::prim::conv2d_codegen_kernel_args::u32_arg;

constexpr const char* kStreamKernelDir = "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/";
// The transaction id of a sender's packets (its core's reader's reads carry 1 and 4: conv2d_lanes_read.cpp).
constexpr i64 kStreamSendTrid = 2;

}  // namespace

std::vector<std::pair<std::string, i64>> ColumnStreams::store_args() const {
    // One stream whose parts are both banks' tiles of a K tile, group after group; no foreign tile-rows
    // (conv2d_lanes.hpp).
    return {
        {"k_tiles", k_tiles},
        {"groups", groups},
        {"streams", 1},
        {"part_tiles", part_tiles()},
        {"part_banks", kLanes},
        {"tile_bytes", tile_bytes},
        {"store_tiles", store_tiles()},
        {"foreign_rows", 0},
        {"spread_groups", 0},
        {"in_row_tiles", k_tiles},
        {"out_row_tiles", part_tiles()},
        {"turn_tiles", 1},
        {"neos", kCompute}};
}

KernelSpec::CompilerOptions::Defines ColumnStreams::defines() const {
    KernelSpec::CompilerOptions::Defines defines;
    defines["LANES_BANK_ROW_TILES"] = std::to_string(bank_row_tiles);
    if (tap_tiles != 0) {
        defines["LANES_TAP_TILES"] = std::to_string(tap_tiles);
    }
    return defines;
}

ColumnStreamKernels column_stream_kernels(
    const ColumnStreams& streams,
    const std::vector<Column>& columns,
    tt::tt_metal::distributed::MeshDevice& device,
    std::uint32_t nonce) {
    TT_FATAL(
        streams.run_tiles >= 1 && streams.groups >= 1 && streams.bank_row_tiles >= streams.groups * streams.run_tiles &&
            streams.slots() < 0xFF && streams.packet_bytes() <= streams.packet_cap,
        "conv2d codegen: a column of {} groups of {} of a bank's {} channel tiles, {} slots, a packet of {} B (at "
        "most {})",
        streams.groups,
        streams.run_tiles,
        streams.bank_row_tiles,
        streams.slots(),
        streams.packet_bytes(),
        streams.packet_cap);
    ColumnStreamKernels kernels{
        .read =
            KernelSpec{
                .unique_id = KernelSpecName{kColumnStreamRead},
                .source = std::string(kStreamKernelDir) + "conv2d_lanes_read.cpp",
                .num_threads = 1,
            },
        .send =
            KernelSpec{
                .unique_id = KernelSpecName{kColumnStreamSend},
                .source = std::string(kStreamKernelDir) + "conv2d_lanes_send.cpp",
                .num_threads = 1,
            },
        .read_run = {.kernel = KernelSpecName{kColumnStreamRead}},
        .send_run = {.kernel = KernelSpecName{kColumnStreamSend}},
    };
    const auto defines = streams.defines();

    KernelSpec& read = kernels.read;
    read.hw_config = ttnn::create_reader_datamovement_config();
    read.compiler_options.defines = defines;
    bind_named_tensors(read, {"weight", "bias", "store"});
    set_named_args(read.compile_time_args, streams.store_args());
    set_named_args(read.compile_time_args, {{"read_window", streams.read_window}});
    read.runtime_arg_schema.runtime_arg_names = {"stream", "bank_tile"};
    read.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    KernelSpec& send = kernels.send;
    send.hw_config = ttnn::create_writer_datamovement_config();
    send.compiler_options.defines = defines;
    bind_named_tensors(send, {"store"});
    set_named_args(send.compile_time_args, streams.store_args());
    set_named_args(
        send.compile_time_args,
        {{"send_window", streams.send_window}, {"send_trid", kStreamSendTrid}, {"proof_lag", 0}});
    send.runtime_arg_schema.runtime_arg_names = {"stream", "rect"};
    send.runtime_arg_schema.common_runtime_arg_names = {"nonce"};

    kernels.read_run.common_runtime_arg_values["nonce"] = nonce;
    kernels.send_run.common_runtime_arg_values["nonce"] = nonce;
    const bool relay = column_streams_relay(streams);
    if (relay) {
        // The relay: the sender again, for a store that another core's sender fills (a slot is whole once the next
        // slot's mark is there).
        kernels.relay = send;
        kernels.relay->unique_id = KernelSpecName{kColumnStreamRelay};
        // (a relay's rectangle is the next core of its line alone)
        set_named_args(kernels.relay->compile_time_args, {{"proof_lag", 1}, {"send_most_dests", 1}});
        kernels.relay->compiler_options.defines["LANES_SEND_UNICAST"] = "1";
        kernels.relay_run.kernel = KernelSpecName{kColumnStreamRelay};
        kernels.relay_run.common_runtime_arg_values["nonce"] = nonce;
    }
    for (std::size_t j = 0; j < columns.size(); ++j) {
        const Column& column = columns[j];
        kernels.read_run.runtime_arg_values["stream"][column.injector] = 0;
        kernels.read_run.runtime_arg_values["bank_tile"][column.injector] = u32_arg(column.bank_tile);
        kernels.send_run.runtime_arg_values["stream"][column.injector] = 0;
        if (relay) {
            // The column's line: the rectangle's cores but the injector, from the one beside it outwards. Each
            // sender's rectangle is the next core of the line alone.
            TT_FATAL(
                column.first.x == column.last.x && column.injector.x == column.first.x &&
                    (column.injector.y <= column.first.y || column.injector.y >= column.last.y),
                "conv2d codegen: a relayed column is a line of cores with its injector ({}, {}) at one end",
                column.injector.x,
                column.injector.y);
            const bool up = column.injector.y <= column.first.y;  // the line goes to higher rows
            std::vector<CoreCoord> line;
            for (std::size_t y = column.first.y; y <= column.last.y; ++y) {
                const CoreCoord core(column.first.x, up ? y : column.last.y - (y - column.first.y));
                if (core != column.injector) {
                    line.push_back(core);
                }
            }
            TT_FATAL(!line.empty(), "conv2d codegen: a relayed column has a core beside its injector");
            kernels.send_run.runtime_arg_values["rect"][column.injector] =
                lanes_rect(device, line.front(), line.front(), column.injector, 0);
            for (std::size_t i = 0; i + 1 < line.size(); ++i) {
                kernels.relay_run.runtime_arg_values["stream"][line[i]] = 0;
                kernels.relay_run.runtime_arg_values["rect"][line[i]] =
                    lanes_rect(device, line[i + 1], line[i + 1], line[i], 0);
                kernels.relay_cores.push_back(line[i]);
            }
            continue;
        }
        // Every column's multicast on the runtime's multicast channel.
        kernels.send_run.runtime_arg_values["rect"][column.injector] =
            lanes_rect(device, column.first, column.last, column.injector, 0);
    }
    if (relay) {
        // The injector's packets on the runtime's unicast write channel too, to the first core of its line: a unicast
        // sender keeps the store's address of every core of its rectangle, which is that one core
        // (conv2d_lanes_send.cpp).
        send.compiler_options.defines["LANES_SEND_UNICAST"] = "1";
        set_named_args(send.compile_time_args, {{"send_most_dests", 1}});
    }
    return kernels;
}

}  // namespace ttnn::operations::experimental::quasar::conv2d_codegen
