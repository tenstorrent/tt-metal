// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>

namespace tt::tt_fabric {
struct SenderWorkerAdapterSpec;

namespace bench {

// One credit-return endpoint on a dedicated Tensix. The producer owns the
// connection until close. Finish the workload only after the producer closes.
class FabricDrainer {
public:
    FabricDrainer(const tt_metal::distributed::MeshDevice& mesh, uint8_t depth, uint32_t slot_bytes, uint32_t l1_base);

    SenderWorkerAdapterSpec connection(tt_metal::CoreCoord virtual_core) const;
    uint32_t status_address() const { return status_; }
    void reset(tt_metal::IDevice* device, tt_metal::CoreCoord core) const;

    // Supplying a warmup count enables device timestamps on the first measured
    // and last packet. Leave it unset for the untimed mux throughput benchmark.
    // A nonzero credit_dither_cycles holds each credit for a pseudo-random time in
    // [rtt - dither / 2, rtt + dither / 2), floored at zero, drawn from dither_seed.
    void add_kernel(
        tt_metal::Program& program,
        tt_metal::CoreCoord core,
        uint64_t packets,
        tt_metal::NOC noc = tt_metal::NOC::RISCV_0_default,
        std::optional<uint32_t> warmup_packets = std::nullopt,
        uint32_t credit_rtt_cycles = 0,
        uint32_t credit_dither_cycles = 0,
        uint32_t dither_seed = 0) const;

    struct Timestamps {
        uint64_t first;
        uint64_t last;
    };
    Timestamps timestamps(tt_metal::IDevice* device, tt_metal::CoreCoord core) const;
    static uint32_t credit_stream();

private:
    uint8_t depth_;
    uint32_t slot_bytes_;
    uint32_t status_;
    uint32_t info_;
    uint32_t handshake_;
    uint32_t cursor_;
    uint32_t timestamps_;
    uint32_t ring_;
};

}  // namespace bench
}  // namespace tt::tt_fabric
