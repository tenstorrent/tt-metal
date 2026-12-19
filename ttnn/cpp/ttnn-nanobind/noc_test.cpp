// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn-nanobind/noc_test.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include <internal/ethernet_cores.hpp>
#include <internal/noc_test_endpoints.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace ttnn::noc_test {

namespace distributed = tt::tt_metal::distributed;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::distributed::MeshDevice;

void py_module(nb::module_& mod) {
    mod.def(
        "get_ethernet_cores",
        [](const MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord) {
            std::vector<nb::dict> cores;
            for (const auto& core : tt::tt_metal::internal::ethernet::get_ethernet_cores(mesh_device, device_coord)) {
                nb::dict entry;
                entry["logical"] = nb::cast(core.logical);
                entry["virtual"] = nb::cast(core.virtual_core);
                entry["active"] = core.active;
                entry["channel"] = core.channel;
                cores.push_back(std::move(entry));
            }
            return cores;
        },
        nb::arg("mesh_device").noconvert(),
        nb::arg("device_coord"),
        R"doc(
        Every Ethernet core of the chip at ``device_coord``, sorted by channel, as dicts with ``logical``
        (logical Ethernet CoreCoord), ``virtual`` (CoreCoord a NOC transaction addresses), ``active`` (linked core;
        False for an idle one) and ``channel``.
    )doc");
    mod.def(
        "get_ethernet_l1_range",
        [](const MeshDevice& mesh_device) {
            const auto range = tt::tt_metal::internal::ethernet::get_common_unreserved_l1_range(mesh_device);
            return std::make_pair(range.start, range.end);
        },
        nb::arg("mesh_device").noconvert(),
        R"doc(
        ``(start, end)`` of the unreserved L1 that both active and idle Ethernet cores of ``mesh_device`` leave to
        kernels.
    )doc");

    mod.def(
        "get_endpoints",
        [](const MeshDevice& mesh_device,
           const distributed::MeshCoordinate& device_coord,
           bool dram,
           uint8_t pcie,
           uint8_t arc,
           uint8_t l2cpu,
           uint32_t region_bytes,
           uint32_t packet_bytes) {
            namespace noc_test = tt::tt_metal::internal::noc_test;
            constexpr std::array<const char*, 4> kinds = {"dram", "pcie", "arc", "l2cpu"};
            std::vector<nb::dict> endpoints;
            for (const auto& e : noc_test::get_endpoints(
                     mesh_device,
                     device_coord,
                     {.dram = dram,
                      .pcie = static_cast<noc_test::Use>(pcie),
                      .arc = static_cast<noc_test::Use>(arc),
                      .l2cpu = static_cast<noc_test::Use>(l2cpu),
                      .region_bytes = region_bytes,
                      .packet_bytes = packet_bytes})) {
                nb::dict entry;
                entry["kind"] = kinds[static_cast<size_t>(e.kind)];
                entry["noc0"] = nb::make_tuple(e.noc0.x, e.noc0.y);
                entry["xy"] = nb::make_tuple(e.xy.x, e.xy.y);
                entry["nocs"] = nb::make_tuple(e.nocs[0], e.nocs[1]);
                entry["index"] = e.index;
                entry["subchannel"] = e.subchannel;
                entry["address"] = e.address;
                entry["expected"] = nb::cast(e.expected);
                endpoints.push_back(std::move(entry));
            }
            return endpoints;
        },
        nb::arg("mesh_device").noconvert(),
        nb::arg("device_coord"),
        nb::arg("dram"),
        nb::arg("pcie"),
        nb::arg("arc"),
        nb::arg("l2cpu"),
        nb::arg("region_bytes"),
        nb::arg("packet_bytes"),
        R"doc(
        NOC integrity test destinations of the chip at ``device_coord`` beyond Tensix, Ethernet and each GDDR channel's
        preferred NIU, as dicts with ``kind`` ("dram", "pcie", "arc", "l2cpu"), ``noc0`` and ``xy`` (physical and
        kernel coordinate), ``nocs`` (per NOC, whether to target it), ``index``, ``subchannel``, ``address`` and
        ``expected`` (ARC words a correct read returns). ``pcie``, ``arc`` and ``l2cpu`` take the test settings'
        values: 0 off, 1 on (fails with the reason when the kind cannot be tested safely), 2 on wherever it can be
        (otherwise left out with a warning). See tt_metal/api/internal/noc_test_endpoints.hpp.
    )doc");

    mod.def(
        "host_multicast_write",
        [](const MeshDevice& mesh_device,
           const distributed::MeshCoordinate& device_coord,
           const CoreCoord& logical_start,
           const CoreCoord& logical_end,
           uint64_t address,
           const std::vector<uint32_t>& words,
           uint8_t noc) {
            tt::tt_metal::internal::noc_test::host_multicast_write(
                mesh_device, device_coord, logical_start, logical_end, address, words, noc);
        },
        nb::arg("mesh_device").noconvert(),
        nb::arg("device_coord"),
        nb::arg("logical_start"),
        nb::arg("logical_end"),
        nb::arg("address"),
        nb::arg("words"),
        nb::arg("noc") = 0,
        R"doc(
        NOC integrity test: multicasts ``words`` from the host into the Tensix cores ``logical_start`` to
        ``logical_end`` of the chip at ``device_coord``, through its PCIe tile on NOC ``noc``, as firmware load does,
        and returns once the writes have landed. See tt_metal/api/internal/noc_test_endpoints.hpp.
    )doc");
}

}  // namespace ttnn::noc_test
