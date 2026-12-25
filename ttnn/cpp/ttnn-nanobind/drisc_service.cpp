// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "drisc_service.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <internal/drisc_service/client.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

namespace ttnn::drisc_service {

namespace ds = tt::tt_metal::internal::drisc_service;

void py_module(nb::module_& mod) {
    nb::class_<ds::DeviceSeat>(mod, "DeviceSeat", "Where Tensix cores drive one client's slot.")
        .def_ro("drisc_x", &ds::DeviceSeat::drisc_x)
        .def_ro("drisc_y", &ds::DeviceSeat::drisc_y)
        .def_ro("command_queue_addr", &ds::DeviceSeat::command_queue_addr)
        .def_ro("doorbell_addr", &ds::DeviceSeat::doorbell_addr)
        .def_ro("run_addr", &ds::DeviceSeat::run_addr)
        .def_ro("holds_addr", &ds::DeviceSeat::holds_addr)
        .def_ro("discard_addr", &ds::DeviceSeat::discard_addr);

    nb::class_<ds::Client>(mod, "Client", R"doc(
        A client of the DRISC service whose seats Tensix cores drive, detached when destroyed.

        The DRISCs write to its control pages for as long as it is attached: call ``detach`` before freeing them or
        closing the device.

        Args:
            mesh_device (ttnn.MeshDevice): the mesh that owns the chip.
            chip_id (int): the chip.
            banks (list[int]): the DRAM banks; the client takes both seats of each.
            control_page (Callable[[int, int], tuple[int, int, int]]): gives a (bank, noc) seat's control page in
                Tensix L1, ``PAGE_BYTES`` long and 16 B aligned, as (address, virtual x, virtual y).
            noc0_write_vcs (list[int], optional): one VC per bank; the NoC1 seats then write copies on NoC0.
    )doc")
        .def(
            "__init__",
            [](ds::Client* self,
               const tt::tt_metal::distributed::MeshDevice& mesh_device,
               uint32_t chip_id,
               const std::vector<uint32_t>& banks,
               const std::function<std::tuple<uint64_t, uint32_t, uint32_t>(uint32_t, uint32_t)>& control_page,
               const std::optional<std::vector<uint32_t>>& noc0_write_vcs) {
                if (noc0_write_vcs && noc0_write_vcs->size() != banks.size()) {
                    throw nb::value_error("noc0_write_vcs takes one VC per bank");
                }
                if (std::set<uint32_t>(banks.begin(), banks.end()).size() != banks.size()) {
                    throw nb::value_error("banks repeats a bank");
                }
                const auto chips = mesh_device.get_device_ids();
                if (std::ranges::find(chips, static_cast<tt::ChipId>(chip_id)) == chips.end()) {
                    throw nb::value_error("chip_id is not one of the mesh's chips");
                }
                new (self) ds::Client(
                    ds::umd_cluster(mesh_device),
                    static_cast<tt::ChipId>(chip_id),
                    banks,
                    ds::IssuePath::Shared,
                    ds::MpfeWeights{},
                    [&](uint32_t bank, uint32_t noc) {
                        const auto [local_addr, noc_x, noc_y] = control_page(bank, noc);
                        TT_FATAL(
                            (noc_x | noc_y) >> ds::noc_coord_bits == 0,
                            "control page of bank {}: ({}, {}) is not a NoC coordinate",
                            bank,
                            noc_x,
                            noc_y);
                        ds::DeviceControlPage page{
                            .local_addr = local_addr, .noc_xy_addr = ds::pack_noc_xy(noc_x, noc_y), .paced = true};
                        if (noc == ds::free_tile_noc && noc0_write_vcs) {
                            page.noc0_write_vc = (*noc0_write_vcs)[std::ranges::find(banks, bank) - banks.begin()];
                        }
                        return page;
                    });
            },
            nb::arg("mesh_device"),
            nb::arg("chip_id"),
            nb::arg("banks"),
            nb::arg("control_page"),
            nb::arg("noc0_write_vcs") = nb::none(),
            nb::keep_alive<1, 2>())
        .def(
            "seat",
            [](ds::Client& client, uint32_t bank, uint32_t noc) { return client.seat(bank, noc).device_seat(); },
            nb::arg("bank"),
            nb::arg("noc"),
            "The device seat serving ``bank`` on ``noc``.")
        .def(
            "run_count",
            [](ds::Client& client, uint32_t bank, uint32_t noc) { return client.seat(bank, noc).run_count(); },
            nb::arg("bank"),
            nb::arg("noc"),
            "The seat's run word: it copies while this is positive.")
        .def(
            "detach",
            &ds::Client::detach,
            nb::call_guard<nb::gil_scoped_release>(),
            "Detaches every seat; True once nothing they issued is in flight. ``seat`` and ``run_count`` then raise.");

    mod.attr("QUEUE_CAPACITY") = ds::queue_capacity;
    mod.attr("MAX_LIST_COPIES") = ds::max_list_copies;
    mod.attr("NUM_UNICAST_VCS") = ds::num_unicast_vcs;
    mod.attr("PAGE_BYTES") = ds::device_page_bytes;
    mod.attr("PAGE_DONE_WORD") = ds::device_page_done_word;
    mod.attr("PAGE_HOLDS_ACKED_WORD") = ds::device_page_holds_acked_word;
    mod.attr("PAGE_RETIRED_WORD") = ds::device_page_retired_word;
    mod.def(
        "bank_copy_command",
        &ds::bank_copy_command,
        nb::arg("seat"),
        nb::arg("src_addr"),
        nb::arg("dst_x"),
        nb::arg("dst_y"),
        nb::arg("dst_addr"),
        nb::arg("size"),
        "The words of a command that copies from the seat's bank to Tensix L1, virtual coordinates.");
    mod.def(
        "bank_list_command",
        &ds::bank_list_command,
        nb::arg("seat"),
        nb::arg("list_addr"),
        nb::arg("count"),
        "The words of a command that runs ``count`` copy commands listed in the seat's bank.");
}

}  // namespace ttnn::drisc_service
