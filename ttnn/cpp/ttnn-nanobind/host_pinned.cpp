// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A region of host memory pinned for every chip of a mesh and mapped to each chip's NOC, for kernels that read or
// write host memory themselves through the PCIe core (the KV store's host tier). The region is anonymous memory
// owned by this object; Python sees it as a numpy array of bytes and asks, per chip, for the NOC address a kernel
// uses to reach byte 0 of it.

#include "host_pinned.hpp"

#include <sys/mman.h>
#include <linux/mman.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/memory_pin.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <internal/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

namespace ttnn::host_pinned {

namespace {

using tt::tt_metal::distributed::MeshCoordinate;
using tt::tt_metal::distributed::MeshCoordinateRange;
using tt::tt_metal::distributed::MeshCoordinateRangeSet;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::experimental::PinnedMemory;

class HostPinnedRegion {
public:
    // huge_page_log2: 0 = ordinary pages (the driver then needs an IOMMU that translates, or the pin fails as
    // "discontiguous"), 21 = transparent huge pages where granted, 30 = one mapping of 1 GiB hugetlb pages (physically
    // contiguous per GiB: without a translating IOMMU a region is one GiB at most).
    // coords: the chips the region is pinned for (empty: every chip). A pin takes one of a chip's outbound PCIe
    // windows, so a region of one chip's own bytes is pinned for that chip alone.
    HostPinnedRegion(
        const std::shared_ptr<MeshDevice>& mesh_device,
        size_t size_bytes,
        int huge_page_log2,
        const std::vector<MeshCoordinate>& coords) :
        mesh_device_(mesh_device), size_(size_bytes) {
        TT_FATAL(
            size_bytes > 0 && size_bytes % 4096 == 0, "HostPinnedRegion: size {} is not a multiple of 4096", size_);
        TT_FATAL(
            huge_page_log2 == 0 || huge_page_log2 == 21 || huge_page_log2 == 30,
            "HostPinnedRegion: huge_page_log2 {} is not 0, 21 or 30",
            huge_page_log2);
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
        if (huge_page_log2 == 30) {
            TT_FATAL(size_ % (size_t{1} << 30) == 0, "HostPinnedRegion: size {} is not a multiple of 1 GiB", size_);
            flags |= MAP_HUGETLB | (30 << MAP_HUGE_SHIFT);
        }
        void* p = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, flags, -1, 0);
        TT_FATAL(p != MAP_FAILED, "HostPinnedRegion: mmap of {} bytes failed: {}", size_, std::strerror(errno));
        // a child process (fork) never gets the region: no copy of pinned private huge pages at the fork
        if (::madvise(p, size_, MADV_DONTFORK) != 0) {
            const int err = errno;
            ::munmap(p, size_);
            TT_THROW("HostPinnedRegion: madvise(MADV_DONTFORK) of {} bytes failed: {}", size_, std::strerror(err));
        }
        if (huge_page_log2 == 21) {
            (void)::madvise(p, size_, MADV_HUGEPAGE);
        }
        // touch every page: the pin wants them present, and a later first touch would land in the data path
        std::memset(p, 0, size_);
        const size_t size = size_;
        memory_ = std::shared_ptr<uint8_t[]>(static_cast<uint8_t*>(p), [size](uint8_t* q) { ::munmap(q, size); });

        tt::tt_metal::HostBuffer view(ttsl::Span<uint8_t>(memory_.get(), size_), tt::tt_metal::MemoryPin(memory_));
        MeshCoordinateRangeSet chips;
        if (coords.empty()) {
            chips.merge(MeshCoordinateRange(mesh_device_->shape()));
        } else {
            for (const auto& coord : coords) {
                chips.merge(MeshCoordinateRange(coord, coord));
            }
        }
        pinned_ = PinnedMemory::Create(*mesh_device_, chips, view, /*map_to_noc=*/true);
        TT_FATAL(pinned_ != nullptr, "HostPinnedRegion: pinning {} bytes failed", size_);
    }

    ~HostPinnedRegion() {
        // unpin before the memory goes away
        pinned_.reset();
        memory_.reset();
    }

    HostPinnedRegion(const HostPinnedRegion&) = delete;
    HostPinnedRegion& operator=(const HostPinnedRegion&) = delete;

    size_t size() const { return size_; }
    uint8_t* data() const { return memory_.get(); }

    // (PCIe core XY encoding, 64-bit address on that endpoint) of byte 0 as the chip at `coord` reaches it
    std::pair<uint32_t, uint64_t> noc_addr(const MeshCoordinate& coord) const {
        auto* device = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        TT_FATAL(device != nullptr, "HostPinnedRegion: no device at {}", coord);
        auto addr = pinned_->get_noc_addr(device->id());
        TT_FATAL(addr.has_value(), "HostPinnedRegion: the region is not mapped to the NOC of the chip at {}", coord);
        return {addr->pcie_xy_enc, addr->addr};
    }

    uint64_t device_addr(const MeshCoordinate& coord) const {
        auto* device = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        TT_FATAL(device != nullptr, "HostPinnedRegion: no device at {}", coord);
        return pinned_->get_device_addr(device->id());
    }

    void release() {
        pinned_.reset();
        memory_.reset();
        size_ = 0;
    }

private:
    std::shared_ptr<MeshDevice> mesh_device_;
    size_t size_ = 0;
    std::shared_ptr<uint8_t[]> memory_;
    std::shared_ptr<PinnedMemory> pinned_;
};

}  // namespace

void py_module_types(nb::module_& mod) {
    nb::class_<HostPinnedRegion>(
        mod,
        "HostPinnedRegion",
        R"doc(
            Host memory pinned for every chip of a mesh and mapped to each chip's NOC.

            A kernel reaches it with reads and writes to the chip's PCIe core (``noc_addr``); the host reads and
            writes it through ``numpy()``. Nothing orders the two sides: the caller does.
        )doc");
}

void py_module(nb::module_& mod) {
    auto cls = static_cast<nb::class_<HostPinnedRegion>>(mod.attr("HostPinnedRegion"));
    cls.def(
           nb::init<const std::shared_ptr<MeshDevice>&, size_t, int, const std::vector<MeshCoordinate>&>(),
           nb::arg("mesh_device"),
           nb::arg("size_bytes"),
           nb::arg("huge_page_log2"),
           nb::arg("coords"),
           R"doc(Allocate ``size_bytes`` of zeroed host memory (``huge_page_log2``: 0 ordinary pages, 21 transparent huge pages, 30 hugetlb pages of 1 GiB) and pin it for the chips at ``coords`` (empty: every chip).)doc")
        .def(
            "__init__",
            [](HostPinnedRegion* self, const std::shared_ptr<MeshDevice>& mesh_device, size_t size_bytes, int log2) {
                new (self) HostPinnedRegion(mesh_device, size_bytes, log2, {});
            },
            nb::arg("mesh_device"),
            nb::arg("size_bytes"),
            nb::arg("huge_page_log2") = 30,
            R"doc(The same, pinned for every chip.)doc")
        .def_prop_ro("size", &HostPinnedRegion::size)
        .def(
            "noc_addr",
            &HostPinnedRegion::noc_addr,
            nb::arg("coord"),
            R"doc((pcie_xy_enc, address) of byte 0 as seen from the chip at ``coord``.)doc")
        .def("device_addr", &HostPinnedRegion::device_addr, nb::arg("coord"))
        .def(
            "numpy",
            [](nb::handle self) {
                auto& region = nb::cast<HostPinnedRegion&>(self);
                TT_FATAL(region.data() != nullptr, "HostPinnedRegion: released");
                const size_t shape[1] = {region.size()};
                return nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(region.data(), 1, shape, self);
            },
            R"doc(The region as a numpy array of bytes (no copy; it keeps the region alive).)doc")
        .def("release", &HostPinnedRegion::release, R"doc(Unpin and free now (before the device closes).)doc");

    mod.def(
        "pinning_parameters",
        [](const std::shared_ptr<MeshDevice>& mesh_device) {
            auto params = tt::tt_metal::experimental::GetMemoryPinningParameters(*mesh_device);
            nb::dict out;
            out["max_pins"] = params.max_pins;
            out["max_total_pin_size"] = params.max_total_pin_size;
            out["can_map_to_noc"] = params.can_map_to_noc;
            out["supports_read_only"] = params.supports_read_only;
            return out;
        },
        nb::arg("mesh_device"),
        R"doc(What the driver allows for pinned host memory on this mesh.)doc");
}

}  // namespace ttnn::host_pinned
