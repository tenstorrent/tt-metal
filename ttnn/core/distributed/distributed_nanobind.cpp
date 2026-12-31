// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/distributed/distributed_nanobind.hpp"

#include <tt-metalium/execution/slow_dispatch.hpp>
#include <nanobind/stl/map.h>

#include <tt_stl/reflection.hpp>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <optional>
#include <sstream>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/make_iterator.h>
#include <nanobind/operators.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/deprecation.hpp"
#include "ttnn-nanobind/nanobind_helpers.hpp"
#include "ttnn-nanobind/small_vector_caster.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/dispatch_context.hpp>
#include <tt-metalium/experimental/mesh_device_ownership.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/discovery/metal_device_properties.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/maybe_remote.hpp>
#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <internal/mesh_device.hpp>
#include <tt_stl/assert.hpp>
#include "ttnn/types.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/distributed/tensor_topology.hpp"
#include "distribution_mode.hpp"

#include "ttnn/tensor/types.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn-nanobind/pipeline_module_nanobind.hpp"

namespace {

// The device a mesh coordinate names, or the mesh's first local device when none is given.
// MeshDevice::get_device returns nullptr for a coordinate outside the mesh, and the raw L1
// accessors would dereference it, so that is refused here with the coordinate in the message.
tt::tt_metal::IDevice* device_at(
    tt::tt_metal::distributed::MeshDevice* mesh,
    const std::optional<tt::tt_metal::distributed::MeshCoordinate>& coord) {
    if (!coord.has_value()) {
        for (const auto& c : tt::tt_metal::distributed::MeshCoordinateRange(mesh->shape())) {
            if (mesh->is_local(c)) {
                return tt::tt_metal::internal::get_device(*mesh, c);
            }
        }
        TT_THROW("Mesh of shape {} has no local devices", mesh->shape());
    }
    tt::tt_metal::IDevice* device = tt::tt_metal::internal::get_device(*mesh, *coord);
    TT_FATAL(device != nullptr, "MeshCoordinate {} is outside the mesh of shape {}", *coord, mesh->shape());
    return device;
}

}  // namespace

// note from nanobind docs:
// We strongly recommend that you replace all use of std::unique_ptr<T> by
// std::unique_ptr<T, nb::deleter<T>> in your code. Without the latter type
// declaration, which references a custom nanobind-provided deleter nb::deleter<T>,
// nanobind cannot transfer ownership of objects constructed using nb::init<...>
// to C++ and will refuse to do so with an error message. Further detail on this
// special case can be found in the advanced section on object ownership.

using namespace tt::tt_metal;

namespace ttnn::distributed {

class SystemMeshDescriptor {
private:
    MeshShape global_shape_;
    MeshShape local_shape_;
    tt::tt_metal::distributed::MeshContainer<tt::tt_metal::distributed::MaybeRemote<int>> device_ids_;

    explicit SystemMeshDescriptor(const tt::tt_metal::distributed::SystemMesh& system_mesh) :
        global_shape_(system_mesh.shape()),
        local_shape_(system_mesh.local_shape()),
        device_ids_(global_shape_, system_mesh.get_mapped_devices(global_shape_).device_ids) {}

public:
    SystemMeshDescriptor() : SystemMeshDescriptor(tt::tt_metal::distributed::SystemMesh::instance()) {}
    explicit SystemMeshDescriptor(MetalEnv& env) : SystemMeshDescriptor(env.get_system_mesh()) {}

    const MeshShape& shape() const { return global_shape_; }
    const MeshShape& local_shape() const { return local_shape_; }

    int get_device_id(const MeshCoordinate& coord) const {
        TT_FATAL(device_ids_.at(coord).is_local(), "Device at {} is remote.", coord);
        return device_ids_.at(coord).value();
    }

    bool is_local(const MeshCoordinate& coord) const { return device_ids_.at(coord).is_local(); }

    bool all_local() const { return global_shape_ == local_shape_; }
};

namespace {

// Python wrappers of submeshes created or listed through the parent, each holding a reference to the parent so the
// parent mesh (and through it the MetalEnv) outlives them. Registered with nb::detail::keep_alive per element so the
// parent is released after the child's C++ destructor runs (unlike dynamic attributes, which nanobind clears first).
nb::list wrap_submeshes(nb::handle parent, std::vector<std::shared_ptr<MeshDevice>> submeshes) {
    nb::list result;
    for (auto& submesh : submeshes) {
        nb::object child = nb::cast(std::move(submesh));
        nb::detail::keep_alive(child.ptr(), parent.ptr());
        result.append(std::move(child));
    }
    return result;
}

}  // namespace

// NOLINTBEGIN(bugprone-unused-raii)
// NOLINTBEGIN(misc-redundant-expression)
void py_module_types(nb::module_& mod) {
    using namespace tt::tt_metal::distributed::multihost;

    // Bind strong types for Rank and Size
    nb::class_<Rank>(mod, "Rank", "Rank of a process in the distributed context")
        .def(nb::init<int>())
        .def("__int__", [](const Rank& r) { return *r; })
        .def("__repr__", [](const Rank& r) { return nb::str("Rank({})").format(*r); })
        .def("__str__", [](const Rank& r) { return nb::str("{}").format(*r); })
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def(nb::self < nb::self)
        .def(nb::self <= nb::self)
        .def(nb::self > nb::self)
        .def(nb::self >= nb::self);

    nb::class_<Size>(mod, "Size", "Size (number of processes) in the distributed context")
        .def(nb::init<int>())
        .def("__int__", [](const Size& s) { return *s; })
        .def("__repr__", [](const Size& s) { return nb::str("Size({})").format(*s); })
        .def("__str__", [](const Size& s) { return nb::str("{}").format(*s); })
        .def(nb::self == nb::self)
        .def(nb::self != nb::self)
        .def(nb::self < nb::self)
        .def(nb::self <= nb::self)
        .def(nb::self > nb::self)
        .def(nb::self >= nb::self);

    nb::class_<SubcontextId>(mod, "SubcontextId", "Sub-context id in a split MPI job")
        .def(nb::init<int>())
        .def("__int__", [](const SubcontextId& s) { return *s; })
        .def("__repr__", [](const SubcontextId& s) { return nb::str("SubcontextId({})").format(*s); })
        .def("__str__", [](const SubcontextId& s) { return nb::str("{}").format(*s); })
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    nb::class_<MeshToTensor>(mod, "CppMeshToTensor");
    nb::class_<TensorToMesh>(mod, "CppTensorToMesh");

    nb::class_<MeshMapperConfig>(mod, "MeshMapperConfig");
    nb::class_<MeshComposerConfig>(mod, "MeshComposerConfig");
    nb::class_<MeshMapperConfig::Replicate>(mod, "PlacementReplicate");
    nb::class_<MeshMapperConfig::Shard>(mod, "PlacementShard");

    nb::class_<MeshDevice>(mod, "MeshDevice", nb::dynamic_attr());
    // Weakly referenceable so tests can observe when a MetalEnv is released.
    nb::class_<MetalEnv>(
        mod, "MetalEnv", nb::is_weak_referenceable(), "Runtime environment for one homogeneous cluster of devices.");
    nb::class_<MetalDeviceProperties>(
        mod, "MetalDeviceProperties", "Hardware properties of the devices in a MetalEnv.");
    nb::class_<MeshDeviceView>(mod, "MeshDeviceView");
    nb::class_<MeshShape>(mod, "MeshShape", "Shape of a mesh device.");
    nb::class_<MeshCoordinate>(mod, "MeshCoordinate", "Coordinate within a mesh device.");
    nb::class_<MeshCoordinateRange>(mod, "MeshCoordinateRange", "Range of coordinates within a mesh device.");
    nb::class_<MeshCoordinateRangeSet>(mod, "MeshCoordinateRangeSet", "Set of coordinate ranges within a mesh device.");
    nb::class_<SystemMeshDescriptor>(mod, "SystemMeshDescriptor");
    nb::class_<DistributedHostBuffer>(mod, "DistributedHostBuffer");
    nb::class_<tt::tt_metal::TensorTopology>(mod, "TensorTopology");
}
// NOLINTEND(misc-redundant-expression)
// NOLINTEND(bugprone-unused-raii)

void py_module(nb::module_& mod) {
    static_cast<nb::class_<MeshShape>>(mod.attr("MeshShape"))
        .def(
            nb::init<uint32_t, uint32_t>(),  // uint32, not size_t!
            "Constructor with the specified 2D shape. The value s0 is assumed to be the outer dimension.",
            nb::arg("s0"),
            nb::arg("s1"))
        .def(
            nb::init<uint32_t, uint32_t, uint32_t>(),
            "Constructor with the specified 3D shape. The values s0...s2 are assumed to be supplied in row-major order "
            "(from outer dim to inner dim).",
            nb::arg("s0"),
            nb::arg("s1"),
            nb::arg("s2"))
        .def(
            nb::init<const std::vector<uint32_t>&>(),
            "Constructor with the specified ND shape. The values s0...sn are assumed to be supplied in row-major order "
            "(from outer dim to inner dim).",
            nb::arg("shape"))
        .def(
            "__repr__",
            [](const MeshShape& ms) {
                std::ostringstream str;
                str << ms;
                return str.str();
            })
        .def(
            "__iter__",
            [](const MeshShape& ms) {
                return nb::make_iterator<nb::rv_policy::reference_internal>(
                    nb::type<MeshShape>(), "iterator", ms.view().begin(), ms.view().end());
            },
            nb::keep_alive<0, 1>())
        .def(
            "__getitem__", [](const MeshShape& ms, int index) { return ms[index]; }, nb::arg("index"))
        .def("dims", &MeshShape::dims)
        .def("mesh_size", &MeshShape::mesh_size)
        .def("__eq__", [](const MeshShape& lhs, const MeshShape& rhs) { return lhs == rhs; })
        .def("__ne__", [](const MeshShape& lhs, const MeshShape& rhs) { return lhs != rhs; });

    static_cast<nb::class_<MeshCoordinate>>(mod.attr("MeshCoordinate"))
        .def(
            nb::init<uint32_t, uint32_t>(),
            "Constructor with the specified 2D coordinate. The value c0 is assumed to be the outer dimension.",
            nb::arg("c0"),
            nb::arg("c1"))
        .def(
            nb::init<uint32_t, uint32_t, uint32_t>(),
            "Constructor with the specified 3D coordinate. The values c0...c2 are assumed to be supplied in row-major "
            "order (from outer dim to inner dim).",
            nb::arg("c0"),
            nb::arg("c1"),
            nb::arg("c2"))
        .def(
            nb::init<const std::vector<uint32_t>&>(),
            "Constructor with the specified ND coordinate. The values c0...cn are assumed to be supplied in row-major "
            "order (from outer dim to inner dim).",
            nb::arg("coords"))
        .def(
            "__repr__",
            [](const MeshCoordinate& mc) {
                std::ostringstream str;
                str << mc;
                return str.str();
            })
        .def(
            "__iter__",
            [](const MeshCoordinate& mc) {
                return nb::make_iterator<nb::rv_policy::reference_internal>(
                    nb::type<MeshCoordinate>(), "iterator", mc.coords().begin(), mc.coords().end());
            },
            nb::keep_alive<0, 1>())
        .def(
            "__getitem__", [](const MeshCoordinate& mc, int index) { return mc[index]; }, nb::arg("index"))
        .def("dims", &MeshCoordinate::dims)
        .def("__hash__", [](const MeshCoordinate& mc) { return std::hash<MeshCoordinate>{}(mc); })
        .def("__eq__", [](const MeshCoordinate& a, const MeshCoordinate& b) { return a == b; });

    static_cast<nb::class_<MeshCoordinateRange>>(mod.attr("MeshCoordinateRange"))
        .def(
            nb::init<const MeshCoordinate&, const MeshCoordinate&>(),
            "Constructor with specified start and end coordinates.",
            nb::arg("start"),
            nb::arg("end"))
        .def(nb::init<const MeshShape&>(), "Constructor that spans the entire mesh.", nb::arg("shape"))
        .def(
            "__repr__",
            [](const MeshCoordinateRange& mcr) {
                std::ostringstream str;
                str << mcr;
                return str.str();
            })
        .def(
            "__iter__",
            [](const MeshCoordinateRange& mcr) {
                return nb::make_iterator<nb::rv_policy::reference_internal>(
                    nb::type<MeshCoordinateRange>(), "iterator", mcr.begin(), mcr.end());
            },
            nb::keep_alive<0, 1>())
        .def("__hash__", [](const MeshCoordinateRange& r) { return std::hash<MeshCoordinateRange>{}(r); })
        .def(
            "__eq__",
            [](const MeshCoordinateRange& a, const MeshCoordinateRange& b) { return a == b; },
            nb::is_operator());

    auto mesh_coordinate_range_set =
        static_cast<nb::class_<MeshCoordinateRangeSet>>(mod.attr("MeshCoordinateRangeSet"));
    mesh_coordinate_range_set.def(nb::init<>(), "Default constructor for an empty MeshCoordinateRangeSet.")
        .def(nb::init<const MeshCoordinateRange&>(), "Constructor with specified range.", nb::arg("range"))
        .def("merge", &MeshCoordinateRangeSet::merge, nb::arg("range"))
        .def(
            "__repr__",
            [](const MeshCoordinateRangeSet& mcrs) {
                std::ostringstream str;
                str << mcrs;
                return str.str();
            })
        .def(
            "__eq__",
            [](const MeshCoordinateRangeSet& a, const MeshCoordinateRangeSet& b) { return a == b; },
            nb::is_operator());
    // merge() mutates the set in place, so like Python's own set it compares by value but is unhashable;
    // nanobind would otherwise keep object.__hash__ and equal sets would hash differently.
    mesh_coordinate_range_set.attr("__hash__") = nb::none();

    static_cast<nb::class_<SystemMeshDescriptor>>(mod.attr("SystemMeshDescriptor"))
        .def(
            "__init__",
            [](SystemMeshDescriptor* self) {
                ttnn::warn_deprecated(
                    "ttnn._ttnn.multi_device.SystemMeshDescriptor without env",
                    "ttnn._ttnn.multi_device.SystemMeshDescriptor(env) with a ttnn.MetalEnv");
                new (self) SystemMeshDescriptor();
            },
            R"doc(
            Describe the system mesh of the process-default context.

            .. deprecated:: 0.86
               Pass a ``ttnn.MetalEnv`` as ``env`` instead.
            )doc")
        .def(
            nb::init<MetalEnv&>(),
            nb::arg("env"),
            R"doc(
            Describe the system mesh of env.

            Building it fixes the fabric configuration of env, so call env.configure_fabric first.
            )doc")
        .def("shape", &SystemMeshDescriptor::shape)
        .def("local_shape", &SystemMeshDescriptor::local_shape)
        .def("get_device_id", &SystemMeshDescriptor::get_device_id)
        .def("is_local", &SystemMeshDescriptor::is_local)
        .def("all_local", &SystemMeshDescriptor::all_local);

    auto nb_mesh_device = static_cast<nb::class_<MeshDevice>>(mod.attr("MeshDevice"));
    nb_mesh_device.def("get_num_devices", &MeshDevice::num_devices)
        .def("id", &MeshDevice::id)
        .def("get_device_ids", &MeshDevice::get_device_ids)
        .def(
            "get_device_id",
            [](MeshDevice& self, const MeshCoordinate& coord) {
                auto* device = tt::tt_metal::internal::get_device(self, coord);
                TT_FATAL(device, "Device ID requested for MeshCoord {} not found.", coord);
                return device->id();
            })
        .def("get_fabric_node_id", &MeshDevice::get_fabric_node_id, nb::arg("coord"))
        .def(
            "create_submesh",
            &MeshDevice::create_submesh,
            nb::arg("submesh_shape"),
            nb::arg("offset") = nb::none(),
            nb::keep_alive<0, 1>())  // Keep parent MeshDevice (and its MetalEnv) alive as long as SubmeshDevice is
                                     // alive
        .def(
            "create_submeshes",
            [](const nb::object& self_obj, const MeshShape& submesh_shape) {
                return wrap_submeshes(self_obj, nb::cast<MeshDevice&>(self_obj).create_submeshes(submesh_shape));
            },
            nb::arg("submesh_shape"))
        .def(
            "get_submeshes",
            [](const nb::object& self_obj) {
                return wrap_submeshes(self_obj, nb::cast<MeshDevice&>(self_obj).get_submeshes());
            },
            R"doc(
              Get the submeshes created on this MeshDevice.

                Returns:
                    List[MeshDevice]: The submeshes created on this MeshDevice.
        )doc")
        .def(
            "quiesce_devices",
            &MeshDevice::quiesce_devices,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
              Drain all command queues of this MeshDevice and its submeshes and reset their
              in-use state. Call before closing a mesh that has carved submeshes so the shared
              command queue is idle, otherwise close throws "cq is in use by child submesh".
        )doc")
        .def(
            "lowest_occupied_compute_l1_address",
            [](const MeshDevice& self) { return self.lowest_occupied_compute_l1_address(); },
            R"doc(
           Lowest L1 address occupied by an L1 buffer, as reported by the mesh's global allocator and the
           active sub-devices' allocators, or None when they report no L1 buffer. This is the address the
           runtime checks a program's circular buffers against (they must end below it). It does not cover
           the L1_SMALL region, which sits above all L1 buffers, nor per-core (HYBRID mode) allocations held
           by each device's own allocator. It is a snapshot of current allocations.
       )doc")
        .def(
            "compute_with_storage_grid_size",
            &MeshDevice::compute_with_storage_grid_size,
            R"doc(
           Get the compute grid size (x, y) of the first device in the device mesh denoting region that can be targeted by ops.


           Returns:
               CoreCoord: The compute grid size of the first device in the device mesh.
       )doc")
        .def_prop_ro(
            "core_grid",
            [](const MeshDevice& device) {
                const auto& sz = device.compute_with_storage_grid_size();
                return ttnn::CoreGrid(sz.x, sz.y);
            })
        .def(
            "dram_grid_size",
            &MeshDevice::dram_grid_size,
            R"doc(
           Get the dram grid size (x, y) of the first device in the device mesh.


           Returns:
               CoreCoord: The dram grid size of the first device in the device mesh.
       )doc")
        .def(
            "arch",
            &MeshDevice::arch,
            R"doc(
           Get the arch of the first device in the device mesh.


           Returns:
               Arch: The arch of the first device in the device mesh.
       )doc")
        .def(
            "enable_program_cache",
            &MeshDevice::enable_program_cache,
            R"doc(
               Enable program cache across all devices in the mesh.
           )doc")
        .def(
            "clear_program_cache",
            &MeshDevice::clear_program_cache,
            R"doc(
               Clear program cache across all devices in the mesh.
           )doc")
        .def(
            "disable_and_clear_program_cache",
            &MeshDevice::disable_and_clear_program_cache,
            R"doc(
               Disable program cache across all devices in the mesh.
           )doc")
        .def(
            "set_program_cache_misses_allowed",
            &MeshDevice::set_program_cache_misses_allowed,
            R"doc(
               Set whether program cache misses are allowed across all devices in the mesh.
           )doc")
        .def_prop_ro(
            "shape",
            &MeshDevice::shape,
            R"doc(
           Get the shape of the device mesh.


           Returns:
               Tuple[int, int]: The shape of the device mesh as (num_rows, num_cols).
       )doc")
        .def(
            "reshape",
            &MeshDevice::reshape,
            nb::arg("new_shape"),
            R"doc(
               Reshapes the logical mesh and re-maps the physical devices to the new logical coordinates.


               Reshaping Rules:
               1. The old_shape volume must equal the new_shape volume (i.e. number of devices must remain constant)
               2. Line-to-Line Reshaping (when either dimension is 1):
                  - Always possible between 1xN and Nx1 shapes (e.g.: 1x8 <-> 8x1)
               3. Grid-to-Grid Reshaping:
                  - Only possible if the devices can form a connected physical mesh in the new shape
                  - Must maintain physical connectivity between adjacent devices
               4. Line-to-Grid Reshaping:
                  - Only possible if the physical devices can form a connected physical mesh in the new shape
                  - Example: 1x8 -> 2x4 is possible only if physical mesh permits a 2x4 configuration


               Args:
                   new_shape (MeshShape): The new shape of the mesh.


               Raises:
                   RuntimeError: If the reshaping constraints are not met:
                   1. The old_shape volume must equal the new_shape volume (i.e. number of devices must remain constant)
                   2. For Grid-to-Grid or Line-to-Grid reshaping: physical connectivity must be possible with current devices
           )doc")
        .def("get_view", &MeshDevice::get_view, nb::rv_policy::reference_internal)
        .def(
            "get_system_mesh_id",
            &MeshDevice::get_system_mesh_id,
            R"doc(
               Get the system mesh ID assigned by the control plane.

               This ID uniquely identifies the mesh in the system and is used for
               inter-mesh communication and fabric routing.

               Returns:
                   int: The system mesh ID as an unsigned integer.
           )doc")
        .def("__repr__", &MeshDevice::to_string)
        .def(
            "create_sub_device_manager",
            [](MeshDevice& self, const std::vector<SubDevice>& sub_devices, DeviceAddr local_l1_size) {
                return self.create_sub_device_manager(sub_devices, local_l1_size);
            },
            nb::arg("sub_devices"),
            nb::arg("local_l1_size"),
            R"doc(
               Creates a sub-device manager for the given mesh device.


               Args:
                   sub_devices (List[ttnn.SubDevice]): The sub-devices to include in the sub-device manager.
                   This configuration will be used for each device in the MeshDevice.
                   local_l1_size (int): The size of the local allocators of each sub-device. The global allocator will be shrunk by this amount.


               Returns:
                   SubDeviceManagerId: The ID of the created sub-device manager.
           )doc")
        .def(
            "load_sub_device_manager",
            &MeshDevice::load_sub_device_manager,
            nb::arg("sub_device_manager_id"),
            R"doc(
               Loads the sub-device manager with the given ID.


               Args:
                   sub_device_manager_id (SubDeviceManagerId): The ID of the sub-device manager to load.
           )doc")
        .def(
            "clear_loaded_sub_device_manager",
            &MeshDevice::clear_loaded_sub_device_manager,
            R"doc(
               Clears the loaded sub-device manager for the given mesh device.
           )doc")
        .def(
            "remove_sub_device_manager",
            &MeshDevice::remove_sub_device_manager,
            nb::arg("sub_device_manager_id"),
            R"doc(
               Removes the sub-device manager with the given ID.


               Args:
                   sub_device_manager_id (SubDeviceManagerId): The ID of the sub-device manager to remove.
           )doc")
        .def(
            "set_sub_device_stall_group",
            [](MeshDevice& self, const std::vector<SubDeviceId>& sub_device_ids) {
                self.set_sub_device_stall_group(sub_device_ids);
            },
            nb::arg("sub_device_ids"),
            R"doc(
               Set the SubDevice IDs that will be stalled on by default for Fast Dispatch commands such as reading, writing, synchronizing.
               Stalling here refers to the Fast Dispatch cores waiting for programs to complete execution on the specified SubDevices before proceeding with the specified instruction.
               The default SubDevice IDs to stall on are set to all SubDevice IDs, and whenever a new SubDevice Manager is loaded.


               Args:
                   sub_device_ids (List[SubDeviceId]): The IDs of the SubDevices to stall on.
           )doc")
        .def(
            "reset_sub_device_stall_group",
            &MeshDevice::reset_sub_device_stall_group,
            R"doc(
               Resets the sub_device_ids that will be stalled on by default for Fast Dispatch commands such as reading, writing, synchronizing
               back to all SubDevice IDs.
           )doc")
        .def(
            "num_program_cache_entries",
            &MeshDevice::num_program_cache_entries,
            "Number of entries in the program cache for this device")
        .def(
            "sfpu_eps",
            [](MeshDevice* device) { return tt::tt_metal::experimental::get_device_properties(*device).sfpu_eps(); },
            R"doc(Returns machine epsilon value for current architecture.)doc")
        .def(
            "sfpu_nan",
            [](MeshDevice* device) { return tt::tt_metal::experimental::get_device_properties(*device).sfpu_nan(); },
            R"doc(Returns NaN value for current architecture.)doc")
        .def(
            "sfpu_inf",
            [](MeshDevice* device) { return tt::tt_metal::experimental::get_device_properties(*device).sfpu_inf(); },
            R"doc(Returns Infinity value for current architecture.)doc")
        .def(
            "worker_core_from_logical_core",
            &MeshDevice::worker_core_from_logical_core,
            nb::arg("logical_core"),
            R"doc(
                Convert a logical coordinate to a virtual coordinate for a worker core.

                Args:
                    logical_core (CoreCoord): The logical coordinate to convert.

                Returns:
                    CoreCoord: The virtual coordinate of the worker core.

                Example:
                    >>> device = ttnn.open_device(device_id=0)
                    >>> logical_core = ttnn.CoreCoord(0, 0)
                    >>> worker_core = device.worker_core_from_logical_core(logical_core)
                    >>> print(f"Worker core: x={worker_core.x}, y={worker_core.y}")
            )doc")
        .def(
            "dram_core_from_logical_core",
            [](MeshDevice* device, const CoreCoord& logical_core) {
                return device->virtual_core_from_logical_core(logical_core, tt::CoreType::DRAM);
            },
            nb::arg("logical_core"),
            R"doc(
                Convert a logical DRAM coordinate to a virtual (NoC) coordinate.

                The DRAM counterpart of worker_core_from_logical_core, for building NoC
                addresses on the host -- e.g. the runtime binary-reload stage table, whose
                entries name a source by NoC coordinates and an address.

                Args:
                    logical_core (CoreCoord): Logical DRAM coordinate, x = bank index.

                Returns:
                    CoreCoord: The virtual coordinate of that DRAM bank.
            )doc")
        .def(
            "logical_core_from_worker_core",
            &MeshDevice::logical_core_from_worker_core,
            nb::arg("virtual_core"),
            R"doc(
                Convert a virtual/translated worker coordinate to a logical coordinate.

                The inverse of worker_core_from_logical_core.

                Args:
                    virtual_core (CoreCoord): The virtual/translated coordinate to convert.

                Returns:
                    CoreCoord: The logical coordinate of the worker core.

                Example:
                    >>> device = ttnn.open_device(device_id=0)
                    >>> virtual_core = ttnn.CoreCoord(1, 1)
                    >>> logical_core = device.logical_core_from_worker_core(virtual_core)
                    >>> print(f"Logical core: x={logical_core.x}, y={logical_core.y}")
            )doc");

    // Per-device optimal DRAM-bank-to-logical-worker assignment. Bound as an overload of the same
    // Python name; dispatched by argument count (coord present -> this overload).
    nb_mesh_device.def(
        "get_optimal_dram_bank_to_logical_worker_assignment",
        [](MeshDevice& self, NOC noc, const MeshCoordinate& coord) {
            return self.get_optimal_dram_bank_to_logical_worker_assignment(noc, coord);
        },
        nb::arg("noc"),
        nb::arg("coord"),
        R"doc(
                Returns the optimal DRAM bank to logical worker assignment for the device at ``coord``.

                The assignment is a device-local physical property (it depends on that device's
                harvesting and DRAM configuration), so it may differ per device on a heterogeneous
                mesh. If ``coord`` maps to a remote device, this falls back to an arbitrary local
                device's assignment (best-effort, exact only on homogeneous meshes); it raises only
                when the mesh has no local device to fall back to.

                Args:
                    noc (NOC): The NOC to use for optimal assignment (ttnn.NOC.NOC_0 or ttnn.NOC.NOC_1).
                    coord (MeshCoordinate): The mesh coordinate of the device to query.

                Returns:
                    Dict[int, CoreCoord]: Map from DRAM bank id to the logical worker coordinate
                    optimally mapped to that bank.

                Example:
                    >>> mesh_device = ttnn.open_mesh_device(...)
                    >>> coord = ttnn.MeshCoordinate(0, 0)
                    >>> assignment = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(
                    ...     ttnn.NOC.NOC_0, coord)
                    >>> for bank_id, core in assignment.items():
                    ...     print(f"DRAM bank {bank_id} -> worker core ({core.x}, {core.y})")
            )doc");

    // Deprecated overload: returns only the mesh's reference (front) device assignment, which is
    // incorrect on heterogeneously-harvested meshes. Kept for backwards compatibility; prefer the
    // (noc, coord) overload above. The lambda calls a [[deprecated]] method, so suppress the warning.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    nb_mesh_device.def(
        "get_optimal_dram_bank_to_logical_worker_assignment",
        [](MeshDevice& self, NOC noc) { return self.get_optimal_dram_bank_to_logical_worker_assignment(noc); },
        nb::arg("noc"),
        R"doc(
                Deprecated: prefer ``get_optimal_dram_bank_to_logical_worker_assignment(noc, coord)``.

                Returns the optimal DRAM bank to logical worker assignment for the mesh's reference
                (front) device only. On a mesh with heterogeneous harvesting the optimal placement
                differs per device, so this returns the correct cores only for the reference device.

                The mapping is optimized for minimizing NOC hops when reading/writing to DRAM.

                Args:
                    noc (NOC): The NOC to use for optimal assignment (ttnn.NOC.NOC_0 or ttnn.NOC.NOC_1).

                Returns:
                    List[CoreCoord]: List of logical worker coordinates optimally mapped to DRAM banks.

                Example:
                    >>> device = ttnn.open_device(device_id=0)
                    >>> # Get optimal worker cores for DRAM reads (NOC_0 is typically preferred)
                    >>> worker_cores = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
                    >>> print(f"Number of optimal worker cores: {len(worker_cores)}")
                    >>> for i, core in enumerate(worker_cores):
                    ...     print(f"DRAM bank {i} -> worker core ({core.x}, {core.y})")
            )doc");
#pragma GCC diagnostic pop
    auto py_mesh_device_view = static_cast<nb::class_<MeshDeviceView>>(mod.attr("MeshDeviceView"));
    py_mesh_device_view.def("shape", &MeshDeviceView::shape, nb::rv_policy::reference_internal)
        .def("num_devices", &MeshDeviceView::num_devices)
        .def("is_local", &MeshDeviceView::is_local, nb::arg("coord"))
        .def(
            "get_local_mesh_coord_range",
            &MeshDeviceView::get_local_mesh_coord_range,
            R"doc(
            Returns the bounding box of the coordinates of the devices that this process owns.

            The range is the smallest box that holds every local coordinate. If the local
            devices do not form a box, the range also holds coordinates of remote devices.

            Raises:
                RuntimeError: If no device in the view is local.
            )doc");

    auto py_tensor_to_mesh = static_cast<nb::class_<TensorToMesh>>(mod.attr("CppTensorToMesh"));
    py_tensor_to_mesh.def(
        "config",
        &TensorToMesh::config,
        nb::rv_policy::reference_internal,
        R"doc(
            Returns the MeshMapperConfig used to construct this mapper.

            Use ``mapper.config().placements`` to introspect how the mapper
            distributes a tensor across each mesh axis (e.g. to decide a
            non-conflicting shard dim when layering FSDP on top of TP).
        )doc");

    auto py_mesh_to_tensor = static_cast<nb::class_<MeshToTensor>>(mod.attr("CppMeshToTensor"));

    // Process-default context. Kept as its own function, unchanged, so the default-context path is a separate API
    // that can be deprecated later without touching the MetalEnv path below.
    mod.def(
        "open_mesh_device",
        nb::overload_cast<
            size_t,
            size_t,
            size_t,
            const tt::tt_metal::DispatchCoreConfig&,
            const std::optional<MeshShape>&,
            const std::optional<MeshCoordinate>&,
            const std::vector<int>&,
            size_t>(&open_mesh_device),
        nb::kw_only(),
        nb::arg("l1_small_size"),
        nb::arg("trace_region_size"),
        nb::arg("num_command_queues"),
        nb::arg("dispatch_core_config"),
        nb::arg("mesh_shape") = nb::none(),
        nb::arg("offset") = nb::none(),
        nb::arg("physical_device_ids") = nb::cast(std::vector<int>{}),
        nb::arg("worker_l1_size") = DEFAULT_WORKER_L1_SIZE);

    // Overload that opens the mesh in the given MetalEnv. env is the first parameter so nb::keep_alive<0, 1> ties the
    // returned mesh to the MetalEnv it was opened from. The env-less overload above is kept as its own function.
    mod.def(
        "open_mesh_device",
        [](MetalEnv& env,
           size_t l1_small_size,
           size_t trace_region_size,
           size_t num_command_queues,
           std::optional<tt::tt_metal::DispatchCoreType> dispatch_core_type,
           std::optional<tt::tt_metal::DispatchCoreAxis> dispatch_core_axis,
           const std::optional<MeshShape>& mesh_shape,
           const std::optional<MeshCoordinate>& offset,
           const std::vector<int>& physical_device_ids,
           size_t worker_l1_size) -> std::shared_ptr<MeshDevice> {
            if (num_command_queues > std::numeric_limits<uint8_t>::max()) {
                throw std::invalid_argument(
                    "num_command_queues must be at most " + std::to_string(std::numeric_limits<uint8_t>::max()));
            }
            // TEMPORARY (PR #69935, tt-metal#63377; tracked in .github/deprecations.json as
            // open-mesh-device-options-dispatch-core-config):
            // Leaving both optionals unset on OpenMeshDeviceOptions still hits the legacy WORKER fallback during the
            // four-week deprecation window after PR #69935 merges, so resolve board defaults here and pass explicit
            // type/axis. Delete this call and pass dispatch_core_type / dispatch_core_axis directly once
            // dispatch_core_config is removed.
            const auto resolved_dispatch =
                tt::tt_metal::internal::resolve_board_dispatch_core_config(env, dispatch_core_type, dispatch_core_axis);
            return MeshDevice::open_mesh_device(
                env,
                tt::tt_metal::distributed::MeshDeviceConfig(mesh_shape, offset, physical_device_ids),
                tt::tt_metal::distributed::OpenMeshDeviceOptions{
                    .l1_small_size = l1_small_size,
                    .trace_region_size = trace_region_size,
                    .num_command_queues = static_cast<uint8_t>(num_command_queues),
                    .worker_l1_size = worker_l1_size,
                    .dispatch_core_type = resolved_dispatch.get_dispatch_core_type(),
                    .dispatch_core_axis = resolved_dispatch.get_dispatch_core_axis(),
                });
        },
        nb::kw_only(),
        nb::arg("env"),
        nb::arg("l1_small_size"),
        nb::arg("trace_region_size"),
        nb::arg("num_command_queues"),
        nb::arg("dispatch_core_type") = nb::none(),
        nb::arg("dispatch_core_axis") = nb::none(),
        nb::arg("mesh_shape") = nb::none(),
        nb::arg("offset") = nb::none(),
        nb::arg("physical_device_ids") = nb::cast(std::vector<int>{}),
        nb::arg("worker_l1_size") = DEFAULT_WORKER_L1_SIZE,
        nb::keep_alive<0, 1>());

    auto py_metal_env = static_cast<nb::class_<MetalEnv>>(mod.attr("MetalEnv"));
    py_metal_env
        .def(
            "__init__",
            [](MetalEnv* self, std::optional<std::string> mock_cluster_desc_path) {
                // MetalEnv is neither copyable nor movable, so construct it in place.
                new (self) MetalEnv(MetalEnvDescriptor{.mock_cluster_desc_path = std::move(mock_cluster_desc_path)});
            },
            nb::arg("mock_cluster_desc_path") = nb::none(),
            R"doc(
            Create a MetalEnv for the physical cluster, or for a mock cluster.

            Only one physical MetalEnv may exist in a process at a time, and the process-default context (created by
            API calls made without a MetalEnv) counts as one. Creating a second raises RuntimeError. A physical
            MetalEnv held by another process still makes this one wait for UMD's device lock. Any number of mock
            MetalEnvs may exist.

            Args:
                mock_cluster_desc_path (str, optional): A cluster descriptor path, or a bare filename such as
                    ``"wormhole_N150.yaml"`` that is searched for in the known cluster descriptor directories.
                    ``None`` selects the physical cluster. An empty string is not a mock cluster.

            Raises:
                RuntimeError: If the cluster cannot be initialized.
            )doc")
        .def_prop_ro(
            "is_mock_device",
            [](const MetalEnv& env) { return env.get_descriptor().is_mock_device(); },
            "True if this MetalEnv is backed by a mock cluster.")
        .def(
            "get_num_pcie_devices",
            &MetalEnv::get_num_pcie_devices,
            "Return the total number of PCIe devices in this environment.")
        .def(
            "get_num_available_devices",
            &MetalEnv::get_num_available_devices,
            "Return the number of available devices in this environment.")
        .def(
            "get_cluster_type",
            &MetalEnv::get_cluster_type,
            "Return the type of the cluster in this environment, as a ttnn.cluster.ClusterType.")
        .def(
            "serialize_cluster_descriptor",
            &MetalEnv::serialize_cluster_descriptor,
            "Serialize the cluster descriptor for this environment to a newly written temporary file and return its "
            "path. The caller owns the returned file and is responsible for removing it when no longer needed.")
        .def(
            "get_device_properties",
            &MetalEnv::get_device_properties,
            nb::keep_alive<0, 1>(),
            R"doc(
            Return the hardware properties of the devices in this environment.

            The returned object keeps this MetalEnv alive.
            )doc")
        .def(
            "configure_fabric",
            [](MetalEnv& env,
               tt::tt_fabric::FabricConfig config,
               tt::tt_fabric::FabricReliabilityMode reliability_mode,
               std::optional<uint8_t> num_planes,
               tt::tt_fabric::FabricTensixConfig fabric_tensix_config,
               tt::tt_fabric::FabricUDMMode fabric_udm_mode,
               tt::tt_fabric::FabricManagerMode fabric_manager_mode,
               const tt::tt_fabric::FabricRouterConfig& router_config) {
                // The mesh binding comes from TT_MESH_ID / TT_MESH_HOST_RANK when the env is created; keep it.
                const auto& current = env.get_fabric_settings();
                env.configure_fabric(tt::tt_metal::FabricSettings{
                    .fabric_config = config,
                    .reliability_mode = reliability_mode,
                    .num_routing_planes = num_planes,
                    .fabric_tensix_config = fabric_tensix_config,
                    .fabric_udm_mode = fabric_udm_mode,
                    .fabric_manager = fabric_manager_mode,
                    .router_config = router_config,
                    .mesh_id = current.mesh_id,
                    .host_rank = current.host_rank,
                });
            },
            nb::arg("config"),
            nb::arg("reliability_mode") =
                nb::cast(tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE),
            nb::arg("num_planes") = nb::none(),
            nb::arg("fabric_tensix_config") = nb::cast(tt::tt_fabric::FabricTensixConfig::DISABLED),
            nb::arg("fabric_udm_mode") = nb::cast(tt::tt_fabric::FabricUDMMode::DISABLED),
            nb::arg("fabric_manager_mode") = nb::cast(tt::tt_fabric::FabricManagerMode::DEFAULT),
            nb::arg("router_config") = nb::cast(tt::tt_fabric::FabricRouterConfig{}),
            R"doc(
            Configure fabric for this environment. The arguments match ttnn.set_fabric_config, which configures the
            process-default context instead.

            Call it before the first open_mesh_device(env=...) on this env: opening a mesh fixes the fabric
            configuration, and a later call raises. Every mesh opened in the env gets this fabric, including one
            opened after an earlier mesh was closed.
            )doc")
        .def_prop_ro(
            "fabric_config",
            [](const MetalEnv& env) { return env.get_fabric_settings().fabric_config; },
            "Fabric configuration of this environment.");

    static_cast<nb::class_<MetalDeviceProperties>>(mod.attr("MetalDeviceProperties"))
        .def_prop_ro("arch_name", &MetalDeviceProperties::arch_name, "Human-readable name of the architecture.")
        .def_prop_ro(
            "node_local_mem_size",
            &MetalDeviceProperties::node_local_mem_size,
            "Size in bytes of each Tensix core's node local memory.")
        .def_prop_ro(
            "max_worker_node_local_mem_unreserved_size",
            &MetalDeviceProperties::max_worker_node_local_mem_unreserved_size,
            "Maximum usable worker node local memory in bytes when the ring-buffer size is 0.")
        .def_prop_ro(
            "node_local_mem_alignment",
            &MetalDeviceProperties::node_local_mem_alignment,
            "Required address alignment in bytes for node local memory allocations.")
        .def_prop_ro(
            "dram_alignment",
            &MetalDeviceProperties::dram_alignment,
            "Required address alignment in bytes for DRAM allocations.")
        .def_prop_ro(
            "num_dataflow_buffers",
            &MetalDeviceProperties::num_dataflow_buffers,
            "Maximum number of dataflow buffers per core.");
    // Release GIL: close can block a long time; other threads need it to run Python (e.g. real-time profiler
    // callbacks).
    mod.def("close_mesh_device", &close_mesh_device, nb::arg("mesh_device"), nb::call_guard<nb::gil_scoped_release>());

    auto py_placement_shard = static_cast<nb::class_<MeshMapperConfig::Shard>>(mod.attr("PlacementShard"));
    py_placement_shard.def(nb::init<int>())
        .def(
            "__repr__",
            [](const MeshMapperConfig::Shard& shard) {
                std::ostringstream str;
                str << shard;
                return str.str();
            })
        .def_ro("dim", &MeshMapperConfig::Shard::dim);

    auto py_placement_replicate = static_cast<nb::class_<MeshMapperConfig::Replicate>>(mod.attr("PlacementReplicate"));
    py_placement_replicate
        .def("__init__", [](MeshMapperConfig::Replicate* t) { new (t) MeshMapperConfig::Replicate{}; })
        .def(
            "__repr__",
            [](const MeshMapperConfig::Replicate& replicate) {
                std::ostringstream str;
                str << replicate;
                return str.str();
            })
        .def(
            "__eq__",
            [](const MeshMapperConfig::Replicate& /*lhs*/, const MeshMapperConfig::Replicate& /*rhs*/) { return true; })
        .def("__ne__", [](const MeshMapperConfig::Replicate& /*lhs*/, const MeshMapperConfig::Replicate& /*rhs*/) {
            return false;
        });
    auto py_mesh_mapper_config = static_cast<nb::class_<MeshMapperConfig>>(mod.attr("MeshMapperConfig"));

    py_mesh_mapper_config.def(
        "__init__",
        [](MeshMapperConfig* t,
           ttsl::SmallVector<MeshMapperConfig::Placement> placements,
           const std::optional<MeshShape>& mesh_shape_override,
           const MeshCoordinate& mesh_offset_override) {
            new (t) MeshMapperConfig{
                .placements = std::move(placements),
                .mesh_shape_override = mesh_shape_override,
                .mesh_offset_override = mesh_offset_override};
        },
        nb::arg("placements"),
        nb::arg("mesh_shape_override") = nb::none(),
        nb::arg("mesh_offset_override") = MeshCoordinate::zero_coordinate(0),
        R"doc(
           Creates a MeshMapperConfig object with the given placements and mesh shape override.

           Args:
               placements (List[Placement]): A set of placements to use for the mapper.
               mesh_shape_override (MeshShape): If provided, overrides distribution shape of the mesh device.
               Used for distributing a tensor over ND shape that doesn't match the shape of the mesh device:
               when the shape fits within a mesh device, the tensor shards are distributed within the submesh
               region. Otherwise, the tensor shards are distributed across mesh in row-major order.
               mesh_offset_override (MeshCoordinate): Anchors the submesh distribution at this coordinate within
               the mesh device. Defaults to the origin of the mesh it is applied to. Only supported when the
               distribution fits within the mesh device per-dimension (SUBMESH mode).
           )doc");

    using mmc_dim_t = decltype(MeshMapperConfig::Shard::dim);
    py_mesh_mapper_config
        .def(
            "__init__",
            [](MeshMapperConfig* t,
               std::optional<mmc_dim_t> row_dim,
               std::optional<mmc_dim_t> col_dim,
               const std::optional<MeshShape>& mesh_shape_override,
               const MeshCoordinate& mesh_offset_override) {
                new (t) MeshMapperConfig;
                t->placements.push_back(
                    row_dim ? MeshMapperConfig::Placement{MeshMapperConfig::Shard{*row_dim}}
                            : MeshMapperConfig::Placement{MeshMapperConfig::Replicate{}});
                t->placements.push_back(
                    col_dim ? MeshMapperConfig::Placement{MeshMapperConfig::Shard{*col_dim}}
                            : MeshMapperConfig::Placement{MeshMapperConfig::Replicate{}});
                t->mesh_shape_override = mesh_shape_override;
                t->mesh_offset_override = mesh_offset_override;
            },
            nb::arg("row_dim") = nb::none(),
            nb::arg("col_dim") = nb::none(),
            nb::arg("mesh_shape_override") = nb::none(),
            nb::arg("mesh_offset_override") = MeshCoordinate::zero_coordinate(0),
            R"doc(
           Creates a 2D MeshMapperConfig with the given placements and mesh shape override.

           Placements are supplied as optional integers: when set to None, the mapper will replicate over the dimension.
           Otherwise, the mapper will shard over the dimension.

           Args:
               row_dim Optional[int]: The row dimension to shard / replicate over.
               col_dim Optional[int]: The column dimension to shard / replicate over.
               mesh_shape_override Optional[MeshShape]: If provided, overrides distribution shape of the mesh device.
               mesh_offset_override MeshCoordinate: Anchors the submesh at this coordinate within the mesh device.
               Defaults to the origin of the mesh it is applied to. Only supported in SUBMESH mode.
               )doc")
        .def(
            "__repr__",
            [](const MeshMapperConfig& config) {
                std::ostringstream str;
                str << config;
                return str.str();
            })
        .def_prop_ro("placements", [](const MeshMapperConfig& config) -> nb::list {
            nb::list result;
            for (const auto& p : config.placements) {
                std::visit([&result](const auto& v) { result.append(nb::cast(v, nb::rv_policy::copy)); }, p);
            }
            return result;
        });
    auto py_mesh_composer_config = static_cast<nb::class_<MeshComposerConfig>>(mod.attr("MeshComposerConfig"));
    py_mesh_composer_config
        .def(
            "__init__",
            [](MeshComposerConfig* t,
               ttsl::SmallVector<int> dims,
               const std::optional<MeshShape>& mesh_shape_override,
               const MeshCoordinate& mesh_offset_override) {
                new (t) MeshComposerConfig{
                    .dims = std::move(dims),
                    .mesh_shape_override = mesh_shape_override,
                    .mesh_offset_override = mesh_offset_override};
            },
            nb::arg("dims"),
            nb::arg("mesh_shape_override") = nb::none(),
            nb::arg("mesh_offset_override") = MeshCoordinate::zero_coordinate(0),
            R"doc(
           Creates a MeshComposerConfig object with the given dimensions.

           Args:
               dims (List[int]): The dimensions to concat over.
               mesh_shape_override Optional[MeshShape]: If provided, overrides distribution shape of the mesh device.
               mesh_offset_override MeshCoordinate: Gathers shards from this coordinate within the mesh device.
               Defaults to the origin of the mesh it is applied to. Only supported in SUBMESH mode.
           )doc")
        .def(
            "__init__",
            [](MeshComposerConfig* t,
               mmc_dim_t row_dim,
               mmc_dim_t col_dim,
               const std::optional<MeshShape>& mesh_shape_override,
               const MeshCoordinate& mesh_offset_override) {
                new (t) MeshComposerConfig;
                t->dims.push_back(row_dim);
                t->dims.push_back(col_dim);
                t->mesh_shape_override = mesh_shape_override;
                t->mesh_offset_override = mesh_offset_override;
            },
            nb::arg("row_dim"),
            nb::arg("col_dim"),
            nb::arg("mesh_shape_override") = nb::none(),
            nb::arg("mesh_offset_override") = MeshCoordinate::zero_coordinate(0),
            R"doc(
           Creates a 2D MeshComposerConfig object with the given dimensions.

           Args:
               row_dim (int): The dimension to concat over.
               col_dim (int): The dimension to concat over.
               mesh_shape_override Optional[MeshShape]: If provided, overrides distribution shape of the mesh device.
               mesh_offset_override MeshCoordinate: Gathers shards from this coordinate within the mesh device.
               Defaults to the origin of the mesh it is applied to. Only supported in SUBMESH mode.
           )doc")
        .def("__repr__", [](const MeshComposerConfig& config) {
            std::ostringstream str;
            str << config;
            return str.str();
        });

    auto py_distributed_host_buffer = static_cast<nb::class_<DistributedHostBuffer>>(mod.attr("DistributedHostBuffer"));
    py_distributed_host_buffer.def("is_local", &DistributedHostBuffer::is_local, nb::arg("coord"))
        .def("shape", &DistributedHostBuffer::shape, nb::rv_policy::reference_internal)
        .def(
            "get_shard",
            &DistributedHostBuffer::get_shard,
            nb::arg("coord"),
            R"doc(
            Returns the HostBuffer shard at the given coordinate, or None if not local/populated.
        )doc");

    auto py_tensor_topology = static_cast<nb::class_<tt::tt_metal::TensorTopology>>(mod.attr("TensorTopology"));
    py_tensor_topology
        .def(
            nb::init<
                tt::tt_metal::distributed::MeshShape,
                ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>,
                std::vector<tt::tt_metal::distributed::MeshCoordinate>>(),
            nb::arg("distribution_shape"),
            nb::arg("placements"),
            nb::arg("mesh_coords"),
            "Constructor for TensorTopology")
        .def("distribution_shape", &tt::tt_metal::TensorTopology::distribution_shape, nb::rv_policy::reference_internal)
        .def("placements", &tt::tt_metal::TensorTopology::placements, nb::rv_policy::reference_internal)
        .def("mesh_coords", &tt::tt_metal::TensorTopology::mesh_coords, nb::rv_policy::reference_internal)
        .def(
            "__eq__",
            [](const tt::tt_metal::TensorTopology& self, const tt::tt_metal::TensorTopology& other) {
                return self == other;
            })
        .def(
            "__ne__",
            [](const tt::tt_metal::TensorTopology& self, const tt::tt_metal::TensorTopology& other) {
                return self != other;
            })
        .def("__repr__", [](const tt::tt_metal::TensorTopology& self) {
            std::ostringstream oss;
            oss << self;
            return oss.str();
        });

    mod.def(
        "get_device_tensors",
        &get_device_tensors,
        nb::arg("tensor"),
        R"doc(
       Get a list of tensor shards from a multidevice tensor.

       Args:
           tensor (Tensor): The tensor to get the shards from.

       Returns:
           List[Tensor]: The shards of the tensor corresponding to the devices.
           )doc");
    mod.def(
        "cpu_shards",
        &ttnn::cpu_shards,
        nb::arg("tensor"),
        nb::arg("coords"),
        nb::arg("blocking") = true,
        nb::arg("cq_id") = nb::none(),
        nb::call_guard<nb::gil_scoped_release>(),
        R"doc(
       Read the shards of a device tensor at the given mesh coordinates to the host, in one command-queue batch.

       The function form of ``Tensor.cpu_shards``. Returns one single-device host tensor per coordinate, in the order
       given, as ``get_device_tensors`` returns a host tensor's shards. Every coordinate must be one the tensor holds a
       shard at (``tensor.device_coords()``), and none may repeat. The device tensor and its topology label are
       untouched.

       Args:
           tensor (Tensor): The device tensor to read.
           coords (List[MeshCoordinate]): The coordinates to read, in the order the results are returned.
           blocking (bool): Wait for the read to finish. Defaults to True.
           cq_id (int, optional): The command queue to read on. Defaults to None, the current command queue.

       Returns:
           List[Tensor]: One single-device host tensor per coordinate.
           )doc");
    mod.def(
        "replicate_tensor_to_mesh_mapper",
        [](MeshDevice& mesh_device) -> nbh::unique_ptr<TensorToMesh> {
            return nbh::steal_rewrap_unique<TensorToMesh>(replicate_tensor_to_mesh_mapper(mesh_device));
        },
        nb::arg("mesh_device"),
        R"doc(
       Returns a mapper replicating a tensor over the given mesh.

       Args:
           mesh_device (MeshDevice): The mesh to replicate over.


       Returns:
           TensorToMesh: A mapper providing the desired sharding.
   )doc");
    mod.def(
        "shard_tensor_to_mesh_mapper",
        [](MeshDevice& mesh_device, int dim) -> nbh::unique_ptr<TensorToMesh> {
            return nbh::steal_rewrap_unique<TensorToMesh>(shard_tensor_to_mesh_mapper(mesh_device, dim));
        },
        nb::arg("mesh_device"),
        nb::arg("dim"),
        R"doc(
       Returns a mapper sharding a tensor over the given dimension for the given mesh.

       Args:
           mesh_device (MeshDevice): The mesh to replicate over.
           dim (int): The dimension to shard over.

       Returns:
           TensorToMesh: A mapper providing the desired sharding.
   )doc");
    mod.def(
        "create_mesh_mapper",
        [](MeshDevice& mesh_device, const MeshMapperConfig& config) -> nbh::unique_ptr<TensorToMesh> {
            return nbh::steal_rewrap_unique<TensorToMesh>(create_mesh_mapper(mesh_device, config));
        },
        nb::arg("mesh_device"),
        nb::arg("config"),
        R"doc(
       Returns an ND mapper for sharding and replicating a tensor over the given dimensions for the given mesh.

       Args:
           mesh_device (MeshDevice): The mesh to create the mapper for.
           config (MeshMapperConfig): A config object representing a set of placements.

       Returns:
           TensorToMesh: A mapper providing the desired sharding.
   )doc");
    mod.def(
        "create_mesh_mapper",
        [](const MeshShape& mesh_shape, const MeshMapperConfig& config) -> nbh::unique_ptr<TensorToMesh> {
            return nbh::steal_rewrap_unique<TensorToMesh>(create_mesh_mapper(mesh_shape, config));
        },
        nb::arg("mesh_shape"),
        nb::arg("config"),
        R"doc(
       Returns an ND mapper that constructs every host shard without a device.

       Args:
           mesh_shape (MeshShape): The full logical mesh shape.
           config (MeshMapperConfig): The placements, distribution shape, and mesh offset.

       Returns:
           TensorToMesh: A mapper providing the desired sharding.
   )doc");
    mod.def(
        "compute_distribution_to_mesh_mapping",
        [](const tt::tt_metal::distributed::MeshShape& distribution_shape,
           const tt::tt_metal::distributed::MeshShape& mesh_shape)
            -> std::vector<tt::tt_metal::distributed::MeshCoordinate> {
            return ttnn::distributed::compute_distribution_to_mesh_mapping(distribution_shape, mesh_shape);
        },
        nb::arg("distribution_shape"),
        nb::arg("mesh_shape"),
        R"doc(
       Compute ordered mesh coordinates for distribution coordinate mapping.

       This function computes how distribution coordinates should map to mesh coordinates
       based on the distribution mode. For ROW_MAJOR mode, it returns mesh coordinates
       in row-major order. For SUBMESH mode, coordinates map directly.

       Args:
           distribution_shape (MeshShape): The distribution (override) mesh shape.
           mesh_shape (MeshShape): The physical device mesh shape.

       Returns:
           list[MeshCoordinate]: Vector of mesh coordinates in the order they should be mapped to distribution coordinates.
   )doc");
    mod.def(
        "concat_mesh_to_tensor_composer",
        [](MeshDevice& mesh_device, int dim) -> nbh::unique_ptr<MeshToTensor> {
            return nbh::steal_rewrap_unique<MeshToTensor>(concat_mesh_to_tensor_composer(mesh_device, dim));
        },
        nb::arg("mesh_device"),
        nb::arg("dim"));
    mod.def(
        "create_mesh_composer",
        [](MeshDevice& mesh_device, const MeshComposerConfig& config) -> nbh::unique_ptr<MeshToTensor> {
            return nbh::steal_rewrap_unique<MeshToTensor>(create_mesh_composer(mesh_device, config));
        },
        nb::arg("mesh_device"),
        nb::arg("config"),
        R"doc(
            Returns an ND composer that concatenates a tensor across the given dimensions.

            Args:
                mesh_device (MeshDevice): The mesh device to create the composer for.
                config (MeshComposerConfig): A config object representing the dimensions to concat over.
                shape (MeshShape): If provided, overrides the logical shape of the mesh.

            Returns:
                TensorToMesh: A composer providing the desired concatenation.
   )doc");
    mod.def(
        "distribute_tensor",
        [](const Tensor& tensor, const TensorToMesh& mapper, std::optional<MeshDevice*> mesh_device = std::nullopt)
            -> Tensor { return distribute_tensor(tensor, mapper, nbh::rewrap_optional(mesh_device)); },
        nb::arg("tensor"),
        nb::arg("mapper"),
        nb::arg("mesh_device") = nb::none(),
        R"doc(
            Distributes a tensor across a mesh device according to provided mapper.

            Args:
                tensor (Tensor): The tensor to distribute.
                mapper (TensorToMesh): The mapper to use for distribution.
                mesh_device (MeshDevice): The mesh device to distribute the tensor over.

            Returns:
                Tensor: The distributed tensor.
        )doc");
    mod.def(
        "aggregate_tensor",
        [](const Tensor& tensor, const MeshToTensor& composer) -> Tensor { return aggregate_tensor(tensor, composer); },
        nb::arg("tensor"),
        nb::arg("composer"),
        R"doc(
            Aggregates a set of shard tensors into a single host tensor using the provided composer.

            Args:
                tensor (Tensor): The tensor to aggregate.
                composer (MeshToTensor): The composer to use for aggregation.

            Returns:
                Tensor: The aggregated tensor.
            )doc");
    mod.def(
        "from_host_shards",
        [](const std::vector<Tensor>& tensors, const MeshShape& mesh_shape) -> Tensor {
            return from_host_shards(tensors, mesh_shape);
        },
        nb::arg("tensors"),
        nb::arg("mesh_shape"),
        R"doc(
            Creates a multi-device host tensor from a set of individual host shards.

            Args:
                tensors (List[Tensor]): The tensor shards to aggregate.
                mesh_shape (MeshShape): The shape of the mesh to aggregate the shards over.

            Returns:
                Tensor: The multi-device host tensor.
            )doc");
    mod.def(
        "from_local_host_shards",
        &from_local_host_shards,
        nb::arg("shards"),
        nb::arg("mesh_device"),
        nb::arg("topology"),
        R"doc(
            Creates a multi-device host tensor from the shards this host holds, labelled exactly as given.

            Unlike ``from_host_shards``, which needs one shard per coordinate of the whole mesh and spells a 1-D
            label of its own, this takes the ``TensorTopology`` the tensor should carry and one host shard per
            coordinate it lists on this host (on a single-host mesh, every coordinate it lists). Coordinates that
            belong to other hosts of a multi-host mesh, or that the label does not list (a tensor can live on part
            of the mesh), stay unpopulated, so the result can be moved to the device with ``to``.

            Args:
                shards (Dict[MeshCoordinate, Tensor]): One host shard per local coordinate the topology lists; all
                    with the same spec.
                mesh_device (MeshDevice): The mesh the tensor is destined for; decides which coordinates are local.
                topology (TensorTopology): The label the tensor carries, as the live tensor it will be placed into has it.

            Returns:
                Tensor: The multi-device host tensor.
            )doc");
    mod.def(
        "combine_device_tensors",
        [](const std::vector<Tensor>& tensors) -> Tensor { return combine_device_tensors(tensors); },
        nb::kw_only(),
        nb::arg("tensors"),
        R"doc(
            Combines tensor shards allocated on individual devices into a single multi-device tensor. All tensors shards must be allocated on the same mesh buffer.

            Args:
                tensors (List[Tensor]): The tensor shards to combine.

            Returns:
                Tensor: The combined tensor.
            )doc");
    mod.def("using_distributed_env", &tt::tt_metal::distributed::UsingDistributedEnvironment);

    // Distributed context bindings (moved from distributed_context.cpp)
    using namespace tt::tt_metal::distributed::multihost;

    // Initialize the distributed context
    mod.def(
        "init_distributed_context",
        []() {
            // In Python context, we typically don't have argc/argv in the same way
            // This is a simplified initialization that works with default MPI settings
            static char prog_name[] = "python";
            static char* argv[] = {prog_name, nullptr};
            DistributedContext::create(1, argv);
        },
        R"doc(
            Initialize the distributed context with default settings.

            This is a convenience function for Python that initializes the distributed
            context without requiring command-line arguments.

            Example:
                >>> import ttnn
                >>> ttnn.init_distributed_context()
                >>> rank = ttnn.distributed_context_get_rank()
                >>> size = ttnn.distributed_context_get_size()
                >>> print(f"Rank {int(rank)} of {int(size)}")
        )doc");

    // Check if distributed context is initialized
    mod.def(
        "is_initialized",
        &DistributedContext::is_initialized,
        R"doc(
            Check if the distributed context has been initialized.

            Returns:
                bool: True if initialized, False otherwise.

            Example:
                >>> import ttnn
                >>> if ttnn.distributed_context_is_initialized():
                >>>     rank = ttnn.distributed_context_get_rank()
        )doc");

    // Get the rank of the current process
    mod.def(
        "get_rank",
        []() -> Rank {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            return DistributedContext::get_current_world()->rank();
        },
        R"doc(
            Get the rank of the current process.

            Returns:
                Rank: The rank of the current process (0-indexed).

            Raises:
                RuntimeError: If the distributed context has not been initialized.

            Example:
                >>> import ttnn
                >>> rank = ttnn.distributed_context_get_rank()
                >>> print(f"This is rank {rank}")
                >>> # Convert to int if needed
                >>> rank_int = int(rank)
        )doc");

    // Get the total number of processes
    mod.def(
        "get_size",
        []() -> Size {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            return DistributedContext::get_current_world()->size();
        },
        R"doc(
            Get the total number of processes.

            Returns:
                Size: The total number of processes.

            Raises:
                RuntimeError: If the distributed context has not been initialized.

            Example:
                >>> import ttnn
                >>> size = ttnn.distributed_context_get_size()
                >>> print(f"Total processes: {size}")
                >>> # Convert to int if needed
                >>> size_int = int(size)
        )doc");

    // Synchronize all processes
    mod.def(
        "barrier",
        []() {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            nb::gil_scoped_release release;
            DistributedContext::get_current_world()->barrier();
        },
        R"doc(
            Synchronize all processes.

            This function blocks until all processes have reached this point.

            Raises:
                RuntimeError: If the distributed context has not been initialized.

            Example:
                >>> import ttnn
                >>> # Do some work...
                >>> ttnn.distributed_context_barrier()
                >>> # All processes continue from here
        )doc");

    // Allgather a single int from every rank; returns list[int] of length num_ranks.
    mod.def(
        "allgather_int",
        [](int value) -> std::vector<int> {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            const auto& ctx = DistributedContext::get_current_world();
            const int num_ranks = static_cast<int>(*ctx->size());
            std::vector<int> recv_buf(num_ranks);
            ctx->all_gather(ttsl::Span<int>(&value, 1), ttsl::Span<int>(recv_buf.data(), recv_buf.size()));
            return recv_buf;
        },
        nb::arg("value"),
        R"doc(
            Allgather a single integer value from all processes.

            Returns a list of length ``num_ranks`` where element ``i`` is the value
            contributed by rank ``i``.

            Raises:
                RuntimeError: If the distributed context has not been initialized.
        )doc");

    // Blocking point-to-point: send raw bytes to dest rank.
    mod.def(
        "send_bytes",
        [](const nb::bytes& data, int dest, int tag) {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            const auto& ctx = DistributedContext::get_current_world();
            // MPI send does not modify the buffer; const_cast is safe here.
            auto* ptr = const_cast<std::byte*>(reinterpret_cast<const std::byte*>(data.c_str()));
            const auto size = data.size();
            {
                nb::gil_scoped_release release;
                ctx->send(ttsl::Span<std::byte>(ptr, size), Rank(dest), Tag(tag));
            }
        },
        nb::arg("data"),
        nb::arg("dest"),
        nb::arg("tag") = 0,
        R"doc(
            Blocking MPI send of raw bytes to rank ``dest``.

            Args:
                data (bytes): The bytes to send.
                dest (int): Destination rank.
                tag (int): Message tag (default 0).

            Raises:
                RuntimeError: If the distributed context has not been initialized.
        )doc");

    // Blocking point-to-point: receive ``size`` bytes from source rank; returns bytes.
    mod.def(
        "recv_bytes",
        [](std::size_t size, int source, int tag) -> nb::bytes {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            std::vector<char> buf(size);
            const auto& ctx = DistributedContext::get_current_world();
            {
                nb::gil_scoped_release release;
                ctx->recv(
                    ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(buf.data()), buf.size()),
                    Rank(source),
                    Tag(tag));
            }
            return nb::bytes(buf.data(), buf.size());
        },
        nb::arg("size"),
        nb::arg("source"),
        nb::arg("tag") = 0,
        R"doc(
            Blocking MPI receive of ``size`` bytes from rank ``source``; returns the bytes.

            Args:
                size (int): Number of bytes to receive.
                source (int): Source rank.
                tag (int): Message tag (default 0).

            Returns:
                bytes: The received data.

            Raises:
                RuntimeError: If the distributed context has not been initialized.
        )doc");
    // Sub-context API for split MPI worlds. Returns the sub-context identifier
    // assigned by tt-run when rank bindings compose multiple overlays.
    mod.def(
        "subcontext_id",
        []() -> std::optional<int> {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            auto id = DistributedContext::get_current_world()->subcontext_id();
            if (!id.has_value()) {
                return std::nullopt;
            }
            return *(*id);
        },
        R"doc(
            Return this process's sub-context id, or None if the job is not split.

            Set by tt-run via TT_RUN_SUBCONTEXT_ID when ``--rank-bindings-mapping``
            composes multiple overlays.  The returned int matches the sub-context
            order declared in the rank-bindings-mapping YAML.

            Returns:
                Optional[int]: sub-context id, or None.
        )doc");

    mod.def(
        "subcontext_count",
        []() -> int {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            return DistributedContext::get_current_world()->subcontext_count();
        },
        R"doc(
            Number of sub-contexts in this MPI world (1 when not split).
        )doc");

    mod.def(
        "subcontext_sizes",
        []() -> std::vector<int> {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            auto span = DistributedContext::get_current_world()->subcontext_sizes();
            return std::vector<int>(span.begin(), span.end());
        },
        R"doc(
            List of sub-context sizes in ascending sub-context id order.
        )doc");

    mod.def(
        "subcontext_size",
        [](int subcontext_id) -> Size {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }

            const ContextPtr& world = DistributedContext::get_current_world();
            const auto subcontext_count = world->subcontext_count();
            if (subcontext_id < 0 || subcontext_id >= subcontext_count) {
                throw std::out_of_range(
                    "subcontext_id out of range: expected 0 <= subcontext_id < " +
                    std::to_string(subcontext_count) + ", got " + std::to_string(subcontext_id));
            }

            return world->subcontext_size(SubcontextId{subcontext_id});
        },
        nb::arg("subcontext_id"),
        R"doc(
            Number of MPI ranks in the given sub-context.

            Args:
                subcontext_id (int): sub-context id.
            Returns:
                Size: number of ranks.
        )doc");

    mod.def(
        "local_to_world_rank",
        [](int subcontext_id, int local_rank) -> Rank {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }

            const ContextPtr& world = DistributedContext::get_current_world();
            const auto subcontext_count = world->subcontext_count();
            if (subcontext_id < 0 || subcontext_id >= subcontext_count) {
                throw std::out_of_range(
                    "subcontext_id out of range: expected 0 <= subcontext_id < " +
                    std::to_string(subcontext_count) + ", got " + std::to_string(subcontext_id));
            }

            const auto subcontext_sz = world->subcontext_size(SubcontextId{subcontext_id});
            if (local_rank < 0 || local_rank >= subcontext_sz.get()) {
                throw std::out_of_range(
                    "local_rank out of range for subcontext " + std::to_string(subcontext_id) +
                    ": expected 0 <= local_rank < " + std::to_string(subcontext_sz.get()) + ", got " +
                    std::to_string(local_rank));
            }

            return world->local_to_world_rank(SubcontextId{subcontext_id}, Rank{local_rank});
        },
        nb::arg("subcontext_id"),
        nb::arg("local_rank"),
        R"doc(
            Translate a (subcontext_id, local_rank) pair to the world Rank.

            Args:
                subcontext_id (int): sub-context id.
                local_rank (int): rank within that sub-context (0-based).
            Returns:
                Rank: corresponding rank in MPI_COMM_WORLD.
        )doc");

    mod.def(
        "world_rank",
        []() -> Rank {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            return DistributedContext::get_world_context()->rank();
        },
        R"doc(
            Global rank in MPI_COMM_WORLD (the un-split world).

            Differs from get_rank() when the job is split into sub-contexts:
            get_rank() returns the local rank within this process's sub-context.
        )doc");

    mod.def(
        "world_size",
        []() -> Size {
            if (!DistributedContext::is_initialized()) {
                throw std::runtime_error("Distributed context not initialized. Call init_distributed_context() first.");
            }
            return DistributedContext::get_world_context()->size();
        },
        R"doc(
            Total number of ranks in MPI_COMM_WORLD (the un-split world).
        )doc");
    auto m_experimental = mod.def_submodule("experimental", "experimental distributed operations");
    // Host support for the runtime binary reload (Blaze): raw L1 access, launch-message readback
    // and the configure-only dispatch mode. Experimental, like the C++ APIs behind them.
    m_experimental.def(
        "set_configure_only",
        [](MeshDevice* device, bool enable) {
            tt::tt_metal::experimental::DispatchContext::get().set_configure_only(device, enable);
        },
        nb::arg("mesh_device"),
        nb::arg("enable"),
        R"doc(
            Slow Dispatch only: while enabled, dispatching a program writes its kernel binaries,
            circular-buffer configs, runtime args and launch message to L1 but never sends the go
            signal -- so nothing runs. Used to capture a reloadable image off L1 without executing
            it, and therefore without tearing the pipeline down to do it.

            Experimental API; may change.
        )doc");
    m_experimental.def(
        "read_core_l1",
        [](MeshDevice* device,
           const CoreCoord& logical_core,
           uint32_t address,
           uint32_t size,
           const std::optional<MeshCoordinate>& coord) {
            std::vector<uint32_t> data;
            tt::tt_metal::detail::ReadFromDeviceL1(device_at(device, coord), logical_core, address, size, data);
            return data;
        },
        nb::arg("mesh_device"),
        nb::arg("logical_core"),
        nb::arg("address"),
        nb::arg("size"),
        nb::arg("coord") = nb::none(),
        R"doc(
                Read raw L1 words from one core.

                For capturing state the device wrote and the host has no other view of --
                the runtime binary reload uses it to copy a stage's kernel-config block
                (CB configs, runtime args, semaphores and text) after that stage has run
                once, and to read the launch message describing it.

                Args:
                    mesh_device (MeshDevice): The mesh.
                    logical_core (CoreCoord): Core whose L1 to read.
                    address (int): Byte address in L1.
                    size (int): Bytes to read; must be a multiple of 4.

                Returns:
                    List[int]: The words read.
            )doc");
    m_experimental.def(
        "write_core_l1",
        [](MeshDevice* device,
           const CoreCoord& logical_core,
           uint32_t address,
           std::vector<uint32_t> words,
           const std::optional<MeshCoordinate>& coord) {
            tt::tt_metal::detail::WriteToDeviceL1(device_at(device, coord), logical_core, address, words);
        },
        nb::arg("mesh_device"),
        nb::arg("logical_core"),
        nb::arg("address"),
        nb::arg("words"),
        nb::arg("coord") = nb::none(),
        R"doc(
                Write raw L1 words to one core.

                The writer for read_core_l1: host-set state that is not a tensor and not part
                of a program's kernel-config block. The semaphore pool uses it to give a slot
                its initial value without rewriting the whole pool region, whose other slots
                may belong to a program that is running.

                Args:
                    mesh_device (MeshDevice): The mesh.
                    logical_core (CoreCoord): Core whose L1 to write.
                    address (int): Byte address in L1; 4-byte aligned.
                    words (List[int]): The words to write.
                    coord (MeshCoordinate, optional): Which device of the mesh; the first when omitted.
            )doc");
    m_experimental.def(
        "capture_kernel_config",
        [](MeshDevice* device, const CoreCoord& logical_core, const std::optional<MeshCoordinate>& coord) {
            auto cfg = tt::tt_metal::experimental::CaptureKernelConfig(device_at(device, coord), logical_core);
            const auto& launch_kernel_config = cfg.launch_kernel_config();
            nb::dict out;
            out["kernel_config_base"] = cfg.kernel_config_base();
            out["kernel_config_size"] = cfg.kernel_config_size();
            out["launch_kernel_config"] =
                nb::bytes(reinterpret_cast<const char*>(launch_kernel_config.data()), launch_kernel_config.size());
            return out;
        },
        nb::arg("mesh_device"),
        nb::arg("logical_core"),
        nb::arg("coord") = nb::none(),
        R"doc(
                Capture the kernel config a core is running.

                Returns the L1 base and size of the relocatable kernel-config block plus an
                opaque copy of the launch kernel config. Its detailed layout remains private
                to Metal.
            )doc");
    m_experimental.def(
        "get_worker_noc_hop_distance",
        [](MeshDevice& mesh_device, const CoreCoord& logical_src, const CoreCoord& logical_dst, NOC noc) {
            return tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                &mesh_device, logical_src, logical_dst, noc);
        },
        nb::arg("mesh_device"),
        nb::arg("logical_src"),
        nb::arg("logical_dst"),
        nb::arg("noc"),
        R"doc(
            Hop distance between two logical worker coordinates on the given NOC.

            When ``mesh_device`` spans multiple chips, use the overload that takes
            ``mesh_coord`` so the query targets a specific mesh slot.

            Experimental API; may change.

            Args:
                mesh_device (MeshDevice): Unit mesh or mesh whose devices share identical worker topology.
                logical_src (CoreCoord): Source logical coordinate.
                logical_dst (CoreCoord): Destination logical coordinate.
                noc (NOC): ``ttnn.NOC.NOC_0`` or ``ttnn.NOC.NOC_1``.

            Returns:
                int: Hop count on the selected NOC.
        )doc");
    m_experimental.def(
        "get_worker_noc_hop_distance",
        [](MeshDevice& mesh_device,
           const MeshCoordinate& mesh_coord,
           const CoreCoord& logical_src,
           const CoreCoord& logical_dst,
           NOC noc) {
            return tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                &mesh_device, mesh_coord, logical_src, logical_dst, noc);
        },
        nb::arg("mesh_device"),
        nb::arg("mesh_coord"),
        nb::arg("logical_src"),
        nb::arg("logical_dst"),
        nb::arg("noc"),
        R"doc(
            Hop distance on a specific mesh device at ``mesh_coord``.

            Use this for multi-device meshes (``mesh_device.get_num_devices() > 1``).

            Experimental API; may change.

            Args:
                mesh_device (MeshDevice): Mesh device.
                mesh_coord (MeshCoordinate): Coordinate of the chip to query.
                logical_src (CoreCoord): Source logical coordinate on that chip.
                logical_dst (CoreCoord): Destination logical coordinate on that chip.
                noc (NOC): ``ttnn.NOC.NOC_0`` or ``ttnn.NOC.NOC_1``.

            Returns:
                int: Hop count on the selected NOC.
        )doc");
    m_experimental.def(
        "worker_core_from_logical_core",
        [](MeshDevice& mesh_device, const MeshCoordinate& mesh_coord, const CoreCoord& logical_core) {
            return tt::tt_metal::experimental::Device::worker_core_from_logical_core(
                mesh_device, mesh_coord, logical_core);
        },
        nb::arg("mesh_device"),
        nb::arg("mesh_coord"),
        nb::arg("logical_core"),
        R"doc(
            Virtual NoC coordinate of a logical worker core on the device at ``mesh_coord``.

            Unlike ``MeshDevice.worker_core_from_logical_core``, this does not require every device in
            the mesh to share a logical-to-virtual mapping, so it is exact on a heterogeneously
            harvested mesh.

            Experimental API; may change.

            Args:
                mesh_device (MeshDevice): Mesh device.
                mesh_coord (MeshCoordinate): Coordinate of the chip to query.
                logical_core (CoreCoord): Logical worker-core coordinate on that chip.

            Returns:
                CoreCoord: The virtual NoC coordinate for the selected device.

            Raises:
                RuntimeError: If ``mesh_coord`` is outside the mesh's shape, or names a device this
                    rank does not drive.
        )doc");
    m_experimental.def(
        "get_owner_rank",
        &tt::tt_metal::experimental::get_owner_rank,
        nb::arg("mesh_device"),
        nb::arg("mesh_coord"),
        R"doc(
            MPI rank that drives the device at ``mesh_coord``.

            Answers for devices other ranks drive too, and on meshes this rank drives no device
            of, from this process's control plane and without communicating, so ranks need not
            call it together.

            The rank is in the world communicator that the mesh's MetalEnv retained when the
            MetalEnv was constructed: the current world at that time. It is not a rank in a
            per-mesh or compute-only communicator, which can number ranks differently. The
            control plane records each chip's rank from the current world when it initializes,
            which is after the MetalEnv is constructed (lazily, and again if the fabric config
            changes). So callers must keep the same rank numbering in the current world from
            constructing the MetalEnv until its first mesh is open. Installing another current
            world after that does not change the answer. Throws in a job split into sub-contexts
            (``TT_RUN_SUBCONTEXT_ID``).

            Experimental API; may change.

            Args:
                mesh_device (MeshDevice): Mesh device.
                mesh_coord (MeshCoordinate): Coordinate of the chip, local to ``mesh_device``.

            Returns:
                Rank: The owning rank.

            Raises:
                RuntimeError: If ``mesh_coord`` has the wrong number of dimensions or is outside
                    the mesh's shape, if the topology mapper has not mapped the coordinate's chip to
                    a chip of the physical system, or if the job is split into sub-contexts.
        )doc");
    ttnn::pipeline_module::bind_blitz_decode_pipeline(m_experimental);
    ttnn::pipeline_module::bind_pipeline_builder(m_experimental);
}

}  // namespace ttnn::distributed
