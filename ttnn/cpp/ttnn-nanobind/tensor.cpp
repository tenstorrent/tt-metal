// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/make_iterator.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bfloat_dtype_traits.hpp"
#include "ttnn-nanobind/export_enum.hpp"
#include "ttnn-nanobind/json_class.hpp"
#include "ttnn-nanobind/py_buffer_borrow.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/tensor/serialization.hpp"
#include "ttnn/tensor/overlapped_tensor.hpp"
#include "ttnn/tensor/tensor.hpp"

#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/topology_check.hpp"
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/experimental/per_core_allocation/memory_config.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/memory_config.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt_stl/reflection.hpp>
#include "ttnn/tensor/types.hpp"

using namespace tt::tt_metal;

// NOLINTBEGIN(bugprone-unused-raii)

namespace ttnn::tensor {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;

namespace {

// Python needs objects that compare equal to hash equally. When both configs were created the same way, operator==
// ignores what TensorSpec derives for a config (the other shard spec, and the 2D layout of a config created from an
// nd_shard_spec), so hash the config without them. A hand-written config has none and keeps its hash, which names
// files such as lazy_weight caches.
//
// Configs created from different specs (one from a shard_spec, one from an nd_shard_spec) can still compare equal,
// when both carry both specs and the same layout, yet hash differently. That is accepted: it needs a tensor's config
// compared against one created the other way, and hashing them equally would mean dropping the creation path, which
// would change every existing hash.
MemoryConfig without_derived_fields(const MemoryConfig& config) {
    // An INTERLEAVED config can carry a shard spec that allocation ignores, as one loaded from an older tensor file
    // does. Leave it out, so that rebuilding the config doesn't depend on the constructor accepting it.
    MemoryConfig rebuilt = config.created_with_nd_shard_spec()
                               ? MemoryConfig(config.buffer_type(), config.nd_shard_spec())
                               : MemoryConfig(
                                     config.memory_layout(),
                                     config.buffer_type(),
                                     config.is_sharded() ? config.shard_spec() : std::nullopt);
    if (experimental::per_core_allocation::is_per_core_allocation(config)) {
        experimental::per_core_allocation::set_per_core_allocation(rebuilt, true);
    }
    if (experimental::range_lockstep_allocation::is_range_lockstep_allocation(config)) {
        experimental::range_lockstep_allocation::set_range_lockstep_allocation(rebuilt, true);
    }
    return rebuilt;
}

}  // namespace

void tensor_mem_config_module_types(nb::module_& m_tensor) {
    export_enum<Layout>(m_tensor);
    export_enum<DataType>(m_tensor);
    export_enum<StorageType>(m_tensor);
    export_enum<tt::tt_metal::MathFidelity>(m_tensor, "MathFidelity", R"doc(
        Number of mantissa-bit passes through the 5b×7b multiplier array.

        Higher fidelity consumes more mantissa bits from each operand and therefore produces more
        accurate results, at the cost of proportionally lower throughput. The matrix engine uses
        5 bits (1 hidden + 4) from SrcA and 7 bits (1 hidden + 6) from SrcB per pass:

        - ``LoFi``  (1 pass):  SrcA uses the 4 MSB mantissa bits; SrcB uses the 6 MSB mantissa bits.
        - ``HiFi2`` (2 passes): SrcA adds the next 4 LSB bits; SrcB keeps the 6 MSB bits.
        - ``HiFi3`` (3 passes): SrcA keeps the 4 MSB bits; SrcB adds the next 6 LSB bits.
        - ``HiFi4`` (4 passes): SrcA adds the next 4 LSB bits; SrcB keeps both 6 MSB and 6 LSB bits.

        Note: ``reduce_max`` and elementwise ``add``/``sub`` are unaffected by this setting.
        Elementwise ``mul`` and ``reduce_average``/``sum`` do respect this setting.
    )doc");
    export_enum<TensorMemoryLayout>(m_tensor);
    export_enum<ShardOrientation>(m_tensor);
    // export_enum<ShardMode>(m_tensor);

    nb::enum_<tt::tt_metal::BufferType>(m_tensor, "BufferType")
        .value("DRAM", BufferType::DRAM)
        .value("L1", BufferType::L1)
        .value("L1_SMALL", BufferType::L1_SMALL)
        .value("TRACE", BufferType::TRACE);

    nb::enum_<tt::tt_metal::TensorSpec::ShardShapeAlignment>(m_tensor, "ShardShapeAlignment")
        .value(
            "NONE",
            tt::tt_metal::TensorSpec::ShardShapeAlignment::NONE,
            "No shard shape alignment will be performed. If the shard shape is not following the alignment "
            "requirements, an exception will be thrown.")
        .value(
            "REQUIRED",
            tt::tt_metal::TensorSpec::ShardShapeAlignment::REQUIRED,
            "Shard shape will be automatically aligned to the minimum required alignment. The Required alignment may "
            "cause higher memory usage and lower read/write performance for some use cases.")
        .value(
            "RECOMMENDED",
            tt::tt_metal::TensorSpec::ShardShapeAlignment::RECOMMENDED,
            "Shard shape will be automatically aligned to the recommended alignment, trying to achieve optimal "
            "performance and memory usage.");

    nb::enum_<ShardDistributionStrategy>(m_tensor, "ShardDistributionStrategy")
        .value(
            "ROUND_ROBIN_1D",
            ShardDistributionStrategy::ROUND_ROBIN_1D,
            "Distribute each shard to each of the cores in a linearized list in a round-robin manner.")
        .value(
            "GRID_2D",
            ShardDistributionStrategy::GRID_2D,
            "Distribute a 2D grid of shards to a 2D grid of cores with one to one mapping.")
        .value(
            "CONTIGUOUS_1D",
            ShardDistributionStrategy::CONTIGUOUS_1D,
            "Distribute shards contiguously over a linearized list of cores: adjacent shards go to the same "
            "core (shard s -> core s/shards_per_core, slot s%shards_per_core). Requires uniform shards-per-core.");

    tt_serializable_class<tt::tt_metal::CoreCoord>(m_tensor, "CoreCoord", R"doc(
        Class defining core coordinate
    )doc");

    nb::class_<Tile>(m_tensor, "Tile", R"doc(
        Class defining tile dims
    )doc");

    nb::class_<tt::tt_metal::TensorSpec>(m_tensor, "TensorSpec", R"doc(
        Class defining the specification of Tensor
    )doc");

    tt_serializable_class<MemoryConfig>(m_tensor, "MemoryConfig", R"doc(
        Class defining memory configuration for storing tensor data on TT Accelerator device.
        There are eight DRAM memory banks on TT Accelerator device, indexed as 0, 1, 2, ..., 7.
    )doc");

    tt_serializable_class<tt::tt_metal::ShardSpec>(m_tensor, "ShardSpec", R"doc(
        Class defining the specs required for sharding.
    )doc");

    tt_serializable_class<tt::tt_metal::NdShardSpec>(m_tensor, "NdShardSpec", R"doc(
        Class defining the specs required for ND sharding.
        Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.
    )doc");

    tt_serializable_class<tt::tt_metal::CoreRange>(m_tensor, "CoreRange", R"doc(
        Class defining a range of cores)doc");

    tt_serializable_class<tt::tt_metal::CoreRangeSet>(m_tensor, "CoreRangeSet", R"doc(
        Class defining a set of CoreRanges required for sharding)doc");

    // the buffer_protocol was dropped in nanobind in favor of ndarray.
    // So either have to write a caster or figure out how to map HostBuffer to ndarray

    // nb::ndarray<uint8_t, nb::shape<-1>, nb::device::cpu, nb::c_contig>

    // note: ndarray has several gotchas. See for more information:
    // https://github.com/wjakob/nanobind/blob/master/docs/ndarray.rst
    // Iterates a HostBuffer without copying it into a list. The iterator holds a view of the bytes;
    // keep_alive on HostBuffer.__iter__ keeps the buffer alive while the iterator exists.
    struct HostBufferIterator {
        ttsl::Span<const std::byte> bytes;
        std::size_t index = 0;
    };

    nb::class_<HostBufferIterator>(m_tensor, "HostBufferIterator")
        .def(
            "__iter__",
            [](HostBufferIterator& self) -> HostBufferIterator& { return self; },
            nb::rv_policy::reference_internal)
        .def("__next__", [](HostBufferIterator& self) {
            if (self.index >= self.bytes.size()) {
                throw nb::stop_iteration();
            }
            return static_cast<uint8_t>(self.bytes[self.index++]);
        });

    nb::class_<tt::tt_metal::HostBuffer>(m_tensor, "HostBuffer")
        .def(nb::init<>())
        //.def(nb::init<const std::shared_ptr<std::vector<std::byte>>>()) // broke unity build
        .def(
            "__init__",
            [](HostBuffer* self, const nb::bytes& data) {
                const auto* begin = reinterpret_cast<const std::byte*>(data.c_str());
                new (self) HostBuffer(std::vector<std::byte>(begin, begin + data.size()));
            })
        .def(
            "__init__",
            [](HostBuffer* self, const std::vector<uint8_t>& data) {
                std::vector<std::byte> bytes(data.size());
                for (std::size_t i = 0; i < data.size(); ++i) {
                    bytes[i] = static_cast<std::byte>(data[i]);
                }
                new (self) HostBuffer(std::move(bytes));
            })
        .def(
            "__getitem__",
            [](const HostBuffer& self, std::size_t index) {
                const auto bytes = self.view_bytes();
                if (index >= bytes.size()) {
                    throw nb::index_error("HostBuffer index out of range");
                }
                return static_cast<uint8_t>(bytes[index]);
            })
        .def("__len__", [](const HostBuffer& self) { return self.view_bytes().size(); })
        .def(
            "__iter__", [](HostBuffer& self) { return HostBufferIterator{self.view_bytes()}; }, nb::keep_alive<0, 1>())
        .def(
            "__array__",
            [](HostBuffer& self) {
                return nb::ndarray<uint8_t, nb::array_api, nb::device::cpu, nb::shape<-1>, nb::c_contig>(
                    self.view_bytes().data(), {self.view_bytes().size()});
            },
            nb::rv_policy::reference_internal)
        .def("__dlpack_device__", [](nb::handle) { return std::make_pair(nb::device::cpu::value, 0); })
        .def("__dlpack__", [](nb::pointer_and_handle<tt::tt_metal::HostBuffer> self, const nb::kwargs& kwargs) {
            using array_api_t = nb::ndarray<uint8_t, nb::array_api, nb::device::cpu, nb::shape<-1>, nb::c_contig>;
            nb::object aa = nb::cast(
                array_api_t(self.p->view_bytes().data(), {self.p->view_bytes().size()}),
                nb::rv_policy::reference_internal,  // nb::rv_policy::none?
                self.h);
            return aa.attr("__dlpack__")(**kwargs);
        });
}

void tensor_mem_config_module(nb::module_& m_tensor) {
    nb::enum_<DumpTensorMode>(m_tensor, "DumpTensorMode")
        .value("DISTRIBUTED_GATHER", DumpTensorMode::DISTRIBUTED_GATHER)
        .value("LOCAL", DumpTensorMode::LOCAL);

    auto py_core_coord = static_cast<nb::class_<CoreCoord>>(m_tensor.attr("CoreCoord"));
    py_core_coord.def(nb::init<std::size_t, std::size_t>())
        .def(
            "__init__",
            [](CoreCoord* t, std::tuple<std::size_t, std::size_t> core_coord) {
                new (t) CoreCoord(std::get<0>(core_coord), std::get<1>(core_coord));
            })
        .def(
            "__init__",
            [](CoreCoord* t, nb::detail::tuple<nb::int_, nb::int_> core_coord) {
                new (t) CoreCoord(
                    static_cast<std::size_t>(core_coord.get<0>()), static_cast<std::size_t>(core_coord.get<1>()));
            })
        .def("__repr__", [](const CoreCoord& self) -> std::string { return self.str(); })
        .def(
            "__eq__", [](const CoreCoord& a, const CoreCoord& b) { return a == b; }, nb::arg("other"))
        .def(
            "__ne__", [](const CoreCoord& a, const CoreCoord& b) { return a != b; }, nb::arg("other"))
        .def("__hash__", [](const CoreCoord& self) { return std::hash<CoreCoord>{}(self); })
        .def_ro("x", &CoreCoord::x)
        .def_ro("y", &CoreCoord::y);
    nb::implicitly_convertible<std::tuple<std::size_t, std::size_t>, CoreCoord>();
    nb::implicitly_convertible<nb::detail::tuple<nb::int_, nb::int_>, CoreCoord>();

    auto py_tile = static_cast<nb::class_<Tile>>(m_tensor.attr("Tile"));
    py_tile
        .def(nb::init<const std::array<uint32_t, 2>&, bool>(), nb::arg("tile_shape"), nb::arg("transpose_tile") = false)
        .def(
            "__init__",
            [](Tile* t, const std::array<uint32_t, 2>& tile_shape, bool transpose_tile = false) {
                new (t) Tile{tile_shape, transpose_tile};
            })
        .def(
            "__repr__",
            [](const Tile& self) {
                return fmt::format("Tile with shape: [{}, {}]", self.get_tile_shape()[0], self.get_tile_shape()[1]);
            })
        .def_prop_ro("tile_shape", &Tile::get_tile_shape)
        .def_prop_ro("face_shape", &Tile::get_face_shape)
        .def_prop_ro("num_faces", &Tile::get_num_faces)
        .def_prop_ro("partial_face", &Tile::get_partial_face)
        .def_prop_ro("narrow_tile", &Tile::get_narrow_tile)
        .def_prop_ro("transpose_within_face", &Tile::get_transpose_within_face)
        .def_prop_ro("transpose_of_faces", &Tile::get_transpose_of_faces)
        .def(
            "get_tile_size",
            [](const Tile& self, DataType dtype) {
                return self.get_tile_size(datatype_to_dataformat_converter(dtype));
            },
            nb::arg("dtype"),
            "Get tile size in bytes for the given data type")
        .def(nb::self == nb::self);

    // Standalone tile/element size utilities — equivalent to Tile.get_tile_size but
    // usable without a Tile object (e.g., for intermediate CB sizing).
    m_tensor.def(
        "tile_size",
        [](DataType dtype) -> uint32_t { return tt::tile_size(datatype_to_dataformat_converter(dtype)); },
        nb::arg("dtype"),
        R"doc(
            Get tile size in bytes for the given data type (standard 32x32 tile).

            Args:
                dtype: TTNN data type (e.g., ttnn.bfloat16, ttnn.float32).

            Returns:
                int: Tile size in bytes (e.g., 2048 for bfloat16, 4096 for float32).

            Example:
            >>> ttnn.tile_size(ttnn.bfloat16)  # Returns 2048
            >>> ttnn.tile_size(ttnn.float32)   # Returns 4096
        )doc");

    m_tensor.def(
        "element_size",
        [](DataType dtype) -> uint32_t { return tt::datum_size(datatype_to_dataformat_converter(dtype)); },
        nb::arg("dtype"),
        R"doc(
            Get element size in bytes for the given data type.

            Args:
                dtype: TTNN data type (e.g., ttnn.bfloat16, ttnn.float32).

            Returns:
                int: Element size in bytes (e.g., 2 for bfloat16, 4 for float32).

            Example:
            >>> ttnn.element_size(ttnn.bfloat16)  # Returns 2
            >>> ttnn.element_size(ttnn.float32)   # Returns 4
        )doc");

    auto pyTensorSpec = static_cast<nb::class_<tt::tt_metal::TensorSpec>>(m_tensor.attr("TensorSpec"));
    pyTensorSpec
        .def(
            "__init__",
            [](tt::tt_metal::TensorSpec* t,
               const ttnn::Shape& shape,
               DataType dtype,
               Layout layout,
               const MemoryConfig& memory_config,
               const std::optional<Tile>& tile) {
                new (t) tt::tt_metal::TensorSpec(shape, TensorLayout(dtype, PageConfig(layout, tile), memory_config));
            },
            nb::arg("shape"),
            nb::arg("dtype"),
            nb::arg("layout"),
            nb::arg("memory_config"),
            nb::arg("tile") = nb::none(),
            R"doc(Create a tensor specification preserving the complete memory configuration, including per-core placement.)doc")
        .def(
            "__init__",
            [](tt::tt_metal::TensorSpec* t,
               const ttnn::Shape& shape,
               DataType dtype,
               Layout layout,
               BufferType buffer_type,
               const std::optional<Tile>& tile) {
                new (t) tt::tt_metal::TensorSpec(
                    shape,
                    TensorLayout(
                        dtype, PageConfig(layout, tile), MemoryConfig(TensorMemoryLayout::INTERLEAVED, buffer_type)));
            },
            nb::arg("shape"),
            nb::arg("dtype"),
            nb::arg("layout"),
            nb::arg("buffer_type") = BufferType::DRAM,
            nb::arg("tile") = nb::none(),
            R"doc(
                Create tt::tt_metal::TensorSpec class.
                This constructor is used to create tt::tt_metal::TensorSpec for tensors that are not sharded.
            )doc")
        .def(
            "__init__",
            [](tt::tt_metal::TensorSpec* t,
               const ttnn::Shape& shape,
               DataType dtype,
               Layout layout,
               TensorMemoryLayout memory_layout,
               const std::optional<ShardSpec>& shard_spec,
               BufferType buffer_type,
               const std::optional<Tile>& tile) {
                new (t) tt::tt_metal::TensorSpec(
                    shape,
                    TensorLayout(
                        dtype, PageConfig(layout, tile), MemoryConfig(memory_layout, buffer_type, shard_spec)));
            },
            nb::arg("shape"),
            nb::arg("dtype"),
            nb::arg("layout"),
            nb::arg("memory_layout"),
            nb::arg("shard_spec") = nb::none(),
            nb::arg("buffer_type") = BufferType::DRAM,
            nb::arg("tile") = nb::none(),
            R"doc(
                Create tt::tt_metal::TensorSpec class.
                This constructor is used to create tt::tt_metal::TensorSpec for tensors that are sharded.
            )doc")
        .def(
            "__init__",
            [](tt::tt_metal::TensorSpec* t,
               const ttnn::Shape& shape,
               DataType dtype,
               Layout layout,
               const NdShardSpec& nd_shard_spec,
               BufferType buffer_type,
               const std::optional<Tile>& tile) {
                new (t) tt::tt_metal::TensorSpec(
                    shape, TensorLayout(dtype, PageConfig(layout, tile), MemoryConfig(buffer_type, nd_shard_spec)));
            },
            nb::arg("shape"),
            nb::arg("dtype"),
            nb::arg("layout"),
            nb::arg("nd_shard_spec"),
            nb::arg("buffer_type") = BufferType::DRAM,
            nb::arg("tile") = nb::none(),
            R"doc(
                Create tt::tt_metal::TensorSpec class.
                This constructor is used to create tt::tt_metal::TensorSpec for ND sharded tensors.
                Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.
            )doc")
        .def(
            "sharded_across_dims",
            [](const tt::tt_metal::TensorSpec& self,
               const std::vector<int32_t>& dims,
               CoreRangeSet grid,
               ShardOrientation orientation) {
                return self.sharded_across_dims(ttsl::Span<const int32_t>(dims), std::move(grid), orientation);
            },
            nb::arg("dims"),
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            R"doc(
                Shards tt::tt_metal::TensorSpec across the specified dimensions.
                This would result in the shard shape to be minimal (typically 1 or tile size) in the sharded dimensions.
                Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.
            )doc")
        .def(
            "sharded_across_dims_except",
            [](const tt::tt_metal::TensorSpec& self,
               const std::vector<int32_t>& dims,
               CoreRangeSet grid,
               ShardOrientation orientation) {
                return self.sharded_across_dims_except(ttsl::Span<const int32_t>(dims), std::move(grid), orientation);
            },
            nb::arg("dims"),
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            R"doc(
                Shards tt::tt_metal::TensorSpec across all dimensions except for the specified ones.
                This would result in the shard shape to be minimal (typically 1 or tile size) in all dimensions except for the specified ones.
                Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.
            )doc")
        .def(
            "height_sharded",
            &tt::tt_metal::TensorSpec::height_sharded,
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            R"doc(
                Performs 2D height sharding for tt::tt_metal::TensorSpec.
                This flattens the tensor into a 2D shape and splits it along the height to achieve as close to equal distribution as possible, while maintaining just 1 shard per core.
            )doc")
        .def(
            "width_sharded",
            &tt::tt_metal::TensorSpec::width_sharded,
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            R"doc(
                Performs 2D width sharding for tt::tt_metal::TensorSpec.
                This flattens the tensor into a 2D shape and splits it along the width to achieve as close to equal distribution as possible, while maintaining just 1 shard per core.
            )doc")
        .def(
            "block_sharded",
            &tt::tt_metal::TensorSpec::block_sharded,
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            R"doc(
                Performs 2D block sharding for tt::tt_metal::TensorSpec.
                This flattens the tensor into a 2D shape and splits it into 2D contiguous blocks, putting each block onto the corresponding core in the 2D grid.
            )doc")
        .def(
            "block_sharded",
            [](const tt::tt_metal::TensorSpec& self, const CoreRangeSet& grid, ShardOrientation orientation) {
                TT_FATAL(grid.ranges().size() == 1, "Block sharding requires a single CoreRange");
                return self.block_sharded(grid.ranges()[0], orientation);
            },
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            R"doc(
                Performs 2D block sharding for tt::tt_metal::TensorSpec.
                This flattens the tensor into a 2D shape and splits it into 2D contiguous blocks, putting each block onto the corresponding core in the 2D grid.
            )doc")
        .def(
            "sharded",
            [](const tt::tt_metal::TensorSpec& self,
               const Shape& shard_shape,
               const CoreRangeSet& grid,
               tt::tt_metal::TensorSpec::ShardShapeAlignment shard_alignment,
               ShardOrientation orientation,
               ShardDistributionStrategy shard_distribution_strategy) {
                return self.sharded(shard_shape, grid, shard_alignment, orientation, shard_distribution_strategy);
            },
            nb::arg("shard_shape"),
            nb::arg("grid"),
            nb::arg("shard_alignment") = tt::tt_metal::TensorSpec::ShardShapeAlignment::RECOMMENDED,
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            nb::arg("shard_distribution_strategy") = ShardDistributionStrategy::ROUND_ROBIN_1D,
            R"doc(
                Performs arbitrary sharding for tt::tt_metal::TensorSpec using the specified shard shape, grid, shard shape alignment, and other optional parameters.
                Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.
            )doc")
        .def(
            "sharded",
            [](const tt::tt_metal::TensorSpec& self,
               const NdShardSpec& nd_shard_spec,
               tt::tt_metal::TensorSpec::ShardShapeAlignment shard_alignment) {
                return self.sharded(nd_shard_spec, shard_alignment);
            },
            nb::arg("nd_shard_spec"),
            nb::arg("shard_alignment") = tt::tt_metal::TensorSpec::ShardShapeAlignment::RECOMMENDED,
            R"doc(
                Performs arbitrary sharding for tt::tt_metal::TensorSpec using the specified shard spec and shard shape alignment.
                Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.
            )doc")
        .def_prop_ro("shape", &tt::tt_metal::TensorSpec::logical_shape, "Logical shape of a tensor")
        .def_prop_ro("layout", &tt::tt_metal::TensorSpec::layout, "Layout of a tensor")
        .def_prop_ro("dtype", &tt::tt_metal::TensorSpec::data_type, "Dtype of a tensor")
        .def_prop_ro("tile", &tt::tt_metal::TensorSpec::tile, "Tile of a tensor")
        .def_prop_ro("memory_config", &tt::tt_metal::TensorSpec::memory_config, "Memory config of a tensor")
        .def(
            "compute_page_size_bytes",
            &tt::tt_metal::TensorSpec::compute_page_size_bytes,
            "Return the unaligned transfer page size.")
        .def(
            "compute_packed_buffer_size_bytes",
            &tt::tt_metal::TensorSpec::compute_packed_buffer_size_bytes,
            "Return the packed tensor size before device page alignment.")
        .def(
            "compute_consumed_memory_bytes_per_bank",
            &tt::tt_metal::TensorSpec::compute_consumed_memory_bytes_per_bank,
            nb::arg("page_alignment"),
            nb::arg("num_banks"),
            "Return the padded storage footprint per bank using the existing tensor layout calculation.")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    auto pyMemoryConfig = static_cast<nb::class_<MemoryConfig>>(m_tensor.attr("MemoryConfig"));
    pyMemoryConfig
        .def(
            "__init__",
            [](MemoryConfig* t,
               TensorMemoryLayout memory_layout,
               BufferType buffer_type,
               std::optional<ShardSpec> shard_spec) {
                new (t) MemoryConfig(memory_layout, buffer_type, std::move(shard_spec));
            },
            nb::arg("memory_layout") = TensorMemoryLayout::INTERLEAVED,
            nb::arg("buffer_type") = BufferType::DRAM,
            nb::arg("shard_spec") = nb::none(),
            R"doc(
                Create MemoryConfig class.
                If interleaved is set to True, tensor data will be interleaved across multiple DRAM banks on TT Accelerator device.
                Otherwise, tensor data will be stored in a DRAM bank selected by dram_channel (valid values are 0, 1, ..., 7).

                Example of creating MemoryConfig specifying that tensor data should be stored in DRAM bank 3.

                .. code-block:: python

                    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED)
            )doc")
        .def(
            "__init__",
            [](MemoryConfig* t, BufferType buffer_type, NdShardSpec nd_shard_spec) {
                new (t) MemoryConfig(buffer_type, std::move(nd_shard_spec));
            },
            nb::arg("buffer_type"),
            nb::arg("nd_shard_spec"),
            R"doc(
                Create MemoryConfig class.
                This constructor is used to create MemoryConfig for ND sharded tensors.
                Currently, the support for ND sharding is experimental and may not work with all of the tensor operations.

                Example of creating MemoryConfig for ND sharded tensors.

                .. code-block:: python

                    mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 1, 1, 1]), ttnn.CoreRangeSet([ttnn.CoreCoord(0, 0)])))
            )doc")
        .def(
            "__hash__",
            [](const MemoryConfig& memory_config) -> ttsl::hash::hash_t {
                return ttsl::hash::detail::hash_object(without_derived_fields(memory_config));
            })
        .def("is_sharded", &MemoryConfig::is_sharded, "Whether tensor data is sharded across multiple cores in L1")
        .def(
            "experimental_set_per_core_allocation",
            [](MemoryConfig& self, bool enable) {
                experimental::per_core_allocation::set_per_core_allocation(self, enable);
            },
            nb::arg("enable"),
            "Enable or disable experimental per-core L1 allocation on this MemoryConfig.")
        .def(
            "experimental_is_per_core_allocation",
            [](const MemoryConfig& self) {
                // Read the placement policy without constructing a tensor.
                return experimental::per_core_allocation::is_per_core_allocation(self);
            },
            "Return whether this MemoryConfig requests per-core SRAM allocation.")
        .def(
            "experimental_set_range_lockstep_allocation",
            [](MemoryConfig& self, bool enable) {
                experimental::range_lockstep_allocation::set_range_lockstep_allocation(self, enable);
            },
            nb::arg("enable"),
            "Enable or disable experimental range lockstep L1 allocation on this MemoryConfig. The buffer still "
            "takes one address, but the allocator only keeps it clear of per-core allocations on the cores the "
            "buffer occupies, rather than every core. Only safe when nothing reaches the buffer on a core it was "
            "not allocated on -- a multicast writes to every core in its rectangle, for instance.")
        .def_prop_ro(
            "interleaved",
            [](const MemoryConfig& memory_config) {
                return memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED;
            },
            "Whether tensor data is interleaved across multiple DRAM channels")
        .def_prop_ro("buffer_type", &MemoryConfig::buffer_type, "Buffer type to store tensor data. Can be DRAM or L1")
        .def_prop_ro("memory_layout", &MemoryConfig::memory_layout, "Memory layout of tensor data.")
        .def_prop_ro("shard_spec", &MemoryConfig::shard_spec, "Memory layout of tensor data.")
        .def_prop_ro("nd_shard_spec", &MemoryConfig::nd_shard_spec, "ND shard spec of tensor data.")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    auto pyCoreRange = static_cast<nb::class_<CoreRange>>(m_tensor.attr("CoreRange"));
    pyCoreRange
        .def(
            "__init__",
            [](CoreRange* t, const CoreCoord& start, const CoreCoord& end) { new (t) CoreRange{start, end}; },
            nb::arg("start"),
            nb::arg("end"))
        .def_ro("start", &CoreRange::start_coord)
        .def_ro("end", &CoreRange::end_coord)
        .def("grid_size", &CoreRange::grid_size)
        .def(
            "contains",
            nb::overload_cast<const CoreCoord&>(&CoreRange::contains, nb::const_),
            nb::arg("core"),
            "Check if a core coordinate is contained in this CoreRange")
        .def(
            "contains",
            nb::overload_cast<const CoreRange&>(&CoreRange::contains, nb::const_),
            nb::arg("core_range"),
            "Check if a core range is contained in this CoreRange")
        .def(
            "contains",
            nb::overload_cast<const CoreRangeSet&>(&CoreRange::contains, nb::const_),
            nb::arg("core_range_set"),
            "Check if a core range set is contained in this CoreRange")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    auto pyCoreRangeSet = static_cast<nb::class_<CoreRangeSet>>(m_tensor.attr("CoreRangeSet"));
    pyCoreRangeSet
        .def(
            "__init__",
            [](CoreRangeSet* t, const std::vector<CoreRange>& core_ranges) {
                new (t) CoreRangeSet(ttsl::Span<const CoreRange>(core_ranges));
            },
            nb::arg("core_ranges"))
        .def(
            "__init__",
            [](CoreRangeSet* t, const std::set<CoreRange>& core_ranges) { new (t) CoreRangeSet(core_ranges); },
            nb::arg("core_ranges"))
        .def(
            "bounding_box",
            &CoreRangeSet::bounding_box,
            "Returns a CoreRange i.e. bounding box covering all the core ranges in the CoreRangeSet")
        .def("num_cores", &CoreRangeSet::num_cores, "Returns total number of cores in the CoreRangeSet")
        .def("size", &CoreRangeSet::size, "Returns number of core ranges in the CoreRangeSet")
        .def("empty", &CoreRangeSet::empty, "Returns true if the CoreRangeSet has no core ranges")
        .def("subtract", &CoreRangeSet::subtract, "Subtract common CoreRanges from current i.e. it returns A - (AnB)")
        .def("ranges", &CoreRangeSet::ranges, "Returns the core ranges in the CoreRangeSet")
        .def(
            "contains",
            nb::overload_cast<const CoreCoord&>(&CoreRangeSet::contains, nb::const_),
            nb::arg("core"),
            "Check if a core coordinate is contained in this CoreRangeSet")
        .def(
            "contains",
            nb::overload_cast<const CoreRange&>(&CoreRangeSet::contains, nb::const_),
            nb::arg("core_range"),
            "Check if a core range is contained in this CoreRangeSet")
        .def(
            "contains",
            nb::overload_cast<const CoreRangeSet&>(&CoreRangeSet::contains, nb::const_),
            nb::arg("core_range_set"),
            "Check if a core range set is contained in this CoreRangeSet")
        .def(
            "merge",
            &CoreRangeSet::merge<CoreRangeSet>,
            nb::arg("other"),
            "Merge this CoreRangeSet with another CoreRangeSet and return the result")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    m_tensor.def(
        "corerange_to_cores",
        &tt::tt_metal::corerange_to_cores,
        nb::arg("core_range_set"),
        nb::arg("max_cores") = nb::none(),
        nb::arg("row_wise") = false,
        "Convert a CoreRangeSet to a vector of CoreCoords");

    auto pyShardSpec = static_cast<nb::class_<ShardSpec>>(m_tensor.attr("ShardSpec"));
    pyShardSpec
        .def(
            "__init__",
            [](ShardSpec* t,
               const CoreRangeSet& core_sets,
               const std::array<uint32_t, 2>& shard_shape,
               const ShardOrientation& shard_orientation) {
                new (t) ShardSpec(core_sets, shard_shape, shard_orientation);
            },
            nb::arg("grid"),
            nb::arg("shard_shape"),
            nb::arg("shard_orientation"))
        .def_rw("shape", &ShardSpec::shape, "Shape of shard.")
        .def_rw("grid", &ShardSpec::grid, "Grid to layout shards.")
        .def_rw("orientation", &ShardSpec::orientation, "Orientation of cores to read shards")
        .def("num_cores", &ShardSpec::num_cores, "Number of cores")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    auto pyNdShardSpec = static_cast<nb::class_<NdShardSpec>>(m_tensor.attr("NdShardSpec"));
    pyNdShardSpec
        .def(
            "__init__",
            [](NdShardSpec* t,
               const ttnn::Shape& shard_shape,
               const CoreRangeSet& grid,
               const ShardOrientation& orientation,
               ShardDistributionStrategy shard_distribution_strategy) {
                new (t) NdShardSpec(shard_shape, grid, orientation, shard_distribution_strategy);
            },
            nb::arg("shard_shape"),
            nb::arg("grid"),
            nb::arg("orientation") = ShardOrientation::ROW_MAJOR,
            nb::arg("shard_distribution_strategy") = ShardDistributionStrategy::ROUND_ROBIN_1D)
        .def_rw("shard_shape", &NdShardSpec::shard_shape, "Shape of shard.")
        .def_rw("grid", &NdShardSpec::grid, "Grid to layout shards.")
        .def_rw("orientation", &NdShardSpec::orientation, "Orientation of cores to distribute shards")
        .def_rw(
            "shard_distribution_strategy", &NdShardSpec::shard_distribution_strategy, "Strategy to distribute shards")
        .def(
            "num_cores", [](const NdShardSpec& self) { return self.grid.num_cores(); }, "Number of cores")
        .def(nb::self == nb::self)
        .def(nb::self != nb::self);

    m_tensor
        .def(
            "dump_tensor_flatbuffer",
            &dump_tensor_flatbuffer,
            nb::arg("filename"),
            nb::arg("tensor"),
            nb::arg("mode") = DumpTensorMode::DISTRIBUTED_GATHER,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Dump tensor to file using FlatBuffer format with inline file storage.
            )doc")
        .def(
            "load_tensor_flatbuffer",
            nb::overload_cast<const std::string&, MeshDevice*>(&load_tensor_flatbuffer),
            nb::arg("file_name"),
            nb::arg("device") = nullptr,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Load tensor to file using FlatBuffer format with inline file storage.
            )doc")
        .def(
            "verify_shards_match_topology",
            &ttnn::verify_shards_match_topology,
            nb::arg("tensor"),
            nb::arg("compare_replica_contents") = true,
            nb::call_guard<nb::gil_scoped_release>(),
            R"doc(
                Check that a host tensor's topology label describes its shards: every populated shard is labelled,
                every labelled coordinate holds a shard, and shards the label calls replicas of each other have the
                same size and, unless compare_replica_contents is False, the same values (tile padding is not
                compared). Raises RuntimeError naming
                the coordinates and the label otherwise.
            )doc")
        .def(
            "host_tensor_from_bytes",
            // nb::ro: a read-only buffer (np.frombuffer over bytes, a memoryview of bytes) is accepted and borrowed;
            // the tensor must then not be written through.
            [](const nb::ndarray<nb::array_api, nb::ro>& buffer, const tt::tt_metal::TensorSpec& spec) -> Tensor {
                using tt::tt_metal::HostBuffer;
                // The buffer's memory becomes the host tensor's, so it must be CPU memory: a DLPack exporter of
                // device memory (a CUDA tensor) would otherwise hand a device pointer to code that reads it on the
                // host. Refused rather than copied, since this function never copies.
                TT_FATAL(
                    buffer.device_type() == nb::device::cpu::value,
                    "host_tensor_from_bytes takes a buffer in CPU memory (got DLPack device type {})",
                    buffer.device_type());
                TT_FATAL(
                    buffer.dtype() == nb::dtype<uint8_t>() && buffer.ndim() == 1 &&
                        (buffer.size() == 0 || buffer.stride(0) == 1),
                    "host_tensor_from_bytes takes a contiguous one-dimensional uint8 buffer (got ndim {}, itemsize {})",
                    buffer.ndim(),
                    buffer.itemsize());
                const auto element_size = py_buffer::borrowable_element_size(spec.data_type());
                TT_FATAL(
                    element_size.has_value(),
                    "host_tensor_from_bytes: unsupported data type {} (block-float and fp8 formats are sized by the "
                    "device runtime)",
                    spec.data_type());
                // Sized from the spec's cached physical shape, not compute_packed_buffer_size_bytes(): that asks the
                // Tile for its size, which initialises the device runtime, and a host-only constructor must not open
                // devices. For the fixed-width types borrowable_element_size admits the two sizes are equal.
                const auto& physical = spec.physical_shape();
                const size_t elements = physical.height() * physical.width();
                const size_t expected = elements * *element_size;
                const size_t nbytes = buffer.size();
                TT_FATAL(
                    nbytes == expected,
                    "host_tensor_from_bytes: the buffer holds {} bytes but a {} tensor of logical shape {} "
                    "(physical shape {} x {}) needs {}",
                    nbytes,
                    spec.data_type(),
                    spec.logical_shape(),
                    physical.height(),
                    physical.width(),
                    expected);
                // Borrowed, not copied: the HostBuffer pins the Python object and reads its memory in place.
                HostBuffer host_buffer = py_buffer::borrow_py_buffer(buffer, spec.data_type(), elements);
                return Tensor(std::move(host_buffer), spec);
            },
            nb::arg("buffer"),
            nb::arg("tensor_spec"),
            R"doc(
                Wrap a Python byte buffer as a host tensor without copying or converting it.

                ``buffer`` is a contiguous one-dimensional uint8 array (a numpy array, a memoryview over bytes, or
                any DLPack exporter of CPU memory) holding exactly the bytes of ``tensor_spec``: its storage dtype,
                in its layout, at its physical shape (tile padding included for TILE layouts), i.e.
                ``physical_shape().height() * physical_shape().width()`` elements, starting at an address aligned to
                the dtype's element size. Fixed-width dtypes only: block-float
                and fp8 specs are refused, because sizing them needs the device runtime, which this function never
                touches. The tensor
                keeps the Python object alive and reads its memory in place, so the bytes must not change while the
                tensor is in use. A read-only buffer (``np.frombuffer`` over ``bytes``, a ``memoryview`` of
                ``bytes``) is accepted and borrowed just the same; the tensor must then not be written through. This
                is the zero-copy way to build a bfloat16 host tensor from raw bytes, which the ndarray constructor
                cannot do: numpy has no bfloat16 and the constructor converts values.

                .. code-block:: python

                    spec = ttnn.TensorSpec(ttnn.Shape([1, 1, 64, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
                    tensor = ttnn.host_tensor_from_bytes(np.frombuffer(raw_bf16_bytes, dtype=np.uint8), spec)
            )doc");

    nb::class_<OverlappedTensorView>(m_tensor, "OverlappedTensor", R"doc(
        A logical view of a sub-tensor within a fused (overlapped) device buffer.

        The fused tensor is a raw byte container whose own tensor properties
        (dtype, layout, shard spec) are generally meaningless for the individual
        sub-tensors.  This class carries the intended per-sub-tensor properties
        alongside a shared reference to the underlying fused buffer.
    )doc")
        .def(
            "__init__",
            [](OverlappedTensorView* self,
               Tensor fused_tensor,
               std::array<uint32_t, 2> tensor_shape,
               std::array<uint32_t, 2> shard_shape,
               CoreRangeSet core_range_set,
               DataType dtype,
               std::array<uint32_t, 2> tile_shape,
               uint64_t byte_offset,
               uint64_t total_size) {
                new (self) OverlappedTensorView{
                    .name = "",
                    .fused_tensor = std::move(fused_tensor),
                    .tensor_shape = tensor_shape,
                    .shard_shape = shard_shape,
                    .core_range_set = std::move(core_range_set),
                    .dtype = dtype,
                    .tile_shape = tile_shape,
                    .byte_offset = byte_offset,
                    .total_size = total_size,
                };
            },
            nb::arg("fused_tensor"),
            nb::arg("tensor_shape"),
            nb::arg("shard_shape"),
            nb::arg("core_range_set"),
            nb::arg("dtype"),
            nb::arg("tile_shape"),
            nb::arg("byte_offset") = 0,
            nb::arg("total_size") = 0)
        .def_rw("fused_tensor", &OverlappedTensorView::fused_tensor)
        .def_prop_rw(
            "tensor_shape",
            [](const OverlappedTensorView& self) { return nb::make_tuple(self.tensor_shape[0], self.tensor_shape[1]); },
            [](OverlappedTensorView& self, std::array<uint32_t, 2> v) { self.tensor_shape = v; })
        .def_prop_rw(
            "shard_shape",
            [](const OverlappedTensorView& self) { return nb::make_tuple(self.shard_shape[0], self.shard_shape[1]); },
            [](OverlappedTensorView& self, std::array<uint32_t, 2> v) { self.shard_shape = v; })
        .def_rw("core_range_set", &OverlappedTensorView::core_range_set)
        .def_rw("dtype", &OverlappedTensorView::dtype)
        .def_prop_rw(
            "tile_shape",
            [](const OverlappedTensorView& self) { return nb::make_tuple(self.tile_shape[0], self.tile_shape[1]); },
            [](OverlappedTensorView& self, std::array<uint32_t, 2> v) { self.tile_shape = v; })
        .def_rw("byte_offset", &OverlappedTensorView::byte_offset)
        .def_rw("total_size", &OverlappedTensorView::total_size)
        .def(
            "get_tile",
            [](const OverlappedTensorView& self) { return Tile(self.tile_shape); },
            "Return a Tile object constructed from the tile_shape.");

    m_tensor
        .def(
            "dump_overlapped_tensors",
            [](const std::string& file_name, const nb::dict& py_views) {
                constexpr std::string_view kExt = ".overlappedtensorbin";
                if (!file_name.ends_with(kExt)) {
                    throw std::runtime_error("File " + file_name + " must have " + std::string(kExt) + " extension");
                }
                std::vector<OverlappedTensorView> views;
                views.reserve(nb::len(py_views));
                for (auto [key, value] : py_views) {
                    auto view = nb::cast<OverlappedTensorView>(value);
                    view.name = nb::cast<std::string>(key);
                    views.push_back(std::move(view));
                }
                dump_overlapped_tensors(file_name, views);
            },
            nb::arg("file_name"),
            nb::arg("views"),
            R"doc(
                Dump a dict of OverlappedTensor to a single file using FlatBuffer format.
                All views must reference the same fused tensor.
            )doc")
        .def(
            "load_overlapped_tensors",
            [](const std::string& file_name, MeshDevice* device) -> nb::dict {
                constexpr std::string_view kExt = ".overlappedtensorbin";
                if (!file_name.ends_with(kExt)) {
                    throw std::runtime_error("File " + file_name + " must have " + std::string(kExt) + " extension");
                }
                auto views = load_overlapped_tensors(file_name, device);
                nb::dict result;
                for (auto& v : views) {
                    auto key = nb::cast(v.name);
                    result[key] = nb::cast(std::move(v));
                }
                return result;
            },
            nb::arg("file_name"),
            nb::arg("device") = nullptr,
            R"doc(
                Load a dict of OverlappedTensor from a file serialized with dump_overlapped_tensors.
            )doc");
}

}  // namespace ttnn::tensor

// NOLINTEND(bugprone-unused-raii)
