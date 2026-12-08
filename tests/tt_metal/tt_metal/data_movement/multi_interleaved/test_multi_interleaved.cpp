// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "device_fixture.hpp"
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/test_utils/print_helpers.hpp"
#include "dm_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <algorithm>

namespace tt::tt_metal {

using namespace std;
using namespace tt;
using namespace tt::test_utils;

namespace unit_tests::dm::multi_interleaved {
// Test config, i.e. test parameters
struct MultiInterleavedConfig {
    uint32_t test_id = 0;
    uint32_t num_of_transactions = 0;
    uint32_t num_pages = 0;
    uint32_t page_size_bytes = 0;
    DataFormat l1_data_format = DataFormat::Invalid;
    CoreRangeSet cores;
    CoreCoord grid_size = {0, 0};
    bool read_kernel = true;
    bool write_kernel = true;
};

// A Metal 2.0 kernel reaches an interleaved buffer through a tensor binding, which needs a MeshTensor. The MeshTensor
// takes over the buffer (same size, page size and buffer type); `buffer` becomes a non-owning view of the same memory,
// so the test still writes and reads it through the command queue.
MeshTensor take_over_as_tensor(
    distributed::MeshDevice& mesh_device,
    std::shared_ptr<distributed::MeshBuffer>& buffer,
    const distributed::ReplicatedBufferConfig& global_config,
    const distributed::DeviceLocalBufferConfig& local_config) {
    // One page per row; UINT32 only so the pages are raw storage, the kernels never interpret the elements.
    const uint32_t num_pages = static_cast<uint32_t>(global_config.size / local_config.page_size);
    const uint32_t page_size_words = static_cast<uint32_t>(local_config.page_size / sizeof(uint32_t));
    auto tensor_layout = TensorLayout(
        DataType::UINT32,
        PageConfig(Layout::ROW_MAJOR),
        MemoryConfig{TensorMemoryLayout::INTERLEAVED, local_config.buffer_type});
    MeshTensor tensor =
        MeshTensor::from_buffer(std::move(*buffer), TensorSpec(Shape{num_pages, page_size_words}, tensor_layout));
    buffer = distributed::MeshBuffer::create(global_config, local_config, &mesh_device, tensor.mesh_buffer().address());
    return tensor;
}

/// @brief Does Interleaved buffer --> Reader --> L1 --> Writer --> Interleaved buffer
/// @param mesh_device
/// @param test_config - Configuration of the test -- see struct
/// @return
bool run_dm(distributed::MeshDevice& mesh_device, const MultiInterleavedConfig& test_config) {
    log_info(
        tt::LogTest,
        "num transaction {}, num pages: {}, page size bytes: {}",
        test_config.num_of_transactions,
        test_config.num_pages,
        test_config.page_size_bytes);

    // Program
    Program program = CreateProgram(mesh_device);

    const uint32_t num_cores = test_config.cores.num_cores();
    const size_t per_core_size_bytes = test_config.num_pages * test_config.page_size_bytes;
    const size_t total_buffer_size_bytes = num_cores * per_core_size_bytes;

    auto& cq = mesh_device.mesh_command_queue();
    distributed::ReplicatedBufferConfig global_config{.size = total_buffer_size_bytes};
    distributed::DeviceLocalBufferConfig local_config{
        .page_size = test_config.page_size_bytes, .buffer_type = BufferType::DRAM};
    auto input_buffer = distributed::MeshBuffer::create(global_config, local_config, &mesh_device);
    uint32_t input_buffer_address = input_buffer->address();

    auto output_buffer = distributed::MeshBuffer::create(global_config, local_config, &mesh_device);
    uint32_t output_buffer_address = output_buffer->address();

    TT_FATAL(input_buffer_address != output_buffer_address, "Input and output buffer addresses must be different");
    TT_FATAL(test_config.read_kernel || test_config.write_kernel, "At least one kernel must run");

    // Input - generate data for all cores
    vector<uint32_t> packed_input = generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        -100.0f,
        100.0f,
        total_buffer_size_bytes / sizeof(bfloat16),
        chrono::system_clock::now().time_since_epoch().count());

    // Golden output
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
    vector<uint32_t> packed_golden = packed_input;

    uint8_t l1_cb_index = CBIndex::c_0;
    bool sync = test_config.read_kernel == test_config.write_kernel;

    // Compile-time arguments for kernels
    vector<uint32_t> reader_compile_args = {
        (uint32_t)test_config.num_of_transactions,
        (uint32_t)test_config.num_pages,
        (uint32_t)test_config.page_size_bytes,
        (uint32_t)l1_cb_index,
        (uint32_t)test_config.test_id,
        (uint32_t)sync,
        (uint32_t)test_config.grid_size.x,
        (uint32_t)test_config.grid_size.y};

    vector<uint32_t> writer_compile_args = {
        (uint32_t)test_config.num_of_transactions,
        (uint32_t)test_config.num_pages,
        (uint32_t)test_config.page_size_bytes,
        (uint32_t)l1_cb_index,
        (uint32_t)test_config.test_id,
        (uint32_t)sync,
        (uint32_t)test_config.grid_size.x,
        (uint32_t)test_config.grid_size.y};

    std::vector<uint32_t> l1_addrs;
    std::vector<CoreCoord> core_list = corerange_to_cores(test_config.cores);
    constexpr uint32_t noc_l1_alignment = 16u;
    // Two polling words, plus on Quasar the two barrier counters
    const uint32_t barrier_scratch_bytes = (mesh_device.arch() == tt::ARCH::QUASAR ? 4u : 2u) * noc_l1_alignment;
    const uint32_t required_l1_bytes = per_core_size_bytes + barrier_scratch_bytes;
    for (auto& core : core_list) {
        auto [l1_addr, l1_size] = get_l1_address_and_size(mesh_device, core);
        TT_FATAL(
            l1_size >= required_l1_bytes,
            "L1 size {} must be >= per_core_size_bytes {} + barrier scratch {} (total {})",
            l1_size,
            per_core_size_bytes,
            barrier_scratch_bytes,
            required_l1_bytes);
        l1_addrs.push_back(l1_addr);
    }

    CoreCoord coordinator_core = core_list[0];
    CoreCoord coordinator_phys = mesh_device.worker_core_from_logical_core(coordinator_core);

    const std::string kernels_dir = "tests/tt_metal/tt_metal/data_movement/multi_interleaved/kernels/";
    std::optional<MeshTensor> input_tensor;
    std::optional<MeshTensor> output_tensor;
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
        // Quasar has no legacy kernels: the same reader and writer as a Metal 2.0 program, with named args and a DFB
        // in place of the CB. The DRAM buffers are tensor bindings. Each barrier counter is an L1 word on the
        // coordinator core, after the polling words, zeroed by the host before launch.
        input_tensor = take_over_as_tensor(mesh_device, input_buffer, global_config, local_config);
        output_tensor = take_over_as_tensor(mesh_device, output_buffer, global_config, local_config);
        const uint32_t reader_barrier_addr = l1_addrs[0] + per_core_size_bytes + 2u * noc_l1_alignment;
        const uint32_t writer_barrier_addr = reader_barrier_addr + noc_l1_alignment;
        vector<uint32_t> zero(2u * noc_l1_alignment / sizeof(uint32_t), 0);
        slow_dispatch::WriteToL1(mesh_device, coordinator_core, reader_barrier_addr, zero);
        MetalContext::instance().get_cluster().l1_barrier(mesh_device.get_device_ids().front());

        const DFBSpecName l1_dfb{"l1_dfb"};
        KernelSpec::CompilerOptions compiler_options;
        if (sync) {
            compiler_options.defines = {{"SYNC", "1"}};
        }
        const KernelSpec::CompileTimeArgs compile_time_args = {
            {"num_of_transactions", test_config.num_of_transactions},
            {"num_pages", test_config.num_pages},
            {"page_size_bytes", test_config.page_size_bytes},
            {"test_id", test_config.test_id},
            {"grid_size_x", (uint32_t)test_config.grid_size.x},
            {"grid_size_y", (uint32_t)test_config.grid_size.y}};
        Group<KernelSpec> kernels;
        Group<TensorParameter> tensor_parameters;
        ProgramRunArgs run_args;
        auto add_kernel = [&](const std::string& name,
                              const std::string& source,
                              const KernelSpec::DFBBinding& dfb_binding,
                              const std::string& tensor_name,
                              const MeshTensor& tensor,
                              uint32_t barrier_addr,
                              uint32_t local_barrier_offset) {
            KernelSpec spec{
                .unique_id = KernelSpecName{name},
                .source = kernels_dir + source,
                .num_threads = 1,
                .compiler_options = compiler_options,
                .tensor_bindings =
                    {{.tensor_parameter_name = TensorParamName{tensor_name}, .accessor_name = tensor_name}},
                .compile_time_args = compile_time_args,
                .runtime_arg_schema =
                    {.runtime_arg_names =
                         {"l1_addr",
                          "page_offset",
                          "barrier_addr",
                          "barrier_coord_x",
                          "barrier_coord_y",
                          "num_cores",
                          "local_barrier_addr"}},
                .hw_config =
                    DataMovementHardwareConfig{
                        .config_2xx =
                            DataMovementHardwareConfig::DataMovement2XXConfig{
                                .disable_dfb_implicit_sync_for_all = true}},
            };
            if (sync) {
                spec.dfb_bindings.push_back(dfb_binding);
            }
            ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = spec.unique_id};
            for (size_t i = 0; i < num_cores; ++i) {
                AddRuntimeArgsForNode(
                    kernel_run_args.runtime_arg_values,
                    core_list[i],
                    {{"l1_addr", l1_addrs[i]},
                     {"page_offset", (uint32_t)(i * test_config.num_pages)},
                     {"barrier_addr", barrier_addr},
                     {"barrier_coord_x", (uint32_t)coordinator_phys.x},
                     {"barrier_coord_y", (uint32_t)coordinator_phys.y},
                     {"num_cores", num_cores},
                     {"local_barrier_addr", l1_addrs[i] + per_core_size_bytes + local_barrier_offset}});
            }
            kernels.push_back(std::move(spec));
            run_args.kernel_run_args.push_back(std::move(kernel_run_args));
            tensor_parameters.push_back({.unique_id = TensorParamName{tensor_name}, .spec = tensor.tensor_spec()});
            run_args.tensor_args.insert({TensorParamName{tensor_name}, ProgramRunArgs::TensorArgument{tensor}});
        };
        if (test_config.read_kernel) {
            add_kernel(
                "reader",
                "multi_interleaved_read_2_0.cpp",
                ProducerOf(l1_dfb, "l1"),
                "src",
                *input_tensor,
                reader_barrier_addr,
                0);
        }
        if (test_config.write_kernel) {
            add_kernel(
                "writer",
                "multi_interleaved_write_2_0.cpp",
                ConsumerOf(l1_dfb, "l1"),
                "dst",
                *output_tensor,
                writer_barrier_addr,
                noc_l1_alignment);
        }
        WorkUnitSpec work_unit{.name = "cores", .target_nodes = test_config.cores};
        for (const auto& kernel : kernels) {
            work_unit.kernels.push_back(kernel.unique_id);
        }
        Group<DataflowBufferSpec> dataflow_buffers;
        if (sync) {
            // Each core only needs space for its own data
            dataflow_buffers.push_back(DataflowBufferSpec{
                .unique_id = l1_dfb,
                .entry_size = test_config.page_size_bytes,
                .num_entries = test_config.num_pages,
                .data_format_metadata = test_config.l1_data_format});
        }
        program = Program(
            mesh_device,
            ProgramSpec{
                .name = "multi_interleaved_test",
                .kernels = kernels,
                .dataflow_buffers = dataflow_buffers,
                .tensor_parameters = tensor_parameters,
                .work_units = {work_unit}});
        program.set_program_run_args(run_args);
    } else {
        if (sync) {
            // Create circular buffers - each core only needs space for its own data
            CircularBufferConfig l1_cb_config =
                CircularBufferConfig(per_core_size_bytes, {{l1_cb_index, test_config.l1_data_format}})
                    .set_page_size(l1_cb_index, test_config.page_size_bytes);
            CreateCircularBuffer(program, test_config.cores, l1_cb_config);
        }

        // ===== Barrier synchronization setup =====
        // CreateSemaphore allocates semaphores on all specified cores (same ID maps to same L1 offset).
        // We only use the coordinator's semaphore - all cores increment it via NOC and poll until num_cores.
        // Creating on all cores ensures get_semaphore(id) works correctly on every core.
        uint32_t reader_barrier_sem_id = 0;
        uint32_t writer_barrier_sem_id = 0;

        if (test_config.read_kernel) {
            reader_barrier_sem_id = CreateSemaphore(program, test_config.cores, 0);
        }
        if (test_config.write_kernel) {
            writer_barrier_sem_id = CreateSemaphore(program, test_config.cores, 0);
        }

        // Kernels
        if (test_config.read_kernel) {
            TensorAccessorArgs(*input_buffer).append_to(reader_compile_args);
            auto reader_kernel = CreateKernel(
                program,
                kernels_dir + "multi_interleaved_read.cpp",
                test_config.cores,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_0,
                    .noc = NOC::RISCV_0_default,  // NOC0 should be used when reading from DRAM into Tensix core L1
                    .compile_args = reader_compile_args});

            for (size_t i = 0; i < num_cores; ++i) {
                // Each core reads from different pages to distribute across DRAM banks
                uint32_t page_offset = i * test_config.num_pages;
                // Use the end of L1 data buffer as scratch space for polling
                uint32_t local_barrier_addr = l1_addrs[i] + per_core_size_bytes;

                std::vector<uint32_t> reader_run_time_args = {
                    input_buffer_address,
                    l1_addrs[i],
                    page_offset,
                    reader_barrier_sem_id,  // Semaphore ID, kernel will call get_semaphore() to get address
                    coordinator_phys.x,
                    coordinator_phys.y,
                    num_cores,
                    local_barrier_addr};
                tt::tt_metal::SetRuntimeArgs(program, reader_kernel, core_list[i], reader_run_time_args);
            }
        }

        if (test_config.write_kernel) {
            TensorAccessorArgs(*output_buffer).append_to(writer_compile_args);
            auto writer_kernel = CreateKernel(
                program,
                kernels_dir + "multi_interleaved_write.cpp",
                test_config.cores,
                DataMovementConfig{
                    .processor = DataMovementProcessor::RISCV_1,
                    .noc = NOC::RISCV_1_default,  // NOC1 should be used when writing from Tensix core L1 into DRAM
                    .compile_args = writer_compile_args});

            for (size_t i = 0; i < num_cores; ++i) {
                // Each core writes to different pages to distribute across DRAM banks
                uint32_t page_offset = i * test_config.num_pages;
                // Use the end of L1 data buffer as scratch space for polling
                uint32_t local_barrier_addr = l1_addrs[i] + per_core_size_bytes + noc_l1_alignment;

                std::vector<uint32_t> writer_run_time_args = {
                    output_buffer_address,
                    l1_addrs[i],
                    page_offset,
                    writer_barrier_sem_id,  // Semaphore ID, kernel will call get_semaphore() to get address
                    coordinator_phys.x,
                    coordinator_phys.y,
                    num_cores,
                    local_barrier_addr};
                tt::tt_metal::SetRuntimeArgs(program, writer_kernel, core_list[i], writer_run_time_args);
            }
        }
    }

    // Assign unique id
    log_info(tt::LogTest, "Running Test ID: {}, Run ID: {}", test_config.test_id, unit_tests::dm::runtime_host_id);
    program.set_runtime_id(unit_tests::dm::runtime_host_id++);

    // Launch program and record outputs

    if (test_config.read_kernel) {
        distributed::EnqueueWriteMeshBuffer(cq, input_buffer, packed_input, /*blocking=*/true);
        MetalContext::instance().get_cluster().dram_barrier(mesh_device.get_device_ids().front());
    } else {
        // If not reading, write each core's slice to L1 directly
        const size_t per_core_words = per_core_size_bytes / sizeof(uint32_t);
        for (size_t i = 0; i < num_cores; ++i) {
            vector<uint32_t> core_input(
                packed_input.begin() + i * per_core_words, packed_input.begin() + (i + 1) * per_core_words);
            slow_dispatch::WriteToL1(mesh_device, core_list[i], l1_addrs[i], core_input);
        }
        MetalContext::instance().get_cluster().l1_barrier(mesh_device.get_device_ids().front());
    }

    auto mesh_workload = distributed::MeshWorkload();
    vector<uint32_t> coord_data = {0, 0};
    auto target_devices =
        distributed::MeshCoordinateRange(distributed::MeshCoordinate(coord_data));  // Single device at (0,0)
    mesh_workload.add_program(target_devices, std::move(program));

    distributed::EnqueueMeshWorkload(cq, mesh_workload, false);
    Finish(cq);

    vector<uint32_t> packed_output;
    bool is_equal = false;

    if (test_config.write_kernel) {
        distributed::ReadShard(
            cq, packed_output, output_buffer, distributed::MeshCoordinate(coord_data), /*blocking=*/true);
        is_equal = (packed_output == packed_golden);
        if (!is_equal) {
            log_error(tt::LogTest, "Equality Check failed");
            log_info(tt::LogTest, "Golden vector");
            print_vector<uint32_t>(packed_golden);
            log_info(tt::LogTest, "Output vector");
            print_vector<uint32_t>(packed_output);
        }
    } else {
        // Each core reads different pages, verify each core's L1 against its slice
        const size_t per_core_words = per_core_size_bytes / sizeof(uint32_t);
        for (size_t i = 0; i < num_cores; ++i) {
            slow_dispatch::ReadFromL1(mesh_device, core_list[i], l1_addrs[i], per_core_size_bytes, packed_output);
            vector<uint32_t> core_golden(
                packed_golden.begin() + i * per_core_words, packed_golden.begin() + (i + 1) * per_core_words);
            is_equal = (packed_output == core_golden);
            if (!is_equal) {
                log_error(tt::LogTest, "Equality Check failed for core {}", i);
                log_info(tt::LogTest, "Golden vector for core {}", i);
                print_vector<uint32_t>(core_golden);
                log_info(tt::LogTest, "Output vector");
                print_vector<uint32_t>(packed_output);
                return is_equal;
            }
        }
    }
    return is_equal;
}

// grid_size, clamped to the compute grid so that it fits on smaller devices (Quasar's is 7x4).
CoreCoord fit_to_compute_grid(distributed::MeshDevice& mesh_device, CoreCoord grid_size) {
    CoreCoord compute_grid = mesh_device.compute_with_storage_grid_size();
    return {std::min(grid_size.x, compute_grid.x), std::min(grid_size.y, compute_grid.y)};
}

void directed_ideal_test(
    distributed::MeshDevice& mesh_device,
    uint32_t test_case_id,
    CoreCoord mst_start_coord,
    CoreCoord mst_grid_size,
    bool read,
    bool write) {
    // Physical Constraints
    auto [flit_size_bytes, max_transmittable_bytes, max_transmittable_flits] =
        tt::tt_metal::unit_tests::dm::compute_physical_constraints(mesh_device);

    // Parameters
    uint32_t page_size_bytes = 256 * flit_size_bytes;  // 1 packet = 16 kB for BH, 8 kB for WH
    uint32_t num_pages = 16;
    uint32_t num_of_transactions = 16;

    // Cores
    CoreCoord mst_end_coord =
        CoreCoord(mst_start_coord.x + mst_grid_size.x - 1, mst_start_coord.y + mst_grid_size.y - 1);
    CoreRangeSet core_range_set({CoreRange(mst_start_coord, mst_end_coord)});

    // Test config
    unit_tests::dm::multi_interleaved::MultiInterleavedConfig test_config = {
        .test_id = test_case_id,
        .num_of_transactions = num_of_transactions,
        .num_pages = num_pages,
        .page_size_bytes = page_size_bytes,
        .l1_data_format = DataFormat::Float16_b,
        .cores = core_range_set,
        .grid_size = mst_grid_size,
        .read_kernel = read,
        .write_kernel = write};

    // Run
    EXPECT_TRUE(run_dm(mesh_device, test_config));
}

void packet_sizes_test(
    distributed::MeshDevice& mesh_device,
    uint32_t test_case_id,
    CoreCoord mst_start_coord,
    CoreCoord mst_grid_size,
    bool read,
    bool write) {
    // Physical Constraints
    auto [flit_size_bytes, max_transmittable_bytes, max_transmittable_flits] =
        tt::tt_metal::unit_tests::dm::compute_physical_constraints(mesh_device);

    // Parameters
    uint32_t max_page_size_bytes = 256 * flit_size_bytes;  // 1 packet = 16 kB for BH, 8 kB for WH
    uint32_t max_num_pages = 256;
    uint32_t num_of_transactions = 1;
    uint32_t num_pages;

    // Cores
    CoreCoord mst_end_coord =
        CoreCoord(mst_start_coord.x + mst_grid_size.x - 1, mst_start_coord.y + mst_grid_size.y - 1);
    CoreRangeSet core_range_set({CoreRange(mst_start_coord, mst_end_coord)});

    for (uint32_t pages = 1; pages <= max_num_pages; pages *= 4) {
        if (pages > 16) {
            // avoid writing too large of a memory block at once, prefer to overwrite multiple times
            num_of_transactions = pages / 16;
            num_pages = 16;
        } else {
            num_pages = pages;
        }
        for (uint32_t page_size_bytes = flit_size_bytes; page_size_bytes <= max_page_size_bytes; page_size_bytes *= 2) {
            // Test config
            unit_tests::dm::multi_interleaved::MultiInterleavedConfig test_config = {
                .test_id = test_case_id,
                .num_of_transactions = num_of_transactions,
                .num_pages = num_pages,
                .page_size_bytes = page_size_bytes,
                .l1_data_format = DataFormat::Float16_b,
                .cores = core_range_set,
                .grid_size = mst_grid_size,
                .read_kernel = read,
                .write_kernel = write};

            // Run
            EXPECT_TRUE(run_dm(mesh_device, test_config));
        }
    }
}

void grid_packet_sizes_test(distributed::MeshDevice& mesh_device, uint32_t test_case_id, bool read, bool write) {
    auto [flit_size_bytes, max_transmittable_bytes, max_transmittable_flits] =
        tt::tt_metal::unit_tests::dm::compute_physical_constraints(mesh_device);

    uint32_t max_page_size_bytes = 256 * flit_size_bytes;
    uint32_t max_num_pages = 256;

    CoreCoord full_grid = mesh_device.compute_with_storage_grid_size();
    std::vector<CoreCoord> grid_sizes = {{2, 2}, fit_to_compute_grid(mesh_device, {6, 6}), full_grid};

    for (auto& grid_size : grid_sizes) {
        CoreCoord start_coord = {0, 0};
        CoreCoord end_coord = CoreCoord(start_coord.x + grid_size.x - 1, start_coord.y + grid_size.y - 1);
        CoreRangeSet core_range_set({CoreRange(start_coord, end_coord)});

        for (uint32_t pages = 1; pages <= max_num_pages; pages *= 4) {
            uint32_t num_of_transactions;
            uint32_t num_pages;
            if (pages > 16) {
                num_of_transactions = pages / 16;
                num_pages = 16;
            } else {
                num_of_transactions = 1;
                num_pages = pages;
            }
            for (uint32_t page_size_bytes = flit_size_bytes; page_size_bytes <= max_page_size_bytes;
                 page_size_bytes *= 2) {
                MultiInterleavedConfig test_config = {
                    .test_id = test_case_id,
                    .num_of_transactions = num_of_transactions,
                    .num_pages = num_pages,
                    .page_size_bytes = page_size_bytes,
                    .l1_data_format = DataFormat::Float16_b,
                    .cores = core_range_set,
                    .grid_size = grid_size,
                    .read_kernel = read,
                    .write_kernel = write};

                EXPECT_TRUE(run_dm(mesh_device, test_config));
            }
        }
    }
}

}  // namespace unit_tests::dm::multi_interleaved

/* ========== Full grid directed ideal ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedDirectedIdeal) {
    uint32_t test_case_id = 110;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = this->device().compute_with_storage_grid_size();
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, true);
}

/* ========== Full grid packet sizes sweep ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedSizes) {
    uint32_t test_case_id = 111;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = this->device().compute_with_storage_grid_size();
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, true);
}

/* ========== Full grid read kernel directed ideal ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedReadDirectedIdeal) {
    uint32_t test_case_id = 112;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = this->device().compute_with_storage_grid_size();
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, false);
}

/* ========== Full grid read kernel packet sizes sweep ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedReadSizes) {
    uint32_t test_case_id = 113;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = this->device().compute_with_storage_grid_size();
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, false);
}

/* ========== Full grid write kernel directed ideal ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedWriteDirectedIdeal) {
    uint32_t test_case_id = 114;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = this->device().compute_with_storage_grid_size();
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, false, true);
}

/* ========== Full grid write kernel packet sizes sweep ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedWriteSizes) {
    uint32_t test_case_id = 115;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = this->device().compute_with_storage_grid_size();
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, false, true);
}

/* ========== 2x2 CORE TESTS ========== */

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement2x2MultiInterleavedDirectedIdeal) {
    uint32_t test_case_id = 116;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = {2, 2};
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement2x2MultiInterleavedSizes) {
    uint32_t test_case_id = 117;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = {2, 2};
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement2x2MultiInterleavedReadDirectedIdeal) {
    uint32_t test_case_id = 118;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = {2, 2};
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, false);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement2x2MultiInterleavedReadSizes) {
    uint32_t test_case_id = 119;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = {2, 2};
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, false);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement2x2MultiInterleavedWriteDirectedIdeal) {
    uint32_t test_case_id = 120;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = {2, 2};
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, false, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement2x2MultiInterleavedWriteSizes) {
    uint32_t test_case_id = 121;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = {2, 2};
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, false, true);
}

/* ========== 6x6 CORE TESTS ========== */

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement6x6MultiInterleavedDirectedIdeal) {
    uint32_t test_case_id = 122;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = unit_tests::dm::multi_interleaved::fit_to_compute_grid(this->device(), {6, 6});
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement6x6MultiInterleavedSizes) {
    uint32_t test_case_id = 123;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = unit_tests::dm::multi_interleaved::fit_to_compute_grid(this->device(), {6, 6});
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement6x6MultiInterleavedReadDirectedIdeal) {
    uint32_t test_case_id = 124;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = unit_tests::dm::multi_interleaved::fit_to_compute_grid(this->device(), {6, 6});
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, false);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement6x6MultiInterleavedReadSizes) {
    uint32_t test_case_id = 125;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = unit_tests::dm::multi_interleaved::fit_to_compute_grid(this->device(), {6, 6});
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, true, false);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement6x6MultiInterleavedWriteDirectedIdeal) {
    uint32_t test_case_id = 126;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = unit_tests::dm::multi_interleaved::fit_to_compute_grid(this->device(), {6, 6});
    unit_tests::dm::multi_interleaved::directed_ideal_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, false, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovement6x6MultiInterleavedWriteSizes) {
    uint32_t test_case_id = 127;
    CoreCoord mst_start_coord = {0, 0};
    CoreCoord mst_grid_size = unit_tests::dm::multi_interleaved::fit_to_compute_grid(this->device(), {6, 6});
    unit_tests::dm::multi_interleaved::packet_sizes_test(
        this->device(), test_case_id, mst_start_coord, mst_grid_size, false, true);
}

/* ========== GRID SWEEP TESTS ========== */

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedGridSweepSizes) {
    uint32_t test_case_id = 128;
    unit_tests::dm::multi_interleaved::grid_packet_sizes_test(this->device(), test_case_id, true, true);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedReadGridSweepSizes) {
    uint32_t test_case_id = 129;
    unit_tests::dm::multi_interleaved::grid_packet_sizes_test(this->device(), test_case_id, true, false);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementMultiInterleavedWriteGridSweepSizes) {
    uint32_t test_case_id = 130;
    unit_tests::dm::multi_interleaved::grid_packet_sizes_test(this->device(), test_case_id, false, true);
}

}  // namespace tt::tt_metal
