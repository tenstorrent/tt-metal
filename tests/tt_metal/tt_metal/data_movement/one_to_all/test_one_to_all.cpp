// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Note: The sender kernels in One To All write the same transaction_size_bytes amount of data to the same location
// num_of_transactions times

#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/test_utils/print_helpers.hpp"
#include "dm_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/utils/math.hpp>
#include "test_one_to_all.hpp"

namespace tt::tt_metal {

using namespace std;
using namespace tt;
using namespace test_utils;

namespace unit_tests::dm::core_to_all {

// One row of Blackhole L1: 32 banks of 16 B.
constexpr uint32_t bh_l1_bank_row_bytes = 512;

// Test config, i.e. test parameters
struct OneToAllConfig {
    uint32_t test_id = 0;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {0, 0};

    uint32_t num_of_transactions = 0;
    uint32_t pages_per_transaction = 0;
    uint32_t bytes_per_page = 0;

    DataFormat l1_data_format = DataFormat::Invalid;
    NOC noc_id = NOC::NOC_0;

    bool loopback = false;
    bool is_multicast = false;
    bool is_linked = false;

    uint32_t multicast_scheme_type = 0;
    uint32_t num_virtual_channels = 1;  // Number of virtual channels to cycle through (only useful for unicast)
    bool use_semaphore = false;

    // TODO: Add the following parameters
    //  1. Posted flag (posted multicast has much better performance at larger grid sizes, than non-posted due to
    //  response packets) (60, 45, 23, vs 60, 60, 60 at posted)
};

bool run_dm(distributed::MeshDevice& mesh_device, const OneToAllConfig& test_config) {
    /* ================ SETUP ================ */

    // Program
    Program program = CreateProgram(mesh_device);

    // assert(
    //    (test_config.is_multicast && test_config.loopback) ||
    //    (!test_config.is_multicast && !test_config.is_linked));

    // Parameters
    const size_t bytes_per_transaction = test_config.pages_per_transaction * test_config.bytes_per_page;

    if (test_config.loopback && (bytes_per_transaction > 1024 * 1024 / 2)) {
        log_error(LogTest, "Not enough memory for master core using loopback");
        return false;
    }

    // Initialize core sets

    // Master Logical
    CoreRangeSet mst_logical_core_set({CoreRange(test_config.mst_core_coord)});
    auto mst_core_physical = mesh_device.worker_core_from_logical_core(test_config.mst_core_coord);
    uint32_t mst_core_coord_packed = (mst_core_physical.x << 16) | (mst_core_physical.y & 0xFFFF);

    // Subordinate Logical
    CoreCoord sub_logical_start_coord = test_config.sub_start_core_coord;
    CoreCoord sub_logical_end_coord = CoreCoord(
        sub_logical_start_coord.x + test_config.sub_grid_size.x - 1,
        sub_logical_start_coord.y + test_config.sub_grid_size.y - 1);
    // POSSIBLE TO-DO: Add a check to ensure that the sub_logical_end_coord is within the device's logical core range
    CoreRangeSet sub_logical_core_set({CoreRange(sub_logical_start_coord, sub_logical_end_coord)});
    if (!test_config.loopback) {
        sub_logical_core_set = sub_logical_core_set.subtract(mst_logical_core_set);
    }
    uint32_t num_subordinates = sub_logical_core_set.num_cores();
    auto sub_core_list = corerange_to_cores(sub_logical_core_set);

    // Subordinate Physical (only needed for unicast)
    CoreCoord sub_worker_start_coord = mesh_device.worker_core_from_logical_core(sub_logical_start_coord);
    CoreCoord sub_worker_end_coord = mesh_device.worker_core_from_logical_core(sub_logical_end_coord);
    vector<uint32_t> sub_worker_coordinates = {};
    for (auto& sub_logical_core : sub_core_list) {
        CoreCoord sub_worker_core = mesh_device.worker_core_from_logical_core(sub_logical_core);
        uint32_t sub_worker_core_packed =
            (sub_worker_core.x << 16) | (sub_worker_core.y & 0xFFFF);  // Pack coordinates into a single uint32_t
        sub_worker_coordinates.push_back(sub_worker_core_packed);
    }

    // L1 Space Allocation

    // Obtain L1 Address for Storing Data
    L1AddressInfo mst_l1_info = unit_tests::dm::get_l1_address_and_size(mesh_device, test_config.mst_core_coord);
    // A loopback multicast runs ~25% slower from some Blackhole start banks, so start at bank 0 rather than wherever
    // the firmware below it happens to end.
    uint32_t mst_l1_base_address = mesh_device.arch() == ARCH::BLACKHOLE
                                       ? tt::align(mst_l1_info.base_address, bh_l1_bank_row_bytes)
                                       : mst_l1_info.base_address;
    // Check if the L1 size is sufficient for the test configuration
    if (mst_l1_info.size - (mst_l1_base_address - mst_l1_info.base_address) < bytes_per_transaction) {
        log_error(LogTest, "Insufficient L1 size for the test configuration");
        return false;
    }

    // Validate virtual channels configuration
    if (test_config.num_virtual_channels > 4) {
        log_error(
            LogTest,
            "num_virtual_channels must not be greater than 4 as there are only 4 unicast write virtual channels");
        return false;
    }

    // Checks that both master and all subordinate cores have the same L1 base address and size
    for (auto& sub_logical_core : sub_core_list) {
        L1AddressInfo sub_l1_info = unit_tests::dm::get_l1_address_and_size(mesh_device, sub_logical_core);
        if (mst_l1_info.base_address != sub_l1_info.base_address || mst_l1_info.size != sub_l1_info.size) {
            log_error(LogTest, "Mismatch in L1 address or size between master and subordinate cores");
            return false;
        }
    }

    // Assigns an L1 local address for the master and subordinate cores
    // An offset if needed for the subordinate L1 base address if loopback is enabled,
    // as both blocks must be distinct in that case to avoid overwriting data
    uint32_t sub_l1_base_address =
        test_config.loopback ? mst_l1_base_address : mst_l1_base_address + (bytes_per_transaction);

    // Initialize Semaphores
    uint32_t sender_sem_id = CreateSemaphore(program, mst_logical_core_set, 0);
    uint32_t sender_valid_sem_id = CreateSemaphore(program, mst_logical_core_set, 1);
    uint32_t receiver_sem_id = CreateSemaphore(program, sub_logical_core_set, 0);

    // Metal 2.0 host path: Program constructor + WorkUnitSpec + ProgramRunArgs. The semaphore variant takes it on
    // Quasar only; on Wormhole and Blackhole it keeps the legacy sender_multicast_sem and receiver_sem kernels.
    const bool metal_2_0_active = !test_config.use_semaphore || mesh_device.arch() == tt::ARCH::QUASAR;

    // Initialize Kernels

    // Sender Kernel
    vector<uint32_t> sender_compile_args = {
        (uint32_t)mst_l1_base_address,
        (uint32_t)sub_l1_base_address,
        (uint32_t)test_config.num_of_transactions,
        (uint32_t)test_config.pages_per_transaction,
        (uint32_t)test_config.bytes_per_page,
        (uint32_t)test_config.test_id,
        (uint32_t)num_subordinates};
    string sender_kernel_path = "tests/tt_metal/tt_metal/data_movement/one_to_all/kernels/";

    if (test_config.is_multicast) {  // Multicast Sender Kernel
        sender_compile_args.insert(
            sender_compile_args.end(),
            {(uint32_t)test_config.is_linked,
             (uint32_t)test_config.loopback,
             (uint32_t)sub_worker_start_coord.x,
             (uint32_t)sub_worker_start_coord.y,
             (uint32_t)sub_worker_end_coord.x,
             (uint32_t)sub_worker_end_coord.y,
             (uint32_t)test_config.multicast_scheme_type,
             (uint32_t)test_config.sub_grid_size.x,
             (uint32_t)test_config.sub_grid_size.y});

        sender_kernel_path += "sender_multicast";

        if (test_config.use_semaphore) {
            sender_compile_args.insert(
                sender_compile_args.end(),
                {(uint32_t)sender_sem_id, (uint32_t)sender_valid_sem_id, (uint32_t)receiver_sem_id});

            sender_kernel_path += "_sem";
        }
    } else {  // Unicast Sender Kernel
        sender_compile_args.push_back((uint32_t)test_config.num_virtual_channels);
        sender_kernel_path += "sender_unicast";
    }

    if (metal_2_0_active) {
        sender_kernel_path += "_2_0";
    }
    sender_kernel_path += ".cpp";

    // Build named compile-time args for the sender kernel.
    // An unordered_map is used for convenient insertion; the Metal 2.0 path
    // converts to KernelSpec::CompileTimeArgs (vector<pair>) before use.
    std::unordered_map<std::string, uint32_t> sender_named_args = {
        {"mst_base_addr", (uint32_t)mst_l1_base_address},
        {"sub_base_addr", (uint32_t)sub_l1_base_address},
        {"num_transactions", (uint32_t)test_config.num_of_transactions},
        {"pages_per_tx", (uint32_t)test_config.pages_per_transaction},
        {"bytes_per_page", (uint32_t)test_config.bytes_per_page},
        {"test_id", (uint32_t)test_config.test_id},
        {"num_subordinates", (uint32_t)num_subordinates},
        {"loopback", (uint32_t)test_config.loopback}};

    if (test_config.is_multicast) {
        sender_named_args["is_linked"] = (uint32_t)test_config.is_linked;
        sender_named_args["start_x"] = (uint32_t)sub_worker_start_coord.x;
        sender_named_args["start_y"] = (uint32_t)sub_worker_start_coord.y;
        sender_named_args["end_x"] = (uint32_t)sub_worker_end_coord.x;
        sender_named_args["end_y"] = (uint32_t)sub_worker_end_coord.y;
        sender_named_args["mcast_scheme_type"] = (uint32_t)test_config.multicast_scheme_type;
        sender_named_args["sub_grid_size_x"] = (uint32_t)test_config.sub_grid_size.x;
        sender_named_args["sub_grid_size_y"] = (uint32_t)test_config.sub_grid_size.y;

        if (test_config.use_semaphore) {
            sender_named_args["sender_sem_id"] = (uint32_t)sender_sem_id;
            sender_named_args["sender_valid_sem_id"] = (uint32_t)sender_valid_sem_id;
            sender_named_args["receiver_sem_id"] = (uint32_t)receiver_sem_id;
        }
    } else {
        sender_named_args["num_vc"] = (uint32_t)test_config.num_virtual_channels;
    }

    // Metal 2.0: sweep-varying params use named runtime args; unicast subordinate coords remain varargs (truly
    // variadic count).
    KernelHandle sender_kernel = 0;  // legacy paths overwrite; Metal 2.0 path doesn't use this
    if (metal_2_0_active) {
        using namespace tt::tt_metal::experimental;

        // Sweep-varying params are named RTAs; strip them from CTA bindings.
        std::unordered_map<std::string, uint32_t> cta_named_args = sender_named_args;
        cta_named_args.erase("num_transactions");
        cta_named_args.erase("pages_per_tx");
        // Bound semaphores replace the legacy semaphore ids.
        cta_named_args.erase("sender_sem_id");
        cta_named_args.erase("sender_valid_sem_id");
        cta_named_args.erase("receiver_sem_id");
        KernelSpec::CompileTimeArgs cta_bindings(cta_named_args);

        const uint32_t num_coord_varargs = test_config.is_multicast ? 0u : (uint32_t)sub_worker_coordinates.size();

        DataMovementHardwareConfig sender_hw_config;
        if (mesh_device.arch() == tt::ARCH::QUASAR) {
            sender_hw_config = DataMovementHardwareConfig{};
        } else {
            sender_hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = test_config.noc_id,
                    },
            };
        }
        KernelSpec sender_spec{
            .unique_id = KernelSpecName{"sender"},
            .source = sender_kernel_path,
            .num_threads = 1,
            .compile_time_args = cta_bindings,
            .runtime_arg_schema = {.runtime_arg_names = {"num_of_transactions", "pages_per_transaction"}},
            .hw_config = sender_hw_config,
            .advanced_options = {.num_runtime_varargs = num_coord_varargs},
        };

        ProgramSpec spec{
            .name = "one_to_all_test",
            .kernels = {sender_spec},
            .work_units = {WorkUnitSpec{
                .name = "work_unit",
                .kernels = {sender_spec.unique_id},
                .target_nodes = mst_logical_core_set,
            }},
        };

        ProgramRunArgs run_params;
        if (test_config.use_semaphore) {
            // Receivers increment `sender` on the master; the master relays `sender_valid` (set to 1 by the
            // sender kernel) into `receiver` on every subordinate. All three live on every participating core.
            const CoreRangeSet sem_cores = sub_logical_core_set.merge(mst_logical_core_set);
            for (const std::string semaphore : {"sender", "sender_valid", "receiver"}) {
                spec.semaphores.push_back({.unique_id = SemaphoreSpecName{semaphore}, .target_nodes = sem_cores});
                spec.kernels[0].semaphore_bindings.push_back(
                    {.semaphore_spec_name = SemaphoreSpecName{semaphore}, .accessor_name = semaphore});
            }

            KernelSpec receiver_spec{
                .unique_id = KernelSpecName{"receiver"},
                .source = "tests/tt_metal/tt_metal/data_movement/one_to_all/kernels/receiver_sem_2_0.cpp",
                .num_threads = 1,
                .compile_time_args =
                    {{"bytes_per_page", test_config.bytes_per_page},
                     {"test_id", test_config.test_id},
                     {"sender_x", (uint32_t)mst_core_physical.x},
                     {"sender_y", (uint32_t)mst_core_physical.y}},
                .runtime_arg_schema = {.common_runtime_arg_names = {"num_of_transactions", "pages_per_transaction"}},
                .hw_config = DataMovementHardwareConfig{},  // Quasar only (see metal_2_0_active)
            };
            for (const std::string semaphore : {"sender", "receiver"}) {
                receiver_spec.semaphore_bindings.push_back(
                    {.semaphore_spec_name = SemaphoreSpecName{semaphore}, .accessor_name = semaphore});
            }
            spec.kernels.push_back(receiver_spec);

            // With loopback the master is also a subordinate, so it runs both kernels.
            if (sub_logical_core_set.contains(mst_logical_core_set)) {
                spec.work_units[0].kernels.push_back(receiver_spec.unique_id);
            }
            const CoreRangeSet other_sub_cores = sub_logical_core_set.subtract(mst_logical_core_set);
            if (!other_sub_cores.empty()) {
                spec.work_units.push_back(WorkUnitSpec{
                    .name = "subordinates",
                    .kernels = {receiver_spec.unique_id},
                    .target_nodes = other_sub_cores,
                });
            }

            run_params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
                .kernel = receiver_spec.unique_id,
                .common_runtime_arg_values = {
                    {"num_of_transactions", test_config.num_of_transactions},
                    {"pages_per_transaction", test_config.pages_per_transaction}}});
        }

        program = Program(mesh_device, spec);

        ProgramRunArgs::KernelRunArgs sender_run_params{.kernel = sender_spec.unique_id};
        for (auto& mst_logical_core : corerange_to_cores(mst_logical_core_set)) {
            AddRuntimeArgsForNode(
                sender_run_params.runtime_arg_values,
                mst_logical_core,
                {
                    {"num_of_transactions", (uint32_t)test_config.num_of_transactions},
                    {"pages_per_transaction", (uint32_t)test_config.pages_per_transaction},
                });
            if (!test_config.is_multicast) {
                sender_run_params.advanced_options.runtime_varargs.emplace(mst_logical_core, sub_worker_coordinates);
            }
        }
        run_params.kernel_run_args.push_back(sender_run_params);
        program.set_program_run_args(run_params);
    } else {
        DataMovementProcessor data_movement_processor = DataMovementProcessor::RISCV_0;
        sender_kernel = CreateKernel(
            program,
            sender_kernel_path,
            mst_logical_core_set,
            DataMovementConfig{
                .processor = data_movement_processor,
                .noc = test_config.noc_id,
                .named_compile_args = sender_named_args});
    }

    if (test_config.use_semaphore && !metal_2_0_active) {
        std::unordered_map<std::string, uint32_t> receiver_compile_args = {
            {"num_transactions", (uint32_t)test_config.num_of_transactions},
            {"pages_per_tx", (uint32_t)test_config.pages_per_transaction},
            {"bytes_per_page", (uint32_t)test_config.bytes_per_page},
            {"test_id", (uint32_t)test_config.test_id},
            {"sender_sem_id", (uint32_t)sender_sem_id},
            {"receiver_sem_id", (uint32_t)receiver_sem_id},
            {"sender_coords", (uint32_t)mst_core_coord_packed},
        };
        string receiver_kernel_path = "tests/tt_metal/tt_metal/data_movement/one_to_all/kernels/receiver_sem.cpp";
        KernelHandle receiver_kernel = CreateKernel(
            program,
            receiver_kernel_path,
            sub_logical_core_set,
            DataMovementConfig{
                .processor = DataMovementProcessor::RISCV_1,
                .noc = test_config.noc_id == NOC::NOC_0 ? NOC::NOC_1 : NOC::NOC_0,
                .named_compile_args = receiver_compile_args});
        SetRuntimeArgs(program, receiver_kernel, sub_logical_core_set, {});
    }

    // Runtime Arguments (legacy paths only; Metal 2.0 already set varargs via Program::set_program_run_args)
    if (!metal_2_0_active) {
        vector<uint32_t> sender_runtime_args = {};

        if (!test_config.is_multicast) {  // Unicast Sender Runtime Arguments
            sender_runtime_args.insert(
                sender_runtime_args.end(), sub_worker_coordinates.begin(), sub_worker_coordinates.end());
        }

        SetRuntimeArgs(program, sender_kernel, mst_logical_core_set, sender_runtime_args);
    }

    // Assign unique id

    log_info(LogTest, "Running Test ID: {}, Run ID: {}", test_config.test_id, unit_tests::dm::runtime_host_id);
    program.set_runtime_id(unit_tests::dm::runtime_host_id++);

    /* ================ EXECUTION ================ */

    // Setup Input and Golden Output
    size_t element_size_bytes = sizeof(bfloat16);
    uint32_t num_elements = bytes_per_transaction / element_size_bytes;
    vector<uint32_t> packed_input = generate_packed_uniform_random_vector<uint32_t, bfloat16>(
        -100.0f, 100.0f, num_elements, chrono::system_clock::now().time_since_epoch().count());
    vector<uint32_t> packed_golden = packed_input;

    // Write input to master L1 buffer
    slow_dispatch::WriteToL1(mesh_device, test_config.mst_core_coord, mst_l1_base_address, packed_input);
    MetalContext::instance().get_cluster().l1_barrier(mesh_device.get_device_ids().front());

    // LAUNCH THE PROGRAM
    auto mesh_workload = distributed::MeshWorkload();
    vector<uint32_t> coord_data = {0, 0};
    auto target_devices = distributed::MeshCoordinateRange(distributed::MeshCoordinate(coord_data));
    mesh_workload.add_program(target_devices, std::move(program));

    auto& cq = mesh_device.mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, mesh_workload, false);
    Finish(cq);

    // Read output from subordinate L1 buffers (implement a loop)
    vector<uint32_t> packed_output;

    for (auto& sub_logical_core : sub_core_list) {
        slow_dispatch::ReadFromL1(
            mesh_device, sub_logical_core, sub_l1_base_address, bytes_per_transaction, packed_output);

        // Results comparison
        bool is_equal = (packed_output == packed_golden);

        if (!is_equal) {
            log_error(LogTest, "Equality Check failed");
            log_info(LogTest, "Golden vector");
            print_vector<uint32_t>(packed_golden);
            log_info(LogTest, "Output vector");
            print_vector<uint32_t>(packed_output);
            return false;
        }
    }
    return true;
}

/* TEST TYPES */

void directed_ideal_test(
    distributed::MeshDevice& mesh_device,
    uint32_t test_case_id,
    bool is_multicast,
    bool is_linked,
    CoreCoord mst_core_coord,
    CoreCoord sub_start_core_coord,
    CoreCoord sub_grid_size,
    bool loopback,
    NOC noc_id,
    uint32_t multicast_scheme_type,
    bool use_semaphore,
    uint32_t pages_override_factor) {
    // A single-core multicast loopback is a known hardware limitation (see ../matmul/README.md).
    if (is_multicast && sub_grid_size.x * sub_grid_size.y < 2) {
        GTEST_SKIP() << "Multicast needs at least 2 cores in the subordinate grid, got " << sub_grid_size.x << "x"
                     << sub_grid_size.y;
    }

    // Physical Constraints
    auto [bytes_per_page, max_bytes_reservable, max_pages_reservable] =
        unit_tests::dm::compute_physical_constraints(mesh_device);

    if (loopback) {
        max_pages_reservable /= 2;  // Loopback uses half of the memory
    }

    // Adjustable Parameters (Ideal: Less transactions, more data per transaction)
    uint32_t pages_per_transaction = 256 * pages_override_factor;
    uint32_t num_of_transactions = 256;

    // Quasar emulator cap: a 256x256 sweep takes far too long under emulation.
    // Keep the Metal 2.0 host path exercised but with a tiny single-shot workload.
    if (MetalContext::instance().get_cluster().arch() == ARCH::QUASAR) {
        pages_per_transaction = 1;
        num_of_transactions = 4;
    }

    unit_tests::dm::core_to_all::OneToAllConfig test_config = {
        .test_id = test_case_id,
        .mst_core_coord = mst_core_coord,
        .sub_start_core_coord = sub_start_core_coord,
        .sub_grid_size = sub_grid_size,
        .num_of_transactions = num_of_transactions,
        .pages_per_transaction = pages_per_transaction,
        .bytes_per_page = bytes_per_page,
        .l1_data_format = DataFormat::Float16_b,
        .noc_id = noc_id,
        .loopback = loopback,
        .is_multicast = is_multicast,
        .is_linked = is_linked,
        .multicast_scheme_type = multicast_scheme_type,
        .num_virtual_channels = 1,

        .use_semaphore = use_semaphore,
    };

    // Run
    EXPECT_TRUE(run_dm(mesh_device, test_config));
}

void packet_sizes_test(
    distributed::MeshDevice& mesh_device,
    uint32_t test_case_id,
    bool is_multicast,
    bool is_linked,
    CoreCoord mst_core_coord,
    CoreCoord sub_start_core_coord,
    CoreCoord sub_grid_size,

    bool use_semaphore = false,
    uint32_t max_pages_override_factor = 1) {
    sub_grid_size = unit_tests::dm::fit_grid_size(mesh_device, sub_start_core_coord, sub_grid_size);
    // A single-core multicast loopback is a known hardware limitation (see ../matmul/README.md).
    if (is_multicast && sub_grid_size.x * sub_grid_size.y < 2) {
        GTEST_SKIP() << "Multicast needs at least 2 cores in the subordinate grid, got " << sub_grid_size.x << "x"
                     << sub_grid_size.y;
    }
    // Parameters
    NOC noc_id = NOC::NOC_0;
    auto [bytes_per_page, max_bytes_reservable, max_pages_reservable] =
        unit_tests::dm::compute_physical_constraints(mesh_device);

    /* Running the Test */

    uint32_t max_transactions = 256;
    uint32_t max_pages_reservable_per_transaction =
        mesh_device.arch() == ARCH::BLACKHOLE
            ? 1024 * max_pages_override_factor
            : 2048 * max_pages_override_factor;  // Max total transaction size == 64 KB

    for (bool loopback : {true, false}) {
        if (loopback) {
            max_pages_reservable /= 2;
        }

        for (uint32_t num_of_transactions = 1; num_of_transactions <= max_transactions; num_of_transactions *= 4) {
            for (uint32_t pages_reservable_per_transaction = 1;
                 pages_reservable_per_transaction <= max_pages_reservable_per_transaction;
                 pages_reservable_per_transaction *= 2) {
                // Check if the total data size is within the limits
                if (pages_reservable_per_transaction > max_pages_reservable) {
                    continue;
                }

                // Test config
                unit_tests::dm::core_to_all::OneToAllConfig test_config = {
                    .test_id = test_case_id,
                    .mst_core_coord = mst_core_coord,
                    .sub_start_core_coord = sub_start_core_coord,
                    .sub_grid_size = sub_grid_size,
                    .num_of_transactions = num_of_transactions,
                    .pages_per_transaction = pages_reservable_per_transaction,
                    .bytes_per_page = bytes_per_page,
                    .l1_data_format = DataFormat::Float16_b,
                    .noc_id = noc_id,
                    .loopback = loopback,
                    .is_multicast = is_multicast,
                    .is_linked = is_linked,

                    .use_semaphore = use_semaphore};

                // Run
                EXPECT_TRUE(run_dm(mesh_device, test_config));
            }
        }
    }
}

void virtual_channels_test(
    distributed::MeshDevice& mesh_device,
    uint32_t test_case_id,
    bool is_multicast,
    bool is_linked,
    CoreCoord mst_core_coord,
    CoreCoord sub_start_core_coord,
    CoreCoord sub_grid_size,
    bool loopback) {
    // Virtual channels are only meaningful for unicast
    if (is_multicast) {
        log_info(LogTest, "Virtual channels test is only applicable for unicast, skipping multicast test");
        return;
    }

    // Physical Constraints
    auto [bytes_per_page, max_bytes_reservable, max_pages_reservable] =
        unit_tests::dm::compute_physical_constraints(mesh_device);

    // Parameters
    std::uint32_t max_num_pages_per_transaction = 1 << 12;
    std::uint32_t num_of_transactions = 256;  // Constant value
    std::uint32_t max_num_virtual_channels = 4;

    // Loop through:
    // 1. NOCs (NOC_0, NOC_1)
    // 2. Size of transactions
    // 3. Numbers of virtual channels
    for (NOC noc_id : {NOC::NOC_0, NOC::NOC_1}) {
        for (uint32_t pages_per_transaction = 1; pages_per_transaction <= max_num_pages_per_transaction;
             pages_per_transaction *= 2) {
            for (uint32_t num_virtual_channels = 1; num_virtual_channels <= max_num_virtual_channels;
                 num_virtual_channels++) {
                // Check if the total page size is within the limits (adjusted for loopback)
                if (pages_per_transaction > max_pages_reservable / (loopback ? 2 : 1)) {
                    continue;
                }

                // Test config - loopback is always true for virtual channels test
                unit_tests::dm::core_to_all::OneToAllConfig test_config = {
                    .test_id = test_case_id,
                    .mst_core_coord = mst_core_coord,
                    .sub_start_core_coord = sub_start_core_coord,
                    .sub_grid_size = sub_grid_size,
                    .num_of_transactions = num_of_transactions,
                    .pages_per_transaction = pages_per_transaction,
                    .bytes_per_page = bytes_per_page,
                    .l1_data_format = DataFormat::Float16_b,
                    .noc_id = noc_id,
                    .loopback = loopback,
                    .is_multicast = is_multicast,
                    .is_linked = is_linked,
                    .num_virtual_channels = num_virtual_channels,
                };

                // Run
                EXPECT_TRUE(run_dm(mesh_device, test_config));
            }
        }
    }
}

void custom_test(
    distributed::MeshDevice& mesh_device,
    uint32_t test_case_id,
    bool is_multicast,
    bool is_linked,
    CoreCoord mst_core_coord,
    CoreCoord sub_start_core_coord,
    CoreCoord sub_grid_size,
    uint32_t num_of_transactions,
    uint32_t pages_per_transaction,
    uint32_t num_virtual_channels,
    bool loopback) {
    // Virtual channels are only meaningful for unicast
    if (is_multicast) {
        log_info(LogTest, "Virtual channels test is only applicable for unicast, skipping multicast test");
        return;
    }

    // Physical Constraints
    auto [bytes_per_page, max_bytes_reservable, max_pages_reservable] =
        unit_tests::dm::compute_physical_constraints(mesh_device);

    if (pages_per_transaction > max_pages_reservable / (loopback ? 2 : 1)) {
        log_trace(LogTest, "Skipping test due to page size limitations with loopback={}", loopback);
        return;
    }

    // Test config
    unit_tests::dm::core_to_all::OneToAllConfig test_config = {
        .test_id = test_case_id,
        .mst_core_coord = mst_core_coord,
        .sub_start_core_coord = sub_start_core_coord,
        .sub_grid_size = sub_grid_size,
        .num_of_transactions = num_of_transactions,
        .pages_per_transaction = pages_per_transaction,
        .bytes_per_page = bytes_per_page,
        .l1_data_format = DataFormat::Float16_b,
        .noc_id = NOC::NOC_0,
        .loopback = loopback,
        .is_multicast = is_multicast,
        .is_linked = is_linked,
        .num_virtual_channels = num_virtual_channels,
    };

    // Run
    EXPECT_TRUE(run_dm(mesh_device, test_config));
}

}  // namespace unit_tests::dm::core_to_all

/* =================================== */
/* =========== TEST CASES ============ */
/* =================================== */

/* ========== PACKET SIZES ========== */

/* ========== UNICAST ========== */

/* ========== 2x2 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllUnicast2x2PacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 0;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 5x5 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllUnicast5x5PacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 1;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== All ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllUnicastPacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 2;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== MULTICAST ========== */

/* ========== 2x2 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticast2x2PacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 3;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 5x5 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticast5x5PacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 4;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== All ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastPacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 5;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== MULTICAST LINKED ========== */

/* ========== 2x2 ========= */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticastLinked2x2PacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 6;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 5x5 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticastLinked5x5PacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 7;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 11x10 ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedPacketSizes) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID + 8;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== MULTICAST LINKED WITH SEMAPHORE ========== */
/* ========== 2x2 ========= */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedSemaphore2x2PacketSizes) {
    GTEST_SKIP() << "Skipping test because CI timeout issue (#35788)";

    // Parameters
    uint32_t test_case_id = 24;

    bool is_multicast = true;
    bool is_linked = true;
    bool use_semaphore = true;
    uint32_t max_pages_override_factor = 8;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        use_semaphore,
        max_pages_override_factor);
}

/* ========== 5x5 ========= */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedSemaphore5x5PacketSizes) {
    GTEST_SKIP() << "Skipping test because CI timeout issue (#35788)";

    // Parameters
    uint32_t test_case_id = 25;

    bool is_multicast = true;
    bool is_linked = true;
    bool use_semaphore = true;
    uint32_t max_pages_override_factor = 8;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        use_semaphore,
        max_pages_override_factor);
}

/* ========== All ========= */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedSemaphorePacketSizes) {
    GTEST_SKIP() << "Skipping test because CI timeout issue (#35788)";

    // Parameters
    uint32_t test_case_id = 26;

    bool is_multicast = true;
    bool is_linked = true;
    bool use_semaphore = true;
    uint32_t max_pages_override_factor = 8;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        use_semaphore,
        max_pages_override_factor);
}

/* ========== DIRECTED IDEAL ========== */

/* ========== UNICAST ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllUnicastDirectedIdeal) {
    if (this->device().arch() == ARCH::QUASAR) {
        // sub_grid_size {2, 1} requires at least 2 columns in the compute grid
        if (this->device().compute_with_storage_grid_size().x < 2) {
            GTEST_SKIP() << "Skipping: sub_grid_size {2, 1} requires >= 2 columns, but grid has "
                         << this->device().compute_with_storage_grid_size().x
                         << " column(s). Use emu-quasar-2x3 or larger.";
        }
        auto [bytes_per_page, max_transmittable_bytes, max_transmittable_pages] =
            unit_tests::dm::compute_physical_constraints(this->device());
        unit_tests::dm::core_to_all::OneToAllConfig test_config = {
            .test_id = 52,
            .mst_core_coord = {0, 0},
            .sub_start_core_coord = {0, 0},
            .sub_grid_size = {2, 1},
            .num_of_transactions = 4,
            .pages_per_transaction = 1,
            .bytes_per_page = bytes_per_page,
            .l1_data_format = DataFormat::Float16_b,
            .loopback = true,
            .is_multicast = false};
        EXPECT_TRUE(run_dm(this->device(), test_config));
        return;
    }

    // Parameters
    uint32_t test_case_id = 52;  // Arbitrary test id

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0);  // multicast_scheme_type (not used for unicast)
}

/* ========== MULTICAST ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastDirectedIdeal) {
    // Parameters
    uint32_t test_case_id = 53;  // Arbitrary test id

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0);  // multicast_scheme_type (not used here)
}

/* ========== MULTICAST LINKED ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedDirectedIdeal) {
    // Parameters
    uint32_t test_case_id = 54;  // Arbitrary test id

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0);  // multicast_scheme_type (not used here)
}

/* ========== MULTICAST LINKED WITH SEMAPHORE ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedSemaphoreDirectedIdeal) {
    // Parameters
    uint32_t test_case_id = 56;  // Arbitrary test id

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;

    bool is_multicast = true;
    bool is_linked = true;
    bool use_semaphore = true;
    uint32_t pages_override_factor = 32;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0,  // multicast_scheme_type (not used here)
        use_semaphore,
        pages_override_factor);
}

/* ========== VIRTUAL CHANNELS ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllUnicastVirtualChannels) {  // Expose loopback here?
    GTEST_SKIP() << "Skipping test";

    // Parameters
    uint32_t test_case_id = 154;

    // These should always be false
    bool is_multicast = false;
    bool is_linked = false;

    // Grid Parameters
    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    // Loopback
    bool loopback = true;

    unit_tests::dm::core_to_all::virtual_channels_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllUnicastCustom) {
    GTEST_SKIP() << "Skipping test";

    // Parameters
    uint32_t test_case_id = 155;

    // These should always be false
    bool is_multicast = false;
    bool is_linked = false;

    // Grid Parameters
    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    // Custom Parameters
    bool loopback = true;
    uint32_t num_of_transactions = 256;
    uint32_t pages_per_transaction = 1;
    uint32_t num_virtual_channels = 4;

    unit_tests::dm::core_to_all::custom_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        num_of_transactions,
        pages_per_transaction,
        num_virtual_channels,
        loopback);
}

/* ========== UNICAST 2.0 ========== */

/* ========== 2x2 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllUnicast2x2PacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 0;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 5x5 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllUnicast5x5PacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 1;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== All ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllUnicastPacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 2;

    bool is_multicast = false;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    // Quasar emulator: full packet-size sweep across the whole grid times-out. Run a single
    // small config to exercise the Metal 2.0 host path + sender_unicast_2_0 kernel.
    if (this->device().arch() == ARCH::QUASAR) {
        if (sub_grid_size.x * sub_grid_size.y < 2) {
            GTEST_SKIP() << "Skipping: one_to_all unicast 2_0 needs >= 2 cores, but the grid is " << sub_grid_size.x
                         << "x" << sub_grid_size.y;
        }
        auto [bytes_per_page, max_transmittable_bytes, max_transmittable_pages] =
            unit_tests::dm::compute_physical_constraints(this->device());
        unit_tests::dm::core_to_all::OneToAllConfig test_config = {
            .test_id = test_case_id,
            .mst_core_coord = mst_core_coord,
            .sub_start_core_coord = sub_start_core_coord,
            .sub_grid_size = sub_grid_size,
            .num_of_transactions = 4,
            .pages_per_transaction = 1,
            .bytes_per_page = bytes_per_page,
            .l1_data_format = DataFormat::Float16_b,
            .noc_id = NOC::NOC_0,
            .loopback = false,
            .is_multicast = false,
            .is_linked = false,
        };
        EXPECT_TRUE(unit_tests::dm::core_to_all::run_dm(this->device(), test_config));
        return;
    }

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== MULTICAST 2.0 ========== */

/* ========== 2x2 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticast2x2PacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 3;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 5x5 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticast5x5PacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 4;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== All ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastPacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 5;

    bool is_multicast = true;
    bool is_linked = false;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    // Quasar emulator: full packet-size sweep across the whole grid times-out. Run a single
    // small config to exercise the Metal 2.0 host path + sender_multicast_2_0 kernel.
    if (this->device().arch() == ARCH::QUASAR) {
        if (sub_grid_size.x < 2 || sub_grid_size.y < 1) {
            GTEST_SKIP() << "Skipping: emulator grid too small for one_to_all multicast 2_0";
        }
        auto [bytes_per_page, max_transmittable_bytes, max_transmittable_pages] =
            unit_tests::dm::compute_physical_constraints(this->device());
        unit_tests::dm::core_to_all::OneToAllConfig test_config = {
            .test_id = test_case_id,
            .mst_core_coord = mst_core_coord,
            .sub_start_core_coord = sub_start_core_coord,
            .sub_grid_size = sub_grid_size,
            .num_of_transactions = 4,
            .pages_per_transaction = 1,
            .bytes_per_page = bytes_per_page,
            .l1_data_format = DataFormat::Float16_b,
            .noc_id = NOC::NOC_0,
            .loopback = false,
            .is_multicast = true,
            .is_linked = false,
        };
        EXPECT_TRUE(unit_tests::dm::core_to_all::run_dm(this->device(), test_config));
        return;
    }

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== MULTICAST LINKED ========== */

/* ========== 2x2 ========= */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticastLinked2x2PacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 6;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {2, 2};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 5x5 ========== */
TEST_F(UnitMeshFastDispatchFixture, NIGHTLY_TensixDataMovementOneToAllMulticastLinked5x5PacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 7;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = {5, 5};

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== 11x10 ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedPacketSizes2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 8;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    // Quasar emulator: full packet-size sweep across the whole grid times-out. Run a single
    // small config to exercise the Metal 2.0 host path + sender_multicast_2_0 kernel (linked).
    if (this->device().arch() == ARCH::QUASAR) {
        if (sub_grid_size.x < 2 || sub_grid_size.y < 1) {
            GTEST_SKIP() << "Skipping: emulator grid too small for one_to_all multicast linked 2_0";
        }
        auto [bytes_per_page, max_transmittable_bytes, max_transmittable_pages] =
            unit_tests::dm::compute_physical_constraints(this->device());
        unit_tests::dm::core_to_all::OneToAllConfig test_config = {
            .test_id = test_case_id,
            .mst_core_coord = mst_core_coord,
            .sub_start_core_coord = sub_start_core_coord,
            .sub_grid_size = sub_grid_size,
            .num_of_transactions = 4,
            .pages_per_transaction = 1,
            .bytes_per_page = bytes_per_page,
            .l1_data_format = DataFormat::Float16_b,
            .noc_id = NOC::NOC_0,
            .loopback = false,
            .is_multicast = true,
            .is_linked = true,
        };
        EXPECT_TRUE(unit_tests::dm::core_to_all::run_dm(this->device(), test_config));
        return;
    }

    unit_tests::dm::core_to_all::packet_sizes_test(
        this->device(), test_case_id, is_multicast, is_linked, mst_core_coord, sub_start_core_coord, sub_grid_size);
}

/* ========== MULTICAST LINKED WITH LOOPBACK ========== */
TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastLinkedDirectedIdeal2_0) {
    // Parameters
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 9;

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;

    bool is_multicast = true;
    bool is_linked = true;

    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0);  // multicast_scheme_type (not used here)
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllUnicastDirectedIdeal_2_0) {
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 11;

    if (this->device().arch() == ARCH::QUASAR) {
        if (this->device().compute_with_storage_grid_size().x < 2) {
            GTEST_SKIP() << "Skipping: sub_grid_size {2, 1} requires >= 2 columns, but grid has "
                         << this->device().compute_with_storage_grid_size().x
                         << " column(s). Use emu-quasar-2x3 or larger.";
        }
        auto [bytes_per_page, max_transmittable_bytes, max_transmittable_pages] =
            unit_tests::dm::compute_physical_constraints(this->device());
        unit_tests::dm::core_to_all::OneToAllConfig test_config = {
            .test_id = test_case_id,
            .mst_core_coord = {0, 0},
            .sub_start_core_coord = {0, 0},
            .sub_grid_size = {2, 1},
            .num_of_transactions = 4,
            .pages_per_transaction = 1,
            .bytes_per_page = bytes_per_page,
            .l1_data_format = DataFormat::Float16_b,
            .loopback = true,
            .is_multicast = false,
        };
        EXPECT_TRUE(unit_tests::dm::core_to_all::run_dm(this->device(), test_config));
        return;
    }

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;
    bool is_multicast = false;
    bool is_linked = false;
    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0);
}

TEST_F(UnitMeshFastDispatchFixture, TensixDataMovementOneToAllMulticastDirectedIdeal_2_0) {
    uint32_t test_case_id = unit_tests::dm::core_to_all::START_ID_2_0 + 12;

    if (this->device().arch() == ARCH::QUASAR) {
        if (this->device().compute_with_storage_grid_size().x < 2) {
            GTEST_SKIP() << "Skipping: emulator grid too small for multicast directed ideal _2_0";
        }
        auto [bytes_per_page, max_transmittable_bytes, max_transmittable_pages] =
            unit_tests::dm::compute_physical_constraints(this->device());
        unit_tests::dm::core_to_all::OneToAllConfig test_config = {
            .test_id = test_case_id,
            .mst_core_coord = {0, 0},
            .sub_start_core_coord = {0, 0},
            .sub_grid_size = {2, 1},
            .num_of_transactions = 4,
            .pages_per_transaction = 1,
            .bytes_per_page = bytes_per_page,
            .l1_data_format = DataFormat::Float16_b,
            .noc_id = NOC::NOC_0,
            .loopback = true,
            .is_multicast = true,
            .is_linked = false,
        };
        EXPECT_TRUE(unit_tests::dm::core_to_all::run_dm(this->device(), test_config));
        return;
    }

    bool loopback = true;
    NOC noc_id = NOC::NOC_0;
    bool is_multicast = true;
    bool is_linked = false;
    CoreCoord mst_core_coord = {0, 0};
    CoreCoord sub_start_core_coord = {0, 0};
    CoreCoord sub_grid_size = this->device().compute_with_storage_grid_size();

    unit_tests::dm::core_to_all::directed_ideal_test(
        this->device(),
        test_case_id,
        is_multicast,
        is_linked,
        mst_core_coord,
        sub_start_core_coord,
        sub_grid_size,
        loopback,
        noc_id,
        0);
}

}  // namespace tt::tt_metal
