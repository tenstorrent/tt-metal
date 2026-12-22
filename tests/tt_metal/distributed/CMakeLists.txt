# Include source file lists (module owners maintain sources.cmake)
include(sources.cmake)

# Keep these host-only process tests separate: no parent may initialize the
# process-global tracker before the tests fork their owners.
add_executable(
    shm_resource_tracker_tests
    test_shm_resource_tracker.cpp
    ${PROJECT_SOURCE_DIR}/tt_metal/distributed/shm_resource_tracker.cpp
)
target_include_directories(shm_resource_tracker_tests PRIVATE ${PROJECT_SOURCE_DIR}/tt_metal/api)
target_link_libraries(
    shm_resource_tracker_tests
    PRIVATE
        tt-logger::tt-logger
        gtest_main
        pthread
)
set_target_properties(
    shm_resource_tracker_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
)
add_test(NAME shm_resource_tracker_tests COMMAND shm_resource_tracker_tests)
set_tests_properties(
    shm_resource_tracker_tests
    PROPERTIES
        TIMEOUT
            30
)

add_executable(distributed_unit_tests)
target_sources(distributed_unit_tests PRIVATE ${DISTRIBUTED_UNIT_TEST_SOURCES})

target_link_libraries(
    distributed_unit_tests
    PRIVATE
        tt_metal
        test_common_libs
)
if(ENABLE_DISTRIBUTED)
    target_link_libraries(distributed_unit_tests PRIVATE OpenMPI::MPI)
endif()

target_include_directories(
    distributed_unit_tests
    PRIVATE
        "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
        ${PROJECT_SOURCE_DIR}/tests
        # test_host_region.cpp includes "tt_metal/distributed/..." as the benchmarks do.
        ${PROJECT_SOURCE_DIR}
)

set_target_properties(
    distributed_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
)

# The C rank program of the teardown sanity (tests/tt_metal/distributed/multiprocess/teardown_sanity): uses MPI the
# way the DistributedContext does, with no tt-metal in it, so the launcher and the transport can be measured alone.
if(ENABLE_DISTRIBUTED)
    add_executable(teardown_mpi_probe multiprocess/teardown_sanity/sanity_mpi_probe.cpp)
    target_link_libraries(teardown_mpi_probe PRIVATE OpenMPI::MPI)
    set_target_properties(
        teardown_mpi_probe
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
    )

    # The rank program of test_rank_cpu_affinity.py: reports the CPUs tt-run binds it to.
    find_package(Threads REQUIRED)
    add_executable(rank_cpu_affinity_probe multiprocess/rank_cpu_affinity_probe.cpp)
    target_link_libraries(rank_cpu_affinity_probe PRIVATE Threads::Threads)
    set_target_properties(
        rank_cpu_affinity_probe
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
    )

    # Kept out of distributed_unit_tests: its children re-exec this binary, and must not open devices or start MPI
    # during test registration.
    add_executable(distributed_mpi_cleanup_tests test_mpi_resource_cleanup.cpp)
    target_link_libraries(
        distributed_mpi_cleanup_tests
        PRIVATE
            tt_metal
            test_common_libs
            OpenMPI::MPI
    )
    target_include_directories(
        distributed_mpi_cleanup_tests
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
            ${PROJECT_SOURCE_DIR}/tests
    )
    set_target_properties(
        distributed_mpi_cleanup_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
    )
endif()

add_executable(distributed_benchmarks)
target_sources(
    distributed_benchmarks
    PRIVATE
        benchmark_thread_pool.cpp
        benchmark_mesh_fan_out.cpp
        benchmark_mesh_per_device_runtime_args.cpp
        benchmark_mesh_workload.cpp
        benchmark_distributed_host_buffer.cpp
        benchmark_hd_sockets.cpp
        benchmark_command_list.cpp
        hd_socket_test_utils.cpp
)

target_link_libraries(
    distributed_benchmarks
    PRIVATE
        tt_metal
        test_common_libs
        benchmark::benchmark
        benchmark::benchmark_main
)

target_include_directories(
    distributed_benchmarks
    PRIVATE
        "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}
)

set_target_properties(
    distributed_benchmarks
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
)

# One target per leg benchmark. Each keeps its own main so DistributedContext::create sees
# argv, which is why none of them can be a source in distributed_benchmarks.
# name | source | needs MPI | needs hd_socket_test_utils.cpp
set(LEG_BENCHMARKS
    "d2h_leg_benchmark|benchmark_d2h_leg.cpp|OFF|ON"
    "h2d_leg_benchmark|benchmark_h2d_leg.cpp|OFF|ON"
    "h2h_leg_benchmark|benchmark_h2h_leg.cpp|ON|OFF"
    "d2h2h2d_leg_benchmark|benchmark_d2h2h2d_leg.cpp|ON|ON"
)

foreach(spec IN LISTS LEG_BENCHMARKS)
    string(REPLACE "|" ";" parts "${spec}")
    list(GET parts 0 name)
    list(GET parts 1 src)
    list(GET parts 2 needs_mpi)
    list(GET parts 3 needs_utils)

    # The MPI legs are two ranks over an RdmaWindow, so a non-MPI build skips them.
    if(needs_mpi AND NOT TARGET OpenMPI::MPI)
        continue()
    endif()

    add_executable(${name})
    target_precompile_headers(${name} REUSE_FROM metal_test_pch)
    target_sources(${name} PRIVATE ${src})
    # Not a library: its .cpp is otherwise compiled only into distributed_benchmarks.
    if(needs_utils)
        target_sources(${name} PRIVATE hd_socket_test_utils.cpp)
    endif()

    target_link_libraries(
        ${name}
        PRIVATE
            tt_metal
            test_common_libs
            benchmark::benchmark
    )
    if(needs_mpi)
        target_link_libraries(${name} PRIVATE OpenMPI::MPI)
    endif()

    # TT_DIRECT_KERNEL_DIR: the kernels stay with the d2h2h2d socket tests, and CreateKernel
    # takes an absolute path, so they are found without a copy step.
    target_compile_definitions(
        ${name}
        PRIVATE
            TT_METAL_HOST_BRIDGE=1
            TT_DIRECT_KERNEL_DIR="${PROJECT_SOURCE_DIR}/tests/tt_metal/multihost/d2h2h2d_socket"
    )

    target_include_directories(
        ${name}
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
            ${PROJECT_SOURCE_DIR}/tests
            ${PROJECT_SOURCE_DIR}
    )

    set_target_properties(
        ${name}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
    )
endforeach()

add_executable(multiproc_loopback_test)
target_sources(multiproc_loopback_test PRIVATE test_multiproc_loopback.cpp)

target_link_libraries(
    multiproc_loopback_test
    PRIVATE
        tt_metal
        test_common_libs
)

target_include_directories(
    multiproc_loopback_test
    PRIVATE
        "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
        ${PROJECT_SOURCE_DIR}/tests
)

set_target_properties(
    multiproc_loopback_test
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
)

add_subdirectory(multiprocess)

# Multi-rank LayerCompletionRouter test (`mpirun -n 4`, host-only). Keeps its own main so the context sees argv.
if(TARGET OpenMPI::MPI)
    add_executable(layer_completion_router_mpi_test test_layer_completion_router_mpi.cpp)
    target_precompile_headers(layer_completion_router_mpi_test REUSE_FROM metal_test_pch)
    target_link_libraries(
        layer_completion_router_mpi_test
        PRIVATE
            tt_metal
            test_common_libs
            OpenMPI::MPI
    )
    target_include_directories(
        layer_completion_router_mpi_test
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
            ${PROJECT_SOURCE_DIR}/tests
            ${PROJECT_SOURCE_DIR}
    )
    set_target_properties(
        layer_completion_router_mpi_test
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/distributed
    )
endif()
