# Include source file lists (module owners maintain sources.cmake)
include(sources.cmake)

add_executable(
    fabric_unit_tests
    ${UNIT_TESTS_FABRIC_SRC}
    ${PROJECT_SOURCE_DIR}/tt_metal/impl/internal/disaggregation/kv_chunk_address_table_protobuf.cpp
)

target_link_libraries(
    fabric_unit_tests
    PRIVATE
        tt_metal
        test_common_libs
        yaml-cpp::yaml-cpp
        protobuf::libprotobuf
        cadical::cadical
)

target_include_directories(
    fabric_unit_tests
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)

set_target_properties(
    fabric_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

add_executable(test_physical_discovery ${UNIT_TESTS_PHYSICAL_DISCOVERY_SRC})

target_link_libraries(
    test_physical_discovery
    PRIVATE
        tt_metal
        test_common_libs
        yaml-cpp::yaml-cpp
        spdlog::spdlog
)

target_include_directories(
    test_physical_discovery
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)

set_target_properties(
    test_physical_discovery
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

add_library(test_system_health_smoke OBJECT)
add_library(TT::SystemHealth::Smoke ALIAS test_system_health_smoke)

target_sources(test_system_health_smoke PRIVATE ${TEST_SYSTEM_HEALTH_SMOKE_SOURCES})

target_link_libraries(
    test_system_health_smoke
    PRIVATE
        tt_metal
        test_common_libs
)
add_executable(test_system_health)

target_include_directories(
    test_system_health_smoke
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)
set_target_properties(
    test_system_health
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)
target_link_libraries(test_system_health PRIVATE TT::SystemHealth::Smoke)

add_library(test_fabric_smoke OBJECT)
add_library(TT::Metalium::Test::Fabric::Smoke ALIAS test_fabric_smoke)

target_sources(test_fabric_smoke PRIVATE ${TEST_FABRIC_SMOKE_SOURCES})

target_include_directories(
    test_fabric_smoke
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_fabric/test_infra
)

target_link_libraries(
    test_fabric_smoke
    PRIVATE
        tt_metal
        test_common_libs
)

add_executable(fabric_smoke_tests)
target_link_libraries(fabric_smoke_tests PRIVATE TT::Metalium::Test::Fabric::Smoke)

set_target_properties(
    fabric_smoke_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

set(TEST_TT_FABRIC_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/test_tt_fabric.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_common_types.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_config.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_results.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_latency_results.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_bandwidth_results.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_context.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_bandwidth_profiler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_device_setup.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_progress_monitor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_eth_readback.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_code_profiler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_telemetry_manager.cpp
)

add_executable(test_tt_fabric ${TEST_TT_FABRIC_SOURCES})

target_link_libraries(
    test_tt_fabric
    PRIVATE
        tt_metal
        test_common_libs
        yaml-cpp::yaml-cpp
)

# NOTE(#48783): Take only TT::ScaleoutTools headers, do NOT link it. Its protobuf sources
# are already in libtt_metal.so; linking again duplicates the descriptor pool and trips a
# libprotobuf fatal on the Torus paths. Symbols resolve from libtt_metal.so at link/run time.
target_include_directories(
    test_tt_fabric
    SYSTEM
    PRIVATE
        $<TARGET_PROPERTY:TT::ScaleoutTools,INTERFACE_INCLUDE_DIRECTORIES>
)

target_include_directories(
    test_tt_fabric
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tests/tt_metal/test_utils
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${CMAKE_CURRENT_SOURCE_DIR}/test_infra
)

set_target_properties(
    test_tt_fabric
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric/test_infra
)

# ---- Bench: unicast ----
add_executable(
    bench_unicast
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/collectives/unicast/bench_unicast_main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/collectives/unicast/run_unicast_once.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/collectives/common/perf_helpers.cpp
)

target_link_libraries(
    bench_unicast
    PRIVATE
        tt_metal
        gtest
        test_common_libs
)

add_dependencies(bench_unicast tt_metal)

target_include_directories(
    bench_unicast
    PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${PROJECT_BINARY_DIR}/tt_metal/third_party/umd/device/api
        ${PROJECT_BINARY_DIR}/tt_metal/third_party/umd/device/generated
)

set_target_properties(
    bench_unicast
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# ---- Test: addrgen_write (unified test for all addrgen variants) ----
add_executable(
    test_addrgen_write
    ${CMAKE_CURRENT_SOURCE_DIR}/fabric_data_movement/addrgen_write/test_main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fabric_data_movement/addrgen_write/unicast_runner.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fabric_data_movement/addrgen_write/multicast_runner.cpp
)

target_link_libraries(
    test_addrgen_write
    PRIVATE
        tt_metal
        gtest
        test_common_libs
)

add_dependencies(test_addrgen_write tt_metal)

target_include_directories(
    test_addrgen_write
    PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${PROJECT_BINARY_DIR}/tt_metal/third_party/umd/device/api
        ${PROJECT_BINARY_DIR}/tt_metal/third_party/umd/device/generated
)

set_target_properties(
    test_addrgen_write
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# ---- Test: bandwidth telemetry validation ----
add_executable(
    test_bandwidth_telemetry_validation
    ${CMAKE_CURRENT_SOURCE_DIR}/test_bandwidth_telemetry_validation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/collectives/unicast/run_unicast_once.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/collectives/common/perf_helpers.cpp
)

target_link_libraries(
    test_bandwidth_telemetry_validation
    PRIVATE
        tt_metal
        gtest
        test_common_libs
)

add_dependencies(test_bandwidth_telemetry_validation tt_metal)

target_include_directories(
    test_bandwidth_telemetry_validation
    PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${PROJECT_BINARY_DIR}/tt_metal/third_party/umd/device/api
        ${PROJECT_BINARY_DIR}/tt_metal/third_party/umd/device/generated
)

set_target_properties(
    test_bandwidth_telemetry_validation
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# Yukon router on the Quasar TT-sim (skips without TT_METAL_SIMULATOR).
# PullAllGather3Modules drives the pull all-gather's own program builder (tt-metalium only, shared with the ttnn
# factory), so its source is compiled in here rather than linking ttnn.
add_executable(
    test_yukon_router_sim
    ${CMAKE_CURRENT_SOURCE_DIR}/yukon/test_yukon_router_sim.cpp
    ${PROJECT_SOURCE_DIR}/ttnn/cpp/ttnn/operations/ccl/pull_all_gather/device/pull_all_gather_program.cpp
)
target_link_libraries(
    test_yukon_router_sim
    PRIVATE
        tt_metal
        test_common_libs
)
target_include_directories(
    test_yukon_router_sim
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)
set_target_properties(
    test_yukon_router_sim
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# Host-only Yukon router logic tests (no device).
add_executable(test_yukon_router_logic ${CMAKE_CURRENT_SOURCE_DIR}/yukon/test_yukon_router_logic.cpp)
target_link_libraries(
    test_yukon_router_logic
    PRIVATE
        tt_metal
        test_common_libs
)
target_include_directories(
    test_yukon_router_logic
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)
set_target_properties(
    test_yukon_router_logic
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)
