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
        # FSD proto (tt::scaleout_tools::fsd::proto) constructed directly by test_physical_descriptor_builder.cpp;
        # those symbols are hidden in libtt_metal.so (see tools/scaleout/CMakeLists.txt), so link explicitly.
        TT::ScaleoutTools
        test_common_libs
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
    SYSTEM
    PRIVATE
        # physical_descriptor_builder test includes the generated FSD + PSD proto headers
        ${Metalium_BINARY_DIR}/tools/scaleout # protobuf/factory_system_descriptor.pb.h
        "$<TARGET_PROPERTY:fabric,BINARY_DIR>" # protobuf/physical_system_descriptor.pb.h
)

# The physical_descriptor_builder test includes generated FSD/PSD proto headers.
add_dependencies(
    fabric_unit_tests
    scaleout_generated_protos
    fabric_generated_protos
)

set_target_properties(
    fabric_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# The fabric visualizer's common code's tests. The code they test is its own libraries, so they link no tt_metal and
# skip the shared test PCH.
add_executable(fabric_visualizer_common_unit_tests ${FABRIC_VISUALIZER_COMMON_UNIT_TESTS_SRC})

target_link_libraries(
    fabric_visualizer_common_unit_tests
    PRIVATE
        fabric_visualizer_common
        gmock_main
)

set_target_properties(
    fabric_visualizer_common_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# Fabric capture's device-free tests. test_common_libs gives them tt_metal's include directories, which the manifest's
# model headers need.
add_executable(fabric_capture_unit_tests ${FABRIC_CAPTURE_UNIT_TESTS_SRC})

target_link_libraries(
    fabric_capture_unit_tests
    PRIVATE
        fabric_capture_core
        test_common_libs
)

set_target_properties(
    fabric_capture_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# Fabric decode's device-free tests. Like capture's, they take tt_metal's include directories from test_common_libs.
add_executable(fabric_decode_unit_tests ${FABRIC_DECODE_UNIT_TESTS_SRC})

target_link_libraries(
    fabric_decode_unit_tests
    PRIVATE
        fabric_decode_core
        test_common_libs
)

set_target_properties(
    fabric_decode_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

add_executable(fabric_manifest_unit_tests ${FABRIC_MANIFEST_UNIT_TESTS_SRC})

target_link_libraries(
    fabric_manifest_unit_tests
    PRIVATE
        fabric_visualizer_common
        tt_metal
        test_common_libs
)

target_include_directories(
    fabric_manifest_unit_tests
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
)

set_target_properties(
    fabric_manifest_unit_tests
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# The fabric visualizer's device fixtures, in their own binary. They run on whatever cluster the process finds: the
# visualizer's run script points them at mock clusters, and no hardware CI job runs this binary.
add_executable(fabric_visualizer_device_tests ${FABRIC_VISUALIZER_DEVICE_TESTS_SRC})

target_link_libraries(
    fabric_visualizer_device_tests
    PRIVATE
        fabric_visualizer_common
        tt_metal
        test_common_libs
        # Capture's checks run capture on each fixture's manifest, and find the chips through capture's UMD code.
        fabric_capture_umd
)

target_include_directories(
    fabric_visualizer_device_tests
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)

set_target_properties(
    fabric_visualizer_device_tests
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
)

target_include_directories(
    test_physical_discovery
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tt_metal
        ${CMAKE_CURRENT_SOURCE_DIR}/common
)

# yaml-cpp is a static library that is already inside libtt_metal.so / libtt-umd.so (both linked here) and exported
# from them. Linking it again would embed a second copy in this executable, which ASan reports as an ODR violation, so
# take only its headers. (The same applies to spdlog, which this target does not use directly.)
target_include_directories(
    test_physical_discovery
    SYSTEM
    PRIVATE
        $<TARGET_PROPERTY:yaml-cpp::yaml-cpp,INTERFACE_INCLUDE_DIRECTORIES>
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
    ${CMAKE_CURRENT_SOURCE_DIR}/test_infra/tt_fabric_test_host_rdma.cpp
)

add_executable(test_tt_fabric ${TEST_TT_FABRIC_SOURCES})

# Previously (#48783) this target deliberately took TT::ScaleoutTools headers WITHOUT linking it,
# because scaleout_tools' protobuf symbols were exported from libtt_metal.so: linking a second copy
# meant both copies shared one exported descriptor_table_* object, so whichever module initialised
# first consumed its call_once flag and registered the file into only its own descriptor pool,
# tripping a libprotobuf fatal ("CHECK failed: file != nullptr") on the Torus paths. Now that those
# symbols are hidden (see tools/scaleout/CMakeLists.txt) nothing is shared, each module resolves to
# its own copy and its own pool, and linking normally is both safe and required -- the symbols are
# no longer available from libtt_metal.so.
target_link_libraries(
    test_tt_fabric
    PRIVATE
        TT::ScaleoutTools
        tt_metal
        test_common_libs
)

# Redundant with the link above for the include path itself, but kept so these headers stay marked
# SYSTEM (link-propagated interface directories are not) and do not raise warnings here.
# (yaml-cpp is deliberately not linked into this target: it is already inside libtt_metal.so / libtt-umd.so, and a
# second copy is an ODR violation under ASan. Its headers arrive through TT::ScaleoutTools.)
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

# Functional tests against the host RDMA services a running model published (_host_rdma_services.py).
add_executable(host_rdma_driver ${CMAKE_CURRENT_SOURCE_DIR}/host_rdma_driver/host_rdma_driver.cpp)
target_link_libraries(
    host_rdma_driver
    PRIVATE
        tt_metal
        test_common_libs
        protobuf::libprotobuf
)
target_include_directories(
    host_rdma_driver
    PRIVATE
        ${UMD_HOME}
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/tt_metal
    SYSTEM
    PRIVATE
        ${PROJECT_BINARY_DIR}/tt_metal/impl/internal/disaggregation # protobuf/kv_chunk_address_table.pb.h
)
set_target_properties(
    host_rdma_driver
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal/tt_fabric
)

# Reuse the shared test PCH (gtest + heavy tt-metalium headers) for all targets in this dir.
foreach(
    _fabric_test_target
    IN
    ITEMS
        fabric_unit_tests
        fabric_manifest_unit_tests
        fabric_visualizer_device_tests
        test_physical_discovery
        test_system_health_smoke
        test_fabric_smoke
        test_tt_fabric
        bench_unicast
        test_addrgen_write
        test_bandwidth_telemetry_validation
        host_rdma_driver
)
    tt_reuse_precompile_headers(${_fabric_test_target} metal_test_pch)
endforeach()
