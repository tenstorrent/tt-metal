# Include source file lists (module owners maintain sources.cmake)
include(sources.cmake)

add_executable(
    fabric_unit_tests
    ${UNIT_TESTS_FABRIC_SRC}
)

target_link_libraries(
    fabric_unit_tests
    PRIVATE
        tt_metal
        # FSD proto (tt::scaleout_tools::fsd::proto) constructed directly by test_physical_descriptor_builder.cpp;
        # those symbols are hidden in libtt_metal.so (see tools/scaleout/CMakeLists.txt), so link explicitly.
        TT::ScaleoutTools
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

# Reuse the shared test PCH (gtest + heavy tt-metalium headers) for all targets in this dir.
foreach(
    _fabric_test_target
    IN
    ITEMS
        fabric_unit_tests
        test_physical_discovery
        test_system_health_smoke
)
    tt_reuse_precompile_headers(${_fabric_test_target} metal_test_pch)
endforeach()
