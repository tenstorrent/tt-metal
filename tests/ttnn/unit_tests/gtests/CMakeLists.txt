set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/test/ttnn)

# TTNN test PCH: TTNN::PCHFull's content plus gtest/gmock and the heavy tensor/distributed
# headers every ttnn gtest TU parses. Compiled once, reused by the test targets below.
add_library(ttnn_test_pch STATIC)
add_library(TTNN::TestPCH ALIAS ttnn_test_pch)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ttnn_test_pch.cpp CONTENT "/*dummy ttnn test pch file*/\n")
target_sources(ttnn_test_pch PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/ttnn_test_pch.cpp)
target_precompile_headers(
    ttnn_test_pch
    PUBLIC
        <fmt/core.h>
        <fmt/format.h>
        <nlohmann/json.hpp>
        <algorithm>
        <cstddef>
        <cstdint>
        <functional>
        <map>
        <memory>
        <optional>
        <tuple>
        <unordered_map>
        <variant>
        <vector>
        <gtest/gtest.h>
        <gmock/gmock.h>
        <tt-metalium/workload/legacy/host_api.hpp>
        <tt-metalium/execution/distributed.hpp>
        <ttnn/device_operation.hpp>
        <ttnn/operation.hpp>
        <ttnn/tensor/tensor.hpp>
        <ttnn/types.hpp>
)
target_link_libraries(
    ttnn_test_pch
    PUBLIC
        test_common_libs
        TTNN::CPP
)
if(COMMAND tt_configure_ccache_for_pch)
    tt_configure_ccache_for_pch(ttnn_test_pch)
endif()

add_library(test_common_utils STATIC)
# PRIVATE so consumers that link `test_common_utils` do not also recompile this
# source file into their own OBJECT library (which would produce duplicate
# symbols when the final executable links both the OBJECT library and this
# static lib).
target_sources(test_common_utils PRIVATE common_test_utils.cpp)
target_link_libraries(
    test_common_utils
    PRIVATE
        test_common_libs
        TTNN::CPP
)
tt_reuse_precompile_headers(test_common_utils TTNN::TestPCH)

function(setup_ttnn_test_target target_name)
    target_link_libraries(
        ${target_name}
        PUBLIC
            test_common_libs
            TTNN::CPP
    )
    target_include_directories(
        ${target_name}
        PRIVATE
            ${PROJECT_SOURCE_DIR}/tests
            ${CMAKE_CURRENT_SOURCE_DIR}
    )
    tt_reuse_precompile_headers(${target_name} TTNN::TestPCH)
endfunction()

# unit_tests_ttnn

# Include source file lists (module owners maintain sources.cmake)
include(sources.cmake)

add_library(unit_tests_ttnn_smoke OBJECT)
add_library(TTNN::Test::Smoke ALIAS unit_tests_ttnn_smoke)
TT_ENABLE_UNITY_BUILD(unit_tests_ttnn_smoke)
target_sources(unit_tests_ttnn_smoke PRIVATE ${UNIT_TESTS_TTNN_SMOKE_SOURCES})
target_include_directories(
    unit_tests_ttnn_smoke
    PRIVATE
        ${PROJECT_SOURCE_DIR}/tests
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    unit_tests_ttnn_smoke
    PRIVATE
        test_common_libs
        test_common_utils
        TTNN::CPP
)
tt_reuse_precompile_headers(unit_tests_ttnn_smoke TTNN::TestPCH)

add_library(unit_tests_ttnn_basic OBJECT)
add_library(TTNN::Test::Basic ALIAS unit_tests_ttnn_basic)
TT_ENABLE_UNITY_BUILD(unit_tests_ttnn_basic)
target_sources(unit_tests_ttnn_basic PRIVATE ${UNIT_TESTS_TTNN_BASIC_SOURCES})
target_include_directories(unit_tests_ttnn_basic PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(
    unit_tests_ttnn_basic
    PRIVATE
        test_common_libs
        test_common_utils
        TTNN::CPP
)
tt_reuse_precompile_headers(unit_tests_ttnn_basic TTNN::TestPCH)

add_library(unit_tests_ttnn_kernel_lib OBJECT)
add_library(TTNN::Test::KernelLib ALIAS unit_tests_ttnn_kernel_lib)
TT_ENABLE_UNITY_BUILD(unit_tests_ttnn_kernel_lib)
target_sources(unit_tests_ttnn_kernel_lib PRIVATE ${UNIT_TESTS_TTNN_KERNEL_LIB_SOURCES})
target_include_directories(unit_tests_ttnn_kernel_lib PRIVATE ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(
    unit_tests_ttnn_kernel_lib
    PRIVATE
        test_common_libs
        test_common_utils
        TTNN::CPP
)
tt_reuse_precompile_headers(unit_tests_ttnn_kernel_lib TTNN::TestPCH)

add_executable(unit_tests_ttnn)
target_link_libraries(
    unit_tests_ttnn
    PRIVATE
        TTNN::Test::Smoke
        TTNN::Test::Basic
        TTNN::Test::KernelLib
)

# unit_tests_ttnn_ccl

add_library(unit_tests_ttnn_ccl_lib OBJECT)
add_library(TTNN::Test::CCL ALIAS unit_tests_ttnn_ccl_lib)
target_sources(unit_tests_ttnn_ccl_lib PRIVATE ${UNIT_TESTS_TTNN_CCL_SOURCES})
target_include_directories(unit_tests_ttnn_ccl_lib PUBLIC ${PROJECT_SOURCE_DIR}/tests)
target_link_libraries(
    unit_tests_ttnn_ccl_lib
    PUBLIC
        test_common_libs
        TTNN::CPP
)
tt_reuse_precompile_headers(unit_tests_ttnn_ccl_lib TTNN::TestPCH)

add_executable(unit_tests_ttnn_ccl)
target_link_libraries(unit_tests_ttnn_ccl PRIVATE TTNN::Test::CCL)

# unit_tests_ttnn_ccl_ops

add_library(unit_tests_ttnn_ccl_ops_lib OBJECT)
add_library(TTNN::Test::CCL::Ops ALIAS unit_tests_ttnn_ccl_ops_lib)
target_sources(unit_tests_ttnn_ccl_ops_lib PRIVATE ${UNIT_TESTS_TTNN_CCL_OPS_SOURCES})
target_include_directories(
    unit_tests_ttnn_ccl_ops_lib
    PUBLIC
        ${PROJECT_SOURCE_DIR}/tests
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    unit_tests_ttnn_ccl_ops_lib
    PUBLIC
        test_common_libs
        TTNN::CPP
)
tt_reuse_precompile_headers(unit_tests_ttnn_ccl_ops_lib TTNN::TestPCH)

add_executable(unit_tests_ttnn_ccl_ops)
target_link_libraries(unit_tests_ttnn_ccl_ops PRIVATE TTNN::Test::CCL::Ops)

# unit_tests_ttnn_ccl_multi_tensor

add_executable(unit_tests_ttnn_ccl_multi_tensor)
target_sources(unit_tests_ttnn_ccl_multi_tensor PRIVATE ${UNIT_TESTS_TTNN_CCL_MULTI_TENSOR_SOURCES})
setup_ttnn_test_target(unit_tests_ttnn_ccl_multi_tensor)

# unit_tests_ttnn_accessor

add_executable(unit_tests_ttnn_accessor)
target_sources(unit_tests_ttnn_accessor PRIVATE ${UNIT_TESTS_TTNN_ACCESSOR_SOURCES})
# needs access to "compile_time_args.h"
target_link_libraries(unit_tests_ttnn_accessor PRIVATE Metalium::Metal::Hardware)
setup_ttnn_test_target(unit_tests_ttnn_accessor)

# unit_tests_ttnn_tensor

add_library(unit_tests_ttnn_tensor_lib OBJECT)
add_library(TTNN::Test::Basic::Tensor ALIAS unit_tests_ttnn_tensor_lib)
target_sources(unit_tests_ttnn_tensor_lib PRIVATE ${UNIT_TESTS_TTNN_TENSOR_SOURCES})
setup_ttnn_test_target(unit_tests_ttnn_tensor_lib)
target_link_libraries(unit_tests_ttnn_tensor_lib PRIVATE xtensor)

add_executable(unit_tests_ttnn_tensor)
target_link_libraries(unit_tests_ttnn_tensor PRIVATE TTNN::Test::Basic::Tensor)

# test_ccl_multi_cq_multi_device

add_executable(test_ccl_multi_cq_multi_device)
target_sources(test_ccl_multi_cq_multi_device PRIVATE ${TEST_CCL_MULTI_CQ_MULTI_DEVICE_SOURCES})
setup_ttnn_test_target(test_ccl_multi_cq_multi_device)
target_link_libraries(
    test_ccl_multi_cq_multi_device
    PRIVATE
        Boost::asio
        test_common_utils
)

# unit_tests_ttnn_emitc

add_executable(unit_tests_ttnn_emitc)
target_sources(unit_tests_ttnn_emitc PRIVATE ${UNIT_TESTS_TTNN_EMITC_SOURCES})
setup_ttnn_test_target(unit_tests_ttnn_emitc)

if(TT_METAL_USE_EMULE)
    target_link_options(unit_tests_ttnn PRIVATE -rdynamic)
endif()

# unit_tests_ttnn_mock_allocator

add_executable(unit_tests_ttnn_mock_allocator)
target_sources(unit_tests_ttnn_mock_allocator PRIVATE ${UNIT_TESTS_TTNN_MOCK_ALLOCATOR_SOURCES})
setup_ttnn_test_target(unit_tests_ttnn_mock_allocator)

# unit_tests_ttnn_command_list_ladder

# The replay half of the ladder. It links Metalium and gtest but not TTNN, and reuses no TTNN precompiled header, so
# it cannot come to depend on TTNN. That is all this enforces: the replay sources can still reach the record-half
# helpers declared in seam.hpp and allocate from the device directly.
add_library(command_list_ladder_replay STATIC)
target_sources(command_list_ladder_replay PRIVATE ${COMMAND_LIST_LADDER_REPLAY_SOURCES})
target_link_libraries(command_list_ladder_replay PUBLIC test_common_libs)

add_executable(unit_tests_ttnn_command_list_ladder)
target_sources(unit_tests_ttnn_command_list_ladder PRIVATE ${UNIT_TESTS_TTNN_COMMAND_LIST_LADDER_SOURCES})
setup_ttnn_test_target(unit_tests_ttnn_command_list_ladder)
target_link_libraries(unit_tests_ttnn_command_list_ladder PRIVATE command_list_ladder_replay)
# The record halves of the Metal rungs use Metalium only: keep the TTNN headers of the precompiled header out of them.
set_source_files_properties(
    command_list_ladder/metal_programs.cpp
    command_list_ladder/record_metal.cpp
    PROPERTIES
        SKIP_PRECOMPILE_HEADERS
            ON
)

add_subdirectory(multiprocess)
add_subdirectory(udm)
