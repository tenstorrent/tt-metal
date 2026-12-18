# Include source file lists (module owners maintain sources.cmake)
include(sources.cmake)

# The profiler counter options only construct RunTimeOptions and call pure helpers, so they need no device or JIT build.
add_executable(unit_tests_profiler_options ${UNIT_TESTS_PROFILER_OPTIONS_SRC})
TT_ENABLE_UNITY_BUILD(unit_tests_profiler_options)
tt_reuse_precompile_headers(unit_tests_profiler_options metal_test_pch)

target_link_libraries(unit_tests_profiler_options PUBLIC test_metal_common_libs)

target_include_directories(
    unit_tests_profiler_options
    PRIVATE
        "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
        ${PROJECT_SOURCE_DIR}/tests
        ${CMAKE_CURRENT_SOURCE_DIR}/..
)

set_target_properties(
    unit_tests_profiler_options
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/tt_metal
)
