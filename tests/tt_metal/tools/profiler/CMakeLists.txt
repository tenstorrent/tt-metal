set(PROFILER_TEST_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/test_full_buffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_conditional_zones.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_timestamped_events.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_active_eth_slow_dispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_riscv_pmc_more_cores.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_streaming_profiler_decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_streaming_profiler_fetch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_sync_events.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_noc_event_ring_overrun.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_riscv_pmc.cpp
)

foreach(TEST_SRC ${PROFILER_TEST_SRCS})
    get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
    set(TEST_TARGET profiler_${TEST_NAME})

    add_executable(${TEST_TARGET} ${TEST_SRC})
    target_link_libraries(${TEST_TARGET} PRIVATE tt_metal)

    target_include_directories(
        ${TEST_TARGET}
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
            ${CMAKE_CURRENT_SOURCE_DIR}
    )

    set_target_properties(
        ${TEST_TARGET}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/tools/profiler
            OUTPUT_NAME
                ${TEST_NAME}
    )
endforeach()

if(ENABLE_TRACY)
    add_executable(profiler_test_streaming_profiler_tracy_clock test_streaming_profiler_tracy_clock.cpp)
    target_link_libraries(
        profiler_test_streaming_profiler_tracy_clock
        PRIVATE
            tt_metal
            Tracy::TracyClient
            gtest_main
    )
    target_include_directories(
        profiler_test_streaming_profiler_tracy_clock
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
    )
    set_target_properties(
        profiler_test_streaming_profiler_tracy_clock
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/tools/profiler
            OUTPUT_NAME
                test_streaming_profiler_tracy_clock
    )
    add_dependencies(metal_tests profiler_test_streaming_profiler_tracy_clock)
endif()
