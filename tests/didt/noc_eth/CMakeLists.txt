add_executable(
    unit_tests_didt_noc_eth
    test_noc_eth.cpp
    didt_args.cpp
    didt_report.cpp
    noc_plan.cpp
    noc_report.cpp
    noc_run.cpp
    aiclk_control.cpp
    vf_sweep.cpp
    ethernet_cores.cpp
    noc_test_endpoints.cpp
)
tt_reuse_precompile_headers(unit_tests_didt_noc_eth metal_test_pch)

target_link_libraries(
    unit_tests_didt_noc_eth
    PUBLIC
        Metalium::Metal
        test_common_libs
)

target_include_directories(
    unit_tests_didt_noc_eth
    PRIVATE
        "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
        ${PROJECT_SOURCE_DIR}/tests
        ${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/common
        ${CMAKE_CURRENT_SOURCE_DIR}
)

set_target_properties(
    unit_tests_didt_noc_eth
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
            ${PROJECT_BINARY_DIR}/test/didt
)
