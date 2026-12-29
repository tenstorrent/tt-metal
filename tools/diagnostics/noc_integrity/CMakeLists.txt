# NOC data integrity screens, one gtest binary the didt runner launches as its nd:noc-from-* steps:
# build/tools/diagnostics/noc_integrity/noc_integrity. Built with every build, tests on or off: googletest comes from
# third_party in every configure. Like run_cluster_validation, it reaches Metal's private headers (MetalContext,
# Cluster, MeshDeviceImpl) through the library's own include directories.
find_package(Threads REQUIRED)

add_executable(
    noc_integrity
    noc_integrity.cpp
    noc_schedule_test.cpp
    noc_plan.cpp
    noc_run.cpp
    noc_report.cpp
    noc_schedule.cpp
    ethernet_cores.cpp
    noc_test_endpoints.cpp
    didt_args.cpp
    didt_report.cpp
    aiclk_control.cpp
    vf_sweep.cpp
)

target_include_directories(
    noc_integrity
    PRIVATE
        "$<TARGET_PROPERTY:TT::Metalium,INCLUDE_DIRECTORIES>"
        ${CMAKE_CURRENT_SOURCE_DIR}
        # The device kernel's ABI (noc_integrity_types.hpp), next to the kernel, which the JIT builds from the tree
        ${PROJECT_SOURCE_DIR}/tests/tt_metal/tt_metal/deployment/kernels
)

target_link_libraries(
    noc_integrity
    PRIVATE
        TT::Metalium
        gtest_main
        Threads::Threads
)
