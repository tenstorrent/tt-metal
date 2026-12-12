# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

# MPI transport tests (README.md): layer 1 is MPI alone, layer 2 is tt-metal's DistributedContext under tt-run.
if(ENABLE_DISTRIBUTED)
    add_executable(mpi_transport_raw_tests test_mpi_transport_raw.cpp)
    target_include_directories(mpi_transport_raw_tests PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(
        mpi_transport_raw_tests
        PRIVATE
            gtest
            OpenMPI::MPI
    )

    add_executable(mpi_transport_distributed_context_tests test_mpi_transport_distributed_context.cpp)
    target_link_libraries(mpi_transport_distributed_context_tests PRIVATE test_metal_common_libs)
    target_include_directories(
        mpi_transport_distributed_context_tests
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
            ${PROJECT_SOURCE_DIR}/tests
    )

    set_target_properties(
        mpi_transport_raw_tests
        mpi_transport_distributed_context_tests
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/multihost
    )
endif()
