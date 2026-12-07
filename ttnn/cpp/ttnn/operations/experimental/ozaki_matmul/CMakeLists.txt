# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

include(sources.cmake)

add_library(ttnn_op_experimental_ozaki_matmul ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::OzakiMatmul ALIAS ttnn_op_experimental_ozaki_matmul)

tt_reuse_precompile_headers(ttnn_op_experimental_ozaki_matmul TT::CommonPCH)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_ozaki_matmul)

set_target_properties(
    ttnn_op_experimental_ozaki_matmul
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(
    GLOB_RECURSE kernels
    device/kernels/*.cpp
    device/kernels/*.hpp
)

target_sources(
    ttnn_op_experimental_ozaki_matmul
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_OZAKI_MATMUL_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_OZAKI_MATMUL_SRCS}
)

target_link_libraries(ttnn_op_experimental_ozaki_matmul PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_experimental_ozaki_matmul
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/ozaki_matmul
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_experimental_ozaki_matmul FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_OZAKI_MATMUL_NANOBIND_SRCS})
endif()
