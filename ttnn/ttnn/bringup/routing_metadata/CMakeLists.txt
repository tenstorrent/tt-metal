# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

include(sources.cmake)

add_library(ttnn_op_bringup_routing_metadata ${LIB_TYPE})
add_library(
    TTNN::Ops::Bringup::RoutingMetadata
    ALIAS ttnn_op_bringup_routing_metadata
)

tt_reuse_precompile_headers(ttnn_op_bringup_routing_metadata TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_bringup_routing_metadata)
target_include_directories(ttnn_op_bringup_routing_metadata PRIVATE ${FixmeOpAPIDir})

set_target_properties(
    ttnn_op_bringup_routing_metadata
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(GLOB_RECURSE kernels device/kernels/*)

target_sources(
    ttnn_op_bringup_routing_metadata
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${TTNN_OP_BRINGUP_ROUTING_METADATA_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_BRINGUP_ROUTING_METADATA_SRCS}
)

target_link_libraries(
    ttnn_op_bringup_routing_metadata
    PRIVATE
        TT::Metalium
    PUBLIC
        TTNN::Core
)

install(
    TARGETS
        ttnn_op_bringup_routing_metadata
    FILE_SET
    kernels
        DESTINATION
            ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/ttnn/bringup/routing_metadata
        COMPONENT ttnn-runtime
)

install(
    TARGETS
        ttnn_op_bringup_routing_metadata
    FILE_SET
    api
        COMPONENT ttnn-dev
    LIBRARY
        COMPONENT tar
)

# The Python binding source joins the shared `ttnn` module target, which exists only when
# WITH_PYTHON_BINDINGS is on.
if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_BRINGUP_ROUTING_METADATA_NANOBIND_SRCS})
endif()
