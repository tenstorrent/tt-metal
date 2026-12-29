# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

include(sources.cmake)

add_library(ttnn_op_experimental_deepseek_prefill_two_bank_index ${LIB_TYPE})
add_library(
    TTNN::Ops::Experimental::DeepSeekPrefill::TwoBankIndex
    ALIAS ttnn_op_experimental_deepseek_prefill_two_bank_index
)

tt_reuse_precompile_headers(ttnn_op_experimental_deepseek_prefill_two_bank_index TTNN::PCHFull)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_deepseek_prefill_two_bank_index)

set_target_properties(
    ttnn_op_experimental_deepseek_prefill_two_bank_index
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
    ttnn_op_experimental_deepseek_prefill_two_bank_index
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_TWO_BANK_INDEX_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_TWO_BANK_INDEX_SRCS}
)

target_link_libraries(ttnn_op_experimental_deepseek_prefill_two_bank_index PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_experimental_deepseek_prefill_two_bank_index
    FILE_SET
    kernels
        DESTINATION
            ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/two_bank_index
        COMPONENT ttnn-runtime
    FILE_SET
    api
        COMPONENT ttnn-dev
    LIBRARY
        COMPONENT tar
)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_TWO_BANK_INDEX_NANOBIND_SRCS})
endif()
