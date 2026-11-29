include(sources.cmake)

add_library(ttnn_op_experimental_deepseek_ring_fixup ${LIB_TYPE})
add_library(TTNN::Ops::Experimental::DeepSeek::RingFixup ALIAS ttnn_op_experimental_deepseek_ring_fixup)

tt_reuse_precompile_headers(ttnn_op_experimental_deepseek_ring_fixup TT::CommonPCH)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_deepseek_ring_fixup)

set_target_properties(
    ttnn_op_experimental_deepseek_ring_fixup
    PROPERTIES
        INTERFACE_HEADER_SETS_TO_VERIFY
            api
)

file(GLOB_RECURSE kernels device/kernels/*)

target_sources(
    ttnn_op_experimental_deepseek_ring_fixup
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_RING_FIXUP_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_RING_FIXUP_SRCS}
)

target_link_libraries(ttnn_op_experimental_deepseek_ring_fixup PRIVATE TT::Metalium PUBLIC TTNN::Core)

install(
    TARGETS
        ttnn_op_experimental_deepseek_ring_fixup
    FILE_SET
    kernels
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/deepseek/ring_fixup
        COMPONENT ttnn-runtime
)

install(TARGETS ttnn_op_experimental_deepseek_ring_fixup FILE_SET api COMPONENT ttnn-dev LIBRARY COMPONENT tar)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_RING_FIXUP_NANOBIND_SRCS})
endif()
