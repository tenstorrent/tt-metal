include(sources.cmake)

add_library(ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn ${LIB_TYPE})
add_library(
    TTNN::Ops::Experimental::DeepSeekPrefill::PerCoreRoutedExpertFfn
    ALIAS ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn
)

tt_reuse_precompile_headers(ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn TT::CommonPCH)
TT_ENABLE_UNITY_BUILD(ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn)

set_target_properties(
    ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn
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
    ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn
    PUBLIC
        FILE_SET api
        TYPE HEADERS
        BASE_DIRS ${FixmeOpAPIDir}
        FILES ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_PER_CORE_ROUTED_EXPERT_FFN_API_HEADERS}
        FILE_SET kernels
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES ${kernels}
    PRIVATE
        device/per_core_routed_expert_ffn_device_operation.cpp
        device/moe_routing_device_operation.cpp
        device/moe_routing_index_all_gather_device_operation.cpp
        device/moe_routed_combine_reduce_scatter_device_operation.cpp
        device/per_core_routed_expert_ffn_program_factory.cpp
        moe_routing.cpp
        per_core_routed_expert_ffn.cpp
)

target_link_libraries(
    ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn
    PRIVATE
        TT::Metalium
    PUBLIC
        TTNN::Core
)

install(
    TARGETS
        ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn
    FILE_SET
    kernels
        DESTINATION
            ${CMAKE_INSTALL_LIBEXECDIR}/tt-metalium/ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/per_core_routed_expert_ffn
        COMPONENT ttnn-runtime
)

install(
    TARGETS
        ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn
    FILE_SET
    api
        COMPONENT ttnn-dev
    LIBRARY
        COMPONENT tar
)

if(TARGET ttnn)
    target_sources(ttnn PRIVATE ${TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_PER_CORE_ROUTED_EXPERT_FFN_NANOBIND_SRCS})
endif()
