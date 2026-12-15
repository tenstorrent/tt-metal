# Sources of moe_block/per_core_routed_expert (the per-core MoE ops: the per-core routed experts and the router, row
# packing, routing index and combine around them). Kernels under device/kernels/ are picked up by ../CMakeLists.txt.
list(
    APPEND
    TTNN_OP_EXPERIMENTAL_MOE_BLOCK_API_HEADERS
    ${CMAKE_CURRENT_LIST_DIR}/moe_routing.hpp
    ${CMAKE_CURRENT_LIST_DIR}/per_core_routed_expert_ffn.hpp
    ${CMAKE_CURRENT_LIST_DIR}/device/per_core_routed_expert_ffn_types.hpp
    ${CMAKE_CURRENT_LIST_DIR}/../../deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_types.hpp
)
list(
    APPEND
    TTNN_OP_EXPERIMENTAL_MOE_BLOCK_SRCS
    ${CMAKE_CURRENT_LIST_DIR}/moe_routing.cpp
    ${CMAKE_CURRENT_LIST_DIR}/per_core_routed_expert_ffn.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/moe_routing_device_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/moe_routing_index_all_gather_device_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/moe_experts_all_gather_device_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/moe_router_scores_all_gather_device_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/moe_routed_combine_reduce_scatter_device_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/per_core_routed_expert_ffn_device_operation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/device/per_core_routed_expert_ffn_program_factory.cpp
)
list(
    APPEND
    TTNN_OP_EXPERIMENTAL_MOE_BLOCK_NANOBIND_SRCS
    ${CMAKE_CURRENT_LIST_DIR}/per_core_routed_expert_ffn_nanobind.cpp
)
