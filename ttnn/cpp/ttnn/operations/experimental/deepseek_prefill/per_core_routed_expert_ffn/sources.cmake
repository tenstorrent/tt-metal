# Source files for ttnn_op_experimental_deepseek_prefill_per_core_routed_expert_ffn.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_PER_CORE_ROUTED_EXPERT_FFN_API_HEADERS
    moe_routing.hpp
    per_core_routed_expert_ffn.hpp
)

# Registered on the shared `ttnn` Python module target from CMakeLists.txt (the `if(TARGET ttnn)` block there).
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_PER_CORE_ROUTED_EXPERT_FFN_NANOBIND_SRCS
    per_core_routed_expert_ffn_nanobind.cpp
)
