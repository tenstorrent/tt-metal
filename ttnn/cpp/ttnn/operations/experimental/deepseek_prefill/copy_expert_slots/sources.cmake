# Source files for ttnn_op_experimental_deepseek_prefill_copy_expert_slots.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_COPY_EXPERT_SLOTS_API_HEADERS copy_expert_slots.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_COPY_EXPERT_SLOTS_SRCS
    device/copy_expert_slots_device_operation.cpp
    device/copy_expert_slots_program_factory.cpp
    copy_expert_slots.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/copy_expert_slots/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_COPY_EXPERT_SLOTS_NANOBIND_SRCS copy_expert_slots_nanobind.cpp)
