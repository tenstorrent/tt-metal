# Source files for ttnn_op_experimental_deepseek_prefill_move_expert_slot.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_MOVE_EXPERT_SLOT_API_HEADERS move_expert_slot.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_MOVE_EXPERT_SLOT_SRCS
    device/move_expert_slot_device_operation.cpp
    device/move_expert_slot_program_factory.cpp
    move_expert_slot.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/move_expert_slot/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_MOVE_EXPERT_SLOT_NANOBIND_SRCS move_expert_slot_nanobind.cpp)
