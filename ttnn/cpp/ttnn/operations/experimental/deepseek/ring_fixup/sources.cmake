# Source files for ttnn_op_experimental_deepseek_ring_fixup.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_RING_FIXUP_API_HEADERS ring_fixup.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_RING_FIXUP_SRCS
    ring_fixup.cpp
    device/ring_fixup_device_operation.cpp
    device/ring_fixup_program_factory.cpp
)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_RING_FIXUP_NANOBIND_SRCS ring_fixup_nanobind.cpp)
