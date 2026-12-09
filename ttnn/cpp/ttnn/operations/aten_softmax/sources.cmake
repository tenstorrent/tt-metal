# Source files for ttnn_op_aten_softmax.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_SOFTMAX_API_HEADERS aten_softmax.hpp)

set(TTNN_OP_ATEN_SOFTMAX_SRCS
    aten_softmax.cpp
    device/aten_softmax_device_operation.cpp
    device/aten_softmax_program_factory.cpp
    device/aten_softmax_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_softmax/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_SOFTMAX_NANOBIND_SRCS aten_softmax_nanobind.cpp)
