# Source files for ttnn_op_aten_unary.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_UNARY_API_HEADERS aten_unary.hpp)

set(TTNN_OP_ATEN_UNARY_SRCS
    aten_unary.cpp
    device/aten_unary_device_operation.cpp
    device/aten_unary_program_factory.cpp
    device/aten_unary_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_unary/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_UNARY_NANOBIND_SRCS aten_unary_nanobind.cpp)
