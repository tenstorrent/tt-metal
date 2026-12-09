# Source files for ttnn_op_aten_conv2d.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_CONV2D_API_HEADERS aten_conv2d.hpp)

set(TTNN_OP_ATEN_CONV2D_SRCS
    aten_conv2d.cpp
    device/aten_conv2d_device_operation.cpp
    device/aten_conv2d_program_factory.cpp
    device/aten_conv2d_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_conv2d/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_CONV2D_NANOBIND_SRCS aten_conv2d_nanobind.cpp)
