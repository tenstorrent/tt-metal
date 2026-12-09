# Source files for ttnn_op_aten_binary.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_BINARY_API_HEADERS aten_binary.hpp)

set(TTNN_OP_ATEN_BINARY_SRCS
    aten_binary.cpp
    device/aten_binary_device_operation.cpp
    device/aten_binary_program_factory.cpp
    device/aten_binary_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_binary/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_BINARY_NANOBIND_SRCS aten_binary_nanobind.cpp)
