# Source files for ttnn_op_aten_compare.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_COMPARE_API_HEADERS aten_compare.hpp)

set(TTNN_OP_ATEN_COMPARE_SRCS
    aten_compare.cpp
    device/aten_compare_device_operation.cpp
    device/aten_compare_program_factory.cpp
    device/aten_compare_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_compare/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_COMPARE_NANOBIND_SRCS aten_compare_nanobind.cpp)
