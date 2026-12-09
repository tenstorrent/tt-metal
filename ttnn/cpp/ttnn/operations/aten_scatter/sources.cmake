# Source files for ttnn_op_aten_scatter.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_SCATTER_API_HEADERS aten_scatter.hpp)

set(TTNN_OP_ATEN_SCATTER_SRCS
    aten_scatter.cpp
    device/aten_scatter_device_operation.cpp
    device/aten_scatter_program_factory.cpp
    device/aten_scatter_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_scatter/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_SCATTER_NANOBIND_SRCS aten_scatter_nanobind.cpp)
