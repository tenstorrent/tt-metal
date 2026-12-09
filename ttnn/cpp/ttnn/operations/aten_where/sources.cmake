# Source files for ttnn_op_aten_where.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_WHERE_API_HEADERS aten_where.hpp)

set(TTNN_OP_ATEN_WHERE_SRCS
    aten_where.cpp
    device/aten_where_device_operation.cpp
    device/aten_where_program_factory.cpp
    device/aten_where_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_where/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_WHERE_NANOBIND_SRCS aten_where_nanobind.cpp)
