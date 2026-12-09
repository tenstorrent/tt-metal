# Source files for ttnn_op_aten_reduce.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_REDUCE_API_HEADERS aten_reduce.hpp)

set(TTNN_OP_ATEN_REDUCE_SRCS
    aten_reduce.cpp
    device/aten_reduce_device_operation.cpp
    device/aten_reduce_program_factory.cpp
    device/aten_reduce_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_reduce/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_REDUCE_NANOBIND_SRCS aten_reduce_nanobind.cpp)
