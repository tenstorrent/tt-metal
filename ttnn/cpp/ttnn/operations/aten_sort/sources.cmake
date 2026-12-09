# Source files for ttnn_op_aten_sort.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_SORT_API_HEADERS aten_sort.hpp)

set(TTNN_OP_ATEN_SORT_SRCS
    aten_sort.cpp
    device/aten_sort_device_operation.cpp
    device/aten_sort_program_factory.cpp
    device/aten_sort_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_sort/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_SORT_NANOBIND_SRCS aten_sort_nanobind.cpp)
