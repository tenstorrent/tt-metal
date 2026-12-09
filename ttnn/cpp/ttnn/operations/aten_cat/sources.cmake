# Source files for ttnn_op_aten_cat.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_CAT_API_HEADERS aten_cat.hpp)

set(TTNN_OP_ATEN_CAT_SRCS
    aten_cat.cpp
    device/aten_cat_device_operation.cpp
    device/aten_cat_program_factory.cpp
    device/aten_cat_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_cat/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_CAT_NANOBIND_SRCS aten_cat_nanobind.cpp)
