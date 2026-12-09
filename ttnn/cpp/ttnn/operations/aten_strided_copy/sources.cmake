# Source files for ttnn_op_aten_strided_copy.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_STRIDED_COPY_API_HEADERS aten_strided_copy.hpp)

set(TTNN_OP_ATEN_STRIDED_COPY_SRCS
    aten_strided_copy.cpp
    device/aten_strided_copy_device_operation.cpp
    device/aten_strided_copy_program_factory.cpp
    device/aten_strided_copy_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_strided_copy/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_STRIDED_COPY_NANOBIND_SRCS aten_strided_copy_nanobind.cpp)
