# Source files for ttnn_op_aten_cumsum.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_CUMSUM_API_HEADERS aten_cumsum.hpp)

set(TTNN_OP_ATEN_CUMSUM_SRCS
    aten_cumsum.cpp
    device/aten_cumsum_device_operation.cpp
    device/aten_cumsum_program_factory.cpp
    device/aten_cumsum_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_cumsum/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_CUMSUM_NANOBIND_SRCS aten_cumsum_nanobind.cpp)
