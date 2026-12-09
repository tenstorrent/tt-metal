# Source files for ttnn_op_aten_gather.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_GATHER_API_HEADERS aten_gather.hpp)

set(TTNN_OP_ATEN_GATHER_SRCS
    aten_gather.cpp
    device/aten_gather_device_operation.cpp
    device/aten_gather_program_factory.cpp
    device/aten_gather_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_gather/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_GATHER_NANOBIND_SRCS aten_gather_nanobind.cpp)
