# Source files for ttnn_op_aten_mm.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_MM_API_HEADERS aten_mm.hpp)

set(TTNN_OP_ATEN_MM_SRCS
    aten_mm.cpp
    device/aten_mm_device_operation.cpp
    device/aten_mm_program_factory.cpp
    device/aten_mm_sharded_program_factory.cpp
    device/aten_mm_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_mm/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_MM_NANOBIND_SRCS aten_mm_nanobind.cpp)
