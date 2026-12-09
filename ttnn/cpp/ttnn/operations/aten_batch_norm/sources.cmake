# Source files for ttnn_op_aten_batch_norm.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_BATCH_NORM_API_HEADERS aten_batch_norm.hpp)

set(TTNN_OP_ATEN_BATCH_NORM_SRCS
    aten_batch_norm.cpp
    device/aten_batch_norm_device_operation.cpp
    device/aten_batch_norm_program_factory.cpp
    device/aten_batch_norm_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_batch_norm/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_BATCH_NORM_NANOBIND_SRCS aten_batch_norm_nanobind.cpp)
