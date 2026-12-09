# Source files for ttnn_op_aten_pool.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_POOL_API_HEADERS aten_pool.hpp)

set(TTNN_OP_ATEN_POOL_SRCS
    aten_pool.cpp
    device/aten_pool_device_operation.cpp
    device/aten_pool_program_factory.cpp
    device/aten_pool_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_pool/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_POOL_NANOBIND_SRCS aten_pool_nanobind.cpp)
