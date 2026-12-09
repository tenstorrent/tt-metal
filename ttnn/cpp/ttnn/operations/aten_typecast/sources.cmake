# Source files for ttnn_op_aten_typecast.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_ATEN_TYPECAST_API_HEADERS aten_typecast.hpp)

set(TTNN_OP_ATEN_TYPECAST_SRCS
    aten_typecast.cpp
    device/aten_typecast_device_operation.cpp
    device/aten_typecast_program_factory.cpp
    device/aten_typecast_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/aten_typecast/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_ATEN_TYPECAST_NANOBIND_SRCS aten_typecast_nanobind.cpp)
