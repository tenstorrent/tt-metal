# Source files for ttnn_op_bringup_routed_combine.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_BRINGUP_ROUTED_COMBINE_API_HEADERS routed_combine.hpp)

set(TTNN_OP_BRINGUP_ROUTED_COMBINE_SRCS
    device/routed_combine_device_operation.cpp
    device/routed_combine_program_factory.cpp
    routed_combine.cpp
)

# Registered on the shared `ttnn` Python module target from this directory's CMakeLists.txt (see
# the `if(TARGET ttnn)` block there).
set(TTNN_OP_BRINGUP_ROUTED_COMBINE_NANOBIND_SRCS routed_combine_nanobind.cpp)
