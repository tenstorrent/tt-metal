# Source files for ttnn_op_a2a_wkv_b2.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_A2A_WKV_B2_API_HEADERS a2a_wkv_b2.hpp)

set(TTNN_OP_A2A_WKV_B2_SRCS
    a2a_wkv_b2.cpp
    device/a2a_wkv_b2_device_operation.cpp
    device/a2a_wkv_b2_program_factory.cpp
    device/a2a_wkv_b2_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/a2a_wkv_b2/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_A2A_WKV_B2_NANOBIND_SRCS a2a_wkv_b2_nanobind.cpp)
