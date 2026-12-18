# Source files for ttnn_op_swa_halo_attention.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_SWA_HALO_ATTENTION_API_HEADERS swa_halo_attention.hpp)

set(TTNN_OP_SWA_HALO_ATTENTION_SRCS
    swa_halo_attention.cpp
    device/swa_halo_attention_device_operation.cpp
    device/swa_halo_attention_program_factory.cpp
    device/swa_halo_attention_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/swa_halo_attention/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_SWA_HALO_ATTENTION_NANOBIND_SRCS swa_halo_attention_nanobind.cpp)
