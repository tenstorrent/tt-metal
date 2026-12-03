# Source files for ttnn_op_bringup_ds41_rms_norm (the C++ host side of ttnn.bringup.ds41.rms_norm).
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_BRINGUP_DS41_RMS_NORM_API_HEADERS rms_norm_ttnn.hpp)

set(TTNN_OP_BRINGUP_DS41_RMS_NORM_SRCS
    device/rms_norm_ttnn_device_operation.cpp
    device/rms_norm_ttnn_program_factory.cpp
    device/rms_norm_split_device_operation.cpp
    rms_norm_ttnn.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/ttnn/bringup/ds41/rms_norm/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_BRINGUP_DS41_RMS_NORM_NANOBIND_SRCS rms_norm_ttnn_nanobind.cpp)
