# Source files for ttnn_op_bringup_ds41_mhc_post (the C++ host side of ttnn.bringup.ds41.mhc_post).
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_BRINGUP_DS41_MHC_POST_API_HEADERS mhc_post_ttnn.hpp)

set(TTNN_OP_BRINGUP_DS41_MHC_POST_SRCS
    device/mhc_post_ttnn_device_operation.cpp
    device/mhc_post_ttnn_program_factory.cpp
    device/mhc_post_stats_device_operation.cpp
    device/mhc_post_stats_program_factory.cpp
    mhc_post_ttnn.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/ttnn/bringup/ds41/mhc_post/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_BRINGUP_DS41_MHC_POST_NANOBIND_SRCS mhc_post_ttnn_nanobind.cpp)
