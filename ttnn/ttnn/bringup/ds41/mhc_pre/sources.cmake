# Source files for ttnn_op_bringup_ds41_mhc_pre (the C++ host side of ttnn.bringup.ds41.mhc_pre).
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_BRINGUP_DS41_MHC_PRE_API_HEADERS mhc_pre_xing.hpp)

set(TTNN_OP_BRINGUP_DS41_MHC_PRE_SRCS
    device/mhc_pre_xing_device_operation.cpp
    device/mhc_pre_xing_program_factory.cpp
    device/mhc_engram_pack_device_operation.cpp
    device/mhc_engram_pack_program_factory.cpp
    mhc_pre_xing.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/ttnn/bringup/ds41/mhc_pre/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_BRINGUP_DS41_MHC_PRE_NANOBIND_SRCS mhc_pre_ttnn_nanobind.cpp)
