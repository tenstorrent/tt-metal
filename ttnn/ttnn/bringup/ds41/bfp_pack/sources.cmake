# Source files for ttnn_op_bringup_ds41_bfp_pack (ttnn.bringup.ds41.ckv_bfp4, ttnn.bringup.ds41.bfp_round).

set(TTNN_OP_BRINGUP_DS41_BFP_PACK_API_HEADERS bfp_pack.hpp)

set(TTNN_OP_BRINGUP_DS41_BFP_PACK_SRCS
    bfp_pack.cpp
    device/ckv_bfp4_device_operation.cpp
    device/bfp_round_device_operation.cpp
)

set(TTNN_OP_BRINGUP_DS41_BFP_PACK_NANOBIND_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/bfp_pack_nanobind.cpp)
