# Source files for ttnn_op_bringup_ds41_sparse_sdpa (written by fork_op.py: the source op had no target of its own).

set(TTNN_OP_BRINGUP_DS41_SPARSE_SDPA_API_HEADERS sparse_sdpa.hpp)

set(TTNN_OP_BRINGUP_DS41_SPARSE_SDPA_SRCS
    device/sparse_sdpa_device_operation.cpp
    device/sparse_sdpa_lanes_device_operation.cpp
    device/sparse_sdpa_program_factory.cpp
    sparse_sdpa.cpp
)

set(TTNN_OP_BRINGUP_DS41_SPARSE_SDPA_NANOBIND_SRCS sdpa_nanobind.cpp)
