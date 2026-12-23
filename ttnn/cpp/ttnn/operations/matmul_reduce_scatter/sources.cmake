# Source files for ttnn_op_matmul_reduce_scatter.

set(TTNN_OP_MATMUL_REDUCE_SCATTER_API_HEADERS matmul_reduce_scatter.hpp)

set(TTNN_OP_MATMUL_REDUCE_SCATTER_SRCS
    matmul_reduce_scatter.cpp
    device/matmul_reduce_scatter_device_operation.cpp
    device/matmul_reduce_scatter_planner.cpp
    device/matmul_reduce_scatter_program_factory.cpp
)

set(TTNN_OP_MATMUL_REDUCE_SCATTER_NANOBIND_SRCS matmul_reduce_scatter_nanobind.cpp)
