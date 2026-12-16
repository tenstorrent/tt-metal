set(TTNN_OP_EXPERIMENTAL_ALL_TO_ALL_MATMUL_API_HEADERS
    all_to_all_matmul.hpp
    device/all_to_all_matmul_device_operation.hpp
    device/all_to_all_matmul_device_operation_types.hpp
    device/all_to_all_matmul_planner.hpp
    device/all_to_all_matmul_program_factory.hpp
    device/converse_planner.hpp
    device/converse_program_factory.hpp
)

set(TTNN_OP_EXPERIMENTAL_ALL_TO_ALL_MATMUL_SRCS
    all_to_all_matmul.cpp
    device/all_to_all_matmul_device_operation.cpp
    device/all_to_all_matmul_planner.cpp
    device/all_to_all_matmul_program_factory.cpp
    device/converse_planner.cpp
    device/converse_program_factory.cpp
)

set(TTNN_OP_EXPERIMENTAL_ALL_TO_ALL_MATMUL_NANOBIND_SRCS all_to_all_matmul_nanobind.cpp)
