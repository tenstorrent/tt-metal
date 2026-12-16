set(TTNN_OP_EXPERIMENTAL_SPARSE_KV_DISPATCH_API_HEADERS
    plan/sparse_kv_plan.hpp
    dispatch/sparse_kv_dispatch.hpp
    dispatch/window_history_transfer.hpp
)

set(TTNN_OP_EXPERIMENTAL_SPARSE_KV_DISPATCH_SRCS
    common/sparse_kv_dispatch_common.cpp
    plan/device/sparse_kv_plan_device_operation.cpp
    plan/device/sparse_kv_plan_program_factory.cpp
    plan/sparse_kv_plan.cpp
    dispatch/device/sparse_kv_dispatch_device_operation.cpp
    dispatch/device/sparse_kv_dispatch_program_factory.cpp
    dispatch/sparse_kv_dispatch.cpp
    dispatch/device/window_history_transfer.cpp
)

set(TTNN_OP_EXPERIMENTAL_SPARSE_KV_DISPATCH_NANOBIND_SRCS sparse_kv_dispatch_nanobind.cpp)
