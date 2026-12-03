set(TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_API_HEADERS gather_engine.hpp)

set(TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_SRCS
    device/gather_engine_device_operation.cpp
    device/gather_engine_program_factory.cpp
    gather_engine.cpp
)

set(TTNN_OP_BRINGUP_DS41_GATHER_ENGINE_NANOBIND_SRCS ${CMAKE_CURRENT_LIST_DIR}/gather_engine_nanobind.cpp)
