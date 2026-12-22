set(TTNN_OP_EXPERIMENTAL_SWA_HALO_ATTENTION_API_HEADERS swa_halo_attention.hpp)

set(TTNN_OP_EXPERIMENTAL_SWA_HALO_ATTENTION_SRCS
    device/swa_halo_attention_device_operation.cpp
    device/swa_halo_attention_program_factory.cpp
    swa_halo_attention.cpp
)

set(TTNN_OP_EXPERIMENTAL_SWA_HALO_ATTENTION_NANOBIND_SRCS swa_halo_attention_nanobind.cpp)
