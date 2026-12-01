# Source files for ttnn_op_experimental_deepseek_mla_qkv_decode.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_MLA_QKV_DECODE_API_HEADERS qkv_decode.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_MLA_QKV_DECODE_SRCS
    qkv_decode.cpp
    device/qkv_decode_device_operation.cpp
    device/qkv_decode_program_factory.cpp
)

# Registered on the shared `ttnn` Python module target from this op's CMakeLists.txt (the `if(TARGET ttnn)` block).
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_MLA_QKV_DECODE_NANOBIND_SRCS qkv_decode_nanobind.cpp)
