# Source files for ttnn_op_experimental_deepseek_value_proj_decode.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_VALUE_PROJ_DECODE_API_HEADERS value_proj_decode.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_VALUE_PROJ_DECODE_SRCS
    value_proj_decode.cpp
    device/value_proj_decode_device_operation.cpp
    device/value_proj_decode_program_factory.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/deepseek/value_proj_decode/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_VALUE_PROJ_DECODE_NANOBIND_SRCS value_proj_decode_nanobind.cpp)
