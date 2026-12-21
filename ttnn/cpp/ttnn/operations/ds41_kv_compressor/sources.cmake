# Source files for ttnn_op_ds41_kv_compressor.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_DS41_KV_COMPRESSOR_API_HEADERS ds41_kv_compressor.hpp)

set(TTNN_OP_DS41_KV_COMPRESSOR_SRCS
    ds41_kv_compressor.cpp
    device/ds41_kv_compressor_device_operation.cpp
    device/ds41_kv_compressor_program_factory.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/ds41_kv_compressor/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_DS41_KV_COMPRESSOR_NANOBIND_SRCS ds41_kv_compressor_nanobind.cpp)
