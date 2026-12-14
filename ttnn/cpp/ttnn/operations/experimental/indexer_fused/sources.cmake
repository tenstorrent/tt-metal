# Source files for ttnn_op_experimental_indexer_fused.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_INDEXER_FUSED_API_HEADERS
    indexer_fused.hpp
    device/indexer_fused_device_operation_types.hpp
)

set(TTNN_OP_EXPERIMENTAL_INDEXER_FUSED_SRCS
    indexer_fused.cpp
    device/indexer_fused_device_operation.cpp
    device/indexer_fused_program_factory.cpp
    device/indexer_fused_planner.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/indexer_fused/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
set(TTNN_OP_EXPERIMENTAL_INDEXER_FUSED_NANOBIND_SRCS indexer_fused_nanobind.cpp)
