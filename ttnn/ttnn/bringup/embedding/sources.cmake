# Source files for ttnn_op_bringup_embedding.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_BRINGUP_EMBEDDING_SRCS
    device/embedding_device_operation.cpp
    device/embeddings_fused_program_factory.cpp
    device/embeddings_fused_runtime_rows_program_factory.cpp
    device/embeddings_rm_program_factory.cpp
    device/embeddings_tilized_indices_program_factory.cpp
    device/embedding_program_factory_common.cpp
    embedding.cpp
)

set(TTNN_OP_BRINGUP_EMBEDDING_API_HEADERS
    embedding.hpp
    device/embedding_device_operation.hpp
    device/embedding_device_operation_types.hpp
    device/embeddings_fused_program_factory.hpp
    device/embeddings_fused_runtime_rows_program_factory.hpp
    device/embeddings_rm_program_factory.hpp
    device/embeddings_tilized_indices_program_factory.hpp
    device/embedding_program_factory_common.hpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/ttnn/bringup/embedding/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_BRINGUP_EMBEDDING_NANOBIND_SRCS embedding_nanobind.cpp)
