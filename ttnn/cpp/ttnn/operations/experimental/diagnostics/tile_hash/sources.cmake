# Source files for ttnn_op_experimental_tile_hash.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_TILE_HASH_API_HEADERS tile_hash.hpp)

set(TTNN_OP_EXPERIMENTAL_TILE_HASH_SRCS
    device/tile_hash_device_operation.cpp
    device/tile_hash_program_factory.cpp
    tile_hash.cpp
)

# Registered on the shared `ttnn` Python module target from CMakeLists.txt here (see the `if(TARGET ttnn)` block
# there), and listed in this file so that add/remove/rename doesn't touch a file with metalium-developers-infra as a
# required co-owner.
set(TTNN_OP_EXPERIMENTAL_TILE_HASH_NANOBIND_SRCS tile_hash_nanobind.cpp)
