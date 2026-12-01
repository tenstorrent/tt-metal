# Source files for ttnn_op_experimental_isunique.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_ISUNIQUE_API_HEADERS isunique.hpp)

set(TTNN_OP_EXPERIMENTAL_ISUNIQUE_SRCS
    device/isunique_device_operation.cpp
    device/isunique_program_factory.cpp
    isunique.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/isunique/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_EXPERIMENTAL_ISUNIQUE_NANOBIND_SRCS isunique_nanobind.cpp)
