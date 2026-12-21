# Source files for ttnn_op_experimental_deepseek_prefill_engram_lookup.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_ENGRAM_LOOKUP_API_HEADERS engram_lookup.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_ENGRAM_LOOKUP_SRCS engram_lookup.cpp)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/engram_lookup/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_ENGRAM_LOOKUP_NANOBIND_SRCS engram_lookup_nanobind.cpp)
