# Source files for ttnn_op_experimental_deepseek_prefill_flash_cache.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_FLASH_CACHE_API_HEADERS flash_cache.hpp)

set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_FLASH_CACHE_SRCS
    flash_cache.cpp
    pack_flash_bfp4_rows.cpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/cpp/ttnn/operations/experimental/deepseek_prefill/flash_cache/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_EXPERIMENTAL_DEEPSEEK_PREFILL_FLASH_CACHE_NANOBIND_SRCS flash_cache_nanobind.cpp)
