# Source files for ttnn_op_bringup_ds41_update_padded_kv_cache.
# Module owners should update this file when adding/removing/renaming source files.

set(TTNN_OP_BRINGUP_DS41_UPDATE_PADDED_KV_CACHE_API_HEADERS
    update_padded_kv_cache.hpp
    read_padded_kv_cache.hpp
)

# Registered on the shared `ttnn` Python module target from
# ttnn/ttnn/bringup/ds41/update_padded_kv_cache/CMakeLists.txt (see the `if(TARGET ttnn)` block there).
# Listed here rather than inline in CMakeLists.txt so that
# add/remove/rename doesn't touch a file with metalium-developers-infra
# as a required co-owner.
set(TTNN_OP_BRINGUP_DS41_UPDATE_PADDED_KV_CACHE_NANOBIND_SRCS update_padded_kv_cache_nanobind.cpp)
